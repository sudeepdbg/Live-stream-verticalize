"""Real-time engine: source -> reframe -> playout buffer -> encoder -> sink.

Design (replaces the original single-process, thread-in-Streamlit pipeline)
---------------------------------------------------------------------------
* **One ingest ffmpeg** decodes video (raw BGR on a pipe) *and* audio (PCM over a
  loopback TCP socket) from the *same* input, so both streams come from one clock
  and one connection (the old code opened live sources twice and could drift).
* Frames are processed on a separate thread; the **fixed playout delay**
  (``delay_seconds``) gives the tracker time to work and makes video and audio
  leave Python with the same latency, which keeps A/V in sync.
* A **fixed-rate output clock** writes exactly ``fps`` video frames and
  ``50`` audio chunks per second to the **output ffmpeg**; when the source is
  missing it emits a slate and silence instead of stalling the stream.
* Every external process is **supervised**: the output encoder is restarted with
  exponential back-off (RTMP reconnect), the ingest is restarted and can fail over
  to backup sources, stalls are detected by watchdogs.
* Black-frame, freeze and silence detectors raise alerts.
"""
from __future__ import annotations

import collections
import logging
import math
import socket
import subprocess
import threading
import time
from typing import Callable, Optional

import cv2
import numpy as np

from . import media
from .logging_setup import redact
from .media import AUDIO_CHUNK_BYTES, AUDIO_CHUNK_MS, LineRing
from .security import ResolvedSource
from .spec import WorkerSpec, target_height
from .vision import SmoothReframer, _resize_cover

logger = logging.getLogger("vertical_live.engine")
CHUNKS_PER_SEC = 1000 // AUDIO_CHUNK_MS


class Stats:
    """Thread-safe counters/gauges plus rolling-window percentiles."""

    def __init__(self):
        self._d: dict = {}
        self._lock = threading.Lock()
        self._win: dict[str, collections.deque] = {}

    def set(self, **kw) -> None:
        with self._lock:
            self._d.update(kw)

    def inc(self, key: str, n: float = 1) -> None:
        with self._lock:
            self._d[key] = self._d.get(key, 0) + n

    def get(self, key: str, default=0):
        with self._lock:
            return self._d.get(key, default)

    def sample(self, key: str, value: float, n: int = 240) -> None:
        with self._lock:
            self._win.setdefault(key, collections.deque(maxlen=n)).append(value)

    def p95(self, key: str) -> float:
        with self._lock:
            v = sorted(self._win.get(key, ()))
        return float(v[min(len(v) - 1, int(round((len(v) - 1) * 0.95)))]) if v else 0.0

    def last(self, key: str) -> float:
        with self._lock:
            v = self._win.get(key)
            return float(v[-1]) if v else 0.0

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._d)


def make_slate(w: int, h: int, text: str) -> np.ndarray:
    frame = np.full((h, w, 3), (30, 24, 20), dtype=np.uint8)
    scale = max(0.5, w / 540 * 0.8)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.putText(frame, text, (max(8, (w - tw) // 2), h // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (235, 235, 235), 2, cv2.LINE_AA)
    return frame


# ----------------------------------------------------------------------------
# Output encoder (supervised, restartable)
# ----------------------------------------------------------------------------
class OutputProc:
    """Output ffmpeg: raw video on stdin, PCM audio via a local TCP socket that ffmpeg listens on."""

    def __init__(self, spec: WorkerSpec, fps: int, w: int, h: int, ring: LineRing, stats: Stats):
        self.spec, self.fps, self.w, self.h, self.ring, self.stats = spec, fps, w, h, ring, stats
        self.proc: Optional[subprocess.Popen] = None
        self.sock: Optional[socket.socket] = None
        self.busy_since = 0.0        # start time of an in-flight blocking write (watchdog)
        self._lock = threading.Lock()
        self.started_at = 0.0
        self.preroll: Optional[np.ndarray] = None

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None and self.sock is not None

    PREROLL_FRAMES = 3

    def start(self) -> bool:
        """Spawn ffmpeg and connect the audio socket.

        ffmpeg opens its inputs in order and *blocks on the raw-video pipe until data
        arrives*, so it never reaches the audio listener unless we feed a few frames
        concurrently. We send equal amounts of slate video and silent audio so the two
        streams stay aligned from the first packet.
        """
        self.close()
        port = media.find_free_port()
        cmd = media.build_output_cmd(self.spec.output, self.fps, self.w, self.h, port,
                                     self.spec.bitrate_kbps, self.spec.normalize_loudness)
        logger.info("starting output: %s", redact(" ".join(cmd)))
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, bufsize=0)
        except OSError as exc:
            logger.error("cannot start ffmpeg: %s", exc)
            return False
        media.pump_stderr(proc, self.ring, "out")
        slate = memoryview(self.preroll).cast("B") if self.preroll is not None else None

        def feed():
            try:
                for _ in range(self.PREROLL_FRAMES):
                    if slate is None or proc.poll() is not None:
                        return
                    proc.stdin.write(slate)  # type: ignore[union-attr]
            except (OSError, ValueError):
                pass
        feeder = threading.Thread(target=feed, daemon=True, name="out-preroll")
        feeder.start()
        deadline, sock = time.monotonic() + 12.0, None
        while time.monotonic() < deadline and proc.poll() is None:
            try:
                sock = socket.create_connection(("127.0.0.1", port), timeout=1.0)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.settimeout(3.0)
                break
            except OSError:
                time.sleep(0.1)
        if sock is None:
            media.terminate(proc, 1.0)
            return False
        try:
            n_chunks = max(1, round(self.PREROLL_FRAMES / self.fps / (AUDIO_CHUNK_MS / 1000.0)))
            sock.sendall(bytes(AUDIO_CHUNK_BYTES) * n_chunks)
        except OSError:
            media.terminate(proc, 1.0)
            return False
        feeder.join(timeout=5)
        with self._lock:
            self.proc, self.sock, self.started_at = proc, sock, time.monotonic()
        return True

    def write_video(self, data) -> bool:
        proc = self.proc
        if not self.alive or proc is None or proc.stdin is None:
            return False
        self.busy_since = time.monotonic()
        try:
            proc.stdin.write(data)
            return True
        except (OSError, ValueError):
            return False
        finally:
            self.busy_since = 0.0

    def write_audio(self, data: bytes) -> bool:
        s = self.sock
        if s is None or not self.alive:
            return False
        try:
            s.sendall(data)
            return True
        except OSError:
            return False

    def kill(self) -> None:
        if self.proc is not None:
            try:
                self.proc.kill()
            except OSError:
                pass

    def close(self) -> None:
        with self._lock:
            sock, proc = self.sock, self.proc
            self.sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        if proc is not None:
            media.terminate(proc, 3.0)
        self.proc = None


# ----------------------------------------------------------------------------
# Engine
# ----------------------------------------------------------------------------
class LiveEngine:
    def __init__(self, spec: WorkerSpec, emit: Callable[[dict], None], stop: threading.Event):
        self.spec, self.emit, self.stop = spec, emit, stop
        self.sources = [ResolvedSource.from_dict(d) for d in spec.sources]
        self.D = float(spec.delay_seconds)
        self.stats = Stats()
        self.ring = LineRing()
        self.tw = spec.reframe.target_width
        self.th = target_height(self.tw)
        self.fps = media.normalize_fps(spec.output_fps)
        self.status = "starting"
        self.t0 = time.monotonic()

        self.cv = threading.Condition()
        self.frames: collections.deque = collections.deque()                       # (ts, seq, full_frame)
        self.max_in_frames = max(6, int(self.fps * max(self.D, 0.2) * 0.75) + 3)
        self.ready: collections.deque = collections.deque(maxlen=int(self.fps * (self.D + 0.5)) + 3)  # (ts, out_frame)
        self.ready_lock = threading.Lock()
        self.audio_q: collections.deque = collections.deque(maxlen=CHUNKS_PER_SEC * (int(self.D) + 3))
        self.audio_lock = threading.Lock()
        self.audio_flowing = False

        self.render_wh: Optional[tuple[int, int]] = None
        self.dims_ready = threading.Event()
        self.source_ended = threading.Event()
        self.last_frame_mono = 0.0
        self.alerts_active: dict[str, bool] = {}
        self.out = OutputProc(spec, self.fps, self.tw, self.th, self.ring, self.stats)
        self.out.preroll = make_slate(self.tw, self.th, "Starting...")
        self.threads: list[threading.Thread] = []
        self.final_status = "stopped"

    # -- alerts -----------------------------------------------------------------
    def alert(self, key: str, active: bool, message: str = "") -> None:
        if self.alerts_active.get(key, False) == active:
            return
        self.alerts_active[key] = active
        self.stats.set(alerts=sorted(k for k, v in self.alerts_active.items() if v))
        self.emit({"type": "alert", "alert": key, "active": active, "message": message})
        logger.warning("alert %s %s %s", key, "RAISED" if active else "cleared", message)

    # -- ingest -----------------------------------------------------------------
    def _audio_reader(self, lsock: socket.socket, proc: subprocess.Popen) -> None:
        conn = None
        try:
            lsock.settimeout(0.5)
            t_end = time.monotonic() + 25
            while conn is None and not self.stop.is_set() and proc.poll() is None and time.monotonic() < t_end:
                try:
                    conn, _ = lsock.accept()
                except socket.timeout:
                    continue
            if conn is None:
                return
            conn.settimeout(1.0)
            buf = bytearray()
            while not self.stop.is_set():
                try:
                    data = conn.recv(8192)
                except socket.timeout:
                    if proc.poll() is not None:
                        break
                    continue
                if not data:
                    break
                buf += data
                while len(buf) >= AUDIO_CHUNK_BYTES:
                    chunk = bytes(buf[:AUDIO_CHUNK_BYTES])
                    del buf[:AUDIO_CHUNK_BYTES]
                    with self.audio_lock:
                        self.audio_q.append(chunk)
        except OSError:
            pass
        finally:
            for s in (conn, lsock):
                try:
                    if s:
                        s.close()
                except OSError:
                    pass

    def _run_source(self, src: ResolvedSource, pr: media.Probe) -> str:
        """Run one ingest process until it ends. Returns 'eof' | 'failed' | 'stop'."""
        rw, rh = self.render_wh  # type: ignore[misc]
        lsock, port = None, None
        if pr.has_audio:
            lsock = socket.socket()
            lsock.bind(("127.0.0.1", 0))
            lsock.listen(1)
            port = lsock.getsockname()[1]
        cmd = media.build_ingest_cmd(src, self.fps, rw, rh, pr.has_audio, port, self.spec.loop)
        logger.info("starting ingest (%s): %s", src.label, redact(" ".join(cmd)))
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        except OSError as exc:
            logger.error("cannot start ingest ffmpeg: %s", exc)
            return "failed"
        media.pump_stderr(proc, self.ring, "in")
        if lsock is not None:
            threading.Thread(target=self._audio_reader, args=(lsock, proc), daemon=True, name="audio-reader").start()
        self.stats.set(source_has_audio=pr.has_audio, active_source=src.label)

        started = time.monotonic()
        state = {"last": started, "frames": 0, "stalled": False}

        def watchdog():
            while not self.stop.is_set() and proc.poll() is None:
                limit = self.spec.stall_timeout if state["frames"] else max(self.spec.stall_timeout, 15.0)
                if time.monotonic() - state["last"] > limit:
                    state["stalled"] = True
                    self.stats.inc("source_stalls")
                    logger.warning("source stalled for %.1fs; restarting ingest", limit)
                    proc.kill()
                    return
                time.sleep(0.25)
        threading.Thread(target=watchdog, daemon=True, name="ingest-watchdog").start()

        fb = rw * rh * 3
        stream = proc.stdout
        try:
            while not self.stop.is_set():
                buf = bytearray(fb)
                mv, got = memoryview(buf), 0
                t_read = time.monotonic()
                while got < fb:
                    n = stream.readinto(mv[got:])  # type: ignore[union-attr]
                    if not n:
                        break
                    got += n
                if got < fb:
                    break
                now = time.monotonic()
                state["last"] = now
                state["frames"] += 1
                self.last_frame_mono = now
                self.stats.sample("read_ms", (now - t_read) * 1000)
                frame = np.frombuffer(buf, dtype=np.uint8).reshape((rh, rw, 3))
                with self.cv:
                    while len(self.frames) >= self.max_in_frames:
                        self.frames.popleft()
                        self.stats.inc("frames_dropped_input")
                    self.frames.append((now, int(self.stats.get("frames_in")) + 1, frame))
                    self.cv.notify()
                self.stats.inc("frames_in")
                self.stats.inc("_win_in")
        finally:
            rc = proc.poll()
            media.terminate(proc, 2.0)
        if self.stop.is_set():
            return "stop"
        if state["frames"] == 0 or state["stalled"]:
            return "failed"
        if (rc in (0, None)) and src.kind == "file" and not self.spec.loop:
            return "eof"
        return "failed"

    def _ingest_loop(self) -> None:
        idx, fails = 0, 0
        while not self.stop.is_set():
            src = self.sources[idx]
            pr = media.probe(src)
            if not pr.ok:
                fails += 1
                self.stats.inc("ingest_failures")
                logger.warning("source %s not reachable (failure %d)", src.label, fails)
            else:
                if self.render_wh is None:
                    self.render_wh = media.render_dims(pr.width, pr.height)
                    if not self.spec.output_fps and pr.fps:
                        pass  # output fps stays at normalized default; see engine fps
                    self.stats.set(source_width=pr.width, source_height=pr.height, source_fps=pr.fps,
                                   render_resolution=f"{self.render_wh[0]}x{self.render_wh[1]}")
                    self.dims_ready.set()
                t_start = time.monotonic()
                result = self._run_source(src, pr)
                if result == "stop":
                    return
                if result == "eof":
                    self.source_ended.set()
                    return
                if time.monotonic() - t_start > 10:
                    fails = 0
                fails += 1
                self.stats.inc("ingest_restarts")
            if len(self.sources) > 1 and fails >= self.spec.failover_after:
                idx, fails = (idx + 1) % len(self.sources), 0
                self.stats.inc("failovers")
                self.alert("failover", True, f"switched to {self.sources[idx].label}")
            self.stop.wait(min(0.5 * (2 ** min(fails, 5)), 10.0))

    # -- processing -------------------------------------------------------------
    def _make_reframer(self, aw: int, ah: int) -> Optional[SmoothReframer]:
        rp = self.spec.reframe
        if rp.passthrough:
            return None
        return SmoothReframer(
            aw, ah, self.tw, self.th, rp.smooth_strength, rp.analysis_stride, rp.deadzone_ratio, rp.max_pan_ratio,
            rp.sport_profile, False if rp.panel_mode else rp.ball_tracking,
            overlay_composite=rp.overlay_composite, preserve_bottom_overlay=rp.preserve_bottom_overlay,
            panel_mode=rp.panel_mode, panel_max_faces=rp.panel_max_faces, panel_detection_stride=rp.panel_detection_stride,
            panel_gap=rp.panel_gap, auto_mode=rp.auto_mode and not rp.panel_mode)

    def _proc_loop(self) -> None:
        while not self.dims_ready.wait(0.2):
            if self.stop.is_set():
                return
        rw, rh = self.render_wh  # type: ignore[misc]
        aw, ah = media.analysis_dims(rw, rh)
        reframer = self._make_reframer(aw, ah)
        soft = max(2, int(0.5 * self.D * self.fps))
        hard = soft * 2 + 2
        runtime_stride = self.spec.reframe.analysis_stride
        prev_thumb: Optional[np.ndarray] = None
        black_since = freeze_since = None
        last_good = make_slate(self.tw, self.th, "")
        while not self.stop.is_set():
            with self.cv:
                if not self.frames:
                    self.cv.wait(0.1)
                    if not self.frames:
                        continue
                if len(self.frames) > hard:
                    drop = len(self.frames) - soft
                    for _ in range(drop):
                        self.frames.popleft()
                    self.stats.inc("frames_dropped_processing", drop)
                ts, seq, full = self.frames.popleft()
            t0 = time.monotonic()
            small = full if (full.shape[1], full.shape[0]) == (aw, ah) else cv2.resize(full, (aw, ah), interpolation=cv2.INTER_AREA)
            try:
                if reframer is None:
                    out = _resize_cover(full, self.tw, self.th)
                else:
                    out = reframer.process(small, full)
                last_good = out
            except Exception:
                self.stats.inc("reframe_errors")
                logger.exception("reframer error; repeating last good frame")
                out = last_good
            ms = (time.monotonic() - t0) * 1000
            self.stats.sample("process_ms", ms)
            if reframer is not None:
                p95 = self.stats.p95("process_ms")
                if p95 > 85:
                    runtime_stride = min(runtime_stride + 1, 10)
                elif p95 < 45:
                    runtime_stride = max(runtime_stride - 1, self.spec.reframe.analysis_stride)
                reframer.analysis_stride = runtime_stride
                self.stats.set(analysis_stride_runtime=runtime_stride,
                               ball_confidence=round(reframer.ball_tracker.conf, 3) if reframer.ball_tracker else 0.0,
                               panel_active_faces=reframer.panel_tracker.active_count if reframer.panel_tracker else 0)
            with self.ready_lock:
                self.ready.append((ts, out))
            self.stats.inc("frames_processed")
            self.stats.inc("_win_proc")

            # --- black / freeze detection on a tiny thumbnail ---
            thumb = cv2.cvtColor(cv2.resize(small, (32, 18), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            now = time.monotonic()
            if float(thumb.mean()) < 8.0:
                black_since = black_since or now
            else:
                black_since = None
            if prev_thumb is not None and float(cv2.absdiff(thumb, prev_thumb).mean()) < 0.25:
                freeze_since = freeze_since or now
            else:
                freeze_since = None
            prev_thumb = thumb
            self.alert("black_video", bool(black_since and now - black_since > self.spec.black_seconds), "picture is black")
            self.alert("frozen_video", bool(freeze_since and now - freeze_since > self.spec.freeze_seconds), "picture is frozen")

    # -- audio playout ----------------------------------------------------------
    def _audio_loop(self) -> None:
        silence = bytes(AUDIO_CHUNK_BYTES)
        prefill = max(1, int(round(self.D * CHUNKS_PER_SEC)))
        slack = int(0.25 * CHUNKS_PER_SEC)
        interval = AUDIO_CHUNK_MS / 1000.0
        next_t = time.monotonic()
        primed, silent_since = False, None
        while not self.stop.is_set():
            data = silence
            with self.audio_lock:
                n = len(self.audio_q)
                if not primed and n >= prefill:
                    primed = True
                if primed:
                    if n > prefill + slack:                      # source delivered faster than real time
                        for _ in range(n - prefill):
                            self.audio_q.popleft()
                        self.stats.inc("audio_chunks_trimmed", n - prefill)
                    if self.audio_q:
                        data = self.audio_q.popleft()
                    else:
                        primed = False                            # underrun -> silence + re-prefill
                        self.stats.inc("audio_underruns")
            self.audio_flowing = primed
            now = time.monotonic()
            if primed:
                samples = np.frombuffer(data, dtype=np.int16)
                rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2))) if samples.size else 0.0
                db = 20 * math.log10(max(rms / 32768.0, 1e-9))
                silent_since = (silent_since or now) if db < -60 else None
            else:
                silent_since = None
            self.alert("silent_audio", bool(silent_since and now - silent_since > self.spec.silence_seconds), "audio is silent")
            if not self.out.write_audio(data):
                self.stats.inc("audio_write_failures")
            next_t += interval
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            elif delay < -0.5:
                next_t = time.monotonic()

    # -- output supervisor -------------------------------------------------------
    def _output_supervisor(self) -> None:
        backoff = 1.0
        while not self.stop.is_set():
            if self.out.alive:
                busy = self.out.busy_since
                if busy and time.monotonic() - busy > 3.0:
                    logger.warning("output write blocked >3s (sink back-pressure); restarting encoder")
                    self.out.kill()
                if time.monotonic() - self.out.started_at > 30:
                    backoff = 1.0
                self.stop.wait(0.25)
                continue
            if self.out.started_at:
                self.stats.inc("output_restarts")
                logger.warning("output ffmpeg is down; restarting in %.0fs", backoff)
                self.alert("output_down", True, "encoder / sink connection lost")
                if self.stop.wait(backoff):
                    return
                backoff = min(backoff * 2, 30.0)
            if self.out.start():
                self.status = "streaming"
                self.alert("output_down", False)
            elif not self.out.started_at:
                self.out.started_at = time.monotonic()      # mark "has tried" so back-off applies
                self.stats.inc("output_start_failures")
                self.alert("output_down", True, "encoder failed to start")

    # -- output clock -------------------------------------------------------------
    def _output_loop(self) -> None:
        interval = 1.0 / self.fps
        slate = make_slate(self.tw, self.th, self.spec.slate_text)
        starting = make_slate(self.tw, self.th, "Starting...")
        last_frame, last_real = starting, 0.0
        next_t = time.monotonic()
        drained_at: Optional[float] = None
        while not self.stop.is_set():
            now = time.monotonic()
            target = now - self.D
            chosen = None
            with self.ready_lock:
                # How many frames are already due? Take ONE per tick (the oldest) so that ingest/output clock
                # jitter never turns into a repeat followed by a skip (visible judder). Only when we are
                # clearly behind (3+ due frames) jump to the newest and count the skipped ones.
                due = 0
                for item in self.ready:
                    if item[0] > target:
                        break
                    due += 1
                if due >= 3:
                    for _ in range(due - 1):
                        self.ready.popleft()
                    self.stats.inc("frames_dropped_late", due - 1)
                if due:
                    chosen = self.ready.popleft()
                pending = len(self.ready)
            if chosen is not None:
                last_frame, last_real = chosen[1], now
                self.stats.sample("latency_ms", (now - chosen[0]) * 1000)
                frame = last_frame
            else:
                self.stats.inc("frames_repeated")
                frame = last_frame
                stale_limit = max(1.5, self.D + 1.0)
                if (last_real == 0.0 and now - self.t0 > 1.5) or (last_real and now - last_real > stale_limit):
                    frame = slate
            ws = time.monotonic()
            if self.out.write_video(memoryview(np.ascontiguousarray(frame)).cast("B")):
                self.stats.inc("frames_out")
                self.stats.inc("_win_out")
            else:
                self.stats.inc("frames_dropped_output")
            self.stats.sample("write_ms", (time.monotonic() - ws) * 1000)

            if self.source_ended.is_set() and not pending and not self.frames:
                drained_at = drained_at or now
                if now - drained_at > self.D + 0.75:
                    self.final_status = "ended"
                    return
            next_t += interval
            delay = next_t - time.monotonic()
            self.stats.sample("drift_ms", max(0.0, -delay * 1000))
            if delay > 0:
                time.sleep(delay)
            elif delay < -interval * 3:
                next_t = time.monotonic()

    # -- stats ---------------------------------------------------------------------
    def _stats_loop(self) -> None:
        last_t = time.monotonic()
        try:
            import psutil
            proc = psutil.Process()
        except Exception:
            proc = None
        while not self.stop.wait(1.0):
            now = time.monotonic()
            el = max(now - last_t, 1e-6)
            last_t = now
            fps_in = self.stats.get("_win_in") / el
            fps_proc = self.stats.get("_win_proc") / el
            fps_out = self.stats.get("_win_out") / el
            self.stats.set(_win_in=0, _win_proc=0, _win_out=0)
            with self.cv:
                in_q = len(self.frames)
            frame_age = (now - self.last_frame_mono) * 1000 if self.last_frame_mono else None
            p95_proc = self.stats.p95("process_ms")
            if not self.out.alive:
                health = "output_down"
            elif self.last_frame_mono == 0.0 and (now - self.t0 > 5 or self.stats.get("ingest_failures")):
                health = "no_source"
            elif frame_age is not None and frame_age > self.spec.stall_timeout * 1000:
                health = "no_source"
            elif fps_out < self.fps * 0.9 and now - self.t0 > 5:
                health = "output_fps_low"
            elif p95_proc > 90:
                health = "processing_slow"
            else:
                health = "healthy" if self.status == "streaming" else "starting"
            snap = {
                "status": self.status, "health": health, "mode": "passthrough" if self.spec.reframe.passthrough else (
                    "panel" if self.spec.reframe.panel_mode else "sports" if self.spec.reframe.ball_tracking else "single"),
                "fps": self.fps, "fps_in": round(fps_in, 1), "fps_process": round(fps_proc, 1), "fps_out": round(fps_out, 1),
                "p95_process_ms": round(self.stats.p95("process_ms"), 1), "process_ms": round(self.stats.last("process_ms"), 1),
                "p95_write_ms": round(self.stats.p95("write_ms"), 2), "p95_read_ms": round(self.stats.p95("read_ms"), 1),
                "p95_drift_ms": round(self.stats.p95("drift_ms"), 1), "latency_ms": round(self.stats.p95("latency_ms"), 1),
                "delay_seconds": self.D, "input_queue": in_q, "audio_queue_ms": len(self.audio_q) * AUDIO_CHUNK_MS,
                "audio_flowing": self.audio_flowing, "source_frame_age_ms": round(frame_age, 0) if frame_age is not None else None,
                "output_alive": self.out.alive, "uptime_s": round(now - self.t0, 1),
                "recent_log": self.ring.tail(8),
            }
            if proc is not None:
                try:
                    snap.update(cpu_percent=proc.cpu_percent(None), rss_mb=round(proc.memory_info().rss / 1048576, 1))
                except Exception:
                    pass
            self.stats.set(**snap)
            data = {k: v for k, v in self.stats.snapshot().items() if not k.startswith("_")}
            self.emit({"type": "stats", "stats": data})
            ms = self.spec.max_runtime_seconds
            if ms and now - self.t0 > ms:
                logger.info("max runtime reached; stopping")
                self.final_status = "max_runtime"
                self.stop.set()

    # -- lifecycle -----------------------------------------------------------------
    def run(self) -> str:
        self.stats.set(pipeline_arch="single_ingest_playout_v5", target_resolution=f"{self.tw}x{self.th}",
                       frames_in=0, frames_processed=0, frames_out=0, frames_repeated=0, source_stalls=0,
                       ingest_restarts=0, output_restarts=0, frames_dropped_input=0, frames_dropped_processing=0,
                       frames_dropped_late=0, frames_dropped_output=0, failovers=0, alerts=[], active_source=self.sources[0].label)
        for target, name in ((self._output_supervisor, "out-sup"), (self._audio_loop, "audio"), (self._ingest_loop, "ingest"),
                             (self._proc_loop, "proc"), (self._stats_loop, "stats")):
            t = threading.Thread(target=target, daemon=True, name=name)
            t.start()
            self.threads.append(t)
        try:
            self._output_loop()
        finally:
            self.status = "stopping"
            self.stop.set()
            with self.cv:
                self.cv.notify_all()
            for t in self.threads:
                t.join(timeout=3)
            self.out.close()
        return self.final_status
