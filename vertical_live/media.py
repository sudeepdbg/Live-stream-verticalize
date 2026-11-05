"""ffmpeg / ffprobe helpers: probing, command construction, process utilities."""
from __future__ import annotations

import collections
import json
import logging
import socket
import subprocess
import threading
from dataclasses import dataclass
from typing import Optional

from .config import settings
from .logging_setup import redact
from .security import ResolvedSource, protocol_whitelist
from .spec import OutputSpec

logger = logging.getLogger("vertical_live.media")

AUDIO_RATE = 48000
AUDIO_CHANNELS = 2
AUDIO_CHUNK_MS = 20
AUDIO_CHUNK_BYTES = AUDIO_RATE * AUDIO_CHUNK_MS // 1000 * AUDIO_CHANNELS * 2   # s16le => 3840
TEST_VIDEO = "testsrc2=size=1280x720:rate=30"
TEST_AUDIO = "sine=frequency=440:sample_rate=48000,volume=0.05"
LIVE_FPS_MIN, LIVE_FPS_MAX = 24, 60


@dataclass
class Probe:
    ok: bool = False
    width: int = 0
    height: int = 0
    fps: float = 0.0
    duration: float = 0.0
    has_audio: bool = False
    vcodec: str = "unknown"
    format_name: str = ""

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _parse_rate(rate: str) -> float:
    try:
        n, d = str(rate).split("/")
        return round(int(n) / int(d), 3) if int(d) else 0.0
    except Exception:
        return 0.0


def probe(src: ResolvedSource, timeout: Optional[float] = None) -> Probe:
    """Probe a source. Never raises; ``ok`` is False when the source is unreachable."""
    if src.kind == "test":
        return Probe(True, 1280, 720, 30.0, 0.0, True, "testsrc2", "lavfi")
    net = src.kind == "network"
    cmd = [settings.ffprobe_bin, "-v", "error", "-protocol_whitelist", protocol_whitelist(src)]
    if net:
        cmd += ["-rw_timeout", "8000000"]
    cmd += ["-analyzeduration", "4000000", "-probesize", "4000000",
            "-print_format", "json", "-show_streams", "-show_format", "-i", src.uri]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout or (15 if net else 20))
        data = json.loads(out.stdout or "{}")
    except Exception as exc:
        logger.info("probe failed for %s: %s", redact(src.label or src.uri), exc)
        return Probe()
    res = Probe(format_name=str((data.get("format") or {}).get("format_name", "")))
    try:
        res.duration = float((data.get("format") or {}).get("duration") or 0)
    except (TypeError, ValueError):
        pass
    for s in data.get("streams", []):
        if s.get("codec_type") == "video" and not res.width:
            res.width, res.height = int(s.get("width") or 0), int(s.get("height") or 0)
            res.vcodec = str(s.get("codec_name", "unknown"))
            res.fps = _parse_rate(s.get("avg_frame_rate") or "") or _parse_rate(s.get("r_frame_rate") or "")
        elif s.get("codec_type") == "audio":
            res.has_audio = True
    res.ok = res.width > 0 and res.height > 0
    return res


def normalize_fps(value: Optional[float], default: float = 30.0) -> int:
    try:
        fps = int(round(float(value or default)))
    except (TypeError, ValueError):
        fps = int(default)
    return max(LIVE_FPS_MIN, min(LIVE_FPS_MAX, fps))


def render_dims(src_w: int, src_h: int, max_h: Optional[int] = None) -> tuple[int, int]:
    """Frame size piped into Python: source size, only ever scaled *down*, even numbers."""
    max_h = max_h or settings.render_max_height
    w, h = max(2, src_w or 1280), max(2, src_h or 720)
    if h > max_h:
        w, h = int(round(w * max_h / h)), max_h
    return w - w % 2, h - h % 2


def analysis_dims(rw: int, rh: int, max_h: int = 540) -> tuple[int, int]:
    if rh <= max_h:
        return rw, rh
    w = int(round(rw * max_h / rh))
    return w - w % 2, max_h


def find_free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ----------------------------------------------------------------------------
# Command builders
# ----------------------------------------------------------------------------
def _base(nostdin: bool = True) -> list[str]:
    return [settings.ffmpeg_bin, "-hide_banner", "-loglevel", "warning", "-nostats"] + (["-nostdin"] if nostdin else [])


def build_ingest_cmd(src: ResolvedSource, fps: int, rw: int, rh: int, has_audio: bool,
                     audio_port: Optional[int], loop: bool, realtime_pace: Optional[bool] = None) -> list[str]:
    """Decode ``src`` to raw BGR frames on stdout (+ PCM audio to a local TCP port)."""
    cmd = _base()
    pace = realtime_pace if realtime_pace is not None else src.kind in {"file", "test"}
    if src.kind == "test":
        cmd += ["-re", "-f", "lavfi", "-i", TEST_VIDEO, "-re", "-f", "lavfi", "-i", TEST_AUDIO]
        a_map = "1:a:0"
    else:
        net = src.kind == "network"
        cmd += ["-protocol_whitelist", protocol_whitelist(src),
                "-fflags", "+genpts+discardcorrupt" + ("+nobuffer" if net else ""),
                "-analyzeduration", "5000000", "-probesize", "5000000"]
        if net:
            cmd += ["-rw_timeout", "15000000"]
            if src.uri.lower().startswith(("http://", "https://")):
                cmd += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "2"]
        else:
            if loop:
                cmd += ["-stream_loop", "-1"]
        if pace:
            cmd += ["-re"]
        cmd += ["-i", src.uri]
        a_map = "0:a:0"
    vf = (f"fps={fps},scale={rw}:{rh}:force_original_aspect_ratio=decrease:flags=bilinear,"
          f"pad={rw}:{rh}:(ow-iw)/2:(oh-ih)/2:black")
    cmd += ["-map", "0:v:0", "-vf", vf, "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"]
    if has_audio and audio_port:
        cmd += ["-map", a_map, "-vn", "-ac", str(AUDIO_CHANNELS), "-ar", str(AUDIO_RATE),
                "-f", "s16le", f"tcp://127.0.0.1:{audio_port}"]
    return cmd


def encoder_args(fps: int, bitrate_kbps: int) -> list[str]:
    b = f"{bitrate_kbps}k"
    buf = f"{bitrate_kbps * 2}k"
    gop = str(fps * 2)
    enc = settings.encoder
    if enc == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-tune", "ll", "-rc", "cbr", "-b:v", b, "-maxrate", b,
                "-bufsize", buf, "-g", gop, "-bf", "0", "-profile:v", "high", "-pix_fmt", "yuv420p"]
    if enc == "h264_videotoolbox":
        return ["-c:v", "h264_videotoolbox", "-realtime", "1", "-b:v", b, "-maxrate", b, "-g", gop,
                "-profile:v", "high", "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", settings.x264_preset, "-tune", "zerolatency", "-pix_fmt", "yuv420p",
            "-profile:v", "high", "-b:v", b, "-maxrate", b, "-bufsize", buf, "-g", gop, "-keyint_min", gop,
            "-sc_threshold", "0", "-bf", "0", "-x264-params", "nal-hrd=cbr:force-cfr=1:scenecut=0"]


def build_output_cmd(out: OutputSpec, fps: int, w: int, h: int, audio_port: int,
                     bitrate_kbps: int, normalize_loudness: bool) -> list[str]:
    """Encode raw video (stdin) + PCM audio (local TCP, ffmpeg listens) to the sink."""
    cmd = _base(nostdin=False) + ["-y",
        "-probesize", "32", "-analyzeduration", "0", "-thread_queue_size", "64", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-framerate", str(fps), "-i", "pipe:0",
        "-probesize", "32", "-analyzeduration", "0", "-thread_queue_size", "512", "-f", "s16le", "-ar", str(AUDIO_RATE), "-ac", str(AUDIO_CHANNELS),
        "-i", f"tcp://127.0.0.1:{audio_port}?listen=1",
        "-map", "0:v:0", "-map", "1:a:0"]
    cmd += encoder_args(fps, bitrate_kbps)
    cmd += ["-r", str(fps), "-fps_mode", "cfr", "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2"]
    if normalize_loudness:
        cmd += ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"]
    cmd += ["-max_muxing_queue_size", "1024", "-flush_packets", "1"]
    if out.type == "hls":
        seg = f"{out.hls_dir}/seg_%06d.ts"
        cmd += ["-f", "hls", "-hls_time", "2", "-hls_list_size", "8",
                "-hls_flags", "delete_segments+append_list+independent_segments+omit_endlist",
                "-hls_delete_threshold", "2", "-hls_segment_filename", seg, f"{out.hls_dir}/index.m3u8"]
    else:
        cmd += ["-flvflags", "no_duration_filesize", "-f", "flv", out.url]
    return cmd


def build_render_cmd(output_path: str, fps: float, w: int, h: int, source: ResolvedSource, has_audio: bool, crf: int) -> list[str]:
    """Offline encode: raw vertical frames on stdin + original audio, single H.264 pass."""
    fr = f"{fps:.3f}"
    cmd = _base(nostdin=False) + ["-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-framerate", fr, "-i", "pipe:0"]
    if has_audio:
        cmd += ["-protocol_whitelist", protocol_whitelist(source), "-i", source.uri, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "160k", "-shortest"]
    else:
        cmd += ["-map", "0:v:0"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", "-profile:v", "high",
            "-movflags", "+faststart", output_path]
    return cmd


# ----------------------------------------------------------------------------
# Process utilities
# ----------------------------------------------------------------------------
class LineRing:
    """Thread-safe ring of recent (already redacted) log lines."""

    def __init__(self, n: int = 200):
        self._d: collections.deque[str] = collections.deque(maxlen=n)
        self._lock = threading.Lock()

    def add(self, line: str) -> None:
        with self._lock:
            self._d.append(line)

    def tail(self, n: int = 100) -> list[str]:
        with self._lock:
            return list(self._d)[-n:]


def pump_stderr(proc: subprocess.Popen, ring: LineRing, tag: str, log: logging.Logger = logger) -> threading.Thread:
    """Drain a child's stderr so it can never block on a full pipe or grow a log file forever."""
    def _run():
        stream = proc.stderr
        if stream is None:
            return
        try:
            for raw in iter(stream.readline, b""):
                line = redact(raw.decode("utf-8", "replace").rstrip())
                if line:
                    ring.add(f"[{tag}] {line}")
                    log.warning("[%s] %s", tag, line)
        except Exception:
            pass
    t = threading.Thread(target=_run, daemon=True, name=f"stderr-{tag}")
    t.start()
    return t


def terminate(proc: Optional[subprocess.Popen], timeout: float = 4.0) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)
    except Exception:
        pass
    for s in (proc.stdin, proc.stdout, proc.stderr):
        try:
            if s:
                s.close()
        except Exception:
            pass
