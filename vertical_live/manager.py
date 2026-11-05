"""Control plane: media library, stream/render task lifecycle, worker supervision.

Each task runs in its own *worker process* (``python -m vertical_live.worker``), so a
crash (OpenCV segfault, OOM) only affects that stream and is restarted automatically.
"""
from __future__ import annotations

import json
import logging
import logging.handlers
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Optional

from . import media as media_mod
from .cloudflare import CloudflareError, CloudflareStream
from .config import settings
from .logging_setup import redact
from .media import LineRing
from .security import (TEST_PATTERN, ResolvedSource, SourceError, check_container,
                       safe_name, validate_local_path, validate_url)
from .spec import OutputSpec, RenderCreate, SessionCreate, SourceRef, WorkerSpec

logger = logging.getLogger("vertical_live.manager")


class CapacityError(RuntimeError):
    pass


class NotFound(KeyError):
    pass


def _now() -> float:
    return time.time()


def new_id() -> str:
    return uuid.uuid4().hex          # 128-bit, unguessable: also acts as the capability in HLS URLs


# ----------------------------------------------------------------------------
# Media library (uploads + rendered masters)
# ----------------------------------------------------------------------------
class MediaStore:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _dir(self, mid: str) -> Path:
        if not mid.isalnum():
            raise NotFound(mid)
        return self.root / mid

    def reserve(self, filename: str, kind: str) -> tuple[str, Path]:
        mid = new_id()
        d = self._dir(mid)
        d.mkdir(parents=True)
        path = d / safe_name(filename, "media")
        meta = {"id": mid, "filename": path.name, "kind": kind, "created_at": _now(), "size": 0, "ready": False}
        (d / "meta.json").write_text(json.dumps(meta))
        return mid, path

    def finalize(self, mid: str, validate: bool = True) -> dict:
        d = self._dir(mid)
        meta = json.loads((d / "meta.json").read_text())
        path = d / meta["filename"]
        if not path.exists():
            raise SourceError("file missing")
        pr = media_mod.probe(ResolvedSource(str(path), "file", meta["filename"]))
        if not pr.ok:
            self.delete(mid)
            raise SourceError("File could not be decoded as video")
        if validate:
            try:
                check_container(pr.format_name)
            except SourceError:
                self.delete(mid)
                raise
        meta.update(size=path.stat().st_size, ready=True, probe=pr.to_dict())
        (d / "meta.json").write_text(json.dumps(meta))
        return meta

    def get(self, mid: str) -> dict:
        try:
            meta = json.loads((self._dir(mid) / "meta.json").read_text())
        except (OSError, ValueError, NotFound) as exc:
            raise NotFound(mid) from exc
        if not meta.get("ready"):
            raise NotFound(mid)
        return meta

    def path(self, mid: str) -> Path:
        meta = self.get(mid)
        return self._dir(mid) / meta["filename"]

    def list(self) -> list[dict]:
        out = []
        for d in sorted(self.root.iterdir()) if self.root.exists() else []:
            try:
                meta = json.loads((d / "meta.json").read_text())
                if meta.get("ready"):
                    out.append(meta)
            except (OSError, ValueError):
                continue
        return sorted(out, key=lambda m: m.get("created_at", 0), reverse=True)

    def delete(self, mid: str) -> None:
        d = self._dir(mid)
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)

    def cleanup(self, ttl_hours: int, keep: set[str]) -> int:
        removed, cutoff = 0, _now() - ttl_hours * 3600
        if ttl_hours <= 0:
            return 0
        for d in list(self.root.iterdir()):
            try:
                meta = json.loads((d / "meta.json").read_text())
            except (OSError, ValueError):
                meta = {"id": d.name, "created_at": d.stat().st_mtime}
            if meta.get("id") not in keep and meta.get("created_at", 0) < cutoff:
                shutil.rmtree(d, ignore_errors=True)
                removed += 1
        return removed


# ----------------------------------------------------------------------------
# Tasks
# ----------------------------------------------------------------------------
class Task:
    def __init__(self, tid: str, kind: str, name: str, request: dict):
        self.id, self.kind, self.name, self.request = tid, kind, name, request
        self.created_at = _now()
        self.started_at: Optional[float] = None
        self.status = "created"
        self.desired = "running"            # running | stopped
        self.error = ""
        self.restarts = 0
        self.stats: dict = {}
        self.progress = 0.0
        self.alerts: list[dict] = []
        self.last_msg = 0.0
        self.playback: dict = {}
        self.resolved_sources: list[ResolvedSource] = []
        self.output: Optional[OutputSpec] = None
        self.cf_uid: str = ""
        self.result_media_id: str = ""
        self.ring = LineRing(300)
        self.proc: Optional[subprocess.Popen] = None
        self.thread: Optional[threading.Thread] = None
        self.stop_requested = False
        self.shutting_down = False
        self.worker_status = ""

    def public_request(self) -> dict:
        req = {k: v for k, v in json.loads(json.dumps(self.request)).items() if not k.startswith("_")}
        sink = req.get("sink") or {}
        if sink.get("stream_key"):
            sink["stream_key"] = "<redacted>"
        if sink.get("url"):
            sink["url"] = redact(sink["url"])
        for s in req.get("sources", []) or []:
            if s.get("url"):
                s["url"] = redact(s["url"])
        return req

    def to_dict(self, with_logs: bool = False) -> dict:
        stats = {k: v for k, v in self.stats.items() if k != "recent_log"}
        d = {
            "id": self.id, "kind": self.kind, "name": self.name, "status": self.status, "desired": self.desired,
            "created_at": self.created_at, "started_at": self.started_at, "restarts": self.restarts,
            "error": self.error, "stats": stats, "alerts": self.alerts[-20:], "playback": self.playback,
            "request": self.public_request(), "progress": round(self.progress, 4), "result_media_id": self.result_media_id,
        }
        if with_logs:
            d["logs"] = self.ring.tail(200)
        return d


class Manager:
    def __init__(self):
        settings.ensure_dirs()
        self.media = MediaStore(settings.media_dir)
        self.tasks: dict[str, Task] = {}
        self.lock = threading.RLock()
        self._bg_stop = threading.Event()
        self._bg: Optional[threading.Thread] = None
        self._cf: Optional[CloudflareStream] = None

    # -- lifecycle ------------------------------------------------------------------
    def startup(self) -> None:
        self._load_state()
        self._bg = threading.Thread(target=self._housekeeping, daemon=True, name="housekeeping")
        self._bg.start()

    def shutdown(self, timeout: float = 15.0) -> None:
        """Stop every worker gracefully but keep their *desired* state so they resume after a restart."""
        self._bg_stop.set()
        with self.lock:
            tasks = list(self.tasks.values())
        for t in tasks:
            t.shutting_down = True
        threads = []
        for t in tasks:
            th = threading.Thread(target=self._stop_worker, args=(t, timeout), daemon=True)
            th.start()
            threads.append(th)
        for th in threads:
            th.join(timeout + 2)

    def _housekeeping(self) -> None:
        while not self._bg_stop.wait(600):
            try:
                with self.lock:
                    keep = {m for t in self.tasks.values() for m in
                            [s.get("id") for s in t.request.get("sources", []) if s.get("kind") == "media"]}
                n = self.media.cleanup(settings.media_ttl_hours, keep)
                if n:
                    logger.info("removed %d expired media items", n)
                cutoff = _now() - 7 * 86400
                for p in settings.logs_dir.glob("*.log*"):
                    if p.stat().st_mtime < cutoff:
                        p.unlink(missing_ok=True)
            except Exception:
                logger.exception("housekeeping failed")

    # -- persistence --------------------------------------------------------------------
    def _save_state(self) -> None:
        with self.lock:
            items = [{"id": t.id, "name": t.name, "request": t.request, "desired": t.desired, "created_at": t.created_at}
                     for t in self.tasks.values() if t.kind == "live"]
        tmp = settings.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": 1, "sessions": items}))
        try:
            os.chmod(tmp, 0o600)       # may contain RTMP stream keys
        except OSError:
            pass
        os.replace(tmp, settings.state_file)

    def _load_state(self) -> None:
        try:
            data = json.loads(settings.state_file.read_text())
        except (OSError, ValueError):
            return
        for it in data.get("sessions", []):
            try:
                req = SessionCreate.model_validate(it["request"])
                t = Task(it["id"], "live", it["name"], it["request"])
                t.created_at, t.desired = it.get("created_at", _now()), it.get("desired", "stopped")
                t.status = "stopped"
                self.tasks[t.id] = t
                if settings.auto_resume and t.desired == "running":
                    logger.info("auto-resuming session %s (%s)", t.id, t.name)
                    self._resolve_live(t, req)
                    self._launch(t)
            except Exception as exc:
                logger.error("could not restore session %s: %s", it.get("id"), exc)

    # -- resolution ---------------------------------------------------------------------
    def resolve_source(self, ref: SourceRef) -> ResolvedSource:
        if ref.kind == "test_pattern":
            return TEST_PATTERN
        if ref.kind == "media":
            try:
                return ResolvedSource(str(self.media.path(ref.id or "")), "file", self.media.get(ref.id or "")["filename"])
            except NotFound as exc:
                raise SourceError(f"Unknown media id '{ref.id}'") from exc
        if ref.kind == "path":
            return validate_local_path(ref.path or "")
        return validate_url(ref.url or "")

    def _cloudflare(self) -> CloudflareStream:
        if not settings.cf_configured:
            raise SourceError("Cloudflare is not configured on the server (VL_CF_ACCOUNT_ID / VL_CF_API_TOKEN / VL_CF_CUSTOMER_CODE)")
        if self._cf is None:
            self._cf = CloudflareStream(settings.cf_account_id, settings.cf_api_token, settings.cf_customer_code, settings.cf_low_latency)
        return self._cf

    def _resolve_live(self, t: Task, req: SessionCreate) -> None:
        t.resolved_sources = [self.resolve_source(s) for s in req.sources]
        sink = req.sink
        if sink.type == "hls_local":
            d = settings.hls_dir / t.id
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True, exist_ok=True)
            base = settings.public_base_url
            t.output = OutputSpec(type="hls", hls_dir=str(d))
            t.playback = {"hls": f"{base}/hls/{t.id}/index.m3u8"}
        elif sink.type == "cloudflare":
            cf = self._cloudflare()
            li = cf.ensure_live_input(safe_name(sink.channel or req.name, "channel"))
            t.cf_uid = li.uid
            t.output = OutputSpec(type="rtmp", url=li.rtmps_url.rstrip("/") + "/" + li.stream_key)
            t.playback = cf.playback_urls(li.uid)
        else:
            validate_url((sink.url or "").replace("rtmps://", "https://").replace("rtmp://", "http://"))  # host check only
            if not (sink.url or "").lower().startswith(("rtmp://", "rtmps://")):
                raise SourceError("RTMP sink URL must start with rtmp:// or rtmps://")
            url = sink.url.rstrip("/") + (("/" + sink.stream_key) if sink.stream_key else "")  # type: ignore[union-attr]
            t.output = OutputSpec(type="rtmp", url=url)
            t.playback = {}

    # -- API operations --------------------------------------------------------------------
    def _active_count(self) -> int:
        return sum(1 for t in self.tasks.values() if t.status in {"starting", "running", "restarting"})

    def create_session(self, req: SessionCreate) -> Task:
        with self.lock:
            if self._active_count() >= settings.max_sessions:
                raise CapacityError(f"Server is at capacity ({settings.max_sessions} concurrent workers). Stop a stream first or raise VL_MAX_SESSIONS.")
            t = Task(new_id(), "live", req.name, req.model_dump())
            t.status = "starting"
            self.tasks[t.id] = t
        try:
            self._resolve_live(t, req)
        except (SourceError, CloudflareError):
            with self.lock:
                self.tasks.pop(t.id, None)
            shutil.rmtree(settings.hls_dir / t.id, ignore_errors=True)
            raise
        self._save_state()
        self._launch(t)
        return t

    def create_render(self, req: RenderCreate) -> Task:
        with self.lock:
            if self._active_count() >= settings.max_sessions:
                raise CapacityError("Server is at capacity. Stop a stream or wait for the running render to finish.")
            t = Task(new_id(), "render", "render", req.model_dump())
            t.status = "starting"
            self.tasks[t.id] = t
        try:
            t.resolved_sources = [self.resolve_source(req.source)]
            if t.resolved_sources[0].kind == "network":
                raise SourceError("Render jobs need a file (upload or local path), not a live URL")
            mid, path = self.media.reserve(f"vertical_{safe_name(t.resolved_sources[0].label, 'master')}.mp4", "master")
            t.result_media_id = mid
            t.output = OutputSpec(type="hls", hls_dir="")        # unused; placeholder for to_dict symmetry
            t.request["_output_path"] = str(path)
        except Exception:
            with self.lock:
                self.tasks.pop(t.id, None)
            raise
        self._launch(t)
        return t

    def get(self, tid: str) -> Task:
        with self.lock:
            t = self.tasks.get(tid)
        if t is None:
            raise NotFound(tid)
        return t

    def list(self, kind: Optional[str] = None) -> list[Task]:
        with self.lock:
            ts = [t for t in self.tasks.values() if kind is None or t.kind == kind]
        return sorted(ts, key=lambda t: t.created_at, reverse=True)

    def stop(self, tid: str) -> Task:
        t = self.get(tid)
        t.desired, t.stop_requested = "stopped", True
        self._stop_worker(t, 12.0)
        if t.kind == "live":
            self._cf_disable(t)
            self._save_state()
        return t

    def start(self, tid: str) -> Task:
        t = self.get(tid)
        if t.kind != "live":
            raise SourceError("Only live sessions can be restarted")
        with self.lock:
            if t.thread and t.thread.is_alive():
                return t
            if self._active_count() >= settings.max_sessions:
                raise CapacityError("Server is at capacity.")
        req = SessionCreate.model_validate(t.request)
        self._resolve_live(t, req)
        t.desired, t.stop_requested, t.error, t.restarts = "running", False, "", 0
        self._save_state()
        self._launch(t)
        return t

    def delete(self, tid: str, delete_cloudflare_input: bool = False) -> None:
        t = self.get(tid)
        t.desired, t.stop_requested = "stopped", True
        self._stop_worker(t, 12.0)
        if t.kind == "live":
            if t.cf_uid:
                if delete_cloudflare_input:
                    try:
                        self._cloudflare().delete_live_input(t.cf_uid)
                    except Exception as exc:
                        logger.warning("could not delete Cloudflare live input: %s", exc)
                else:
                    self._cf_disable(t)
            shutil.rmtree(settings.hls_dir / t.id, ignore_errors=True)
        elif t.kind == "render" and t.status != "done" and t.result_media_id:
            self.media.delete(t.result_media_id)
        with self.lock:
            self.tasks.pop(tid, None)
        self._save_state()

    def _cf_disable(self, t: Task) -> None:
        if t.cf_uid and settings.cf_configured:
            try:
                self._cloudflare().set_enabled(t.cf_uid, False)
            except Exception as exc:
                logger.warning("could not disable Cloudflare input %s: %s", t.cf_uid, exc)

    # -- worker supervision ------------------------------------------------------------------
    def _worker_spec(self, t: Task) -> WorkerSpec:
        req = t.request
        base = dict(session_id=t.id, name=t.name, sources=[s.to_dict() for s in t.resolved_sources],
                    reframe=req.get("reframe") or {})
        if t.kind == "render":
            return WorkerSpec(mode="render", output_path=req["_output_path"], crf=req.get("crf", 20), **base)
        return WorkerSpec(mode="live", output=t.output, loop=req.get("loop", False), delay_seconds=req.get("delay_seconds", 0.4),
                          output_fps=req.get("output_fps"), bitrate_kbps=req.get("bitrate_kbps", 3500),
                          normalize_loudness=req.get("normalize_loudness", False), slate_text=req.get("slate_text", "Reconnecting..."),
                          failover_after=req.get("failover_after", 3), max_runtime_seconds=req.get("max_runtime_seconds", 0), **base)

    def _launch(self, t: Task) -> None:
        t.stop_requested = False
        t.thread = threading.Thread(target=self._supervise, args=(t,), daemon=True, name=f"supervise-{t.id[:6]}")
        t.thread.start()

    def _log_handler(self, t: Task) -> logging.Logger:
        lg = logging.getLogger(f"vertical_live.session.{t.id}")
        if not lg.handlers:
            h = logging.handlers.RotatingFileHandler(settings.logs_dir / f"{t.id}.log", maxBytes=5_000_000, backupCount=2, encoding="utf-8")
            h.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
            lg.addHandler(h)
            lg.propagate = False
            lg.setLevel(logging.INFO)
        return lg

    def _supervise(self, t: Task) -> None:
        session_log = self._log_handler(t)
        fast_failures = 0
        while not t.stop_requested and not t.shutting_down:
            spec = self._worker_spec(t)
            t.status, t.error = ("running" if t.kind == "render" else "starting"), ""
            t.started_at = _now()
            t.last_msg = time.monotonic()
            env = os.environ.copy()
            env["VL_DATA_DIR"] = str(settings.data_dir)
            env["PYTHONUNBUFFERED"] = "1"
            pkg_parent = str(Path(__file__).resolve().parent.parent)       # works without `pip install`
            env["PYTHONPATH"] = pkg_parent + os.pathsep + env.get("PYTHONPATH", "")
            try:
                proc = subprocess.Popen([sys.executable, "-m", "vertical_live.worker"], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1, env=env)
            except OSError as exc:
                t.status, t.error = "failed", f"cannot start worker: {exc}"
                return
            t.proc = proc
            try:
                proc.stdin.write(spec.model_dump_json() + "\n")  # type: ignore[union-attr]
                proc.stdin.flush()  # type: ignore[union-attr]
            except OSError:
                pass
            threading.Thread(target=self._read_stdout, args=(t, proc), daemon=True).start()
            threading.Thread(target=self._read_stderr, args=(t, proc, session_log), daemon=True).start()
            started = time.monotonic()
            while proc.poll() is None:
                if t.stop_requested or t.shutting_down:
                    self._signal_stop(proc)
                    break
                if t.kind == "live" and time.monotonic() - t.last_msg > 45 and time.monotonic() - started > 30:
                    logger.error("worker %s unresponsive; killing", t.id)
                    t.ring.add("[manager] worker unresponsive (no heartbeat 45s); restarting")
                    proc.kill()
                time.sleep(0.4)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
            rc = proc.returncode
            time.sleep(0.2)   # let reader threads drain final messages
            if t.stop_requested or t.shutting_down:
                t.status = "stopped"
                return
            if rc == 0:
                final = t.worker_status if t.worker_status in {"ended", "done", "max_runtime", "cancelled"} else "stopped"
                t.status = final
                if t.kind == "render" and final == "done":
                    try:
                        self.media.finalize(t.result_media_id, validate=False)
                        t.progress = 1.0
                    except Exception as exc:
                        t.status, t.error = "failed", f"render output invalid: {exc}"
                if t.kind == "live":
                    t.desired = "stopped"
                    self._save_state()
                    self._cf_disable(t)
                return
            if rc == 3 or t.kind == "render":
                t.status = "failed"
                t.error = t.error or "worker failed; see logs"
                if t.kind == "render" and t.result_media_id:
                    self.media.delete(t.result_media_id)
                return
            # crash -> restart with back-off
            t.restarts += 1
            fast_failures = fast_failures + 1 if time.monotonic() - started < 60 else 0
            if fast_failures > settings.worker_max_fast_failures:
                t.status, t.error = "failed", f"worker crashed {fast_failures} times in a row"
                t.desired = "stopped"
                self._save_state()
                return
            t.status = "restarting"
            delay = min(2 ** fast_failures, 30)
            logger.warning("worker %s exited rc=%s; restarting in %ss", t.id, rc, delay)
            t.ring.add(f"[manager] worker exited rc={rc}; restarting in {delay}s")
            self._notify(t, {"alert": "worker_restart", "active": True, "message": f"worker exited rc={rc}"})
            end = time.monotonic() + delay
            while time.monotonic() < end and not (t.stop_requested or t.shutting_down):
                time.sleep(0.2)
        if t.stop_requested or t.shutting_down:
            t.status = "stopped"

    @staticmethod
    def _signal_stop(proc: subprocess.Popen) -> None:
        try:
            proc.stdin.write("stop\n")  # type: ignore[union-attr]
            proc.stdin.flush()  # type: ignore[union-attr]
        except (OSError, ValueError):
            pass

    def _stop_worker(self, t: Task, timeout: float) -> None:
        proc = t.proc
        if proc is not None and proc.poll() is None:
            self._signal_stop(proc)
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        th = t.thread
        if th and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=timeout)
        if t.status not in {"failed", "ended", "done"}:
            t.status = "stopped"

    def _read_stdout(self, t: Task, proc: subprocess.Popen) -> None:
        for line in proc.stdout:  # type: ignore[union-attr]
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            t.last_msg = time.monotonic()
            typ = msg.get("type")
            if typ == "stats":
                t.stats = msg.get("stats", {})
                if t.kind == "live" and t.status in {"starting", "restarting"} and t.stats.get("output_alive"):
                    t.status = "running"
            elif typ == "progress":
                t.progress = float(msg.get("progress", 0.0))
            elif typ == "status":
                t.worker_status = msg.get("status", "")
                if msg.get("error"):
                    t.error = msg["error"]
            elif typ == "alert":
                entry = {"ts": _now(), "alert": msg.get("alert"), "active": bool(msg.get("active")), "message": msg.get("message", "")}
                t.alerts.append(entry)
                t.alerts = t.alerts[-100:]
                self._notify(t, msg)

    def _read_stderr(self, t: Task, proc: subprocess.Popen, session_log: logging.Logger) -> None:
        for line in proc.stderr:  # type: ignore[union-attr]
            line = redact(line.rstrip())
            if line:
                t.ring.add(line)
                session_log.info(line)

    # -- alert webhook --------------------------------------------------------------------------
    def _notify(self, t: Task, msg: dict) -> None:
        url = settings.alert_webhook
        if not url:
            return
        payload = json.dumps({"session_id": t.id, "name": t.name, "alert": msg.get("alert"), "active": msg.get("active"),
                              "message": msg.get("message", ""), "ts": _now()}).encode()

        def _post():
            for attempt in range(3):
                try:
                    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
                    urllib.request.urlopen(req, timeout=5).read()
                    return
                except Exception as exc:
                    logger.warning("alert webhook failed (%s): %s", attempt + 1, exc)
                    time.sleep(2 ** attempt)
        threading.Thread(target=_post, daemon=True, name="alert-webhook").start()

    # -- metrics ------------------------------------------------------------------------------------
    def prometheus_text(self) -> str:
        lines = ["# HELP vl_sessions Number of tasks by status", "# TYPE vl_sessions gauge"]
        by: dict[tuple[str, str], int] = {}
        for t in self.list():
            by[(t.kind, t.status)] = by.get((t.kind, t.status), 0) + 1
        for (k, s), n in sorted(by.items()):
            lines.append(f'vl_sessions{{kind="{k}",status="{s}"}} {n}')
        metrics = [("vl_up", None, "1 if the stream is running"), ("vl_fps_out", "fps_out", "Output frames per second"),
                   ("vl_fps_in", "fps_in", "Ingest frames per second"), ("vl_process_p95_ms", "p95_process_ms", "p95 reframe time"),
                   ("vl_latency_ms", "latency_ms", "p95 pipeline latency"), ("vl_frames_out_total", "frames_out", "Frames written"),
                   ("vl_frames_repeated_total", "frames_repeated", "Repeated frames"), ("vl_source_stalls_total", "source_stalls", "Source stalls"),
                   ("vl_ingest_restarts_total", "ingest_restarts", "Ingest restarts"), ("vl_output_restarts_total", "output_restarts", "Output restarts"),
                   ("vl_failovers_total", "failovers", "Source failovers"), ("vl_worker_restarts_total", None, "Worker process restarts"),
                   ("vl_cpu_percent", "cpu_percent", "Worker CPU %"), ("vl_rss_mb", "rss_mb", "Worker RSS MB")]
        for name, key, help_ in metrics:
            lines += [f"# HELP {name} {help_}", f"# TYPE {name} gauge"]
            for t in self.list("live"):
                if name == "vl_up":
                    v = 1 if t.status == "running" and t.stats.get("health") == "healthy" else 0
                elif name == "vl_worker_restarts_total":
                    v = t.restarts
                else:
                    v = t.stats.get(key)
                if isinstance(v, (int, float)):
                    lines.append(f'{name}{{session="{t.id}",name="{safe_name(t.name)}"}} {v}')
        lines += ["# HELP vl_alert_active Active alerts", "# TYPE vl_alert_active gauge"]
        for t in self.list("live"):
            for a in t.stats.get("alerts", []) or []:
                lines.append(f'vl_alert_active{{session="{t.id}",alert="{a}"}} 1')
        return "\n".join(lines) + "\n"
