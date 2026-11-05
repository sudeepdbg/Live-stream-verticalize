"""Worker process: ``python -m vertical_live.worker``.

One worker == one stream (or one render job). Running each stream in its own OS
process gives real CPU parallelism (no shared GIL), crash isolation and a clean
unit to schedule on Kubernetes / ECS / systemd.

Protocol
--------
stdin  : first line is a ``WorkerSpec`` JSON document (secrets travel here, not in argv).
         The literal line ``stop`` or EOF requests a graceful shutdown.
stdout : JSON lines ``{"type": "stats"|"alert"|"progress"|"status", ...}``.
stderr : human/JSON logs (already redacted).
exit   : 0 finished/stopped, 3 bad config, other = crash (the manager restarts live workers).
"""
from __future__ import annotations

import json
import logging
import os
import signal
import sys
import threading

from .config import settings
from .logging_setup import setup_logging, redact

EXIT_OK, EXIT_BAD_CONFIG, EXIT_CRASH = 0, 3, 1


def main() -> int:
    # Keep stdout exclusively for the JSON protocol: duplicate it, then point fd 1 at stderr.
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    setup_logging(settings.log_level, settings.log_format)
    log = logging.getLogger("vertical_live.worker")
    lock = threading.Lock()

    def emit(msg: dict) -> None:
        try:
            with lock:
                proto.write(json.dumps(msg, default=str) + "\n")
                proto.flush()
        except (OSError, ValueError):
            pass

    try:
        from .spec import WorkerSpec
        line = sys.stdin.readline()
        spec = WorkerSpec.model_validate_json(line)
    except Exception as exc:
        log.error("invalid worker spec: %s", exc)
        emit({"type": "status", "status": "failed", "error": f"invalid worker spec: {exc}"})
        return EXIT_BAD_CONFIG

    stop = threading.Event()

    def _stdin_watch():
        for ln in sys.stdin:
            if ln.strip() == "stop":
                break
        stop.set()
    threading.Thread(target=_stdin_watch, daemon=True, name="stdin-watch").start()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, lambda *_: stop.set())
        except (ValueError, OSError):
            pass

    try:
        if spec.mode == "render":
            from .render import render_master
            emit({"type": "status", "status": "running"})
            result = render_master(spec, emit, stop)
            emit({"type": "status", "status": result})
        else:
            from .pipeline import LiveEngine
            emit({"type": "status", "status": "starting"})
            engine = LiveEngine(spec, emit, stop)
            result = engine.run()
            emit({"type": "status", "status": result})
        return EXIT_OK
    except Exception as exc:
        log.exception("worker crashed")
        emit({"type": "status", "status": "failed", "error": redact(str(exc))[:500]})
        return EXIT_CRASH


if __name__ == "__main__":
    sys.exit(main())
