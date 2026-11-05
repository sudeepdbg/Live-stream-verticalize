"""Command line: ``python -m vertical_live serve | doctor``."""
from __future__ import annotations

import argparse
import logging
import platform
import shutil
import subprocess

from . import __version__
from .config import settings
from .logging_setup import setup_logging


def _doctor() -> int:
    ok = True

    def line(name: str, good: bool, detail: str = "", required: bool = True) -> None:
        nonlocal ok
        mark = "OK  " if good else ("FAIL" if required else "warn")
        print(f"[{mark}] {name}" + (f" - {detail}" if detail else ""))
        if required and not good:
            ok = False

    print(f"vertical-live {__version__}  python {platform.python_version()}  {platform.system()}")
    ff = shutil.which(settings.ffmpeg_bin)
    line("ffmpeg", bool(ff), ff or "install FFmpeg 5.0+ and put it on PATH")
    line("ffprobe", bool(shutil.which(settings.ffprobe_bin)))
    if ff:
        ver = subprocess.run([ff, "-version"], capture_output=True, text=True).stdout.splitlines()[0]
        enc = subprocess.run([ff, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
        prot = subprocess.run([ff, "-hide_banner", "-protocols"], capture_output=True, text=True).stdout
        print("       " + ver)
        line("libx264 encoder", "libx264" in enc, "required for the default encoder")
        line("aac encoder", " aac " in enc)
        line("NVENC compiled in", "h264_nvenc" in enc, "optional (needs an NVIDIA GPU): VL_ENCODER=h264_nvenc", required=False)
        line("rtmps / srt", "rtmps" in prot, "rtmps needed for Cloudflare; srt optional", required=True)
        line("srt protocol", " srt" in prot, "optional", required=False)
    try:
        import cv2
        line("opencv", True, cv2.__version__)
        line("opencv cascades", hasattr(cv2, "CascadeClassifier"), "needs opencv-python-headless 4.x")
    except Exception as exc:
        line("opencv", False, str(exc))
    for mod, why in (("ultralytics", "YOLO ball detector (optional)"), ("mediapipe", "better face detection (optional)"),
                     ("psutil", "CPU/RAM stats (optional)")):
        try:
            __import__(mod)
            line(mod, True, why, required=False)
        except Exception:
            line(mod, False, why, required=False)
    line("data dir writable", True, str(settings.data_dir.resolve()))
    line("API keys configured", bool(settings.api_keys), "required when binding to a non-loopback address", required=False)
    line("Cloudflare configured", settings.cf_configured, "optional: VL_CF_ACCOUNT_ID / VL_CF_API_TOKEN / VL_CF_CUSTOMER_CODE", required=False)
    return 0 if ok else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="vertical-live", description="Vertical live reframing service")
    sub = p.add_subparsers(dest="cmd")
    s = sub.add_parser("serve", help="run the API + web console")
    s.add_argument("--host", default=None)
    s.add_argument("--port", type=int, default=None)
    s.add_argument("--data-dir", default=None)
    sub.add_parser("doctor", help="check the environment")
    sub.add_parser("version")
    args = p.parse_args(argv)
    if args.cmd in (None, "serve"):
        if getattr(args, "host", None):
            settings.host = args.host
        if getattr(args, "port", None):
            settings.port = args.port
        if getattr(args, "data_dir", None):
            from pathlib import Path
            settings.data_dir = Path(args.data_dir)
        setup_logging(settings.log_level, settings.log_format)
        log = logging.getLogger("vertical_live")
        if not settings.api_keys and not settings.is_loopback_host() and not settings.insecure_no_auth:
            log.error("Refusing to listen on %s without authentication. Set VL_API_KEYS=<secret> "
                      "(or VL_INSECURE_NO_AUTH=true if a trusted proxy already enforces auth).", settings.host)
            return 2
        if not settings.api_keys:
            log.warning("No VL_API_KEYS set: API is unauthenticated (acceptable only on localhost).")
        import os
        os.environ["VL_DATA_DIR"] = str(settings.data_dir)
        import uvicorn
        from .api import create_app
        log.info("Vertical Live %s on http://%s:%s  data=%s", __version__, settings.host, settings.port, settings.data_dir.resolve())
        uvicorn.run(create_app(), host=settings.host, port=settings.port, log_level="warning", timeout_graceful_shutdown=20)
        return 0
    if args.cmd == "doctor":
        return _doctor()
    print(__version__)
    return 0
