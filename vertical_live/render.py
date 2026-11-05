"""Offline VOD -> vertical master. One decode, one H.264 encode, original audio kept."""
from __future__ import annotations

import logging
import subprocess
import threading
import time
from typing import Callable

import numpy as np

from . import media
from .logging_setup import redact
from .media import LineRing
from .security import ResolvedSource
from .spec import WorkerSpec, target_height
from .vision import SmoothReframer

logger = logging.getLogger("vertical_live.render")


def render_master(spec: WorkerSpec, emit: Callable[[dict], None], stop: threading.Event) -> str:
    src = ResolvedSource.from_dict(spec.sources[0])
    pr = media.probe(src)
    if not pr.ok:
        raise RuntimeError("Could not read the source file")
    fps = max(1.0, min(60.0, pr.fps or 30.0))
    fps_i = media.normalize_fps(fps)
    rw, rh = media.render_dims(pr.width, pr.height)
    aw, ah = media.analysis_dims(rw, rh)
    tw = spec.reframe.target_width
    th = target_height(tw)
    rp = spec.reframe
    reframer = None if rp.passthrough else SmoothReframer(
        aw, ah, tw, th, rp.smooth_strength, rp.analysis_stride, rp.deadzone_ratio, rp.max_pan_ratio, rp.sport_profile,
        False if rp.panel_mode else rp.ball_tracking, overlay_composite=rp.overlay_composite,
        preserve_bottom_overlay=rp.preserve_bottom_overlay, panel_mode=rp.panel_mode, panel_max_faces=rp.panel_max_faces,
        panel_detection_stride=rp.panel_detection_stride, panel_gap=rp.panel_gap, auto_mode=rp.auto_mode and not rp.panel_mode)

    # Decode as fast as possible (no -re). We pass ``loop=False`` and no audio socket.
    dec_cmd = media.build_ingest_cmd(src, fps_i, rw, rh, has_audio=False, audio_port=None, loop=False, realtime_pace=False)
    enc_cmd = media.build_render_cmd(spec.output_path, float(fps_i), tw, th, src, pr.has_audio, spec.crf)
    ring = LineRing()
    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, bufsize=0)
    media.pump_stderr(dec, ring, "decode", logger)
    media.pump_stderr(enc, ring, "encode", logger)
    total = int(pr.duration * fps_i) if pr.duration else 0
    fb, n, t0 = rw * rh * 3, 0, time.monotonic()
    ok = False
    try:
        while not stop.is_set():
            buf = bytearray(fb)
            mv, got = memoryview(buf), 0
            while got < fb:
                k = dec.stdout.readinto(mv[got:])  # type: ignore[union-attr]
                if not k:
                    break
                got += k
            if got < fb:
                ok = True
                break
            full = np.frombuffer(buf, dtype=np.uint8).reshape((rh, rw, 3))
            if reframer is None:
                from .vision import _resize_cover
                out = _resize_cover(full, tw, th)
            else:
                import cv2
                small = full if (rw, rh) == (aw, ah) else cv2.resize(full, (aw, ah), interpolation=cv2.INTER_AREA)
                out = reframer.process(small, full)
            enc.stdin.write(memoryview(np.ascontiguousarray(out)).cast("B"))  # type: ignore[union-attr]
            n += 1
            if n % 15 == 0:
                emit({"type": "progress", "progress": min(0.99, n / total) if total else 0.0, "frames": n,
                      "fps": round(n / max(time.monotonic() - t0, 1e-6), 1)})
    finally:
        media.terminate(dec, 2.0)
        try:
            if enc.stdin:
                enc.stdin.close()
            if ok:
                enc.wait(timeout=120)
        except Exception:
            pass
        media.terminate(enc, 5.0)
    if stop.is_set():
        return "cancelled"
    if enc.returncode not in (0, None) or n == 0:
        raise RuntimeError("Encoder failed: " + redact(" | ".join(ring.tail(5))))
    emit({"type": "progress", "progress": 1.0, "frames": n, "fps": 0})
    return "done"
