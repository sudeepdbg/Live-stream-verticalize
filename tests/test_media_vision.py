import numpy as np
import pytest

from vertical_live import media
from vertical_live.config import settings
from vertical_live.security import TEST_PATTERN, ResolvedSource
from vertical_live.spec import OutputSpec, SessionCreate, SourceRef, target_height
from vertical_live.vision import SmoothReframer


def test_dims():
    assert media.render_dims(1920, 1080) == (1920, 1080)
    assert media.render_dims(3840, 2160) == (1920, 1080)       # only ever scaled down
    assert media.render_dims(640, 360) == (640, 360)           # never upscaled
    assert media.analysis_dims(1920, 1080) == (960, 540)
    assert media.normalize_fps(None) == 30 and media.normalize_fps(5) == 24 and media.normalize_fps(120) == 60
    assert [target_height(w) for w in (360, 540, 720, 1080)] == [640, 960, 1280, 1920]


def test_ingest_cmd_is_locked_down():
    net = ResolvedSource("rtmps://h/app/key", "network", "x")
    cmd = media.build_ingest_cmd(net, 30, 1280, 720, True, 5555, loop=True)
    assert "-protocol_whitelist" in cmd and "file" not in cmd[cmd.index("-protocol_whitelist") + 1].split(",")
    assert "-re" not in cmd                                     # live sources are never paced
    assert "-stream_loop" not in cmd                            # loop only applies to files
    assert cmd[-1] == "tcp://127.0.0.1:5555" and "rawvideo" in cmd
    f = media.build_ingest_cmd(ResolvedSource("/m/a.mp4", "file", "a"), 30, 1280, 720, False, None, loop=True)
    assert "-re" in f and "-stream_loop" in f and not any(a.startswith("tcp://") for a in f)


def test_output_cmds():
    hls = media.build_output_cmd(OutputSpec(type="hls", hls_dir="/tmp/h"), 30, 540, 960, 4444, 3500, True)
    assert hls[-1] == "/tmp/h/index.m3u8" and "loudnorm=I=-16:TP=-1.5:LRA=11" in hls and "tcp://127.0.0.1:4444?listen=1" in hls
    rtmp = media.build_output_cmd(OutputSpec(type="rtmp", url="rtmps://x/live/key"), 30, 540, 960, 4444, 3500, False)
    assert rtmp[-1] == "rtmps://x/live/key" and "flv" in rtmp
    assert rtmp[rtmp.index("-g") + 1] == "60"                   # 2 s GOP for HLS segmenting


def test_encoder_switch(monkeypatch):
    monkeypatch.setattr(settings, "encoder", "h264_nvenc")
    assert "h264_nvenc" in media.encoder_args(30, 3500)
    monkeypatch.setattr(settings, "encoder", "libx264")
    assert "libx264" in media.encoder_args(30, 3500)


def test_models_validate():
    with pytest.raises(Exception):
        SourceRef(kind="url")
    with pytest.raises(Exception):
        SessionCreate(sources=[], sink={"type": "hls_local"})
    with pytest.raises(Exception):
        SessionCreate(sources=[{"kind": "test_pattern"}], delay_seconds=9)
    assert SessionCreate(sources=[{"kind": "test_pattern"}]).sink.type == "hls_local"


def test_crop_comes_from_full_resolution():
    """Regression for the old 960x540 -> upscale blur: fine detail in the full frame must survive."""
    full = np.zeros((1080, 1920, 3), np.uint8)
    full[::2, ::2] = 255
    full[1::2, 1::2] = 255                                       # 1-px checkerboard (pure high frequency)
    small = np.full((540, 960, 3), 127, np.uint8)               # what a downscaled analysis frame looks like
    r = SmoothReframer(960, 540, 540, 960, ball_tracking=False, overlay_composite=False)
    out = r.process(small, full)
    assert out.shape == (960, 540, 3)
    old_style = SmoothReframer(960, 540, 540, 960, ball_tracking=False, overlay_composite=False).process(small)
    assert old_style.std() < 1                                  # cropping the analysis frame (old behaviour) has no detail
    assert out.std() > 10                                       # cropping the full frame keeps it


def test_process_without_full_frame_still_works():
    frame = np.random.randint(0, 255, (540, 960, 3), np.uint8)
    r = SmoothReframer(960, 540, 360, 640, ball_tracking=True)
    for _ in range(8):
        assert r.process(frame).shape == (640, 360, 3)


def test_panel_mode_with_full_frame():
    full = np.random.randint(0, 255, (1080, 1920, 3), np.uint8)
    small = np.random.randint(0, 255, (540, 960, 3), np.uint8)
    r = SmoothReframer(960, 540, 540, 960, ball_tracking=False, panel_mode=True)
    for _ in range(6):
        assert r.process(small, full).shape == (960, 540, 3)


def test_probe_test_pattern():
    assert media.probe(TEST_PATTERN).ok
