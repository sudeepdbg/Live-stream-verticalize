import os
import signal
import subprocess
import threading

from conftest import integration
from helpers import ffprobe_streams, make_clip, wait_for

from vertical_live.pipeline import LiveEngine
from vertical_live.security import TEST_PATTERN, ResolvedSource
from vertical_live.spec import OutputSpec, WorkerSpec


def _spec(tmp_path, sources, **kw):
    hls = tmp_path / "hls"
    hls.mkdir(exist_ok=True)
    spec = WorkerSpec(session_id="t", sources=[s.to_dict() for s in sources], output=OutputSpec(type="hls", hls_dir=str(hls)), **kw)
    spec.reframe.ball_tracking = False
    return spec, hls


class Runner:
    def __init__(self, spec):
        self.events, self.stop = [], threading.Event()
        self.engine = LiveEngine(spec, self.events.append, self.stop)
        self.result = None
        self.thread = threading.Thread(target=lambda: setattr(self, "result", self.engine.run()), daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *a):
        self.stop.set()
        self.thread.join(20)

    def stats(self):
        s = [e for e in self.events if e["type"] == "stats"]
        return s[-1]["stats"] if s else {}


@integration
def test_live_stream_is_smooth_synced_and_delayed(tmp_path):
    spec, hls = _spec(tmp_path, [TEST_PATTERN], delay_seconds=0.4)
    with Runner(spec) as r:
        wait_for(lambda: r.stats().get("fps_out", 0) > 25 and r.stats().get("uptime_s", 0) > 6, 40, msg="steady 30fps")
        drops_before = r.stats()["frames_dropped_input"]          # start-up hiccups (reframer warm-up) are allowed
        t0 = r.stats()["uptime_s"]
        wait_for(lambda: r.stats().get("uptime_s", 0) > t0 + 4, 20, msg="4 more seconds")
        st = r.stats()
    assert st["health"] == "healthy"
    assert 0.3 * 1000 < st["latency_ms"] < 0.9 * 1000            # the delay is real (the old slider did nothing)
    assert st["frames_dropped_input"] - drops_before <= 3        # steady state: essentially no input drops
    segs = sorted(hls.glob("seg_*.ts"))
    assert (hls / "index.m3u8").exists() and len(segs) >= 2
    streams = {s["codec_type"]: s for s in ffprobe_streams(segs[1])}
    assert (streams["video"]["width"], streams["video"]["height"]) == (540, 960)
    assert abs(float(streams["video"]["start_time"]) - float(streams["audio"]["start_time"])) < 0.15   # A/V locked


@integration
def test_encoder_crash_is_recovered(tmp_path):
    spec, hls = _spec(tmp_path, [TEST_PATTERN], delay_seconds=0.2)
    with Runner(spec) as r:
        wait_for(lambda: r.stats().get("output_alive"), 20, msg="encoder up")
        pids = subprocess.run(["pgrep", "-f", str(hls)], capture_output=True, text=True).stdout.split()
        assert pids
        for p in pids:
            os.kill(int(p), signal.SIGKILL)
        wait_for(lambda: r.stats().get("output_restarts", 0) >= 1 and r.stats().get("output_alive"), 25, msg="encoder restarted")
        before = r.stats()["frames_out"]
        wait_for(lambda: r.stats()["frames_out"] > before + 30, 10, msg="frames flowing again")
        assert "output_down" not in r.stats()["alerts"]


@integration
def test_file_source_ends_cleanly(tmp_path):
    clip = make_clip(tmp_path / "c.mp4", seconds=3)
    spec, _ = _spec(tmp_path, [ResolvedSource(str(clip), "file", "c.mp4")], delay_seconds=0.2, loop=False)
    spec.reframe.passthrough = True
    with Runner(spec) as r:
        wait_for(lambda: r.result is not None, 30, msg="engine to finish")
    assert r.result == "ended"
    assert r.stats()["source_has_audio"] is True


@integration
def test_dead_source_shows_slate_and_keeps_running(tmp_path):
    spec, _ = _spec(tmp_path, [ResolvedSource("rtmp://127.0.0.1:1/live/x", "network", "dead")], delay_seconds=0.2, stall_timeout=2.0)
    with Runner(spec) as r:
        wait_for(lambda: r.stats().get("ingest_failures", 0) >= 2, 30, msg="failures counted")
        wait_for(lambda: r.stats().get("frames_out", 0) > 60, 15, msg="slate frames flowing")
        assert r.stats()["health"] in {"no_source", "starting"}
        assert r.thread.is_alive()                               # never crashes; keeps retrying


@integration
def test_failover_to_backup_source(tmp_path):
    clip = make_clip(tmp_path / "b.mp4", seconds=2)
    dead = ResolvedSource("rtmp://127.0.0.1:1/live/x", "network", "dead")
    backup = ResolvedSource(str(clip), "file", "backup.mp4")
    spec, _ = _spec(tmp_path, [dead, backup], delay_seconds=0.2, failover_after=2, loop=True)
    spec.reframe.passthrough = True
    with Runner(spec) as r:
        wait_for(lambda: r.stats().get("failovers", 0) >= 1 and r.stats().get("fps_in", 0) > 20, 40, msg="failover")
        assert r.stats()["active_source"] == "backup.mp4"
        assert "failover" in r.stats()["alerts"]
