import os

import pytest
from fastapi.testclient import TestClient

from conftest import integration
from helpers import make_clip, wait_for

from vertical_live.api import create_app
from vertical_live.config import settings


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as c:
        yield c


def test_health_is_open_but_api_needs_key(client, monkeypatch):
    monkeypatch.setattr(settings, "api_keys", ("s3cret",))
    assert client.get("/healthz").status_code == 200
    assert client.get("/api/sessions").status_code == 401
    assert client.get("/metrics").status_code == 401
    assert client.get("/api/sessions", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/sessions", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert client.get("/api/sessions", headers={"X-API-Key": "s3cret"}).status_code == 200


def test_ui_and_headers(client):
    r = client.get("/")
    assert r.status_code == 200 and "Vertical Live" in r.text
    assert "script-src 'self'" in r.headers["content-security-policy"]
    assert client.get("/static/vendor/hls.min.js").status_code == 200


def test_ssrf_and_local_file_rejected(client):
    for src in ({"kind": "url", "url": "file:///etc/passwd"}, {"kind": "url", "url": "http://169.254.169.254/"},
                {"kind": "url", "url": "rtmp://127.0.0.1/live/x"}, {"kind": "path", "path": "/etc/passwd"}, {"kind": "media", "id": "../../etc"}):
        r = client.post("/api/probe", json={"source": src})
        assert r.status_code in (400, 404), (src, r.status_code)
    r = client.post("/api/sessions", json={"sources": [{"kind": "url", "url": "file:///etc/passwd"}]})
    assert r.status_code == 400
    assert client.get("/api/sessions").json() == []              # nothing was created


def test_validation_errors(client):
    assert client.post("/api/sessions", json={"sources": []}).status_code == 422
    assert client.post("/api/sessions", json={"sources": [{"kind": "test_pattern"}], "delay_seconds": 50}).status_code == 422
    assert client.post("/api/sessions", json={"sources": [{"kind": "test_pattern"}], "sink": {"type": "cloudflare"}}).status_code == 400   # not configured


@integration
def test_upload_rejects_bad_files(client):
    assert client.post("/api/uploads", params={"filename": "x.exe"}, content=b"MZ").status_code == 400
    assert client.post("/api/uploads", params={"filename": "x.mp4"}, content=b"not video").status_code == 400
    assert client.post("/api/uploads", params={"filename": "x.mp4"}, content=b"#EXTM3U\n/etc/passwd\n").status_code == 400
    assert client.get("/api/media").json() == []


@integration
def test_upload_size_limit(client, monkeypatch):
    monkeypatch.setattr(settings, "max_upload_mb", 1)
    r = client.post("/api/uploads", params={"filename": "big.mp4"}, content=b"0" * (2 * 1024 * 1024))
    assert r.status_code == 413
    assert client.get("/api/media").json() == []                 # partial file cleaned up


@integration
def test_upload_render_and_stream_flow(client, tmp_path):
    clip = make_clip(tmp_path / "in.mp4", seconds=2, size="1280x720")
    up = client.post("/api/uploads", params={"filename": "in.mp4"}, content=clip.read_bytes())
    assert up.status_code == 200 and up.json()["probe"]["width"] == 1280
    mid = up.json()["id"]

    job = client.post("/api/renders", json={"source": {"kind": "media", "id": mid}, "reframe": {"ball_tracking": False}}).json()
    done = wait_for(lambda: (lambda d: d if d["status"] in ("done", "failed") else None)(client.get(f"/api/renders/{job['id']}").json()), 60, msg="render")
    assert done["status"] == "done", done["error"]
    master = client.get(f"/api/media/{done['result_media_id']}/download")
    out = tmp_path / "master.mp4"
    out.write_bytes(master.content)
    from helpers import ffprobe_streams
    kinds = {s["codec_type"]: s for s in ffprobe_streams(out)}
    assert (kinds["video"]["width"], kinds["video"]["height"]) == (540, 960) and kinds["video"]["codec_name"] == "h264"
    assert "audio" in kinds                                      # the old VOD path dropped audio


@integration
def test_session_lifecycle_metrics_and_cleanup(client):
    r = client.post("/api/sessions", json={"name": "Match night", "sources": [{"kind": "test_pattern"}], "sink": {"type": "hls_local"},
                                           "reframe": {"ball_tracking": False}})
    assert r.status_code == 201
    sid = r.json()["id"]
    assert "stream_key" not in str(r.json()["request"]["sink"]) or r.json()["request"]["sink"].get("stream_key") in (None, "<redacted>")
    s = wait_for(lambda: (lambda d: d if d["status"] == "running" and d["stats"].get("health") == "healthy" and d["stats"].get("fps_out", 0) > 25 else None)(
        client.get(f"/api/sessions/{sid}").json()), 40, msg="healthy stream")
    assert s["playback"]["hls"].endswith("index.m3u8")
    pl = wait_for(lambda: (lambda x: x if x.status_code == 200 else None)(client.get(s["playback"]["hls"])), 15, msg="playlist")
    assert "#EXTM3U" in pl.text and pl.headers["cache-control"] == "no-store"
    m = client.get("/metrics").text
    assert f'session="{sid}"' in m and "vl_fps_out" in m
    stopped = client.post(f"/api/sessions/{sid}/stop").json()
    assert stopped["status"] == "stopped"
    restarted = client.post(f"/api/sessions/{sid}/start").json()
    assert restarted["desired"] == "running"
    assert client.delete(f"/api/sessions/{sid}").status_code == 200
    assert not (settings.hls_dir / sid).exists()
    assert client.get(f"/api/sessions/{sid}").status_code == 404
    wait_for(lambda: os.system("pgrep -f '[v]ertical_live.worker' >/dev/null") != 0, 15, msg="worker gone")


@integration
def test_capacity_limit(client, monkeypatch):
    monkeypatch.setattr(settings, "max_sessions", 1)
    body = {"sources": [{"kind": "test_pattern"}], "reframe": {"ball_tracking": False}}
    a = client.post("/api/sessions", json=body)
    assert a.status_code == 201
    assert client.post("/api/sessions", json=body).status_code == 429
    client.delete(f"/api/sessions/{a.json()['id']}")


@integration
def test_state_file_is_private_and_hides_nothing_needed(client):
    a = client.post("/api/sessions", json={"sources": [{"kind": "test_pattern"}], "sink": {"type": "hls_local"}, "reframe": {"ball_tracking": False}}).json()
    assert settings.state_file.exists()
    assert oct(settings.state_file.stat().st_mode & 0o777) == "0o600"
    client.delete(f"/api/sessions/{a['id']}")
