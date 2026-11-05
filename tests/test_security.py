import socket

import pytest

from vertical_live import security as S
from vertical_live.config import settings
from vertical_live.logging_setup import redact


def _fake_dns(monkeypatch, ip):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(socket.AF_INET, 0, 0, "", (ip, 0))])


@pytest.mark.parametrize("url", [
    "file:///etc/passwd", "ftp://example.com/x", "concat:a|b", "-i evil", "rtmp://host/app\nINJECT", "", "   ",
    "gopher://x", "data:text/plain;base64,AAAA",
])
def test_rejects_bad_urls(url):
    with pytest.raises(S.SourceError):
        S.validate_url(url)


@pytest.mark.parametrize("ip", ["127.0.0.1", "10.1.2.3", "192.168.0.5", "169.254.169.254", "172.16.0.9", "0.0.0.0", "100.100.100.200"])
def test_blocks_non_public_hosts(monkeypatch, ip):
    _fake_dns(monkeypatch, ip)
    with pytest.raises(S.SourceError):
        S.validate_url("rtmp://encoder.example.com/live/key")


def test_allows_public_host(monkeypatch):
    _fake_dns(monkeypatch, "93.184.216.34")
    src = S.validate_url("srt://encoder.example.com:9000?mode=caller&passphrase=secret")
    assert src.kind == "network"
    assert "secret" not in src.label            # labels never carry credentials/query


def test_private_allowed_only_when_enabled_but_metadata_never(monkeypatch):
    monkeypatch.setattr(settings, "allow_private_sources", True)
    _fake_dns(monkeypatch, "192.168.1.20")
    assert S.validate_url("rtmp://lan-encoder/live/x").kind == "network"
    _fake_dns(monkeypatch, "169.254.169.254")
    with pytest.raises(S.SourceError):
        S.validate_url("http://metadata.internal/")


def test_host_allowlist(monkeypatch):
    _fake_dns(monkeypatch, "93.184.216.34")
    monkeypatch.setattr(settings, "allowed_source_hosts", ("*.broadcaster.com",))
    S.validate_url("rtmp://ingest.broadcaster.com/live/x")
    with pytest.raises(S.SourceError):
        S.validate_url("rtmp://evil.example.org/live/x")


def test_local_paths_disabled_by_default(tmp_path):
    f = tmp_path / "a.mp4"
    f.write_bytes(b"x")
    with pytest.raises(S.SourceError):
        S.validate_local_path(str(f))


def test_local_path_jail(monkeypatch, tmp_path):
    root = tmp_path / "media"
    root.mkdir()
    ok = root / "match.mp4"
    ok.write_bytes(b"x")
    outside = tmp_path / "secret.mp4"
    outside.write_bytes(b"x")
    (root / "link.mp4").symlink_to(outside)
    monkeypatch.setattr(settings, "allow_local_paths", True)
    monkeypatch.setattr(settings, "local_path_root", str(root))
    assert S.validate_local_path(str(ok)).kind == "file"
    for bad in (str(outside), str(root / ".." / "secret.mp4"), str(root / "link.mp4"), "/etc/passwd"):
        with pytest.raises(S.SourceError):
            S.validate_local_path(bad)


@pytest.mark.parametrize("fmt,ok", [("mov,mp4,m4a,3gp,3g2,mj2", True), ("matroska,webm", True), ("mpegts", True), ("avi", True),
                                    ("hls", False), ("concat", False), ("mpegts,hls", False), ("", False), ("image2", False)])
def test_container_allowlist(fmt, ok):
    if ok:
        S.check_container(fmt)
    else:
        with pytest.raises(S.SourceError):
            S.check_container(fmt)


def test_protocol_whitelists_never_mix():
    net = S.protocol_whitelist(S.ResolvedSource("rtmp://x/y", "network"))
    fil = S.protocol_whitelist(S.ResolvedSource("/a.mp4", "file"))
    assert "file" not in net.split(",")         # a remote playlist can't pull local files
    assert "http" not in fil.split(",")


def test_upload_name_checks():
    assert S.check_upload_name("../../etc/Match Day.MP4") == "MatchDay.MP4"
    with pytest.raises(S.SourceError):
        S.check_upload_name("x.sh")


def test_redaction():
    out = redact("ffmpeg -i rtmps://live.example.com:443/live/SECRETKEY123 -x https://u:pw@h/p?token=abc&x=1 Authorization: Bearer abcdefghijklmnop")
    for leaked in ("SECRETKEY123", ":pw@", "token=abc", "abcdefghijklmnop"):
        assert leaked not in out
