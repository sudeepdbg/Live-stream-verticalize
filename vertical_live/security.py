"""Input validation for anything that ends up on an ffmpeg command line.

The original app let users type any path or URL straight into ffmpeg, which is a
local-file-read and SSRF primitive (``/etc/passwd``, ``http://169.254.169.254``,
``concat:`` / HLS playlists that pull in other files). This module closes that:

* only an allowlist of URL schemes is accepted;
* hostnames are resolved and rejected unless every address is globally routable
  (override with ``VL_ALLOW_PRIVATE_SOURCES`` for LAN encoders);
* optional host allowlist (``VL_ALLOWED_SOURCE_HOSTS``);
* local paths only inside ``VL_LOCAL_PATH_ROOT`` and only when explicitly enabled;
* ffmpeg is always started with an explicit ``-protocol_whitelist``;
* uploaded containers are checked against a format allowlist (no hls/concat/etc.).
"""
from __future__ import annotations

import fnmatch
import ipaddress
import os
import re
import socket
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from .config import settings

ALLOWED_SCHEMES = {"rtmp", "rtmps", "srt", "rtsp", "rtsps", "http", "https", "udp", "rtp"}
# Protocols ffmpeg may touch for a *network* source. ``file`` is deliberately absent so a
# remote HLS/DASH playlist cannot reference local files.
NETWORK_PROTOCOLS = "tcp,udp,tls,crypto,http,https,rtmp,rtmps,rtp,srt,rtsp,hls,httpproxy"
FILE_PROTOCOLS = "file,crypto"

UPLOAD_EXTENSIONS = {".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".flv", ".ts", ".mts", ".m2ts", ".mxf"}
# ffprobe ``format_name`` tokens we accept for uploaded files.
ALLOWED_FORMATS = {
    "mov", "mp4", "m4a", "3gp", "3g2", "mj2", "matroska", "webm", "avi", "flv", "mpegts", "mpeg", "mxf", "asf", "ogg",
}
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
_CTRL = re.compile(r"[\x00-\x1f\x7f\s]")


class SourceError(ValueError):
    """The requested source is not allowed or malformed."""


@dataclass(frozen=True)
class ResolvedSource:
    uri: str          # what ffmpeg receives after ``-i``
    kind: str         # "file" | "network" | "test"
    label: str = ""   # safe, human-readable name (never contains credentials)

    def to_dict(self) -> dict:
        return {"uri": self.uri, "kind": self.kind, "label": self.label}

    @classmethod
    def from_dict(cls, d: dict) -> "ResolvedSource":
        return cls(d["uri"], d["kind"], d.get("label", ""))


TEST_PATTERN = ResolvedSource("lavfi:test_pattern", "test", "Test pattern")


def safe_name(value: str, default: str = "stream", max_len: int = 80) -> str:
    cleaned = _SAFE_NAME.sub("", os.path.basename(value or "")).strip(".-_")
    return (cleaned or default)[:max_len]


_METADATA_IPS = {"169.254.169.254", "fd00:ec2::254", "100.100.100.200"}


def _ip_ok(ip: ipaddress._BaseAddress) -> bool:
    if str(ip) in _METADATA_IPS:          # cloud instance metadata: never allowed
        return False
    if settings.allow_private_sources:
        return not ip.is_unspecified
    return ip.is_global and not ip.is_multicast


def host_allowed(host: str) -> bool:
    pats = settings.allowed_source_hosts
    return not pats or any(fnmatch.fnmatch(host.lower(), p.lower()) for p in pats)


def validate_url(url: str) -> ResolvedSource:
    url = (url or "").strip()
    if not url or _CTRL.search(url) or url.startswith("-"):
        raise SourceError("URL is empty or contains illegal characters")
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        raise SourceError(f"Scheme '{scheme}' not allowed. Use one of: {', '.join(sorted(ALLOWED_SCHEMES))}")
    host = parts.hostname
    if not host:
        raise SourceError("URL has no host")
    if not host_allowed(host):
        raise SourceError(f"Host '{host}' is not in VL_ALLOWED_SOURCE_HOSTS")
    try:
        infos = socket.getaddrinfo(host, parts.port or 0, proto=socket.IPPROTO_TCP)
    except OSError as exc:
        raise SourceError(f"Cannot resolve host '{host}': {exc}") from exc
    if not infos:
        raise SourceError(f"Cannot resolve host '{host}'")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not _ip_ok(ip):
            raise SourceError(
                f"Host '{host}' resolves to a non-public address ({ip}). "
                "Set VL_ALLOW_PRIVATE_SOURCES=true to allow LAN sources."
            )
    label = f"{scheme}://{host}{parts.path or ''}"
    # Do not echo credentials / query strings in labels.
    return ResolvedSource(url, "network", label[:120])


def validate_local_path(path: str) -> ResolvedSource:
    if not settings.allow_local_paths:
        raise SourceError("Local paths are disabled (set VL_ALLOW_LOCAL_PATHS=true and VL_LOCAL_PATH_ROOT)")
    if not settings.local_path_root:
        raise SourceError("VL_LOCAL_PATH_ROOT must be set to use local paths")
    root = Path(settings.local_path_root).expanduser().resolve()
    p = Path(path).expanduser()
    try:
        real = p.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise SourceError(f"File not found: {path}") from exc
    if root != real and root not in real.parents:
        raise SourceError("Path is outside VL_LOCAL_PATH_ROOT")
    if not real.is_file():
        raise SourceError("Path is not a regular file")
    if real.suffix.lower() not in UPLOAD_EXTENSIONS:
        raise SourceError(f"Unsupported file extension '{real.suffix}'")
    return ResolvedSource(str(real), "file", real.name)


def check_container(format_name: str) -> None:
    """Reject containers that can reference other resources (hls, concat, ...)."""
    tokens = {t.strip() for t in (format_name or "").split(",") if t.strip()}
    if not tokens or not tokens <= ALLOWED_FORMATS:
        raise SourceError(f"Container format '{format_name}' is not allowed")


def protocol_whitelist(src: ResolvedSource) -> str:
    return FILE_PROTOCOLS if src.kind == "file" else NETWORK_PROTOCOLS


def check_upload_name(filename: str) -> str:
    name = safe_name(filename, "upload")
    ext = Path(name).suffix.lower()
    if ext not in UPLOAD_EXTENSIONS:
        raise SourceError(f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(UPLOAD_EXTENSIONS))}")
    return name
