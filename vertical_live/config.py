"""Runtime configuration, read once from ``VL_*`` environment variables.

Everything an operator may need to change between a laptop, a container and a
cloud deployment lives here, so no code edits are required to deploy.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path


def _bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    return default if v is None or v == "" else v.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "") or default)
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "") or default)
    except ValueError:
        return default


def _list(name: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in (os.getenv(name) or "").split(",") if x.strip())


@dataclass
class Settings:
    # --- server -------------------------------------------------------------
    host: str = "127.0.0.1"
    port: int = 8080
    api_keys: tuple[str, ...] = ()
    insecure_no_auth: bool = False          # allow non-loopback bind without API key (not recommended)
    cors_origins: tuple[str, ...] = ()
    # --- storage ------------------------------------------------------------
    data_dir: Path = field(default_factory=lambda: Path("./data"))
    max_upload_mb: int = 2048
    media_ttl_hours: int = 24
    # --- capacity -----------------------------------------------------------
    max_sessions: int = 2
    # --- source security ----------------------------------------------------
    allow_private_sources: bool = False     # allow RFC1918/loopback/multicast hosts (LAN encoders)
    allowed_source_hosts: tuple[str, ...] = ()   # fnmatch patterns; empty = any public host
    allow_local_paths: bool = False
    local_path_root: str = ""               # required when allow_local_paths is true
    # --- Cloudflare Stream (server-side credentials only) -------------------
    cf_account_id: str = ""
    cf_api_token: str = ""
    cf_customer_code: str = ""
    cf_low_latency: bool = False
    # --- media --------------------------------------------------------------
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    render_max_height: int = 1080           # max height of frames piped into Python
    encoder: str = "libx264"                # libx264 | h264_nvenc | h264_videotoolbox
    x264_preset: str = "veryfast"
    yolo_model: str = ""                    # path to YOLO weights; empty disables
    yolo_device: str = "cpu"
    # --- operations ---------------------------------------------------------
    log_level: str = "INFO"
    log_format: str = "text"                # text | json
    auto_resume: bool = True
    alert_webhook: str = ""
    public_base_url: str = ""               # used in links returned by the API (behind a proxy)
    worker_max_fast_failures: int = 8

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            host=os.getenv("VL_HOST", "127.0.0.1"),
            port=_int("VL_PORT", 8080),
            api_keys=_list("VL_API_KEYS"),
            insecure_no_auth=_bool("VL_INSECURE_NO_AUTH", False),
            cors_origins=_list("VL_CORS_ORIGINS"),
            data_dir=Path(os.getenv("VL_DATA_DIR", "./data")).expanduser(),
            max_upload_mb=_int("VL_MAX_UPLOAD_MB", 2048),
            media_ttl_hours=_int("VL_MEDIA_TTL_HOURS", 24),
            max_sessions=_int("VL_MAX_SESSIONS", max(1, (os.cpu_count() or 2) // 2)),
            allow_private_sources=_bool("VL_ALLOW_PRIVATE_SOURCES", False),
            allowed_source_hosts=_list("VL_ALLOWED_SOURCE_HOSTS"),
            allow_local_paths=_bool("VL_ALLOW_LOCAL_PATHS", False),
            local_path_root=os.getenv("VL_LOCAL_PATH_ROOT", ""),
            cf_account_id=os.getenv("VL_CF_ACCOUNT_ID", os.getenv("CLOUDFLARE_ACCOUNT_ID", "")),
            cf_api_token=os.getenv("VL_CF_API_TOKEN", os.getenv("CLOUDFLARE_STREAM_API_TOKEN", "")),
            cf_customer_code=os.getenv("VL_CF_CUSTOMER_CODE", os.getenv("CLOUDFLARE_STREAM_CUSTOMER_CODE", "")),
            cf_low_latency=_bool("VL_CF_LOW_LATENCY", False),
            ffmpeg_bin=os.getenv("VL_FFMPEG", "ffmpeg"),
            ffprobe_bin=os.getenv("VL_FFPROBE", "ffprobe"),
            render_max_height=_int("VL_RENDER_MAX_HEIGHT", 1080),
            encoder=os.getenv("VL_ENCODER", "libx264"),
            x264_preset=os.getenv("VL_X264_PRESET", "veryfast"),
            yolo_model=os.getenv("VL_YOLO_MODEL", ""),
            yolo_device=os.getenv("VL_YOLO_DEVICE", "cpu"),
            log_level=os.getenv("VL_LOG_LEVEL", "INFO").upper(),
            log_format=os.getenv("VL_LOG_FORMAT", "text").lower(),
            auto_resume=_bool("VL_AUTO_RESUME", True),
            alert_webhook=os.getenv("VL_ALERT_WEBHOOK", ""),
            public_base_url=os.getenv("VL_PUBLIC_BASE_URL", "").rstrip("/"),
            worker_max_fast_failures=_int("VL_WORKER_MAX_FAST_FAILURES", 8),
        )

    # --- derived ------------------------------------------------------------
    @property
    def cf_configured(self) -> bool:
        return bool(self.cf_account_id and self.cf_api_token and self.cf_customer_code)

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"

    @property
    def hls_dir(self) -> Path:
        return self.data_dir / "hls"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def state_file(self) -> Path:
        return self.data_dir / "state.json"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.media_dir, self.hls_dir, self.logs_dir):
            d.mkdir(parents=True, exist_ok=True)

    def ffmpeg_available(self) -> bool:
        return bool(shutil.which(self.ffmpeg_bin) and shutil.which(self.ffprobe_bin))

    def is_loopback_host(self) -> bool:
        return self.host in {"127.0.0.1", "localhost", "::1"}


settings = Settings.from_env()
