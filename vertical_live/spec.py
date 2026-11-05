"""Pydantic models shared by the API, the manager and the worker processes."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

TARGET_WIDTHS = (360, 540, 720, 1080)


def target_height(width: int) -> int:
    h = int(round(width * 16 / 9))
    return h - h % 2


class SourceRef(BaseModel):
    """A user-facing source reference. Resolved server-side into a safe ffmpeg input."""
    kind: Literal["media", "url", "path", "test_pattern"]
    id: Optional[str] = Field(None, max_length=64, description="media id (kind=media)")
    url: Optional[str] = Field(None, max_length=2048, description="rtmp/rtmps/srt/rtsp/http(s)/udp (kind=url)")
    path: Optional[str] = Field(None, max_length=1024, description="file inside VL_LOCAL_PATH_ROOT (kind=path)")

    @model_validator(mode="after")
    def _check(self):
        need = {"media": self.id, "url": self.url, "path": self.path}.get(self.kind, "ok")
        if not need:
            raise ValueError(f"'{self.kind}' source requires its matching field")
        return self


class SinkRef(BaseModel):
    type: Literal["hls_local", "cloudflare", "rtmp"] = "hls_local"
    channel: Optional[str] = Field(None, max_length=80, description="Cloudflare live-input name (reused across runs)")
    url: Optional[str] = Field(None, max_length=2048, description="rtmp(s):// ingest URL (type=rtmp)")
    stream_key: Optional[str] = Field(None, max_length=512)
    # Only honoured if the server sets VL_ALLOW_CLIENT_CREDENTIALS-style override; kept off by default.

    @model_validator(mode="after")
    def _check(self):
        if self.type == "rtmp" and not self.url:
            raise ValueError("rtmp sink requires 'url'")
        return self


class ReframeParams(BaseModel):
    target_width: Literal[360, 540, 720, 1080] = 540
    smooth_strength: float = Field(0.975, ge=0.90, le=0.995)
    analysis_stride: int = Field(6, ge=1, le=10)
    deadzone_ratio: float = Field(0.05, ge=0.02, le=0.10)
    max_pan_ratio: float = Field(0.012, ge=0.005, le=0.03)
    sport_profile: Literal["auto", "soccer", "basketball", "cricket"] = "auto"
    ball_tracking: bool = True
    overlay_composite: bool = True
    preserve_bottom_overlay: bool = True
    panel_mode: bool = False
    panel_max_faces: int = Field(4, ge=1, le=4)
    panel_detection_stride: int = Field(3, ge=1, le=8)
    panel_gap: int = Field(4, ge=0, le=16)
    auto_mode: bool = False
    # Straight 16:9 -> 9:16 resize without any computer vision (e.g. already-vertical masters).
    passthrough: bool = False


class SessionCreate(BaseModel):
    name: str = Field("stream", min_length=1, max_length=80)
    sources: list[SourceRef] = Field(..., min_length=1, max_length=3, description="primary first, then backups")
    sink: SinkRef = SinkRef()
    reframe: ReframeParams = ReframeParams()
    delay_seconds: float = Field(0.4, ge=0.0, le=2.0, description="fixed playout delay; gives the tracker time to work and keeps A/V locked")
    output_fps: Optional[int] = Field(None, ge=24, le=60)
    loop: bool = Field(False, description="loop file sources (ignored for live network sources)")
    bitrate_kbps: int = Field(3500, ge=500, le=12000)
    normalize_loudness: bool = False
    slate_text: str = Field("Reconnecting...", max_length=60)
    max_runtime_seconds: int = Field(0, ge=0, le=7 * 24 * 3600, description="0 = unlimited")
    failover_after: int = Field(3, ge=1, le=20, description="consecutive source failures before switching to the backup")

    @field_validator("name")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()


class RenderCreate(BaseModel):
    source: SourceRef
    reframe: ReframeParams = ReframeParams()
    crf: int = Field(20, ge=14, le=30)


class ProbeRequest(BaseModel):
    source: SourceRef


class OutputSpec(BaseModel):
    type: Literal["rtmp", "hls"]
    url: str = ""          # full ingest URL including key (never logged unredacted)
    hls_dir: str = ""


class WorkerSpec(BaseModel):
    """Fully resolved job description sent to a worker process over stdin."""
    mode: Literal["live", "render"] = "live"
    session_id: str
    name: str = "stream"
    sources: list[dict]                       # list of ResolvedSource.to_dict()
    output: Optional[OutputSpec] = None       # live
    output_path: str = ""                     # render
    loop: bool = False
    reframe: ReframeParams = ReframeParams()
    delay_seconds: float = 0.4
    output_fps: Optional[int] = None
    bitrate_kbps: int = 3500
    normalize_loudness: bool = False
    slate_text: str = "Reconnecting..."
    failover_after: int = 3
    crf: int = 20
    # tuning knobs (kept here so tests can shorten them)
    stall_timeout: float = 6.0
    black_seconds: float = 6.0
    freeze_seconds: float = 12.0
    silence_seconds: float = 15.0
    max_runtime_seconds: int = 0
