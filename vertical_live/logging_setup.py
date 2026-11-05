"""Logging with secret redaction and optional JSON output (for cloud log pipelines)."""
from __future__ import annotations

import json
import logging
import re
import sys
import time

_PATTERNS = [
    # rtmp(s)://host/app/<stream-key>  -> keep host/app, hide the key
    (re.compile(r"(rtmps?://[^\s/]+/[^\s/]+/)[^\s/?]+"), r"\1<redacted>"),
    # user:password@host
    (re.compile(r"(?i)((?:rtmps?|srt|rtsps?|https?)://)[^/\s:@]+:[^/\s@]+@"), r"\1<redacted>@"),
    (re.compile(r"(?i)\b(api[_-]?token|token|key|sig|signature|access_token|passphrase|password|pass|pwd)=([^&\s]+)"), r"\1=<redacted>"),
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1<redacted>"),
]


def redact(text: str) -> str:
    if not text:
        return text
    out = str(text)
    for rx, repl in _PATTERNS:
        out = rx.sub(repl, out)
    return out


class RedactFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            record.msg = redact(record.getMessage())
            record.args = ()
        except Exception:
            pass
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for k in ("session", "component"):
            if hasattr(record, k):
                payload[k] = getattr(record, k)
        if record.exc_info:
            payload["exc"] = redact(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(level: str = "INFO", fmt: str = "text", stream=None) -> None:
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.addFilter(RedactFilter())
    handler.setFormatter(
        JsonFormatter() if fmt == "json" else logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    )
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
