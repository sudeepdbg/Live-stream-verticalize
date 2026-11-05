"""Minimal Cloudflare Stream client with retries, back-off and persistent live inputs."""
from __future__ import annotations

import json
import logging
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger("vertical_live.cloudflare")


class CloudflareError(RuntimeError):
    pass


@dataclass
class LiveInput:
    uid: str
    rtmps_url: str
    stream_key: str
    name: str = ""


class CloudflareStream:
    API = "https://api.cloudflare.com/client/v4"

    def __init__(self, account_id: str, api_token: str, customer_code: str, low_latency: bool = False,
                 *, base_url: Optional[str] = None, max_retries: int = 4, timeout: float = 20.0):
        if not (account_id and api_token and customer_code):
            raise CloudflareError("Cloudflare account id, API token and customer code are all required")
        self.account_id = account_id.strip()
        self._token = api_token.strip()
        self.customer_code = customer_code.strip().replace("customer-", "").replace(".cloudflarestream.com", "").strip("/")
        self.low_latency = low_latency
        self.base = (base_url or self.API).rstrip("/")
        self.max_retries, self.timeout = max_retries, timeout

    # -- http ----------------------------------------------------------------
    def _request(self, method: str, path: str, payload: Optional[dict] = None) -> dict[str, Any]:
        url = f"{self.base}{path}"
        data = json.dumps(payload).encode() if payload is not None else None
        last: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=data, method=method, headers={
                "Authorization": f"Bearer {self._token}", "Content-Type": "application/json",
                "User-Agent": "vertical-live/2"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = resp.read().decode()
                    parsed = json.loads(body) if body else {}
                    if parsed.get("success") is False:
                        raise CloudflareError(f"Cloudflare API error: {parsed.get('errors')}")
                    return parsed
            except urllib.error.HTTPError as exc:
                body = exc.read().decode(errors="ignore")
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else min(2 ** attempt, 20)
                    last = exc
                else:
                    raise CloudflareError(f"Cloudflare HTTP {exc.code}: {body[:300]}") from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt >= self.max_retries:
                    raise CloudflareError(f"Cloudflare request failed: {exc}") from exc
                last, delay = exc, min(2 ** attempt, 20)
            time.sleep(delay + random.uniform(0, 0.25))
        raise CloudflareError(f"Cloudflare request failed after retries: {last}")

    # -- live inputs -----------------------------------------------------------
    @staticmethod
    def _to_input(r: dict) -> LiveInput:
        rt = r.get("rtmps") or {}
        return LiveInput(r["uid"], rt.get("url", ""), rt.get("streamKey", ""), (r.get("meta") or {}).get("name", ""))

    def find_live_input(self, name: str) -> Optional[LiveInput]:
        res = self._request("GET", f"/accounts/{self.account_id}/stream/live_inputs")
        items = (res.get("result") or {}).get("liveInputs") or res.get("result") or []
        if isinstance(items, dict):
            items = items.get("liveInputs", [])
        for it in items:
            if (it.get("meta") or {}).get("name") == name:
                full = self._request("GET", f"/accounts/{self.account_id}/stream/live_inputs/{it['uid']}")
                return self._to_input(full["result"])
        return None

    def ensure_live_input(self, name: str) -> LiveInput:
        """Reuse the live input called ``name`` (stable playback URL) or create it."""
        found = self.find_live_input(name)
        if found:
            self.set_enabled(found.uid, True)
            return found
        payload = {"meta": {"name": name}, "recording": {"mode": "automatic", "timeoutSeconds": 0},
                   "preferLowLatency": self.low_latency, "enabled": True}
        res = self._request("POST", f"/accounts/{self.account_id}/stream/live_inputs", payload)
        return self._to_input(res["result"])

    def set_enabled(self, uid: str, enabled: bool) -> None:
        self._request("PUT", f"/accounts/{self.account_id}/stream/live_inputs/{uid}", {"enabled": enabled})

    def delete_live_input(self, uid: str) -> None:
        self._request("DELETE", f"/accounts/{self.account_id}/stream/live_inputs/{uid}")

    def playback_urls(self, uid: str) -> dict[str, str]:
        base = f"https://customer-{self.customer_code}.cloudflarestream.com/{uid}"
        return {
            "hls": f"{base}/manifest/video.m3u8" + ("?protocol=llhls" if self.low_latency else ""),
            "dash": f"{base}/manifest/video.mpd",
            "iframe": f"{base}/iframe?autoplay=true&muted=true&controls=true",
        }
