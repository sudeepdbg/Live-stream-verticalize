import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from vertical_live.cloudflare import CloudflareError, CloudflareStream


class _Fake(BaseHTTPRequestHandler):
    inputs: dict = {}
    calls: list = []
    throttle = 0

    def log_message(self, *a):
        pass

    def _send(self, code, body, headers=None):
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _body(self):
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n)) if n else {}

    def do_GET(self):
        _Fake.calls.append(("GET", self.path))
        if _Fake.throttle > 0:
            _Fake.throttle -= 1
            return self._send(429, {"success": False}, {"Retry-After": "0"})
        if self.path.endswith("/live_inputs"):
            return self._send(200, {"success": True, "result": {"liveInputs": [{"uid": u, "meta": v["meta"]} for u, v in _Fake.inputs.items()]}})
        uid = self.path.rsplit("/", 1)[1]
        self._send(200, {"success": True, "result": _Fake.inputs[uid]})

    def do_POST(self):
        body = self._body()
        _Fake.calls.append(("POST", self.path))
        uid = f"uid{len(_Fake.inputs) + 1}"
        _Fake.inputs[uid] = {"uid": uid, "meta": body["meta"], "rtmps": {"url": "rtmps://live.fake:443/live/", "streamKey": "KEY-" + uid}}
        self._send(200, {"success": True, "result": _Fake.inputs[uid]})

    def do_PUT(self):
        _Fake.calls.append(("PUT", self.path, self._body()))
        self._send(200, {"success": True, "result": {}})

    def do_DELETE(self):
        _Fake.calls.append(("DELETE", self.path))
        self._send(403, {"success": False, "errors": [{"message": "nope"}]})


@pytest.fixture()
def cf():
    _Fake.inputs, _Fake.calls, _Fake.throttle = {}, [], 0
    srv = HTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield CloudflareStream("acct", "tok", "customer-abc123.cloudflarestream.com", base_url=f"http://127.0.0.1:{srv.server_port}", max_retries=3)
    srv.shutdown()


def test_customer_code_normalised(cf):
    assert cf.customer_code == "abc123"
    assert cf.playback_urls("u1")["hls"] == "https://customer-abc123.cloudflarestream.com/u1/manifest/video.m3u8"


def test_live_input_is_reused_not_recreated(cf):
    a = cf.ensure_live_input("match-night")
    b = cf.ensure_live_input("match-night")
    assert a.uid == b.uid and a.stream_key == b.stream_key
    assert sum(1 for c in _Fake.calls if c[0] == "POST") == 1          # old code created a new input every start
    assert cf.ensure_live_input("other").uid != a.uid


def test_retries_on_429(cf):
    _Fake.throttle = 2
    assert cf.ensure_live_input("x").uid


def test_http_error_surfaces(cf):
    with pytest.raises(CloudflareError):
        cf.delete_live_input("uid1")


def test_requires_all_credentials():
    with pytest.raises(CloudflareError):
        CloudflareStream("", "t", "c")
