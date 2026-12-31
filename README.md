# Vertical Live

Turns 16:9 video into 9:16 vertical video, live or offline, for sports, news and VOD.
It follows the action (ball and motion), keeps scoreboards and lower-thirds, can switch to a
faces layout for panel shows, and pushes the result to a local HLS preview, Cloudflare Stream or
any RTMP/RTMPS server.

It is a normal Python service (FastAPI + a plain web console). 

## Requirements

- Python 3.10+
- FFmpeg 5.1+ with `libx264`, `aac` and `rtmps` support (`ffmpeg` and `ffprobe` on PATH)
- Optional: an NVIDIA GPU and an ffmpeg build with NVENC (`VL_ENCODER=h264_nvenc`)

```bash
# Ubuntu/Debian             macOS                 Windows
sudo apt-get install -y ffmpeg    brew install ffmpeg    download from ffmpeg.org, add bin/ to PATH
```

## Quick start (local, no cloud account)

```bash
git clone https://github.com/sudeepdbg/Live-stream-verticalize.git && cd Live-stream-verticalize
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m vertical_live doctor                       # checks ffmpeg, codecs, OpenCV
python -m vertical_live serve                        # http://127.0.0.1:8080
```

The default install uses classical computer vision and CPU encoding. To enable
the optional YOLO/MediaPipe detectors, install `requirements-ml.txt` as well;
model weights are not downloaded automatically and must be configured with
`VL_YOLO_MODEL`.

Open the console, choose **Test pattern** and **Local preview**, then **Go live**. You should see a
vertical stream within a few seconds. Then try a real source: upload a file, or paste an
`srt://`, `rtmp://`, `rtsp://` or HTTP(S) HLS URL.

## Docker

```bash
cp .env.example .env          # set VL_API_KEYS at minimum
docker compose up --build
```

The compose file forces `VL_HOST=0.0.0.0` and `VL_DATA_DIR=/data` inside the container, so the app refuses to start without `VL_API_KEYS`.
Put a TLS reverse proxy (Caddy, nginx, a cloud load balancer) in front. The Dockerfile and the
templates in `deploy/` (Kubernetes, systemd) were written but not built or applied by the author:
build and test them in your environment first.

## Using it

**Sources:** test pattern, uploaded file, live URL (RTMP, RTMPS, SRT, RTSP, HTTP(S), UDP), plus an
optional backup URL used if the primary fails.

**Destinations:** local HLS preview (served by this app at `/hls/<id>/index.m3u8`), Cloudflare
Stream (credentials come from server environment variables only), or any RTMP(S) server.

**Modes:** follow the action with ball tracking (sports), motion only, news panel (faces),
or fill-frame only for content that is already vertical.

**Library:** upload a video, then "Make vertical master" to render a finished 9:16 MP4 in one
H.264 pass with the original audio. Stream the master later as a loop.

### Recommended settings

| Use | Delay | Mode | Notes |
|---|---|---|---|
| Live sport | 0.2 - 0.5 s | Follow the action (ball + motion) | 540x960; keep scoreboard bars on; raise analysis stride if "Reframe p95" exceeds 80 ms |
| News / talk show | 0.5 - 1.0 s | News panel | Up to 4 faces |
| Already vertical master | 0.2 s | Fill frame only | Skips computer vision |
| 25/50 Hz (PAL) sources | - | - | Set frame rate to 25 or 50; the default is 30 |

## Configuration

All settings are environment variables. See `.env.example`.

| Variable | Meaning |
|---|---|
| `VL_HOST`, `VL_PORT` | Bind address (default `127.0.0.1:8080`) |
| `VL_API_KEYS` | Comma-separated keys. Required for any non-loopback bind |
| `VL_INSECURE_NO_AUTH` | Explicitly allow an unauthenticated non-loopback bind; avoid this outside isolated testing |
| `VL_CORS_ORIGINS` | Optional comma-separated browser origins allowed by CORS |
| `VL_DATA_DIR` | Uploads, HLS output, logs, saved sessions (default `./data`) |
| `VL_MAX_SESSIONS` | Concurrent workers (default: CPU cores / 2) |
| `VL_MAX_UPLOAD_MB`, `VL_MEDIA_TTL_HOURS` | Upload cap and automatic cleanup age |
| `VL_ALLOW_PRIVATE_SOURCES` | Allow LAN/private sources (cloud metadata addresses stay blocked) |
| `VL_ALLOWED_SOURCE_HOSTS` | Host allowlist, e.g. `*.mybroadcaster.com` |
| `VL_ALLOW_LOCAL_PATHS`, `VL_LOCAL_PATH_ROOT` | Allow server-side file paths, restricted to one folder |
| `VL_CF_ACCOUNT_ID`, `VL_CF_API_TOKEN`, `VL_CF_CUSTOMER_CODE` | Cloudflare Stream (use a Stream-only token) |
| `VL_CF_LOW_LATENCY` | Prefer LL-HLS on Cloudflare |
| `VL_ENCODER`, `VL_X264_PRESET` | `libx264` (default), `h264_nvenc`, `h264_videotoolbox`; x264 preset |
| `VL_FFMPEG`, `VL_FFPROBE` | Executable names or paths for FFmpeg and ffprobe |
| `VL_RENDER_MAX_HEIGHT` | Max height of frames decoded into Python (default 1080) |
| `VL_YOLO_MODEL`, `VL_YOLO_DEVICE` | Optional YOLO weights path and device. Weights are never downloaded automatically |
| `VL_ALERT_WEBHOOK` | URL that receives alert JSON (POST) |
| `VL_AUTO_RESUME` | Restart streams that were running before a restart (default true) |
| `VL_LOG_LEVEL`, `VL_LOG_FORMAT` | `INFO`, `text` or `json` |
| `VL_PUBLIC_BASE_URL` | Base for links returned by the API when behind a proxy |

## HTTP API

Interactive docs at `/api/docs`. Send `Authorization: Bearer <key>` (or `X-API-Key`).
When no keys are configured on a loopback bind, API authentication is disabled.

```bash
curl -X POST localhost:8080/api/sessions -H 'Authorization: Bearer KEY' -H 'content-type: application/json' -d '{
  "name": "match-night",
  "sources": [{"kind":"url","url":"srt://encoder.example.com:9000?mode=caller"},
              {"kind":"url","url":"rtmp://backup.example.com/live/key"}],
  "sink": {"type":"cloudflare","channel":"match-night"},
  "reframe": {"target_width":540, "sport_profile":"soccer"},
  "delay_seconds": 0.4
}'
```

| Endpoint | Purpose |
|---|---|
| `GET /api/config` | Runtime capabilities and configured limits |
| `POST /api/uploads?filename=x.mp4` (raw body) | Upload a video |
| `POST /api/probe` | Check that a source is reachable |
| `POST /api/sessions`, `GET /api/sessions[/id]` | Start / inspect streams |
| `POST /api/sessions/{id}/stop`, `/start`, `DELETE /api/sessions/{id}` | Control streams |
| `POST /api/renders`, `GET /api/renders[/id]` | Render and inspect a vertical master |
| `GET /api/media`, `/api/media/{id}/download` | Library |
| `GET /metrics`, `/healthz`, `/readyz` | Prometheus metrics, liveness, readiness |

## How it works

```
source ──► ingest ffmpeg ──► video (raw frames) ──► reframe (analysis small, crop from full-res)
 (one input,      │                                      │
  one clock)      └──► audio (PCM, local socket) ────────┤
                                                         ▼
                              fixed playout delay: video and audio leave together
                                                         ▼
                              output ffmpeg (supervised, auto-restart) ──► HLS / Cloudflare / RTMP
```

- One OS process per stream (`python -m vertical_live.worker`), supervised by the API process.
  A crash restarts only that stream.
- The output clock never stalls: if the source drops you get a slate and silence, then recovery.
- With backup sources, the stream switches after `failover_after` consecutive failures.

## Operations

- **Health:** `healthy`, `starting`, `no_source`, `output_down`, `output_fps_low`, `processing_slow`.
- **Alerts:** `black_video`, `frozen_video`, `silent_audio`, `failover`, `output_down`
  (shown in the console, exported as `vl_alert_active`, optionally POSTed to `VL_ALERT_WEBHOOK`).
- **Metrics:** per-stream fps, latency, drops, restarts, CPU and memory at `/metrics`.
- **Logs:** one rotating, secret-redacted log per stream in `data/logs/`.
- **Capacity:** plan roughly 1-2 vCPU per 540x960 stream and benchmark on your hardware.
  Use `VL_ENCODER=h264_nvenc` to move encoding to a GPU.

## Security model

- Sources: only allowlisted URL schemes; hostnames must resolve to public addresses unless you opt in;
  ffmpeg always runs with an explicit `-protocol_whitelist`; local paths are off by default and jailed.
- Uploads: extension and container allowlist, size cap, automatic expiry.
- API: key authentication, constant-time compare, strict CSP, no credentials in the browser.
- HLS preview URLs contain a 128-bit random id and are not otherwise authenticated.
- RTMP stream keys appear in the ffmpeg command line of that stream's process. Do not share a host
  with untrusted users, or restrict `/proc` visibility (`hidepid=2`).
- HTTP redirects and DNS changes after validation are not re-checked. For strict environments also
  restrict outbound network access.
- Saved sessions (`data/state.json`, mode 0600) can contain an RTMP stream key.

## Known limits

- Captions (CEA-608/708), SCTE-35 markers and multiple audio tracks are not passed through,
  because frames are decoded and re-encoded.
- One host per instance. Scaling beyond one machine needs shared state (not included).
- Ball tracking is classical computer vision unless you provide YOLO weights; accuracy varies by sport and camera.
- Audio/video alignment is within tens of milliseconds, not frame-exact.
- Tested on Linux only.

## Tests

```bash
pip install -r requirements-dev.txt
pytest                       # needs ffmpeg; integration tests start real streams (~2 minutes)
```

The suite also exercises source validation, media processing, API behavior,
and Cloudflare integration behavior using mocked network calls where
appropriate.

## Migrating from the Streamlit version

`app.py` and `backend.py` are replaced by the `vertical_live` package. The reframing logic is ported
(`vertical_live/vision.py`) with the crop now cut from full resolution. Cloudflare credentials move
from the UI to environment variables.
