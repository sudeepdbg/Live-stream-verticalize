"""HTTP API + web console. Framework-neutral media engine underneath; this is just the front door."""
from __future__ import annotations

import hmac
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, media as media_mod
from .cloudflare import CloudflareError
from .config import settings
from .manager import CapacityError, Manager, NotFound
from .security import SourceError, check_upload_name
from .spec import ProbeRequest, RenderCreate, SessionCreate, TARGET_WIDTHS

logger = logging.getLogger("vertical_live.api")
STATIC = Path(__file__).parent / "static"

CSP = ("default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self'; "
       "connect-src 'self' https://*.cloudflarestream.com; media-src 'self' blob: https://*.cloudflarestream.com; "
       "frame-src https://*.cloudflarestream.com; worker-src 'self' blob:; frame-ancestors 'self'")


class HLSFiles(StaticFiles):
    """Serve HLS output with live-friendly caching headers."""

    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-store" if path.endswith(".m3u8") else "public, max-age=30"
        resp.headers["Access-Control-Allow-Origin"] = "*" if not settings.cors_origins else resp.headers.get("Access-Control-Allow-Origin", "")
        return resp


def create_app() -> FastAPI:
    settings.ensure_dirs()
    mgr = Manager()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not settings.ffmpeg_available():
            logger.error("ffmpeg/ffprobe not found on PATH. Install FFmpeg (see README).")
        await run_in_threadpool(mgr.startup)
        yield
        await run_in_threadpool(mgr.shutdown)

    app = FastAPI(title="Vertical Live", version=__version__, lifespan=lifespan,
                  docs_url="/api/docs", openapi_url="/api/openapi.json", redoc_url=None)
    app.state.manager = mgr
    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        resp = await call_next(request)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        if not request.url.path.startswith(("/api/docs", "/api/openapi")):
            resp.headers.setdefault("Content-Security-Policy", CSP)
        return resp

    def auth(request: Request) -> None:
        if not settings.api_keys:
            return
        supplied = request.headers.get("x-api-key") or ""
        authz = request.headers.get("authorization") or ""
        if authz.lower().startswith("bearer "):
            supplied = authz[7:].strip()
        if not any(hmac.compare_digest(supplied.encode(), k.encode()) for k in settings.api_keys):
            raise HTTPException(401, "Missing or invalid API key", headers={"WWW-Authenticate": "Bearer"})

    @app.exception_handler(SourceError)
    async def _src(_, exc: SourceError):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(NotFound)
    async def _nf(_, exc: NotFound):
        return JSONResponse({"detail": f"Not found: {exc}"}, status_code=404)

    @app.exception_handler(CapacityError)
    async def _cap(_, exc: CapacityError):
        return JSONResponse({"detail": str(exc)}, status_code=429)

    @app.exception_handler(CloudflareError)
    async def _cf(_, exc: CloudflareError):
        return JSONResponse({"detail": f"Cloudflare: {exc}"}, status_code=502)

    # ---- health / ops -------------------------------------------------------------------
    @app.get("/healthz", include_in_schema=False)
    async def healthz():
        return {"status": "ok", "version": __version__}

    @app.get("/readyz", include_in_schema=False)
    async def readyz():
        ok = settings.ffmpeg_available() and os.access(settings.data_dir, os.W_OK)
        return JSONResponse({"ready": ok, "ffmpeg": settings.ffmpeg_available()}, status_code=200 if ok else 503)

    @app.get("/metrics", dependencies=[Depends(auth)], include_in_schema=False)
    async def metrics():
        return PlainTextResponse(mgr.prometheus_text(), media_type="text/plain; version=0.0.4")

    # ---- API -------------------------------------------------------------------------------
    api = [Depends(auth)]

    @app.get("/api/config", dependencies=api)
    async def config():
        sinks = ["hls_local", "rtmp"] + (["cloudflare"] if settings.cf_configured else [])
        return {"version": __version__, "sinks": sinks, "cloudflare_configured": settings.cf_configured,
                "max_sessions": settings.max_sessions, "max_upload_mb": settings.max_upload_mb,
                "auth_required": bool(settings.api_keys), "allow_local_paths": settings.allow_local_paths,
                "allow_private_sources": settings.allow_private_sources, "target_widths": list(TARGET_WIDTHS),
                "encoder": settings.encoder, "yolo_enabled": bool(settings.yolo_model)}

    @app.post("/api/uploads", dependencies=api)
    async def upload(request: Request, filename: str):
        name = check_upload_name(filename)
        limit = settings.max_upload_mb * 1024 * 1024
        try:
            if int(request.headers.get("content-length", "0")) > limit:
                raise HTTPException(413, f"File exceeds {settings.max_upload_mb} MB")
        except ValueError:
            pass
        mid, path = mgr.media.reserve(name, "upload")
        size = 0
        try:
            with open(path, "wb") as fh:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > limit:
                        raise HTTPException(413, f"File exceeds {settings.max_upload_mb} MB")
                    fh.write(chunk)
            if size == 0:
                raise HTTPException(400, "Empty upload")
            return await run_in_threadpool(mgr.media.finalize, mid)
        except BaseException:
            mgr.media.delete(mid)
            raise

    @app.get("/api/media", dependencies=api)
    async def list_media():
        return mgr.media.list()

    @app.delete("/api/media/{mid}", dependencies=api)
    async def delete_media(mid: str):
        mgr.media.get(mid)
        mgr.media.delete(mid)
        return {"deleted": mid}

    @app.get("/api/media/{mid}/download", dependencies=api)
    async def download_media(mid: str):
        meta = mgr.media.get(mid)
        return FileResponse(mgr.media.path(mid), filename=meta["filename"], media_type="video/mp4")

    @app.post("/api/probe", dependencies=api)
    async def probe(req: ProbeRequest):
        src = mgr.resolve_source(req.source)
        pr = await run_in_threadpool(media_mod.probe, src)
        if not pr.ok:
            raise HTTPException(422, "Source is not reachable or has no video stream")
        return pr.to_dict()

    @app.post("/api/sessions", dependencies=api, status_code=201)
    async def create_session(req: SessionCreate):
        t = await run_in_threadpool(mgr.create_session, req)
        return t.to_dict()

    @app.get("/api/sessions", dependencies=api)
    async def sessions():
        return [t.to_dict() for t in mgr.list("live")]

    @app.get("/api/sessions/{sid}", dependencies=api)
    async def session(sid: str, logs: bool = False):
        return mgr.get(sid).to_dict(with_logs=logs)

    @app.post("/api/sessions/{sid}/stop", dependencies=api)
    async def stop_session(sid: str):
        return (await run_in_threadpool(mgr.stop, sid)).to_dict()

    @app.post("/api/sessions/{sid}/start", dependencies=api)
    async def start_session(sid: str):
        return (await run_in_threadpool(mgr.start, sid)).to_dict()

    @app.delete("/api/sessions/{sid}", dependencies=api)
    async def delete_session(sid: str, delete_cloudflare_input: bool = False):
        await run_in_threadpool(mgr.delete, sid, delete_cloudflare_input)
        return {"deleted": sid}

    @app.post("/api/renders", dependencies=api, status_code=201)
    async def create_render(req: RenderCreate):
        t = await run_in_threadpool(mgr.create_render, req)
        return t.to_dict()

    @app.get("/api/renders", dependencies=api)
    async def renders():
        return [t.to_dict() for t in mgr.list("render")]

    @app.get("/api/renders/{rid}", dependencies=api)
    async def render(rid: str):
        return mgr.get(rid).to_dict(with_logs=True)

    @app.delete("/api/renders/{rid}", dependencies=api)
    async def delete_render(rid: str):
        await run_in_threadpool(mgr.delete, rid)
        return {"deleted": rid}

    # ---- static ----------------------------------------------------------------------------------
    app.mount("/hls", HLSFiles(directory=str(settings.hls_dir)), name="hls")
    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    return app
