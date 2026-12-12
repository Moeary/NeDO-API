"""FastAPI implementation of the NeDO binary NPZ protocol."""
from contextlib import asynccontextmanager
from functools import partial
import io
import re
import zipfile
import zlib

import anyio
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect

from .access import Access, Settings
from .engine import Engine
from .jobs import Jobs, LEASE, LIMIT, RETENTION
from .prepare import ROOT
from .validation import MAX_BYTES, MAX_ITERATIONS, validate

BINARY = "application/octet-stream"


def info(device):
    return {
        **device, "service": "nedo", "api_version": "v1",
        "endpoints": {
            "health": "/health", "info": "/v1/info", "submit": "/v1/simulate",
            "status": "/v1/jobs/{id}", "result": "/v1/jobs/{id}/result",
            "cancel": "/v1/jobs/{id}", "example": "/v1/example",
        },
        "formats": {"input": "npz", "output": "npz", "half_frame": True},
        "limits": {"max_bytes": MAX_BYTES, "max_jobs": LIMIT, "lease_seconds": LEASE,
                   "retention_seconds": RETENTION, "max_iterations": MAX_ITERATIONS},
    }


def problem(status, message):
    return JSONResponse({"error": message}, status)


class Result(FileResponse):
    """Hold a lease through the entire download, including client disconnects."""

    def __init__(self, jobs, job):
        super().__init__(job.dst, media_type=BINARY, filename="result.npz")
        self.jobs, self.job = jobs, job

    async def __call__(self, scope, receive, send):
        self.job.readers += 1
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.job.readers -= 1
            if self.job.cancel.is_set():
                self.jobs.release(self.job)


async def upload(request, job, length):
    with job.src.open("wb", buffering=io.DEFAULT_BUFFER_SIZE) as stream:
        with anyio.fail_after(120):
            async for chunk in request.stream():
                length -= len(chunk)
                if length < 0:
                    raise ValueError("Body exceeds Content-Length")
                await anyio.to_thread.run_sync(stream.write, chunk)
    if length:
        raise ValueError("Incomplete upload")
    return await anyio.to_thread.run_sync(validate, job.src, job.half)


def create_app(settings=None, *, engine_factory=None):
    settings = settings or Settings.from_env()
    jobs = Jobs()

    @asynccontextmanager
    async def lifespan(app):
        async with jobs.run(engine_factory or partial(Engine, settings.backend)):
            yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)
    app.add_middleware(Access, settings=settings)

    @app.exception_handler(HTTPException)
    async def http_error(request, error):
        return problem(error.status_code, "Unknown endpoint" if error.status_code == 404 else "Request rejected")

    @app.get("/")
    async def index():
        page = ROOT / "web" / "index.html"
        if not page.is_file():
            return problem(503, "Web page unavailable")
        return FileResponse(page, media_type="text/html")

    @app.get("/health")
    async def health():
        return JSONResponse(dict(service="nedo", status="ok" if jobs.ready else "stopping", ready=jobs.ready),
                            status_code=200 if jobs.ready else 503)

    @app.get("/v1/health")
    @app.get("/v1/info")
    async def metadata():
        return info(jobs.engine.info)

    @app.get("/v1/example")
    async def example():
        return FileResponse(ROOT / "examples" / "pinned.npz", media_type=BINARY, filename="pinned.npz")

    @app.post("/v1/jobs")
    @app.post("/v1/simulate")
    async def submit(request: Request):
        if not jobs.ready:
            return problem(503, "Service stopping")
        if request.headers.get("content-type", "").lower() != BINARY or "content-encoding" in request.headers:
            return problem(415, "Expected raw application/octet-stream")
        size = request.headers.get("content-length", "")
        if ("transfer-encoding" in request.headers or not re.fullmatch("[0-9]{1,12}", size)
                or not 0 < int(size) <= MAX_BYTES):
            return problem(413, "Send an explicit Content-Length from 1 byte to 512 MiB")
        options = request.query_params
        half = request.headers.get("x-nedo-half-frame", "0")
        iterations = options.get("iterations")
        if (half not in ("0", "1") or set(options) - {"iterations"}
                or len(options.getlist("iterations")) > 1 or iterations is not None and (
                    not re.fullmatch("[0-9]{1,3}", iterations) or not 1 <= int(iterations) <= MAX_ITERATIONS)):
            return problem(400, "Expected X-NeDO-Half-Frame 0 or 1 and optional iterations=1..200")
        job = jobs.reserve(half == "1", int(iterations) if iterations else None)
        if job is None:
            return problem(429, "Queue full")
        try:
            frames = await upload(request, job, int(size))
            jobs.enqueue(job, frames)
            return JSONResponse(job.view(), 202)
        except TimeoutError:
            return problem(408, "Upload timed out")
        except (ValueError, TypeError, KeyError, IndexError, EOFError, OverflowError, ClientDisconnect,
                zipfile.BadZipFile, NotImplementedError, zlib.error):
            return problem(400, "Invalid NPZ, array shape or simulation budget")
        finally:
            if job.status == "uploading":
                jobs.release(job)

    @app.get("/v1/jobs/{job_id}")
    async def status(job_id: str):
        job = jobs.lookup(job_id)
        return job.view() if job else problem(404, "Unknown or expired job")

    @app.get("/v1/jobs/{job_id}/result")
    async def result(job_id: str):
        job = jobs.lookup(job_id)
        if not job:
            return problem(404, "Unknown or expired job")
        if job.status != "done":
            return JSONResponse(job.view(), 409)
        return Result(jobs, job)

    @app.delete("/v1/jobs/{job_id}")
    async def release(job_id: str):
        job = jobs.lookup(job_id)
        if not job:
            return problem(404, "Unknown or expired job")
        jobs.release(job)
        return dict(id=job.id, job_id=job.id, status="released")

    return app
