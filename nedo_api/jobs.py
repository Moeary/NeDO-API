"""One event loop owns all job files. One other thread owns the device."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import logging
from pathlib import Path
import secrets
import tempfile
import threading
import time

from .validation import MAX_BYTES

LIMIT = 4
LEASE = 90
RETENTION = 300


class Cancelled(Exception):
    pass


class Job:
    def __init__(self, half, iterations):
        self.id = secrets.token_hex(16)
        self.folder = tempfile.TemporaryDirectory(prefix="nedo-")
        self.src = Path(self.folder.name) / "input.npz"
        self.dst = self.src.with_name("output.npz")
        self.half = half
        self.iterations = iterations
        self.status, self.error = "uploading", None
        self.progress, self.calls = (0, 0), 0
        self.cancel = threading.Event()
        self.seen = time.monotonic()
        self.readers = 0

    def check(self):
        if self.cancel.is_set() or time.monotonic() - self.seen > LEASE:
            raise Cancelled()

    def view(self):
        frame, frames = self.progress
        path = "/v1/jobs/" + self.id
        return dict(id=self.id, job_id=self.id, status=self.status, frame=frame, frames=frames,
                    error=self.error, network_calls=self.calls, status_url=path,
                    result_url=path + "/result")


class Jobs:
    def __init__(self):
        self.jobs = {}
        self.wake = asyncio.Event()
        self.ready = False

    @asynccontextmanager
    async def run(self, factory):
        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="nedo") as device:
            self.engine = await loop.run_in_executor(device, factory)
            self.ready = True
            consumer = asyncio.create_task(self._run(device))
            cleaner = asyncio.create_task(self._expire())
            try:
                yield
            finally:
                self.ready = False
                for job in list(self.jobs.values()):
                    self.release(job)
                self.wake.set()
                cleaner.cancel()
                await asyncio.gather(cleaner, return_exceptions=True)
                await consumer
                await loop.run_in_executor(device, delattr, self, "engine")

    def reserve(self, half, iterations):
        if len(self.jobs) >= LIMIT:
            return None
        job = Job(half, iterations)
        self.jobs[job.id] = job
        return job

    def enqueue(self, job, frames):
        job.progress = (1, frames)
        job.status = "queued"
        job.seen = time.monotonic()
        # Preserve completed upload order, even when requests arrive concurrently.
        self.jobs[job.id] = self.jobs.pop(job.id)
        self.wake.set()

    def lookup(self, job_id):
        job = self.jobs.get(job_id)
        if job and job.status != "uploading" and not job.cancel.is_set():
            job.seen = time.monotonic()
            return job
        return None

    def release(self, job):
        job.cancel.set()
        if job.status != "running" and not job.readers:
            self.jobs.pop(job.id, None)
            job.folder.cleanup()

    async def _expire(self):
        while True:
            await asyncio.sleep(1)
            now = time.monotonic()
            for job in list(self.jobs.values()):
                if job.status == "uploading":
                    continue  # The upload has its own deadline.
                ttl = LEASE if job.status in ("queued", "running") else RETENTION
                if now - job.seen > ttl:
                    self.release(job)

    async def _run(self, device):
        loop = asyncio.get_running_loop()
        while self.ready:
            job = next((j for j in self.jobs.values() if j.status == "queued"), None)
            if job is None:
                self.wake.clear()
                await self.wake.wait()
                continue
            job.status = "running"
            try:
                job.check()
                await loop.run_in_executor(device, self.engine.solve, job)
                job.check()
                if not 0 < job.dst.stat().st_size <= MAX_BYTES:
                    raise ValueError("Unexpected result size")
                job.status = "done"
            except Cancelled:
                job.status = "cancelled"
            except (KeyError, ValueError, IndexError, OverflowError):
                job.status, job.error = "failed", "Invalid NPZ data or solver settings"
            except Exception as exc:
                logging.getLogger("uvicorn.error").error("NeDO solve failed (%s)", type(exc).__name__)
                job.status, job.error = "failed", "Solver failed. Check mesh, settings and device memory."
            finally:
                if job.cancel.is_set():
                    self.release(job)
                else:
                    job.seen = time.monotonic()
                    job.src.unlink(missing_ok=True)
