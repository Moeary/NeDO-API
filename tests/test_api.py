"""Contract tests use actual Uvicorn TCP requests and no GPU emulation."""
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
import secrets
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
import uvicorn

from examples.make_pinned import sample
from nedo_api.access import Settings
from nedo_api.jobs import Cancelled
from nedo_api.prepare import ROOT
from nedo_api.service import create_app
from scripts.smoke import Client, temporary_server

SOURCE = (ROOT / "examples/pinned.npz").read_bytes()


def encode(**overrides):
    out = BytesIO()
    np.savez_compressed(out, **{**sample(), **overrides})
    return out.getvalue()


class ControlledSolver:
    info = {"protocol": 1}

    def __init__(self):
        self.device_thread = threading.get_ident()
        self.started = threading.Event()
        self.finish = threading.Event()
        self.cancelled = threading.Event()
        self.seen = []
        self.fail = False

    def solve(self, job):
        if self.device_thread != threading.get_ident():
            raise RuntimeError("Device thread changed")
        self.seen.append((job.iterations, job.half, job.src.parent))
        self.started.set()
        try:
            while not self.finish.wait(.01):
                job.check()
            if self.fail:
                raise ValueError("Do not expose internal paths")
            job.dst.write_bytes(job.src.read_bytes())
            job.progress = (4, 4)
            job.calls = 192
        except Cancelled:
            self.cancelled.set()
            raise


@contextmanager
def live(settings):
    engines = []

    def make_engine():
        engines.append(ControlledSolver())
        return engines[0]

    cfg = uvicorn.Config(create_app(settings, engine_factory=make_engine), proxy_headers=False, ws="none",
                         access_log=False, log_level="warning")
    with temporary_server(uvicorn.Server(cfg)) as url:
        yield Client(url, settings.token), engines[0]


class AccessTests(unittest.TestCase):
    def test_binding(self):
        with self.assertRaises(ValueError):
            Settings(host="0.0.0.0")
        with self.assertRaises(ValueError):
            Settings(public_origin="https://example.test")
        with self.assertRaises(ValueError):
            Settings(public_origin="https://example.test/path", token=secrets.token_hex())
        with self.assertRaises(ValueError):
            Settings(token="bad token")
        Settings(host="::1")
        Settings(host="localhost")

    def test_loopback_contract(self):
        with live(Settings()) as (c, _):
            self.assertTrue(c.request("GET", "/health")["ready"])
            info = c.request("GET", "/v1/info", headers={"Origin": c.url.geturl()})
            self.assertEqual(info["protocol"], 1)
            self.assertEqual(info, c.request("GET", "/v1/health"))
            self.assertEqual(c.request("GET", "/v1/example"), SOURCE)
            for bad in ({"Origin": "null"}, {"Origin": "http://localhost"}, {"Host": "evil.test"},
                        {"X-NeDO-Protocol": "2"}, {"Sec-Fetch-Site": "cross-site"},
                        {"X-Real-IP": "127.0.0.1"}, {"X-Forwarded-For": "127.0.0.1"},
                        {"Forwarded": "for=127.0.0.1"}):
                c.request("GET", "/v1/info", headers=bad, expect=403)
            c.request("GET", "/openapi.json", expect=404)
            c.request("OPTIONS", "/v1/jobs", headers={"Origin": "https://evil.test"}, expect=403)
            c.request("POST", "/v1/jobs", SOURCE, {"Origin": "https://evil.test"}, expect=403)

    def test_bearer(self):
        config = Settings(host="0.0.0.0", token=secrets.token_hex())
        self.assertNotIn(config.token, repr(config))
        with live(config) as (c, _):
            guest = Client(c.url.geturl())
            if (ROOT / "web/index.html").exists():
                self.assertEqual(guest.request("GET", "/"), (ROOT / "web/index.html").read_bytes())
            for route in ("/health", "/v1/health", "/v1/info", "/v1/example"):
                guest.request("GET", route, expect=401)
                guest.request("GET", route, headers={"Authorization": "Bearer invalid"}, expect=401)
                c.request("GET", route)
            guest.request("POST", "/v1/jobs", SOURCE, expect=401)
            c.request("GET", "/health", headers={"X-Forwarded-Proto": "https"}, expect=403)

    def test_explicit_proxy_origin(self):
        settings = Settings(token=secrets.token_hex(), public_origin="https://cloth.example.test")
        with live(settings) as (c, _):
            c.request("GET", "/health", expect=403)
            head = {"Host": "cloth.example.test", "Origin": settings.public_origin}
            c.request("GET", "/health", headers=head)
            head["Origin"] = "http://cloth.example.test"
            c.request("GET", "/health", headers=head, expect=403)


class JobsTests(unittest.TestCase):
    def test_input_limits(self):
        with live(Settings()) as (c, _):
            c.request("POST", "/v1/jobs", b"", expect=413)
            c.request("POST", "/v1/jobs", b"short", {"Content-Length": str(513 * 1024**2)}, expect=413)
            c.request("POST", "/v1/jobs", SOURCE, {"Content-Type": "multipart/form-data"}, expect=415)
            c.request("POST", "/v1/jobs", SOURCE, {"X-NeDO-Half-Frame": "yes"}, expect=400)
            for value in ("0", "-1", "201", "5.5", "4&iterations=3", "2&device=1"):
                c.request("POST", "/v1/simulate?iterations=" + value, SOURCE, expect=400)
            for body in (b"bad", encode(substeps=121), encode(iterations=1.5), encode(fps=np.nan),
                         encode(rest=np.empty((1, 3))), encode(stitches=np.array([object()])),
                         encode(body_positions=np.empty((1, 0, 3))), encode(**{"../bad": 1})):
                c.request("POST", "/v1/simulate", body, expect=400)
            c.request("POST", "/v1/simulate", encode(), expect=202)

    def test_serial_execution_and_release(self):
        with live(Settings()) as (c, engine):
            a = c.request("POST", "/v1/simulate?iterations=17", SOURCE, {"X-NeDO-Half-Frame": "1"}, expect=202)
            self.assertEqual(a["id"], a["job_id"])
            self.assertRegex(a["id"], "^[0-9a-f]{32}$")
            self.assertTrue(engine.started.wait(3))
            self.assertEqual(c.request("GET", a["status_url"])["status"], "running")
            c.request("GET", a["result_url"], expect=409)
            pending = [c.request("POST", "/v1/jobs", SOURCE, expect=202) for _ in range(3)]
            c.request("POST", "/v1/jobs", SOURCE, expect=429)
            for job in pending:
                self.assertEqual(c.request("GET", job["status_url"])["status"], "queued")
            self.assertEqual(len(engine.seen), 1)
            self.assertEqual(engine.seen[0][:2], (17, True))
            for job in (pending[0], a):
                self.assertEqual(c.request("DELETE", job["status_url"])["status"], "released")
                c.request("GET", job["status_url"], expect=404)
            self.assertTrue(engine.cancelled.wait(3))
            engine.finish.set()
            for item in pending[1:]:
                self.assertEqual(c.wait(item, 5)["network_calls"], 192)
                self.assertEqual(c.request("GET", item["result_url"]), SOURCE)
                c.request("DELETE", item["status_url"])
                c.request("GET", item["result_url"], expect=404)
            self.assertEqual(len(engine.seen), 3)
            self.assertTrue(all(not folder.exists() for _, _, folder in engine.seen))

    def test_failure_and_next_job(self):
        with live(Settings()) as (c, engine):
            engine.fail = True
            engine.finish.set()
            job = c.request("POST", "/v1/jobs", SOURCE, expect=202)
            with self.assertRaisesRegex(RuntimeError, "Invalid NPZ"):
                c.wait(job, 5)
            self.assertNotIn("internal", c.request("GET", job["status_url"])["error"])
            c.request("DELETE", job["status_url"])
            engine.fail = False
            c.wait(c.request("POST", "/v1/jobs", SOURCE, expect=202), 5)

    @patch("nedo_api.jobs.LEASE", .2)
    @patch("nedo_api.jobs.RETENTION", .2)
    def test_expiration(self):
        with live(Settings()) as (c, engine):
            job = c.request("POST", "/v1/simulate", SOURCE, expect=202)
            self.assertTrue(engine.started.wait(3))
            self.assertTrue(engine.cancelled.wait(3))
            time.sleep(1.5)
            c.request("GET", job["status_url"], expect=404)
            self.assertFalse(engine.seen[0][2].exists())


if __name__ == "__main__":
    unittest.main()
