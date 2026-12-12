"""Run the v1 protocol check on a listening service or a temporary local instance."""
import argparse
from contextlib import contextmanager, suppress
from http.client import HTTPConnection, HTTPSConnection
from io import BytesIO
import json
import os
import socket
import threading
import time
from urllib.parse import urlsplit

import numpy as np


@contextmanager
def temporary_server(server):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 600
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("Uvicorn failed to start")
                time.sleep(.05)
            yield url
        finally:
            server.should_exit = True
            thread.join(60)
            if thread.is_alive():
                raise TimeoutError("Uvicorn did not shut down")


class Client:
    def __init__(self, url, token=""):
        self.url = urlsplit(url)
        if (self.url.scheme not in ("http", "https") or not self.url.hostname or self.url.username
                or self.url.path not in ("", "/") or self.url.query or self.url.fragment):
            raise ValueError("Expected a server origin")
        self.token = token

    def send(self, method, path, body=None, headers=None):
        cls = HTTPSConnection if self.url.scheme == "https" else HTTPConnection
        conn = cls(self.url.hostname, self.url.port, timeout=60)
        fields = {"X-NeDO-Protocol": "1"}
        if self.token:
            fields["Authorization"] = "Bearer " + self.token
        if body is not None:
            fields["Content-Type"] = "application/octet-stream"
        fields.update(headers or {})
        try:
            conn.request(method, path, body=body, headers=fields)
            reply = conn.getresponse()
            response = reply.read()
            if int(reply.getheader("Content-Length", "-1")) != len(response):
                raise ValueError("Invalid Content-Length")
            if reply.getheader("Content-Type", "").startswith("application/json"):
                response = json.loads(response)
            return reply.status, response
        finally:
            conn.close()

    def request(self, method, path, *args, expect=200, **kwargs):
        status, value = self.send(method, path, *args, **kwargs)
        if status != expect:
            raise RuntimeError(f"{method} {path} returned HTTP {status}, expected {expect}")
        return value

    def wait(self, job, timeout=180):
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            state = self.request("GET", job["status_url"])
            if state["status"] == "done":
                return state
            if state["status"] not in ("queued", "running"):
                raise RuntimeError(state["error"] or state["status"])
            time.sleep(.1)
        raise TimeoutError("Simulation did not finish")


def smoke(client):
    if not client.request("GET", "/health")["ready"]:
        raise RuntimeError("Service unavailable")
    info = client.request("GET", "/v1/info")
    if client.request("GET", "/v1/health")["protocol"] != 1:
        raise ValueError("Protocol mismatch")
    source = client.request("GET", "/v1/example")
    with np.load(BytesIO(source), allow_pickle=False) as data:
        pins, start = data["pin_indices"], data["positions"]
    print(f"Verified {info['device']} / {info['network_device']} / {info['physics']} / {info['checkpoint']}")
    for route, count, half in (("/v1/jobs", 192, True), ("/v1/simulate?iterations=4", 96, False)):
        task = client.request("POST", route, source, {"X-NeDO-Half-Frame": str(int(half))}, expect=202)
        try:
            state = client.wait(task)
            if state["frame"] != 4 or state["network_calls"] != count:
                raise ValueError("Unexpected frame or network call count")
            payload = client.request("GET", task["result_url"])
            with np.load(BytesIO(payload), allow_pickle=False) as result:
                if ("midpoints" in result) != half:
                    raise ValueError("Half-frame option was ignored")
                if not np.any(np.abs(result["positions"][-1] - start) > 1e-6):
                    raise ValueError("Cloth did not move")
                for key, frames in [("positions", 4)] + ([("midpoints", 3)] if half else []):
                    x = result[key]
                    if x.shape != (frames, 100, 3) or x.dtype != np.float32 or not np.isfinite(x).all():
                        raise ValueError("Unexpected result")
                    reference = np.broadcast_to(start[pins], x[:, pins].shape)
                    np.testing.assert_allclose(x[:, pins], reference, rtol=0, atol=1e-6)
            print(f"{route} passed, {count} network calls, half frames {half}")
        finally:
            with suppress(Exception):
                client.request("DELETE", task["status_url"])
        client.request("GET", task["status_url"], expect=404)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Start a temporary loopback service")
    parser.add_argument("--url", default="http://127.0.0.1:19118")
    args = parser.parse_args()
    from nedo_api.access import Settings
    if args.self_test:
        from nedo_api.__main__ import server
        with temporary_server(server(Settings(backend=os.getenv("NEDO_BACKEND", "auto")))) as url:
            smoke(Client(url))
    else:
        smoke(Client(args.url, Settings.from_env().token))


if __name__ == "__main__":
    main()
