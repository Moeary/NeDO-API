"""Authenticated loopback check for Compose. Never print request headers."""
from http.client import HTTPConnection
import json

from nedo_api.access import Settings


def main():
    settings = Settings.from_env()
    headers = {}
    if settings.token:
        headers["Authorization"] = "Bearer " + settings.token
    if settings.public_origin:
        headers["Host"] = settings.public_origin[8:]
    conn = HTTPConnection("127.0.0.1", settings.port, timeout=5)
    try:
        conn.request("GET", "/health", headers=headers)
        response = conn.getresponse()
        if response.status != 200 or not json.loads(response.read())["ready"]:
            raise SystemExit(1)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
