"""Strict same-origin requests. Never infer identity or scheme from forwarding headers."""
from dataclasses import dataclass, field
import ipaddress
import os
from pathlib import Path
import re
from secrets import compare_digest
from urllib.parse import urlsplit

from starlette.responses import JSONResponse


def loopback(name):
    if name == "localhost":
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def valid_authority(host):
    if not re.fullmatch(r"(?:[a-z0-9.-]+|\[[a-f0-9:]+\])(?::[0-9]{1,5})?", host):
        return False
    try:
        parts = urlsplit("//" + host)
        return bool(parts.hostname) and parts.port != 0
    except ValueError:
        return False


@dataclass(frozen=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 19118
    backend: str = "auto"
    token: str = field(default="", repr=False)
    public_origin: str = ""
    uds: Path | None = None

    def __post_init__(self):
        if not self.token and (not loopback(self.host) or self.public_origin):
            raise ValueError("API_TOKEN or API_TOKEN_FILE is required for non-loopback access")
        if self.token and not re.fullmatch(r"[\x21-\x7e]+", self.token):
            raise ValueError("API_TOKEN must use printable ASCII without whitespace")
        if self.public_origin:
            if not (self.public_origin.startswith("https://") and valid_authority(self.public_origin[8:])):
                raise ValueError("NEDO_PUBLIC_ORIGIN must be an https://host[:port] origin")
        if not 0 < self.port < 65536 or self.backend not in ("auto", "cuda", "ascend"):
            raise ValueError("Invalid port or NEDO_BACKEND")

    @classmethod
    def from_env(cls, *, host=None, port=None, backend=None, uds=None):
        token = os.getenv("API_TOKEN", "")
        token_file = os.getenv("API_TOKEN_FILE")
        if token_file:
            if token:
                raise ValueError("Choose API_TOKEN or API_TOKEN_FILE")
            token = Path(token_file).read_text(encoding="ascii").rstrip("\r\n")
            if not token:
                raise ValueError("Empty API_TOKEN_FILE")
        return cls(host if host is not None else os.getenv("NEDO_HOST", "127.0.0.1"),
                   port if port is not None else int(os.getenv("NEDO_PORT", "19118")),
                   backend if backend is not None else os.getenv("NEDO_BACKEND", "auto"),
                   token, os.getenv("NEDO_PUBLIC_ORIGIN", "").lower(), uds)


class Access:
    def __init__(self, app, settings):
        self.app = app
        self.settings = settings

    def check(self, scope, headers):
        for name in headers:
            if (name.startswith("x-forwarded") or name in ("forwarded", "x-real-ip", "x-original-url",
                                                            "x-rewrite-url", "x-http-method-override")):
                return 403
        for name in ("host", "origin", "sec-fetch-site", "authorization", "content-length", "content-type",
                     "x-nedo-protocol", "x-nedo-half-frame"):
            if len(headers.getlist(name)) > 1:
                return 400
        host = headers.get("host", "").lower()
        if not valid_authority(host):
            return 400
        expected = self.settings.public_origin or scope["scheme"] + "://" + host
        if self.settings.public_origin and expected[8:] != host:
            return 403
        if ("origin" in headers and headers["origin"].lower() != expected
                or headers.get("sec-fetch-site", "none") not in ("none", "same-origin")
                or headers.get("x-nedo-protocol", "1") != "1"):
            return 403
        if not self.settings.token:
            peer = scope.get("client")
            local = peer and loopback(peer[0])
            if self.settings.uds is not None:
                local = peer is None and scope.get("server") == (str(self.settings.uds), None)
            if not (local and loopback(urlsplit("//" + host).hostname)):
                return 403
        elif (scope["method"], scope["path"]) != ("GET", "/"):
            sent = headers.get("authorization", "").encode("latin-1")
            if not compare_digest(sent, b"Bearer " + self.settings.token.encode("ascii")):
                return 401
        return 0

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        from starlette.datastructures import Headers, MutableHeaders

        async def protected_send(message):
            if message["type"] == "http.response.start":
                fields = MutableHeaders(scope=message)
                fields["Cache-Control"] = "no-store"
                fields["X-Content-Type-Options"] = "nosniff"
                fields["Referrer-Policy"] = "no-referrer"
                fields["Cross-Origin-Resource-Policy"] = "same-origin"
                fields["Content-Security-Policy"] = (
                    "default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                    "img-src 'self' data: blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; "
                    "form-action 'self'")
            await send(message)

        status = self.check(scope, Headers(scope=scope))
        if status:
            challenge = {"WWW-Authenticate": "Bearer"} if status == 401 else {}
            error = "Bearer token required" if status == 401 else "Request not allowed"
            return await JSONResponse({"error": error}, status, headers=challenge)(scope, receive, protected_send)
        return await self.app(scope, receive, protected_send)
