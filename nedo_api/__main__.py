"""Run one NeDO service on one accelerator."""
import argparse
import os
from pathlib import Path
import socket

import uvicorn

from .access import Settings
from .service import create_app


def server(settings):
    config = uvicorn.Config(create_app(settings), host=settings.host, port=settings.port,
                            proxy_headers=False, access_log=False, server_header=False,
                            workers=1, ws="none", limit_concurrency=64)
    return uvicorn.Server(config)


def run_private(service, path):
    """Run on an owner-only Unix socket for a local SSH port forward."""
    import fcntl

    folder = path.parent
    folder.mkdir(mode=0o700, exist_ok=True)
    st = folder.stat()
    if st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise RuntimeError("Use a private socket directory owned by the server account, mode 0700")
    with path.with_suffix(".lock").open("a") as lock, socket.socket(socket.AF_UNIX) as sock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.is_socket() and not path.is_symlink():
            try:
                with socket.socket(socket.AF_UNIX) as probe:
                    probe.connect(str(path))
            except ConnectionRefusedError:
                path.unlink()
            else:
                raise RuntimeError("Socket already in use")
        sock.bind(str(path))
        try:
            path.chmod(0o600)
            service.run(sockets=[sock])
        finally:
            path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host")
    parser.add_argument("--uds", type=Path, help="Private Unix socket for local SSH forwarding")
    parser.add_argument("--port", type=int)
    parser.add_argument("--backend", choices=("auto", "cuda", "ascend"))
    try:
        settings = Settings.from_env(**vars(parser.parse_args()))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    service = server(settings)
    if settings.uds:
        run_private(service, settings.uds)
    else:
        service.run()
    if not service.started:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
