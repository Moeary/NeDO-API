#!/usr/bin/env bash
# The public CUDA image has no Python environment until first use.
set -euo pipefail
umask 077
if [[ ! -w .pixi ]]; then
    echo 'Mount an empty Docker volume with copy-up enabled or a directory writable by UID 10001 at /opt/nedo/.pixi.' >&2
    exit 2
fi
exec 9>.pixi/.install.lock
flock -x 9
signature=$(sha256sum pixi.toml pixi.lock | sha256sum | cut -d ' ' -f1)
if [[ -x .pixi/envs/default/bin/python && -f .pixi/.ready && "$(< .pixi/.ready)" == "$signature" ]]; then
    exit 0
fi
echo 'Installing the locked CUDA environment into the local Docker volume. This first run needs network access.' >&2
# Keep the package cache temporary. Only the installed prefix persists across containers.
cache=$(mktemp -d /tmp/nedo-pixi.XXXXXXXX)
trap 'rm -rf -- "$cache"' EXIT
env -u API_TOKEN -u API_TOKEN_FILE PIXI_CACHE_DIR="$cache" pixi install --locked
.pixi/envs/default/bin/python -m nedo_api.prepare --backend cuda
printf '%s\n' "$signature" > .pixi/.ready.new
mv .pixi/.ready.new .pixi/.ready
