#!/bin/sh
# The build environment is selected by the native image architecture.
set -eu
case "$(uname -m)" in
    x86_64) digest=2cc953162d7e5d2023d2063743c7c7a1a1f3230d603e25203943246309803479 ;;
    aarch64) digest=48e8d872a91128a0340cab0a3daa0318fc725196a243b1405ce1c3be77b49325 ;;
    *) echo "Unsupported architecture" >&2; exit 2 ;;
esac
archive="pixi-$(uname -m)-unknown-linux-musl.tar.gz"
curl --retry 4 -fsSL "https://github.com/prefix-dev/pixi/releases/download/v0.86.0/$archive" -o "$archive"
echo "$digest  $archive" | sha256sum --check -
tar -xzf "$archive" -C /usr/local/bin pixi
rm "$archive"
pixi --version
