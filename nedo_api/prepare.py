"""Install the pinned upstream code and checkpoint without editing an existing checkout."""
import argparse
from hashlib import sha256
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / ".runtime" / "upstream"
REV = "50b39c715a5ccbe2599a58eaea6a425e58de780c"
URL = f"https://codeload.github.com/zhojyu/nedo/tar.gz/{REV}"
CHECKPOINT = "2026-12-08.pt"
WEIGHTS_SHA256 = "5df65e05d5b5f9247aa3b35abc78bd22505d395375afcaa14f8263476f85762a"
SOURCE_SHA256 = {
    "cuda": "6c1344075aabae45aa11e0182bfeaefeec06ad4ef1d12387c9058230e8d45775",
    "ascend": "d9a3ff84e2d22d41b9a7338544c1574b6f478f22a2db167c477c4b4060189115",
}


def code_digest(root):
    h = sha256()
    modules = sorted((root / "nedo").rglob("*.py"), key=lambda p: p.relative_to(root).as_posix())
    for path in [root / "config.yaml", root / "LICENSE", *modules]:
        h.update(path.relative_to(root).as_posix().encode() + b"\x00")
        h.update(sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
    return h.hexdigest()


def verify(root, backend):
    weights = root / "checkpoints" / CHECKPOINT
    if not weights.is_file() or not (root / "config.yaml").is_file():
        raise RuntimeError("NeDO is missing. Run pixi run --locked prepare first.")
    if sha256(weights.read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise RuntimeError("Unexpected NeDO checkpoint SHA-256")
    if code_digest(root) != SOURCE_SHA256[backend]:
        raise RuntimeError(f"Wrong NeDO sources for {backend}. Expected the pinned {REV} build.")
    return weights


def extract(source, dest, *, strip_prefix):
    # Copy selected regular files only. Never use path names supplied by a client.
    selected = {"config.yaml", "LICENSE", f"checkpoints/{CHECKPOINT}"}
    with tarfile.open(fileobj=source, mode="r|*") as entries:
        for entry in entries:
            path = PurePosixPath(entry.name)
            if not entry.isfile() or path.is_absolute() or ".." in path.parts or "\\" in entry.name:
                continue
            rel = PurePosixPath(*path.parts[int(strip_prefix):])
            if rel.as_posix() not in selected and not (
                rel.parts[:1] == ("nedo",) and rel.suffix == ".py"
            ):
                continue
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with entries.extractfile(entry) as stream, target.open("xb") as out:
                shutil.copyfileobj(stream, out)


def prepare(destination, backend, source=None):
    if destination.exists():
        verify(destination, backend)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "tree"
        if source:
            # Archive the exact revision. Ignore changes in the developer's working tree.
            with tempfile.TemporaryFile() as handle:
                subprocess.run(["git", "-C", str(source), "archive", REV, "nedo", "LICENSE",
                                "config.yaml", f"checkpoints/{CHECKPOINT}"], check=True, stdout=handle)
                handle.seek(0)
                extract(handle, stage, strip_prefix=False)
        else:
            with urlopen(URL, timeout=120) as stream:
                extract(stream, stage, strip_prefix=True)
        verify(stage, "cuda")
        if backend == "ascend":
            env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(stage.parent.resolve()))
            subprocess.run(["git", "apply", "--no-index", str(ROOT / "third_party/portable.patch")],
                           cwd=stage, env=env, check=True)
        verify(stage, backend)
        stage.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Read the pinned Git revision locally instead of downloading")
    parser.add_argument("--backend", choices=("cuda", "ascend"))
    args = parser.parse_args()
    backend = args.backend or os.getenv("NEDO_BACKEND", "auto")
    if backend == "auto":
        backend = "ascend" if platform.machine().lower() in ("aarch64", "arm64") else "cuda"
    if backend not in SOURCE_SHA256:
        parser.error("Expected NEDO_BACKEND=auto, cuda or ascend")
    prepare(UPSTREAM, backend, args.source)
    print(f"NeDO {REV[:12]} ({backend}), {CHECKPOINT} SHA-256 verified")


if __name__ == "__main__":
    main()
