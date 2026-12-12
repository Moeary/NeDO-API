"""Opt-in NeDO entry point for the verified Ascend image. No global monkey patches."""
from functools import partial
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import uvicorn

from nedo_api.access import Settings
from nedo_api.engine import Engine
from nedo_api.service import create_app


def check_equal(torch, observed, expected):
    if not torch.equal(observed.cpu().view(torch.int32), expected.cpu().view(torch.int32)):
        raise RuntimeError("AscendC GELU differs from the reference. Remove the experimental override.")


def self_test(torch, device, original, fused):
    """Compare FP32 bits in eager mode and after graph replay with changed input."""
    rng = torch.Generator().manual_seed(777)
    cases = [
        torch.empty(0),
        torch.tensor([0.0, -0.0, 1.e-12, -1.e-12, -6.5, 3.5, 12.0]),
        torch.linspace(-8, 8, 65537),
        torch.randn(625, 384, generator=rng),
    ]
    for batch in cases:
        x = batch.to(device)
        check_equal(torch, fused(x), original(x))
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        buf = x.clone()
        for _ in range(3):
            fused(buf)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        y = fused(buf)
    torch.npu.current_stream().wait_stream(stream)
    for item in (x, -x, x):
        buf.copy_(item)
        graph.replay()
        check_equal(torch, y, original(item))


def build_engine(library):
    engine = Engine("ascend")
    if not engine.use_graph or engine.name != "Ascend910_9362":
        raise RuntimeError("This build is limited to Ascend910_9362 with graph replay enabled")
    import torch
    import torch_npu
    from nedo_api.ascend.solver import ErfGELU

    if (torch.__version__.split("+")[0] != "2.12.0" or
            torch_npu.__version__.split("+")[0] != "2.12.0.post3"):
        raise RuntimeError("Use the documented, pinned NeDO Ascend image")

    class FusedGELU(torch.nn.Module):
        def forward(self, x):
            return torch.ops.nedo_experiment.erf_gelu(x)

    with torch.no_grad():
        torch.ops.load_library(str(library))
        original = ErfGELU().eval()
        self_test(torch, engine.device, original, FusedGELU().eval())
        blocks = list(engine.net.blocks)
        if not blocks or any(type(b.mlp[1]) is not ErfGELU for b in blocks):
            raise RuntimeError("Unexpected activation in the loaded model")
        for block in blocks:
            block.mlp[1] = FusedGELU().eval()
    engine.info["activation"] = "ascendc-erf-gelu"
    engine.info["activation_bit_check"] = True
    return engine


def main():
    settings = Settings.from_env()
    if settings.backend != "ascend" or settings.uds:
        raise ValueError("Use the Ascend Compose profile with the standard HTTP transport")
    compiler = Path(__file__).resolve().with_name("build.sh")
    with TemporaryDirectory(prefix="nedo-gelu-") as work:
        subprocess.run(["/bin/bash", str(compiler)], cwd=work, check=True)
        library = Path(work) / "erf_gelu.so"
        if not library.is_file() or library.is_symlink():
            raise ValueError("Missing locally built AscendC library")
        app = create_app(settings, engine_factory=partial(build_engine, library))
        config = uvicorn.Config(app, host=settings.host, port=settings.port, proxy_headers=False,
                                access_log=False, server_header=False, workers=1, ws="none",
                                limit_concurrency=64)
        server = uvicorn.Server(config)
        server.run()
        if not server.started:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
