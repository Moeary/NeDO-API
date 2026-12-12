"""One process, one device and one set of immutable model weights."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
import os
from pathlib import Path
import sys

from .prepare import CHECKPOINT, UPSTREAM, WEIGHTS_SHA256, verify
from .worker.solve import solve


def choose_backend(torch, requested):
    if requested not in ("auto", "cuda", "ascend"):
        raise ValueError("NEDO_BACKEND must be auto, cuda or ascend")
    if requested in ("auto", "cuda") and torch.cuda.is_available():
        torch.cuda.set_device(0)
        return "cuda", torch.device("cuda:0")
    if requested != "cuda":
        try:
            import torch_npu  # noqa: F401 - registers PrivateUse1 and torch.npu.
        except ImportError as exc:
            raise RuntimeError("No CUDA device detected and torch-npu is not installed") from exc
        if torch.npu.is_available() and torch.npu.device_count() == 1:
            torch.npu.set_device(0)
            torch.npu.matmul.allow_hf32 = False
            return "ascend", torch.device("npu:0")
        raise RuntimeError("Expose exactly one Ascend chip and mount the matching CANN runtime")
    raise RuntimeError("CUDA unavailable. Check the driver and CUDA_VISIBLE_DEVICES.")


class Engine:
    @dataclass
    class ExtraUpdates:
        factors: object
        base: int

    def __init__(self, backend):
        os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
        import torch
        import warp as wp

        self.kind, self.device = choose_backend(torch, backend)
        self.is_cuda = self.kind == "cuda"
        root = Path(os.getenv("NEDO_ROOT") or UPSTREAM).resolve()
        weights = verify(root, self.kind)
        sys.path.insert(0, str(root))
        from nedo.config import inference_weights, load_checkpoint, load_config
        from nedo.nn.network import LearnedOptimizer

        wp.init()
        self.config = load_config(root / "config.yaml")
        state = inference_weights(load_checkpoint(weights))
        self.net = LearnedOptimizer(**state["config"]["network"])
        self.net.load_state_dict(state["network"], strict=True)
        self.use_graph = False
        if self.is_cuda:
            from nedo.solver import Solver
            wp.get_device(str(self.device))
            self.name = torch.cuda.get_device_name(self.device)
            self.make_solver = Solver
        else:
            from .ascend.solver import ErfGELU, PluginSolver
            self.config = replace(self.config, solver=replace(self.config.solver, cuda_graph=False))
            for block in self.net.blocks:
                block.mlp[1] = ErfGELU()
            self.use_graph = os.getenv("NEDO_NPU_GRAPH", "1") == "1" and hasattr(torch.npu, "NPUGraph")
            self.name = torch.npu.get_device_name(self.device)
            self.make_solver = partial(PluginSolver, engine=self)
        self.net.eval().to(self.device)
        self.info = dict(protocol=1, accelerator=self.kind,
                         backend="NeDO CUDA" if self.is_cuda else "NeDO Ascend",
                         device=self.name, network_device=str(self.device),
                         physics="Warp CUDA" if self.is_cuda else "Warp CPU",
                         checkpoint=CHECKPOINT, sha256=WEIGHTS_SHA256, managed=False,
                         npu_graph=self.use_graph)
        self.job = self.observer = self.value = self.replay = None
        self.calls = 0

    def runtime(self):
        import torch
        return (self.config, self.net, self.device if self.is_cuda else torch.device("cpu"),
                self.name, self.make_solver)

    def check(self):
        self.job.check()

    def progress(self, i, n):
        self.job.progress = (i, n)
        self.job.calls = self.calls
        self.check()

    def observe(self, pos):
        if self.observer is not None:
            self.observer(pos)

    @contextmanager
    def capture(self, solver, state, steps):
        # Record actual substeps. Odd step counts interpolate the two neighbors.
        lo, hi = steps//2, (steps+1)//2
        saved = {}
        count = 0
        if lo == 0:
            saved[0] = state.positions.clone()

        def callback(pos):
            nonlocal count
            count += 1
            if count in (lo, hi):
                saved[count] = pos.clone()
        self.observer = callback
        try:
            yield
            if count != steps:
                raise ValueError("Midpoint step count mismatch")
            self.value = saved[lo] if lo == hi else (saved[lo] + saved[hi]) * 0.5
        finally:
            self.observer = None

    def solve(self, job):
        self.job, self.calls = job, 0
        try:
            self.check()
            solve(job.src, job.dst, half_frame_cache=job.half, engine=self)
            self.check()
        finally:
            job.calls = self.calls
            self.job = self.value = self.observer = self.replay = None
