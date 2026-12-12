"""Keep contact and material physics on CPU, run the neural optimizer on Ascend."""
import torch

from nedo.nn.network import LearnedOptimizer
from nedo.solver.solver import Solver
from nedo.state import History

from .contacts import CPUDetector
from .npu_replay import HybridReplay
from .warp_commands import CPUCommands


class ErfGELU(torch.nn.Module):
    def forward(self, x):
        # Preserve the validated FP32 trajectory on CANN. Even npu_gelu(...,
        # approximate="none") changes successive solver updates.
        return (0.5 * x) * (1. + torch.erf(x * 0.7071067811865476))


class GatherRows:
    """Precompute a padded CSR neighborhood once on CPU."""

    def __init__(self, graph, device):
        counts = graph.row_ptr.diff()
        width = max(1, int(counts.max()))
        self.n = len(counts)
        # A single high-valence fan can otherwise turn a small input into O(V²) work.
        if self.n * width > 8_388_608:
            raise ValueError("Padded adjacency exceeds the per-job budget")
        columns = torch.arange(width).expand(self.n, -1)
        valid = columns < counts[:, None]
        padded = torch.zeros_like(columns)
        padded[valid] = graph.neighbors[(graph.row_ptr[:-1, None] + columns)[valid]]
        self.indices = padded.flatten().int().to(device)
        self.mask = valid.float().unsqueeze(-1).to(device)
        self.counts = counts.float().clamp_min(1).unsqueeze(-1).to(device)

    def neighbor_mean(self, values):
        items = torch.index_select(values.float(), 0, self.indices)
        rows = items.reshape(self.n, -1, values.shape[-1]) * self.mask
        return rows.sum(1).div(self.counts).to(values.dtype)


class PluginSolver(Solver):
    def __init__(self, model, net, faces, *, config, engine, **kwargs):
        super().__init__(model, net, faces, config=config, detector=CPUDetector(), **kwargs)
        self.engine = engine
        self.target = next(net.parameters()).device
        self.gather = GatherRows(self.graph, self.target)
        self.mask = model.pinned.to(self.target)
        self.accelerate = engine.use_graph and type(net) is LearnedOptimizer and not net.training
        if self.accelerate:
            self.energy.launcher = CPUCommands(self.energy.launcher)
            if self.dat is not None:
                self.dat.launcher = CPUCommands(self.dat.launcher)

    def eager_update(self, inputs):
        g, old = inputs["gradient"], inputs["history"]
        n = g.shape[1]
        packed = torch.cat((g, old.last_gradient, old.last_update, old.log_scale), dim=1)
        grad, previous, displacement, level = packed.to(self.target).split([n, n, n, 1], dim=1)
        update, h = self.network(gradient=grad, history=History(previous, displacement, level),
                                 pinned=self.mask, graph=self.gather)
        if update.device != self.target:
            raise RuntimeError("Unexpected network output device")
        delta, level = torch.cat((update, h.log_scale), dim=1).cpu().split([n, 1], dim=1)
        raw = g.detach().masked_fill(inputs["pinned"][None, :, None], 0.)
        return delta, History(raw, delta, level)

    def network_inputs(self, state, candidate, **kwargs):
        inputs = super().network_inputs(state, candidate, **kwargs)
        if hasattr(self, "edge_skin_contact"):
            self.edge_skin_contact.apply(candidate, self.body_query.points, inputs["gradient"][0])
        if hasattr(self, "sewing_bend"):
            self.sewing_bend.apply(candidate, inputs["gradient"][0])
        return inputs

    def network_update(self, inputs):
        self.engine.check()
        if self.accelerate:
            if self.engine.replay is None or not self.engine.replay.matches(self):
                self.engine.replay = HybridReplay(self)
                self.engine.check()
            answer = self.engine.replay.update(inputs)
        else:
            answer = self.eager_update(inputs)
        self.engine.calls += 1
        return answer

    def evaluate_update(self, state, control, update, history, **kwargs):
        limits = getattr(self, "extra_updates", None)
        if limits is not None and state.iteration >= limits.base:
            update = update * limits.factors[None, :, None]
        return super().evaluate_update(state, control, update, history, **kwargs)

    def step(self, state, control, **kwargs):
        ans = super().step(state, control, **kwargs)
        self.engine.observe(state.positions)
        return ans
