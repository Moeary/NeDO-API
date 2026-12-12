"""Replay one fixed-topology FP32 LearnedOptimizer step on a single Ascend device."""
import torch

from nedo.nn.network import MIN_LOG_SCALE, soft_clip
from nedo.state import History


class NetworkReplay:
    """Capture only the network. The caller owns the immutable topology and weights.

    Input is packed [gradient, last_gradient, last_update, log_scale] on axis 1.
    Output is [update, log_scale] and is overwritten by the next invocation.
    Keep one instance per live solver topology, never share between concurrent jobs.
    """

    @torch.no_grad()
    def __init__(self, net, gather, mask, packed, *, optimize=True):
        self.n = len(mask)
        if (packed.shape != (1, 3*self.n+1, 3) or packed.dtype != torch.float32 or
                packed.device.type != "npu" or net.training):
            raise ValueError("Expected packed batch-one FP32 NPU inference")
        self.net, self.gather, self.mask = net, gather, mask
        self.input = packed
        self.graph = torch.npu.NPUGraph()
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        forward = self._optimized if optimize else self._plain
        with torch.npu.stream(stream):
            if optimize:
                self.count = ((~mask).sum() * 3).clamp_min(1).float()
                self.one = packed.new_ones((1, 1, 1))
            for _ in range(3):
                forward()
        with torch.npu.graph(self.graph, stream=stream):
            self.output = forward()

    def _plain(self):
        n = self.n
        g, prev, delta, level = self.input.split((n, n, n, 1), dim=1)
        result, history = self.net(gradient=g, history=History(prev, delta, level),
                                   graph=self.gather, pinned=self.mask)
        return torch.cat((result, history.log_scale), dim=1)

    def _optimized(self):
        # Same normalization and FP32 reduction order as upstream node_features.
        # Share one masked_fill and one soft_clip across the three XYZ channels.
        n = self.n
        tiny = torch.finfo(torch.float32).tiny
        channels = self.input[:, :3*n].view(3, n, 3).masked_fill(self.mask[None, :, None], 0.)
        level = self.input[:, 3*n:]
        raw = channels[:1]
        peak = raw.abs().amax(dim=(1, 2), keepdim=True)
        scaled = raw / torch.where(peak > 0, peak, self.one)
        mean_square = scaled.square().sum(dim=(1, 2), keepdim=True) / self.count
        rms = (peak * mean_square.clamp_min(tiny).sqrt()).clamp_min(tiny)
        g, prev = (channels[:2] / rms).split(1)
        delta = channels[2:] / level.exp().clamp_min(tiny)
        features = soft_clip(torch.cat((g, prev, delta), dim=-1))
        hidden, direction = self.net.encode(features[0], self.gather)
        controller = self.net.scale_controller(hidden[None].mean(dim=1, keepdim=True))
        level = (level + controller).clamp_min(MIN_LOG_SCALE)
        return torch.cat((level.exp() * direction[None], level), dim=1)

    def replay(self):
        self.graph.replay()
        return self.output


class HybridReplay:
    """Own graph buffers for this job, including across changes in simulation dt."""

    def __init__(self, solver):
        self.graph = solver.graph
        self.pins = solver.model.pinned
        n = len(self.pins)
        packed = torch.zeros((1, 3*n + 1, 3), device=solver.target, dtype=torch.float32)
        self.host = torch.empty(packed.shape, dtype=packed.dtype, device="cpu", pin_memory=True)
        self.runner = NetworkReplay(solver.network, solver.gather, solver.mask, packed)

    def matches(self, solver):
        # Changing substeps replaces the solver, but shares the exact graph and pins.
        return (self.runner.net is solver.network and self.graph is solver.graph
                and self.pins is solver.model.pinned)

    def update(self, inputs):
        g, old = inputs["gradient"], inputs["history"]
        n = len(self.pins)
        # DAT and moving anchors modify the history on CPU. Read it on every step.
        torch.cat((g, old.last_gradient, old.last_update, old.log_scale), dim=1, out=self.host)
        self.runner.input.copy_(self.host, non_blocking=True)
        packed = self.runner.replay()
        raw = g.detach().masked_fill(self.pins[None, :, None], 0.)
        # A blocking copy guarantees ownership of the result and completion of
        # the host-to-device copy before the host buffer is used again.
        delta, level = packed.cpu().split((n, 1), dim=1)
        return delta, History(raw, delta, level)
