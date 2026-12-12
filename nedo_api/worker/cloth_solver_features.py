"""Apply optional cloth update rules in the worker's plain and captured steps."""

from contextlib import contextmanager

import warp as wp

from nedo.solver import graph
from nedo.solver.graph import ITER_INDEX
from nedo.solver.solver import Solver
from nedo.warp_utils import from_torch, warp_stream


@wp.kernel(enable_backward=False)
def _limit_updates(update: wp.array[wp.vec3], factors: wp.array[float],
                   state: wp.array[int], base: int):
    index = wp.tid()
    if state[ITER_INDEX] >= base and factors[index] != 1.0:
        update[index] = update[index] * factors[index]


class ExtraUpdates:
    def __init__(self, factors, base):
        self.factors = factors
        self.factors_wp = from_torch(factors, dtype=wp.float32)
        self.base = base

    def in_graph(self, update, status):
        update = update.contiguous()
        with wp.ScopedStream(warp_stream(update.device), sync_enter=False, sync_exit=False):
            wp.launch(_limit_updates, len(self.factors),
                      inputs=[from_torch(update[0], dtype=wp.vec3), self.factors_wp, status, self.base])
        return update


@contextmanager
def cloth_feature_support():
    # IterationGraph builds its own StitchEnergy when it captures an attachment.
    # At the network boundary both paths have already assembled that gradient.
    capture = graph.IterationGraph._capture_graph
    plain_inputs = Solver.network_inputs
    plain_evaluate = Solver.evaluate_update

    def capture_with_cloth_features(instance, state, control):
        midpoint = getattr(instance.solver, "edge_skin_contact", None)
        limits = getattr(instance.solver, "extra_updates", None)
        bend = getattr(instance.solver, "sewing_bend", None)
        network = instance.network

        def network_with_cloth_features(**inputs):
            if midpoint is not None:
                midpoint.apply(instance.state.candidate, instance.control.body_next, inputs["gradient"][0])
            if bend is not None:
                bend.apply(instance.state.candidate, inputs["gradient"][0])
            update, history = network(**inputs)
            if limits is not None:
                update = limits.in_graph(update, instance.status_wp)
            return update, history

        instance.network = network_with_cloth_features
        try:
            return capture(instance, state, control)
        finally:
            instance.network = network

    def inputs_with_cloth_features(instance, state, candidate, **kwargs):
        inputs = plain_inputs(instance, state, candidate, **kwargs)
        midpoint = getattr(instance, "edge_skin_contact", None)
        if midpoint is not None:
            midpoint.apply(candidate, instance.body_query.points, inputs["gradient"][0])
        bend = getattr(instance, "sewing_bend", None)
        if bend is not None:
            bend.apply(candidate, inputs["gradient"][0])
        return inputs

    def evaluate_with_limits(instance, state, control, update, history, **kwargs):
        limits = getattr(instance, "extra_updates", None)
        if limits is not None and state.iteration >= limits.base:
            update = update * limits.factors[:, None]
        return plain_evaluate(instance, state, control, update, history, **kwargs)

    graph.IterationGraph._capture_graph = capture_with_cloth_features
    Solver.network_inputs = inputs_with_cloth_features
    Solver.evaluate_update = evaluate_with_limits
    try:
        yield
    finally:
        graph.IterationGraph._capture_graph = capture
        Solver.network_inputs = plain_inputs
        Solver.evaluate_update = plain_evaluate
