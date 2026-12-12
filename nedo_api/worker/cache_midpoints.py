"""Capture the midpoint of the existing NeDO integrator without changing its controls."""
from contextlib import contextmanager


class ReplayWithSample:
    def __init__(self, graph, observe):
        self.graph = graph
        self.observe = observe

    def replay(self):
        self.graph.replay()
        self.observe()


class MidpointRecorder:
    def __init__(self, graph_type):
        self.graph_type = graph_type
        self.value = None

    @contextmanager
    def capture(self, solver, state, steps):
        if steps == 1:
            # There is no intermediate solver state when a frame has one step.
            before = state.positions.clone()
            yield
            self.value = .5 * (before + state.positions)
            return
        step_type = type(solver)
        native_step = step_type.step
        native_batch = self.graph_type.run_resident_batch
        lower, upper = steps // 2, (steps + 1) // 2
        moments = {lower, upper}
        stored = {}
        count = 0
        inside_step = False

        def observe(q, ordinal, target):
            if ordinal in moments:
                target[ordinal] = q.clone()

        def step(instance, state, control, **kwargs):
            nonlocal count, inside_step
            if inside_step:
                return native_step(instance, state, control, **kwargs)
            inside_step = True
            try:
                result = native_step(instance, state, control, **kwargs)
            finally:
                inside_step = False
            count += 1
            observe(state.positions, count, stored)
            return result

        def batch(graph, controls, *, do_finish_last):
            nonlocal count
            # A single Solver.step can use one internal CUDA replay.
            if inside_step:
                return native_batch(graph, controls, do_finish_last=do_finish_last)
            original = graph.graph
            sampled = {}
            offset = 0

            def read():
                nonlocal offset
                offset += 1
                observe(graph.state.positions, count + offset, sampled)

            graph.graph = ReplayWithSample(original, read)
            try:
                overflowed = native_batch(graph, controls, do_finish_last=do_finish_last)
            finally:
                graph.graph = original
            if not overflowed:
                assert offset == len(controls)
                count += offset
                stored.update(sampled)
            return overflowed

        step_type.step = step
        self.graph_type.run_resident_batch = batch
        try:
            yield
        finally:
            step_type.step = native_step
            self.graph_type.run_resident_batch = native_batch
        if count != steps or stored.keys() != moments:
            raise RuntimeError("NeDO did not expose the expected substeps for the half-frame cache.")
        self.value = stored[lower] if lower == upper else .5 * (stored[lower] + stored[upper])
