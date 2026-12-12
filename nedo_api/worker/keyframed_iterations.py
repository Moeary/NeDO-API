"""Adapt the CUDA graph finish step to the iteration limit for the current frame."""

from contextlib import contextmanager
from inspect import signature

import warp as wp

from nedo.solver import graph
from nedo.solver.graph import ITER_INDEX, _LIMIT, _REFRESH


@wp.kernel(enable_backward=False)
def _finish_with_frame_limit(candidate: wp.array[wp.vec3], positions: wp.array[wp.vec3],
                             velocity: wp.array[wp.vec3], previous_velocity: wp.array[wp.vec3],
                             status: wp.array[int], finish_flag: wp.array[int], dt: float, total_iters: int):
    if finish_flag[0] == 0 or status[ITER_INDEX] != status[_LIMIT] or status[_REFRESH] != 0:
        return
    index = wp.tid()
    previous_velocity[index] = velocity[index]
    velocity[index] = (candidate[index] - positions[index]) / dt
    positions[index] = candidate[index]


@contextmanager
def frame_iteration_support():
    # NeDO's graph already receives a limit for every step. Its finish kernel
    # in the supported runtime uses the count captured when building the graph.
    previous = graph._maybe_finish
    if signature(previous.func).parameters.keys() != signature(_finish_with_frame_limit.func).parameters.keys():
        raise RuntimeError("CUDA 运行环境的结束内核接口与关键帧迭代不兼容")
    graph._maybe_finish = _finish_with_frame_limit
    try:
        yield
    finally:
        graph._maybe_finish = previous
