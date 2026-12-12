"""Skin contact at cloth edge midpoints, distributed to the endpoints."""

import numpy as np
import torch
import warp as wp

from .exposed_winding_contact import _exposed_contact, _probe_still_inside
from nedo.collision.body import BodyShape, _outside_bounds
from nedo.warp_utils import KernelLauncher, from_torch, warp_stream


@wp.kernel(enable_backward=False)
def _midpoint_gradient(
    candidate: wp.array[wp.vec3],
    body: wp.array[wp.vec3],
    shapes: wp.array[BodyShape],
    bounds_lo: wp.array2d[float],
    bounds_hi: wp.array2d[float],
    edges: wp.array2d[wp.int32],
    active: wp.array[wp.int32],
    strength: float,
    edge_gradients: wp.array[wp.vec3],
):
    edge = wp.tid()
    if active[0] == 0:
        return
    edge_gradients[edge] = wp.vec3(0.)
    sample = 0.5 * (candidate[edges[edge, 0]] + candidate[edges[edge, 1]])
    for component in range(shapes.shape[0]):
        if _outside_bounds(sample, bounds_lo, bounds_hi, component, 0.012):
            continue
        shape = shapes[component]
        hit = wp.mesh_query_point_sign_winding_number(shape.mesh, sample, 0.012)
        if not hit.result:
            continue
        closest = wp.mesh_eval_position(shape.mesh, hit.face, hit.u, hit.v)
        delta = sample - closest
        length = wp.length(delta)
        if length <= 1.0e-7:
            continue
        distance = hit.sign * length
        if distance >= 0.001:
            continue
        normal = (hit.sign / length) * delta
        if distance < 0.0 and _probe_still_inside(shape.mesh, closest, normal, 0.0015):
            replacement = _exposed_contact(shape, body, sample, 0.012, 0.0015)
            if replacement[0] < 0.0:
                continue
            surface = wp.mesh_eval_position(shape.mesh, int(replacement[0]), replacement[1], replacement[2])
            normal = wp.normalize(surface - sample)
        edge_gradients[edge] += -strength * wp.min(0.005, 0.001 - distance) * normal


@wp.kernel(enable_backward=False)
def _gather_gradients(
    local_vertices: wp.array[int],
    offsets: wp.array[int],
    adjacent_edges: wp.array[int],
    active: wp.array[int],
    edge_gradients: wp.array[wp.vec3],
    gradient: wp.array[wp.vec3],
):
    i = wp.tid()
    if active[0] == 0:
        return
    increment = wp.vec3d(0.)
    for j in range(offsets[i], offsets[i+1]):
        force = edge_gradients[adjacent_edges[j]]
        increment = increment + wp.vec3d(wp.float64(force[0]), wp.float64(force[1]), wp.float64(force[2]))
    if wp.length_sq(increment) > wp.float64(0.):
        index = local_vertices[i]
        gradient[index] = gradient[index] + 0.5 * wp.vec3(float(increment[0]),float(increment[1]),float(increment[2]))


class MidpointSkinContact:
    def __init__(self, body, faces, mask, device, stiffness):
        self.body = body
        selected_faces = faces[mask[faces].all(axis=1)]
        if not len(selected_faces):
            raise ValueError("NeDO Edge Contact needs at least one fully selected cloth triangle.")
        edges = np.concatenate((selected_faces[:, [0, 1]], selected_faces[:, [0, 2]], selected_faces[:, [1, 2]]))
        indexed_edges = np.unique(np.sort(edges, axis=1), axis=0)
        self.activity = torch.zeros(1, dtype=torch.int32, device=device)
        local_vertices, inverse = np.unique(indexed_edges, return_inverse=True)
        owners = inverse.ravel()
        sort_order = np.argsort(owners, kind='stable')
        adjacent_edges = sort_order // 2
        offsets = np.concatenate(([0], np.cumsum(np.bincount(owners))))

        def index(values):
            return from_torch(torch.tensor(values, dtype=torch.int32, device=device), dtype=wp.int32)

        self.edges = index(indexed_edges)
        self.local_vertices = index(local_vertices)
        self.offsets = index(offsets)
        self.adjacent_edges = index(adjacent_edges)
        self.active = from_torch(self.activity, dtype=wp.int32)
        self.edge_gradients = wp.empty(len(indexed_edges), dtype=wp.vec3, device=self.active.device)
        self.strength = 0.35 * stiffness
        self.launcher = KernelLauncher()

    def set_active(self, enabled):
        self.activity.fill_(int(enabled))

    def apply(self, candidate, body_vertices, gradient):
        query = self.body
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(_midpoint_gradient, len(self.edges), inputs=[
                (candidate, wp.vec3), (body_vertices, wp.vec3), query.shape_array,
                query._bounds_lo_wp, query._bounds_hi_wp, self.edges, self.active, self.strength, self.edge_gradients,
            ])
            self.launcher.launch(_gather_gradients, len(self.local_vertices), inputs=[
                self.local_vertices, self.offsets, self.adjacent_edges, self.active, self.edge_gradients,
                (gradient, wp.vec3),
            ])
