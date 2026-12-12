"""Contact planes from the winding number of the evaluated skin mesh."""

import warp as wp

from nedo.collision.body import BodyShape, _outside_bounds
from nedo.warp_utils import from_torch, warp_stream

from .contact_clearance import BodyClearanceQuery


@wp.kernel(enable_backward=False)
def _contact_planes(
    cloth: wp.array[wp.vec3],
    body_previous: wp.array[wp.vec3],
    body_next: wp.array[wp.vec3],
    shapes: wp.array[BodyShape],
    bounds_lo: wp.array2d[float],
    bounds_hi: wp.array2d[float],
    max_distance: float,
    motion_margin: float,
    motion_mask: wp.array[wp.int32],
    points: wp.array2d[wp.vec3],
    motion: wp.array2d[wp.vec3],
    normals: wp.array2d[wp.vec3],
):
    i, component = wp.tid()
    point = cloth[i]
    up = wp.vec3(0.0, 1.0, 0.0)
    points[i, component] = point - 1.0e8 * up
    motion[i, component] = wp.vec3(0.0)
    normals[i, component] = up
    if _outside_bounds(point, bounds_lo, bounds_hi, component, max_distance):
        return
    shape = shapes[component]
    contact = wp.mesh_query_point_sign_winding_number(shape.mesh, point, max_distance)
    if not contact.result:
        return
    a = shape.faces[contact.face, 0]
    b = shape.faces[contact.face, 1]
    c = shape.faces[contact.face, 2]
    u, v = contact.u, contact.v
    w = 1.0 - u - v
    pa, pb, pc = body_next[a], body_next[b], body_next[c]
    surface = pa * u + pb * v + pc * w
    separation = point - surface
    length = wp.length(separation)
    outward = wp.normalize(wp.cross(pb - pa, pc - pa))
    if length > 1.0e-7:
        outward = separation * (contact.sign / length)
    surface_step = (pa - body_previous[a]) * u + (pb - body_previous[b]) * v + (pc - body_previous[c]) * w
    use_motion = motion_margin > 0.0
    if motion_mask.shape[0] > 0:
        use_motion = use_motion and motion_mask[i] != 0
    if use_motion:
        advance = wp.clamp(wp.dot(surface_step, outward), 0.0, motion_margin)
        surface = surface + outward * advance
    points[i, component] = surface
    motion[i, component] = surface_step
    normals[i, component] = outward


class WindingBodyContact(BodyClearanceQuery):
    """Use the same signed contact planes in Python and captured CUDA steps."""

    def __init__(self, faces, search_limit, local_margin, motion_margin=0.0, motion_mask=None):
        super().__init__(faces, search_limit, local_margin)
        self.motion_margin = motion_margin
        self.motion_mask = motion_mask
        self.motion_mask_wp = None

    def refit(self, body, *, merged=True, update_bounds=True):
        device = wp.device_from_torch(body.device)
        if self.points is None:
            self.points = body.contiguous().clone()
            self.motion_mask_wp = (wp.empty(0, dtype=wp.int32, device=device) if self.motion_mask is None
                                   else from_torch(self.motion_mask, dtype=wp.int32))
            vertices = from_torch(self.points, dtype=wp.vec3)
            for faces, indices in zip(self.components, self.component_indices):
                mesh = wp.Mesh(
                    points=vertices, indices=from_torch(indices), support_winding_number=True,
                )
                self.component_meshes.append(mesh)
                shape = BodyShape()
                shape.mesh = mesh.id
                shape.faces = from_torch(faces)
                self.shapes.append(shape)
            self.shape_array = wp.array(self.shapes, dtype=BodyShape, device=device)
        else:
            self.points.copy_(body)
            vertices = from_torch(self.points, dtype=wp.vec3)
            self._refit_components(device)
        if update_bounds:
            self._update_bounds(vertices, device)

    def query(self, candidate, body_next, body_current=None, *, max_dist=1e8):
        target = self.allocate_planes(len(candidate), candidate.device)
        previous = body_next if body_current is None else body_current
        self.query_into(candidate, body_next, previous, target, max_dist=max_dist)
        return target

    def query_into(self, candidate, body_next, body_current, target, *,
                   max_dist=1e8, cull_radius=0.0, prev_faces=None, refit=True):
        distance = min(max_dist, self.search_limit)
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            if refit or self.points is None:
                self.refit(body_next)
            self.launcher.launch(
                _contact_planes, (len(candidate), len(self.components)),
                inputs=[
                    (candidate, wp.vec3),
                    (body_current, wp.vec3),
                    (body_next, wp.vec3),
                    self.shape_array,
                    self._bounds_lo_wp,
                    self._bounds_hi_wp,
                    distance,
                    self.motion_margin,
                    self.motion_mask_wp,
                    (target.collision_points, wp.vec3),
                    (target.collision_displacement, wp.vec3),
                    (target.collision_normals, wp.vec3),
                ],
            )
        self._offset_planes(target)
