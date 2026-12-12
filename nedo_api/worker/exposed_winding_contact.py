"""Recover cloth contact on exposed triangles of an overlapping skin mesh."""

import warp as wp

from nedo.collision.body import BodyShape, _outside_bounds
from nedo.warp_utils import from_torch, warp_stream

from .winding_contact import WindingBodyContact


@wp.func
def _segment_parameter(point: wp.vec3, a: wp.vec3, b: wp.vec3):
    edge = b - a
    return wp.clamp(wp.dot(point-a, edge) / wp.max(wp.dot(edge, edge), 1.0e-15), 0.0, 1.0)


@wp.func
def _triangle_uv(point: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    ab = b-a
    ac = c-a
    ap = point-a
    ab2 = wp.dot(ab, ab)
    ac2 = wp.dot(ac, ac)
    mixed = wp.dot(ab, ac)
    determinant = ab2*ac2 - mixed*mixed
    if determinant > 1.0e-16:
        along_a = wp.dot(ap, ab)
        along_b = wp.dot(ap, ac)
        v = (along_a*ac2 - along_b*mixed) / determinant
        w = (along_b*ab2 - along_a*mixed) / determinant
        u = 1.0-v-w
        if u >= 0.0 and v >= 0.0 and w >= 0.0:
            return wp.vec2(u, v)
    ab_t = _segment_parameter(point, a, b)
    bc_t = _segment_parameter(point, b, c)
    ca_t = _segment_parameter(point, c, a)
    ab_diff = point - wp.lerp(a, b, ab_t)
    bc_diff = point - wp.lerp(b, c, bc_t)
    ca_diff = point - wp.lerp(c, a, ca_t)
    ab_d2 = wp.dot(ab_diff, ab_diff)
    bc_d2 = wp.dot(bc_diff, bc_diff)
    ca_d2 = wp.dot(ca_diff, ca_diff)
    if ab_d2 <= bc_d2 and ab_d2 <= ca_d2:
        return wp.vec2(1.0-ab_t, ab_t)
    if bc_d2 <= ca_d2:
        return wp.vec2(0.0,1.0-bc_t)
    return wp.vec2(ca_t,0.0)


@wp.func
def _probe_still_inside(mesh: wp.uint64, surface: wp.vec3, direction: wp.vec3, probe_m: float):
    probe = wp.mesh_query_point_sign_winding_number(mesh, surface + probe_m*direction, .035)
    return probe.result and probe.sign < 0.0


@wp.func
def _exposed_contact(
    shape: BodyShape, body: wp.array[wp.vec3], point: wp.vec3, limit: float, probe_m: float,
):
    bounds = wp.vec3(limit)
    query = wp.mesh_query_aabb(shape.mesh, point-bounds, point+bounds)
    face = int(0)
    best_d2 = float(limit*limit)
    best = wp.vec3(-1.0,0.0,0.0)
    while wp.mesh_query_aabb_next(query, face):
        a = body[shape.faces[face,0]]
        b = body[shape.faces[face,1]]
        c = body[shape.faces[face,2]]
        uv = _triangle_uv(point, a, b, c)
        surface = a*uv[0] + b*uv[1] + c*(1.0-uv[0]-uv[1])
        delta = surface-point
        d2 = wp.dot(delta,delta)
        if d2 >= best_d2 or d2 < 1.0e-12:
            continue
        direction = delta / wp.sqrt(d2)
        normal = wp.normalize(wp.cross(b-a,c-a))
        if wp.dot(direction, normal) < 0.2:
            continue
        if _probe_still_inside(shape.mesh, surface, direction, probe_m):
            continue
        best_d2 = d2
        best = wp.vec3(float(face),uv[0],uv[1])
    return best


@wp.func
def _guided_surface(shape: BodyShape, body: wp.array[wp.vec3], point: wp.vec3,
                    heading: wp.vec3, reach: float, probe_m: float):
    box = wp.vec3(reach)
    cursor = wp.mesh_query_aabb(shape.mesh, point-box, point+box)
    face = int(0)
    closest = wp.vec3(-1., 0., 0.)
    score = float(1.e8)
    while wp.mesh_query_aabb_next(cursor, face):
        a = body[shape.faces[face,0]]
        b = body[shape.faces[face,1]]
        c = body[shape.faces[face,2]]
        uv = _triangle_uv(point, a, b, c)
        site = uv[0]*a + uv[1]*b + (1.-uv[0]-uv[1])*c
        delta = site - point
        length = wp.length(delta)
        if length < 1.e-6 or length > reach:
            continue
        direction = delta / length
        alignment = wp.dot(direction, heading)
        if alignment < .25 or wp.dot(direction, wp.normalize(wp.cross(b-a,c-a))) < .2:
            continue
        cost = length + .006*(1.-alignment)
        if cost >= score or _probe_still_inside(shape.mesh, site, direction, probe_m):
            continue
        score = cost
        closest = wp.vec3(float(face), uv[0], uv[1])
    return closest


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
    rescue_mask: wp.array[wp.int32],
    bounded_limit: wp.array[float],
    guide_directions: wp.array[wp.vec3],
    guide_active: wp.array[wp.int32],
    guide_extra: float,
    probe_m: float,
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
    face = int(contact.face)
    bary = wp.vec2(contact.u, contact.v)
    base_a = body_next[shape.faces[face, 0]]
    base_b = body_next[shape.faces[face, 1]]
    base_c = body_next[shape.faces[face, 2]]
    base_surface = base_a * bary[0] + base_b * bary[1] + base_c * (1.0 - bary[0] - bary[1])
    separation = point - base_surface
    length = wp.length(separation)
    outward = wp.normalize(wp.cross(base_b - base_a, base_c - base_a))
    if length > 1.0e-7:
        outward = separation * (contact.sign / length)
    recovered = bool(False)
    original = rescue_mask.shape[0] > 0 and rescue_mask[i] != 0
    limit = float(0.0)
    if bounded_limit.shape[0] > 0 and component == 0 and not original:
        limit = bounded_limit[i]
    if (original or limit > 0.0) and contact.sign < 0.0:
        if _probe_still_inside(shape.mesh, base_surface, outward, probe_m):
            selected = _exposed_contact(shape, body_next, point, wp.min(max_distance, 0.035), probe_m)
            if selected[0] >= 0.0:
                face = int(selected[0])
                bary = wp.vec2(selected[1], selected[2])
                recovered = True
    guide_reach = float(0.)
    if (guide_active.shape[0] != 0 and guide_active[0] != 0 and component == 0
            and wp.length_sq(guide_directions[i]) > .5 and contact.sign < 0.):
        guide = guide_directions[i]
        old_a = body_next[shape.faces[face,0]]
        old_b = body_next[shape.faces[face,1]]
        old_c = body_next[shape.faces[face,2]]
        site = old_a*bary[0]+old_b*bary[1]+old_c*(1.-bary[0]-bary[1])
        difference = site - point
        if wp.length_sq(difference) > 1.e-12 and wp.dot(wp.normalize(difference),guide) < .35:
            reach = wp.min(max_distance,wp.length(difference)+guide_extra)
            preferred = _guided_surface(shape,body_next,point,guide,reach,probe_m)
            if preferred[0] >= 0.:
                face = int(preferred[0])
                bary = wp.vec2(preferred[1], preferred[2])
                recovered = True
                pa1 = body_next[shape.faces[face,0]]
                pb1 = body_next[shape.faces[face,1]]
                pc1 = body_next[shape.faces[face,2]]
                recovered_site = pa1*bary[0]+pb1*bary[1]+pc1*(1.-bary[0]-bary[1])
                recovery_direction = wp.normalize(recovered_site-point)
                alignment = wp.dot(recovery_direction,guide)
                # Spread large sideways corrections across consecutive substeps.
                gain = wp.clamp((alignment-.25)/.3,0.,1.)
                cap = wp.lerp(length+.0015, reach, gain)
                guide_reach = wp.min(reach,cap)
    a = shape.faces[face, 0]
    b = shape.faces[face, 1]
    c = shape.faces[face, 2]
    u, v = bary[0], bary[1]
    w = 1.0 - u - v
    pa, pb, pc = body_next[a], body_next[b], body_next[c]
    surface = pa * u + pb * v + pc * w
    if recovered:
        outward = wp.normalize(surface - point)
    surface_step = (pa - body_previous[a]) * u + (pb - body_previous[b]) * v + (pc - body_previous[c]) * w
    use_motion = motion_margin > 0.0
    if motion_mask.shape[0] > 0:
        use_motion = use_motion and motion_mask[i] != 0
    if use_motion:
        advance = wp.clamp(wp.dot(surface_step, outward), 0.0, motion_margin)
        surface = surface + outward * advance
    if guide_reach > 0. and wp.dot(surface-point, outward) > guide_reach:
        surface = point + outward * guide_reach
    if recovered and limit > 0.0 and wp.dot(surface-point, outward) > length + limit:
        surface = point + outward * (length + limit)
    points[i, component] = surface
    motion[i, component] = surface_step
    normals[i, component] = outward


class ExposedWindingBodyContact(WindingBodyContact):
    """Use exposed-surface recovery only for vertices in the requested group."""

    def __init__(self, faces, search_limit, local_margin, motion_margin, motion_mask, exposed_mask,
                 bounded_limits=None, guide=None):
        super().__init__(faces, search_limit, local_margin, motion_margin, motion_mask)
        self.exposed_mask = exposed_mask
        self._exposed_wp = from_torch(exposed_mask, dtype=wp.int32)
        self.bounded_limits = bounded_limits
        device = self._exposed_wp.device
        if guide is None:
            self._guide_directions = wp.empty(0, dtype=wp.vec3, device=device)
            self._guide_active = wp.empty(0, dtype=wp.int32, device=device)
            self._guide_extra = 0.
        else:
            directions, active, self._guide_extra = guide
            self._guide_directions = from_torch(directions, dtype=wp.vec3)
            self._guide_active = from_torch(active, dtype=wp.int32)
        self._bounded_wp = (wp.empty(0, dtype=wp.float32, device=self._exposed_wp.device)
                            if bounded_limits is None else from_torch(bounded_limits, dtype=wp.float32))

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
                    self._exposed_wp,
                    self._bounded_wp,
                    self._guide_directions,
                    self._guide_active,
                    self._guide_extra,
                    0.0015,
                    (target.collision_points, wp.vec3),
                    (target.collision_displacement, wp.vec3),
                    (target.collision_normals, wp.vec3),
                ],
            )
        self._offset_planes(target)
