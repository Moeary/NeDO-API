"""CPU broad and narrow phase for cloth. Retain Warp energy and DAT projection."""
import torch
import warp as wp

from nedo.collision.body import triangle_closest_point
from nedo.state import ContactPairs
from nedo.warp_utils import from_torch

wp.set_module_options({"enable_backward": False})


@wp.kernel
def query(tree: wp.uint64, x: wp.array[wp.vec3], elements: wp.array2d[wp.int32],
          exclude: wp.array[wp.int64], radius: float, epsilon: float, vt: bool,
          offsets: wp.array[wp.int32], targets: wp.array[wp.int32], fill: bool):
    i = wp.tid()
    p, q = wp.vec3(0.), wp.vec3(0.)
    if vt:
        p = x[i]
        q = x[i]
    else:
        p = x[elements[i, 0]]
        q = x[elements[i, 1]]
    margin = wp.vec3(radius + 1.0e-6)
    search = wp.bvh_query_aabb(tree, wp.min(p, q) - margin, wp.max(p, q) + margin)
    j = int(0)
    count = int(0)
    while wp.bvh_query_next(search, j):
        if not vt and j <= i:
            continue
        key = wp.int64(i) * wp.int64(elements.shape[0]) + wp.int64(j)
        loc = wp.lower_bound(exclude, key)
        if loc < exclude.shape[0] and exclude[loc] == key:
            continue
        a, b = x[elements[j, 0]], x[elements[j, 1]]
        dist = float(0.)
        if vt:
            c = x[elements[j, 2]]
            closest, bary = triangle_closest_point(a, b, c, p)
            dist = wp.length(closest - p)
        else:
            dist = wp.closest_point_edge_edge(p, q, a, b, epsilon)[2]
        if dist < radius:
            if fill:
                targets[offsets[i] + count] = j
            count += 1
    if not fill:
        offsets[i + 1] = count


def pairs(x, elements, exclude, radius, eps, vt):
    corners = x[elements]
    lo, hi = corners.amin(1), corners.amax(1)
    tree = wp.Bvh(from_torch(lo, dtype=wp.vec3), from_torch(hi, dtype=wp.vec3),
                  constructor="median")
    n = len(x) if vt else len(elements)
    cells = elements.int().contiguous()
    inputs = [wp.uint64(tree.id), from_torch(x, dtype=wp.vec3), from_torch(cells),
              from_torch(exclude), float(radius), float(eps), vt]
    counts = torch.zeros(n+1, dtype=torch.int32)
    targets = torch.empty(0, dtype=torch.int32)
    wp.launch(query, n, inputs=inputs + [from_torch(counts), from_torch(targets), False], device="cpu")
    # Check the full size before narrowing the offsets consumed by the Warp kernel.
    offsets = counts.cumsum(0, dtype=torch.int64)
    size = int(offsets[-1])
    if size > 67_108_864:
        raise ValueError("Contact pairs exceed the per-query budget")
    offsets = offsets.int()
    if size == 0:
        return targets, targets
    targets = torch.empty(size, dtype=torch.int32)
    wp.launch(query, n, inputs=inputs + [from_torch(offsets), from_torch(targets), True], device="cpu")
    sources = torch.arange(n, dtype=torch.int32).repeat_interleave(counts[1:].long())
    return sources, targets


class CPUDetector:
    """Two passes to size each row exactly. No truncated candidate buffers."""
    def __init__(self):
        self.stats = dict(queries=0, max_vt=0, max_ee=0)

    def detect(self, x, radius, *, capture=False):
        if capture or not x.is_cpu:
            raise ValueError("CPUDetector requires CPU positions and cuda_graph=False")
        m = self.model
        v, f = pairs(x, m.faces, m.vertex_triangle_filter, radius, self.config.edge_eps, True)
        a, b = pairs(x, m.edges, m.edge_edge_filter, radius, self.config.edge_eps, False)
        self.stats["queries"] += 1
        self.stats["max_vt"] = max(self.stats["max_vt"], len(v))
        self.stats["max_ee"] = max(self.stats["max_ee"], len(a))
        return ContactPairs(v, f, a, b)
