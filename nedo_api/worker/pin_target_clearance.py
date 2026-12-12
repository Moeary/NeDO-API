"""Keep selected moving attachment targets outside the measured collision surfaces."""

import numpy as np
import torch
import warp as wp

from nedo.collision.body import BodyShape, _components


@wp.kernel(enable_backward=False)
def _push_outside(
    targets: wp.array[wp.vec3],
    points: wp.array[wp.vec3],
    parts: wp.array[BodyShape],
    clearance: float,
    output: wp.array[wp.vec3],
):
    index = wp.tid()
    point = targets[index]
    for iteration in range(4):
        push = float(0.0)
        normal = wp.vec3(0.0)
        for part_index in range(parts.shape[0]):
            part = parts[part_index]
            hit = wp.mesh_query_point_sign_winding_number(part.mesh, point, 0.10)
            if hit.result:
                surface = wp.mesh_eval_position(part.mesh, hit.face, hit.u, hit.v)
                offset = point - surface
                distance = wp.length(offset)
                depth = clearance - distance * hit.sign
                if depth > push:
                    if distance > 1.e-7:
                        normal = offset * (hit.sign / distance)
                    else:
                        a = points[part.faces[hit.face, 0]]
                        b = points[part.faces[hit.face, 1]]
                        c = points[part.faces[hit.face, 2]]
                        normal = wp.normalize(wp.cross(b-a, c-a))
                    push = depth
        if push < 1.e-7:
            break
        point = point + normal * push
    output[index] = point


@wp.kernel(enable_backward=False)
def raw_distance(
    targets: wp.array[wp.vec3],
    parts: wp.array[BodyShape],
    distance: wp.array[float],
):
    row = wp.tid()
    point = targets[row]
    nearest = float(1.0e6)
    for k in range(parts.shape[0]):
        part = parts[k]
        hit = wp.mesh_query_point_sign_winding_number(part.mesh, point, 1.0e6)
        if not hit.result:
            nearest = -1.0
        else:
            p = wp.mesh_eval_position(part.mesh, hit.face, hit.u, hit.v)
            nearest = wp.min(nearest, wp.length(point - p) * hit.sign)
    distance[row] = nearest


def is_closed_oriented(faces):
    if np.any((faces == np.roll(faces, 1, axis=1))):
        return False
    directed_edges = np.vstack((faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]))
    pairs = np.sort(directed_edges, axis=1)
    _, labels, multiplicity = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
    balance = np.bincount(labels, weights=np.where(directed_edges[:, 0] < directed_edges[:, 1], 1, -1))
    return bool(np.all(multiplicity == 2) and not np.any(balance))


def project_tracks(body, faces, guides, columns, clearance, body_subframes=None, guide_subframes=None):
    columns = np.asarray(columns, dtype=np.intp)
    components = _components(torch.from_numpy(faces.astype(np.int32, copy=False)))
    skin_points = wp.array(body[0], dtype=wp.vec3, device="cpu")
    skin_numpy = skin_points.numpy()
    shapes = []
    meshes = []
    for component in components:
        triangles = component.numpy()
        mesh = wp.Mesh(points=skin_points, indices=wp.array(triangles.ravel(), dtype=wp.int32, device="cpu"),
                       support_winding_number=True)
        part = BodyShape()
        part.mesh = mesh.id
        part.faces = wp.array(triangles, dtype=wp.int32, device="cpu")
        meshes.append(mesh)
        shapes.append(part)
    part_array = wp.array(shapes, dtype=BodyShape, device="cpu")
    output = wp.empty(len(columns), dtype=wp.vec3, device="cpu")
    distance = wp.empty(len(columns), dtype=wp.float32, device="cpu")
    closed = is_closed_oriented(faces)
    last_pose = None
    last_targets = None
    slack = 0.
    delta = np.empty_like(body[0])
    norm_bound = 3.0**.5

    def project(pose, sample):
        nonlocal last_pose, last_targets, slack
        points = sample[columns]
        if slack > 0. and last_pose is not None:
            target_motion = np.abs(points - last_targets).max()
            remaining = slack - norm_bound * float(target_motion)
            if remaining > 0.:
                # A triangle moves by at most its largest vertex displacement.
                # On a closed oriented surface, a point keeps its side until the surface crosses it.
                np.subtract(pose, last_pose, out=delta)
                np.abs(delta, out=delta)
                if norm_bound * float(delta.max()) < remaining:
                    return
        np.copyto(skin_numpy, pose)
        for mesh in meshes:
            mesh.refit()
        guides_wp = wp.array(points, dtype=wp.vec3, device="cpu")
        wp.launch(_push_outside, len(columns),
                  inputs=[guides_wp, skin_points, part_array, clearance, output], device="cpu")
        projected = output.numpy()
        sample[columns] = projected
        slack = 0.
        if closed and np.array_equal(projected, points):
            wp.launch(raw_distance, len(columns), inputs=[guides_wp, part_array, distance], device="cpu")
            slack = float(distance.numpy().min()) - float(clearance) - .00005
            last_pose = pose
            last_targets = points

    new_guides = guides.copy()
    new_subframes = None if guide_subframes is None else guide_subframes.copy()
    for frame in range(1, len(body)):
        if new_subframes is not None:
            for step in range(body_subframes.shape[1]):
                project(body_subframes[frame-1, step], new_subframes[frame-1, step])
        project(body[frame], new_guides[frame])
    return new_guides, new_subframes
