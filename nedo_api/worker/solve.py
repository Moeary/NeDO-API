"""Blender NPZ validation, controls and cloth solving for CUDA and Ascend."""

from contextlib import nullcontext
from dataclasses import replace
import json
import os
from pathlib import Path
import time


def load_job(input_path, np):
    def coordinates(key, ndim):
        source = data[key]
        if source.ndim != ndim or source.shape[-1] != 3 or not np.isfinite(source).all():
            raise ValueError(f"{key} must have {ndim} dimensions, finite XYZ coordinates.")
        result = np.ascontiguousarray(source, dtype=np.float32)
        if not np.isfinite(result).all():
            raise ValueError(f"{key} is outside the FP32 range.")
        return result

    def indices(key, width, vertex_count, optional=False):
        shape = (0, width) if width else (0,)
        source = data.get(key, np.empty(shape, dtype=np.int32)) if optional else data[key]
        if source.shape[1:] != shape[1:] or source.ndim != len(shape):
            raise ValueError(f"{key} has an unexpected index shape.")
        if not np.issubdtype(source.dtype, np.integer):
            raise ValueError(f"{key} requires integer indices.")
        if source.size and (int(source.min()) < 0 or int(source.max()) >= vertex_count):
            raise ValueError(f"{key} contains an out-of-range vertex index.")
        return np.ascontiguousarray(source, dtype=np.int32)

    def scalar(key, cast, default=None, minimum=0):
        source = data[key] if default is None else data.get(key, default)
        value = cast(np.asarray(source).item())
        if not np.isfinite(value) or value < minimum:
            raise ValueError(f"{key} must be at least {minimum}.")
        return value

    with np.load(input_path, allow_pickle=False) as data:
        rest = coordinates("rest", 2)
        positions = coordinates("positions", 2)
        body = coordinates("body_positions", 3)
        if rest.shape != positions.shape or len(rest) < 3 or len(body) == 0:
            raise ValueError("Cloth shapes differ, cloth is empty, or no frames were supplied.")
        faces = indices("faces", 3, len(rest))
        body_faces = indices("body_faces", 3, body.shape[1])
        if not len(faces) or (body.shape[1] and not len(body_faces)):
            raise ValueError("Cloth and any nonempty collider must have triangular surfaces.")
        if len(np.unique(faces)) != len(rest):
            raise ValueError("Cloth contains loose vertices. Remove them before solving.")
        stitches = indices("stitches", 2, len(rest))
        raw_pins = indices("pin_indices", None, len(rest), optional=True)
        skin_track = skin_limit = None
        if "skin_targets" in data or "skin_limit" in data:
            skin_track = coordinates("skin_targets", 3)
            skin_limit = scalar("skin_limit", float, minimum=1.e-6)
            if (skin_track.shape != (len(body), len(positions), 3) or skin_limit > .050001
                    or not np.allclose(skin_track[0], positions, rtol=0, atol=1.e-6)):
                raise ValueError("Skin guidance needs one matching pose per frame and up to 50 mm travel.")
        pins, pin_order = np.unique(raw_pins, return_index=True)
        pin_frames = None
        if "pin_targets" in data:
            pin_frames = coordinates("pin_targets", 3)
            if pin_frames.shape != (len(body), len(raw_pins), 3) or len(pins) != len(raw_pins):
                raise ValueError("pin_targets requires one trajectory per distinct pin index.")
            pin_frames = pin_frames[:, pin_order]
            if not np.allclose(pin_frames[0], positions[pins], rtol=0, atol=1e-6):
                raise ValueError("Initial pin targets must match the starting cloth positions.")
        protected_pins = indices("protected_pin_indices", None, len(rest), optional=True)
        protected_columns = np.flatnonzero(np.isin(pins, protected_pins))
        if len(protected_pins) and (pin_frames is None or not len(body_faces)
                                  or len(protected_columns) != len(np.unique(protected_pins))):
            raise ValueError("Protected attachments require moving pin tracks on the collision mesh.")
        tacks = None
        if any(key in data for key in ("tack_indices", "tack_targets", "tack_strengths")):
            tack_indices = indices("tack_indices", None, len(rest))
            tack_targets = coordinates("tack_targets", 3)
            tack_strengths = np.asarray(data["tack_strengths"], dtype=np.float32)
            if len(np.unique(tack_indices)) != len(tack_indices) or np.intersect1d(tack_indices, pins).size:
                raise ValueError("Temporary tack indices must be distinct and separate from pinned vertices.")
            if tack_targets.shape != (len(body), len(tack_indices), 3):
                raise ValueError("tack_targets requires one trajectory per tack index.")
            if tack_strengths.shape != (len(body),) or not np.isfinite(tack_strengths).all() or (tack_strengths < 0).any():
                raise ValueError("tack_strengths requires one finite, nonnegative value per frame.")
            if not np.allclose(tack_targets[0], positions[tack_indices], rtol=0, atol=1e-6):
                raise ValueError("Initial tack targets must match the starting cloth positions.")
            if len(tack_indices) and tack_strengths.any():
                tacks = tack_indices, tack_targets, tack_strengths
        fps = scalar("fps", float, minimum=0.01)
        substeps = scalar("substeps", int, minimum=1)
        iterations = scalar("iterations", int, minimum=1)
        iterations_by_frame = None
        if "iterations_by_frame" in data:
            track = data["iterations_by_frame"]
            if (track.shape != (len(body),) or not np.issubdtype(track.dtype, np.integer)
                    or np.any((track < 1) | (track > 200))):
                raise ValueError("iterations_by_frame requires one integer from 1 to 200 per frame.")
            iterations = int(track[1])
            if np.any(track[1:] != iterations):
                iterations_by_frame = track
        subframes = None
        subframe_keys = {"body_subframe_steps", "body_subframes", "pin_subframes", "tack_subframes"}
        if subframe_keys.intersection(data.files):
            if "body_subframe_steps" not in data or "body_subframes" not in data:
                raise ValueError("Intermediate collider samples require both body_subframe_steps and body_subframes.")
            steps = data["body_subframe_steps"]
            if (steps.ndim != 1 or not len(steps) or not np.issubdtype(steps.dtype, np.integer) or
                    not (0 < steps[0] and steps[-1] < substeps) or np.any(steps[1:] <= steps[:-1])):
                raise ValueError("body_subframe_steps must be increasing integers strictly inside one frame.")
            if not body.shape[1]:
                raise ValueError("Intermediate samples require a collision mesh.")

            def intermediate_samples(key, reference):
                if key not in data:
                    return None
                samples = coordinates(key, 4)
                if reference is None or samples.shape != (len(body) - 1, len(steps), *reference.shape[1:]):
                    raise ValueError(f"{key} must match the collider trajectory and corresponding integer-frame samples.")
                return samples

            sampled_body = intermediate_samples("body_subframes", body)
            sampled_pins = intermediate_samples("pin_subframes", pin_frames)
            sampled_tacks = intermediate_samples("tack_subframes", tacks[1] if tacks is not None else None)
            if sampled_pins is not None:
                sampled_pins = sampled_pins[:, :, pin_order]
            subframes = tuple(int(step) for step in steps), sampled_body, sampled_pins, sampled_tacks
        dense_samples = None
        if {"dense_range", "dense_frames", "dense_body_subframes", "dense_pin_subframes",
            "dense_tack_subframes"}.intersection(data.files):
            if "dense_frames" in data:
                if "dense_range" in data:
                    raise ValueError("Provide dense_frames or dense_range.")
                frames = data["dense_frames"]
                if (frames.ndim != 1 or not len(frames) or not np.issubdtype(frames.dtype, np.integer)
                        or frames[0] < 1 or frames[-1] >= len(body) or (frames[1:] <= frames[:-1]).any()):
                    raise ValueError("dense_frames must be sorted unique frame indices inside the solved frames.")
                frames = frames.astype(np.int32)
            else:
                window = data.get("dense_range", np.empty(0))
                if (window.shape != (2,) or not np.issubdtype(window.dtype, np.integer)
                        or not (1 <= window[0] <= window[1] < len(body))):
                    raise ValueError("dense_range must be a collider interval inside the solved frames.")
                frames = np.arange(window[0], window[1]+1, dtype=np.int32)
            if not body.shape[1]:
                raise ValueError("Dense subframes require an evaluated collision mesh.")
            prefix = len(frames), 2 * substeps - 1
            samples = []
            for key, reference in (("dense_body_subframes", body), ("dense_pin_subframes", pin_frames),
                                   ("dense_tack_subframes", tacks[1] if tacks is not None else None)):
                if reference is None and key not in data:
                    samples.append(None)
                    continue
                if reference is None or key not in data:
                    raise ValueError(f"{key} must match the corresponding integer-frame trajectory.")
                track = coordinates(key, 4)
                if track.shape != prefix + reference.shape[1:]:
                    raise ValueError(f"{key} does not match the dense frame range and substeps.")
                samples.append(track[:, :, pin_order] if key == "dense_pin_subframes" else track)
            dense_samples = frames, *samples
        sewing = None
        if {"sewing_hinges", "sewing_angles", "sewing_weights", "sewing_gain"}.intersection(data.files):
            hinges = indices("sewing_hinges", 6, len(rest))
            angles, weights, gain = (np.ascontiguousarray(data[key], dtype=np.float32)
                                     for key in ("sewing_angles", "sewing_weights", "sewing_gain"))
            if (not len(hinges) or angles.shape != (len(hinges),) or weights.shape != angles.shape
                    or gain.shape != (len(body),) or not all(np.isfinite(array).all() for array in (angles, weights, gain))
                    or (weights <= 0).any() or (gain < 0).any() or (gain > 1).any()):
                raise ValueError("Sewing bend needs valid hinges, positive weights and one gain per frame.")
            if gain[1:].any():
                sewing = hinges, angles, weights, gain
        material = {
            key: scalar(key, float, minimum=1e-8 if key == "density" else 0)
            for key in ("density", "tri_ke", "tri_ka", "edge_ke", "friction", "cloth_friction")
            if key in data
        }
        face_fabrics = {}
        for key, minimum in (("face_density", 1e-8), ("face_edge_ke", 0.0)):
            if key in data:
                values = np.asarray(data[key], dtype=np.float32)
                if (values.shape != (len(faces),) or not np.isfinite(values).all()
                        or np.any((values < minimum) & (values != -1))):
                    raise ValueError(f"{key} needs one valid coefficient or -1 per cloth triangle.")
                face_fabrics[key] = values
        if {"fabric_blend", "blend_density", "blend_edge_ke"}.intersection(data.files):
            if "fabric_blend" not in data or not {"blend_density", "blend_edge_ke"}.intersection(data.files):
                raise ValueError("Fabric blending requires face weights and at least one target coefficient.")
            blend = np.asarray(data["fabric_blend"], dtype=np.float32)
            if (blend.shape != (len(faces),) or not np.isfinite(blend).all()
                    or (blend < 0).any() or (blend > 1).any()):
                raise ValueError("Fabric blending weights must be between zero and one per triangle.")
            face_fabrics["fabric_blend"] = blend
            for key, minimum in (("blend_density", 1.e-8), ("blend_edge_ke", 0.)):
                if key in data:
                    face_fabrics[key] = scalar(key, float, minimum=minimum)
        if "paper_xy" in data or "face_directional_bend" in data:
            if "paper_xy" not in data or "face_directional_bend" not in data:
                raise ValueError("Directional bending requires paper coordinates and material ratios.")
            paper = np.asarray(data["paper_xy"],dtype=np.float32)
            ratios = np.asarray(data["face_directional_bend"],dtype=np.float32)
            if paper.shape!=(len(rest),2) or not np.isfinite(paper).all():
                raise ValueError("Paper coordinates must cover every cloth vertex.")
            if (ratios.shape!=(len(faces),3) or not np.isfinite(ratios).all()
                    or not ((ratios>0).all(axis=1)|(ratios==0).all(axis=1)).all()):
                raise ValueError("Each direction ratio must be positive, or all zero for isotropic behavior.")
            face_fabrics.update(paper_xy=paper,face_directional_bend=ratios)
        stitch_stiffness = scalar("stitch_stiffness", float, default=10.0)
        fit_contacts = bool(np.asarray(data.get("fit_contacts", False)).item())
        mesh_contacts = bool(np.asarray(data.get("mesh_contacts", False)).item())
        winding_body_contacts = bool(np.asarray(data.get("winding_body_contacts", False)).item())
        motion_margin = scalar("body_motion_margin_m", float, default=0)
        motion_contact = (indices("motion_contact_indices", None, len(rest))
                          if "motion_contact_indices" in data else None)
        exposed_contact = np.unique(indices("exposed_contact_indices", None, len(rest), optional=True))
        if len(exposed_contact) and (not winding_body_contacts or not len(body_faces)):
            raise ValueError("Exposed contacts require winding contacts and a body mesh.")
        bounded_contacts = None
        bounded_keys = ("bounded_contact_vertices", "bounded_contact_offsets",
                        "bounded_contact_frames", "bounded_contact_limits")
        if any(key in data for key in bounded_keys):
            if not all(key in data for key in bounded_keys):
                raise ValueError("Bounded exposed-surface contacts require vertices, offsets, frames, and limits.")
            chosen = indices("bounded_contact_vertices", None, len(rest))
            offsets = indices("bounded_contact_offsets", None, len(chosen) + 1)
            frames = indices("bounded_contact_frames", 2, len(body))
            limits = np.asarray(data["bounded_contact_limits"], dtype=np.float32)
            if (not len(frames) or len(offsets) != len(frames) + 1 or offsets[0] != 0
                    or offsets[-1] != len(chosen) or (np.diff(offsets) <= 0).any()
                    or (frames[:, 0] < 1).any() or (frames[:, 0] > frames[:, 1]).any()
                    or limits.shape != (len(frames),) or not np.isfinite(limits).all() or (limits <= 0).any()
                    or np.intersect1d(chosen, pins).size
                    or (tacks is not None and np.intersect1d(chosen, tacks[0]).size)
                    or not winding_body_contacts or not len(body_faces)):
                raise ValueError("Bounded contacts need ordered frame windows, positive limits, free vertices, and winding mesh contacts.")
            bounded_contacts = chosen, offsets, frames, limits
        guided_contacts = None
        guide_keys = {"contact_guide_vectors", "contact_guide_frames", "contact_guide_extra_m"}
        if guide_keys.intersection(data.files):
            if not guide_keys.issubset(data.files):
                raise ValueError("Guided contacts require directions, a frame range and an extra reach.")
            directions = coordinates("contact_guide_vectors", 2)
            window = np.asarray(data["contact_guide_frames"])
            reach = scalar("contact_guide_extra_m", float, minimum=.0000999)
            lengths = np.linalg.norm(directions, axis=1)
            selected = lengths > 0.
            if (directions.shape != rest.shape or not selected.any()
                    or not np.allclose(lengths[selected], 1., atol=2.e-6, rtol=0)
                    or selected[pins].any() or (tacks is not None and selected[tacks[0]].any())
                    or window.shape != (2,) or not np.issubdtype(window.dtype, np.integer)
                    or not (1 <= window[0] <= window[1] < len(body))
                    or reach > .0350001 or not winding_body_contacts or not len(body_faces)):
                raise ValueError("Guided contacts require free cloth directions, a valid frame range and winding mesh contacts.")
            guided_contacts = directions, tuple(map(int, window)), reach
        edge_contacts = None
        if "edge_contacts_by_frame" in data:
            active = data["edge_contacts_by_frame"]
            if active.shape != (len(body),) or active.dtype.kind != "b":
                raise ValueError("edge_contacts_by_frame needs one boolean per frame.")
            selected = np.unique(indices("edge_contact_indices", None, len(rest)))
            if not len(selected) or not winding_body_contacts or not len(body_faces):
                raise ValueError("Edge contact requires a winding body mesh and a cloth vertex group.")
            if active[1:].any():
                edge_contacts = active, selected
        extra_updates = None
        if "extra_update_weights" in data:
            weights = np.asarray(data["extra_update_weights"], dtype=np.float32)
            if (weights.shape != (len(rest),) or not np.isfinite(weights).all()
                    or (weights < 0).any() or (weights > 1).any()):
                raise ValueError("extra_update_weights needs one finite weight between zero and one per cloth vertex.")
            base = scalar("extra_update_base", int, minimum=1)
            if base > 200:
                raise ValueError("extra_update_base cannot exceed 200 iterations.")
            if weights.any():
                extra_updates = weights, base
        clearance_indices = np.unique(indices("clearance_indices", None, len(rest), optional=True))
        clearance_weights = np.zeros(len(rest), dtype=np.float32)
        if "clearance_weights" in data:
            clearance_weights = np.array(data["clearance_weights"], dtype=np.float32)
            if (clearance_weights.shape != (len(rest),) or not np.isfinite(clearance_weights).all()
                    or (clearance_weights < 0).any() or (clearance_weights > 1).any()):
                raise ValueError("clearance_weights needs one finite weight between zero and one per cloth vertex.")
        else:
            clearance_weights[clearance_indices] = 1
        clearance_weights[pins] = 0
        clearance = scalar("local_clearance_m", float, default=0)
        damping = scalar("damping_rate", float) if "damping_rate" in data else None
        contact_radii = {
            key: scalar(key, float, minimum=1e-5)
            for key in ("body_contact_radius", "cloth_contact_radius") if key in data
        }
    return (rest, positions, faces, body, body_faces, stitches, pins,
            fps, substeps, iterations, material, face_fabrics, stitch_stiffness, pin_frames, fit_contacts,
            mesh_contacts, clearance_weights, clearance, damping, contact_radii, tacks, subframes,
            winding_body_contacts, motion_margin, motion_contact, exposed_contact, protected_columns, iterations_by_frame,
            edge_contacts, extra_updates, dense_samples, sewing, bounded_contacts, guided_contacts,
            skin_track, skin_limit)


def apply_face_fabrics(model, overrides):
    import torch
    from nedo.collision.topology import mesh_topology

    fields = {}
    def coefficients(key, baseline, target):
        if key in overrides:
            values = torch.as_tensor(overrides[key], device=model.rest.device)
            values = torch.where(values < 0, baseline, values)
        else:
            values = torch.full_like(model.face_area, baseline)
        if target in overrides:
            weights = torch.as_tensor(overrides["fabric_blend"], device=model.rest.device)
            values = values + (overrides[target] - values) * weights
        return values

    if "face_density" in overrides or "blend_density" in overrides:
        density = coefficients("face_density", model.material.density, "blend_density")
        masses = torch.zeros_like(model.vertex_mass)
        face_mass = model.face_area * density / 3
        for corner in range(3):
            masses.index_add_(0, model.faces[:, corner], face_mass)
        fields["vertex_mass"] = masses
        print(json.dumps({"fabric_mass_kg": float(masses.sum())}), flush=True)
    stiffness = None
    if "face_edge_ke" in overrides or "blend_edge_ke" in overrides:
        stiffness = coefficients("face_edge_ke", model.material.edge_ke, "blend_edge_ke")
        _, pairs, edges = mesh_topology(model.faces)
        length = (model.rest[edges[:, 1]] - model.rest[edges[:, 0]]).norm(dim=-1)
        fields["bending_weight"] = stiffness[pairs].mean(dim=1) * length

    if "face_directional_bend" in overrides:
        import numpy as np

        paper = torch.as_tensor(overrides["paper_xy"], device=model.rest.device)
        coefficients = overrides["face_directional_bend"]
        fabrics, face_fabric = np.unique(coefficients, axis=0, return_inverse=True)
        _, face_pairs, edges = mesh_topology(model.faces)
        axes = paper[edges[:, 1]] - paper[edges[:, 0]]
        length_sq = axes.square().sum(axis=-1).clamp_min(1.e-14)
        warp = axes[:, 0].square() / length_sq
        weft = 1. - warp
        warp_squared, weft_squared = warp.square(), weft.square()
        ratios = []
        for bv, bu, bias in fabrics.tolist():
            average = (bu + bv + 2. * bias) / 4.
            if average <= 0.:
                ratios.append(torch.ones_like(warp))
                continue
            cross = 4. * bias - bu - bv
            angular = bv * warp_squared + bu * weft_squared + cross * warp * weft
            ratios.append((angular / max(average, 1.e-12)).clamp_min(.01))
        fabric_ids = torch.as_tensor(face_fabric, device=model.rest.device)[face_pairs]
        hinge_ids = torch.arange(len(edges), device=model.rest.device)[:, None]
        gain = 1. + (torch.stack(ratios)[fabric_ids, hinge_ids] - 1.)
        if stiffness is not None:
            each = stiffness[face_pairs]
            combined = each.sum(dim=1)
            factor = torch.where(combined>0.,(gain*each).sum(dim=1)/combined.clamp_min(1.e-12),1.)
        else:
            factor = gain.mean(dim=1)
        standard = fields.get("bending_weight",model.bending_weight)
        fields["bending_weight"] = standard * factor
        active = torch.as_tensor(coefficients[:, 0] > 0., device=model.rest.device)
        print(json.dumps({"directional_bend_faces": int(np.count_nonzero(coefficients[:, 0])),
                          "directional_bend_edges": int(torch.count_nonzero(active[face_pairs].any(dim=1)))}), flush=True)
    return replace(model, **fields)


def solve(input_path, output_path, *, engine, half_frame_cache=False):
    import numpy as np

    (rest, positions, faces, body, body_faces, stitches, pins,
     fps, substeps, iterations, material, face_fabrics, stitch_stiffness, pin_frames, fit_contacts,
     mesh_contacts, clearance_weights, clearance, damping, contact_radii, tacks, subframes,
     winding_body_contacts, motion_margin, motion_contact, exposed_contact, protected_columns, iterations_by_frame,
     edge_contacts, extra_updates, dense_samples, sewing, bounded_contacts, guided_contacts,
     skin_track, skin_limit) = load_job(input_path, np)
    if engine.job.iterations is not None:
        iterations = engine.job.iterations
        iterations_by_frame = None
    config, network, device, device_name, Solver = engine.runtime()
    engine.check()
    import torch
    from nedo.energy import StitchEnergy
    from nedo.model import ModelBuilder
    from nedo.state import Control, State
    from .contact_clearance import BodyClearanceQuery

    midpoint_recorder = None
    if half_frame_cache and not engine.is_cuda:
        midpoint_recorder = engine
    elif half_frame_cache:
        from nedo.solver.graph import IterationGraph
        from .cache_midpoints import MidpointRecorder

        midpoint_recorder = MidpointRecorder(IterationGraph)

    def to_device(array):
        return torch.from_numpy(array).to(device)

    def y_up(array):
        # Blender Z-up to NeDO Y-up, proper rotation with determinant +1.
        result = np.empty_like(array)
        result[..., 0] = array[..., 0]
        result[..., 1] = array[..., 2]
        result[..., 2] = -array[..., 1]
        return to_device(result)

    def store_blender_positions(destination, samples):
        destination[..., 0] = samples[..., 0]
        destination[..., 1] = -samples[..., 2]
        destination[..., 2] = samples[..., 1]

    iteration_support = nullcontext()
    if iterations_by_frame is not None and engine.is_cuda:
        from .keyframed_iterations import frame_iteration_support

        iteration_support = frame_iteration_support()
    feature_support = nullcontext()
    if engine.is_cuda and (edge_contacts is not None or extra_updates is not None or sewing is not None):
        from .cloth_solver_features import cloth_feature_support

        feature_support = cloth_feature_support()
    start = time.monotonic()
    with torch.no_grad(), iteration_support, feature_support:
        cloth_rest = y_up(rest)
        cloth_start = y_up(positions)
        # NeDO represents a seam constraint as a vertex interpolated along an
        # edge. Repeating the second vertex makes it an endpoint constraint.
        seam_indices = to_device(stitches[:, [0, 1, 1]].astype(np.int64))
        seam_ratios = torch.zeros(len(stitches), dtype=torch.float32, device=device)
        pin_indices = to_device(pins.astype(np.int64))
        pinned = torch.zeros(len(rest), dtype=torch.bool, device=device)
        pinned[pin_indices] = True
        pin_targets = cloth_start[pin_indices] if len(pins) else None
        physics = replace(config.physics, dt=1 / (fps * substeps))
        settings = replace(config.solver, iterations=iterations)
        mesh_contacts = fit_contacts and mesh_contacts and len(body_faces) > 0
        if mesh_contacts:
            physics = replace(
                physics, damping_rate=62, body_contact_radius=0.0035,
                body_contact_stiffness=200, cloth_contact_radius=0.001,
                cloth_contact_stiffness=280,
            )
            settings = replace(settings, query_radius=0.005, reuse_contacts=True)
        elif fit_contacts:
            physics = replace(
                physics, damping_rate=38, body_contact_radius=0.0045,
                body_contact_stiffness=420, cloth_contact_radius=0.001,
                cloth_contact_stiffness=400,
            )
            settings = replace(settings, query_radius=0.007, reuse_contacts=False)
        if damping is not None:
            physics = replace(physics, damping_rate=damping)
        if contact_radii:
            physics = replace(physics, **contact_radii)
            settings = replace(settings, query_radius=max(settings.query_radius, 1.5 * physics.cloth_contact_radius))
        if protected_columns.size:
            from .pin_target_clearance import project_tracks

            dense_body = subframes[1] if subframes is not None else None
            dense_pins = subframes[2] if subframes is not None else None
            started = time.monotonic()
            pin_frames, projected_pins = project_tracks(
                body, body_faces, pin_frames, protected_columns, physics.body_contact_radius,
                dense_body, dense_pins,
            )
            if subframes is not None:
                subframes = subframes[0], dense_body, projected_pins, subframes[3]
            if dense_samples is not None:
                local_frames, local_body, local_pins, local_tacks = dense_samples
                projected_local = local_pins.copy()
                breaks = np.flatnonzero(np.diff(local_frames) > 1) + 1
                for span in np.split(np.arange(len(local_frames)), breaks):
                    sample_rows = slice(span[0], span[-1] + 1)
                    first, last = local_frames[span[[0, -1]]]
                    _, projected_local[sample_rows] = project_tracks(
                        body[first - 1:last + 1], body_faces, pin_frames[first - 1:last + 1],
                        protected_columns, physics.body_contact_radius,
                        local_body[sample_rows], local_pins[sample_rows],
                    )
                dense_samples = local_frames, local_body, projected_local, local_tacks
            print(json.dumps({"protected_pins": int(protected_columns.size),
                              "pin_clearance_seconds": round(time.monotonic() - started, 3)}), flush=True)
        extra_clearance = clearance - physics.body_contact_radius
        local_margin = None
        local_vertex_count = int(np.count_nonzero(clearance_weights))
        if extra_clearance > 0 and local_vertex_count and len(body_faces):
            local_margin = to_device((clearance_weights * extra_clearance).reshape(-1, 1, 1))
            print(json.dumps({"local_clearance_m": clearance,
                              "local_clearance_vertices": local_vertex_count}), flush=True)
        model = ModelBuilder(
            cloth_rest, to_device(faces), pinned=pinned, stitches=(seam_indices, seam_ratios),
        ).build(replace(config.material, **material), physics, filter_rings=settings.filter_rings)
        if face_fabrics:
            model = apply_face_fabrics(model, face_fabrics)
        collider_faces = to_device(body_faces)
        body_query = None
        guide = None
        if guided_contacts is not None:
            guide_vectors, guide_frames, guide_reach = guided_contacts
            guide_clock = torch.zeros(1, dtype=torch.int32, device=device)
            guide = (y_up(guide_vectors), guide_clock, guide_reach)
            print(json.dumps({"guided_vertices": int(np.count_nonzero(np.any(guide_vectors != 0, axis=1))),
                              "guide_frames": [frame + 1 for frame in guide_frames],
                              "extra_reach_mm": guide_reach * 1000}), flush=True)
        search_limit = 0.035 if mesh_contacts else 1e8
        if winding_body_contacts and len(body_faces):
            from .winding_contact import WindingBodyContact

            motion_mask = None
            if motion_contact is not None:
                motion_mask = torch.zeros(len(rest), dtype=torch.int32, device=device)
                motion_mask[to_device(motion_contact.astype(np.int64))] = 1
            if len(exposed_contact) or bounded_contacts is not None or guide is not None:
                from .exposed_winding_contact import ExposedWindingBodyContact

                exposed_mask = torch.zeros(len(rest), dtype=torch.int32, device=device)
                exposed_mask[to_device(exposed_contact.astype(np.int64))] = 1
                bounded_status = None
                if bounded_contacts is not None:
                    bounded_vertices, bounded_offsets, bounded_frames, caps = bounded_contacts
                    bounded_status = torch.zeros(len(rest), dtype=torch.float32, device=device)
                    active_bounds = ()
                body_query = ExposedWindingBodyContact(collider_faces, search_limit, local_margin, motion_margin,
                                                       motion_mask, exposed_mask, bounded_status, guide)
                if bounded_contacts is not None:
                    print(json.dumps({"bounded_exposed_surface_windows": len(caps)}), flush=True)
                print(json.dumps({"exposed_body_contact_vertices":len(exposed_contact)}),flush=True)
            else:
                body_query = WindingBodyContact(collider_faces, search_limit, local_margin, motion_margin, motion_mask)
            print(json.dumps({"winding_body_contacts": True, "body_motion_margin_m": motion_margin,
                              "motion_contact_vertices": len(rest) if motion_contact is None else len(motion_contact)}),
                  flush=True)
        elif mesh_contacts or local_margin is not None:
            body_query = BodyClearanceQuery(collider_faces, search_limit, local_margin)
        solver = Solver(model, network, collider_faces, config=settings, body_query=body_query,
                        prescribe_pins=skin_track is not None)
        midpoint = None
        if edge_contacts is not None:
            from .edge_skin_contact import MidpointSkinContact

            edge_frames, selected = edge_contacts
            mask = np.zeros(len(rest), dtype=np.bool_)
            mask[selected] = True
            mask[pins] = False
            if tacks is not None:
                mask[tacks[0]] = False
            midpoint = MidpointSkinContact(body_query, faces, mask, device, physics.body_contact_stiffness)
            solver.edge_skin_contact = midpoint
            print(json.dumps({"edge_midpoint_samples": len(midpoint.edges),
                              "edge_contact_frames": int(edge_frames[1:].sum())}), flush=True)
        if extra_updates is not None:
            if not engine.is_cuda:
                ExtraUpdates = engine.ExtraUpdates
            else:
                from .cloth_solver_features import ExtraUpdates

            weights, base = extra_updates
            solver.extra_updates = ExtraUpdates(to_device(1.0 - weights), base)
            print(json.dumps({"base_iterations_before_weighted_updates": base,
                              "limited_update_vertices": int(np.count_nonzero(weights))}), flush=True)
        bend = None
        if sewing is not None:
            from .sewing_bend import SewingBend

            hinges, angles, weights, bend_gain = sewing
            bend = SewingBend(hinges, angles, weights, device)
            solver.sewing_bend = bend
            print(json.dumps({"sewing_hinges": len(hinges), "sewing_frames": int(np.count_nonzero(bend_gain[1:]))}),
                  flush=True)

        def stitch_energies(instance):
            base = instance.energy
            untacked = (StitchEnergy(base, seam_indices, seam_ratios, stitch_stiffness, pin_indices[:0], 0.0)
                        if len(stitches) else base)
            tacked = (StitchEnergy(base, seam_indices, seam_ratios, stitch_stiffness,
                                   tack_vertices, float(tack_strengths[0])) if tacks is not None else None)
            instance.energy = untacked
            return untacked, tacked

        tack_mode = 0.0
        if tacks is not None:
            tack_indices, targets, tack_strengths = tacks
            moving_tacks = y_up(targets)
            tack_vertices = to_device(tack_indices.astype(np.int64))
            variable_tack_settings = replace(settings, cuda_graph=False)
            print(json.dumps({"temporary_tacks": len(tack_indices),
                              "tack_samples_active": int(np.count_nonzero(tack_strengths)),
                              "contact_radii_m": contact_radii}), flush=True)
        untacked_energy, tack_energy = stitch_energies(solver)

        if iterations_by_frame is not None:
            counts = [int(value) for value in np.unique(iterations_by_frame[1:])]
            keyframed_settings = {count: replace(settings, iterations=count) for count in counts}
            if tacks is not None:
                keyframed_tack_settings = {count: replace(variable_tack_settings, iterations=count) for count in counts}
            print(json.dumps({"keyframed_iteration_counts": counts}), flush=True)

        state = State(cloth_start, torch.zeros_like(cloth_start))
        samples = np.empty((len(body), len(rest), 3), dtype=np.float32)
        samples[0] = positions
        half_samples = np.empty_like(samples[1:]) if half_frame_cache else None
        previous_body = y_up(body[0])
        moving_pins = y_up(pin_frames) if pin_frames is not None else None
        dense_active = False
        if dense_samples is not None:
            dense_frames, dense_body, dense_pins, dense_tacks = dense_samples
            dense_rows = np.full(len(body), -1, dtype=np.int32)
            dense_rows[dense_frames] = np.arange(len(dense_frames), dtype=np.int32)
        if subframes is not None:
            steps, sampled_body, sampled_pins, sampled_tacks = subframes
            knots = np.asarray((0, *steps, substeps))
            endpoints = np.arange(1, substeps + 1)
            segment = np.searchsorted(knots, endpoints, side="left") - 1
            fraction = (endpoints - knots[segment]) / (knots[segment + 1] - knots[segment])
            interpolation = list(zip(segment.tolist(), fraction.tolist()))
            print(json.dumps({"body_sample_segments": len(steps) + 1}), flush=True)

        def timed_poses(older, subframe_samples, newer, row):
            if subframe_samples is None:
                return None
            return (older, *y_up(subframe_samples[row]).unbind(0), newer)

        def interpolate(poses, segment, fraction):
            return poses[segment + 1] if fraction == 1 else poses[segment].lerp(poses[segment + 1], fraction)

        # Keep the time integrator sequential, but transfer body and cloth in
        # blocks to avoid a GPU readback barrier after each Blender frame.
        bytes_per_frame = body[0].nbytes + positions.nbytes * (2 if half_frame_cache else 1)
        block_size = max(1, min(16, 32 * 1024**2 // bytes_per_frame))
        device_samples = cloth_start.new_empty((block_size, *cloth_start.shape))
        device_half_samples = torch.empty_like(device_samples) if half_frame_cache else None
        if skin_track is not None:
            excursion = cloth_start.new_zeros(len(body))
        rollout_started = time.monotonic()
        for first in range(1, len(body), block_size):
            stop = min(first + block_size, len(body))
            body_block = y_up(body[first:stop])
            if skin_track is not None:
                skin_block = y_up(skin_track[first - 1:stop])
            for offset, target_body in enumerate(body_block):
                engine.check()
                frame = first + offset
                if bounded_contacts is not None:
                    active = tuple(np.flatnonzero((bounded_frames[:,0] <= frame) & (frame <= bounded_frames[:,1])))
                    if active != active_bounds:
                        active_bounds = active
                        limits = np.zeros(len(rest), dtype=np.float32)
                        for zone in active:
                            bounds = slice(bounded_offsets[zone], bounded_offsets[zone+1])
                            np.maximum.at(limits, bounded_vertices[bounds], caps[zone])
                        bounded_status.copy_(to_device(limits))
                if guide is not None:
                    guide_clock.fill_(int(guide_frames[0] <= frame <= guide_frames[1]))
                dense = dense_samples is not None and dense_rows[frame] >= 0
                step_count = 2 * substeps if dense else substeps
                resized = dense != dense_active
                if resized:
                    if solver.iteration_graph is not None:
                        solver.iteration_graph.store_snapshot(state)
                        solver.iteration_graph = None
                    step_model = replace(model, config=replace(physics, dt=1 / (fps * step_count)))
                    previous_solver = solver
                    solver = Solver(step_model, network, collider_faces, config=settings, body_query=body_query,
                                    prescribe_pins=skin_track is not None,
                                    graph=previous_solver.graph, pin_indices=previous_solver.pin_indices)
                    if midpoint is not None:
                        solver.edge_skin_contact = midpoint
                    if extra_updates is not None:
                        solver.extra_updates = previous_solver.extra_updates
                    del previous_solver
                    if bend is not None:
                        solver.sewing_bend = bend
                    untacked_energy, tack_energy = stitch_energies(solver)
                    dense_active = dense
                    print(json.dumps({"time_step_change_output_frame": frame + 1, "substeps": step_count}), flush=True)
                if midpoint is not None:
                    midpoint.set_active(edge_frames[frame])
                if bend is not None:
                    bend.set_gain(float(bend_gain[frame]))
                if tacks is not None:
                    before_strength = float(tack_strengths[frame - 1])
                    next_strength = float(tack_strengths[frame])
                    # A CUDA graph captures the scalar spring stiffness, so only
                    # use ordinary CUDA steps while it varies within the frame.
                    mode = next_strength if before_strength == next_strength else None
                    if mode != tack_mode:
                        solver.iteration_graph = None
                        state.collision_snapshot = None
                    if mode != tack_mode or resized:
                        solver.energy = untacked_energy if mode == 0 else tack_energy
                        solver.config = variable_tack_settings if mode is None else settings
                        if mode:
                            tack_energy.attachment_stiffness = mode
                        tack_mode = mode
                if iterations_by_frame is not None:
                    count = int(iterations_by_frame[frame])
                    solver.config = (keyframed_tack_settings[count] if tack_mode is None
                                     else keyframed_settings[count])
                controls = []
                body_poses = pin_poses = tack_poses = None
                if dense:
                    row = dense_rows[frame]
                    body_poses = timed_poses(previous_body, dense_body, target_body, row)
                    if moving_pins is not None:
                        pin_poses = timed_poses(moving_pins[frame - 1], dense_pins, moving_pins[frame], row)
                    if tack_mode != 0:
                        tack_poses = timed_poses(moving_tacks[frame - 1], dense_tacks, moving_tacks[frame], row)
                elif subframes is not None:
                    body_poses = timed_poses(previous_body, sampled_body, target_body, frame - 1)
                    if moving_pins is not None:
                        pin_poses = timed_poses(moving_pins[frame - 1], sampled_pins, moving_pins[frame], frame - 1)
                    if tack_mode != 0:
                        tack_poses = timed_poses(moving_tacks[frame - 1], sampled_tacks, moving_tacks[frame], frame - 1)
                for step in range(step_count):
                    fraction = (step + 1) / step_count
                    if dense:
                        segment_index, subframe_fraction = step, 1.
                        current = body_poses[step + 1]
                    elif body_poses is not None:
                        segment_index, subframe_fraction = interpolation[step]
                        current = interpolate(body_poses, segment_index, subframe_fraction)
                    else:
                        current = target_body if step + 1 == substeps else previous_body.lerp(target_body, fraction)
                    before = previous_body if step == 0 else controls[-1].body_next
                    pins_at_step = pin_targets
                    if pin_poses is not None:
                        pins_at_step = interpolate(pin_poses, segment_index, subframe_fraction)
                    elif moving_pins is not None:
                        pins_at_step = moving_pins[frame - 1].lerp(moving_pins[frame], fraction)
                    tacks_at_step = None
                    if tack_poses is not None:
                        tacks_at_step = interpolate(tack_poses, segment_index, subframe_fraction)
                    elif tack_mode != 0:
                        tacks_at_step = moving_tacks[frame - 1].lerp(moving_tacks[frame], fraction)
                    controls.append(Control(before, current, pins_at_step, tacks_at_step))
                if skin_track is not None:
                    # The old CUDA graph still holds the unprojected contact snapshot.
                    # A new State makes NeDO refresh contacts for the corrected pose.
                    target = skin_block[offset + 1]
                    anchor = skin_block[offset]
                    half = step_count // 2
                    for step, control in enumerate(controls, 1):
                        if tack_mode is None:
                            tack_energy.attachment_stiffness = (
                                before_strength + (next_strength - before_strength) * step / step_count
                            )
                        before = state.positions.clone()
                        engine.check()
                        solver.step(state, control, compute_energy=False)
                        ref = anchor.lerp(target, step / step_count)
                        delta = state.positions - ref
                        length = torch.linalg.vector_norm(delta, dim=1, keepdim=True)
                        excursion[frame] = torch.maximum(excursion[frame], length.max())
                        bounded = ref + delta * (skin_limit / length.clamp_min(skin_limit))
                        if len(pins):
                            bounded[pin_indices] = control.pin_targets
                        velocity = (bounded - before) * (fps * step_count)
                        state = State(bounded, velocity, previous_velocity=state.velocity,
                                      history=state.history, frame=state.frame)
                        if half_frame_cache:
                            if step == half:
                                device_half_samples[offset].copy_(bounded)
                            if step_count % 2 and step == half + 1:
                                device_half_samples[offset].copy_((before + bounded) * .5)
                else:
                    observation = (
                        midpoint_recorder.capture(solver, state, step_count) if half_frame_cache else nullcontext()
                    )
                    with observation:
                        if tack_mode is None:
                            for step, control in enumerate(controls, 1):
                                tack_energy.attachment_stiffness = (
                                    before_strength + (next_strength - before_strength) * step / step_count
                                )
                                engine.check()
                                solver.step(state, control, compute_energy=False)
                        else:
                            solver.step_many(state, controls)
                    if half_frame_cache:
                        device_half_samples[offset].copy_(midpoint_recorder.value)
                device_samples[offset].copy_(state.positions)
                previous_body = target_body
                if engine.is_cuda:
                    # CUDA graph replay does not enter the Python model on each iteration.
                    engine.calls += step_count * solver.config.iterations
                engine.progress(frame + 1, len(body))
            engine.check()
            solved = device_samples[:stop - first].cpu().numpy()
            if skin_track is not None:
                distances = excursion[first:stop].cpu().numpy()
                # Detect runaway *unconstrained* steps as well as invalid output.
                bad = np.flatnonzero(~np.isfinite(distances) | (distances > skin_limit + .05))
                if len(bad):
                    raise RuntimeError(f"贴身求解第 {first + bad[0] + 1} 个样本的子步修正超过 50 mm，请检查原衣动画")
            finite = np.isfinite(solved).all(axis=(1, 2))
            if not finite.all():
                bad = first + np.flatnonzero(~finite)[0] + 1
                raise RuntimeError(f"NeDO produced non-finite cloth at sample {bad}.")
            store_blender_positions(samples[first:stop], solved)
            if half_frame_cache:
                half_block = device_half_samples[:stop - first].cpu().numpy()
                if not np.isfinite(half_block).all():
                    raise RuntimeError("NeDO produced non-finite cloth for the half-frame cache.")
                store_blender_positions(half_samples[first - 1:stop - 1], half_block)
        rollout_seconds = time.monotonic() - rollout_started
        if skin_track is not None:
            print(json.dumps({"skin_limit_mm": skin_limit * 1000,
                              "max_unconstrained_distance_mm": float(excursion.max()) * 1000}), flush=True)

    engine.check()
    output_path = Path(output_path)
    temporary = output_path.with_suffix(".tmp.npz")
    output = {"positions": samples, "device": device_name}
    if half_frame_cache:
        output["midpoints"] = half_samples
    np.savez(temporary, **output)
    os.replace(temporary, output_path)
    print(json.dumps({
        "frames": len(samples),
        "seconds": round(time.monotonic() - start, 3),
        "rollout_seconds": round(rollout_seconds, 3),
    }), flush=True)
