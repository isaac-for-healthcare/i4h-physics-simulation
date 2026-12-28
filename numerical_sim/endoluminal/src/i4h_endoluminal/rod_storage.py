# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Endoluminal-owned catheter, layout and drag storage declarations."""

from functools import partial

import numpy as np
import warp as wp
from i4h_physics.rod_storage import Record, alias, bind_record, body_signature
from i4h_physics.storage import Owner, defer_declaration, scene_record

CATHETER_LIVE = ("track_length", "track_stiffness", "max_delta", "max_angular_speed", "rates", "lower", "upper")


def _insertion_limits(value):
    """Insertion limit (first component) of a shared (3,) vector or of every row of a {per_env: rows} mapping."""
    if isinstance(value, dict):
        value = value["per_env"]
    return np.asarray(value)[..., 0]


def declare_catheter_control(scene, rod, *, track_length, system_id="catheter_control", **settings):
    """Declare storage before allocation; explicit controller free-node counts must match this declaration."""
    defer_declaration(
        scene, system_id, publish_catheter_control, dict(rod=rod, settings=dict(track_length=track_length, **settings))
    )


def publish_catheter_control(scene, declarations, system_id, *, rod, settings):
    from i4h_endoluminal.systems.rods.catheter_control import CatheterControl

    solver = getattr(scene, "rod_domains", {}).get(rod)
    if solver is None:
        raise ValueError("catheter_control.rod must name an earlier declared rod solver")
    body = solver.body
    if body.rod is None:
        raise TypeError("catheter_control drives a straight rod asset, not a centreline tree")
    r = Record(scene, declarations, system_id, body)
    r.kind_name, r.rod = "catheter_control", rod
    r.backend = solver.backend
    r.signature = body_signature(body, solver.backend)
    r.tip_edges = settings.get("tip_edges", 0)
    if not isinstance(r.tip_edges, int) or not 0 <= r.tip_edges < solver.shared.K:
        raise ValueError("catheter_control.tip_edges outside declared bend range")
    for key in CATHETER_LIVE:
        value = settings.get(key, getattr(CatheterControl, key, None))
        if key in ("rates", "lower", "upper"):
            # An explicit {per_env: rows} mapping is validated by r.live(); check each row, not the mapping.
            rows = value["per_env"] if isinstance(value, dict) and set(value) == {"per_env"} else [value]
            if any(np.asarray(row).shape != (3,) for row in rows):
                raise ValueError(f"catheter_control.{key} must have 3 entries")
        r.live(key, value)
    free = settings.get("distal_free_nodes")
    if free is None:
        free = 0 if settings.get("guide_tip", False) else r.tip_edges
    raw = np.asarray(free)
    if raw.dtype.kind not in 'iu' or raw.shape not in ((), (body.variants,)):
        raise ValueError("distal_free_nodes must be an integer or one integer per rod variant")
    free = np.broadcast_to(raw, (body.variants,)).astype(np.int32)
    if np.any(free < 0) or np.any(free >= body.count):
        raise ValueError("distal_free_nodes must be in [0, node count)")
    r.free_node_counts = tuple(map(int, free))
    r.add("free_nodes", Owner.MODEL, wp.int32, free)
    r.root_mode = settings.get("root_mode", "track")
    if r.root_mode not in ("track", "external_pose"):
        raise ValueError("catheter_control.root_mode must be track or external_pose")
    from i4h_endoluminal.route_geometry import route_geometry, variant_paths
    m, V = body.rod, body.variants
    paths = variant_paths(settings.get("track_path"), V)
    # (V, N) per-variant routes, each padded with its last point; guide_count holds each route's own length.
    N = max([1] + [len(p) for p in paths])
    guide = np.zeros((V, N, 3), np.float32)
    arc = np.zeros((V, N), np.float32)
    frames = np.tile(np.float32([0, 0, 0, 1]), (V, N, 1))
    counts = np.zeros(V, np.int32)
    for v, path in enumerate(paths):
        a, f = route_geometry(path, m.start[v], m.direction[v], m.frames[v, 0])
        n = len(path)
        guide[v, :n], guide[v, n:] = path, path[-1]
        arc[v, :n], arc[v, n:] = a, a[-1]
        frames[v, :len(f)], frames[v, len(f):] = f, f[-1]
        counts[v] = n
        if r.root_mode == "track":
            lower = _insertion_limits(settings.get("lower", CatheterControl.lower))
            upper = _insertion_limits(settings.get("upper", CatheterControl.upper))
            if np.any(np.maximum(0, lower) > np.minimum(float(a[-1]), upper)):
                raise ValueError("insertion limits do not intersect track_path")
    speed = settings.get("max_angular_speed", CatheterControl.max_angular_speed)
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("max_angular_speed must be finite and positive")
    r.add("guide_arc", Owner.MODEL, wp.float32, arc)
    r.add("guide_frames", Owner.MODEL, wp.quat, frames)
    r.add("guide_count", Owner.MODEL, wp.int32, counts)
    r.path_signature = path_signature(paths)
    configured = {entry[0] for entry in (scene_record(scene).mounts or ((), False))[0]}
    if r.root_mode == "external_pose" and body.name in configured:
        raise ValueError("external_pose root and rigid mount cannot both own a catheter")
    r.add("guide_path", Owner.MODEL, wp.vec3, guide)
    for key, dtype, data in (
        ("track_start", wp.vec3, m.start),
        ("track_direction", wp.vec3, m.direction),
        ("base_orientation", wp.quat, np.ascontiguousarray(m.frames[:, 0])),
    ):
        r.add(key, Owner.MODEL, dtype, data, nodes=np.zeros(1, np.int32), group="track")
    E = scene.envs
    r.add("actions", Owner.CONTROL, wp.float32, np.zeros((E, 3), np.float32), runtime=True, width=3, group="world")
    v = body.variant_of_env
    for key, dtype, values in (("positions", wp.vec3, m.start[v]), ("rotations", wp.quat, m.frames[v, 0])):
        r.add("root_start_" + key, Owner.MODEL, dtype, values, runtime=True, group="world")
        r.add("root_" + key, Owner.CONTROL, dtype, values, runtime=True, group="world")
    r.add("absolute_targets", Owner.CONTROL, wp.vec3, np.zeros((E, 3), np.float32), runtime=True, group="world")
    r.add("root_orientation", Owner.STATE, wp.quat, m.frames[v, 0].astype(np.float32), runtime=True, group="world")
    for key in ("mount_position_error", "mount_rotation_error"):
        r.add(key, Owner.STATE, wp.vec3, np.zeros((E, 3), np.float32), runtime=True, group="world")
    r.add("targets", Owner.STATE, wp.vec3, np.zeros((E, 3), np.float32), runtime=True, group="world")
    r.add(
        "root",
        Owner.STATE,
        wp.vec3,
        m.start[body.variant_of_env].reshape(E, 1, 3).astype(np.float32),
        runtime=True,
        nodes=np.zeros((E, 1), np.int32),
    )
    from i4h_physics.mount_storage import publish_mountable
    v = body.variant_of_env
    poses = np.concatenate((m.start[v], m.frames[v, 0]), axis=1).reshape(E, 1, 7).astype(np.float32)
    mountable = publish_mountable(scene, declarations, system_id, (body.name,), None, r.fields["root"].domain,
                                 r.fields["root"], poses, root_reaction=solver.backend == "direct")
    r.fields.update(mounted=mountable.mounted, mount_pose=mountable.mount_pose)
    declarations.register_package(records=((scene, "endoluminal_domains", {system_id: r}),))
    return r


def path_signature(paths):
    return tuple((p.shape, p.tobytes()) for p in paths)


def declare_control_layout(scene, centreline, *, system_id="control_layout", rod=None):
    defer_declaration(scene, system_id, publish_control_layout, dict(centreline=centreline, rod=rod, expected=layout_signature(scene.body(centreline), scene.envs)))


def layout_signature(body, E):
    return E, repr(body.anatomy.layouts)


def publish_control_layout(scene, declarations, system_id, *, centreline, rod=None, expected=None):
    from i4h_endoluminal.systems.rods.control_layout import layout_values

    body = scene.body(centreline)
    if expected is not None and layout_signature(body, scene.envs) != expected:
        raise RuntimeError("control layout changed after declaration; reconstruct the model")
    shared = getattr(scene, "rod_body_domains", {}).get(body.name)
    if body.tree is None or shared is None or shared.backend != "pbd" or shared.solver is None:
        raise ValueError("control_layout requires an earlier rod_pbd on the same tree body")
    if rod is not None and rod != shared.solver:
        raise ValueError("control_layout.rod must name the same tree solver")
    r = Record(scene, declarations, system_id, body)
    r.kind_name, r.backend = "control_layout", "pbd"
    r.signature = body_signature(body, "pbd")
    r.layout_signature = layout_signature(body, scene.envs)
    for key, (dtype, data) in layout_values(body, scene.envs).items():
        r.add(key, Owner.MODEL, dtype, data, runtime=key == "layout_of_env")
    declarations.register_package(records=((scene, "endoluminal_domains", {system_id: r}),))
    return r


def declare_drag(scene, body, *, system_id="drag", max_delta=0.01):
    defer_declaration(scene, system_id, publish_drag, dict(body=body, max_delta=max_delta))


def publish_drag(scene, declarations, system_id, *, body, max_delta=0.01):
    body = scene.body(body)
    if body.tree is None:
        raise ValueError("drag: body is not a centreline tree")
    r = Record(scene, declarations, system_id, body)
    r.kind_name, r.backend = "drag", "pbd"
    r.signature = body_signature(body, "pbd")
    r.live("max_delta", max_delta)
    E, P = scene.envs, body.count
    for key, dtype in (("active", wp.int32), ("node", wp.int32), ("target", wp.vec3)):
        r.add(
            key,
            Owner.CONTROL,
            dtype,
            np.zeros((E, 3) if dtype is wp.vec3 else (E,), np.float32 if dtype is wp.vec3 else np.int32),
            runtime=True,
            group="world",
        )
    for key, dtype in (("weights", wp.float32), ("baseline", wp.vec3)):
        r.add(
            key,
            Owner.STATE,
            dtype,
            np.zeros((E, P, 3) if dtype is wp.vec3 else (E, P), np.float32),
            runtime=True,
            nodes=np.arange(P),
            group="nodes_runtime",
            flat=True,
        )
    declarations.register_package(records=((scene, "endoluminal_domains", {system_id: r}),))
    return r


def validate_layout(scene, record):
    body = scene.body(record.body_name)
    if body_signature(body, record.backend) != record.signature:
        raise RuntimeError("endoluminal topology changed; reconstruct the model")
    if record.kind_name == "control_layout" and layout_signature(body, scene.envs) != record.layout_signature:
        raise RuntimeError("control layout changed; reconstruct the model")


def bind_endoluminal(system, kind):
    scene = system.scene
    system.id = system.id or kind
    r = getattr(scene, "endoluminal_domains", {}).get(system.id)
    if r is None:
        raise RuntimeError(f"{kind} storage missing; call declare_{kind} before allocation")
    body = system.centreline if kind == "control_layout" else system.body
    if r.kind_name != kind or r.body_name != body.name:
        raise ValueError("incompatible endoluminal storage declaration")
    if kind == "catheter_control" and r.rod != system.rod.id:
        raise ValueError("catheter rod declaration changed")
    if kind == "catheter_control":
        from i4h_endoluminal.route_geometry import variant_paths
        paths = variant_paths(system.track_path, body.variants)
        if system.root_mode != r.root_mode or path_signature(paths) != r.path_signature:
            raise ValueError("catheter root mode or guide changed; reconstruct the model")
        if system.distal_free_nodes is not None:
            free = np.broadcast_to(system.distal_free_nodes, (body.variants,))
            if not np.array_equal(free, r.free_node_counts):
                raise ValueError("catheter_control.distal_free_nodes differs from declared free_nodes; "
                                 "declare matching counts before allocation")
    validate_layout(scene, r)
    bind_record(system, r)
    alias(scene, system, "centreline" if kind == "control_layout" else "body", body)
    if kind != "drag":
        alias(scene, system, "controls", body.rod_controls)
    scene.storage.register_package(checks=(partial(validate_layout, scene, r),))
    return r
