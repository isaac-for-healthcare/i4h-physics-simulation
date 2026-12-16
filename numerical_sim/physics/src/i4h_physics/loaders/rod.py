# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inline straight elastic rod asset (a catheter): ``count`` nodes from ``start`` along ``direction``.

Material frames and rest Darboux vectors are ported from omniendo/xpbd_rod/builder.py:85-179
(``_quat_from_axis_angle``, ``_quat_multiply``, ``_material_frames``; the matrix-to-quaternion
conversion is Warp's builtin through ``i4h_physics.quat.matrix_to_quat``);
the rest of ``add_elastic_rod`` (Newton ``ModelBuilder`` particles and custom attributes) is
replaced by a ``ParticleRest`` row set and a ``RodMesh`` record on the body. Geometry and mass
live here; stiffness lives on the rod system (the two backends have different stiffness models).
"""

from __future__ import annotations

import math

import numpy as np
from i4h_physics.quat import axis_angle_quat, matrix_to_quat, quat_mul
from i4h_physics.scene import ACTIVE_INT, Body, Part, ParticleRest, RodMesh, Scene


# omniendo/xpbd_rod/builder.py:85-105 had its own axis-angle and Hamilton product; ``i4h_physics.quat`` has the same
# formulas (the product is normalised there, a float32 rounding on the rest frames).
def _quat_from_axis_angle(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float32)
    if np.linalg.norm(axis) < 1.0e-8:
        return np.float32([0.0, 0.0, 0.0, 1.0])
    return axis_angle_quat(axis, angle).astype(np.float32)


_quat_multiply = quat_mul


# Ported from omniendo/xpbd_rod/builder.py:128-179 (_material_frames). Edits: none.
def material_frames(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build twist-minimizing frames and their rest Darboux vectors.

    The local z axis follows the centerline tangent.  The local x/y axes are
    parallel transported, which avoids arbitrary frame flips on curved input.
    """
    segments = np.diff(positions, axis=0).astype(np.float64)
    lengths = np.linalg.norm(segments, axis=1)
    if np.any(lengths <= 1.0e-8):
        raise ValueError("Rod centerline contains coincident consecutive points")
    edge_tangents = segments / lengths[:, None]
    tangents = np.vstack((edge_tangents, edge_tangents[-1]))

    z0 = tangents[0]
    # Prefer the legacy straight-rod frame: for a +X centerline this gives
    # local X=-Z, local Y=+Y, local Z=+X (a +90 degree rotation about Y).
    reference = np.array([0.0, 0.0, -1.0])
    if abs(float(np.dot(reference, z0))) > 0.9:
        reference = np.array([0.0, 1.0, 0.0])
    x = reference - np.dot(reference, z0) * z0
    x /= np.linalg.norm(x)
    frames: list[np.ndarray] = []
    previous_z = z0
    for z in tangents:
        cross = np.cross(previous_z, z)
        cross_norm = float(np.linalg.norm(cross))
        dot = float(np.clip(np.dot(previous_z, z), -1.0, 1.0))
        if cross_norm > 1.0e-10:
            rotation = _quat_from_axis_angle(cross / cross_norm, math.atan2(cross_norm, dot))
            vector_quat = np.array([x[0], x[1], x[2], 0.0], dtype=np.float32)
            conjugate = np.array([-rotation[0], -rotation[1], -rotation[2], rotation[3]], dtype=np.float32)
            x = _quat_multiply(_quat_multiply(rotation, vector_quat), conjugate)[:3].astype(np.float64)
        elif dot < 0.0:
            # A 180-degree cusp has no unique transport axis; retain a stable
            # perpendicular axis and rotate around it.
            rotation = _quat_from_axis_angle(x, math.pi)
            vector_quat = np.array([x[0], x[1], x[2], 0.0], dtype=np.float32)
            conjugate = np.array([-rotation[0], -rotation[1], -rotation[2], rotation[3]], dtype=np.float32)
            x = _quat_multiply(_quat_multiply(rotation, vector_quat), conjugate)[:3].astype(np.float64)
        x -= np.dot(x, z) * z
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        frames.append(matrix_to_quat(np.column_stack((x, y, z))))
        previous_z = z

    orientations = np.asarray(frames, dtype=np.float32)
    rest_darboux = np.empty((len(positions) - 1, 3), dtype=np.float32)
    for i in range(len(rest_darboux)):
        conjugate = np.array([-orientations[i, 0], -orientations[i, 1], -orientations[i, 2], orientations[i, 3]], dtype=np.float32)
        relative = _quat_multiply(conjugate, orientations[i + 1])
        # q and -q encode the same frame; choose the short relative rotation.
        if relative[3] < 0.0:
            relative = -relative
        rest_darboux[i] = relative[:3]
    return orientations, rest_darboux


VARIANT_KEYS = ("start", "direction", "startup_positions", "startup_frames", "rest_curvature", "rest_lengths", "mass")


def add_rod(scene: Scene, name: str, start, direction, count: int, segment_length: float, radius: float,
            mass: float = 1.0, lock_root: bool = True, visual=None, membership=None,
            startup_positions=None, startup_frames=None, rest_lengths=None, rest_curvature=None, variants=None) -> Body:
    """A straight rod of ``count`` nodes spaced ``segment_length`` apart, one part named after the body.
    ``mass`` is per node; a locked root has zero inverse mass and inverse rotational mass (the
    catheter's insertion point, driven by ``catheter_control``).
    ``startup_positions (P,3)`` and ``startup_frames (P,4)`` author placement/reset,
    with normalized xyzw frames. ``rest_lengths (P-1,)`` and dimensionless
    ``rest_curvature (P-1,3)`` author material independently; absent overrides
    retain the straight rod's material even when startup placement is curved.
    ``variants`` lists per-variant overrides of ``start``, ``direction``, ``startup_positions``,
    ``startup_frames``, ``rest_curvature``, ``rest_lengths`` and per-node ``mass``; env ``e``
    uses variant ``e % len(variants)``. Count and radius are shared. Default rest lengths
    use variant 0's float32 straight placement, preserving the validated material."""
    P = int(count)
    if P < 3:
        raise ValueError(f"rod {name!r}: count must be at least 3, got {P}")
    if not np.isfinite([segment_length, radius, mass]).all() or min(segment_length, radius, mass) <= 0.0:
        raise ValueError(f"rod {name!r}: segment_length, radius and mass must be positive")
    base = dict(start=start, direction=direction, startup_positions=startup_positions, startup_frames=startup_frames,
                rest_curvature=rest_curvature, rest_lengths=rest_lengths)
    if variants is None:
        variants = [{}]
    if not isinstance(variants, (list, tuple)) or not variants:
        raise ValueError(f"rod {name!r}: variants must be a non-empty list")
    for i, override in enumerate(variants):
        unknown = set(override) - set(VARIANT_KEYS)
        if unknown:
            raise ValueError(f"rod {name!r}: variants[{i}] has unknown keys {sorted(unknown)}; allowed {list(VARIANT_KEYS)}")
    masses = np.asarray([override.get("mass", mass) for override in variants], np.float64)
    if not np.isfinite(masses).all() or np.any(masses <= 0):
        raise ValueError(f"rod {name!r}: variant mass must be positive and finite")
    geometry = [_rod_variant(name, P, segment_length, **{**base, **{k: v for k, v in override.items() if k != "mass"}})
                for override in variants]
    positions, frames, rest_len, rest_darboux = (np.stack([g[k] for g in geometry]) for k in range(4))
    # Share the validated variant-0 default across translated copies. Explicit
    # material overrides remain independent of startup placement.
    for i, override in enumerate(variants):
        if override.get("rest_lengths", rest_lengths) is None:
            rest_len[i] = geometry[0][5]
    inv_mass = np.repeat((1.0 / masses).astype(np.float32)[:, None], P, axis=1)
    inv_mass_q = np.ones(P, np.float32)
    if lock_root:
        inv_mass[:, 0] = 0.0
        inv_mass_q[0] = 0.0
    E, V = scene.envs, len(variants)
    variant_of_env = np.arange(E, dtype=np.int32) % V
    rest = ParticleRest(
        q0=positions[variant_of_env],
        inv_mass=inv_mass[variant_of_env],
        radius=np.full((E, P), float(radius), np.float32),
        flags=np.full((E, P), ACTIVE_INT, np.int32),
    )
    parts = {name: Part(0, 0, P)}
    body = scene.add_body(name, rest, parts, variant_of_env, variants=V)
    body.rod = RodMesh(
        frames=frames.astype(np.float32),
        rest_len=rest_len,
        rest_darboux=rest_darboux,
        inv_mass_q=np.tile(inv_mass_q[None], (V, 1)),
        start=positions[:, 0].copy(),
        direction=np.stack([g[4] for g in geometry]),
    )
    if membership is not None:
        body.regions = membership
    return body


def _rod_variant(name, P, segment_length, *, rest_lengths, start, direction, startup_positions, startup_frames,
                 rest_curvature):
    """``(positions, frames, rest_len, rest_darboux, direction, default_rest_len)`` of one variant, validated."""
    start = np.asarray(start, np.float32).reshape(3)
    direction = np.asarray(direction, np.float64).reshape(3)
    norm = float(np.linalg.norm(direction))
    if not np.isfinite(start).all() or not np.isfinite(norm) or norm < 1.0e-8:
        raise ValueError(f"rod {name!r}: direction must be non-zero")
    direction = (direction / norm).astype(np.float32)
    positions = start[None] + np.arange(P, dtype=np.float32)[:, None] * float(segment_length) * direction[None]
    frames, rest_darboux = material_frames(positions)
    rest_len = np.linalg.norm(np.diff(positions, axis=0), axis=1).astype(np.float32)
    default_rest_len = rest_len.copy()
    # Validate before allocating a body or any device buffers.
    def authored(value, shape, label):
        array = np.asarray(value, dtype=np.float32)
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"rod {name!r}: {label} must have finite shape {shape}")
        return array.copy()

    if startup_positions is not None:
        positions = authored(startup_positions, (P, 3), "startup_positions")
        frames, _ = material_frames(positions)
    if startup_frames is not None:
        frames = authored(startup_frames, (P, 4), "startup_frames")
        norms = np.linalg.norm(frames.astype(np.float64), axis=1)
        if np.any(norms <= 1.0e-12):
            raise ValueError(f"rod {name!r}: startup_frames must contain nonzero xyzw quaternions")
        frames /= norms[:, None]
    if rest_lengths is not None:
        rest_len = authored(rest_lengths, (P - 1,), "rest_lengths")
        if np.any(rest_len <= 0.0):
            raise ValueError(f"rod {name!r}: rest_lengths must be positive")
    if rest_curvature is not None:
        rest_darboux = authored(rest_curvature, (P - 1, 3), "rest_curvature")
    if np.any(np.linalg.norm(rest_darboux.astype(np.float64), axis=-1) > 1.0):
        raise ValueError(f"rod {name!r}: rest_curvature must have vector norm <= 1")
    return positions, frames, rest_len, rest_darboux, direction, default_rest_len
