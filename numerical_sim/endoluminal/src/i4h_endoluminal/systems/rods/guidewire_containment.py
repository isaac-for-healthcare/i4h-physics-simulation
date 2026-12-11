# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batched two-way PBD rod sliding, with nearest or material-insertion association.

Schedule after rod solvers/controls, before vessel containment. Centerline mode
attracts the rods together; lumen mode only corrects radial clearance violations.
Jacobi projection reads immutable positions, accumulates opposite corrections,
then averages the catheter's incident corrections in a separate launch. Pinned
nodes have zero weight. Both ends are open; tip_fade softens the distal exit.
"""

from dataclasses import dataclass

import numpy as np
import warp as wp
from i4h_physics.checks import check_bool, check_float
from i4h_physics.scene import ACTIVE
from i4h_physics.systems.base import System


@dataclass(eq=False)
class GuidewireContainment(System):
    body: str
    catheter: str
    inner_radius: float = 0.0
    stiffness: float = 1.0
    weight_ratio: float = 0.5  # catheter response; 0 = wire only, 1 = catheter only
    mode: str = "nearest"  # structural: nearest | insertion
    centerline: bool = False
    tip_fade: bool = True
    insertion: float = 0.0  # extra relative material insertion in metres
    wire_control: object = None  # optional catheter_control id, for insertion mode
    catheter_control: object = None

    refs = ("wire_control", "catheter_control")
    structural = System.structural + ("mode", "centerline", "tip_fade")

    def __post_init__(self):
        scene = self.scene
        self.body = scene.body(self.body)
        self.catheter = scene.body(self.catheter)
        if self.body is self.catheter:
            raise ValueError("guidewire_containment: body and catheter must differ")
        if self.body.rod is None or self.catheter.rod is None:
            raise ValueError("guidewire_containment: body and catheter must be rods")
        if self.mode not in ("nearest", "insertion"):
            raise ValueError("guidewire_containment.mode must be nearest or insertion")
        self.centerline = check_bool("guidewire_containment.centerline", self.centerline)
        self.tip_fade = check_bool("guidewire_containment.tip_fade", self.tip_fade)
        self.inner_radius = check_float("guidewire_containment.inner_radius", self.inner_radius)
        if not self.centerline and (self.inner_radius <= 0 or np.any(self.body.rest.radius > self.inner_radius)):
            raise ValueError("guidewire_containment: inner_radius must be positive and fit the wire radius")
        for name in ("stiffness", "weight_ratio"):
            value = check_float(f"guidewire_containment.{name}", getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"guidewire_containment.{name} must be in [0, 1]")
        self.insertion = check_float("guidewire_containment.insertion", self.insertion)
        self._live("inner_radius", "stiffness", "weight_ratio", "insertion")
        E, dev = scene.envs, scene.device
        self.no_targets = wp.zeros(E, dtype=wp.vec3, device=dev)
        self.wire_targets = self.no_targets
        self.catheter_targets = self.no_targets
        for name, expected, target_name in (("wire_control", self.body, "wire_targets"),
                                            ("catheter_control", self.catheter, "catheter_targets")):
            control = getattr(self, name)
            if control is not None:
                if getattr(control, "body", None) is not expected or control.targets.shape != (E,):
                    raise ValueError(f"guidewire_containment.{name} must control the corresponding rod")
                setattr(self, target_name, control.targets)
        if self.body.variants != 1 or self.catheter.variants != 1:
            raise ValueError("guidewire_containment: the guidewire and catheter take a single geometry variant")
        # Chain arclength in the material/rest configuration (no assumption of equal edge lengths).
        self.wire_arc = wp.array(np.r_[0.0, np.cumsum(self.body.rod.rest_len[0])].astype(np.float32), dtype=float, device=dev)
        self.catheter_arc = wp.array(np.r_[0.0, np.cumsum(self.catheter.rod.rest_len[0])].astype(np.float32), dtype=float, device=dev)
        self.origin_offset = float(np.dot(self.body.rod.start[0] - self.catheter.rod.start[0], self.catheter.rod.direction[0]))
        self.wire_delta = wp.zeros((E, self.body.count), dtype=wp.vec3, device=dev)
        self.catheter_delta = wp.zeros((E, self.catheter.count), dtype=wp.vec3, device=dev)
        self.catheter_count = wp.zeros((E, self.catheter.count), dtype=wp.int32, device=dev)

    @property
    def insertion_based(self):
        """Boolean control for nearest/insertion association (also used by the standalone panel)."""
        return self.mode == "insertion"

    @insertion_based.setter
    def insertion_based(self, value):
        self.mode = "insertion" if check_bool("guidewire_containment.insertion_based", value) else "nearest"

    def iteration(self, scene, dt, k, iterations):
        b, c = self.body, self.catheter
        wp.launch(project_guidewire, dim=(scene.envs, b.count),
                  inputs=[scene.field("q", b), scene.field("q", c), scene.field("flags", b), scene.field("flags", c),
                          scene.field("inv_mass", b), scene.field("inv_mass", c), scene.field("radius", b),
                          self.inner_radius, self.stiffness, self.weight_ratio, self.insertion, self.wire_targets,
                          self.catheter_targets, self.wire_arc, self.catheter_arc, self.origin_offset,
                          int(self.mode == "insertion"), int(self.centerline), int(self.tip_fade), c.count],
                  outputs=[self.wire_delta, self.catheter_delta, self.catheter_count], device=scene.device)
        wp.launch(apply_sliding, dim=(scene.envs, max(b.count, c.count)), inputs=[b.count, c.count],
                  outputs=[scene.field("q", b), scene.field("q", c), self.wire_delta, self.catheter_delta,
                           self.catheter_count], device=scene.device)

    def reset(self, scene, mask):
        self.clear(mask, (self.wire_delta, wp.vec3(0.0)), (self.catheter_delta, wp.vec3(0.0)),
                   (self.catheter_count, wp.int32(0)))


# Adapted from VascularVR/Assets/DefKit/ElasticRod/Systems/DefKitRodsSlidingSystem.cs:
# RodsSlidingJobNearestBruteForce / RodsSlidingVariableRestLengthsJob (nearest and insertion association).
# Changes: (env,node) Jacobi, XYZ only, user weight ratio with pinned-node masks, active masks, optional clearance;
# remove the axial component fully in insertion mode, no current-position stabilization pass.
@wp.kernel
def project_guidewire(
    q: wp.array2d(dtype=wp.vec3), catheter_q: wp.array2d(dtype=wp.vec3),
    flags: wp.array2d(dtype=wp.int32), catheter_flags: wp.array2d(dtype=wp.int32),
    inv_mass: wp.array2d(dtype=float), catheter_mass: wp.array2d(dtype=float), radius: wp.array2d(dtype=float),
    inner_radius: wp.array(dtype=float), stiffness: wp.array(dtype=float), weight_ratio: wp.array(dtype=float),
    insertion: wp.array(dtype=float), wire_targets: wp.array(dtype=wp.vec3), catheter_targets: wp.array(dtype=wp.vec3),
    wire_arc: wp.array(dtype=float), catheter_arc: wp.array(dtype=float), origin_offset: float,
    insertion_mode: int, centerline: int, tip_fade: int, catheter_nodes: int,
    wire_delta: wp.array2d(dtype=wp.vec3), catheter_delta: wp.array2d(dtype=wp.vec3), counts: wp.array2d(dtype=wp.int32),
):
    env, node = wp.tid()
    if (flags[env, node] & ACTIVE) == 0:
        return
    p = q[env, node]
    best_segment = int(-1)
    best_t = float(0.0)
    best_distance = float(1.0e30)
    closest = wp.vec3(0.0)
    tangent = wp.vec3(0.0)
    material_s = wire_arc[node] + origin_offset + insertion[env] + wire_targets[env][0] - catheter_targets[env][0]
    if insertion_mode != 0 and (material_s < 0.0 or material_s > catheter_arc[catheter_nodes - 1]):
        return
    for s in range(catheter_nodes - 1):
        if (catheter_flags[env, s] & ACTIVE) == 0 or (catheter_flags[env, s + 1] & ACTIVE) == 0:
            continue
        a = catheter_q[env, s]
        edge = catheter_q[env, s + 1] - a
        length_sq = wp.dot(edge, edge)
        if length_sq <= 1.0e-16:
            continue
        if insertion_mode != 0:
            if material_s < catheter_arc[s] or material_s > catheter_arc[s + 1]:
                continue
            t = (material_s - catheter_arc[s]) / (catheter_arc[s + 1] - catheter_arc[s])
            best_segment = s
            best_t = t
            closest = a + t * edge
            tangent = wp.normalize(edge)
            break
        else:
            t = wp.dot(p - a, edge) / length_sq
            point = a + wp.clamp(t, 0.0, 1.0) * edge
            distance_sq = wp.dot(p - point, p - point)
            if distance_sq < best_distance:
                best_distance = distance_sq
                best_segment = s
                best_t = t
                closest = point
    j = best_segment
    if j < 0:
        return
    if (j == 0 and best_t < 0.0) or (j == catheter_nodes - 2 and best_t > 1.0):
        return
    t = wp.clamp(best_t, 0.0, 1.0)
    delta = p - closest
    if insertion_mode != 0:
        delta = delta - tangent * wp.dot(delta, tangent)
    distance = wp.length(delta)
    clearance = float(0.0)
    if centerline == 0:
        clearance = wp.max(0.0, inner_radius[env] - radius[env, node])
    if distance <= clearance or distance <= 1.0e-8:
        return
    ratio = wp.clamp(weight_ratio[env], 0.0, 1.0)
    # Unity-style split: mass only identifies pinned nodes, not the correction ratio.
    wa = float(0.0)
    wb0 = float(0.0)
    wb1 = float(0.0)
    if inv_mass[env, node] > 0.0:
        wa = 1.0 - ratio
    if catheter_mass[env, j] > 0.0:
        wb0 = ratio
    if catheter_mass[env, j + 1] > 0.0:
        wb1 = ratio
    b0, b1 = 1.0 - t, t
    denom = wa + wb0 * b0 * b0 + wb1 * b1 * b1
    if denom <= 0.0:
        return
    strength = wp.clamp(stiffness[env], 0.0, 1.0)
    if tip_fade != 0 and j == catheter_nodes - 2:
        strength = strength * (1.0 - t)
    correction = delta * (strength * (distance - clearance) / (distance * denom))
    wire_delta[env, node] = -wa * correction
    if wb0 > 0.0 and b0 > 0.0:
        wp.atomic_add(catheter_delta, env, j, wb0 * b0 * correction)
        wp.atomic_add(counts, env, j, 1)
    if wb1 > 0.0 and b1 > 0.0:
        wp.atomic_add(catheter_delta, env, j + 1, wb1 * b1 * correction)
        wp.atomic_add(counts, env, j + 1, 1)


@wp.kernel
def apply_sliding(
    wire_nodes: int, catheter_nodes: int,
    q: wp.array2d(dtype=wp.vec3), catheter_q: wp.array2d(dtype=wp.vec3),
    wire_delta: wp.array2d(dtype=wp.vec3), catheter_delta: wp.array2d(dtype=wp.vec3), counts: wp.array2d(dtype=wp.int32),
):
    env, node = wp.tid()
    if node < wire_nodes:
        q[env, node] = q[env, node] + wire_delta[env, node]
        wire_delta[env, node] = wp.vec3(0.0)
    if node < catheter_nodes:
        count = counts[env, node]
        if count > 0:
            catheter_q[env, node] = catheter_q[env, node] + catheter_delta[env, node] / float(count)
        catheter_delta[env, node] = wp.vec3(0.0)
        counts[env, node] = 0
