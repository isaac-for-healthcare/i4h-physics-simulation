# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Catheter controls: insertion along a fixed track, axial rotation and a steerable tip, batched per env.

omniendo's ``catheter_root``, ``catheter_track`` and ``catheter_tip_bend`` constraints
(xcath/scenes/*.yaml) collapse into this one system, kernels ported from
omniendo/xpbd_rod/batched_xcath.py:68-146. Actions are omniendo's Isaac Lab contract
(omniendo/isaaclab/actions.py:56-61): ``actions (E, 3)`` are normalised rates in ``[-1, 1]`` for
insertion, rotation and tip bend; every ``step_start`` integrates them on device into
``targets (E,) vec3`` = (insertion distance, rotation angle, tip angle) scaled by ``rates`` and
clamped to ``[lower, upper]``. Isaac Lab writes ``actions`` in ``_apply_action``, the app's
``CatheterDriver`` otherwise.

Per substep, after the rod predicted its frames, the root node is teleported to
``track_start + direction * insertion`` (slewed by ``max_delta`` per substep) with its frame set to
the rest frame twisted about the local tangent by the rotation angle: insertion drags the whole
rod, nothing is fed or activated. After the rod's constraint projection every iteration, the shaft
nodes whose axial coordinate is inside ``[0, track_length]`` are snapped onto the track line
(``track_stiffness`` 1 = hard), except the root and the last ``tip_edges`` nodes. The tip bend is
written once per step into the rod's live ``bend_offset``: ``tip_axis * angle / tip_edges`` on the
last ``tip_edges`` bend constraints. The track starts at the rod's rest root along its rest tangent;
``rod_containment`` must be listed after this system so the vessel projection sees the track
result (omniendo POST hook order). An env whose root node is inactive (``scene.flags``) is not driven.

``guide_tip`` (opt-in, not omniendo's): the last ``tip_edges`` nodes are snapped onto the track too while they are on
it, like a steerable tip inside its introducer: the tip bends once it has left the guide. Without it a tip bent while
the catheter still lies on its track outside a deformable vessel curls before the vessel's entry, misses it and drags
the wall when inserted (``aorta_centreline``, NVBug 6940614).

Mounted (``mount(0)``, a host body holds the catheter's driver, i4h_isaaclab.coupling): the track's start and the root's
rest frame come from ``mount_pose (E, 1)`` (component frame, written by the host before each step) instead of the rest
root: the start is the mount's position, the rest frame its rotation, and the direction the rest tangent carried by
it. A mount at the rest root frame drives exactly as unmounted. Products for the coupling, per env, as the tools'
(``impulse``: the sum of m * dx the driver imposed on the rod over the step; ``moment``: its moment about the root):
the guide's snaps, and with ``rod_direct`` the root's hold: the negated stretch multipliers of the first edge (the
impulse the rod's constraints would have given the locked root) and their rotational Jacobian contraction (the
angular impulse they would have given its frame: the bending and twisting moment, as catheter_vasculature_solver's
``proximal_wrench``). ``names`` and ``root (E, 1)`` (the root's target) complete the mount interface.

With ``track_path``, insertion instead samples arc length on that polyline, clamped to its
endpoints. The root follows its tangent while retaining authored roll and commanded twist.
Parallel-transport frames preserve authored roll; local-Z twist is right-multiplied.
The full orientation slews at max_angular_speed, briefly lagging sharp corners. Both root
and shaft guidance stay patient-fixed; mount errors report displacement/rotation of the holder
from its authored introducer pose. Stored insertion targets stop at the route endpoints.
Without a path, straight-track behavior is unchanged.
``external_pose`` still gives the caller exclusive ownership of the proximal pose.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp
from i4h_physics.checks import check_bool, check_int
from i4h_physics.scene import ACTIVE
from i4h_physics.systems.base import System
from i4h_physics.systems.rods.rod_direct import RodDirect
from i4h_physics.systems.rods.rod_pbd import RodPbd


@dataclass(eq=False)
class CatheterControl(System):
    state_products = ("targets",)  # per-env products a host observes (System.state_products)
    rod: object  # rod_direct or rod_pbd system id in YAML; the instance after construction
    track_length: float  # live, per env: the guide ends here (from the rod's rest root along its direction)
    tip_edges: int = 0  # structural: distal bend constraints that carry the tip angle (off the track unless guide_tip)
    tip_axis: tuple = (1.0, 0.0, 0.0)  # structural: material-frame axis the tip bends about
    guide_tip: bool = False  # structural: the track guides the tip nodes too while they are on it (not omniendo's)
    track_stiffness: float = 1.0  # live, per env: fraction of the snap onto the track per iteration
    rates: tuple = (0.5, 1.5, 1.0)  # live (E, 3): m/s, rad/s, rad/s at action 1 (omniendo XCathVelocityActionCfg)
    lower: tuple = (0.0, -1.0e9, -1.5)  # live (E, 3): target bounds (insertion >= 0, tip in [-1.5, 1.5] as xcath.py)
    upper: tuple = (1.0e9, 1.0e9, 1.5)  # live (E, 3); the case caps insertion at its track length
    max_delta: float = 0.01  # live, per env: root motion per substep (omniendo catheter_max_delta)
    max_angular_speed: float = 2.0 * np.pi  # live rad/s; routed-root shortest-path orientation slew
    tip_mapping: str = "per_edge"  # structural: per_edge (omniendo: angle / tip_edges per edge) or polyline (the tip
    # polyline turns by the angle: sin(angle / (2 tip_edges - 1)) per edge, the workflow's tip_bend_rest_component)

    root_mode: str = "track"  # structural: track or externally commanded component-frame pose
    track_path: object = None  # immutable component-frame polyline: root insertion is arc length from its first point.
    # Shaft guidance stays in component coordinates; live track_length is ignored. None retains the straight track.
    # A list of one polyline per rod variant (add_rod variants) routes each anatomy separately.
    distal_free_nodes: int | None = None  # independent of tip steering; None retains tip_edges default

    target_mode: str = "rate"  # rate integration, or absolute_targets from Control

    is_control = True
    command_view_spec = {"actions": (0, 3), "insertion": (0, 1), "rotation": (1, 2), "bend": (2, 3)}

    @classmethod
    def declare_storage(cls, authoring, declarations, spec, records):
        from i4h_endoluminal.rod_storage import publish_catheter_control
        return publish_catheter_control(authoring.scene, declarations, spec.get('id', spec['type']),
                                        rod=spec['rod'], settings=spec)


    refs = ("rod",)
    structural = System.structural + ("tip_edges", "tip_axis", "tip_mapping", "guide_tip", "root_mode", "track_path", "distal_free_nodes", "target_mode")

    @classmethod
    def output_layout(cls, scene, spec):
        return {"tool": [(0, spec["rod"])]}

    def __post_init__(self):
        scene = self.scene
        rod = self.rod
        if not isinstance(rod, (RodDirect, RodPbd)):
            raise TypeError("catheter_control.rod must name a rod_direct or rod_pbd system")
        self.body = b = rod.body
        self.controls = b.rod_controls
        m = b.rod
        if m is None:
            raise TypeError("catheter_control drives a straight rod asset (a chain with an insertion track), not a centreline tree")
        E, dev = scene.envs, scene.device
        self.P, self.F, self.B = b.count, rod.frame_count, rod.bend_count
        self.tip_edges = check_int("catheter_control.tip_edges", self.tip_edges)
        self.guide_tip = check_bool("catheter_control.guide_tip", self.guide_tip)
        self.tip_axis = tuple(float(x) for x in self.tip_axis)
        if not 0 <= self.tip_edges < self.B:
            raise ValueError(f"catheter_control.tip_edges must be in [0, {self.B}) for this rod, got {self.tip_edges}")
        if len(self.tip_axis) != 3:
            raise ValueError("catheter_control.tip_axis is a 3-vector")
        if self.tip_mapping not in ("per_edge", "polyline"):
            raise ValueError(f"catheter_control.tip_mapping must be 'per_edge' or 'polyline', got {self.tip_mapping!r}")
        if self.root_mode not in ("track", "external_pose"):
            raise ValueError("catheter_control.root_mode must be 'track' or 'external_pose'")
        if self.distal_free_nodes is not None:
            free = np.asarray(self.distal_free_nodes)
            if free.dtype.kind not in 'iu' or free.shape not in ((), (b.variants,)):
                raise ValueError("distal_free_nodes must be an integer or one integer per rod variant")
            if np.any(free < 0) or np.any(free >= self.P):
                raise ValueError("catheter_control.distal_free_nodes must be in [0, node count)")
            self.distal_free_nodes = int(free) if free.ndim == 0 else tuple(map(int, free))
        if self.track_path is not None:
            from i4h_endoluminal.route_geometry import variant_paths
            shared = np.asarray(self.track_path[0], dtype=object).ndim != 2
            paths = variant_paths(self.track_path, b.variants)
            rows = [tuple(tuple(float(x) for x in row) for row in path) for path in paths]
            self.track_path = rows[0] if shared else tuple(rows)
        if self.target_mode not in ("rate", "absolute"):
            raise ValueError("catheter_control.target_mode must be rate or absolute")
        from i4h_endoluminal.rod_storage import CATHETER_LIVE, bind_endoluminal
        bind_endoluminal(self, 'catheter_control')
        self.register_live(*CATHETER_LIVE)
        if self.track_path is not None and self.root_mode == "track":
            # Extend routed observations only; preserve existing straight-track
            # and caller-owned-pose policy/recording column layouts.
            self.state_products = ("targets", "mount_position_error", "mount_rotation_error")
        self._prepared_tip_edges = self.tip_edges
        self.freeze("id", "P", "F", "B", "rod", "root_mode", "track_path", "distal_free_nodes", "target_mode")
        # Mount interface (i4h_isaaclab.coupling): one "instrument", the catheter's driver.
        self.names, self.count = [b.name], 1
        self.impulse = wp.zeros((E, 1), dtype=wp.vec3, device=dev)  # product: sum of m * dx the driver imposed this step
        self.moment = wp.zeros((E, 1), dtype=wp.vec3, device=dev)  # product: its moment about the root
        self._lambda = getattr(rod, "lambda_sum", None)  # rod_direct's multipliers: the root's hold
        self._jacobian = getattr(rod, "jacobian_rot", None)

    def action_bounds(self, workspace: float) -> tuple[list, list]:
        """Normalised insertion, rotation and tip-bend rates: [-1, 1] each (``rates`` scales them)."""
        return [-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]

    def mount(self, k: int = 0) -> None:
        """A host body holds the driver from the next step on, through ``mount_pose`` (a device flag: no recapture)."""
        if self.root_mode == "external_pose":
            raise ValueError("external_pose root and rigid mount cannot both own a catheter")
        if k != 0:
            raise IndexError(f"catheter_control: the mount index is 0, got {k}")
        self.mounted.fill_(1)

    def write_root_poses(self, positions, rotations) -> None:
        """Copy complete (E,3)/(E,4) component-frame poses, xyzw, into persistent buffers.

        Torch producers use their current stream; Warp producers use the current
        Warp stream on this device. Callers using other Warp streams must order
        them before this call. Device inputs must be float32 on the scene device.
        The quaternion must be finite and nonzero; the kernel normalizes it. NumPy inputs are validated;
        Torch and Warp inputs are not (no device sync), so a zero or non-finite quaternion gives NaN frames.
        """
        if self.root_mode != "external_pose":
            raise ValueError("write_root_poses requires root_mode='external_pose'")
        sources = []
        for value, target, width, dtype in ((positions, self.root_positions, 3, wp.vec3),
                                            (rotations, self.root_rotations, 4, wp.quat)):
            if type(value).__module__.split(".")[0] == "torch":
                from i4h_physics.stepper import warp_after_torch
                if tuple(value.shape) != (self.scene.envs, width):
                    raise ValueError(f"root pose must have shape ({self.scene.envs}, {width})")
                warp_after_torch(value, self.scene.device)
                source = wp.from_torch(value, dtype=dtype)
            elif isinstance(value, wp.array):
                source = value
                if source.dtype == wp.float32 and source.shape == (self.scene.envs, width):
                    source = source.view(dtype)
                elif dtype == wp.quat and source.dtype == wp.vec4:
                    source = source.view(wp.quat)
            else:
                array = np.asarray(value, np.float32)
                if array.shape != (self.scene.envs, width) or not np.isfinite(array).all():
                    raise ValueError(f"root pose must have finite shape ({self.scene.envs}, {width})")
                if width == 4 and np.any(np.linalg.norm(array, axis=1) <= 1.0e-12):
                    raise ValueError("root rotations must be nonzero xyzw quaternions")
                source = wp.array(array, dtype=dtype, device=self.scene.device)
            if source.shape != target.shape or source.dtype != dtype or source.device != target.device:
                raise ValueError("root pose device, shape and float32 vector dtype must match the component")
            sources.append(source)
        for source, target in zip(sources, (self.root_positions, self.root_rotations)):
            wp.copy(target, source)
        self._command_sources = sources  # keep asynchronous copy sources alive

    @property
    def root_reaction(self) -> bool:
        """The root's hold is measured (``rod_direct``); with ``rod_pbd`` only the guide's snaps are."""
        return self._lambda is not None


    active_refs = ("rod",)

    def prepare(self, scene):
        scene.storage.check()
        super().prepare(scene)
        speeds = self.max_angular_speed.numpy()
        if not np.isfinite(speeds).all() or np.any(speeds <= 0):
            raise ValueError("max_angular_speed must be finite and positive")
        if self.track_path is not None and self.root_mode == "track":
            low, high = self.lower.numpy()[:, 0], self.upper.numpy()[:, 0]
            end = self.guide_arc.numpy()[:, -1][self.body.variant_of_env]
            if np.any(np.maximum(0, low) > np.minimum(end, high)):
                raise ValueError("insertion limits do not intersect track_path")
        if not self.enabled:  # step_start no longer clears them: the coupling must not read the last reaction again
            self.zero(None, "impulse", "moment")
        new = check_int("catheter_control.tip_edges", self.tip_edges)
        if not 0 <= new < self.B:
            raise ValueError(f"catheter_control.tip_edges must be in [0, {self.B})")
        if len(self.tip_axis) != 3 or self.tip_mapping not in ("per_edge", "polyline"):
            raise ValueError("invalid catheter tip axis or mapping")
        old = self._prepared_tip_edges
        if new < old:
            for world in range(scene.envs):
                self.controls.bend_offset[world][self.B-old:self.B-new].zero_()
        self._prepared_tip_edges = new
        if self.distal_free_nodes is None:
            self.free_nodes.fill_(0 if self.guide_tip else new)

    def step_start(self, scene, dt):
        self.impulse.zero_()
        self.moment.zero_()
        wp.launch(advance_targets, dim=scene.envs,
                  inputs=[self.actions, self.rates, self.lower, self.upper, dt, wp.vec3(*self.tip_axis), self.tip_edges, self.B,
                          int(self.tip_mapping == "polyline"), int(self.root_mode == "external_pose"),
                          int(self.target_mode == "absolute"), self.absolute_targets, self.rod.variant,
                          self.guide_arc, self.guide_count, int(self.track_path is not None and self.root_mode != "external_pose")],
                  outputs=[self.targets, self.controls.bend_offset], device=scene.device)

    def substep_start(self, scene, dt, s, substeps):
        b, rod = self.body, self.rod
        wp.launch(root_controls, dim=scene.envs,
                  inputs=[self.targets, self.track_start, self.track_direction, self.base_orientation, rod.variant,
                          scene.field("flags", b), self.max_delta, self.F, self.mounted, self.mount_pose,
                          int(self.root_mode == "external_pose"), self.root_positions, self.root_rotations,
                          self.guide_path, self.guide_count, int(self.track_path is not None),
                          self.guide_arc, self.guide_frames, self.max_angular_speed, dt],
                  outputs=[scene.field("q", b), scene.field("q_prev", b), rod.frame, rod.frame_pred, self.root, self.root_orientation,
                           self.mount_position_error, self.mount_rotation_error],
                  device=scene.device)

    def iteration(self, scene, dt, k, iterations):
        b = self.body
        wp.launch(track_guidance, dim=(scene.envs, self.P),
                  inputs=[scene.field("inv_mass", b), scene.field("flags", b), self.track_start, self.track_direction,
                          self.base_orientation, self.rod.variant, self.track_length, self.track_stiffness,
                          self.free_nodes,
                          self.P, self.mounted, self.mount_pose, self.root, self.guide_path, self.guide_count,
                          int(self.track_path is not None)],
                  outputs=[scene.field("q", b), self.impulse, self.moment], device=scene.device)

    def substep_end(self, scene, dt):
        if self._lambda is not None:
            wp.launch(root_hold, dim=scene.envs, inputs=[self._lambda, self._jacobian, self.B],
                      outputs=[self.impulse, self.moment], device=scene.device)

    def reset(self, scene, mask):
        """Selected envs: actions and targets to zero, matching ``Scene.reset`` putting the root back at rest and
        the rod's own reset zeroing ``bend_offset``."""
        self.clear(mask, (self.actions, wp.float32(0.0)))
        self.clear(mask, (self.targets, wp.vec3(0.0, 0.0, 0.0)))
        self.zero(mask, "impulse", "moment", "mount_position_error", "mount_rotation_error")
        self.clear(mask, (self.absolute_targets, wp.vec3(0.0)))
        wp.launch(reset_root_commands, dim=scene.envs,
                  inputs=[mask, self.root_start_positions, self.root_start_rotations, int(self.root_mode == "external_pose")],
                  outputs=[self.root_positions, self.root_rotations, self.root, self.root_orientation], device=scene.device)

    def place_after_host_reset(self, scene, mask, previous_mount):
        if self.track_path is not None:
            return  # the patient-fixed route does not follow a reset holder
        wp.launch(rebase_mounted_rod, dim=(scene.envs, max(self.P, self.F)),
                  inputs=[mask, self.mounted, previous_mount, self.mount_pose, self.P, self.F],
                  outputs=[scene.field("q", self.body), scene.field("q_prev", self.body),
                           scene.field("qd", self.body), self.rod.frame, self.rod.frame_pred,
                           self.root, self.root_orientation], device=scene.device)

    def restore_episode(self, scene, mask):
        self.reset(scene, mask)
        # Scene and rod episode rows have just been restored. Place their authored
        # rest geometry in the current holder frame before the next physics step.
        if self.track_path is not None:
            return  # patient-fixed route, including episode restoration
        wp.launch(reset_mounted_rod, dim=(scene.envs, max(self.P, self.F)),
                  inputs=[mask, self.mounted, self.mount_pose, self.rod.variant,
                          self.track_start, self.base_orientation, self.P, self.F],
                  outputs=[scene.field("q", self.body), scene.field("q_prev", self.body),
                           scene.field("qd", self.body), self.rod.frame, self.rod.frame_pred, self.root, self.root_orientation],
                  device=scene.device)


# --- kernels -----------------------------------------------------------------------------------------


# Device form of omniendo/isaaclab/actions.py:56-61 (XCathVelocityAction.process_actions) and
# examples/xcath_parallel.py:53-60: clamp the rate, integrate over dt, clamp the target; then
# batched_xcath.py:97-115 (_apply_tip_controls): the tip angle spread over the last ``tip_edges`` bend
# constraints as the offset the rod adds to its immutable rest Darboux (the other entries stay zero).
@wp.kernel
def advance_targets(
    actions: wp.array2d(dtype=wp.float32),
    rates: wp.array2d(dtype=wp.float32),
    lower: wp.array2d(dtype=wp.float32),
    upper: wp.array2d(dtype=wp.float32),
    dt: wp.float32,
    tip_axis: wp.vec3,
    tip_edges: wp.int32,
    B: wp.int32,
    polyline: wp.int32,
    external_pose: wp.int32,
    absolute: wp.int32,
    absolute_targets: wp.array(dtype=wp.vec3),
    variant: wp.array(dtype=wp.int32),
    arc: wp.array2d(dtype=wp.float32),
    path_count: wp.array(dtype=wp.int32),
    routed: wp.int32,
    targets: wp.array(dtype=wp.vec3),
    bend_offset: wp.array2d(dtype=wp.vec3),
):
    env = wp.tid()
    v = variant[env]
    t = targets[env]
    out = wp.vec3(0.0, 0.0, 0.0)
    for k in range(3):
        a = wp.clamp(actions[env, k], -1.0, 1.0)
        if external_pose == 0 or k == 2:
            value = t[k] + a * rates[env, k] * dt
            if absolute != 0:
                value = absolute_targets[env][k]
            lo = lower[env, k]
            hi = upper[env, k]
            if k == 0 and routed != 0:
                lo = wp.max(0.0, lo)
                hi = wp.min(arc[v, path_count[v] - 1], hi)
            out[k] = wp.clamp(value, lo, hi)
    targets[env] = out
    if tip_edges == 0:
        return
    per_edge = out[2] / wp.float32(tip_edges)
    if polyline != 0:  # rest Darboux turns frames, the polyline follows midpoints: 2n - 1 half-turns (newton_catheter_physics.py:157-176)
        per_edge = wp.sin(out[2] / wp.float32(2 * tip_edges - 1))
    for e in range(B - tip_edges, B):
        bend_offset[env, e] = tip_axis * per_edge


# Ported from batched_xcath.py:68-96 (_apply_root_controls). Edits: one thread per env; positions and
# predicted positions are the body's (E, P) views of scene.q_prev and scene.q at (env, 0) (both written, so the root's
# velocity is zero); orientations/predicted are the rod's frame/frame_pred at env*F; previous_orientations
# dropped; track and base orientation per variant; an inactive root is left alone.
@wp.func
def route_pose(path: wp.array2d(dtype=wp.vec3), arc: wp.array2d(dtype=wp.float32),
               frames: wp.array2d(dtype=wp.quat), v: wp.int32, count: wp.int32, insertion: wp.float32):
    distance = wp.clamp(insertion, 0.0, arc[v, count - 1])
    lo = int(0)
    hi = count - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if arc[v, mid] <= distance:
            lo = mid
        else:
            hi = mid
    fraction = (distance - arc[v, lo]) / (arc[v, lo + 1] - arc[v, lo])
    return path[v, lo] + (path[v, lo + 1] - path[v, lo]) * fraction, frames[v, lo]


@wp.func
def limited_orientation(previous: wp.quat, target: wp.quat, limit: wp.float32):
    relative = wp.normalize(target * wp.quat_inverse(previous))
    if relative[3] < 0.0:
        relative = -relative
        target = -target
    axis = wp.vec3(relative[0], relative[1], relative[2])
    sine = wp.length(axis)
    angle = 2.0 * wp.atan2(sine, wp.abs(relative[3]))
    if angle > limit and sine > 1.0e-8:
        return wp.normalize(wp.quat_from_axis_angle(axis / sine, limit) * previous)
    return target


@wp.kernel
def root_controls(
    targets: wp.array(dtype=wp.vec3),
    track_start: wp.array(dtype=wp.vec3),
    track_direction: wp.array(dtype=wp.vec3),
    base_orientation: wp.array(dtype=wp.quat),
    variant: wp.array(dtype=wp.int32),
    flags: wp.array2d(dtype=wp.int32),
    max_delta: wp.array(dtype=wp.float32),
    F: wp.int32,
    mounted: wp.array(dtype=wp.int32),
    mount_pose: wp.array2d(dtype=wp.transform),
    external_pose: wp.int32,
    root_positions: wp.array(dtype=wp.vec3),
    root_rotations: wp.array(dtype=wp.quat),
    path: wp.array2d(dtype=wp.vec3),
    path_count: wp.array(dtype=wp.int32),
    routed: wp.int32,
    arc: wp.array2d(dtype=wp.float32),
    route_frames: wp.array2d(dtype=wp.quat),
    max_angular_speed: wp.array(dtype=wp.float32),
    dt: wp.float32,
    q: wp.array2d(dtype=wp.vec3),
    q_prev: wp.array2d(dtype=wp.vec3),
    frame: wp.array(dtype=wp.quat),
    frame_pred: wp.array(dtype=wp.quat),
    root_target: wp.array2d(dtype=wp.vec3),
    root_orientation: wp.array(dtype=wp.quat),
    mount_position_error: wp.array(dtype=wp.vec3),
    mount_rotation_error: wp.array(dtype=wp.vec3),
):
    env = wp.tid()
    v = variant[env]
    root = 0  # the root node of the env's (E, P) view
    if (flags[env, root] & ACTIVE) == 0:
        return
    start, direction, base = track_frame(track_start[v], track_direction[v], base_orientation[v], mounted[0], mount_pose[env, 0])
    target = start + direction * targets[env][0]
    orientation = base
    if routed != 0 and external_pose == 0:
        target, orientation = route_pose(path, arc, route_frames, v, path_count[v], targets[env][0])
    mount_position_error[env] = wp.vec3(0.0)
    mount_rotation_error[env] = wp.vec3(0.0)
    if mounted[0] != 0:
        mount_position_error[env] = wp.transform_get_translation(mount_pose[env, 0]) - track_start[v]
        error = wp.normalize(wp.transform_get_rotation(mount_pose[env, 0]) * wp.quat_inverse(base_orientation[v]))
        if error[3] < 0.0:
            error = -error
        axis = wp.vec3(error[0], error[1], error[2])
        sine = wp.length(axis)
        if sine > 1.0e-8:
            mount_rotation_error[env] = axis * (2.0 * wp.atan2(sine, error[3]) / sine)
    if external_pose != 0:
        target = root_positions[env]
    delta = target - q[env, root]
    length = wp.length(delta)
    limit = max_delta[env]
    if external_pose == 0 and length > limit and length > 1.0e-12:
        target = q[env, root] + delta * (limit / length)
    q[env, root] = target
    q_prev[env, root] = target
    root_target[env, 0] = target

    twist = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), targets[env][1])
    orientation = orientation * twist
    if external_pose != 0:
        orientation = wp.normalize(root_rotations[env])
    if routed != 0 and external_pose == 0:
        orientation = limited_orientation(root_orientation[env], orientation, max_angular_speed[env] * dt)
    root_orientation[env] = orientation
    frame[env * F] = orientation
    frame_pred[env * F] = orientation


# Ported from batched_xcath.py:116-146 (_project_track_guidance). Edits: (env, node) prologue; predicted
# positions are the body's (E, P) view of scene.q; track_enabled dropped (disable the system instead);
# tip_edge_count is a structural scalar; track per variant, length and stiffness live per env; inactive
# nodes skipped.
@wp.kernel
def track_guidance(
    inv_mass: wp.array2d(dtype=wp.float32),
    flags: wp.array2d(dtype=wp.int32),
    track_start: wp.array(dtype=wp.vec3),
    track_direction: wp.array(dtype=wp.vec3),
    base_orientation: wp.array(dtype=wp.quat),
    variant: wp.array(dtype=wp.int32),
    track_length: wp.array(dtype=wp.float32),
    track_stiffness: wp.array(dtype=wp.float32),
    free_nodes: wp.array(dtype=wp.int32),
    P: wp.int32,
    mounted: wp.array(dtype=wp.int32),
    mount_pose: wp.array2d(dtype=wp.transform),
    root_target: wp.array2d(dtype=wp.vec3),
    path: wp.array2d(dtype=wp.vec3),
    path_count: wp.array(dtype=wp.int32),
    routed: wp.int32,
    q: wp.array2d(dtype=wp.vec3),
    impulse: wp.array2d(dtype=wp.vec3),
    moment: wp.array2d(dtype=wp.vec3),
):
    env, local = wp.tid()
    if local == 0 or local >= P - free_nodes[variant[env]]:
        return
    particle = local
    if inv_mass[env, particle] <= 0.0 or (flags[env, particle] & ACTIVE) == 0:
        return
    v = variant[env]
    position = q[env, particle]
    start, direction, base = track_frame(track_start[v], track_direction[v], base_orientation[v], mounted[0], mount_pose[env, 0])
    t = wp.dot(position - start, direction)
    closest = start + direction * t
    if routed != 0:
        # Same closest-point algorithm as CathRodSolver._track_polyline_kernel.
        # Path lives in component coordinates, independently of root ownership.
        closest = path[v, 0]
        best = wp.length_sq(position - closest)
        for segment in range(path_count[v] - 1):
            a = path[v, segment]
            ab = path[v, segment + 1] - a
            u = wp.clamp(wp.dot(position - a, ab) / wp.dot(ab, ab), 0.0, 1.0)
            candidate = a + ab * u
            distance = wp.length_sq(position - candidate)
            if distance < best:
                closest = candidate
                best = distance
    elif t < 0.0 or t > track_length[env]:
        return
    dx = (closest - position) * track_stiffness[env]
    q[env, particle] = position + dx
    snap = dx / inv_mass[env, particle]  # m * dx the guide imposed (the coupling's products)
    wp.atomic_add(impulse, env, 0, snap)
    wp.atomic_add(moment, env, 0, wp.cross(position - root_target[env, 0], snap))


@wp.func
def track_frame(start: wp.vec3, direction: wp.vec3, base: wp.quat, mounted: wp.int32, mount: wp.transform):
    """The track's start, direction and the root's rest frame: the rest root's, or the mount's (the rest tangent carried
    from the rest frame into the mount's)."""
    if mounted == 0:
        return start, direction, base
    frame = wp.normalize(wp.transform_get_rotation(mount))
    return wp.transform_get_translation(mount), wp.quat_rotate(frame, wp.quat_rotate_inv(base, direction)), frame


# The root's hold (rod_direct): the first edge's stretch multipliers are the impulse its constraint would have given the
# locked root (compute_corrections moves node 0 by inv_m0 * lambda[0:3]), and the contraction of node 0's rotational
# Jacobian columns with all six multipliers the angular impulse it would have given the root's frame (compute_corrections'
# dtheta0; xpbd_rod_solver.py _xr_proximal_wrench); the driver imposed their negatives. The Jacobian is the substep's
# last iteration's.
@wp.kernel
def root_hold(lambda_sum: wp.array(dtype=wp.float32), jacobian_rot: wp.array(dtype=wp.float32), Ed: wp.int32,
              impulse: wp.array2d(dtype=wp.vec3), moment: wp.array2d(dtype=wp.vec3)):
    env = wp.tid()
    edge = env * Ed
    base = edge * 6
    impulse[env, 0] = impulse[env, 0] - wp.vec3(lambda_sum[base], lambda_sum[base + 1], lambda_sum[base + 2])
    turn = wp.vec3(0.0, 0.0, 0.0)
    for axis in range(3):
        value = float(0.0)
        for row in range(6):
            value += jacobian_rot[edge * 36 + row * 6 + axis] * lambda_sum[base + row]
        turn[axis] = value
    moment[env, 0] = moment[env, 0] - turn


@wp.kernel
def reset_mounted_rod(
    mask: wp.array(dtype=wp.bool), mounted: wp.array(dtype=wp.int32),
    mount_pose: wp.array2d(dtype=wp.transform), variant: wp.array(dtype=wp.int32),
    track_start: wp.array(dtype=wp.vec3), base_orientation: wp.array(dtype=wp.quat),
    P: wp.int32, F: wp.int32,
    q: wp.array2d(dtype=wp.vec3), q_prev: wp.array2d(dtype=wp.vec3), qd: wp.array2d(dtype=wp.vec3),
    frame: wp.array(dtype=wp.quat), frame_pred: wp.array(dtype=wp.quat), root: wp.array2d(dtype=wp.vec3),
    root_orientation: wp.array(dtype=wp.quat),
):
    env, i = wp.tid()
    if not mask[env] or mounted[0] == 0:
        return
    v = variant[env]
    transform = mount_pose[env, 0] * wp.transform_inverse(wp.transform(track_start[v], base_orientation[v]))
    rotation = wp.transform_get_rotation(transform)
    if i < P:
        q[env, i] = wp.transform_point(transform, q[env, i])
        q_prev[env, i] = wp.transform_point(transform, q_prev[env, i])
        qd[env, i] = wp.quat_rotate(rotation, qd[env, i])
    if i < F:
        frame[env * F + i] = rotation * frame[env * F + i]
        frame_pred[env * F + i] = rotation * frame_pred[env * F + i]
    if i == 0:
        root[env, 0] = wp.transform_get_translation(mount_pose[env, 0])
        root_orientation[env] = rotation * root_orientation[env]


@wp.kernel
def reset_root_commands(mask: wp.array(dtype=wp.bool), positions: wp.array(dtype=wp.vec3),
                        rotations: wp.array(dtype=wp.quat), external_pose: wp.int32, root_positions: wp.array(dtype=wp.vec3),
                        root_rotations: wp.array(dtype=wp.quat), root: wp.array2d(dtype=wp.vec3),
                        root_orientation: wp.array(dtype=wp.quat)):
    env = wp.tid()
    if mask[env]:
        root_positions[env] = positions[env]
        root_rotations[env] = rotations[env]
        root_orientation[env] = rotations[env]
        if external_pose != 0:
            root[env, 0] = positions[env]


# Compatible public name; retain implementation identity for existing consumers.
RodDriveControl = CatheterControl


@wp.kernel
def rebase_mounted_rod(mask: wp.array(dtype=wp.bool), mounted: wp.array(dtype=wp.int32),
                       previous: wp.array2d(dtype=wp.transform), current: wp.array2d(dtype=wp.transform),
                       P: int, F: int,
                       q: wp.array2d(dtype=wp.vec3), history: wp.array2d(dtype=wp.vec3),
                       velocity: wp.array2d(dtype=wp.vec3), frame: wp.array(dtype=wp.quat),
                       predicted: wp.array(dtype=wp.quat), root: wp.array2d(dtype=wp.vec3),
                       orientation: wp.array(dtype=wp.quat)):
    e, i = wp.tid()
    if not mask[e] or mounted[0] == 0:
        return
    transform = current[e, 0] * wp.transform_inverse(previous[e, 0])
    rotation = wp.transform_get_rotation(transform)
    if i < P:
        q[e, i] = wp.transform_point(transform, q[e, i])
        history[e, i] = wp.transform_point(transform, history[e, i])
        velocity[e, i] = wp.quat_rotate(rotation, velocity[e, i])
    if i < F:
        frame[e * F + i] = rotation * frame[e * F + i]
        predicted[e * F + i] = rotation * predicted[e * F + i]
        # Angular velocity is expressed in the material frame and stays invariant.
    if i == 0:
        root[e, 0] = wp.transform_point(transform, root[e, 0])
        orientation[e] = rotation * orientation[e]
