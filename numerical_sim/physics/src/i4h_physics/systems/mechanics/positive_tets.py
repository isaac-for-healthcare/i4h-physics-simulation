# SPDX-License-Identifier: Apache-2.0

"""Opt-in step limiter for tetrahedral constraints.

Local volume repair followed by backtracking keeps accepted cells above a fraction of rest volume. A final
per-environment diagnostic fallback retains the previous accepted coordinates if the local
search does not converge. Start from positive cells and schedule this system after
all position constraints. Repairs and local trials preserve prescribed nodes. Corrections reconcile projected velocities. The scratch
reference is refreshed each frame; no physical history is stored here. This is
numerical stabilization, not a calibrated force law.
"""

from dataclasses import dataclass
import math
import warp as wp
from i4h_physics.systems.base import System
from i4h_physics.systems.mechanics.tet import Tet
from i4h_physics.systems.mechanics.particles import Particles


@dataclass(eq=False)
class PositiveTets(System):
    tet: Tet
    particles: Particles | None = None
    fraction: float = 0.05
    backtracks: int = 16
    repair_iterations: int = 8
    refs = ("tet", "particles")
    structural = System.structural + ("fraction", "backtracks", "repair_iterations")
    state_products = ("limited_events", "fallbacks")

    def __post_init__(self):
        if not isinstance(self.tet, Tet):
            raise TypeError("positive_tets.tet must reference a tet system")
        if (
            isinstance(self.fraction, bool)
            or not math.isfinite(self.fraction)
            or not 0 < self.fraction < 1
        ):
            raise ValueError(
                "positive_tets.fraction must lie strictly between zero and one"
            )
        if (
            isinstance(self.backtracks, bool)
            or not isinstance(self.backtracks, int)
            or self.backtracks < 1
        ):
            raise ValueError("positive_tets.backtracks must be a positive integer")
        if (
            isinstance(self.repair_iterations, bool)
            or not isinstance(self.repair_iterations, int)
            or self.repair_iterations < 0
        ):
            raise ValueError(
                "positive_tets.repair_iterations must be a nonnegative integer"
            )
        self.body = self.tet.body
        if self.particles is not None and (
            not isinstance(self.particles, Particles)
            or (
                self.particles.body is not None and self.particles.body is not self.body
            )
        ):
            raise ValueError("positive_tets.particles must integrate the same body")
        E, N, dev = self.scene.envs, self.body.count, self.scene.device
        self.scene.check_memory({"positive_tets_scratch": E * N * 76 + E * 16})
        self.velocity_damping = (
            self.particles.damping
            if self.particles is not None and self.particles.damping_at_finalize
            else wp.ones(E, dtype=wp.float32, device=dev)
        )
        self.reference = wp.empty((E, N), dtype=wp.vec3, device=dev)
        self.candidate = wp.empty_like(self.reference)
        self.trial = wp.empty_like(self.reference)
        self.pre_guard = wp.empty_like(self.reference)
        self.repair_delta = wp.zeros_like(self.reference)
        self.repair_count = wp.zeros((E, N), dtype=wp.int32, device=dev)
        self.touched = wp.zeros((E, N), dtype=wp.int32, device=dev)
        self.scale = wp.ones((E, N), dtype=wp.float32, device=dev)
        self.next_scale = wp.empty_like(self.scale)
        self.pending = wp.ones(E, dtype=wp.int32, device=dev)
        self.next_pending = wp.zeros(E, dtype=wp.int32, device=dev)
        self.limited_events = wp.zeros(E, dtype=wp.int32, device=dev)
        self.fallbacks = wp.zeros(E, dtype=wp.int32, device=dev)
        self.freeze("fraction", "backtracks", "repair_iterations")

    def step_start(self, scene, dt):
        self.limited_events.zero_()
        self.fallbacks.zero_()
        wp.launch(
            copy_points,
            dim=self.reference.shape,
            inputs=[scene.field("q", self.body)],
            outputs=[self.reference],
            device=scene.device,
        )

    def protect(self, scene):
        q = scene.field("q", self.body)
        wp.launch(
            copy_points,
            dim=self.reference.shape,
            inputs=[q],
            outputs=[self.candidate],
            device=scene.device,
        )
        self.touched.zero_()
        self.pending.fill_(1)
        for _ in range(self.repair_iterations):
            self.next_pending.zero_()
            wp.launch(
                repair_volumes,
                dim=(scene.envs, self.tet.tets.shape[1]),
                inputs=[
                    self.candidate,
                    scene.field("inv_mass", self.body),
                    self.tet.variant,
                    self.tet.tets,
                    self.tet.active,
                    self.tet.rest_volume,
                    self.fraction,
                    self.pending,
                ],
                outputs=[self.repair_delta, self.repair_count, self.next_pending],
                device=scene.device,
            )
            wp.launch(
                apply_repair,
                dim=self.reference.shape,
                inputs=[self.repair_delta, self.repair_count],
                outputs=[self.candidate, self.touched],
                device=scene.device,
            )
            wp.copy(self.pending, self.next_pending)
        self.scale.fill_(1.0)
        self.pending.fill_(1)
        for attempt in range(self.backtracks):
            wp.launch(
                make_trial,
                dim=self.reference.shape,
                inputs=[
                    self.reference,
                    self.candidate,
                    self.scale,
                    self.pending,
                    scene.field("inv_mass", self.body),
                ],
                outputs=[self.trial],
                device=scene.device,
            )
            wp.copy(self.next_scale, self.scale)
            self.next_pending.zero_()
            wp.launch(
                limit_cells,
                dim=(scene.envs, self.tet.tets.shape[1]),
                inputs=[
                    self.trial,
                    self.scale,
                    self.pending,
                    self.tet.variant,
                    self.tet.tets,
                    self.tet.active,
                    self.tet.rest_volume,
                    self.fraction,
                    scene.field("inv_mass", self.body),
                    int(attempt >= self.backtracks // 2),
                ],
                outputs=[self.next_scale, self.next_pending],
                device=scene.device,
            )
            wp.copy(self.scale, self.next_scale)
            wp.copy(self.pending, self.next_pending)
        wp.launch(
            apply_limited,
            dim=self.reference.shape,
            inputs=[self.reference, self.trial, self.scale, self.pending, self.touched],
            outputs=[q, self.limited_events, self.fallbacks],
            device=scene.device,
        )
        wp.launch(
            copy_points,
            dim=self.reference.shape,
            inputs=[q],
            outputs=[self.reference],
            device=scene.device,
        )

    def iteration(self, scene, dt, k, iterations):
        self.protect(scene)

    def substep_end(self, scene, dt):
        wp.copy(self.pre_guard, scene.field("q", self.body))
        self.protect(scene)
        wp.launch(
            reconcile_velocity,
            dim=self.reference.shape,
            inputs=[
                scene.field("q", self.body),
                self.pre_guard,
                scene.field("inv_mass", self.body),
                self.velocity_damping,
                dt,
            ],
            outputs=[scene.field("qd", self.body)],
            device=scene.device,
        )

    def reset(self, scene, mask):
        wp.launch(
            reset_products,
            dim=scene.envs,
            inputs=[mask],
            outputs=[self.limited_events, self.fallbacks],
            device=scene.device,
        )


@wp.kernel
def copy_points(source: wp.array2d(dtype=wp.vec3), target: wp.array2d(dtype=wp.vec3)):
    e, i = wp.tid()
    target[e, i] = source[e, i]


@wp.kernel
def make_trial(
    reference: wp.array2d(dtype=wp.vec3),
    candidate: wp.array2d(dtype=wp.vec3),
    scale: wp.array2d(dtype=wp.float32),
    pending: wp.array(dtype=wp.int32),
    inv_mass: wp.array2d(dtype=wp.float32),
    trial: wp.array2d(dtype=wp.vec3),
):
    e, i = wp.tid()
    if pending[e] == 0:
        return
    if scale[e, i] == 1.0 or inv_mass[e, i] <= 0.0:
        trial[e, i] = candidate[e, i]
    elif scale[e, i] == 0.0:
        trial[e, i] = reference[e, i]
    else:
        trial[e, i] = wp.lerp(reference[e, i], candidate[e, i], scale[e, i])


@wp.kernel
def limit_cells(
    trial: wp.array2d(dtype=wp.vec3),
    scale: wp.array2d(dtype=wp.float32),
    pending: wp.array(dtype=wp.int32),
    variant: wp.array(dtype=wp.int32),
    tets: wp.array2d(dtype=wp.vec4i),
    active: wp.array2d(dtype=wp.int32),
    rest: wp.array2d(dtype=wp.float32),
    fraction: wp.float32,
    inv_mass: wp.array2d(dtype=wp.float32),
    freeze_local: wp.int32,
    next_scale: wp.array2d(dtype=wp.float32),
    next_pending: wp.array(dtype=wp.int32),
):
    e, t = wp.tid()
    if pending[e] == 0 or active[e, t] == 0:
        return
    v = variant[e]
    ids = tets[v, t]
    a = trial[e, ids[0]]
    b = trial[e, ids[1]]
    c = trial[e, ids[2]]
    d = trial[e, ids[3]]
    volume = wp.dot(wp.cross(b - a, c - a), d - a) / 6.0
    if not wp.isfinite(volume) or volume < fraction * rest[v, t]:
        wp.atomic_max(next_pending, e, 1)
        for j in range(4):
            value = 0.5 * scale[e, ids[j]]
            if freeze_local != 0:
                value = 0.0
            if inv_mass[e, ids[j]] > 0.0:
                wp.atomic_min(next_scale, e, ids[j], value)


@wp.kernel
def apply_limited(
    reference: wp.array2d(dtype=wp.vec3),
    candidate: wp.array2d(dtype=wp.vec3),
    scale: wp.array2d(dtype=wp.float32),
    pending: wp.array(dtype=wp.int32),
    touched: wp.array2d(dtype=wp.int32),
    q: wp.array2d(dtype=wp.vec3),
    limited: wp.array(dtype=wp.int32),
    fallbacks: wp.array(dtype=wp.int32),
):
    e, i = wp.tid()
    if pending[e] != 0:
        q[e, i] = reference[e, i]
        if i == 0:
            wp.atomic_add(fallbacks, e, 1)
    else:
        q[e, i] = candidate[e, i]
    if scale[e, i] < 1.0 or touched[e, i] != 0:
        wp.atomic_add(limited, e, 1)


@wp.kernel
def reset_products(
    mask: wp.array(dtype=wp.bool),
    limited: wp.array(dtype=wp.int32),
    fallbacks: wp.array(dtype=wp.int32),
):
    e = wp.tid()
    if mask[e] != 0:
        limited[e] = 0
        fallbacks[e] = 0


@wp.kernel
def reconcile_velocity(
    q: wp.array2d(dtype=wp.vec3),
    candidate: wp.array2d(dtype=wp.vec3),
    mass: wp.array2d(dtype=wp.float32),
    damping: wp.array(dtype=wp.float32),
    dt: wp.float32,
    velocity: wp.array2d(dtype=wp.vec3),
):
    e, i = wp.tid()
    correction = q[e, i] - candidate[e, i]
    if mass[e, i] > 0.0 and wp.length_sq(correction) > 0.0:
        velocity[e, i] = velocity[e, i] + correction * (damping[e] / dt)


@wp.kernel
def repair_volumes(
    q: wp.array2d(dtype=wp.vec3),
    inv_mass: wp.array2d(dtype=wp.float32),
    variant: wp.array(dtype=wp.int32),
    tets: wp.array2d(dtype=wp.vec4i),
    active: wp.array2d(dtype=wp.int32),
    rest: wp.array2d(dtype=wp.float32),
    fraction: wp.float32,
    pending: wp.array(dtype=wp.int32),
    delta: wp.array2d(dtype=wp.vec3),
    count: wp.array2d(dtype=wp.int32),
    next_pending: wp.array(dtype=wp.int32),
):
    e, t = wp.tid()
    if pending[e] == 0 or active[e, t] == 0:
        return
    v = variant[e]
    ids = tets[v, t]
    a, b, c, d = q[e, ids[0]], q[e, ids[1]], q[e, ids[2]], q[e, ids[3]]
    volume = wp.dot(wp.cross(b - a, c - a), d - a) / 6.0
    if not wp.isfinite(volume) or volume >= fraction * 2.0 * rest[v, t]:
        return
    wp.atomic_max(next_pending, e, 1)
    ga = wp.cross(b - c, d - c) / 6.0
    gb = wp.cross(c - a, d - a) / 6.0
    gc = wp.cross(a - b, d - b) / 6.0
    gd = wp.cross(b - a, c - a) / 6.0
    w = wp.vec4(
        inv_mass[e, ids[0]],
        inv_mass[e, ids[1]],
        inv_mass[e, ids[2]],
        inv_mass[e, ids[3]],
    )
    denom = (
        w[0] * wp.length_sq(ga)
        + w[1] * wp.length_sq(gb)
        + w[2] * wp.length_sq(gc)
        + w[3] * wp.length_sq(gd)
    )
    if denom <= 1.0e-30:
        return
    scale = (rest[v, t] - volume) / denom
    edge = wp.min(wp.min(wp.length(b - a), wp.length(c - a)), wp.length(d - a))
    edge = wp.min(
        edge, wp.min(wp.min(wp.length(c - b), wp.length(d - b)), wp.length(d - c))
    )
    maximum = wp.max(
        wp.max(w[0] * wp.length(ga), w[1] * wp.length(gb)),
        wp.max(w[2] * wp.length(gc), w[3] * wp.length(gd)),
    ) * wp.abs(scale)
    if maximum > 0.0:
        scale *= wp.min(1.0, 0.25 * edge / maximum)
    for j in range(4):
        g = ga
        if j == 1:
            g = gb
        elif j == 2:
            g = gc
        elif j == 3:
            g = gd
        if w[j] > 0.0:
            wp.atomic_add(delta, e, ids[j], g * (scale * w[j]))
            wp.atomic_add(count, e, ids[j], 1)


@wp.kernel
def apply_repair(
    delta: wp.array2d(dtype=wp.vec3),
    count: wp.array2d(dtype=wp.int32),
    q: wp.array2d(dtype=wp.vec3),
    touched: wp.array2d(dtype=wp.int32),
):
    e, i = wp.tid()
    n = count[e, i]
    if n > 0:
        change = delta[e, i] / wp.float32(n)
        q[e, i] = q[e, i] + change
        if wp.length_sq(change) > 0.0:
            touched[e, i] = 1
    delta[e, i] = wp.vec3(0.0)
    count[e, i] = 0
