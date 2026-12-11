# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent completed-frame geometry probes; never modify simulation state."""

import numpy as np
import warp as wp
from i4h_physics.systems.contact.rod_containment import RodContainment


@wp.kernel
def static_residual(q: wp.array2d(dtype=wp.vec3), flags: wp.array2d(dtype=int),
                    radius: wp.array2d(dtype=float), mesh: wp.uint64, sign: wp.array(dtype=float),
                    search: float, depth: wp.array(dtype=float)):
    env, node = wp.tid()
    if (flags[env, node] & 1) != 0:
        hit = wp.mesh_query_point_sign_normal(mesh, q[env, node], search)
        if hit.result:
            nearest = wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v)
            gap = wp.length(q[env, node] - nearest) * hit.sign * sign[env] + radius[env, node]
            wp.atomic_max(depth, env, gap)


def clearance(sim):
    """Float64 exhaustive nearest-segment check, including the reference's open ends."""
    scene = sim.scene
    sliding = next(s for s in sim.systems if s.id == 'sliding')
    wire, catheter = sliding.body, sliding.catheter
    p = scene.field('q', wire).numpy().astype(np.float64)
    q = scene.field('q', catheter).numpy().astype(np.float64)
    edge = np.diff(q, axis=1)[:, None]
    start = q[:, None, :-1]
    length2 = np.sum(edge * edge, axis=-1)
    raw_t = np.sum((p[:, :, None] - start) * edge, axis=-1) / np.maximum(length2, 1e-30)
    nearest = start + np.clip(raw_t, 0, 1)[..., None] * edge
    distances = np.linalg.norm(p[:, :, None] - nearest, axis=-1)
    cf = scene.field('flags', catheter).numpy()
    segments = (length2 > 1e-16) & (((cf[:, :-1] & cf[:, 1:])[:, None] & 1) != 0)
    distances = np.where(segments, distances, np.inf)
    index = distances.argmin(axis=-1)
    distance = np.take_along_axis(distances, index[..., None], axis=-1)[..., 0]
    along = np.take_along_axis(raw_t, index[..., None], axis=-1)[..., 0]
    overlap = ~(((index == 0) & (along < 0)) | ((index == catheter.count - 2) & (along > 1)))
    active = (scene.field('flags', wire).numpy() & 1) != 0
    valid = overlap & active
    budget = sliding.inner_radius.numpy()[:, None] - scene.field('radius', wire).numpy()
    assert np.isfinite(p).all() and np.isfinite(q).all()
    assert valid.any(), 'empty overlap cannot qualify containment'
    excess = np.where(valid, distance - budget, -np.inf)
    worst = np.unravel_index(excess.argmax(), excess.shape)
    return float(distance[valid].max()), float(excess[worst]), tuple(int(i) for i in worst)


def sampled_gaps(points, curves, radii):
    """Exactly the exhaustive dense-sample minimum, with conservative AABB pruning."""
    lo, hi = curves.min(axis=1), curves.max(axis=1)
    rmax = radii.max(axis=1)
    slots = [0, curves.shape[1] // 2, curves.shape[1] - 1]
    coarse, coarse_radius = curves[:, slots].reshape(-1, 3), radii[:, slots].reshape(-1)
    result = []
    for point in points:
        upper = float((np.linalg.norm(point - coarse, axis=-1) - coarse_radius).min())
        delta = np.maximum(np.maximum(lo - point, point - hi), 0.)
        lower = np.linalg.norm(delta, axis=-1) - rmax
        take = lower <= upper + 1e-12
        result.append(float((np.linalg.norm(point - curves[take], axis=-1) - radii[take]).min()))
    return np.asarray(result)


class VesselResidual:
    """Static mesh query or exhaustive dense cardinal-spline tube query at final positions.

    The latter is a conservative sampled upper bound on the minimum spline gap,
    independent of the production cache, selected edge and Newton projection.
    Open roots and the authored activation shell retain their existing remit.
    """

    def __init__(self, sim, contact):
        self.sim, self.contact = sim, contact
        if isinstance(contact, RodContainment):
            self.depth = wp.zeros(sim.scene.envs, dtype=float, device=sim.scene.device)
        else:
            self.controls = contact.controls.numpy()[0]  # this case loads a single anatomy variant
            self.neighbors = contact.neighbors.numpy()[0]
            self.root, self.root_neighbor = contact.roots.numpy()[0]
            self.u = np.linspace(0, 1, 65)

    def measure(self):
        s, scene = self.contact, self.sim.scene
        if isinstance(s, RodContainment):
            self.depth.zero_()
            wp.launch(static_residual, dim=(scene.envs, s.body.count),
                      inputs=[scene.field('q', s.body), scene.field('flags', s.body), scene.field('radius', s.body),
                              s.wp_mesh.id, s.sign, s.search], outputs=[self.depth], device=scene.device)
            return self.depth.numpy()
        tree = s.q_tree.numpy().astype(np.float64)
        radii = s.radius_tree.numpy().astype(np.float64)
        q = s.q_cath.numpy().astype(np.float64)
        radius = s.radius_cath.numpy().astype(np.float64)
        flags = s.flags_cath.numpy()
        # Three interior samples per rod edge, as specified by the containment contract.
        sample_t = np.arange(4) / 4
        points = np.concatenate([(q[:, :-1, None] * (1 - sample_t[None, None, :, None])
                                 + q[:, 1:, None] * sample_t[None, None, :, None]).reshape(scene.envs, -1, 3), q[:, -1:]], axis=1)
        sample_radius = np.concatenate([(radius[:, :-1, None] * (1 - sample_t)
                                       + radius[:, 1:, None] * sample_t).reshape(scene.envs, -1), radius[:, -1:]], axis=1)
        active = np.concatenate([np.repeat(((flags[:, :-1] & flags[:, 1:]) & 1) != 0, 4, axis=1),
                                 (flags[:, -1:] & 1) != 0], axis=1)
        if self.root >= 0:
            inward = tree[:, self.root_neighbor] - tree[:, self.root]
            active &= np.sum((points - tree[:, self.root, None]) * inward[:, None], axis=-1) >= 0
        if not active.any():
            return np.zeros(scene.envs)
        p0, p1, p2, p3 = (tree[:, self.controls[:, i]].copy() for i in range(4))
        p0[:, self.neighbors[:, 0] < 0] = (2 * p1 - p2)[:, self.neighbors[:, 0] < 0]
        p3[:, self.neighbors[:, 1] < 0] = (2 * p2 - p1)[:, self.neighbors[:, 1] < 0]
        u = self.u[None, None, :, None]
        curves = (p1[:, :, None] * (2*u**3 - 3*u**2 + 1)
                  + (p2-p0)[:, :, None] * (s.tangent_scale * (u**3 - 2*u**2 + u))
                  + p2[:, :, None] * (-2*u**3 + 3*u**2)
                  + (p3-p1)[:, :, None] * (s.tangent_scale * (u**3-u**2))).reshape(scene.envs, -1, 3)
        tube_radius = (radii[:, self.controls[:, 1], None] * (1-self.u)
                       + radii[:, self.controls[:, 2], None] * self.u).reshape(scene.envs, -1)
        result = np.zeros(scene.envs)
        # Exact pruning of this dense sampled query: a few sampled points give
        # an upper bound, and each complete curve's AABB gives a lower bound.
        curves = curves.reshape(scene.envs, -1, len(self.u), 3)
        tube_radius = tube_radius.reshape(scene.envs, -1, len(self.u))
        max_distance = s.max_distance.numpy()
        for env in range(scene.envs):
            selected = points[env, active[env]]
            selected_radius = sample_radius[env, active[env]]
            gap = sampled_gaps(selected, curves[env], tube_radius[env]) + selected_radius
            gap = gap[gap <= max_distance[env]]
            result[env] = max(0., float(gap.max(initial=0)))
        return result


def edge_strain(sim):
    worst = 0.
    for name in ('catheter', 'guidewire'):
        b = sim.scene.body(name)
        lengths = np.linalg.norm(np.diff(sim.scene.field('q', b).numpy(), axis=1), axis=-1)
        worst = max(worst, float(np.max(np.abs(lengths / b.rod.rest_len[0] - 1))))
    return worst
