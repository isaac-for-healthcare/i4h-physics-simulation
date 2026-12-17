# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""I4h physics as a participant in Newton's ``SolverCoupledProxy`` (``newton.solvers.experimental.coupled``).

The rigid solver is the proxy source and owns every body, joint and shape. ``I4hProxyEntry`` is the destination: it
owns no Newton rows, sees each declared mount's host body as a proxy, and steps the bound ``I4hSolver`` in place on the
host's State. Newton runs the coupling: lagged feedback into the rigid solve, pose and velocity sync onto the proxies,
rewind, ``iterations`` re-solves per step, fixed or Aitken relaxation, and per-world reset of the feedback.

The i4h side of each pass, per mount:

1. ``mount_pose`` follows the proxy body. The controller owns the root: a routed catheter keeps its root/guide
   patient-fixed and uses mount poses only to report tracking errors. A mount is kinematic for i4h, so the proxy's mass and the ``body_f`` left by
   Newton's rewind are not read. In ``lagged`` mode the proxy holds the body's begin pose and end velocity, and the
   mount is integrated from them to the end of the step; ``staggered`` mode syncs the end pose directly.
2. ``I4hSolver`` steps the host State in place. Particles stay i4h-owned and never pass through Newton's entry copies.
3. The harvest is the deformable's force on the mount, ``f = -sum(impulse) / (sdt^2 * substeps)`` and its moment
   about the mount root, summed over every source that publishes them, in the world frame about the body's centre of
   mass. This is the constraint-multiplier wrench: Newton's default momentum harvest reads zero for a held root.

One ``staggered`` pass is ``CoupledSolver``. With ``iterations >= 2`` each step re-solves the rigid body against the
relaxed reaction instead of last step's, so the reaction no longer lags the holder by a step. Every iteration after
the first restores the i4h State and Control rows saved by the first, through ``Continuation``.

Newton's coupled solvers need Newton 1.8 or newer, and with it Warp 1.17 or newer. Isaac Lab hosts default to ``CoupledSolver``. Compatible hosts can explicitly select
``coupling_solver='proxy'``; their dependency pins are not changed automatically.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import warp as wp
from i4h_physics.coupling import CoupledSolver
from i4h_physics.mount_storage import configuration, find_body
from i4h_physics.observables import KINDS, check_identities, identities
from newton import StateFlags
from newton.solvers import SolverBase
from newton.solvers.experimental.coupled import CouplingInterface, SolverCoupledProxy

PROXY_MODES = ("lagged", "staggered")
RELAXATION_MODES = ("fixed", "aitken")
RIGID, OURS = "rigid", "i4h"


def mount_bodies(model, mounts) -> np.ndarray:
    """``(worlds, mounts)`` global body ids of the declared mounts, in declaration order."""
    entries, _ = configuration(mounts, True)
    if not entries:
        raise ValueError("proxy coupling needs at least one mount")
    return np.asarray([[find_body(model, entry[1], world) for entry in entries] for world in range(model.world_count)],
                      np.int32)


class I4hProxyEntry(SolverBase, CouplingInterface):
    """``SolverCoupledProxy`` destination entry over a bound, in-place ``I4hSolver``."""

    def __init__(self, view, ours, *, mode: str):
        super().__init__(view)
        if mode not in PROXY_MODES:
            raise ValueError(f"proxy mode must be one of {PROXY_MODES}, got {mode!r}")
        self.ours, self.mode = ours, mode
        self.mounts = self._snapshot = None
        self._restarts = self._restore = False

    def attach(self, mounts, body_local) -> None:
        """Bind the declared mounts; ``body_local`` maps each group's ``(envs, count)`` body ids to this view's rows."""
        self.mounts, self._body_local = mounts, body_local
        if self._restarts:
            if self.ours.continuation is None:
                raise RuntimeError("proxy coupling iterations need a bound Control to restore between passes")
            model = self.ours.model
            self._snapshot = model.state(), model.control()

    def coupling_notify_iteration_restarts(self, enabled: bool) -> None:
        self._restarts = bool(enabled)

    def coupling_notify_input_state_update(self, state, flags, *, iteration_restart=False, dt=0.0) -> None:
        if iteration_restart:
            self._restore = True

    def coupling_eval_gravity_acceleration(self, out_body_acceleration, out_particle_acceleration) -> None:
        """Proxies only follow the host body, whose own solve already applied gravity."""
        for out in (out_body_acceleration, out_particle_acceleration):
            if out is not None:
                out.zero_()

    def coupling_harvest_proxy_wrenches(self, body_local_to_proxy_global, out_body_f, *, body_qd_before, state,
                                        state_out, contacts, dt) -> None:
        del body_qd_before, state, contacts
        if body_local_to_proxy_global.shape[0] == 0:
            return
        model = self.model
        wp.launch(clear_proxy_forces, dim=body_local_to_proxy_global.shape[0], inputs=[body_local_to_proxy_global],
                  outputs=[out_body_f], device=model.device)
        if not self.mounts.two_way:
            return
        per_mass_dx = 1.0 / ((dt / float(self.ours.substeps)) ** 2 * float(self.ours.substeps))
        for g, local in zip(self.mounts.groups, self._body_local):
            for source in g.sources:
                if not source.enabled:
                    continue
                wp.launch(harvest_mount_reactions, dim=(g.envs, g.count),
                          inputs=[source.impulse, source.moment, g.body, local, g.target, self.mounts.env_xform,
                                  g.control.root, state_out.body_q, model.body_com, per_mass_dx, body_local_to_proxy_global, g.feedback_enabled],
                          # Limit this harvest to the current world mapping.
                          # Other mounts are handled by their own proxy hook.
                          outputs=[out_body_f], device=model.device)

    def step(self, state_in, state_out, control, contacts, dt: float, observables=None) -> None:
        if self.mounts is None:
            raise RuntimeError("I4hProxyEntry.step before attach(); bind the i4h runtime first")
        ours = self.ours
        if self._snapshot is not None:
            ours.continuation.copy(*self._snapshot, None, not self._restore)
        self._restore = False
        self.mounts.check(state=ours.state)
        integrate = 1 if self.mode == "lagged" else 0
        for g, local in zip(self.mounts.groups, self._body_local):
            wp.launch(follow_proxies, dim=(g.envs, g.count),
                      inputs=[state_in.body_q, state_in.body_qd, self.model.body_com, local, g.offset, g.target,
                              self.mounts.env_xform, integrate, float(dt)],
                      outputs=[state_out.body_q, state_out.body_qd, g.control.mount_pose], device=self.model.device)
        ours.step(ours.state, ours.state, ours.control, None, dt, observables=observables, commit=False)

    def reset(self, state, world_mask=None, flags=None) -> None:
        """Proxies are copies of host bodies; i4h resets through the host's own solver calls."""
        self._restore = False


class ProxyCoupledSolver(SolverCoupledProxy):
    """Newton's ``SolverCoupledProxy`` with the i4h runtime surface hosts call on a coupled solver."""

    ObservableKind = CoupledSolver.ObservableKind
    SUPPORTED_OBSERVABLES = CoupledSolver.SUPPORTED_OBSERVABLES

    @dataclass(eq=False)
    class Observables(CoupledSolver.Observables):
        entry_observables: dict = field(default_factory=dict, init=False, repr=False)

        def select(self, kinds):
            selected = super().select(kinds)
            selected.entry_observables = {RIGID: selected.rigid, OURS: selected.ours}
            return selected

    @property
    def supported_observables(self):
        return (self.SUPPORTED_OBSERVABLES & self.rigid.supported_observables) | self.ours.supported_observables

    def observables(self, kinds, *, contacts=None, requires_grad=None):
        result = SolverBase.observables(self, kinds, contacts=contacts, requires_grad=requires_grad)
        result.rigid = self.rigid.observables(result.kinds - KINDS, contacts=contacts, requires_grad=requires_grad)
        result.ours = self.ours.observables(result.kinds & KINDS, requires_grad=requires_grad)
        for kind in result.kinds & KINDS:
            setattr(result, kind, getattr(result.ours, kind))
        result.row_keys = result.ours.row_keys
        result.entry_observables = {RIGID: result.rigid, OURS: result.ours}
        result.identities = identities(result)
        return result

    def __init__(self, model, rigid_factory, ours, mounts: dict, *, iterations: int = 2, mode: str = "lagged",
                 relaxation: float = 1.0, relaxation_mode: str = "aitken", relaxation_min: float = 0.1,
                 relaxation_max: float = 1.0, mass_scale: float = 1.0):
        if relaxation_mode not in RELAXATION_MODES:
            raise ValueError(f"relaxation mode must be one of {RELAXATION_MODES}, got {relaxation_mode!r}")
        # Per-world offsets are included by ProxyFeedback from the bound model.
        mount_labels = [entry[:2] for entry in configuration(mounts, True)[0]]
        self._portable_configuration = dict(mounts=mount_labels, mode=mode,
            iterations=int(iterations), relaxation=float(relaxation), relaxation_mode=relaxation_mode,
            relaxation_min=float(relaxation_min), relaxation_max=float(relaxation_max), mass_scale=float(mass_scale))
        self.ours, self.mounts = ours, None
        self.proxy_bodies = mount_bodies(model, mounts)
        bodies = sorted({int(b) for b in self.proxy_bodies.ravel()})
        # Newton reduces Aitken residuals over a mapping. A separate mapping
        # per world prevents one environment changing another's relaxation.
        sets = [sorted(set(map(int, row))) for row in self.proxy_bodies] if relaxation_mode == "aitken" else [bodies]
        proxies = [SolverCoupledProxy.Proxy(source=RIGID, destination=OURS, bodies=ids, mass_scale=mass_scale, mode=mode,
                                         proxy_relaxation=relaxation, proxy_relaxation_mode=relaxation_mode,
                                         proxy_relaxation_min=relaxation_min, proxy_relaxation_max=relaxation_max) for ids in sets]
        entries = [
            SolverCoupledProxy.Entry(name=RIGID, solver=rigid_factory, bodies=list(range(model.body_count)),
                                     joints=list(range(model.joint_count)), shapes=list(range(model.shape_count))),
            SolverCoupledProxy.Entry(name=OURS, solver=lambda view: I4hProxyEntry(view, ours, mode=mode)),
        ]
        super().__init__(model, entries, SolverCoupledProxy.Config(proxies=proxies, iterations=int(iterations)))

    @property
    def entry(self) -> I4hProxyEntry:
        return self._entries[OURS].solver

    @property
    def rigid(self):
        return self._entries[RIGID].solver

    def attach(self, mounts) -> None:
        """Bind the runtime's ``Mounts`` (``coupling.Mounts``): their bodies must be the proxied ones."""
        global_to_local = self._entries[OURS].body_global_to_local.numpy()
        locals_ = []
        for g in mounts.groups:
            bodies = g.body.numpy()
            local = global_to_local[bodies]
            if (local < 0).any():
                raise ValueError("a mount body is not a proxy of this coupled solver; reconstruct it with these mounts")
            locals_.append(wp.array(local.astype(np.int32), dtype=wp.int32, device=self.model.device))
        self.mounts = mounts
        self.entry.attach(mounts, locals_)
        mounts.bind_feedback_reset(self.clear_pending_feedback)
        from i4h_physics.proxy_feedback import ProxyFeedback
        self.ours.continuation.proxy_feedback = ProxyFeedback(self, dict(self._portable_configuration, two_way=mounts.two_way), self._proxy_mappings)
        self._feedback_scratch = [(p.coupling_forces, wp.empty_like(p.coupling_forces)) for p in self._proxy_mappings]

    def step(self, state_in, state_out, control, contacts, dt: float, *, observables=None) -> None:
        if state_out is not state_in:
            raise RuntimeError("ProxyCoupledSolver steps one host state in place (NewtonManager._use_single_state)")
        if control is not self.ours.control:
            raise ValueError("ProxyCoupledSolver: only the bound control is supported")
        if observables is not None:
            check_identities(observables.identities)
        super().step(state_in, state_out, control, contacts, dt, observables=observables)
        self.ours.step_commit()
        # Preserve the existing per-mount diagnostic products. These are the
        # raw frame-averaged reactions; relaxed applied feedback lives in Newton.
        for group in self.mounts.groups:
            group.force.zero_()
            group.torque.zero_()
        self.mounts.fill(self.ours.substeps, dt)
        if observables is not None and observables.contact_f is not None:
            wp.copy(observables.contact_f, observables.rigid.contact_f)

    def get_max_contact_count(self):
        return self.rigid.get_max_contact_count()

    def update_contacts(self, contacts, state=None):
        return self.rigid.update_contacts(contacts, self._entries[RIGID].state_1 if state is None else state)

    def feedback_state(self):
        """Persistent next-step feedback, indexed by parent-model body rows.

        Other proxy buffers are scratch or Aitken history reset at every step.
        Raw same-allocation snapshots may use these arrays. Portable feedback is
        owned by Physics continuation and remapped through mount identities.
        """
        return {f"proxy_feedback_{i}": p.coupling_forces for i, p in enumerate(self._proxy_mappings)}

    def reset(self, state, world_mask=None, flags=None) -> None:
        # Cache resets are not episode restores. Newton's generic reset clears
        # proxy feedback, whereas the i4h host contract preserves pending loads.
        for array, saved in getattr(self, "_feedback_scratch", ()):
            wp.copy(saved, array)
        particle = int(StateFlags.PARTICLE_Q | StateFlags.PARTICLE_QD | StateFlags.PARTICLE_F)
        selected = int(StateFlags.ALL) if flags is None else int(flags)
        super().reset(state, world_mask=world_mask, flags=selected & ~particle)
        self.ours.reset(state, world_mask=world_mask, flags=selected & particle)
        for array, saved in getattr(self, "_feedback_scratch", ()):
            wp.copy(array, saved)

    def save_i4h(self, dst_state, dst_control, mask=None) -> None:
        self.ours.save_i4h(dst_state, dst_control, mask)

    def restore_i4h(self, src_state, src_control, mask=None) -> None:
        self.ours.restore_i4h(src_state, src_control, mask)

    def restore_episode(self, state, control, world_mask=None) -> None:
        """Restore i4h's selected worlds and clear their lagged feedback."""
        if self.mounts is not None:
            self.mounts.check(state, self.model, control)
        self.ours.restore_episode(state, control, world_mask)
        super().reset(state, world_mask=world_mask, flags=0)
        self.mounts.reset(self.ours.all_worlds if world_mask is None else world_mask)

    def clear_selected_feedback(self, world_mask):
        super().reset(self.ours.state, world_mask=world_mask, flags=0)

    def clear_pending_feedback(self):
        for mapping in self._proxy_mappings:
            mapping.coupling_forces.zero_()


@wp.kernel
def follow_proxies(
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_com: wp.array(dtype=wp.vec3),
    body: wp.array2d(dtype=wp.int32),
    offset: wp.array2d(dtype=wp.transform),
    target: wp.array(dtype=wp.int32),
    env_xform: wp.array(dtype=wp.transform),
    integrate: wp.int32,
    dt: wp.float32,
    out_q: wp.array(dtype=wp.transform),
    out_qd: wp.array(dtype=wp.spatial_vector),
    mount_pose: wp.array2d(dtype=wp.transform),
):
    env, m = wp.tid()
    b = body[env, m]
    begin, qd = body_q[b], body_qd[b]
    q = begin
    if integrate != 0:
        v, w = wp.spatial_top(qd), wp.spatial_bottom(qd)
        r0 = wp.transform_get_rotation(begin)
        com = wp.transform_point(begin, body_com[b]) + v * dt
        r1 = wp.normalize(r0 + wp.quat(w[0], w[1], w[2], 0.0) * r0 * (0.5 * dt))
        q = wp.transform(com - wp.quat_rotate(r1, body_com[b]), r1)
    out_q[b] = q
    out_qd[b] = qd
    mount_pose[env, target[m]] = wp.transform_inverse(env_xform[env]) * (q * offset[env, m])


@wp.kernel
def clear_proxy_forces(local_to_global: wp.array(dtype=int), forces: wp.array(dtype=wp.spatial_vector)):
    g = local_to_global[wp.tid()]
    if g >= 0:
        forces[g] = wp.spatial_vector()


@wp.kernel
def harvest_mount_reactions(
    impulse: wp.array2d(dtype=wp.vec3),
    moment: wp.array2d(dtype=wp.vec3),
    body: wp.array2d(dtype=wp.int32),
    local: wp.array2d(dtype=wp.int32),
    target: wp.array(dtype=wp.int32),
    env_xform: wp.array(dtype=wp.transform),
    root: wp.array2d(dtype=wp.vec3),
    body_q: wp.array(dtype=wp.transform),
    body_com: wp.array(dtype=wp.vec3),
    per_mass_dx: wp.float32,
    local_to_global: wp.array(dtype=wp.int32),
    enabled: wp.array2d(dtype=wp.int32),
    forces: wp.array(dtype=wp.spatial_vector),
):
    env, m = wp.tid()
    if enabled[env, m] == 0:
        return
    k, b = target[m], local[env, m]
    if local_to_global[b] < 0:
        return
    xf = env_xform[env]
    f = wp.transform_vector(xf, -impulse[env, k] * per_mass_dx)  # the deformable pushes back on the mount
    tau = wp.transform_vector(xf, -moment[env, k] * per_mass_dx) + wp.cross(
        wp.transform_point(xf, root[env, k]) - wp.transform_point(body_q[b], body_com[b]), f)
    wp.atomic_add(forces, body[env, m], wp.spatial_vector(f, tau))  # two mounts may share a body
