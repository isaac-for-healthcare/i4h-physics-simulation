# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Swap only the elastic solve in the two scaling cases. Targets Newton 8cb799e."""

from __future__ import annotations

import copy

import newton
import numpy as np
import warp as wp
from newton._src.solvers.rod_kernels import measure_rod_bend_twist_z


def _tet_model(scene):
    """Build and color one mesh, then batch its arrays without millions of Python objects."""
    body = scene.body("tissue")
    mesh = body.tet
    n, worlds, dev = body.count, scene.envs, scene.device
    tets = mesh.tets[0]
    if n * worlds != scene.particle_count or list(body.parts) != ["liver", "fat", "gallbladder"]:
        raise ValueError("Expected the uncut chole_tissue benchmark")
    builder = newton.ModelBuilder()
    builder.add_particles(
        scene.q.numpy()[:n].tolist(), [(0.0, 0.0, 0.0)] * n, scene.model.particle_mass.numpy()[:n].tolist()
    )
    # Use the SOFA replica's elastic moduli and Poisson ratio, with Newton's material law.
    nu = 0.45
    for tet, part in zip(tets.tolist(), mesh.part.reshape(-1), strict=True):
        young = (2.0e5, 2.0e4, 1.6e5)[part]
        builder.add_tetrahedron(*tet, k_mu=young / (2 * (1 + nu)), k_lambda=young * nu / ((1 + nu) * (1 - 2 * nu)))
    builder.color()
    one = builder.finalize(device=dev)
    if one.tet_count != len(tets) or not np.array_equal(one.tet_indices.numpy(), tets):
        raise ValueError("VBD topology differs from the source mesh")
    model = copy.copy(scene.model)
    model.tet_count = len(tets) * worlds
    offsets = np.arange(worlds, dtype=np.int32)[:, None] * n
    model.particle_color_groups = [
        wp.array((ids.numpy() + offsets).ravel(), device=dev) for ids in one.particle_color_groups
    ]
    model.particle_colors = wp.array(np.tile(one.particle_colors.numpy(), worlds), device=dev)
    model.tet_indices = wp.array((tets + offsets[:, :, None]).reshape(-1, 4), dtype=wp.int32, device=dev)
    for name in ("tet_poses", "tet_materials"):
        src = getattr(one, name)
        setattr(model, name, wp.array(np.concatenate([src.numpy()] * worlds), dtype=src.dtype, device=dev))
    # Each adjacency entry is a pair (tet index, corner). Shift only the index.
    adj = one.soft_mesh_adjacency_device
    records = adj.v_adj_tets.numpy().reshape(-1, 2)
    batch = np.tile(records, (worlds, 1, 1))
    batch[:, :, 0] += np.arange(worlds, dtype=np.int32)[:, None] * len(tets)
    adj.v_adj_tets = wp.array(batch.ravel(), device=dev)
    starts = adj.v_adj_tets_offsets.numpy()[:-1] + np.arange(worlds, dtype=np.int32)[:, None] * records.size
    adj.v_adj_tets_offsets = wp.array(np.append(starts, batch.size), dtype=wp.int32, device=dev)
    empty = wp.zeros(worlds * n + 1, dtype=wp.int32, device=dev)
    adj.v_adj_edges_offsets = adj.v_adj_tris_offsets = adj.v_adj_springs_offsets = empty
    model.soft_mesh_adjacency_device = adj
    return model


class Tissue:
    def __init__(self, sim):
        model = _tet_model(sim.scene)
        self.solver = newton.solvers.SolverVBD(model, iterations=sim.iterations, particle_enable_self_contact=False)
        self.solver.particle_q_prev = sim.scene.q_prev
        self.rest = sim.scene.q.numpy()[: model.particle_count // sim.scene.envs].copy()

    def iteration(self, scene, dt, k, iterations):
        solver = self.solver
        if k == 0:
            # Particles already predicted the inertial target with gravity and damping.
            wp.copy(solver.inertia, scene.q)
        # Newton applies cumulative displacements from the collision-detection pose.
        # Rebase here to retain the contacts and attachments applied between sweeps.
        wp.copy(solver.pos_prev_collision_detection, scene.q)
        solver.particle_displacements.zero_()
        solver._solve_particle_iteration(scene.state, scene.state, None, dt)

    def diagnostics(self, q):
        displacement = np.linalg.norm(q.reshape(-1, len(self.rest), 3) - self.rest, axis=2)
        return {"mean_displacement": float(displacement.mean()), "colors": len(self.solver.model.particle_color_groups)}


def install(sim):
    """Install before graph capture so the timed step includes all coupling work."""
    if sim.substeps != 8:
        raise ValueError("Expected eight substeps per frame")
    for system in sim.systems:
        if type(system).__name__ == "Tet":
            if sim.iterations != 8 or system.model != "pbd" or system.iterations != 1:
                raise ValueError("Expected the default chole_tissue schedule")
            backend = Tissue(sim)
        elif type(system).__name__ == "RodDirect":
            backend = Catheter(sim, system)
        else:
            continue
        # Keep the original system's storage, prediction, control and finalization hooks.
        # Only this Stepper instance changes. No shared solver or package code is patched.
        system.iteration = backend.iteration
        return backend
    raise ValueError("Expected chole_tissue or aorta_static")


@wp.kernel
def _to_bodies(
    n: int,
    dt: float,
    previous: wp.array[wp.vec3],
    predicted: wp.array[wp.vec3],
    frames: wp.array[wp.quat],
    omega: wp.array[wp.vec3],
    offset: wp.array2d[wp.vec3],
    pose: wp.array[wp.transform],
    velocity: wp.array[wp.spatial_vector],
    rest_bend: wp.array[wp.vec3],
    rest_twist: wp.array[float],
):
    i = wp.tid()
    node = i % n
    pose[i] = wp.transform(previous[i], frames[i])
    velocity[i] = wp.spatial_vector((predicted[i] - previous[i]) / dt, omega[i])
    if node == 0:
        # The controller has already prescribed the kinematic root at this substep.
        pose[i] = wp.transform(predicted[i], frames[i])
        velocity[i] = wp.spatial_vector()
    else:
        # Joint 0 in each world is free. The other joints correspond to edges 0..n-2.
        # i4h targets the vector part of the relative quaternion on a straight rod.
        v = offset[i // n, node - 1]
        relative = wp.quat(v[0], v[1], v[2], wp.sqrt(1.0 - wp.dot(v, v)))
        rest = measure_rod_bend_twist_z(wp.quat_identity(), relative)
        rest_bend[i] = rest.kb_world
        rest_twist[i] = rest.twist


@wp.kernel
def _from_bodies(
    pose: wp.array[wp.transform],
    q: wp.array[wp.vec3],
    predicted_frames: wp.array[wp.quat],
):
    i = wp.tid()
    q[i] = wp.transform_get_translation(pose[i])
    predicted_frames[i] = wp.transform_get_rotation(pose[i])


class Catheter:
    """One Newton body per i4h node, with the same midpoint anchors and kinematic root."""

    def __init__(self, sim, rod):
        if sim.iterations != 1 or rod.P != 192 or rod.inertia != "unit" or rod.regional:
            raise ValueError("Expected the default aorta_static rod")
        self.rod = rod
        template = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        xyz = sim.scene.q.numpy()[: rod.P]
        frames = rod.frame.numpy()[: rod.P]
        length = float(rod.rest_len.numpy()[0, 0])
        self.length = length
        # Relate the small-angle energies. i4h uses sin(angle/2) as its rotation error.
        bend = float((rod.young.numpy() * rod.bend.numpy())[0]) * length / 4
        twist = float((rod.torsion.numpy() * rod.twist.numpy())[0]) * length / 4
        # Finite penalty for i4h's near-rigid stretch and shear constraints.
        anchor = wp.vec3(0.0, 0.0, length / 2)
        joints = []
        for i in range(rod.P):
            template.add_link(
                xform=wp.transform(wp.vec3(*xyz[i]), wp.quat(*frames[i])),
                inertia=wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
                mass=1.0,
                is_kinematic=i == 0,
            )
            if i == 0:
                joints.append(template.add_joint_free(child=i))
            else:
                joints.append(
                    template.add_joint_rod(
                        parent=i - 1,
                        child=i,
                        parent_xform=wp.transform(anchor, wp.quat_identity()),
                        child_xform=wp.transform(-anchor, wp.quat_identity()),
                        stretch_stiffness=1.0e9,
                        shear_stiffness=1.0e9,
                        bend_stiffness=bend,
                        twist_stiffness=twist,
                    )
                )
        template.add_articulation(joints)
        template.color()
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.replicate(template, copy_count=sim.scene.envs)
        model = builder.finalize(device=sim.scene.device)
        if model.body_count != sim.scene.particle_count or model.joint_count != model.body_count:
            raise ValueError("Unexpected rod topology")
        self.solver = newton.solvers.SolverVBD(model, iterations=1)
        self.start, self.end = model.state(), model.state()
        self.control = model.control()

    def iteration(self, scene, dt, k, iterations):
        rod, solver = self.rod, self.solver
        wp.launch(
            _to_bodies,
            dim=scene.particle_count,
            device=scene.device,
            inputs=[rod.P, dt, scene.q_prev, scene.q, rod.frame, rod.omega, rod.bend_offset],
            outputs=[
                self.start.body_q,
                self.start.body_qd,
                solver.joint_rod_rest_kb_local,
                solver.joint_rod_rest_twist,
            ],
        )
        solver.step(self.start, self.end, self.control, None, dt)
        wp.launch(
            _from_bodies,
            dim=scene.particle_count,
            device=scene.device,
            inputs=[self.end.body_q],
            outputs=[scene.q, rod.frame_pred],
        )

    def diagnostics(self, q):
        q = q.reshape(-1, self.rod.P, 3)
        strain = np.abs(np.linalg.norm(np.diff(q, axis=1), axis=2) / self.length - 1)
        return {
            "max_abs_segment_strain": float(strain.max()),
            "mean_abs_segment_strain": float(strain.mean()),
            "last_root": q[-1, 0].tolist(),
            "last_tip": q[-1, -1].tolist(),
        }
