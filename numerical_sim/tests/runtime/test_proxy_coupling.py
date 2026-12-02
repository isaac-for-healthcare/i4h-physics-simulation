# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""I4h physics as a ``SolverCoupledProxy`` participant beside MuJoCo-Warp. Needs MuJoCo-Warp and CUDA."""

import numpy as np
import pytest

pytest.importorskip("mujoco_warp")
newton = pytest.importorskip("newton")
pytest.importorskip("newton.solvers.experimental.coupled")
import warp as wp  # noqa: E402
from i4h_physics.config import sim_settings  # noqa: E402
from i4h_physics.coupling import CoupledSolver, Mounts  # noqa: E402
from i4h_physics.mount_storage import declare_mounts  # noqa: E402
from i4h_physics.newton_model import add_env_particles, complete_scene  # noqa: E402
from i4h_physics.proxy_coupling import ProxyCoupledSolver  # noqa: E402
from i4h_physics.sim import I4hSolver  # noqa: E402
from i4h_physics.stepper import Stepper  # noqa: E402
from test_coupling import ENV_XFORMS, by_type  # noqa: E402

DT = 1.0 / 60
KE = 1000.0


def held(coupling="two_way", mass=1.0):
    """``test_coupling.held_catheter`` with a holder of ``mass``: the catheter driver on a stiff vertical slide."""
    from i4h_endoluminal.rod_storage import declare_catheter_control
    from i4h_host.composition import build_systems as build
    from i4h_host.composition import load_scene as scene_of
    from i4h_physics.rod_storage import declare_rod_direct
    from test_catheter_mount import case as catheter_case

    cfg = catheter_case(gravity=(0.0, 0.0, -9.81), track=0.0)
    scene = scene_of(cfg)
    declare_rod_direct(scene, 'catheter', system_id='rod')
    declare_catheter_control(scene, 'rod', track_length=0.0, tip_edges=2)
    rest_frame = tuple(float(x) for x in scene.body('catheter').rod.frames[0, 0])
    declared = {'catheter': {'body': 'driver', 'offset': ((0.0, 0.0, 0.0), rest_frame)}}
    declare_mounts(scene, declared, two_way=coupling == 'two_way')
    b = newton.ModelBuilder()
    for e, (pos, quat) in enumerate(ENV_XFORMS):
        env = wp.transform(wp.vec3(*pos), wp.quat(*quat))
        b.begin_world()
        at = env * wp.transform((0.0, 0.0, 1.0), wp.quat_identity())
        holder = b.add_link(xform=at, mass=mass, label="driver")
        b.add_shape_sphere(holder, radius=0.01, cfg=newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False))
        j = b.add_joint_prismatic(-1, holder, parent_xform=at, axis=(0.0, 0.0, 1.0), target_ke=KE, target_kd=100.0,
                                  armature=0.0)
        b.add_articulation([j])
        add_env_particles(b, scene, e, xform=(np.float32(pos), np.float32(quat)))
        b.end_world()
    complete_scene(b, scene)
    model = b.finalize(device="cuda:0")
    state = model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    scene.allocate(model, state)
    systems = build(scene, cfg)
    ours = I4hSolver(model, scene, systems, state)
    Stepper(ours, **sim_settings(cfg)).prepare()
    rest = tuple(float(x) for x in by_type(systems, "CatheterControl").mount_pose.numpy()[0, 0, 3:])
    declared = {"catheter": {"body": "driver", "offset": ((0.0, 0.0, 0.0), rest)}}
    mounts = Mounts(model, scene, systems, declared, coupling == "two_way")
    return model, state, ours, mounts, declared


def proxy_coupled(coupling="two_way", mass=1.0, **kwargs):
    model, state, ours, mounts, declared = held(coupling, mass)
    solver = ProxyCoupledSolver(model, newton.solvers.SolverMuJoCo, ours, declared, **kwargs)
    solver.attach(mounts)
    return model, state, ours, solver


def run(solver, state, control, steps):
    for _ in range(steps):
        state.body_f.zero_()
        solver.step(state, state, control, None, DT)
    wp.synchronize()


def holder_z(state, mounts):
    return state.body_q.numpy()[mounts.groups[0].body.numpy()[:, 0], 2]


def feedback(solver):
    """The relaxed wrench Newton feeds back into the rigid solve, per world, on the holder."""
    forces = solver._proxy_mappings[0].coupling_forces.numpy()
    return forces[solver.proxy_bodies[:, 0]]


def test_one_staggered_pass_is_the_coupled_solver():
    model, state, ours, mounts, _ = held()
    reference = CoupledSolver(model, newton.solvers.SolverMuJoCo(model), ours, mounts)
    run(reference, state, ours.control, 60)
    expected_z, expected_f = holder_z(state, mounts), mounts.groups[0].force.numpy()[:, 0].copy()
    expected_root = mounts.groups[0].control.root.numpy().copy()

    _, state, ours, solver = proxy_coupled(iterations=1, mode="staggered", relaxation_mode="fixed")
    run(solver, state, ours.control, 60)
    np.testing.assert_allclose(holder_z(state, solver.mounts), expected_z, atol=1e-5)
    force = feedback(solver)[:, :3]  # world frame; CoupledSolver's buffer is in each world's component frame
    np.testing.assert_allclose(force[:, 2], expected_f[:, 2], rtol=1e-3)
    np.testing.assert_allclose(np.linalg.norm(force, axis=1), np.linalg.norm(expected_f, axis=1), rtol=1e-3)
    np.testing.assert_allclose(solver.mounts.groups[0].control.root.numpy(), expected_root, atol=1e-5)


@pytest.mark.parametrize("mode", ["lagged", "staggered"])
def test_iterated_coupling_hangs_the_rod_on_its_holder(mode):
    from test_catheter_mount import MASS, P

    _, state, ours, solver = proxy_coupled(iterations=2, mode=mode)
    run(solver, state, ours.control, 120)
    _, free_state, free_ours, free = proxy_coupled("one_way")
    run(free, free_state, free_ours.control, 120)
    weight = (P - 1) * MASS * 9.81
    np.testing.assert_allclose(feedback(solver)[:, :3], np.tile([0.0, 0.0, -weight], (2, 1)), rtol=0.02, atol=1e-3)
    np.testing.assert_allclose(holder_z(free_state, free.mounts) - holder_z(state, solver.mounts), weight / KE, rtol=0.1)
    root = solver.mounts.groups[0].control.root.numpy()[:, 0]
    np.testing.assert_allclose(root[:, 2], holder_z(state, solver.mounts), atol=1e-4)
    assert not feedback(free).any(), "one_way harvests no reaction"


def test_a_light_holder_settles_under_iterated_lagged_coupling():
    from test_catheter_mount import MASS, P

    _, state, ours, solver = proxy_coupled(mass=0.05, iterations=3, mode="lagged")
    z = []
    for _ in range(240):
        run(solver, state, ours.control, 1)
        z.append(holder_z(state, solver.mounts).copy())
    z = np.asarray(z)
    assert np.isfinite(z).all()
    weight = (P - 1) * MASS * 9.81
    np.testing.assert_allclose(feedback(solver)[:, :3], np.tile([0.0, 0.0, -weight], (2, 1)), rtol=0.05, atol=1e-3)
    assert np.ptp(z[-30:], axis=0).max() < 1e-4, "the holder comes to rest"


def test_reset_clears_the_selected_worlds_feedback():
    _, state, ours, solver = proxy_coupled(iterations=2)
    run(solver, state, ours.control, 30)
    before = feedback(solver).copy()
    assert np.abs(before[:, :3]).max() > 0.1
    solver.restore_episode(state, ours.control, wp.array([True, False, False], dtype=wp.bool, device=state.body_q.device))
    after = feedback(solver)
    assert not after[0].any()
    np.testing.assert_array_equal(after[1], before[1])


def test_proxy_coupling_captures_a_cuda_graph():
    _, state, ours, solver = proxy_coupled(iterations=2)
    run(solver, state, ours.control, 2)
    with wp.ScopedCapture(device=state.body_q.device) as capture:
        state.body_f.zero_()
        solver.step(state, state, ours.control, None, DT)
    for _ in range(60):
        wp.capture_launch(capture.graph)
    wp.synchronize()
    assert np.isfinite(state.body_q.numpy()).all()
    assert np.abs(feedback(solver)[:, :3]).max() > 0.1


def test_configuration_errors():
    model, state, ours, mounts, declared = held()
    with pytest.raises(ValueError, match="proxy coupling mode"):
        ProxyCoupledSolver(model, newton.solvers.SolverMuJoCo, ours, declared, mode="implicit")
    with pytest.raises(ValueError, match="relaxation mode"):
        ProxyCoupledSolver(model, newton.solvers.SolverMuJoCo, ours, declared, relaxation_mode="secant")
    with pytest.raises(ValueError, match="at least one mount"):
        ProxyCoupledSolver(model, newton.solvers.SolverMuJoCo, ours, {})
    solver = ProxyCoupledSolver(model, newton.solvers.SolverMuJoCo, ours, declared)
    with pytest.raises(RuntimeError, match="before attach"):
        solver.step(state, state, ours.control, None, DT)
    solver.attach(mounts)
    with pytest.raises(RuntimeError, match="in place"):
        solver.step(state, model.state(), ours.control, None, DT)
    with pytest.raises(ValueError, match="bound control"):
        solver.step(state, state, model.control(), None, DT)
