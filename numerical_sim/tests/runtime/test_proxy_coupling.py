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


def held(coupling="two_way", mass=1.0, routed=False, placements=None):
    """``test_coupling.held_catheter`` with a holder of ``mass``: the catheter driver on a stiff vertical slide."""
    from i4h_endoluminal.rod_storage import declare_catheter_control
    from i4h_host.composition import build_systems as build
    from i4h_host.composition import load_scene as scene_of
    from i4h_physics.rod_storage import declare_rod_direct
    from test_catheter_mount import case as catheter_case

    cfg = catheter_case(gravity=(0.0, 0.0, -9.81), track=0.0)
    route = [[0,0,1],[.02,0,1],[.02,.04,1]] if routed else None
    cfg["systems"][-1].update(track_path=route)
    cfg["sim"]["envs"] = len(ENV_XFORMS)
    if placements is not None:
        asset = cfg["assets"]["catheter"]
        asset["variants"] = [dict(start=[x, 0., 1.], rest_lengths=[length]*(asset["count"]-1))
                             for x, length in placements]
    scene = scene_of(cfg)
    declare_rod_direct(scene, 'catheter', system_id='rod')
    declare_catheter_control(scene, 'rod', track_length=0.0, tip_edges=2, track_path=route)
    rest_frame = tuple(float(x) for x in scene.body('catheter').rod.frames[0, 0])
    declared = {'catheter': {'body': 'driver', 'offset': ((0.0, 0.0, 0.0), rest_frame)}}
    if placements is not None:
        offsets = [((x, 0., 0.), rest_frame) for x, _ in placements]
        declared["catheter"]["offset"] = offsets[0] if len(offsets) == 1 else {"per_env": offsets}
    declare_mounts(scene, declared, two_way=coupling == 'two_way')
    b = newton.ModelBuilder()
    from i4h_host.composition import maps
    from i4h_physics.observables import add_world_layout, declare_layout
    _, _, constructors = maps(cfg)
    output_layout = declare_layout(b, scene, cfg["systems"], constructors)
    for e, (pos, quat) in enumerate(ENV_XFORMS):
        env = wp.transform(wp.vec3(*pos), wp.quat(*quat))
        b.begin_world()
        add_world_layout(b, output_layout, e)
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
    mounts = Mounts(model, scene, systems, declared, coupling == "two_way")
    return model, state, ours, mounts, declared


def proxy_coupled(coupling="two_way", mass=1.0, routed=False, placements=None, **kwargs):
    model, state, ours, mounts, declared = held(coupling, mass, routed, placements)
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
    forces = sum(p.coupling_forces.numpy() for p in solver._proxy_mappings)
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
    assert not solver.mounts.groups[0].force.numpy()[0].any()
    assert not solver.mounts.groups[0].torque.numpy()[0].any()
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


@pytest.mark.parametrize("mode", ["lagged", "staggered"])
@pytest.mark.parametrize("captured", [False, True])
def test_routed_proxy_keeps_patient_root_and_substep_slew(mode, captured):
    model, state, ours, solver = proxy_coupled(routed=True, iterations=3, mode=mode)
    cc = by_type(ours.systems, "CatheterControl")
    run(solver, state, ours.control, 2)
    cc.actions.assign(np.float32([[2, 10, 0]] * 2))
    output = solver.observables((solver.ObservableKind.I4H_WRENCH,))
    if captured:
        with wp.ScopedCapture(device=model.device) as capture:
            state.body_f.zero_()
            solver.step(state, state, ours.control, None, DT, observables=output)
        def step():
            wp.capture_launch(capture.graph)
    else:
        def step():
            state.body_f.zero_()
            solver.step(state, state, ours.control, None, DT, observables=output)
    for _ in range(10):
        previous = cc.root_orientation.numpy().astype(float)
        step()
        current = cc.root_orientation.numpy().astype(float)
        dot = np.abs(np.sum(previous * current, axis=1) / (np.linalg.norm(previous, axis=1) * np.linalg.norm(current, axis=1)))
        assert np.max(2 * np.arccos(np.clip(dot, 0, 1))) <= 2 * np.pi * DT + 2e-6
        np.testing.assert_allclose(cc.root.numpy()[:, 0, 2], 1, atol=2e-7)
        assert np.isfinite(output.i4h_wrench.numpy()).all()
    selected = output.select((solver.ObservableKind.I4H_WRENCH,))
    assert selected.entry_observables["i4h"].i4h_wrench is output.ours.i4h_wrench


def test_aitken_does_not_mix_independent_worlds():
    _, state_a, ours_a, a = proxy_coupled(iterations=3)
    _, state_b, ours_b, b = proxy_coupled(iterations=3)
    cc = by_type(ours_b.systems, "CatheterControl")
    cc.actions.assign(np.float32([[0, 0, 0], [.2, 3, 1]]))
    for _ in range(15):
        run(a, state_a, ours_a.control, 1)
        run(b, state_b, ours_b.control, 1)
        np.testing.assert_array_equal(holder_z(state_a, a.mounts)[0], holder_z(state_b, b.mounts)[0])
        np.testing.assert_array_equal(feedback(a)[0], feedback(b)[0])


def test_proxy_feedback_is_explicit_checkpoint_state():

    _, state, ours, solver = proxy_coupled(iterations=2)
    run(solver, state, ours.control, 4)
    arrays = list(solver.feedback_state().values())
    saved = [array.numpy().copy() for array in arrays]
    clones = [wp.clone(array) for array in arrays]
    run(solver, state, ours.control, 5)
    other = [array.numpy()[1].copy() for array in arrays]
    for array, clone in zip(arrays, clones):
        wp.copy(array, clone, count=1)
    for array, expected, peer in zip(arrays, saved, other):
        np.testing.assert_array_equal(array.numpy()[0], expected[0])
        np.testing.assert_array_equal(array.numpy()[1], peer)


def test_cache_reset_keeps_pending_proxy_reactions():
    _, state, ours, solver = proxy_coupled(iterations=2)
    run(solver, state, ours.control, 4)
    before = feedback(solver).copy()
    solver.reset(state, flags=0)
    np.testing.assert_array_equal(feedback(solver), before)


def test_mount_reaction_products_are_fresh_without_accumulating():
    _, state, ours, solver = proxy_coupled(iterations=2)
    cc = by_type(ours.systems, "CatheterControl")
    scale = 1 / ((DT / ours.substeps) ** 2 * ours.substeps)
    for _ in range(3):
        run(solver, state, ours.control, 1)
        np.testing.assert_allclose(solver.mounts.groups[0].force.numpy(), -cc.impulse.numpy() * scale, rtol=2e-6)
        np.testing.assert_allclose(solver.mounts.groups[0].torque.numpy(), -cc.moment.numpy() * scale, rtol=2e-6)


@pytest.mark.parametrize('captured', [False, True])
@pytest.mark.parametrize('mode', ['lagged', 'staggered'])
@pytest.mark.parametrize('relaxation_mode', ['fixed', 'aitken'])
def test_live_feedback_transition_discards_pending_loads(captured, mode, relaxation_mode):
    _, state, ours, solver = proxy_coupled(iterations=2, mode=mode, relaxation_mode=relaxation_mode)
    run(solver, state, ours.control, 30)
    assert np.abs(feedback(solver)).max() > .1
    pending_proxy = feedback(solver).copy()
    pending_force = solver.mounts.groups[0].force.numpy().copy()
    pending_torque = solver.mounts.groups[0].torque.numpy().copy()
    for _ in range(3):
        solver.mounts.set_feedback(True)
    np.testing.assert_array_equal(feedback(solver), pending_proxy)
    np.testing.assert_array_equal(solver.mounts.groups[0].force.numpy(), pending_force)
    np.testing.assert_array_equal(solver.mounts.groups[0].torque.numpy(), pending_torque)
    graph = None
    if captured:
        with wp.ScopedCapture(device=state.body_q.device) as cap:
            state.body_f.zero_()
            solver.step(state, state, ours.control, None, DT)
        graph = cap.graph
    solver.mounts.set_feedback(False)
    assert not feedback(solver).any()
    wp.capture_launch(graph) if graph else run(solver, state, ours.control, 1)
    assert not feedback(solver).any()
    assert np.abs(solver.mounts.groups[0].force.numpy()).max() > .1
    solver.mounts.set_feedback(True)
    assert not feedback(solver).any()
    wp.capture_launch(graph) if graph else run(solver, state, ours.control, 1)
    assert np.abs(feedback(solver)).max() > .1


@pytest.mark.parametrize('iterations', [1, 2, 3])
@pytest.mark.parametrize('mode', ['lagged', 'staggered'])
@pytest.mark.parametrize('captured', [False, True])
@pytest.mark.parametrize('relaxation_mode', ['fixed', 'aitken'])
def test_proxy_publishes_only_accepted_tips(iterations, mode, captured, relaxation_mode):
    from types import SimpleNamespace

    from i4h_endoluminal.assessment import single_target_assessor
    from i4h_endoluminal.bindings import CatheterBinding
    from i4h_physics.bindings import PhysicsBinding
    from i4h_physics.systems.base import System
    _, state, ours, solver = proxy_coupled(iterations=iterations, mode=mode, relaxation_mode=relaxation_mode)
    cc = by_type(ours.systems, 'CatheterControl')
    physics = PhysicsBinding.hosted(ours, solver, lambda: None)
    sim = SimpleNamespace(physics=physics, scene=ours.scene, systems=ours.systems)
    catheter = CatheterBinding(sim, cc.body.name)
    # True physical motion during trial solves catches publication before the
    # accepted interval's final geometry is available.
    class Move(System):
        def step_end(self, scene, dt):
            wp.launch(move_tip, scene.envs, inputs=[catheter.q, catheter.distal_node], device=scene.device)
    ours.systems.append(Move(ours.scene))
    evidence = catheter.configure_tip_evidence(catheter, 3)
    assessor = single_target_assessor(catheter, target=[9., 9., 9.], radius=.01, hold=1., timeout=20.)
    assessor.begin_action()
    evidence.begin_action()
    ours.configure(DT, ours.substeps, ours.iterations)
    graph = None
    if captured:
        with wp.ScopedCapture(device=ours.scene.device) as cap:
            state.body_f.zero_()
            solver.step(state, state, ours.control, None, DT)
        graph = cap.graph
    for step in range(3):
        wp.capture_launch(graph) if graph else run(solver, state, ours.control, 1)
        np.testing.assert_array_equal(evidence.count.numpy(), step+1)
        assert not evidence.overflow.numpy().any()
        np.testing.assert_array_equal(evidence.positions.numpy()[:, step], catheter.q.numpy()[:, -1])
        # Strict evidence validation expects the complete action capacity.
        assessor.consume(evidence, DT, validate=(step == 2))
        np.testing.assert_allclose(assessor.elapsed.numpy(), (step+1)*DT, atol=1e-8, rtol=0)
    physics.invalidate()


@wp.kernel
def move_tip(q: wp.array2d(dtype=wp.vec3), node: int):
    e = wp.tid()
    q[e, node] = q[e, node] + wp.vec3(.001, 0., 0.)


@pytest.mark.parametrize('relaxation_mode', ['fixed', 'aitken'])
def test_portable_pending_feedback_remaps_worlds(relaxation_mode):
    _, state, ours, solver = proxy_coupled(iterations=2, relaxation_mode=relaxation_mode)
    run(solver, state, ours.control, 30)
    saved = ours.continuation.export_worlds([0])
    assert 'proxy_feedback_v1' in saved
    expected = feedback(solver)[0].copy()
    # The destination world is rotated by 90 degrees: portable loads use
    # component axes, while Newton consumes world-space wrenches at the COM.
    relative = wp.quat(*ENV_XFORMS[1][1]) * wp.quat_inverse(wp.quat(*ENV_XFORMS[0][1]))
    expected = np.r_[np.array(wp.quat_rotate(relative, wp.vec3(*expected[:3]))),
                     np.array(wp.quat_rotate(relative, wp.vec3(*expected[3:])))]
    solver.mounts.set_feedback(False)
    solver.mounts.set_feedback(True)
    ours.continuation.import_worlds(saved, [1])
    np.testing.assert_allclose(feedback(solver)[1], expected, atol=1e-6)
    assert not feedback(solver)[0].any()
    invalid = dict(saved)
    invalid['proxy_feedback_v1'] = saved['proxy_feedback_v1'].copy()
    invalid['proxy_feedback_v1'][0, 0, 0] = np.nan
    before = state.particle_q.numpy().copy()
    with pytest.raises(ValueError):
        ours.continuation.import_worlds(invalid, [1])
    np.testing.assert_array_equal(state.particle_q.numpy(), before)


@pytest.mark.parametrize('relaxation_mode', ['fixed', 'aitken'])
@pytest.mark.parametrize('mode', ['lagged', 'staggered'])
@pytest.mark.parametrize('captured', [False, True])
@pytest.mark.parametrize('destination_worlds', [1, 2, 3])
def test_loaded_portable_first_step_across_batch_sizes(monkeypatch, relaxation_mode, mode, captured, destination_worlds):
    import sys
    module = sys.modules[__name__]
    # Distinct loads in each source world catch accidental source-row reuse.
    source_xforms = [((0., 0., 0.), (0., 0., 0., 1.)), ((1., 0., 0.), (0., 0., 0., 1.))]
    monkeypatch.setattr(module, 'ENV_XFORMS', source_xforms)
    _, state, ours, solver = proxy_coupled(iterations=2, mode=mode, relaxation_mode=relaxation_mode)
    cc = by_type(ours.systems, 'CatheterControl')
    cc.actions.assign(np.float32([[0., 0., 0.], [.1, .2, .3]]))
    run(solver, state, ours.control, 20)
    bundle = ours.continuation.export_worlds([0])
    joint_q, joint_qd = state.joint_q.numpy()[0], state.joint_qd.numpy()[0]
    run(solver, state, ours.control, 1)
    expected_q = ours.scene.field('q', cc.body).numpy()[0].copy()
    expected_joint = state.joint_q.numpy()[0]
    target_xforms = [((float(i+3), 0., 0.), (0., 0., 0., 1.)) for i in range(destination_worlds)]
    monkeypatch.setattr(module, 'ENV_XFORMS', target_xforms)
    model, state, ours, target = proxy_coupled(iterations=2, mode=mode, relaxation_mode=relaxation_mode)
    selected = destination_worlds-1
    # Test loaded destinations as well as a fresh single-world destination.
    if destination_worlds > 1:
        run(target, state, ours.control, 7)
    q, qd = state.joint_q.numpy(), state.joint_qd.numpy()
    q[selected], qd[selected] = joint_q, joint_qd
    state.joint_q.assign(q)
    state.joint_qd.assign(qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    target.reset(state, flags=0)
    ours.continuation.import_worlds(bundle, [selected])
    if captured:
        with wp.ScopedCapture(device=model.device) as cap:
            state.body_f.zero_()
            target.step(state, state, ours.control, None, DT)
        wp.capture_launch(cap.graph)
    else:
        run(target, state, ours.control, 1)
    cc = by_type(ours.systems, 'CatheterControl')
    np.testing.assert_allclose(ours.scene.field('q', cc.body).numpy()[selected], expected_q, atol=1e-6, rtol=0)
    np.testing.assert_allclose(state.joint_q.numpy()[selected], expected_joint, atol=1e-6, rtol=0)


@pytest.mark.parametrize('relaxation_mode', ['fixed', 'aitken'])
def test_swapped_feedback_uses_each_destination_mapping(relaxation_mode):
    _, state, ours, solver = proxy_coupled(iterations=2, relaxation_mode=relaxation_mode)
    run(solver, state, ours.control, 8)
    # The world-frame values differ in both magnitude and direction.
    for mapping in solver._proxy_mappings:
        values = mapping.coupling_forces.numpy()
        for world, body in enumerate(solver.proxy_bodies[:, 0]):
            if body in mapping.proxy_ids_global.numpy():
                values[body] = np.arange(6, dtype=np.float32) + 10*world
        mapping.coupling_forces.assign(values)
    bundle = ours.continuation.export_worlds([0, 1])
    ours.continuation.import_worlds(bundle, [1, 0])
    roundtrip = ours.continuation.export_worlds([1, 0])
    np.testing.assert_allclose(roundtrip['proxy_feedback_v1'], bundle['proxy_feedback_v1'], atol=2e-6, rtol=0)


@pytest.mark.parametrize('captured', [False, True])
def test_disabling_loaded_rod_rejects_controller_then_clears_products(captured):
    _, state, ours, solver = proxy_coupled()
    run(solver, state, ours.control, 15)
    cc = by_type(ours.systems, 'CatheterControl')
    rod = cc.rod
    assert np.abs(cc.impulse.numpy()).max() > 0
    rod.enabled = False
    stepper = Stepper(ours, dt=DT, substeps=ours.substeps, iterations=ours.iterations, cuda_graph=captured)
    with pytest.raises(ValueError, match='requires active producer'):
        stepper.prepare()
    assert not rod.lambda_sum.numpy().any()
    cc.enabled = False
    stepper.prepare()
    stepper.step()
    assert not cc.impulse.numpy().any() and not cc.moment.numpy().any()
    rod.enabled = cc.enabled = True
    stepper.prepare()
    stepper.step()
    assert np.isfinite(cc.impulse.numpy()).all()


@pytest.mark.parametrize('mode', ['lagged', 'staggered'])
@pytest.mark.parametrize('captured', [False, True])
@pytest.mark.parametrize('relaxation_mode', ['fixed', 'aitken'])
def test_disabled_proxy_response_matches_structural_one_way(mode, captured, relaxation_mode):
    _, state, ours, solver = proxy_coupled(iterations=2, mode=mode, relaxation_mode=relaxation_mode)
    run(solver, state, ours.control, 20)
    solver.mounts.set_feedback(False)
    bundle = ours.continuation.export_worlds()
    _, reference_state, reference_ours, reference = proxy_coupled('one_way', iterations=2, mode=mode, relaxation_mode=relaxation_mode)
    for name in ('body_q', 'body_qd', 'joint_q', 'joint_qd'):
        wp.copy(getattr(reference_state, name), getattr(state, name))
    reference.reset(reference_state, flags=0)
    # Deliberately transfer identical physical rows to the structurally one-way
    # reference. Its own configuration header authorizes only this test fixture.
    bundle['proxy_feedback_layout_v1'] = reference_ours.continuation.export_worlds()['proxy_feedback_layout_v1']
    reference_ours.continuation.import_worlds(bundle)
    graph = None
    if captured:
        with wp.ScopedCapture(device=ours.scene.device) as cap:
            state.body_f.zero_()
            solver.step(state, state, ours.control, None, DT)
        graph = cap.graph
    for _ in range(3):
        wp.capture_launch(graph) if graph else run(solver, state, ours.control, 1)
        run(reference, reference_state, reference_ours.control, 1)
        np.testing.assert_allclose(state.joint_q.numpy(), reference_state.joint_q.numpy(), atol=1e-6, rtol=0)
        np.testing.assert_allclose(state.joint_qd.numpy(), reference_state.joint_qd.numpy(), atol=1e-6, rtol=0)
        assert not feedback(solver).any()
    assert np.abs(solver.mounts.groups[0].force.numpy()).max() > .1


@pytest.mark.parametrize('relaxation_mode', ['fixed', 'aitken'])
@pytest.mark.parametrize('mode', ['lagged', 'staggered'])
@pytest.mark.parametrize('captured', [False, True])
def test_swapped_loaded_episodes_match_the_next_uninterrupted_step(relaxation_mode, mode, captured):
    model, state, ours, solver = proxy_coupled(iterations=2, mode=mode, relaxation_mode=relaxation_mode)
    cc = by_type(ours.systems, 'CatheterControl')
    cc.actions.assign(np.float32([[0., 0., 0.], [.1, .2, .3]]))
    run(solver, state, ours.control, 20)
    bundle = ours.continuation.export_worlds()
    joints, velocities = state.joint_q.numpy().copy(), state.joint_qd.numpy().copy()
    run(solver, state, ours.control, 1)
    expected_q = ours.scene.field('q', cc.body).numpy().copy()
    expected_joint = state.joint_q.numpy().copy()
    state.joint_q.assign(joints[::-1].copy())
    state.joint_qd.assign(velocities[::-1].copy())
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    solver.reset(state, flags=0)
    ours.continuation.import_worlds(bundle, [1, 0])
    if captured:
        with wp.ScopedCapture(device=model.device) as cap:
            state.body_f.zero_()
            solver.step(state, state, ours.control, None, DT)
        wp.capture_launch(cap.graph)
    else:
        run(solver, state, ours.control, 1)
    np.testing.assert_allclose(ours.scene.field('q', cc.body).numpy()[[1, 0]], expected_q, atol=1e-6, rtol=0)
    np.testing.assert_allclose(state.joint_q.numpy()[[1, 0]], expected_joint, atol=1e-6, rtol=0)


@pytest.mark.parametrize('relaxation_mode', ['fixed', 'aitken'])
def test_mixed_patient_proxy_replay_to_single_world(monkeypatch, relaxation_mode):
    import sys

    module = sys.modules[__name__]
    identity = ((0., 0., 0.), (0., 0., 0., 1.))
    monkeypatch.setattr(module, 'ENV_XFORMS', [identity, identity])
    patients = [(0., .01), (.025, .009)]
    _, state, ours, solver = proxy_coupled(placements=patients, relaxation_mode=relaxation_mode)
    run(solver, state, ours.control, 20)
    saved = ours.continuation.export_worlds([1])
    assert np.any(saved['proxy_feedback_v1'])
    with pytest.raises(ValueError, match='configuration/layout/frame'):
        ours.continuation.import_worlds(saved, [0])
    q, qd = state.joint_q.numpy()[1:].copy(), state.joint_qd.numpy()[1:].copy()
    run(solver, state, ours.control, 1)
    expected = state.particle_q.numpy().reshape(2, -1, 3)[1].copy()
    expected_joint = state.joint_q.numpy()[1:].copy()

    monkeypatch.setattr(module, 'ENV_XFORMS', [identity])
    model, state, ours, target = proxy_coupled(placements=patients[1:], relaxation_mode=relaxation_mode)
    state.joint_q.assign(q)
    state.joint_qd.assign(qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    ours.continuation.import_worlds(saved, [0])
    run(target, state, ours.control, 1)
    np.testing.assert_allclose(state.particle_q.numpy(), expected, atol=1e-6, rtol=0)
    np.testing.assert_allclose(state.joint_q.numpy(), expected_joint, atol=1e-6, rtol=0)
