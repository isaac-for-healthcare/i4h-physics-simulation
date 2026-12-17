# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hosted episode reset must sample current holder joints before restoring tools."""

import numpy as np
import pytest
import test_coupling
import warp as wp
from i4h_isaaclab.coupling import prepare_mounted_episode, select_articulations
from i4h_physics import PhysicsBinding
from test_coupling import held_catheter, held_probe


@pytest.mark.parametrize("kind", ["instrument", "catheter"])
@pytest.mark.parametrize("captured", [False, True])
@pytest.mark.parametrize("selected", [0, 1])
def test_hosted_mount_reset_uses_current_joints(kind, captured, selected, monkeypatch):
    # World 1's holder is tilted in world space; the reset stays in component coordinates.
    monkeypatch.setattr(test_coupling, "ENV_XFORMS", [test_coupling.ENV_XFORMS[0],
                        ((1.0, .5, 0.0), (float(np.sin(np.pi / 4)), 0.0, 0.0, float(np.cos(np.pi / 4))))])
    if kind == "instrument":
        _, _, model, state, control, coupled = held_probe("two_way")
    else:
        _, model, state, control, coupled = held_catheter("two_way")
    coupled.mounts.drive(state)
    coupled.restore_episode(state, control)
    articulation_mask = wp.zeros(model.articulation_count, dtype=wp.bool, device=model.device)
    binding = PhysicsBinding.hosted(
        coupled.ours, coupled, lambda: None,
        prepare_episode_reset=lambda mask: prepare_mounted_episode(binding, mask, articulation_mask))
    binding.mark_prepared()
    group = coupled.mounts.groups[0]
    before = group.control.root.numpy().copy()
    particles_before = state.particle_q.numpy().reshape(2, -1, 3).copy()
    peer = 1 - selected
    peer_pose = state.body_q.numpy()[peer].copy()
    peer_mount = group.control.mount_pose.numpy()[peer].copy()
    joints = state.joint_q.numpy()
    joints[:] += 0.04  # both worlds have stale FK; only the selected world may be updated
    state.joint_q.assign(joints)
    group.force.fill_(wp.vec3(3.0))
    group.torque.fill_(wp.vec3(2.0))
    ids = wp.array([selected], dtype=wp.int32, device=model.device)
    if captured:
        # Capture the public episode reset itself, including mask selection.
        with wp.ScopedCapture(device=model.device) as capture:
            binding.reset_physics(ids)
        wp.capture_launch(capture.graph)
    else:
        binding.reset_physics(ids)
    after = group.control.root.numpy()
    np.testing.assert_allclose(after[selected, 0], before[selected, 0] + [0, 0, .04], atol=1e-6)
    np.testing.assert_array_equal(after[peer], before[peer])
    particles = state.particle_q.numpy().reshape(2, -1, 3)
    np.testing.assert_array_equal(particles[peer], particles_before[peer])
    if kind == "catheter":
        np.testing.assert_allclose(particles[selected], particles_before[selected] + [0, 0, .04], atol=1e-6)
    np.testing.assert_array_equal(state.body_q.numpy()[peer], peer_pose)
    np.testing.assert_array_equal(group.control.mount_pose.numpy()[peer], peer_mount)
    assert not group.force.numpy()[selected].any() and not group.torque.numpy()[selected].any()
    np.testing.assert_array_equal(group.force.numpy()[peer], 3.0)
    np.testing.assert_array_equal(group.torque.numpy()[peer], 2.0)

    # Cache-only reset and continuation must not sample the edited holder joints.
    arrays = [state.particle_q, state.particle_qd, group.control.mount_pose,
              group.control.root, group.force, group.torque]
    saved = model.state(), model.control()
    binding.save(*saved)
    expected = [a.numpy().copy() for a in arrays]
    joint_values = state.joint_q.numpy()
    joint_values[:] += .03
    state.joint_q.assign(joint_values)
    coupled.reset(state, world_mask=binding.world_mask, flags=0)
    binding.restore(*saved)
    assert binding.reset_physics([]) is False
    for array, value in zip(arrays, expected):
        np.testing.assert_array_equal(array.numpy(), value)
    # Release the hosted callback's reference cycle here, rather than allowing
    # a later test's garbage collection to free this model's device allocation.
    binding.invalidate()


@pytest.mark.parametrize('kind', ['instrument', 'catheter'])
def test_placement_after_host_event_preserves_peer_and_history(kind):
    if kind == 'instrument':
        _, _, model, state, control, coupled = held_probe('two_way')
    else:
        _, model, state, control, coupled = held_catheter('two_way')
    articulation_mask = wp.zeros(model.articulation_count, dtype=wp.bool, device=model.device)
    binding = PhysicsBinding.hosted(coupled.ours, coupled, lambda: None,
        prepare_episode_reset=lambda mask: prepare_mounted_episode(binding, mask, articulation_mask))
    binding.mark_prepared()
    binding.reset_physics([0])  # ordinary numerical reset at A
    group = coupled.mounts.groups[0]
    before = group.control.root.numpy().copy()
    particles = state.particle_q.numpy().copy()
    joints = state.joint_q.numpy()
    joints[0] += .04  # host reset event writes B after numerical restoration
    state.joint_q.assign(joints)
    binding.place_after_host_reset([0])
    np.testing.assert_allclose(group.control.root.numpy()[0, 0], before[0, 0]+[0, 0, .04], atol=1e-6)
    np.testing.assert_array_equal(group.control.root.numpy()[1], before[1])
    if kind == 'instrument':
        ic = group.control
        np.testing.assert_array_equal(ic.sphere_q.numpy()[0], ic.sphere_q_prev.numpy()[0])
    else:
        scene = coupled.ours.scene
        cc = group.control
        q = scene.field('q', cc.body).numpy()
        np.testing.assert_array_equal(q, scene.field('q_prev', cc.body).numpy())
    np.testing.assert_array_equal(state.particle_q.numpy()[len(particles)//2:], particles[len(particles)//2:])
    binding.invalidate()


@pytest.mark.parametrize('captured', [False, True])
def test_disabled_instrument_rejects_consumers_and_neutralizes_transients(captured):
    from i4h_physics.stepper import Stepper
    _, _, _, _, _, coupled = held_probe('two_way')
    core = coupled.ours
    ic = coupled.mounts.groups[0].control
    geometry = ic.sphere_q.numpy().copy()
    commands = ic.actions.numpy().copy()
    for name in ('held', 'grasp_pending', 'released', 'energized', 'fire_on', 'fired', 'jaw_delta'):
        getattr(ic, name).fill_(1)
    ic.enabled = False
    stepper = Stepper(core, dt=core.dt, substeps=core.substeps, iterations=core.iterations, cuda_graph=captured)
    with pytest.raises(ValueError, match='requires active producer'):
        stepper.prepare()
    for system in core.systems:
        if getattr(system, 'instruments', None) is ic:
            system.enabled = False
    stepper.prepare()
    for name in ('held', 'grasp_pending', 'released', 'energized', 'fire_on', 'fired', 'jaw_delta'):
        assert not getattr(ic, name).numpy().any(), name
    np.testing.assert_array_equal(ic.actions.numpy(), commands)
    stepper.step()
    np.testing.assert_array_equal(ic.sphere_q.numpy(), geometry)


def exercise_manager_event_reset(kind, monkeypatch, source):
    """Run the actual mixin reset method around a host joint-reset event."""
    import ast
    from types import SimpleNamespace

    import newton
    import test_catheter_mount
    import torch

    transforms = [*test_coupling.ENV_XFORMS, ((2., 0., 0.), (0., 0., 0., 1.))]
    monkeypatch.setattr(test_coupling, 'ENV_XFORMS', transforms)
    original_probe, original_catheter = test_coupling.probe_case, test_catheter_mount.case
    def three_worlds(factory, *args, **kwargs):
        cfg = factory(*args, **kwargs)
        cfg['sim']['envs'] = 3
        return cfg
    monkeypatch.setattr(test_coupling, 'probe_case', lambda: three_worlds(original_probe))
    monkeypatch.setattr(test_catheter_mount, 'case', lambda *args, **kwargs: three_worlds(original_catheter, *args, **kwargs))
    if kind == 'instrument':
        _, _, model, state, control, coupled = held_probe('two_way')
    else:
        _, model, state, control, coupled = held_catheter('two_way')
    articulation_mask = wp.zeros(model.articulation_count, dtype=wp.bool, device=model.device)
    binding = PhysicsBinding.hosted(coupled.ours, coupled, lambda: None,
        prepare_episode_reset=lambda mask: prepare_mounted_episode(binding, mask, articulation_mask))
    binding.mark_prepared()
    binding.reset_physics()
    group = coupled.mounts.groups[0]
    roots = group.control.root.numpy().copy()
    saved = model.state(), model.control()
    binding.save(*saved)
    joints = state.joint_q.numpy().copy()
    q = state.particle_q.numpy().reshape(3, -1, 3).copy()
    world_one = wp.array([False, True, False, False], dtype=wp.bool, device=model.device)
    cls = next(node for node in ast.parse(source).body if isinstance(node, ast.ClassDef) and node.name == 'I4hHostMixin')
    namespace = {'torch': torch, 'I4hComponent': object}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), '<manager-reset>', 'exec'), namespace)
    class Base:
        def _reset_idx(self, ids):
            value = state.joint_q.numpy()
            value[ids.cpu().numpy()] += .04  # host reset event A -> B
            state.joint_q.assign(value)
    class Host(namespace['I4hHostMixin'], Base):
        def i4h_restore_ids(self, ids):
            return ids[ids == 1]
        def i4h_restore_state(self, ids):
            value = state.joint_q.numpy()
            value[1] = joints[1]
            state.joint_q.assign(value)
            wp.launch(select_articulations,
                      dim=model.articulation_count,
                      inputs=[model.articulation_world, world_one], outputs=[articulation_mask], device=model.device)
            newton.eval_fk(model, state.joint_q, state.joint_qd, state, mask=articulation_mask)
            binding.restore(*saved, env_ids=ids)
    host = Host.__new__(Host)
    host.i4h = SimpleNamespace(reset=binding.reset_physics, sync_views=lambda: None,
        place_after_host_reset=binding.place_after_host_reset,
        initialize_particle_history=binding.initialize_particle_history)
    host.i4h_task, host.extras = None, {}
    host.scene = SimpleNamespace(write_data_to_sim=lambda: None)
    host._reset_idx(torch.tensor([0, 1], device='cuda:0'))
    np.testing.assert_allclose(group.control.root.numpy()[0, 0], roots[0, 0]+[0., 0., .04], atol=1e-6)
    np.testing.assert_array_equal(group.control.root.numpy()[1:], roots[1:])
    np.testing.assert_array_equal(state.particle_q.numpy().reshape(3, -1, 3)[1:], q[1:])
    if kind == 'instrument':
        np.testing.assert_array_equal(group.control.sphere_q.numpy()[0], group.control.sphere_q_prev.numpy()[0])
    else:
        scene, cc = coupled.ours.scene, group.control
        np.testing.assert_array_equal(scene.field('q', cc.body).numpy()[0], scene.field('q_prev', cc.body).numpy()[0])
    binding.invalidate()


@pytest.mark.parametrize('kind', ['instrument', 'catheter'])
def test_manager_event_reset_places_ordinary_world_and_preserves_restored_and_untouched_peers(kind, monkeypatch):
    from pathlib import Path
    path = Path(__file__).parents[2] / 'isaaclab/src/i4h_isaaclab/manager.py'
    exercise_manager_event_reset(kind, monkeypatch, path.read_text())
