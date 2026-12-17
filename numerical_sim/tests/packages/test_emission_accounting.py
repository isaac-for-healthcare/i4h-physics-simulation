# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Emission accounting never addresses a neighboring world's pool."""
import numpy as np
import pytest
import warp as wp
from i4h_surgical.systems.fluids.emitter import emit_point


@pytest.mark.parametrize('kind', ['point', 'tool', 'bleeding', 'smoke'])
@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('captured', [False, True])
@pytest.mark.parametrize('invalid', [-1., float('nan'), float('inf'), 1.e30])
def test_invalid_live_emission_is_world_local(kind, device, captured, invalid):
    if device.startswith('cuda') and not wp.is_cuda_available():
        pytest.skip('CUDA unavailable')
    if captured and device == 'cpu':
        pytest.skip('CPU capture unsupported')
    def vec(value):
        return wp.array(np.tile(np.float32(value), (2, 1)), dtype=float, device=device)
    position, direction = vec([1, 2, 3]), vec([0, 0, 1])
    rate = wp.array([0., invalid], dtype=float, device=device)
    speed, radius, enabled = [wp.full(2, v, dtype=float, device=device) for v in (1., 0., 1.)]
    acc = wp.zeros(2, dtype=float, device=device)
    serial, spawned = [wp.zeros(2, dtype=int, device=device) for _ in range(2)]
    cursor = wp.zeros((2, 1), dtype=int, device=device)
    q, prev, qd = [wp.full(8, wp.vec3(-7.), dtype=wp.vec3, device=device) for _ in range(3)]
    flags = wp.zeros(8, dtype=int, device=device)
    kernel, dims = emit_point, 2
    inputs = [position, direction, rate, speed, radius, enabled, 0, 4, 3, 1.]
    outputs = [acc, serial, spawned, cursor, q, prev, qd, flags]
    histories = [q, prev, qd]
    if kind == 'tool':
        from i4h_surgical.systems.fluids.emitter import emit_tool
        kernel = emit_tool
        root = wp.full((2, 1), wp.vec3(1., 2., 3.), dtype=wp.vec3, device=device)
        trocar = wp.zeros(1, dtype=wp.vec3, device=device)
        has_trocar = wp.zeros(1, dtype=int, device=device)
        actions = np.zeros((2, 1, 10), np.float32)
        actions[:, :, 7] = 1.
        actions = wp.array(actions, dtype=float, device=device)
        energized = wp.zeros((2, 1), dtype=int, device=device)
        threshold = wp.zeros(2, dtype=float, device=device)
        inputs = [root, trocar, has_trocar, actions, energized, 0, direction,
                  rate, speed, radius, threshold, enabled, 0, 4, 3, 1.]
    elif kind == 'bleeding':
        from i4h_surgical.systems.fluids.bleeding import bleed
        kernel, dims = bleed, (2, 1)
        source = wp.ones((2, 1), dtype=int, device=device)
        positions = wp.full((2, 1), wp.vec3(1., 2., 3.), dtype=wp.vec3, device=device)
        acc = acc.reshape((2, 1))
        inputs = [source, positions, rate, speed, radius, direction, serial, 0, 4, 3, 1.]
        outputs = [acc, cursor, q, prev, qd, flags]
    elif kind == 'smoke':
        from i4h_surgical.systems.fluids.smoke import spawn_smoke
        kernel = spawn_smoke
        energized = wp.ones((2, 1), dtype=int, device=device)
        source_prim = wp.ones(1, dtype=int, device=device)
        records = wp.ones((2, 1), dtype=int, device=device)
        tet = wp.zeros((2, 1, 1), dtype=int, device=device)
        verts = wp.zeros((2, 1, 1), dtype=wp.vec3i, device=device)
        bary = wp.full((2, 1, 1), wp.vec3(1., 0., 0.), dtype=wp.vec3, device=device)
        heat = wp.ones((2, 1), dtype=float, device=device)
        coag = wp.ones(2, dtype=float, device=device)
        tissue = wp.full((2, 1), wp.vec3(1., 2., 3.), dtype=wp.vec3, device=device)
        ranges = vec([1., 1.])
        hot, alive = [wp.zeros(2, dtype=int, device=device) for _ in range(2)]
        centre = wp.zeros(2, dtype=wp.vec3, device=device)
        pos, vel = [wp.full(8, wp.vec4(-7.), dtype=wp.vec4, device=device) for _ in range(2)]
        cursor = cursor.reshape(2)
        histories = [pos, vel]
        inputs = [energized, 0, source_prim, records, tet, verts, bary, heat, coag,
                  tissue, rate, ranges, ranges, ranges, radius, wp.vec3(0., 0., 1.), 4, 3, 1.]
        outputs = [hot, centre, acc, serial, cursor, pos, vel, alive]
    def launch():
        wp.launch(kernel, dims, inputs=inputs, outputs=outputs, device=device)
    launch()  # compile
    graph = None
    if captured:
        with wp.ScopedCapture(device=device) as cap:
            launch()
        graph = cap.graph
    rate.assign([0., 1.])
    wp.capture_launch(graph) if graph else launch()
    for arr in histories:
        np.testing.assert_array_equal(arr.numpy()[:4], -7.)
    assert not flags.numpy()[:4].any()
    assert cursor.numpy().reshape(2, -1)[0, 0] == 0
    assert np.isfinite(acc.numpy()).all()
    assert (acc.numpy() >= 0).all() and (acc.numpy() < 1).all()
    assert (cursor.numpy() >= 0).all()
    if kind != 'bleeding':
        assert (cursor.numpy() < 4).all()
    # bleed() uses an atomic reservation cursor; find_leaks normalizes that
    # cursor on the next step. release() normalizes before every particle write.


def test_prepare_rejects_disabled_required_producers():
    from types import SimpleNamespace

    from i4h_physics.systems.base import System
    from i4h_surgical.systems.instruments.instrument_control import InstrumentControl
    producer = InstrumentControl.__new__(InstrumentControl)
    producer.enabled, producer.id = False, 'tools'
    consumer = System(SimpleNamespace(), id='consumer')
    consumer.instruments, consumer.refs = producer, ('instruments',)
    with pytest.raises(ValueError, match='tools'):
        consumer.prepare(consumer.scene)


@pytest.mark.parametrize('name,value', [('direction', [1., 2.]), ('position', [0., np.nan, 0.]),
                                        ('rate', -1.), ('rate', np.inf), ('spawn_radius', -1.),
                                        ('threshold', 1.5)])
def test_invalid_authored_emission(name, value):
    from types import SimpleNamespace

    from i4h_surgical.systems.fluids.emitter import validate_emission
    source = SimpleNamespace(direction=[0., 0., 1.], position=[0., 0., 0.], rate=2., spawn_radius=.1, threshold=.5)
    setattr(source, name, value)
    with pytest.raises(ValueError):
        validate_emission(source, vectors=('direction', 'position'), nonnegative=('rate', 'spawn_radius'), unit=('threshold',))


@pytest.mark.parametrize('kind', ['grasp', 'volumetric_grasp'])
def test_disabled_grasp_clears_transient_anchors_and_products(kind):
    from types import SimpleNamespace

    from i4h_surgical.systems.instruments.grasp import Grasp
    from i4h_surgical.systems.instruments.volumetric_grasp import VolumetricGrasp
    cls = Grasp if kind == 'grasp' else VolumetricGrasp
    system = cls.__new__(cls)
    system.enabled, system.scene = False, SimpleNamespace(envs=2, device=wp.get_device('cpu'))
    for name in system.IMPULSES:
        setattr(system, name, wp.full((2, 1), wp.vec3(1.), dtype=wp.vec3, device='cpu'))
    for name in ('active', 'count', 'pending'):
        setattr(system, name, wp.ones((2, 1), dtype=int, device='cpu'))
    system.prepare(system.scene)
    for name in (*system.IMPULSES, 'active', 'count', 'pending'):
        assert not getattr(system, name).numpy().any()


@pytest.mark.parametrize('kind', ['emitter', 'bleeding'])
@pytest.mark.parametrize('cap', [-1, 1.5, True, float('inf'), 2**24])
def test_prepare_rejects_invalid_reconfigured_spawn_caps(kind, cap):
    from types import SimpleNamespace

    from i4h_surgical.systems.fluids.bleeding import Bleeding
    from i4h_surgical.systems.fluids.emitter import Emitter

    cls = Emitter if kind == 'emitter' else Bleeding
    source = cls.__new__(cls)
    source.scene = SimpleNamespace(envs=2, device=wp.get_device('cpu'))
    source.max_spawn = cap
    with pytest.raises(ValueError, match='max_spawn'):
        source.prepare(source.scene)
