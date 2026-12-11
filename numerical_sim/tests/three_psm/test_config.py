# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from i4h_isaaclab.three_psm.config import NAMES, make_case


def test_catalog_tools_and_native_energy_cut_geometry():
    case = make_case()
    assert tuple(case['instruments']) == NAMES
    assert [s['kind'] for s in case['instruments'].values()] == ['grasper', 'grasper', 'hook']
    assert case['instruments']['left']['mesh'] == case['instruments']['right']['mesh']
    assert case['instruments']['left']['jaw_spheres']['count'] == 13
    assert case['instruments']['hook']['mesh'].endswith('dvrk_420183.usdc')
    assert case['assets']['tissue']['parts']['gallbladder']['heat']
    assert case['assets']['tissue']['parts']['gallbladder']['deletable']
    systems = case['systems']
    leaks = [s for s in systems if s['type'] == 'bleeding']
    assert {s['line'] for s in leaks} == {'cystic_artery', 'cystic_duct'}
    assert all(s['instrument'] == 'hook' and s['cutting'] == 'hook_cut' for s in leaks)
    cutter = next(s for s in systems if s['type'] == 'cutting')
    assert cutter['instrument'] == 'hook' and cutter['trigger'] == 'fire'
    assert not any(s['type'] in ('clipping', 'emitter', 'suction') for s in systems)
    assert systems.index(next(s for s in systems if s['type']=='thermal')) < systems.index(leaks[0])


def test_ultra_connector_roles_are_explicit():
    from copy import deepcopy

    from i4h_isaaclab.three_psm.config import DEFAULTS
    options = deepcopy(DEFAULTS)
    options['connector_parts'] = {'gallbladder-fat.connector': ['fat', 'gallbladder']}
    case = make_case(options)
    link = next(c for c in case['assets']['tissue']['connectors'] if c['path'] == 'gallbladder-fat.connector')
    assert (link['particle_part'], link['triangle_part']) == ('fat', 'gallbladder')


def test_mounted_tools_retain_standalone_collision_geometry():
    from types import SimpleNamespace

    import numpy as np
    from i4h_host.composition import read_case
    from i4h_surgical.loaders.instrument_usd import add_instrument

    source = read_case('chole_tet_med_1x')
    case = make_case()
    for mounted, original in [('left', 'grasper'), ('right', 'grasper'), ('hook', 'hook')]:
        actual = case['instruments'][mounted]
        expected = source['instruments'][original]
        for key in ('scale', 'jaw_spheres', 'shaft_spheres', 'trocar', 'wrist_end', 'grasp'):
            assert actual.get(key) == expected.get(key), (mounted, key)
        # Distal-only rendering must not remove shaft/wrist contact allocation.
        loaded = add_instrument(SimpleNamespace(instruments={}), mounted, **actual)
        baseline = add_instrument(SimpleNamespace(instruments={}), original, **expected)
        assert len(loaded.spheres) == len(baseline.spheres) == 90
        assert loaded.prims == baseline.prims
        for sphere, reference in zip(loaded.spheres, baseline.spheres):
            assert sphere.radius == reference.radius
            assert sphere.chain == reference.chain
            np.testing.assert_array_equal(sphere.local, reference.local)
            np.testing.assert_array_equal(sphere.bind, reference.bind)


def test_other_catalog_tools_keep_their_own_geometry():
    from copy import deepcopy

    from i4h_isaaclab.three_psm.config import DEFAULTS
    options = deepcopy(DEFAULTS)
    options['tools']['left'] = '400006'
    tool = make_case(options)['instruments']['left']
    assert tool['mesh'].endswith('dvrk_400006.usdc')
    assert tool['jaw_spheres']['radius'] == .0075 / 7
