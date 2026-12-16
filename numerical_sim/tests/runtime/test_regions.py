# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regional metadata, mechanics, graph edits and transactional persistence."""


import copy

import numpy as np
import pytest
import warp as wp
import yaml
from i4h_endoluminal.loaders.centreline import add_centreline_tree, build_tree
from i4h_endoluminal.loaders.rod import add_rod
from i4h_endoluminal.regions import instrument_regions, vessel_regions
from i4h_endoluminal.rod_storage import declare_catheter_control, declare_control_layout
from i4h_endoluminal.systems.rods.catheter_control import CatheterControl
from i4h_physics import Scene, Stepper
from i4h_physics.regions import RegionMembership, RegionProperties
from i4h_physics.rod_storage import (
    declare_rod_direct,
    declare_rod_direct_material,
    declare_rod_pbd,
    declare_rod_pbd_material,
)
from i4h_physics.systems.mechanics.particles import Particles
from i4h_physics.systems.rods.material import RodDirectMaterial, RodPbdMaterial
from i4h_physics.systems.rods.rod_direct import RodDirect
from i4h_physics.systems.rods.rod_pbd import RodPbd

INSTRUMENT = {'schema_version': 1, 'default': 'unassigned', 'regions': [
    {'name': 'shaft', 'interval': [0, .8]}, {'name': 'transition', 'interval': [.8, .9]}, {'name': 'tip', 'interval': [.9, 1]}]}


def rod_sim(regional=True, graph=True, catheter=False):
    scene = Scene('cuda:0', 2, (0, 0, 0))
    body = add_rod(scene, 'wire', [0, 0, 0], [1, 0, 0], 21, .02, .002,
                   regions=INSTRUMENT if regional else None)
    if regional:
        declare_rod_direct_material(scene, 'wire', system_id='material')
    declare_rod_direct(scene, 'wire', system_id='rod', angular_damping=.05)
    if catheter:
        declare_catheter_control(scene, 'rod', track_length=.1)
    scene.allocate()
    materials = [RodDirectMaterial(scene, body='wire', id='material')] if regional else []
    rod = RodDirect(scene, body='wire', id='rod', angular_damping=.05)
    return Stepper.create(scene, [Particles(scene), *materials, rod], dt=.01, substeps=4, iterations=2, cuda_graph=graph), rod, body


def test_instrument_material_coordinates_and_invalid_intervals():
    for n in (10, 20, 100):
        m = instrument_regions(INSTRUMENT, np.ones(n))
        assert m.names == ('unassigned', 'shaft', 'transition', 'tip')
        assert np.count_nonzero(m.edge == 1) == n * .8
        assert np.count_nonzero(m.edge == 3) == n * .1
        np.testing.assert_array_equal(m.edge, instrument_regions(INSTRUMENT, np.ones(n) * 7).edge)
    for interval in ([.7, .85], [-.1, .1], [1, 0], [0, np.nan]):
        invalid = copy.deepcopy(INSTRUMENT)
        invalid['regions'][1]['interval'] = interval
        with pytest.raises(ValueError):
            instrument_regions(invalid, np.ones(10))


def test_weld_dedup_filter_stitch_provenance():
    starts = [[0, 0, 0], [0, 0, 0], [1, 0, 0], [2.01, 0, 0], [9, 0, 0]]
    ends = [[1, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [9, 0, 0]]
    args = (starts, ends, np.ones(5), np.ones(5))
    # Degenerate isolated node would remain a disconnected component during stitching; keep it near the graph.
    starts[-1] = ends[-1] = [1, 0, 0]
    result = build_tree(*args, sources=[10, 11, 10, 12, 10], branch_regions={10: 1, 11: 1, 12: 2}, stitch_threshold=.03)
    _, edges, _, _, _, sources, regions = result
    assert len(edges) == 4
    assert (10, 11) in sources and () in sources
    assert regions[sources.index(())] == 0
    with pytest.raises(ValueError, match='conflicting'):
        build_tree(*args, sources=[10, 11, 10, 12, 10], branch_regions={10: 1, 11: 2, 12: 2})
    with pytest.raises(ValueError, match='unknown branch'):
        vessel_regions({'schema_version': 1, 'branches': {99: 'a'}}, {10})


def test_direct_compliance_inputs_and_env_isolation():
    sim, rod, body = rod_sim()
    props = body.region_properties
    props.edit({'young_multiplier': 2, 'bend_multiplier': 3, 'torsion_multiplier': 4, 'twist_multiplier': 5}, 'tip', [1])
    sim.step()
    c = rod.compliance.numpy().reshape(2, 20, 6)
    tip = body.regions.edge == 3
    dt = sim.dt / sim.substeps
    expected = 1 / (1e6 * 6 * body.rod.rest_len[0, tip] * dt**2 + 1e-10)
    np.testing.assert_allclose(c[1, tip, 3], expected, rtol=2e-6)
    np.testing.assert_allclose(c[1, tip, 5], 1 / (1e6 * 20 * body.rod.rest_len[0, tip] * dt**2 + 1e-10), rtol=2e-6)
    assert (c[:, :, :3] == np.float32(1e-10)).all()
    assert (props.tables['young_multiplier'].numpy()[0] == 1).all()


@pytest.mark.parametrize('graph', [False, True])
def test_default_and_zero_curvature_preserve_direct_path(graph):
    plain, pr, pb = rod_sim(False, graph)
    regional, rr, rb = rod_sim(True, graph)
    for sim, rod in ((plain, pr), (regional, rr)):
        q = sim.scene.field('q', rod.body).numpy().copy()
        q[:, -1, 1] += .01
        sim.scene.field('q', rod.body).assign(q)
        for _ in range(10):
            sim.step()
    np.testing.assert_allclose(plain.scene.field('q', pb).numpy(), regional.scene.field('q', rb).numpy(), atol=1e-7)
    np.testing.assert_allclose(pr.compliance.numpy(), rr.compliance.numpy(), rtol=1e-6)


def test_curvature_relaxation_steering_and_reset_geometry():
    sim, rod, body = rod_sim()
    original = sim.scene.field('q', body).numpy().copy()
    body.region_properties.edit({'curvature_x': 6}, 'tip', [1])
    np.testing.assert_array_equal(sim.scene.field('q', body).numpy(), original)
    rod.bend_offset.fill_(wp.vec3(0, .01, 0))
    for _ in range(60):
        sim.step()
    preferred = rod.preferred_rest.numpy().copy()
    assert abs(preferred[1, -1, 0]) > .05
    assert np.max(np.abs(sim.scene.field('q', body).numpy()[1] - sim.scene.field('q', body).numpy()[0])) > 1e-4
    rod.bend_offset.zero_()
    sim.step()
    np.testing.assert_array_equal(rod.preferred_rest.numpy(), preferred)
    sim.reset([1])
    np.testing.assert_array_equal(sim.scene.field('q', body).numpy()[1], original[1])
    np.testing.assert_array_equal(rod.frame.numpy().reshape(2, 21, 4)[1], body.rod.frames[0])
    assert not rod.bend_offset.numpy()[1].any()
    assert body.region_properties.tables['curvature_x'].numpy()[1, -1] == 6


def test_insertion_does_not_change_material_membership():
    sim, rod, body = rod_sim(catheter=True)
    control = CatheterControl(sim.scene, rod=rod, track_length=.1)
    sim.systems.append(control)
    sim.prepare()
    membership = body.regions.edge.copy()
    control.actions.fill_(.5)
    for _ in range(10):
        sim.step()
    np.testing.assert_array_equal(body.regions.edge, membership)


def pbd_sim(radius_scale=1, anatomical_scale=1, layouts=None):
    scene = Scene('cuda:0', 2, (0, 0, 0))
    positions = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], np.float32)
    body = add_centreline_tree(scene, 'vessel', positions, [[0, 1], [1, 2]], np.array([1, 2, 3])*radius_scale, 0)
    body.tree.material_radius = np.array([[1, 2, 3]], np.float32)*anatomical_scale
    body.regions = RegionMembership(('a', 'b'), np.array([0, 1], np.int32))
    declare_rod_pbd_material(scene, 'vessel', system_id='material')
    declare_rod_pbd(scene, 'vessel', system_id='pbd')
    if layouts is not None:
        body.anatomy.layouts = layouts
        declare_control_layout(scene, 'vessel')
    scene.allocate()
    material = RodPbdMaterial(scene, body='vessel', id='material')
    rod = RodPbd(scene, body='vessel', id='pbd')
    sim = Stepper.create(scene, [Particles(scene), material, rod], dt=.01)
    return sim, rod, body


def test_pbd_harmonic_layout_radius_weighting():
    sim, rod, body = pbd_sim()
    props = body.region_properties
    props.edit({'bend': 2, 'twist': 0, 'stretch': 3}, 'a')
    props.edit({'bend': 6, 'twist': 4}, 'b')
    rod.bend_scale.fill_(.5)
    rod.stretch_scale.fill_(.25)
    sim.step()
    np.testing.assert_allclose(rod.effective_bend.numpy(), 1.5)
    assert not rod.effective_twist.numpy().any()
    np.testing.assert_allclose(rod.effective_stretch.numpy(), [[.75, .25]]*2)
    next(s for s in sim.systems if isinstance(s, RodPbdMaterial)).radius_weighting = True
    with pytest.raises(RuntimeError):
        sim.step()
    sim.prepare()
    sim.step()
    reference = rod.effective_bend.numpy()
    for rs, a in ((9, 1), (1, 8)):
        other, r, b = pbd_sim(rs, a)
        b.region_properties.edit({'bend': 2}, 'a')
        b.region_properties.edit({'bend': 6}, 'b')
        r.bend_scale.fill_(.5)
        next(s for s in other.systems if isinstance(s, RodPbdMaterial)).radius_weighting = True
        other.prepare()
        other.step()
        np.testing.assert_allclose(r.effective_bend.numpy(), reference, rtol=1e-6)
    sim.reset([1])
    assert props.tables['bend'].numpy()[1, 0] == 2


@pytest.mark.parametrize('backend', ['direct', 'pbd'])
def test_eager_and_capture_regional_edits(backend):
    sims = []
    for graph in (False, True):
        sim, rod, body = rod_sim(graph=graph) if backend == 'direct' else pbd_sim()
        sim.cuda_graph = graph
        sim.prepare()
        if backend == 'direct':
            body.region_properties.edit({'curvature_y': 5, 'young_multiplier': .7}, 'tip', [1])
        else:
            body.region_properties.edit({'bend': 2, 'twist': .3, 'stretch': .7}, 'a', [1])
        for _ in range(20):
            sim.step()
        sims.append(sim)
    np.testing.assert_allclose(sims[0].scene.q.numpy(), sims[1].scene.q.numpy(), atol=1e-7)


def test_layout_disable_and_masked_reset_preserve_regions():
    from i4h_endoluminal.systems.rods.control_layout import ControlLayout
    layouts = [[{'pid': 1, 'position': [1, 0, 0], 'rotation': [0, 0, 0, 1],
                          'stiffness': 0, 'falloff': 0, 'rest_bend': [0, 0], 'active': True,
                          'bend_stiffness_multiplier': 2, 'stretch_stiffness_multiplier': .5}]]
    sim, rod, body = pbd_sim(layouts=layouts)
    control = ControlLayout(sim.scene, centreline='vessel')
    sim.systems.append(control)
    body.region_properties.edit({'bend': 3, 'stretch': 4}, 'a', [1])
    sim.prepare()
    sim.step()
    assert control.controls is body.rod_controls
    np.testing.assert_allclose(rod.effective_bend.numpy()[:, 0], [2, 3])
    control.enabled = False
    sim.prepare()
    sim.step()
    # Disabling and cache-only preparation preserve the last layout commands.
    np.testing.assert_allclose(rod.effective_bend.numpy()[:, 0], [2, 3])
    sim.reset([1])
    assert body.region_properties.tables['bend'].numpy()[1, 0] == 3
    np.testing.assert_array_equal(rod.bend_scale.numpy(), [[2], [1]])
    # Legacy references still receive construction-time validation.
    with pytest.raises(TypeError):
        ControlLayout(sim.scene, centreline='vessel', rod=object())


def test_radius_weighting_without_region_configuration():
    scene = Scene('cuda:0', 2, (0, 0, 0))
    body = add_centreline_tree(scene, 'vessel', [[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1], [1, 2]], [1, 2, 3], 0)
    declare_rod_pbd_material(scene, 'vessel', system_id='material')
    declare_rod_pbd(scene, 'vessel')
    scene.allocate()
    material = RodPbdMaterial(scene, body='vessel', id='material')
    rod = RodPbd(scene, body='vessel')
    sim = Stepper.create(scene, [Particles(scene), material, rod])
    next(s for s in sim.systems if isinstance(s, RodPbdMaterial)).radius_weighting = True
    sim.prepare()
    sim.step()
    assert body.regions.names == ('unassigned',)
    a = (1.5 / 2.5)**3
    expected = 2*a/(1+a)
    np.testing.assert_allclose(rod.effective_bend.numpy(), expected, rtol=1e-6)
    np.testing.assert_allclose(rod.effective_twist.numpy(), expected, rtol=1e-6)
    next(s for s in sim.systems if isinstance(s, RodPbdMaterial)).radius_weighting = False
    sim.prepare()
    sim.step()
    np.testing.assert_array_equal(rod.effective_bend.numpy(), 1)
    np.testing.assert_array_equal(rod.effective_twist.numpy(), 1)


@pytest.mark.parametrize('backend', ['direct', 'pbd'])
@pytest.mark.parametrize('graph', [False, True])
def test_material_disable_enable_persistence(backend, graph):
    sim, rod, body = rod_sim(graph=graph) if backend == 'direct' else pbd_sim()
    sim.cuda_graph = graph
    material = next(s for s in sim.systems if isinstance(s, (RodDirectMaterial, RodPbdMaterial)))
    field = 'bend_multiplier' if backend == 'direct' else 'bend'
    region = 'tip' if backend == 'direct' else 'a'
    body.region_properties.edit({field: 3}, region, [1])
    if backend == 'pbd':
        rod.bend_scale.fill_(.5)
    rod.bend_offset.fill_(wp.vec3(0, .01, 0))
    sim.step()
    controls = body.rod_controls
    material.enabled = False
    sim.prepare()
    sim.step()
    assert not rod.regional and body.rod_controls is controls
    np.testing.assert_array_equal(rod.bend_offset.numpy(), np.tile([0, .01, 0], (2, rod.bend_count, 1)).astype(np.float32))
    if backend == 'pbd':
        np.testing.assert_array_equal(rod.effective_bend.numpy(), .5)
    else:
        assert rod.preferred_rest is rod.rest_darboux
        assert (rod.compliance.numpy().reshape(2, rod.Ed, 6)[0] == rod.compliance.numpy().reshape(2, rod.Ed, 6)[1]).all()
    sim.reset([1])
    assert body.region_properties.tables[field].numpy()[1, body.regions.names.index(region)] == 3
    material.enabled = True
    sim.prepare()
    sim.step()
    assert rod.regional
    if backend == 'pbd':
        assert rod.effective_bend.numpy()[1, 0] > rod.effective_bend.numpy()[0, 0]
    else:
        assert rod.compliance.numpy().reshape(2, rod.Ed, 6)[1, -1, 3] < rod.compliance.numpy().reshape(2, rod.Ed, 6)[0, -1, 3]


def test_explicit_material_validation_before_capture():
    scene = Scene('cuda:0', 2, (0, 0, 0))
    body = add_rod(scene, 'wire', [0, 0, 0], [1, 0, 0], 5, .02, .002, regions=INSTRUMENT)
    declare_rod_direct_material(scene, 'wire', system_id='material')
    declare_rod_direct(scene, 'wire', system_id='rod')
    scene.allocate()
    with pytest.raises(ValueError, match='requires'):
        RodDirect(scene, body='wire')
    provider = RodDirectMaterial(scene, body='wire', id='material')
    with pytest.raises(ValueError, match='duplicate'):
        RodDirectMaterial(scene, body='wire')
    with pytest.raises(ValueError, match='mismatched'):
        RodPbd(scene, body='wire')
    rod = RodDirect(scene, body='wire', id='rod')
    for systems in ([rod, provider], [rod], [provider], [provider, provider, rod]):
        sim = Stepper.create(scene, systems)
        with pytest.raises(ValueError):
            sim.prepare()
        assert sim.graph is None
    sim = Stepper.create(scene, [provider, rod])
    body.rod_material.bend_multiplier = wp.ones((2, 1), dtype=float, device=scene.device)
    with pytest.raises(RuntimeError, match='replaced'):
        sim.prepare()


def test_vessel_sidecar_young_moduli_parse_and_validate():
    sidecar = {'schema_version': 1, 'branches': {0: 'aorta', 1: 'iliac'}, 'young_modulus_kpa': {'aorta': 400, 'iliac': 800.0}}
    names, mapping, moduli = vessel_regions(sidecar, {0, 1, 2})
    assert names == ('unassigned', 'aorta', 'iliac') and mapping == {0: 1, 1: 2, 2: 0}
    assert moduli == {'aorta': 400.0, 'iliac': 800.0}
    assert vessel_regions({'schema_version': 1, 'branches': {0: 'aorta'}}, {0})[2] == {}
    for bad in ({'other': 1}, {'aorta': 0}, {'aorta': True}, {'aorta': float('nan')}, {'aorta': '400'}, [400]):
        with pytest.raises(ValueError, match='young_modulus_kpa'):
            vessel_regions({'schema_version': 1, 'branches': {0: 'aorta'}, 'young_modulus_kpa': bad}, {0})


def test_bundle_sidecar_moduli_reach_membership(tmp_path):
    from i4h_endoluminal.loaders.centreline import add_centreline_from_bundle

    folder = tmp_path / "twin"
    folder.mkdir()
    np.save(folder / "centerline_points.npy", np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], np.float64))
    np.save(folder / "centerline_edges.npy", np.array([[0, 1], [1, 2]]))
    np.save(folder / "centerline_radii.npy", np.full(3, .1, np.float32))
    np.save(folder / "centerline_regions.npy", np.array([0, 1], np.int32))
    # A bundle lists every exported vessel, including one (2) without centreline edges.
    (folder / "vessel_regions.yaml").write_text(yaml.safe_dump({
        'schema_version': 1, 'default': 'unassigned', 'branches': {0: 'aorta', 1: 'iliac', 2: 'femoral'},
        'young_modulus_kpa': {'aorta': 400, 'iliac': 800, 'femoral': 800}}))

    def tree(**kwargs):
        return add_centreline_from_bundle(Scene('cuda:0', 1, (0, 0, 0)), 'vessel', folder, scale=1, rotation=np.eye(3),
                                          translation=np.zeros(3), root_position=[0, 0, 0], **kwargs)

    body = tree()
    assert body.regions.names == ('unassigned', 'aorta', 'iliac', 'femoral')
    np.testing.assert_array_equal(body.regions.edge, [1, 2])
    assert body.regions.young_modulus_kpa == {'aorta': 400.0, 'iliac': 800.0, 'femoral': 800.0}
    override = tree(regions={'schema_version': 1, 'branches': {0: 'trunk', 1: 'trunk'}})  # a case may regroup
    assert override.regions.names == ('unassigned', 'trunk') and override.regions.young_modulus_kpa == {}
    with pytest.raises(ValueError, match='unknown branch'):
        tree(regions={'schema_version': 1, 'branches': {7: 'a'}})


def modulus_sim(moduli, reference):
    scene = Scene('cuda:0', 2, (0, 0, 0))
    body = add_centreline_tree(scene, 'vessel', [[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1], [1, 2]], [1, 1, 1], 0)
    body.regions = RegionMembership(('unassigned', 'aorta', 'vein'), np.array([1, 2], np.int32), young_modulus_kpa=moduli)
    declare_rod_pbd_material(scene, 'vessel', system_id='material', reference_young_modulus_kpa=reference)
    declare_rod_pbd(scene, 'vessel', system_id='pbd')
    scene.allocate()
    material = RodPbdMaterial(scene, body='vessel', id='material', reference_young_modulus_kpa=reference)
    rod = RodPbd(scene, body='vessel', id='pbd')
    return Stepper.create(scene, [Particles(scene), material, rod], dt=.01), rod, body


def test_reference_modulus_sets_initial_and_restored_bend_twist():
    sim, rod, body = modulus_sim({'aorta': 400, 'vein': 20}, 400)
    props = body.region_properties
    expected = np.array([[1, 1, .05]] * 2, np.float32)  # unassigned has no modulus and keeps 1.
    for name in ('bend', 'twist'):
        np.testing.assert_allclose(props.tables[name].numpy(), expected)
    np.testing.assert_array_equal(props.tables['stretch'].numpy(), 1)
    sim.step()
    np.testing.assert_allclose(rod.effective_bend.numpy(), 2 * .05 / 1.05, rtol=1e-6)  # harmonic across the junction
    props.edit({'bend': 3, 'twist': 2}, 'vein', [1])
    props.restore()
    np.testing.assert_allclose(props.tables['bend'].numpy(), expected)
    np.testing.assert_allclose(props.tables['twist'].numpy(), expected)

    _, _, plain = modulus_sim({'aorta': 400, 'vein': 20}, None)  # no reference: PR defaults
    assert (plain.region_properties.tables['bend'].numpy() == 1).all()
    with pytest.raises(ValueError, match='exceeds the multiplier limit'):
        modulus_sim({'aorta': 400, 'vein': 20}, 30)
    with pytest.raises(ValueError, match='positive'):
        modulus_sim({'aorta': 400}, 0)


def test_territory_templates_resolve_region_moduli():
    from i4h_endoluminal.regions import territory_moduli

    templates = territory_moduli()
    # Elastic aorta < muscular medium arteries < coronary and intracranial arteries.
    assert templates['aortic'] < templates['peripheral'] < min(templates['coronary'], templates['cerebral'])
    sidecar = {'schema_version': 1, 'branches': {0: 'aorta', 1: 'lad', 2: 'mca', 3: 'iliac', 4: 'ivc'},
               'territory': {'aorta': 'aortic', 'lad': 'coronary', 'mca': 'cerebral', 'iliac': 'peripheral'},
               'young_modulus_kpa': {'iliac': 1600, 'ivc': 23}}  # an own modulus wins over the territory
    names, _, moduli = vessel_regions(sidecar, {0, 1, 2, 3, 4})
    assert moduli == {'aorta': templates['aortic'], 'lad': templates['coronary'], 'mca': templates['cerebral'],
                      'iliac': 1600.0, 'ivc': 23.0}
    assert 'unassigned' in names and 'unassigned' not in moduli
    for bad in ({'other': 'aortic'}, {'aorta': 'renal'}, {'aorta': ['aortic']}, ['aortic']):
        with pytest.raises(ValueError, match='territory'):
            vessel_regions({'schema_version': 1, 'branches': {0: 'aorta'}, 'territory': bad}, {0})


def test_territory_moduli_map_to_bend_and_twist_by_default():
    from i4h_endoluminal.regions import territory_moduli
    from i4h_physics.rod_storage import REFERENCE_YOUNG_MODULUS_KPA, region_defaults

    templates = territory_moduli()
    assert REFERENCE_YOUNG_MODULUS_KPA == templates['aortic']  # shipped vessel settings stand for the aorta
    territories = ('aortic', 'peripheral', 'cerebral', 'coronary')
    membership = RegionMembership(('unassigned', *territories), np.zeros(1, np.int32),
                                  young_modulus_kpa={t: templates[t] for t in territories})
    defaults = region_defaults(membership, 'pbd', REFERENCE_YOUNG_MODULUS_KPA)
    expected = np.float32([1, 1, 2, 4, 3.7])  # 400, 800, 1600 and 1480 kPa over the 400 kPa reference
    np.testing.assert_allclose(defaults['bend'], expected, rtol=1e-6)
    np.testing.assert_allclose(defaults['twist'], expected, rtol=1e-6)
    np.testing.assert_array_equal(defaults['stretch'], 1)

    # A material declared without a reference consumes the moduli; an explicit None keeps every multiplier at 1.
    scene = Scene('cuda:0', 1, (0, 0, 0))
    body = add_centreline_tree(scene, 'vessel', [[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1], [1, 2]], [1, 1, 1], 0)
    body.regions = RegionMembership(('unassigned', 'aorta', 'lad'), np.array([1, 2], np.int32),
                                    young_modulus_kpa={'aorta': templates['aortic'], 'lad': templates['coronary']})
    declare_rod_pbd_material(scene, 'vessel', system_id='material')
    declare_rod_pbd(scene, 'vessel', system_id='pbd')
    scene.allocate()
    RodPbdMaterial(scene, body='vessel', id='material')
    np.testing.assert_allclose(body.region_properties.tables['bend'].numpy(), [[1, 1, 3.7]], rtol=1e-6)
    _, _, plain = modulus_sim({'aorta': 400, 'vein': 20}, None)
    assert (plain.region_properties.tables['bend'].numpy() == 1).all()


def test_shipped_territory_templates_copy_the_digital_twin():
    """The twin sets territory moduli; both shipped copies of the templates must match its table. The twin comparison
    needs i4h-digital-twin installed, or I4H_DIGITAL_TWIN set to its checkout (only vessels.py is loaded)."""
    import importlib.util
    import os
    from pathlib import Path

    from i4h_endoluminal.regions import TEMPLATES, territory_moduli

    shipped = Path(__file__).resolve().parents[2] / 'data' / 'vessels' / 'vascular_templates.yaml'
    assert shipped.read_bytes() == TEMPLATES.read_bytes()
    templates = territory_moduli()
    assert templates == {'aortic': 400.0, 'peripheral': 800.0, 'cerebral': 1600.0, 'coronary': 1480.0}
    checkout = os.environ.get('I4H_DIGITAL_TWIN')
    if checkout:
        spec = importlib.util.spec_from_file_location(
            'twin_vessels', Path(checkout) / 'patient-digital-twin' / 'patient_digital_twin' / 'vessels.py')
        twin = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(twin)
    else:
        twin = pytest.importorskip('patient_digital_twin.vessels', reason='set I4H_DIGITAL_TWIN or install the twin')
    assert templates == {t: v.young_modulus_kpa for t, v in twin.TERRITORY_STIFFNESS.items()}


def test_curvature_check_reads_each_environment_assigned_variant():
    """Env 0 is straight with a 2 rad curvature edit; env 1 has a 2 rad authored bend. Each passes alone, so
    the batch passes; swapping the edit onto the bent env composes 4 rad and fails."""
    tables = {name: np.zeros((2, 1), np.float32) for name in ('curvature_x', 'curvature_y')}
    rest_darboux = np.array([[[0.0, 0.0, 0.0]], [[np.sin(1.0), 0.0, 0.0]]], np.float32)
    props = RegionProperties(RegionMembership(('a',), np.zeros(1, np.int32)), None, tables, {},
                             np.array([0.01], np.float32), rest_darboux, np.array([0, 1], np.int32))
    props.validate({'curvature_x': np.array([[200.0], [0.0]], np.float32), 'curvature_y': tables['curvature_y']})
    with pytest.raises(ValueError, match='combined authored and curvature'):
        props.validate({'curvature_x': np.array([[0.0], [200.0]], np.float32), 'curvature_y': tables['curvature_y']})
