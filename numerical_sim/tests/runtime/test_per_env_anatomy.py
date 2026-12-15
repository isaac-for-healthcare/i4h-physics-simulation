# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One anatomy per env: a catheter routed through centreline trees of different sizes, each env matching a standalone
single-patient run of its own anatomy (padded nodes, segments and bend pairs never move anything)."""
import math

import numpy as np
import pytest
from i4h_endoluminal.loaders import LOADERS
from i4h_endoluminal.loaders.centreline import add_centreline_tree
from i4h_endoluminal.systems import SYSTEMS
from i4h_host.composition import load_case
from i4h_physics.loaders.rod import add_rod
from i4h_physics.scene import Scene
from i4h_physics.systems.rods.rod_pbd import variant_colors

MODES = [('cuda:0', False), ('cuda:0', True)]
N, SEG, R = 9, .005, .0005
# A: a Y branching at node 2, routed into its upper branch. B: a smaller bent chain beside it, routed down.
Y = dict(positions=[[0, 0, 0], [.03, 0, 0], [.06, 0, 0], [.09, 0, 0], [.12, 0, 0], [.08, .02, 0], [.10, .04, 0]],
         edges=[[0, 1], [1, 2], [2, 3], [3, 4], [2, 5], [5, 6]], radii=.006, root=0, pinned_nodes=[0, 4, 6])
BENT = dict(positions=[[0, .05, 0], [.03, .05, 0], [.06, .05, 0], [.08, .05, -.02]],
            edges=[[0, 1], [1, 2], [2, 3]], radii=.005, root=0, pinned_nodes=[0, 3])
ROUTES = {'Y': [[0, 0, 0], [.06, 0, 0], [.10, .04, 0]], 'BENT': [[0, .05, 0], [.06, .05, 0], [.08, .05, -.02]]}
ANATOMY = {'Y': Y, 'BENT': BENT}


def lumen(scene, name, variants, padding=None):
    return add_centreline_tree(scene, name, None, None, None, 0, variants=variants, pinned_segments=(0,), mass=1.0,
                               inertia=1.0, open_root=True, precise_rest_frames=True, padding=padding)


def anatomy_case(patients, envs, device='cuda:0', captured=False):
    """The numerical navigation stack (workflows' endoluminal_navigation/numerical.py) with ``patients[e % V]``."""
    catheter = [dict(start=ROUTES[p][0], direction=[1, 0, 0]) for p in patients]
    tip = [{"name": f"tip_{e}", "interval": [e / (N - 1), (e + 1) / (N - 1)]} for e in range(N - 3, N - 1)]
    inertia = math.pi * R**4 / 4
    return {
        "sim": {"device": device, "cuda_graph": captured, "envs": envs, "dt": 1 / 120, "substeps": 1, "iterations": 2,
                "gravity": [0, 0, -9.81]},
        "assets": {
            "catheter": {"type": "rod", "start": catheter[0]["start"], "direction": [1, 0, 0], "count": N,
                         "segment_length": SEG, "radius": R, "mass": 1e-4, "rest_lengths": [SEG] * (N - 1),
                         "variants": catheter,
                         "regions": {"schema_version": 1, "default": "shaft", "regions": tip}},
            "lumen": {"type": "centreline_tree", "variants": [ANATOMY[p] for p in patients]},
        },
        "systems": [
            {"type": "particles", "id": "catheter_particles", "body": "catheter", "damping": .99},
            {"type": "particles", "id": "wall_particles", "body": "lumen", "gravity_scale": 0.0, "damping": .95},
            {"type": "rod_pbd", "body": "lumen", "scheme": "colored", "stretch": 1.0, "bend": 1.0, "twist": 1.0,
             "max_delta": .005, "limit_motion": True},
            {"type": "graph_containment", "body": "catheter", "centreline": "lumen", "two_way": True,
             "target_response": .5, "spline": False, "candidates": False, "open_root": True, "max_distance": .05,
             "iterations": 2, "source_max_delta": .005, "target_max_delta": .005},
            {"type": "rod_direct_material", "id": "catheter_material", "body": "catheter"},
            {"type": "rod_direct", "id": "rod", "body": "catheter", "young": 1.0e8, "torsion": 3.846e7,
             "bend": 4 * .1 * inertia / SEG**2, "twist": 8 * .1 * inertia / SEG**2, "solve": "cr"},
            {"type": "catheter_control", "id": "catheter_control", "rod": "rod", "track_length": 0.0, "tip_edges": 2,
             "tip_mapping": "polyline", "target_mode": "absolute", "max_delta": 1.0, "lower": [-1e9, -1e9, -1.5],
             "upper": [1e9, 1e9, 1.5], "track_path": [ROUTES[p] for p in patients], "distal_free_nodes": 2},
        ],
    }


def load(patients, envs, device='cuda:0', captured=False):
    return load_case(anatomy_case(patients, envs, device, captured), loaders={**LOADERS, "centreline_tree": lumen},
                     systems=SYSTEMS)


def control(sim):
    return next(s for s in sim.systems if type(s).__name__ == "CatheterControl")


def drive(sim, steps=60):
    """Insert along the route while rotating and bending the tip; returns per-step (catheter, lumen) positions."""
    cc, E = control(sim), sim.scene.envs
    sim.prepare()
    trace = []
    for k in range(steps):
        cc.absolute_targets.assign(np.float32([[.05 * (k + 1) / steps, .3, .4 * (k + 1) / steps]] * E))
        sim.step()
        trace.append((sim.scene.field("q", sim.scene.body("catheter")).numpy().copy(),
                      sim.scene.field("q", sim.scene.body("lumen")).numpy().copy()))
    return trace


@pytest.mark.parametrize("device,captured", MODES)
def test_mixed_anatomies_match_standalone_patients(device, captured):
    mixed = drive(load(["Y", "BENT"], 4, device, captured))
    for v, patient in enumerate(["Y", "BENT"]):
        alone = drive(load([patient], 1, device, captured))
        P = len(ANATOMY[patient]["positions"])
        for (cath, tree), (cath1, tree1) in zip(mixed, alone):
            for env in (v, v + 2):
                np.testing.assert_allclose(cath[env], cath1[0], atol=1e-5)
                np.testing.assert_allclose(tree[env, :P], tree1[0], atol=1e-5)
                # Spare nodes stay parked, inactive, at the variant's root.
                np.testing.assert_array_equal(tree[env, P:], np.float32([ANATOMY[patient]["positions"][0]] * (len(tree[env]) - P)))
    final, _ = mixed[-1]
    assert np.isfinite(final).all()
    # The routes diverge: Y's shaft is guided up its branch (+y), BENT's down (-z).
    assert final[0, :, 1].max() > 1e-3 and final[1, :, 2].min() < -1e-3


@pytest.mark.parametrize("device,captured", MODES)
def test_masked_reset_restores_each_env_to_its_own_anatomy(device, captured):
    sim = load(["Y", "BENT"], 2, device, captured)
    rest = sim.scene.field("q", sim.scene.body("catheter")).numpy().copy()
    np.testing.assert_allclose(rest[:, 0], [ROUTES["Y"][0], ROUTES["BENT"][0]], atol=1e-7)
    drive(sim, 30)
    moved = sim.scene.field("q", sim.scene.body("catheter")).numpy().copy()
    control(sim).absolute_targets.assign(np.float32([[0, 0, 0]] * 2))
    sim.reset([1])
    after = sim.scene.field("q", sim.scene.body("catheter")).numpy()
    np.testing.assert_array_equal(after[0], moved[0])
    np.testing.assert_allclose(after[1], rest[1], atol=1e-7)


def test_padded_topology_and_colors():
    sim = load(["Y", "BENT"], 2, 'cuda:0')
    tree = sim.scene.body("lumen").tree
    assert tree.edges.shape == (2, 7, 2) and tree.positions.shape == (2, 8, 3)
    assert tree.root.tolist() == [0, 0] and tree.root_neighbor.tolist() == [1, 1]
    # Spare segments are self-loops on each variant's spare node and carry no color.
    np.testing.assert_array_equal(tree.edges[0, 6:], [[7, 7]])
    np.testing.assert_array_equal(tree.edges[1, 3:], [[4, 4]] * 4)
    colors = variant_colors(tree.edges)
    assert (colors[0, :6] >= 0).all() and (colors[1, :3] >= 0).all() and (colors[0, 6:] == -1).all() and (colors[1, 3:] == -1).all()
    for v in range(2):
        real = tree.edges[v][tree.edges[v, :, 0] != tree.edges[v, :, 1]]
        for c in set(colors[v][colors[v] >= 0].tolist()):
            nodes = real[colors[v][:len(real)] == c].ravel()
            assert len(nodes) == len(set(nodes.tolist()))  # a color never shares a node


def test_variant_validation():
    cfg = anatomy_case(["Y", "BENT"], 2)
    cfg["systems"][-1]["track_path"] = ROUTES["Y"]  # one shared route cannot start at both roots
    with pytest.raises(ValueError, match="start"):
        load_case(cfg, loaders={**LOADERS, "centreline_tree": lumen}, systems=SYSTEMS)
    cfg = anatomy_case(["Y", "BENT"], 2)
    cfg["systems"][-1]["track_path"] = [ROUTES["Y"]]
    with pytest.raises(ValueError, match="1 routes for 2 rod variants"):
        load_case(cfg, loaders={**LOADERS, "centreline_tree": lumen}, systems=SYSTEMS)
    cfg = anatomy_case(["Y", "BENT"], 2)
    cfg["assets"]["catheter"]["variants"][1]["radius"] = .001
    with pytest.raises(ValueError, match="unknown keys"):
        load_case(cfg, loaders={**LOADERS, "centreline_tree": lumen}, systems=SYSTEMS)


@pytest.mark.parametrize("captured", [False, True])
def test_unequal_lengths_and_physical_inertia_match_standalone(captured):
    def build(patients):
        cfg = anatomy_case(patients, len(patients), captured=captured)
        for variant, patient in zip(cfg['assets']['catheter']['variants'], patients):
            length = SEG if patient == 'Y' else SEG * 1.4
            variant['rest_lengths'] = [length] * (N - 1)
            variant['mass'] = 1e-4 * length / SEG
            variant['startup_positions'] = (np.asarray(variant['start']) +
                                             np.arange(N)[:, None] * length * np.array([1, 0, 0])).tolist()
        next(s for s in cfg['systems'] if s.get('id') == 'rod')['inertia'] = 'physical'
        rod = next(s for s in cfg['systems'] if s.get('id') == 'rod')
        for key in ('bend', 'twist'):
            rod[key] = {'per_env': [rod[key] * (1 if p == 'Y' else 1 / 1.4**2) for p in patients]}
        cfg['systems'][-1]['distal_free_nodes'] = [2 if p == 'Y' else 3 for p in patients]
        return load_case(cfg, loaders={**LOADERS, 'centreline_tree': lumen}, systems=SYSTEMS)

    batch = build(['Y', 'BENT'])
    trace = drive(batch, 20)
    rod = next(s for s in batch.systems if s.id == 'rod')
    assert not np.array_equal(rod.inertia_local.numpy()[:N], rod.inertia_local.numpy()[N:])
    for env, patient in enumerate(['Y', 'BENT']):
        alone = drive(build([patient]), 20)
        for (cath, wall), (one, one_wall) in zip(trace, alone):
            np.testing.assert_allclose(cath[env], one[0], atol=1e-5)
            np.testing.assert_allclose(wall[env, :len(ANATOMY[patient]['positions'])], one_wall[0], atol=1e-5)


def test_explicit_padding_reconstructs_a_selected_patient():
    cfg = anatomy_case(['BENT'], 1, device='cpu')
    cfg['assets']['lumen']['padding'] = [8, 7, 5]
    sim = load_case(cfg, loaders={**LOADERS, 'centreline_tree': lumen}, systems=SYSTEMS)
    assert sim.scene.body('lumen').count == 8
    cfg = anatomy_case(["Y"], 1)
    cfg["assets"]["lumen"]["variants"][0]["radius"] = .1
    with pytest.raises(ValueError, match="unknown keys"):
        load_case(cfg, loaders={**LOADERS, "centreline_tree": lumen}, systems=SYSTEMS)


def test_translated_variants_share_first_variants_straight_rest_lengths():
    scene = Scene("cpu", 2)
    body = add_rod(scene, "rod", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 101, 0.0075, 1e-3,
                   variants=[{"start": (0.0, 0.0, 0.0)}, {"start": (0.68, 0.0, 0.0)}])
    straight = np.zeros((101, 3), np.float32)
    straight[:, 0] = np.arange(101, dtype=np.float32) * 0.0075
    expected = np.linalg.norm(np.diff(straight, axis=0), axis=1).astype(np.float32)
    np.testing.assert_array_equal(body.rod.rest_len, np.repeat(expected[None], 2, axis=0))
