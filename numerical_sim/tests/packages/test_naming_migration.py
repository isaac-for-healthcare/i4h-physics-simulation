# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public naming aliases preserve identity, authored IDs and runtime state."""

from copy import deepcopy

import numpy as np
import pytest
import warp as wp
from i4h_endoluminal.bindings import CatheterBinding, RodDriveBinding
from i4h_endoluminal.config import load_case, read_case
from i4h_endoluminal.loaders import LOADERS, add_lumen_geometry, add_vessel_mesh
from i4h_endoluminal.loaders.lumen_geometry import add_lumen_geometry as public_loader
from i4h_endoluminal.systems import SYSTEMS, RodDriveControl
from i4h_endoluminal.systems.rods.catheter_control import CatheterControl
from i4h_endoluminal.systems.rods.rod_drive_control import RodDriveControl as public_control
from i4h_physics.scene import Body, Scene, StaticMesh
from test_rod_owned_storage import snapshot


def test_aliases_preserve_implementation_identity():
    assert RodDriveBinding is CatheterBinding
    assert public_control is RodDriveControl is CatheterControl
    assert public_loader is add_lumen_geometry is add_vessel_mesh
    assert SYSTEMS["rod_drive_control"] is SYSTEMS["catheter_control"] is CatheterControl
    assert LOADERS["lumen_geometry"] is LOADERS["vessel_mesh"]
    for cls, name, module in (
        (RodDriveBinding, "CatheterBinding", "bindings"),
        (RodDriveControl, "CatheterControl", "systems.rods.catheter_control"),
    ):
        assert cls.__name__ == name
        assert cls.__module__ == "i4h_endoluminal." + module


def config(kind, backend, device="cpu", captured=False, sid="catheter_control"):
    drive = dict(type=kind, rod="rod", track_length=.04, tip_edges=2)
    if sid is not None:
        drive["id"] = sid
    return dict(
        sim=dict(device=device, envs=2, gravity=[0, 0, 0], cuda_graph=captured, substeps=2, iterations=2),
        assets=dict(catheter=dict(type="rod", start=[0, 0, .2], direction=[1, 0, 0], count=7,
                                 segment_length=.02, radius=.003, mass=.01)),
        systems=[dict(type="particles"), dict(type="rod_" + backend, id="rod", body="catheter"), drive],
    )


@pytest.mark.parametrize("backend", ["direct", "pbd"])
@pytest.mark.parametrize("sid", ["catheter_control", "custom_drive"])
@pytest.mark.parametrize("device,captured", [("cpu", False), ("cuda:0", False), ("cuda:0", True)])
def test_types_preserve_commands_storage_continuation_and_reset(backend, sid, device, captured):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    sims = [load_case(config(kind, backend, device, captured, sid))
            for kind in ("catheter_control", "rod_drive_control")]
    for sim in sims:
        control = sim.systems[-1]
        assert control.id == sid and type(control) is CatheterControl
        binding = RodDriveBinding(sim)
        assert isinstance(binding, CatheterBinding)
        assert binding.commands is control.actions and binding.targets is control.targets
        # An existing ID-addressed live override and command recording key still resolve.
        by_id = {s.id: s for s in sim.systems}
        by_id[sid].rates.assign(np.float32([[.2, .5, .3]] * 2))
        by_id[sid].actions.assign(np.float32([[.1, .2, .3], [.2, -.1, .1]]))
        assert [f"{s.id}.{key}" for s in sim.systems for key in s.state_products] == [sid + ".targets"]
        sim.prepare()
        assert sim._signature()[0][1][-1][0] == "CatheterControl"
        for _ in range(3):
            sim.step()
        # Save/restore must resume exactly, including drive targets and rod history.
        saved = sim.model.state(), sim.model.control()
        sim.physics.save(*saved)
        sim.step()
        continued = snapshot(sim.scene)
        sim.physics.restore(*saved)
        sim.step()
        assert snapshot(sim.scene) == continued
        before_q = sim.scene.field("q", sim.scene.body("catheter")).numpy().copy()
        before_targets = control.targets.numpy().copy()
        sim.reset([0])
        np.testing.assert_array_equal(sim.scene.field("q", sim.scene.body("catheter")).numpy()[1], before_q[1])
        np.testing.assert_array_equal(control.targets.numpy()[1], before_targets[1])
        np.testing.assert_array_equal(control.targets.numpy()[0], 0)
        np.testing.assert_array_equal(sim.scene.field("q", sim.scene.body("catheter")).numpy()[0], sim.scene.body("catheter").rest.q0[0])
    assert sims[0].model.i4h.output_layout == sims[1].model.i4h.output_layout
    assert snapshot(sims[0].scene) == snapshot(sims[1].scene)
    np.testing.assert_array_equal(sims[0].scene.q.numpy(), sims[1].scene.q.numpy())


@pytest.mark.parametrize("kind", ["catheter_control", "rod_drive_control"])
def test_omitted_id_still_defaults_to_type(kind):
    sim = load_case(config(kind, "pbd", sid=None))
    assert sim.systems[-1].id == kind


@pytest.mark.parametrize("variant", ["mesh", "shell", "centreline"])
def test_geometry_types_preserve_variants_and_presentation(tmp_path, variant):
    from pxr import Usd, UsdGeom

    path = tmp_path / "lumen.usda"
    stage = Usd.Stage.CreateNew(str(path))
    mesh = UsdGeom.Mesh.Define(stage, "/Lumen")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
    stage.GetRootLayer().Save()
    extra = {}
    if variant == "shell":
        extra["deformable"] = dict(density=1.)
    elif variant == "centreline":
        np.save(tmp_path / "centerline_points.npy", np.float64([[0, 0, 0], [.5, 0, 0], [1, 0, 0]]))
        np.save(tmp_path / "centerline_edges.npy", np.int64([[0, 1], [1, 2]]))
        np.save(tmp_path / "centerline_radii.npy", np.float32([.1, .1, .1]))
        extra["centreline"] = dict(path=str(tmp_path), root_position=[0, 0, 0])
    scenes, records = [], []
    visual = dict(color=[.2, .3, .4])
    for kind in ("vessel_mesh", "lumen_geometry"):
        scene = Scene("cpu", 2)
        record = LOADERS[kind](scene, "aorta", path, "/Lumen", visual=visual, **extra)
        scenes.append(scene)
        records.append(record)
        assert record.name == "aorta"
        if variant == "mesh":
            assert isinstance(record, StaticMesh) and record.appearance.visual == visual
        else:
            assert isinstance(record, Body)
            assert all(p.appearance.visual == visual for p in record.parts.values())
            assert (record.shell is not None) == (variant == "shell")
            assert (record.tree is not None) == (variant == "centreline")
    if variant == "mesh":
        np.testing.assert_array_equal(records[0].points, records[1].points)
    else:
        np.testing.assert_array_equal(records[0].rest.q0, records[1].rest.q0)
    if variant == "centreline":
        assert scenes[0].static_meshes[0].appearance.visual == scenes[1].static_meshes[0].appearance.visual == visual


@pytest.mark.parametrize("case", ["aorta_static", "aorta_shell", "aorta_centreline",
                                 "aorta_static_guidewire", "aorta_centreline_guidewire"])
def test_migrated_cases_preserve_authored_ids(case):
    cfg = read_case(case)
    controls = [s for s in cfg["systems"] if s["type"] == "rod_drive_control"]
    assert [s["id"] for s in controls] == (["catheter_control", "guidewire_control"] if "guidewire" in case
                                         else ["catheter_control"])
    legacy = deepcopy(cfg)
    for spec in legacy["systems"]:
        if spec["type"] == "rod_drive_control":
            spec["type"] = "catheter_control"
    assert [s.get("id", s["type"]) for s in cfg["systems"]] == [s.get("id", s["type"]) for s in legacy["systems"]]
    assert cfg["assets"]["aorta"]["type"] == "lumen_geometry"
