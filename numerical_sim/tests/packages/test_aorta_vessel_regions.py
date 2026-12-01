# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The shipped aorta_centreline case declares its vessel regions completely."""

import numpy as np
from tissue_helpers import aorta


def test_shipped_aorta_regions_assign_every_edge():
    cfg, authoring, _ = aorta("cpu", envs=1)
    regions = authoring.scene.body("aorta").regions
    assert regions.names[0] == "unassigned"
    assert set(regions.names[1:]) == {"aortic_trunk", "right_iliac_femoral", "left_iliac_femoral", "arch_outlets"}
    edges = np.asarray(regions.edge)
    assert len(edges) == 254, "the case declares 254 original edges"
    assert not (edges == regions.names.index("unassigned")).any(), "no edge may remain unassigned"
    assert set(edges.tolist()) == {regions.names.index(n) for n in regions.names[1:]}, "every region owns an edge"


def test_shipped_aorta_regions_carry_twin_territory_moduli():
    from i4h_endoluminal.regions import territory_moduli
    from i4h_physics.rod_storage import region_defaults

    _, authoring, _ = aorta("cpu", envs=1)
    regions = authoring.scene.body("aorta").regions
    templates = territory_moduli()
    territory = {"aortic_trunk": "aortic", "arch_outlets": "aortic",
                 "right_iliac_femoral": "peripheral", "left_iliac_femoral": "peripheral"}
    assert regions.young_modulus_kpa == {name: templates[t] for name, t in territory.items()}
    # The case's rod_pbd_material gives no reference, so it consumes the moduli against the default 400 kPa.
    cfg = authoring.cfg
    material = next(s for s in cfg["systems"] if s["type"] == "rod_pbd_material")
    assert "reference_young_modulus_kpa" not in material
    bend = region_defaults(regions, "pbd", 400.0)["bend"]
    assert dict(zip(regions.names, bend.tolist())) == {
        "unassigned": 1.0, "right_iliac_femoral": 2.0, "aortic_trunk": 1.0, "left_iliac_femoral": 2.0, "arch_outlets": 1.0}
