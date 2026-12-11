# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import math

import numpy as np
import pytest
from i4h_endoluminal import Catheter, CurvedTip, DeviceAssembly, Guidewire
from i4h_physics.rod_material import CircularSection, RodStiffness


@pytest.mark.parametrize("inner", [0, .0005])
def test_isotropic_section_rigidities(inner):
    section = CircularSection(.001, inner)
    stiffness = section.stiffness(young_modulus=1e7, poisson_ratio=.25)
    assert stiffness.axial == pytest.approx(1e7 * math.pi * (.001**2-inner**2))
    assert stiffness.bending == pytest.approx(1e7 * math.pi / 4 * (.001**4-inner**4))
    assert stiffness.torsional == pytest.approx(stiffness.bending / 1.25)
    assert stiffness.shear == pytest.approx(stiffness.axial / 2.5)


@pytest.mark.parametrize("radii", [(0,0), (.001,.001), (.001,-1), (float("nan"),0)])
def test_reject_invalid_sections(radii):
    with pytest.raises(ValueError):
        CircularSection(*radii)


def test_distinct_typed_devices_and_independent_curvature():
    section = CircularSection(.001)
    material = RodStiffness(10,4,1e-5,8e-6)
    curved = Guidewire("wire", .1, 41, section, material, passive_tip=CurvedTip(.6,.03))
    catheter = Catheter("catheter", .1, 41, section, material, steering_edges=8)
    case = DeviceAssembly((catheter,curved)).case()
    assert case["systems"][-1]["rates"][2] == 0
    assert case["systems"][2]["tip_edges"] == 8
    p,f,lengths,rest = curved.rest_geometry()
    tangent = f[-1]
    assert np.linalg.norm(rest) > 0
    assert np.isfinite(tangent).all()
    np.testing.assert_allclose(np.linalg.norm(np.diff(p,axis=0),axis=1),lengths,rtol=.01)
    straight_rest = catheter.rest_geometry()[3]
    assert np.max(np.abs(straight_rest)) == 0
    with pytest.raises(ValueError,match="unique"):
        DeviceAssembly((curved,curved))


def test_reject_underresolved_or_invalid_tip():
    section = CircularSection(.001)
    material = RodStiffness(10,4,1e-5,8e-6)
    with pytest.raises(ValueError,match="perpendicular"):
        Guidewire("wire", .1, 41, section, material, passive_tip=CurvedTip(.6,.03,(1,0,0)))
    wire = Guidewire("wire", .1, 4, section, material, passive_tip=CurvedTip(.6,.03))
    with pytest.raises(ValueError,match="finer"):
        wire.rest_geometry()
