# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SI section rigidities, independent of any rod discretization or solver."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RodStiffness:
    """Section rigidities: EA and GA [N], EI and GJ [N m²]."""

    axial: float
    shear: float
    bending: float
    torsional: float

    def __post_init__(self):
        if any(not math.isfinite(x) or x <= 0 for x in
               (self.axial, self.shear, self.bending, self.torsional)):
            raise ValueError("rod rigidities must be finite and positive in SI units")

    def solver_settings(self):
        return dict(stiffness_model="si", axial_rigidity=self.axial,
                    shear_rigidity=self.shear, bending_rigidity=self.bending,
                    torsional_rigidity=self.torsional)


@dataclass(frozen=True)
class CircularSection:
    """Solid or annular isotropic circular section; radii in metres."""

    outer_radius: float
    inner_radius: float = 0.0

    def __post_init__(self):
        if (not all(math.isfinite(x) for x in (self.outer_radius, self.inner_radius))
                or not 0 <= self.inner_radius < self.outer_radius):
            raise ValueError("section requires 0 <= inner_radius < outer_radius")

    @property
    def area(self):
        return math.pi * (self.outer_radius**2 - self.inner_radius**2)

    @property
    def second_moment(self):
        return math.pi * (self.outer_radius**4 - self.inner_radius**4) / 4

    @property
    def polar_moment(self):
        return 2 * self.second_moment

    def stiffness(self, *, young_modulus: float, poisson_ratio: float,
                  shear_correction: float = 1.0) -> RodStiffness:
        """E [Pa], nu dimensionless; caller can specify a shear correction factor."""
        if not math.isfinite(young_modulus) or young_modulus <= 0:
            raise ValueError("Young's modulus must be finite and positive [Pa]")
        if not math.isfinite(poisson_ratio) or not -1 < poisson_ratio < 0.5:
            raise ValueError("Poisson ratio must be in (-1, 0.5)")
        if not math.isfinite(shear_correction) or not 0 < shear_correction <= 1:
            raise ValueError("shear_correction must be in (0, 1]")
        shear_modulus = young_modulus / (2 * (1 + poisson_ratio))
        return RodStiffness(young_modulus * self.area,
                            shear_correction * shear_modulus * self.area,
                            young_modulus * self.second_moment,
                            shear_modulus * self.polar_moment)
