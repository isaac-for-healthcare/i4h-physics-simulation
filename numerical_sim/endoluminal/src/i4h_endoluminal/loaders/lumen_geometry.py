# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compatible public name; implementation remains in the legacy module."""

from i4h_endoluminal.loaders.vessel_mesh import add_vessel_mesh as add_lumen_geometry

__all__ = ["add_lumen_geometry"]
