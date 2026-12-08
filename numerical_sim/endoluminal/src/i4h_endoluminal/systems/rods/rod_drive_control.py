# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compatible public name; implementation remains in the legacy module."""

from i4h_endoluminal.systems.rods.catheter_control import CatheterControl as RodDriveControl

__all__ = ["RodDriveControl"]
