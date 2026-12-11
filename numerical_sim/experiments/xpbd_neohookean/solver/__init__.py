# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Newton 1.6.1 SolverXPBD copy with a fixed tetrahedral stable neo-Hookean solve (see solver_xpbd.py header)."""

import newton

if newton.__version__ != "1.6.1":
    raise ImportError("This archived XPBD prototype requires Newton 1.6.1; use the experiment's isolated uv project.")

from .solver_xpbd import SolverXPBD  # noqa: E402

__all__ = ["SolverXPBD"]
