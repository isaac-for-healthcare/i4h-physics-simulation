# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Isaac Lab revisions this package targets, and a check for the Lab APIs it relies on.

See HISTORY.md#historical-reports-and-audit-tools for candidate status.

Older Isaac Lab 3.0 checkouts lack some of them (``NewtonManager._invalidate_graph``, ``newton_builder_world_hook``,
``DirectRLEnvCfg.compute_final_obs``, ``DirectRLEnv._reset_envs_from_buffer``); later revisions are not qualified
until the suites are rerun. No Isaac Lab import here.

The current host is the one ``isaaclab/README.md`` (Isaac Lab compatibility) names: Isaac Lab ``release/3.0.0`` with the
Newton 1.9 patches that i4h-workflows ``third_party/setup.sh`` applies, not an unpatched checkout at the same SHA. Lab main
``4cfdfcfa`` and patched 3.0 ``e53cd288`` plus ``isaaclab/patches/newton18-lab30-cloner.patch`` are the historical Stage C
hosts."""

import dataclasses

QUALIFIED = "Isaac Lab release/3.0.0 @ 39394453ceaac256349ad822e675a93485373667 plus the i4h-workflows third_party/setup.sh Newton 1.9 patches (isaaclab_newton19_*.patch)"


def require(owner, name: str) -> None:
    """Raise a clear error naming the target revision when ``owner`` (a Lab class, configclass or module) lacks
    ``name`` (an attribute, or a configclass field: those keep no class attribute)."""
    fields = {f.name for f in dataclasses.fields(owner)} if dataclasses.is_dataclass(owner) else set()
    if not hasattr(owner, name) and name not in fields:
        raise RuntimeError(f"i4h_isaaclab needs {getattr(owner, '__name__', owner)}.{name}, which this Isaac Lab "
                           f"lacks; it targets {QUALIFIED}")
