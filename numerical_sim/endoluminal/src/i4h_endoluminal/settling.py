# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded, zero-command preparation of a catheter's episode start.

Hosts own stepping and snapshots. No material rest geometry is changed here.
"""

import math

import numpy as np


def settle(step, positions, dt, *, max_seconds=30.0, report=None):
    """Require two windows below 10 micrometres per step after at least five seconds.

    ``positions`` returns all moving catheter/vessel points, in metres. Call
    before the first episode, with controls held at their reset values. A
    timeout or non-finite state is an error, never a usable reset snapshot.
    Each window tracks the maximum point displacement per completed physics
    step across all points and environments, rather than total window travel.
    """
    if not math.isfinite(dt) or dt <= 0 or max_seconds < 6:
        raise ValueError("settling needs positive dt and at least six seconds")
    window = max(1, round(1 / dt))
    previous = np.array(positions(), dtype=np.float64, copy=True)
    if not np.isfinite(previous).all():
        raise ValueError("non-finite catheter/vessel before settling")
    peak, quiet = 0.0, 0
    history = []
    for index in range(1, math.ceil(max_seconds / dt) + 1):
        step()
        current = np.array(positions(), dtype=np.float64, copy=True)
        if current.shape != previous.shape or not np.isfinite(current).all():
            raise RuntimeError("invalid catheter/vessel state during settling")
        peak = max(peak, float(np.linalg.norm(current - previous, axis=-1).max(initial=0)))
        previous = current
        if index % window == 0:
            seconds = index * dt
            history.append((seconds, peak))
            if report is not None:
                report(seconds, peak)
            quiet = quiet + 1 if seconds >= 5 and peak < 1e-5 else 0
            peak = 0.0
            if quiet == 2:
                return history
    raise RuntimeError(f"catheter/vessel did not settle within {max_seconds:g}s (last window {history[-1][1]:.6g} m/step)")
