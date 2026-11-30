# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualification-only measurements of track-guided insertion."""

import numpy as np

INSERTION_LIMITS = {"target_error": 1e-4, "root_error": 1e-5, "shaft_distance": 1e-4}


def insertion_measurement(q, start, direction, expected, targets, track_length, free_nodes):
    q = np.asarray(q, dtype=float)
    direction = np.asarray(direction, dtype=float)
    direction = direction / np.linalg.norm(direction, axis=-1, keepdims=True)
    delta = q - np.asarray(start)[:, None, :]
    axial = np.sum(delta * direction[:, None], axis=-1)
    lateral = np.linalg.norm(delta - axial[..., None] * direction[:, None], axis=-1)
    eligible = (axial >= 0) & (axial <= track_length)
    eligible[:, 0] = False
    if free_nodes:
        eligible[:, -free_nodes:] = False
    counts = eligible.sum(axis=1)
    row = {"target_error": None if targets is None else float(np.max(np.abs(np.asarray(targets) - expected))),
           "root_error": float(np.max(np.abs(axial[:, 0] - expected))),
           "shaft_distance": float(lateral[eligible].max()) if eligible.any() else 0.0,
           "eligible_min": int(counts.min()), "finite": bool(np.isfinite(q).all())}
    row["pass"] = (row["finite"] and row["eligible_min"] > 0
                   and all(row[k] is None or row[k] <= v for k, v in INSERTION_LIMITS.items()))
    return row
