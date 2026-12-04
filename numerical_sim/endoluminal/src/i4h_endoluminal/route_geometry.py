# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Immutable polyline geometry, prepared before device stepping."""
import numpy as np


def route_geometry(path, start, direction, orientation):
    """Return cumulative lengths and rotation-minimizing xyzw segment frames."""
    points = np.asarray(path, dtype=np.float64)
    edges = np.diff(points, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths <= 1e-9):
        raise ValueError("catheter_control.track_path has coincident consecutive points")
    tangents = edges / lengths[:, None]
    if np.linalg.norm(points[0] - start) > 1e-6:
        raise ValueError("track_path start must match authored root within 1 micrometre")
    direction = np.asarray(direction, dtype=np.float64)
    direction /= np.linalg.norm(direction)
    angle = np.arctan2(np.linalg.norm(np.cross(direction, tangents[0])), np.dot(direction, tangents[0]))
    if angle > 1e-4:
        raise ValueError("track_path first tangent must match authored direction within 0.0001 radians")
    frames = [np.asarray(orientation, dtype=np.float64)]
    for previous, tangent in zip(tangents[:-1], tangents[1:]):
        axis = np.cross(previous, tangent)
        q = np.r_[axis, 1 + np.dot(previous, tangent)]
        if np.linalg.norm(q) < 1e-7:
            raise ValueError("track_path cannot contain exact tangent reversals")
        q /= np.linalg.norm(q)
        old = frames[-1]
        frame = np.r_[q[3]*old[:3] + old[3]*q[:3] + np.cross(q[:3], old[:3]),
                      q[3]*old[3] - np.dot(q[:3], old[:3])]
        frame /= np.linalg.norm(frame)
        frames.append(-frame if frame @ old < 0 else frame)
    return np.r_[0, np.cumsum(lengths)].astype(np.float32), np.asarray(frames, np.float32)
