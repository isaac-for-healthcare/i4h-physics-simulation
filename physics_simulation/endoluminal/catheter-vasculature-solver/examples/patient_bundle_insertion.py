# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Place and advance a catheter at an explicitly supplied patient-bundle entry.

This demonstrates a straight inlet guide, not navigation through every branch.
The optional mesh requires patient_digital_twin; the solver itself does not.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml


def load_track(bundle, access_node=None):
    manifest = yaml.safe_load((bundle / "patient_twin.yaml").read_text())
    artifacts = manifest["artifacts"]
    scale = float(manifest["meters_per_unit"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("meters_per_unit must be finite and positive")
    points = np.load(bundle / artifacts["centerline_points"]) * scale
    edges = np.load(bundle / artifacts["centerline_edges"])
    if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
            or edges.ndim != 2 or edges.shape[1] != 2 or not len(edges)
            or not np.issubdtype(edges.dtype, np.integer)
            or (edges < 0).any() or (edges >= len(points)).any()):
        raise ValueError("Expected finite XYZ centerline points and valid point-index edges")
    endpoints = np.flatnonzero(np.bincount(edges.ravel(), minlength=len(points)) == 1)
    if not len(endpoints):
        raise ValueError("Centerline has no endpoint for an inlet track")
    start = int(endpoints[0]) if access_node is None else access_node
    if start not in endpoints:
        raise ValueError("access_node must identify a centerline endpoint")
    edge = edges[(edges == start).any(axis=1)][0]
    direction = points[edge[edge != start][0]] - points[start]
    norm = np.linalg.norm(direction)
    if norm == 0:
        raise ValueError("The inlet edge must have nonzero length")
    return manifest, points[start], direction / norm, float(np.linalg.norm(points - points[start], axis=1).max())


def collision_geometry(bundle, manifest):
    # Optional integration imports belong here, never in the solver package.
    from patient_digital_twin.geometry import mask_to_mesh, transform_points

    artifacts = manifest["artifacts"]
    volume = yaml.safe_load((bundle / artifacts["volume_metadata"]).read_text())
    axes = volume["output"]["array_axes"]
    mask = np.load(bundle / artifacts["vessel_mask"]).transpose([axes.index(c) for c in "kji"])
    voxels, faces = mask_to_mesh(mask)
    affine = np.asarray(manifest["transforms"]["voxel_to_scan"], dtype=float)
    vertices = transform_points(voxels, affine) * manifest["meters_per_unit"]
    if np.linalg.det(affine[:3, :3]) < 0:
        faces = faces[:, ::-1]
    return vertices, faces.astype(np.int32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--access-node", type=int, help="Endpoint at the intended access site; default: first endpoint")
    parser.add_argument("--collision-mesh", action="store_true")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--speed", type=float, default=0.005, help="Proximal insertion speed in meters/second")
    args = parser.parse_args()
    if args.steps < 1 or not np.isfinite(args.speed):
        parser.error("steps must be positive and speed must be finite")

    import warp as wp
    from catheter_vasculature_solver import CathRodSolver, RodConfig

    manifest, start, direction, length = load_track(args.bundle, args.access_node)
    mesh = None
    if args.collision_mesh:
        vertices, faces = collision_geometry(args.bundle, manifest)
        mesh = wp.Mesh(points=wp.array(vertices, dtype=wp.vec3, device=args.device),
                       indices=wp.array(faces.ravel(), dtype=int, device=args.device))
    cfg = RodConfig()
    cfg.device = args.device
    cfg.geometry.num_segments = 24
    cfg.geometry.segment_length = 0.02
    cfg.geometry.radius = 0.002
    cfg.solver.gravity = (0.0, 0.0, 0.0)
    solver = CathRodSolver(cfg, floor_z=None, collision_mesh=mesh,
                          initial_start=start, initial_direction=direction,
                          track_start=start, track_dir=direction, track_length=length,
                          tip_num_edges=10, particle_radius=cfg.geometry.radius,
                          segment_length=cfg.geometry.segment_length)
    root_before = solver.positions.cpu().numpy()[0].copy()
    for _ in range(args.steps):
        solver.apply_proximal_control_gpu([args.speed], [0.0], cfg.solver.dt)
        solver.step(cfg.solver.dt)
    positions = solver.positions.cpu().numpy()
    advance = float(np.dot(positions[0] - root_before, direction))
    expected = args.speed * args.steps * cfg.solver.dt
    passed = bool(np.isfinite(positions).all() and abs(advance - expected) <= 1e-5)
    print(json.dumps({"device": args.device, "collision_mesh": args.collision_mesh,
                      "steps": args.steps, "root_advance_m": advance,
                      "expected_advance_m": expected, "root_error_m": abs(advance - expected),
                      "root_error_limit_m": 1e-5, "pass": passed}))
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
