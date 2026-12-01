# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic, analytically specified bundle coverage; not patient-data validation."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

EXAMPLE = Path(__file__).parents[1] / "examples/patient_bundle_insertion.py"
SPEC = importlib.util.spec_from_file_location("patient_bundle_insertion", EXAMPLE)
recipe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(recipe)


def synthetic_bundle(path, axes="ijk", mirrored=False, unit=.001):
    mask = np.zeros((7, 9, 65), np.uint8)  # KJI
    mask[2:5, 2:7, 2:63] = 1
    np.save(path / "mask.npy", mask.transpose(["kji".index(c) for c in axes]))
    affine = np.eye(4)
    affine[:3, :3] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]) @ np.diag([20 * (-1 if mirrored else 1), 10, 30])
    affine[:3, 3] = [400, -370, 80]
    affine[:3] *= .001 / unit  # Equivalent geometry authored in m or mm.
    voxels = np.array([[4, 4, 3], [10, 4, 3], [60, 4, 3]])
    points = voxels @ affine[:3, :3].T + affine[:3, 3]
    np.save(path / "points.npy", points)
    np.save(path / "edges.npy", np.array([[0, 1], [1, 2]]))
    (path / "volume.yaml").write_text(yaml.safe_dump({"output": {"array_axes": axes}}))
    manifest = {"meters_per_unit": unit, "artifacts": {
        "centerline_points": "points.npy", "centerline_edges": "edges.npy",
        "vessel_mask": "mask.npy", "volume_metadata": "volume.yaml"},
        "transforms": {"voxel_to_scan": affine.tolist()}}
    (path / "patient_twin.yaml").write_text(yaml.safe_dump(manifest))
    return manifest, affine, points * unit


def winding(point, vertices, faces):
    a, b, c = (vertices[faces] - point).transpose(1, 0, 2)
    la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
    numerator = np.einsum("ij,ij->i", a, np.cross(b, c))
    denominator = la * lb * lc + np.einsum("ij,ij->i", a, b) * lc + np.einsum("ij,ij->i", b, c) * la + np.einsum("ij,ij->i", c, a) * lb
    return np.arctan2(numerator, denominator).sum() / (2 * np.pi)


@pytest.mark.parametrize("axes", ["ijk", "kji", "jik"])
@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("unit", [.001, 1.0])
def test_affine_mesh_entry_and_missing_origin_negative(tmp_path, axes, mirrored, unit):
    pytest.importorskip("patient_digital_twin.geometry")
    manifest, affine, points = synthetic_bundle(tmp_path, axes, mirrored, unit)
    _, start, direction, length = recipe.load_track(tmp_path)
    vertices, faces = recipe.collision_geometry(tmp_path, manifest)
    np.testing.assert_allclose(start, points[0], atol=1e-8, rtol=0)
    np.testing.assert_allclose(direction, [0, -1 if mirrored else 1, 0], atol=1e-8, rtol=0)
    assert length == pytest.approx(1.12)
    # Undo the affine to check actual marching-cubes surface bounds analytically.
    voxel_vertices = (vertices / unit - affine[:3, 3]) @ np.linalg.inv(affine[:3, :3]).T
    np.testing.assert_allclose(voxel_vertices.min(0), [1.5, 1.5, 1.5], atol=3e-6, rtol=0)
    np.testing.assert_allclose(voxel_vertices.max(0), [62.5, 6.5, 4.5], atol=3e-6, rtol=0)
    # Positive winding checks both containment and outward faces after reflection.
    for point in points:
        assert winding(point, vertices, faces) == pytest.approx(1.0, abs=1e-5)
    # Reproduce the original origin omission: the same entry is outside that mesh.
    untranslated = vertices - affine[:3, 3] * unit
    assert abs(winding(start, untranslated, faces)) < 1e-5


def test_entry_selection_and_invalid_graph(tmp_path):
    synthetic_bundle(tmp_path)
    _, start, direction, _ = recipe.load_track(tmp_path, 2)
    np.testing.assert_allclose(direction, [0, -1, 0], atol=1e-8)
    with pytest.raises(ValueError, match="endpoint"):
        recipe.load_track(tmp_path, 1)
    np.save(tmp_path / "edges.npy", np.array([[0, 0], [1, 2], [2, 1]]))
    with pytest.raises(ValueError, match="endpoint"):
        recipe.load_track(tmp_path)


@pytest.mark.parametrize("mesh", [False, True])
def test_documented_example_runs(tmp_path, mesh):
    if mesh:
        pytest.importorskip("patient_digital_twin.geometry")
    synthetic_bundle(tmp_path, mirrored=True)
    command = [sys.executable, str(EXAMPLE), str(tmp_path), "--device", "cpu", "--steps", "3"]
    if mesh:
        command.append("--collision-mesh")
    result = subprocess.run(command, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout.splitlines()[-1])
    assert report["pass"] and report["root_error_m"] <= 1e-5
    assert report["root_advance_m"] > 0
