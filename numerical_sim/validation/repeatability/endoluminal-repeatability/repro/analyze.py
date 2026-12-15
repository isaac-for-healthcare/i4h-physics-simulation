# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recompute peak spread and sampled pointwise divergence from every retained trial."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PEAK_ATOL = 0.001  # Owner-approved 2026-12-09; regional peaks only, rtol=0. See REPORT.md for scope.


def analyze(raw):
    manifest = json.loads((raw / "manifest.json").read_text())
    recorded = json.loads((raw / "summary.json").read_text())
    summary, metadata, reference = {}, [], None
    all_peaks = {}
    for mode in manifest["modes"]:
        peaks, positions, frames = [], [], None
        for trial in range(1, manifest["trials_per_mode"] + 1):
            folder = raw / f"{mode}-{trial:02d}"
            result = json.loads((folder / "result.json").read_text())
            assert (result["mode"], result["trial"], result["steps"], result["envs"]) == (mode, trial, 600, 2)
            assert result["graph_prepared"] == (mode == "captured")
            assert result["finite_all_frames"]
            metadata.append(result)
            with np.load(folder / "arrays.npz") as data:
                names = data["region_names"].tolist()
                trace = data["regional_displacement"]
                assert trace.shape == (600, len(names), 2) and np.isfinite(trace).all()
                peak = trace.max(axis=0)
                np.testing.assert_array_equal(peak, data["peak"])
                np.testing.assert_array_equal(peak, np.asarray(list(result["region_peak"].values())))
                np.testing.assert_array_equal(trace.argmax(axis=0) + 1, data["peak_frame"])
                if reference is None:
                    reference = {key: data[key].copy() for key in ("initial_q", "actions", "edges", "region_membership")}
                for key, value in reference.items():
                    np.testing.assert_array_equal(data[key], value)
                if frames is None:
                    frames = data["checkpoint_frames"].copy()
                np.testing.assert_array_equal(frames, data["checkpoint_frames"])
                q = data["vessel_q"]
                np.testing.assert_array_equal(q[0], data["initial_q"])
                # Check that saved positions reproduce the per-frame regional metric at each checkpoint.
                distance = np.linalg.norm(q - data["initial_q"], axis=3)
                for region in range(len(names)):
                    nodes = np.unique(data["edges"][data["region_membership"] == region].reshape(-1))
                    sampled = distance[1:, :, nodes].max(axis=2)
                    np.testing.assert_array_equal(sampled, trace[frames[1:] - 1, region])
                peaks.append(peak.astype(np.float64))
                positions.append(q.astype(np.float64))
        peak_pairs, position_pairs = [], []
        for first in range(len(peaks)):
            for second in range(first + 1, len(peaks)):
                delta = np.abs(peaks[first] - peaks[second])
                region, env = np.unravel_index(delta.argmax(), delta.shape)
                peak_pairs.append({"trials": [first + 1, second + 1], "difference": float(delta[region, env]),
                                   "region": names[region], "env": int(env)})
                delta_q = np.linalg.norm(positions[first] - positions[second], axis=3)
                frame, env, node = np.unravel_index(delta_q.argmax(), delta_q.shape)
                position_pairs.append({"trials": [first + 1, second + 1], "distance": float(delta_q[frame, env, node]),
                                       "frame": int(frames[frame]), "env": int(env), "node": int(node)})
        largest = max(peak_pairs, key=lambda p: p["difference"])
        assert largest == recorded["modes"][mode]["largest_pair"]
        summary[mode] = {
            "independent_trials": len(peaks), "pair_comparisons": len(peak_pairs), "largest_peak_difference": largest,
            "median_pair_peak_difference": float(np.median([p["difference"] for p in peak_pairs])),
            "largest_sampled_node_separation": max(position_pairs, key=lambda p: p["distance"]),
            "checkpoint_frames": frames.tolist(),
            "peak_criterion_pass": largest["difference"] <= PEAK_ATOL}
        all_peaks[mode] = peaks
    assert len({r["initial_q_sha256"] for r in metadata}) == 1
    assert len({json.dumps(r["packages"], sort_keys=True) for r in metadata}) == 1
    assert len({r["gpu"] for r in metadata}) == 1
    cross = max(float(np.abs(a - b).max()) for a in all_peaks["captured"] for b in all_peaks["eager"])
    return {"units": "scene_units", "modes": summary, "largest_cross_mode_peak_difference": cross,
            "peak_criterion": {"atol": PEAK_ATOL, "rtol": 0.0, "approved": "2026-12-09",
                               "scope": "same-mode regional peaks; see REPORT.md for qualified source/platform"},
            "pass": all(value["peak_criterion_pass"] for value in summary.values()),
            "readback": "all trial traces, checkpoints, inputs, initial states, modes and metadata verified"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    analysis = analyze(args.raw)
    result = json.dumps(analysis, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result)
    print(result, end="")
    sys.exit(0 if analysis["pass"] else 1)
