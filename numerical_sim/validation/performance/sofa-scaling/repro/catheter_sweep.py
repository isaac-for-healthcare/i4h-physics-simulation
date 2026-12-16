# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reproduce the catheter scaling and iteration study, one fresh process per configuration.

Run from numerical_sim with the benchmark environment described in REPORT.md.
Keep the individual JSON and NPY files under OUT/runs for reanalysis. Only the
compact tables, timing summaries and five plotted centerlines need to be published.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

# Zero selects the i4h reference (one direct solve). Positive counts select VBD.
BATCHES = (1, 4, 16, 64, 256, 1024, 4096)
SCALING = {0: "i4h", 1: "vbd", 128: "vbd128"}
CENTERLINES = {**SCALING, 160: "vbd160", 192: "vbd192"}
COMMON = (0, 1, 2, 4, 8, 16, 32, 64, 80, 88, 96, 104, 112, 128, 160, 192, 256, 384, 512, 1024)
COUNTS = {
    1: sorted((*COMMON, 320, 448, 2048, 4096)),
    64: COMMON,
    4096: (*SCALING, 256),
}
REST_M = 0.05


def files(runs, n, k):
    stem = runs / f"main-{n}" / (f"vbd-{k}" if k else "i4h")
    return stem.with_suffix(".json"), stem.with_suffix(".npy")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")


def measure_one(runs, n, k):
    from i4h_scaling import measure

    timing, positions = files(runs, n, k)
    timing.parent.mkdir(parents=True, exist_ok=True)
    row = measure(
        "aorta_static", n, 100, 20, "navigation", 0, "cuda:0", vbd=bool(k), rod_iterations=k or 1, positions=positions
    )
    write_json(timing, row)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(runs, out):
    """Derive all published GPU rows and shapes from the same end states and timings."""
    scaling = {key: [] for key in SCALING}
    sweep, large, distribution = [], [], []
    for n in BATCHES:
        direct = np.load(files(runs, n, 0)[1]).astype(np.float64)
        for k in COUNTS.get(n, SCALING):
            timing, positions = files(runs, n, k)
            row = json.loads(timing.read_text())
            q = np.load(positions).astype(np.float64)
            if (
                q.shape != (n, 192, 3)
                or not np.isfinite(q).all()
                or not row["finite"]
                or row["envs"] != n
                or row["iterations"] != (k or 1)
                or row["simulator"] != ("Newton VBD" if k else "i4h")
                or row["substeps"] != 8
                or row["controls"] != "navigation"
                or row["warmup"] != 20
                or row["frames"] != 100
                or row["case"] != "aorta_static"
                or not np.allclose(q[:, 0], direct[:, 0], rtol=0, atol=1e-7)
            ):
                raise ValueError(f"Invalid run or incorrect configuration at {timing}")
            lengths = np.linalg.norm(np.diff(q, axis=1), axis=2)
            err = 100 * np.abs(lengths / REST_M - 1)
            gap = np.linalg.norm(q[:, -1] - direct[:, -1], axis=1)
            metrics = dict(
                mean_pct=err.mean(),
                p95_pct=np.percentile(err, 95),
                max_pct=err.max(),
                length_m=lengths.sum(axis=1).mean(),
                avg_tip_gap_mm=1000 * gap.mean(),
            )
            fields = (
                "envs",
                "simulator",
                "iterations",
                "substeps",
                "frame_ms_p50",
                "frame_ms_p95",
                "env_frames_per_s",
                "warmup",
                "frames",
                "finite",
            )
            summary = {key: row[key] for key in fields}
            summary.update({key: round(float(value), 8) for key, value in metrics.items()})
            summary["frame_fps"] = round(row["env_frames_per_s"] / n, 8)
            sweep.append(summary)
            if k in SCALING:
                metadata = ("case", "controls", "particles", "device", "warp_MB", "gpu_used_MiB")
                if k:
                    metadata += ("seed", "max_abs_segment_strain", "mean_abs_segment_strain", "last_root", "last_tip")
                scaling[k].append({**summary, **{key: row[key] for key in metadata}})
            if n == 1 and k in CENTERLINES:
                write_json(out / f"{CENTERLINES[k]}-centerline.json", q[0].tolist())
            if n == 4096:
                # Keep every extreme and sample the rest by rank for a compact log-scale plot.
                ranks = np.unique(np.rint(np.geomspace(1, err.size, 1000)).astype(int))
                sampled = np.sort(err.ravel())[::-1][ranks - 1]
                if not distribution:
                    distribution = [{"rank": int(rank)} for rank in ranks]
                for point, value in zip(distribution, sampled, strict=True):
                    point["i4h_pct" if not k else f"vbd{k}_pct"] = round(float(value), 8)
                world, edge = np.unravel_index(err.argmax(), err.shape)
                large.append(
                    {
                        **summary,
                        "segments": err.size,
                        "p99_pct": round(float(np.percentile(err, 99)), 8),
                        "above_1_pct": int((err > 1).sum()),
                        "above_10_pct": int((err > 10).sum()),
                        "catheters_above_10_pct": int((err.max(axis=1) > 10).sum()),
                        "worst_world_zero_based": world,
                        "worst_segment_one_based": edge + 1,
                        "worst_length_mm": round(1000 * lengths[world, edge], 6),
                    }
                )
    for k, name in SCALING.items():
        write_json(out / f"{name}-aorta.json", scaling[k])
    write_csv(out / "catheter-sweep.csv", sweep)
    write_csv(out / "large-batch.csv", large)
    write_csv(out / "segment-ranks.csv", distribution)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--runs", type=Path, help="directory for individual runs (default OUT/runs)")
    parser.add_argument("--summarize-only", action="store_true", help="rebuild tables from existing individual runs")
    parser.add_argument("--one", type=int, nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = args.runs or args.out / "runs"
    if args.one:
        measure_one(runs, *args.one)
        return
    if not args.summarize_only:
        for n in BATCHES:
            for k in COUNTS.get(n, SCALING):
                print(f"{n} environments, " + (f"{k} VBD iterations" if k else "i4h direct"), flush=True)
                subprocess.run(
                    [sys.executable, __file__, str(args.out), "--runs", str(runs), "--one", str(n), str(k)], check=True
                )
    summarize(runs, args.out)


if __name__ == "__main__":
    main()
