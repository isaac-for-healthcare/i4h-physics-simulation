# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare gravity-only positions and map vertical displacement relative to FEBio."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from render_setup import REPRO, SOURCES, STUDY, boundary_faces, front_surface

SCHEDULES = [(8, 8), (8, 40), (20, 8), (20, 40)]
FITS = {"Newton VBD": "vbd", "FEBio": "febio", "SOFA": "sofa"}
INK = "#153046"
MUTED = "#415c70"


def pack_runs(runs, output):
    """Retain the original surface coordinates, settling checks and configuration for each run."""
    arrays = {}
    for steps, iters in SCHEDULES:
        folder = runs / f"newton_vbd_gravity-{steps}-{iters}"
        prefix = f"s{steps}_i{iters}_"
        with np.load(folder / "test_0.npz") as trial:
            for key in ("x", "x0", "settle_motion", "steady_motion"):
                arrays[prefix + key] = trial[key]
        arrays[prefix + "config_yaml"] = (folder / "config.yaml").read_text()
    np.savez_compressed(output, **arrays)


def positions(data, rest, prefix=""):
    """Read final state zero in mm, keeping the original marker correspondence."""
    for key in ("ok", "settle_motion", "steady_motion"):
        if prefix + key in data:
            value = data[prefix + key]
            if not (bool(value) if key == "ok" else 0 <= float(value) < 1e-4):
                raise ValueError(f"Failed gravity state check for {prefix}{key}")
    if not np.allclose(data[prefix + "x0"] * 1000, rest, rtol=0, atol=1e-4):
        raise ValueError("Unexpected rest positions or marker order")
    final = data[prefix + "x"].astype(float) * 1000
    if final.shape != rest.shape or not np.isfinite(final).all():
        raise ValueError("Invalid surface positions")
    return final


def plot(rest, faces, free, panels, destination):
    # Project along +z, with +x to the right, on one common undeformed mesh.
    visible, _ = front_surface(rest, faces)
    edges = np.concatenate([visible[:, [0, 1]], visible[:, [1, 2]], visible[:, [2, 0]]])
    edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    cmap = LinearSegmentedColormap.from_list(
        "sag", ["#1a4480", "#2874ac", "#80b8d9", "#eef3f6", "#f4c18c", "#d96339", "#9c2d26"], N=257
    )
    norm = Normalize(-9, 9)
    fig = plt.figure(figsize=(13, 5.95), facecolor="white")

    def title(x, y, text, size=11, weight="normal", color=INK, ha="left"):
        fig.text(x, y, text, ha=ha, va="center", color=color, fontsize=size, fontweight=weight)

    def rule(x1, x2, y1, y2):
        fig.add_artist(Line2D([x1, x2], [y1, y2], color="#d5e0e7", lw=1))

    title(0.04, 0.94, "How much does each region sag under gravity?", 18.6, "bold")
    title(
        0.04,
        0.877,
        "Difference in downward movement relative to FEBio, mapped onto the original mesh. "
        "Settings show substeps × iterations.",
        color=MUTED,
    )
    rule(0.04, 0.96, 0.831, 0.831)
    for mid in (0.342, 0.658):
        rule(mid, mid, 0.286, 0.804)
    for j, (label, sag) in enumerate(panels):
        cx = 0.184 + j * 0.316
        title(cx, 0.769, label, 13.4, "bold", ha="center")
        ax = fig.add_axes([cx - 0.157, 0.352, 0.314, 0.365])
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(-139, 139)
        ax.set_ylim(-84, 84)
        colors = cmap(norm(sag[visible].mean(axis=1)))
        ax.add_collection(
            PolyCollection(rest[visible, :2], facecolors=colors, edgecolors="face", linewidths=0.65)
        )
        ax.add_collection(
            LineCollection(
                rest[edges[counts == 1], :2], colors="#476577", linewidths=1.6, alpha=0.62, zorder=0
            )
        )
        ax.plot([0, 0], [-71, 71], color="#46616f", lw=1.1, ls=(0, (3, 3)), alpha=0.7)
        for side in (-1, 1):
            mean = sag[free & (rest[:, 0] * side > 0)].mean()
            title(cx + side * 0.066, 0.317, f"{mean:+.2f} mm", 12.5, "bold", ha="center")
    bar = fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        cax=fig.add_axes([0.255, 0.155, 0.49, 0.028]),
        orientation="horizontal",
        ticks=np.arange(-9, 10, 3),
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=10, labelcolor=MUTED, pad=5)
    bar.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if not v else f"{v:+.0f}"))
    title(0.23, 0.17, "Less sag", 11.5, "bold", "#1a558c", ha="right")
    title(0.77, 0.17, "More sag", 11.5, "bold", "#a63c24")
    title(
        0.5,
        0.252,
        "Numbers show the mean difference across free markers on each side of the dashed line.",
        10.6,
        color=MUTED,
        ha="center",
    )
    title(
        0.5,
        0.041,
        "Vertical displacement relative to FEBio (mm)   ·   Dashed line marks x = 0   ·   View from +z",
        10.4,
        color=MUTED,
        ha="center",
    )
    fig.savefig(destination, facecolor="white", dpi=123)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="Directory containing fresh newton_vbd_gravity-* runs")
    parser.add_argument("--output", type=Path, required=True, help="Directory for the CSV and map")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    archive = STUDY / "raw/gravity-vbd.npz"
    if args.runs:
        archive = args.output / archive.name
        pack_runs(args.runs, archive)

    protocol = json.loads((REPRO / "data/protocol.json").read_text())
    with np.load(REPRO / "data/liver_ref_h12.npz") as mesh:
        faces = boundary_faces(mesh)
        rest = mesh["points"][protocol["surface"]] * 1000
    if not np.array_equal(np.unique(faces), protocol["surface"]):
        raise ValueError("Surface and marker IDs differ")
    free = np.ones(len(rest), dtype=bool)
    free[protocol["pinned"]] = False

    refs, fits, sweep = {}, {}, {}
    for name, fit in FITS.items():
        with np.load(SOURCES[name] / "test_0.npz") as ref, np.load(
            STUDY / "raw" / fit / "test_0.npz"
        ) as trial:
            refs[name] = positions(ref, rest)
            fits[name] = positions(trial, rest)
    with np.load(archive) as data:
        for steps, iters in SCHEDULES:
            sweep[steps, iters] = positions(data, rest, f"s{steps}_i{iters}_")

    with (args.output / "gravity-comparisons.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["series", "solver", "substeps", "iterations", "reference", "rms_mm", "max_mm"])

        def record(series, solver, steps, iters, xyz, ref):
            distance = np.linalg.norm(xyz - refs[ref], axis=1)
            writer.writerow(
                [series, solver, steps, iters, ref, np.sqrt(np.mean(distance**2)), distance.max()]
            )

        for name, xyz in fits.items():
            record("pair", "i4h PBD", 8, 8, xyz, name)
        for a, b in combinations(refs, 2):
            steps, iters = (20, 40) if a == "Newton VBD" else ("", "")
            record("pair", a, steps, iters, refs[a], b)
        for (steps, iters), xyz in sweep.items():
            record("schedule", "Newton VBD", steps, iters, xyz, "FEBio")

    # The common rest height cancels. Positive differences mean more downward motion.
    febio_y = refs["FEBio"][:, 1]
    panels = [
        ("i4h PBD  ·  8 × 8", febio_y - fits["FEBio"][:, 1]),
        ("Newton VBD  ·  8 × 8", febio_y - sweep[8, 8][:, 1]),
        ("Newton VBD  ·  20 × 40", febio_y - refs["Newton VBD"][:, 1]),
    ]
    plot(rest, faces, free, panels, args.output / "gravity-comparison.png")


if __name__ == "__main__":
    main()
