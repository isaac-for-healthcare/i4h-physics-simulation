# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render the liver parity heatmap from the selected per-state errors."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle

STUDY = Path(__file__).resolve().parents[2]


def plot(source, destination):
    with source.open(newline="") as stream:
        data = {(row["reference"], int(row["state"])): row for row in csv.DictReader(stream)}

    fig = plt.figure(figsize=(12.2, 9.4), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1220)
    ax.set_ylim(940, 0)
    ax.axis("off")
    ink = "#122F43"
    muted = "#475F70"
    blue = "#075B69"

    def text(x, y, s, size=12, weight="normal", c=ink, align="left"):
        return ax.text(x, y, s, ha=align, va="center", fontsize=size, fontweight=weight, color=c)

    def column(i):
        # Separate the four held-out loads from the calibration columns.
        return 226 + 106 * i + 21 * (i >= 5)

    cm = LinearSegmentedColormap.from_list("errors", ["#f3f7f9", "#d2e8eb", "#92c6cf", "#216e81", "#104e66"])
    text(33, 41, "Liver deformation errors by loading state", 22, "bold")
    text(
        33,
        78,
        "i4h PBD against three archived simulations. All errors are in millimetres. Lower is better.",
        12.5,
        c=muted,
    )
    for i, j, t in [(0, 4, "Used to select gains"), (5, 8, "Held out for evaluation")]:
        text((column(i) + column(j) + 100) / 2, 119, t, 12, "bold", blue, "center")
        ax.plot([column(i), column(j) + 100], [138, 138], lw=1.6, color="#7aa1a9")
    for i in range(9):
        text(column(i) + 50, 162, "Gravity" if i == 0 else f"Patch {i}", 11.5, "bold", ink, "center")
    groups = [
        ("rms_mm", "Position RMS error"),
        ("max_mm", "Maximum position error"),
        ("increment_rms_mm", "Incremental displacement RMS error"),
        ("increment_max_mm", "Maximum incremental displacement error"),
    ]
    for g, (key, title) in enumerate(groups):
        y = 204 + g * 163
        peak = max(float(row[key]) for row in data.values() if row[key])
        text(34, y, title, 13, "bold")
        text(1195, y, f"Peak  {peak:.3f} mm", 11.5, "bold", muted, "right")
        for j, ref in enumerate(["Newton VBD", "FEBio", "SOFA"]):
            yy = y + 36 + j * 37
            text(35, yy, ref, 11.5)
            values = [data[ref, i][key] for i in range(9)]
            row_peak = max(float(v) for v in values if v)
            for i, v in enumerate(values):
                pct = float(v) / peak if v and peak else 0
                color = cm(pct) if v else "#f5f6f7"
                ax.add_patch(
                    FancyBboxPatch(
                        (column(i), yy - 16),
                        100,
                        33,
                        boxstyle="round,pad=0,rounding_size=3",
                        edgecolor="none",
                        facecolor=color,
                    )
                )
                text(
                    column(i) + 50,
                    yy,
                    f"{float(v):.3f}" if v else "—",
                    11.7,
                    "bold" if v and float(v) == row_peak else "normal",
                    ("#ffffff" if pct > 0.660 else ink) if v else "#6d7e87",
                    "center",
                )
    text(34, 854, "Error scale", 11.5, "bold", muted)
    for n in range(250):
        ax.add_patch(Rectangle((222 + n, 847), 1.2, 14, color=cm(n / 249), lw=0))
    text(210, 854, "0 mm", 10, c=muted, align="right")
    text(484, 854, "Peak", 10, c=muted)
    text(
        1195,
        854,
        "Each metric has its own scale. Bold marks the largest error in each row.",
        11,
        c=muted,
        align="right",
    )
    ax.plot([34, 1195], [881, 881], lw=1, color="#dae4e9")
    text(
        34,
        906,
        "Additional displacement is measured from each solver’s gravity equilibrium, excluding pinned and driven markers.",
        11.4,
        c=muted,
    )
    fig.savefig(destination, dpi=130, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=STUDY / "raw/liver-parity-by-state.csv")
    parser.add_argument("--output", type=Path, default=STUDY / "figures/liver-parity.png")
    args = parser.parse_args()
    plot(args.input, args.output)
