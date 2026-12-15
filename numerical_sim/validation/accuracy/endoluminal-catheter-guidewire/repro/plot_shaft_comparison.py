# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plot the report's rounded shaft forces without rerunning physics or reconstructing force curves."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPORT = Path(__file__).resolve().parents[3] / "parity/endoluminal-guidewire-bending/REPORT.md"


def main():
    section = REPORT.read_text().split("## Shaft bending\n", 1)[1].split("\n## ", 1)[0]
    rows = []
    for line in section.splitlines():
        if not line.startswith("| "):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if cells[0] == "Instrument" or cells[0].startswith("---"):
            continue
        rows.append((cells[0], *map(float, cells[1:])))
    if not rows or not np.isfinite([row[1:] for row in rows]).all():
        raise ValueError("Report must contain finite reporting-point forces")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    solvers = (("i4h RodDirect", "#006d77"), ("SOFA", "#bd4916"), ("Newton VBD", "#5364a8"))
    for ax, displacement, title in zip(axes, (4.407, 4.0), ("Guidewire shafts", "Catheter shafts")):
        selected = [row for row in rows if row[1] == displacement]
        if not selected:
            raise ValueError(f"No report rows at displacement {displacement} mm")
        y = np.arange(len(selected))
        for index, (label, color) in enumerate(solvers):
            bars = ax.barh(y + (index - 1) * .23, [row[index + 2] for row in selected],
                           height=.21, label=label, color=color)
            ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=8)
        names = [row[0].replace(" Extra Stiff", "\nExtra Stiff").replace(" 4 Fr", "\n4 Fr")
                 .replace(" 5 Fr", "\n5 Fr") for row in selected]
        ax.set_yticks(y, names)
        ax.invert_yaxis()
        ax.set_title(f"{title}\nMidpoint displacement: {displacement:g} mm", loc="left", fontsize=12)
        ax.set_xlabel("Nose reaction force (N)")
        ax.set_xlim(0, max(max(row[2:]) for row in selected) * 1.24)
        ax.grid(axis="x", alpha=.15)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, loc="upper right")
    fig.suptitle("Three-point shaft bending: i4h, SOFA and Newton VBD", fontsize=15)
    fig.supxlabel("Rounded forces from the report table; solver comparison for matched material inputs.", fontsize=9)
    output = REPORT.parent / "figures/shaft-solver-comparison.png"
    fig.savefig(output, dpi=190, facecolor="white")
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
