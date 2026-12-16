# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Redraw the two validation figures from saved evidence, without importing a simulator."""

from itertools import combinations

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon, Rectangle

from .core import PATHS, V, read, require

INK, MUTED, GRID = "#172f43", "#455e73", "#d9e2e9"
BLUE, TEAL, RUST = "#1465a4", "#007c70", "#ae491e"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
)


def style(ax, axis):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=6)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=155, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return path


def draw_setup(ax):
    ax.set(xlim=(0, 10), ylim=(0, 10), aspect="equal")
    ax.axis("off")
    ax.add_patch(Rectangle((0.55, 8.3), 6.3, 0.27, facecolor=INK))
    for x in np.linspace(0.65, 6.45, 12):
        ax.plot([x, x + 0.28], [8.57, 8.9], color=MUTED, lw=1)
    ax.text(3.7, 9.18, "Fixed top surface", ha="center", fontsize=10)
    # Schematic deformation, with the centre of the underside lifted by the probe.
    x = np.linspace(0.74, 6.66, 5)
    y = 5.15 + 0.72 * np.exp(-(((x - 3.7) / 1.46) ** 2))
    ax.add_patch(Polygon([(0.74, 8.3), *zip(x, y), (6.66, 8.3)], facecolor="#d5e7f6", edgecolor=BLUE, lw=1.4))
    for j in range(4):
        low = 8.3 + (y - 8.3) * j / 4
        high = 8.3 + (y - 8.3) * (j + 1) / 4
        ax.plot(x, high, color=BLUE, lw=0.72, alpha=0.65)
        for i in range(4):
            ax.plot([x[i], x[i + 1], x[i + 1]], [low[i], high[i + 1], low[i + 1]], color=BLUE, lw=0.55, alpha=0.56)
    ax.text(7.05, 6.88, "Soft\nblock", va="center", color=BLUE, weight="bold")
    ax.add_patch(Rectangle((3.26, 0.81), 0.88, 2.51, facecolor="#dfe6ec", edgecolor=MUTED))
    ax.add_patch(Circle((3.7, 4.42), 1.45, facecolor="#a2dacd", edgecolor=TEAL, lw=1.8))
    ax.text(3.7, 4.42, "Probe", ha="center", va="center", color=INK, weight="bold")
    for x0, lo, hi, col, label in [(1.72, 1.25, 3.74, TEAL, "Lift"), (5.8, 4.9, 2.4, RUST, "Reaction\nforce")]:
        ax.annotate("", (x0, hi), (x0, lo), arrowprops=dict(arrowstyle="-|>", lw=2.4, color=col, mutation_scale=14))
        ax.text(
            x0 + (0.36 if col == RUST else -0.36),
            (lo + hi) / 2,
            label,
            ha="left" if col == RUST else "right",
            va="center",
            color=col,
            weight="bold",
        )
    ax.text(3.7, 0.28, "Spring-supported holder", ha="center", color=MUTED, fontsize=9)


def probe_plot(folder):
    matrix = read(folder / "raw/matrix.json")
    fig, (sketch, ax) = plt.subplots(1, 2, figsize=(11.8, 4.9), gridspec_kw={"width_ratios": [0.78, 1.22]})
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.16, top=0.76, wspace=0.14)
    fig.text(0.034, 0.942, "Probe pressing into tissue", size=15, weight="bold")
    fig.text(0.034, 0.868, "Side view  ·  schematic", color=MUTED)
    fig.text(0.463, 0.942, "Force change when the timestep is halved", size=15, weight="bold")
    draw_setup(sketch)
    xs = np.array([row["relative_change"] for row in matrix]) * 100
    y = np.arange(len(xs))
    style(ax, "x")
    ax.axvspan(0, 5, color="#ecf6f0", zorder=0)
    limit = ax.axvline(5, ls="--", color=RUST, lw=1.45, label="5% limit")
    span = max(xs.max(), 5)
    bars = []
    for j, (name, color) in enumerate((("4 × 4 × 4 grid", BLUE), ("3 × 3 × 3 grid", TEAL))):
        values = xs[:, j]
        bar = ax.barh(y + (j - 0.5) * 0.33, values, height=0.27, color=color, label=name)
        bars.append(bar)
        ax.bar_label(bar, labels=[f"{v:.2f}%" for v in values], padding=4, fontsize=9, color=color)
    ax.set_yticks(y, [f"{r['iterations']} / {r['contact_iterations']}" for r in matrix])
    ax.set_ylim(len(xs) - 0.53, -0.54)
    ax.set_xlim(0, span * 1.19)
    ax.set_xlabel("Absolute change in mean normal force (%)", labelpad=9)
    ax.set_ylabel("Tissue sweeps / contact updates", labelpad=9)
    ax.legend(
        handles=[*bars, limit],
        loc="lower center",
        bbox_to_anchor=(0.50, 1.02),
        ncol=3,
        frameon=False,
        fontsize=9.5,
        handlelength=1.7,
        columnspacing=1.55,
    )
    return save(fig, folder / "figures/probe-convergence.png")


def spread_by_frame(folder, mode):
    q = []
    for trial in range(1, 11):
        with np.load(folder / f"{mode}-{trial:02}/arrays.npz") as arrays:
            checkpoints = arrays["checkpoint_frames"]
            q.append(arrays["vessel_q"])
    # Compare corresponding nodes at the same checkpoint within a mode.
    values = np.maximum.reduce([np.linalg.norm(a - b, axis=-1).max(axis=(1, 2)) for a, b in combinations(q, 2)])
    return checkpoints, values


def vessel_plot(folder, raw):
    info = read(raw / "summary.json")["modes"]
    results = read(folder / "criterion-check.json")
    limit = results["peak_criterion"]["atol"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.4, 5.3))
    fig.subplots_adjust(left=0.153, right=0.972, bottom=0.17, top=0.77, wspace=0.30)
    fig.text(0.033, 0.94, "Regional peak displacement", size=15, weight="bold")
    fig.text(0.033, 0.875, "Largest difference between runs in each region", color=MUTED)
    fig.text(0.615, 0.94, "Same node at the same time", size=15, weight="bold")
    fig.text(0.615, 0.875, "Largest separation across all nodes and pairs of runs", color=MUTED)
    style(left, "x")
    style(right, "y")
    names = ["unassigned", "branch_0", "branch_1", "branch_2"]
    y = np.arange(8)
    for j, (mode, label, color, marker) in enumerate(
        (("captured", "CUDA graph", BLUE, "o"), ("eager", "Eager", TEAL, "D"))
    ):
        spreads = np.array([info[mode]["region_ranges"][k]["spread"] for k in names]).ravel()
        yy = y + (j - 0.5) * 0.29
        left.hlines(yy, 0, spreads, color=color, lw=2)
        left.scatter(spreads, yy, color=color, s=32, marker=marker, clip_on=False)
        frames, delta = spread_by_frame(raw, mode)
        reported = results["modes"][mode]["largest_sampled_node_separation"]["distance"]
        require(
            np.isclose(delta.max(), reported, rtol=1e-6, atol=1e-10), "Saved positions disagree with the vessel report"
        )
        right.plot(
            frames,
            delta,
            marker=marker,
            markersize=6,
            lw=2,
            color=color,
            label=label,
            linestyle="--" if j else "-",
            markeredgecolor="white",
            markeredgewidth=0.7,
        )
    left.axvline(limit, color=RUST, ls="--", lw=1.5)
    left.set_yticks(
        y, [f"{label}  ·  {i}" for label in ["Other branches", "Branch 0", "Branch 1", "Branch 2"] for i in (0, 1)]
    )
    left.set_ylim(7.55, -0.55)
    left.set_xlim(0, max(limit * 1.08, left.get_xlim()[1]))
    left.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5))
    left.set_xlabel("Peak difference (scene units)", labelpad=9)
    right.set_xlabel("Simulation step", labelpad=9)
    right.set_ylabel("Separation (scene units)", labelpad=8)
    right.set_xticks(frames[::2])
    right.set_ylim(bottom=0)
    right.margins(x=0.03, y=0.13)
    handles, labels = right.get_legend_handles_labels()
    fig.legend(
        [*handles, Line2D([], [], color=RUST, ls="--")],
        [*labels, "0.001 limit for regional peaks only"],
        loc="upper center",
        bbox_to_anchor=(0.52, 0.08),
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    return save(fig, folder / "figures/vessel-repeatability.png")


if __name__ == "__main__":
    d = V / PATHS["repeatability"]
    raw = d / "raw/current"
    probe_plot(V / PATHS["probe"])
    vessel_plot(d, raw if raw.exists() else d / "raw/2026-12-09")
