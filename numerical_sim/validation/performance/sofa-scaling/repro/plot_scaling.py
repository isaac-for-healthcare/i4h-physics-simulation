# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the three-solver scaling figures from the timing files and final centerlines in raw/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker

SCENES = {"aorta": "Catheter in the aorta", "tissue": "Gallbladder tissue and instruments"}
SOLVERS = {
    "i4h": ("i4h · GPU", "#1b64b0", "o"),
    "vbd": ("Newton VBD · GPU", "#007b64", "s"),
    "sofa": ("SOFA · CPU", "#c44c20", "^"),
}
INK, MUTED, GRID, SURFACE = "#17293c", "#506071", "#dbe2e9", "#ffffff"


def load(path: Path) -> dict[int, dict]:
    rows = json.loads(path.read_text())
    if not all(row["finite"] for row in rows):
        raise ValueError(f"Non-finite positions in {path}")
    return {row["envs"]: row for row in rows}


def axes(ax, counts, title, ylabel):
    ax.set_xscale("log", base=2)
    ax.set_xticks(counts, [f"{n:,}" for n in counts])
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    ax.grid(axis="y", which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0, pad=6, which="both")
    ax.set_xlabel("Parallel environments", color=MUTED, fontsize=10, labelpad=8)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=10, labelpad=7)
    ax.set_title(title, color=INK, fontsize=12, loc="left", weight="bold", pad=14)
    ax.margins(x=0.04, y=0.12)


def save(fig, path: Path):
    fig.savefig(path, format="svg", facecolor=SURFACE, metadata={"Date": None}, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")


def plot_scene(data, scene, out):
    for metric in ("throughput", "frame-rate"):
        fig, ax = plt.subplots(figsize=(8.2, 4.35))
        throughput = metric == "throughput"
        title = "Total throughput" if throughput else "Frame rate per environment"
        ylabel = "Environment frames/s" if throughput else "Frames/s per environment"
        axes(ax, sorted(data["i4h"]), f"{SCENES[scene]}  ·  {title}", ylabel)
        if not throughput:
            for fps in (60, 30):
                ax.axhline(fps, color=MUTED, linewidth=0.9, linestyle=(0, (4, 3)), zorder=0)
                ax.annotate(
                    f"{fps} fps",
                    (1, fps),
                    xycoords=("axes fraction", "data"),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                    color=MUTED,
                    fontsize=9,
                )
        for key, (label, color, marker) in SOLVERS.items():
            xs = sorted(data[key])
            rows = [data[key][n] for n in xs]
            ys = [r["env_frames_per_s"] if throughput else 1e3 / r["frame_ms_p50"] for r in rows]
            ax.plot(
                xs,
                ys,
                color=color,
                linewidth=2,
                marker=marker,
                markersize=7,
                markeredgecolor=SURFACE,
                markeredgewidth=1,
                label=label,
            )
        ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=3)
        save(fig, out / f"{scene}-{metric}.svg")


def plot_ratios(results, out):
    fig, panels = plt.subplots(1, 2, figsize=(11.6, 3.65))
    fig.subplots_adjust(wspace=0.27)
    for ax, key, title in zip(panels, ("vbd", "sofa"), ("i4h / Newton VBD", "i4h / SOFA"), strict=True):
        axes(ax, sorted(results["aorta"][key]), title, "Throughput ratio")
        ax.axhline(1, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        for (scene, data), color, marker in zip(results.items(), ("#245fa6", "#894d9e"), ("o", "D"), strict=True):
            xs = sorted(set(data["i4h"]) & set(data[key]))
            ys = [data["i4h"][n]["env_frames_per_s"] / data[key][n]["env_frames_per_s"] for n in xs]
            ax.plot(xs, ys, color=color, marker=marker, linewidth=2, markersize=6, label=SCENES[scene])
        ax.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1, 2, 5), numticks=12))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}×"))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    fig.legend(
        *panels[0].get_legend_handles_labels(),
        frameon=False,
        fontsize=10,
        labelcolor=INK,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.06),
        ncol=2,
    )
    save(fig, out / "speedup.svg")


def plot_centerlines(results, out):
    """Single-world end positions in the enlarged scene's coordinates."""
    import numpy as np

    fig, (ax, profile) = plt.subplots(2, 1, figsize=(8.4, 5.6), gridspec_kw={"height_ratios": [1.2, 1]})
    fig.subplots_adjust(hspace=0.75)
    ax.set_title(
        "Catheter position after 2 s  ·  Side view near the guide exit",
        loc="left",
        color=INK,
        weight="bold",
        fontsize=12,
        pad=10,
    )
    ax.axvspan(5.8, 6.35, color="#e9edf1")
    ax.text(6.075, 0.63, "Guide", color=MUTED, ha="center", fontsize=9)
    ax.set(xlim=(5.8, 10.2), ylim=(0.15, 1.27), xlabel="x (m)", ylabel="z (m)")
    ax.set_aspect("equal", adjustable="box")
    profile.set_title(
        "Segment length along the full catheter", loc="left", color=INK, weight="bold", fontsize=12, pad=10
    )
    profile.set(xlim=(1, 191), ylim=(0, 57), xlabel="Segment from root to tip", ylabel="Length (mm)")
    profile.set_xticks([1, 32, 64, 96, 128, 160, 191])
    profile.set_yticks([0, 10, 20, 30, 40, 50])
    for key in ("i4h", "vbd"):
        q = np.asarray(json.loads((results / f"{key}-centerline.json").read_text()))
        label, color, marker = SOLVERS[key]
        ls = "-" if key == "i4h" else "--"
        ax.plot(q[:, 0], q[:, 2], ls=ls, color=color, linewidth=2.5, clip_on=True)
        ax.plot(q[-1, 0], q[-1, 2], marker=marker, ms=6, color=color)
        ax.annotate(
            label.split(" ·")[0] + " tip",
            q[-1, [0, 2]],
            xytext=(10, 4) if key == "vbd" else (-12, -6),
            textcoords="offset points",
            color=color,
            ha="left" if key == "vbd" else "right",
            va="bottom" if key == "vbd" else "top",
            fontsize=10,
            weight="bold",
        )
        lengths = 1000 * np.linalg.norm(np.diff(q, axis=0), axis=1)
        profile.plot(np.arange(1, len(q)), lengths, color=color, ls=ls, linewidth=2, label=label.split(" ·")[0])
    profile.legend(frameon=False, ncol=2, loc="lower left", fontsize=9)
    for panel in (ax, profile):
        panel.set_axisbelow(True)
        panel.spines[["top", "right"]].set_visible(False)
        panel.spines[["left", "bottom"]].set_color(GRID)
        panel.grid(axis="y", color=GRID, linewidth=0.7)
        panel.tick_params(colors=MUTED, labelsize=9, length=0, pad=5)
        panel.xaxis.label.set_color(MUTED)
        panel.yaxis.label.set_color(MUTED)
    save(fig, out / "aorta-centerlines.svg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "i4h-scaling", "font.family": "DejaVu Sans"})
    results = {}
    for scene in SCENES:
        results[scene] = {key: load(args.results / f"{key}-{scene}.json") for key in SOLVERS}
        plot_scene(results[scene], scene, args.out)
    plot_ratios(results, args.out)
    plot_centerlines(args.results, args.out)


if __name__ == "__main__":
    main()
