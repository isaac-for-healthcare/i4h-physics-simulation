# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the iteration and shape comparisons from the catheter benchmark summaries."""

import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, NullLocator

ink = "#122F43"
gray = "#4B6273"
blue = "#006E9B"
red = "#B44D1A"
green = "#007865"
grid = "#DAE4E9"
STYLE = {
    "font.family": "DejaVu Sans",
    "text.color": ink,
    "axes.labelcolor": gray,
    "xtick.color": gray,
    "ytick.color": gray,
    "axes.titlecolor": ink,
}


def axes_style(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=grid, linewidth=0.9)
    ax.tick_params(which="both", length=0, pad=6, labelsize=10)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_locator(NullLocator())


def plot_iterations(n, rows, out, save):
    selected = [r for r in rows if r["envs"] == n]
    if selected[0]["simulator"] != "i4h":
        raise ValueError("Expected the direct solve as the first row")
    ref, vv = selected[0], selected[1:]
    x = np.array([r["iterations"] for r in vv])
    ticks = [k for k in x if (k & (k - 1)) == 0]
    fig, (a, b) = plt.subplots(2, 1, figsize=(11.2, 7.0), gridspec_kw={"height_ratios": [1.32, 1]}, sharex=True)
    fig.subplots_adjust(left=0.09, right=0.803, top=0.785, bottom=0.155, hspace=0.37)
    fig.text(0.03, 0.94, "Catheter segment error and simulation speed", fontsize=19, weight="bold")
    fig.text(
        0.03,
        0.895,
        ("One catheter" if n == 1 else f"{n:,} parallel catheters")
        + "   /   8 substeps per frame   /   2 seconds of scripted navigation",
        color=gray,
        fontsize=11,
    )
    for ax in (a, b):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlim(2**-0.14, x.max() * 2**0.14)
        axes_style(ax)
    a.set_title(
        "Absolute segment-length deviation at the final frame (%)", loc="left", pad=12, fontsize=12, weight="bold"
    )
    for field, col, mark, nm in [("max_pct", red, "s", "worst"), ("mean_pct", blue, "o", "mean")]:
        y = [r[field] for r in vv]
        a.plot(
            x, y, marker=mark, ms=6, lw=2.2, color=col, markeredgecolor="white", markeredgewidth=0.8, label="VBD " + nm
        )
        a.axhline(ref[field], color=col, ls=(0, (4, 3)), linewidth=1.3, alpha=0.88)
        a.annotate(
            f"i4h {nm}  {ref[field]:.4f}%",
            (1, ref[field]),
            xycoords=("axes fraction", "data"),
            textcoords="offset points",
            xytext=(9, 0),
            va="center",
            color=col,
            fontsize=10,
            weight="bold",
        )
    if 112 in x:
        a.annotate(
            "112 iterations",
            xy=(112, next(r["mean_pct"] for r in vv if r["iterations"] == 112)),
            xytext=(-62, 8 if n == 64 else -7),
            textcoords="offset points",
            ha="right",
            va="center",
            color=blue,
            fontsize=9.5,
            weight="bold",
            arrowprops=dict(arrowstyle="-", color=blue, lw=0.9, shrinkB=4),
        )
    if 160 in x:
        a.annotate(
            "160 iterations",
            xy=(160, next(r["max_pct"] for r in vv if r["iterations"] == 160)),
            xytext=(24, 2),
            textcoords="offset points",
            ha="left",
            va="center",
            color=red,
            fontsize=9.5,
            weight="bold",
            arrowprops=dict(arrowstyle="-", color=red, lw=0.9),
        )
    a.legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.0, 1.06),
        labelcolor="linecolor",
        fontsize=10,
        handlelength=1.5,
    )
    a.set_ylim(
        min(0.005, min(r["mean_pct"] for r in selected) * 0.65), max(160, max(r["max_pct"] for r in selected) * 1.5)
    )
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    b.set_title("Frame rate per environment (fps)", loc="left", pad=12, fontsize=12, weight="bold")
    b.plot(
        x,
        [r["frame_fps"] for r in vv],
        marker="o",
        ms=6,
        lw=2.2,
        color=green,
        markeredgecolor="white",
        markeredgewidth=0.8,
    )
    for y, c, lab in [(ref["frame_fps"], green, f"i4h  {ref['frame_fps']:.1f} fps"), (60, gray, "Real time  60 fps")]:
        b.axhline(y, color=c, ls=(0, (4, 3)), linewidth=1.2)
        b.annotate(
            lab,
            (1, y),
            xycoords=("axes fraction", "data"),
            xytext=(9, 0),
            textcoords="offset points",
            va="center",
            color=c,
            fontsize=10,
            weight="bold" if c == green else "normal",
        )
    b.set_xticks(ticks, [f"{k:,}" for k in ticks])
    b.set_ylim(min(r["frame_fps"] for r in selected) * 0.67, 1240)
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    b.text(1.013, 0.96, "Newton VBD", transform=b.transAxes, fontsize=10, va="top", weight="bold", color=green)
    b.set_xlabel("Newton VBD iterations per substep", labelpad=10, fontsize=11)
    fig.text(
        0.03,
        0.025,
        "Both axes use logarithmic scales. Dashed solver references show one direct i4h solve per substep.",
        fontsize=9.5,
        color=gray,
    )
    save(fig, out / f"aorta-iterations-{n}.svg")


def plot_shapes(rows, root, out, save):
    fig, panels = plt.subplots(2, 3, figsize=(12, 5.7), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.073, right=0.973, top=0.69, bottom=0.19, hspace=0.3, wspace=0.095)
    fig.text(0.027, 0.927, "Final catheter shape at three VBD iteration counts", fontsize=19, weight="bold")
    fig.text(
        0.027,
        0.86,
        "Last 40 nodes after 2 seconds of navigation   /   One catheter   /   Enlarged scene coordinates in metres",
        fontsize=11,
        color=gray,
    )
    base = np.asarray(json.loads((root / "i4h-centerline.json").read_text()))[-40:]
    for j, k in enumerate([128, 160, 192]):
        r = next(r for r in rows if r["envs"] == 1 and r["iterations"] == k)
        p = np.asarray(json.loads((root / f"vbd{k}-centerline.json").read_text()))[-40:]
        col = red if k == 160 else green
        for i, ax in enumerate(panels[:, j]):
            dim = 2 - i
            for q, c, style, ms, w in [(base, blue, "--", 4, 1.75), (p, col, "-", 5.5, 2.1)]:
                ax.plot(q[:, 0], q[:, dim], lw=w, ls=style, color=c)
                ax.plot(q[-1, 0], q[-1, dim], marker="o", ms=ms, color=c)
            ax.set_xlim(7.87, 10.03)
            ax.set_xticks([8, 8.5, 9, 9.5, 10])
            if i == 0:
                ax.set_ylim(0.21, 0.92)
                ax.set_yticks([0.3, 0.5, 0.7, 0.9])
                ax.set_title(f"{k} iterations", color=col, weight="bold", fontsize=13, pad=24)
                ax.text(
                    0.5,
                    1.055,
                    f"Worst segment   {r['max_pct']:.2f}% deviation",
                    transform=ax.transAxes,
                    color=gray,
                    ha="center",
                    fontsize=9.5,
                )
            else:
                ax.set_ylim(-0.18, 0.53)
                ax.set_yticks([-0.1, 0.1, 0.3, 0.5])
                ax.set_xlabel("x (m)", fontsize=10)
            if not j:
                ax.set_ylabel("z (m)" if i == 0 else "y (m)", fontsize=10)
            ax.set_aspect("equal", adjustable="box")
            axes_style(ax)
            ax.tick_params(labelsize=9)
    fig.text(
        0.03,
        0.036,
        "Dashed blue = i4h      Solid line = Newton VBD      Circles mark the tip. Segment deviations use the full 3D lengths.",
        color=gray,
        fontsize=10,
    )
    save(fig, out / "aorta-tip-shapes.svg")


def plot_distribution(root, out, save):
    """The error at rank r is the smallest error among the r worst segments."""
    with (root / "segment-ranks.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    ranks = [int(row["rank"]) for row in rows]
    fig, ax = plt.subplots(figsize=(10.4, 5.85))
    fig.subplots_adjust(left=0.11, right=0.97, top=0.78, bottom=0.15)
    fig.text(0.033, 0.93, "How many segments have large errors?", fontsize=17, weight="bold")
    fig.text(0.033, 0.875, "Final frame across 4,096 catheters  ·  782,336 segments", fontsize=11, color=gray)
    for key, c, ls, name in [
        ("i4h_pct", blue, "-", "i4h · direct"),
        ("vbd1_pct", "#7952a1", "-", "VBD · 1 iteration"),
        ("vbd128_pct", green, "-", "VBD · 128 iterations"),
        ("vbd256_pct", red, "--", "VBD · 256 iterations"),
    ]:
        errors = [float(row[key]) for row in rows]
        ax.plot(errors, ranks, lw=2.1, color=c, ls=ls, label=name)
        ax.scatter(errors[0], 1, s=35, color=c, clip_on=False, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    axes_style(ax)
    ax.set_xlim(0.001, 330)
    ax.set_ylim(0.68, 1.25e6)
    ax.set_yticks([1, 10, 100, 1000, 10000, 100000, 782336])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xticks([0.001, 0.01, 0.1, 1, 10, 100], ["0.001%", "0.01%", "0.1%", "1%", "10%", "100%"])
    ax.set_ylabel("Segments at or above that error", labelpad=8, fontsize=11)
    ax.set_xlabel("Absolute deviation from segment rest length", labelpad=9, fontsize=11)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.012), ncol=4, frameon=False, fontsize=10)
    save(fig, out / "aorta-segment-distribution.svg")


def plot_study(root, out, save):
    with (root / "catheter-sweep.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("envs", "iterations"):
            row[key] = int(row[key])
        for key in ("mean_pct", "max_pct", "frame_fps"):
            row[key] = float(row[key])
    with plt.rc_context(STYLE):
        for n in (1, 64):
            plot_iterations(n, rows, out, save)
        plot_shapes(rows, root, out, save)
        plot_distribution(root, out, save)
