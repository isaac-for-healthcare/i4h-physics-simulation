# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render the liver fixture and patch 6 from the archived surface positions."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from PIL import Image

STUDY = Path(__file__).resolve().parents[2]
REPRO = STUDY / "repro"
FIGURES = STUDY / "figures"
SOURCES = {
    # All three fits selected the same gains. Show one actual i4h trial.
    "i4h PBD": STUDY / "raw/vbd",
    "Newton VBD": REPRO / "results/newton_vbd_s20i40_h12",
    "FEBio": REPRO / "results/febio_neohookean_h12",
    "SOFA": REPRO / "results/sofa_neohookean_h12",
}
INK = "#142f43"
MUTED = "#476070"
TEAL = "#006d74"
OCHRE = "#97480e"
# Orthographic view from negative z. Keep gravity vertical, converting m to mm.
VIEW = np.array([-1000.0, 1000.0, -1000.0])
CMAP = LinearSegmentedColormap.from_list(
    "movement", ["#253255", "#24558a", "#167e96", "#20ac9a", "#87cc81", "#f5dc64", "#ff9940", "#d83f2d"]
)
NORM = Normalize(0, 20)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def boundary_faces(mesh):
    """Keep tetrahedron faces with a single owner and wind them outwards."""
    t = mesh["tets"]
    faces = np.concatenate([np.roll(t, i, axis=1) for i in range(4)])
    _, first, count = np.unique(np.sort(faces[:, :3], axis=1), axis=0, return_index=True, return_counts=True)
    faces = faces[first[count == 1]]
    a, b, c, interior = mesh["points"][faces].transpose(1, 0, 2)
    inward = (np.cross(b - a, c - a) * (interior - a)).sum(axis=1) > 0
    faces[inward, :3] = faces[inward, 2::-1]
    return faces[:, :3]


def front_surface(points, faces):
    tri = points[faces]
    a, b, c = tri.transpose(1, 0, 2)
    n = unit(np.cross(b - a, c - a))
    # Far faces are drawn first. All panels use the same orthographic camera.
    order = np.argsort(tri[:, :, 2].mean(axis=1))
    order = order[n[order, 2] > 0]
    return faces[order], n[order]


def outline(ax, points, faces, color):
    visible, _ = front_surface(points, faces)
    edges = np.concatenate([visible[:, [0, 1]], visible[:, [1, 2]], visible[:, [2, 0]]])
    edges, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    ax.add_collection(LineCollection(points[edges[count == 1], :2], colors=color, linewidths=1.0, zorder=0))


def geometry(ax, points, faces, pinned, patch, mesh_lines=True):
    visible, normals = front_surface(points, faces)
    # Colour each face by the majority of its vertices and mark the nodes.
    fixed = np.isin(visible, pinned).sum(axis=1) >= 2
    driven = np.isin(visible, patch).sum(axis=1) >= 2
    c = np.array([[0.74, 0.285, 0.244], [0.04, 0.53, 0.54], [1.0, 0.71, 0.12]])
    base = c[np.where(fixed, 1, np.where(driven, 2, 0))]
    light = unit(np.array([-0.45, 0.65, 0.78]))
    intensity = np.clip(normals @ light, 0, 1)
    spec = np.clip(normals @ unit(light + [0, 0, 1]), 0, 1) ** 18
    colors = np.clip(base * (0.55 + 0.61 * intensity[:, None]) + 0.14 * spec[:, None], 0, 1)
    ax.add_collection(
        PolyCollection(
            points[visible, :2],
            facecolors=colors,
            edgecolors="#472c344d" if mesh_lines else "face",
            linewidths=0.31 if mesh_lines else 0.7,
        )
    )
    for ids, fill, edge, size in [(pinned, "#8de3d7", "#075f68", 5), (patch, "#ffe370", "#773605", 13)]:
        if len(ids) == 0:
            continue
        show = np.intersect1d(ids, visible.ravel())
        ax.scatter(*points[show, :2].T, s=size, c=fill, edgecolors=edge, lw=0.38, zorder=2)


def canvas(ax):
    ax.set_aspect("equal")
    ax.set_xlim(-160, 160)
    ax.set_ylim(-128, 106)
    ax.axis("off")


def scale(ax):
    ax.plot([-138, -88], [-106, -106], color=INK, lw=2)
    ax.vlines([-138, -88], -109, -103, color=INK, lw=1.4)
    ax.text(-113, -99, "50 mm", ha="center", fontsize=10, color=INK)


def setup(rest, settled, faces, pinned, patch, u):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.6), facecolor="white")
    fig.subplots_adjust(left=0.014, right=0.986, top=0.875, bottom=0.115, wspace=0.025)
    for ax, points, title in zip(axes, [rest, settled], ["Rest geometry", "After gravity settling"]):
        canvas(ax)
        ax.set_title(title, fontsize=16, fontweight="bold", color=INK, pad=9)
        geometry(ax, points, faces, pinned, patch)
        scale(ax)
    ax = axes[0]
    ax.annotate(
        "",
        xy=(-141, 13),
        xytext=(-141, 68),
        arrowprops=dict(arrowstyle="-|>", color=INK, lw=2.3, mutation_scale=17),
    )
    ax.text(-149, 79, "Gravity", fontsize=11, fontweight="bold", color=INK)
    ax = axes[1]
    outline(ax, rest, faces, "#8499a9")
    start = settled[patch, :2].mean(axis=0)
    end = start + u[:2]
    arrow = ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(arrowstyle="-|>", lw=2.5, color=INK, shrinkA=0, shrinkB=0, mutation_scale=16),
        zorder=5,
    )
    arrow.arrow_patch.set_path_effects([patheffects.withStroke(linewidth=5, foreground="white")])
    ax.annotate(
        f"{np.linalg.norm(u):.2f} mm",
        xy=start,
        xytext=(36, -82),
        ha="right",
        va="center",
        fontsize=13,
        fontweight="bold",
        color=OCHRE,
        arrowprops=dict(arrowstyle="-", color=OCHRE, lw=1.3, shrinkB=9),
    )
    ax.text(36, -98, "Patch 6 translation", ha="right", fontsize=11, color=MUTED)
    fig.add_artist(Line2D([0.5, 0.5], [0.165, 0.93], transform=fig.transFigure, color="#d6e1e6", lw=1))
    keys = [
        Line2D([], [], marker="o", ms=9, color=c, linestyle="none", label=s)
        for c, s in [("#b54e44", "Free surface"), (TEAL, "Fixed markers"), ("#eba01a", "Patch 6 markers")]
    ]
    keys.append(Line2D([], [], lw=1.5, color="#8499a9", label="Rest outline"))
    fig.legend(
        handles=keys,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.019),
        ncol=4,
        frameon=False,
        labelcolor=INK,
        handlelength=1.6,
        handletextpad=0.5,
        fontsize=12,
    )
    fig.savefig(FIGURES / "liver-setup.png", dpi=133, pil_kwargs={"optimize": True})
    plt.close(fig)


def comparison(states, faces):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 9.2), facecolor="white")
    fig.subplots_adjust(left=0.025, right=0.975, top=0.945, bottom=0.135, wspace=0.02, hspace=0.14)
    for ax, (name, (settled, loaded)) in zip(axes.flat, states.items()):
        canvas(ax)
        ax.set_xlim(-143, 128)
        ax.set_ylim(-110, 85)
        ax.set_title(name, fontsize=16, fontweight="bold", color=INK, pad=5)
        visible, _ = front_surface(loaded, faces)
        motion = np.linalg.norm(loaded - settled, axis=1)
        colors = CMAP(NORM(motion[visible].mean(axis=1)))
        outline(ax, settled, faces, "#8499a9")
        ax.add_collection(
            PolyCollection(loaded[visible, :2], facecolors=colors, edgecolors="face", linewidths=0.65)
        )
    fig.add_artist(Line2D([0.5, 0.5], [0.14, 0.97], transform=fig.transFigure, color="#d6e1e6", lw=1))
    bar = fig.colorbar(
        ScalarMappable(norm=NORM, cmap=CMAP),
        cax=fig.add_axes([0.20, 0.067, 0.6, 0.02]),
        orientation="horizontal",
        ticks=[0, 5, 10, 15, 20],
    )
    bar.ax.set_title("Additional displacement from gravity equilibrium (mm)", color=INK, fontsize=12, pad=9)
    bar.ax.tick_params(length=0, labelsize=11, labelcolor=INK, pad=5)
    bar.outline.set_visible(False)
    fig.savefig(FIGURES / "liver-solver-views.png", dpi=140, pil_kwargs={"optimize": True})
    plt.close(fig)


def animate(rest, states, faces, pinned, patch, u):
    """Illustrate the protocol by interpolating mesh vertices between saved states."""
    settled, loaded = states["i4h PBD"]
    reference = states["Newton VBD"][1]
    errors = np.linalg.norm(loaded - reference, axis=1)
    rms = np.sqrt(np.mean(errors**2))
    steps = [
        (
            "Fix part of the liver",
            "Hold the teal region in place.\nThe rest of the liver can move.",
            f"{len(pinned):,} fixed surface markers",
        ),
        (
            "Let gravity act",
            "Wait for the liver to settle.\nEach of the eight patch loads\nstarts from this shape.",
            "Grey outline · original shape",
        ),
        (
            "Move one patch",
            f"Move the {len(patch)} gold markers together.\nHold them in place while the rest\nof the liver settles again.",
            f"Patch 6 · {np.linalg.norm(u):.2f} mm movement",
        ),
        (
            "Compare the shapes",
            f"Compare the 3D positions of all\n{len(rest):,} matching surface markers\nin i4h and Newton VBD.",
            f"{rms:.3f} mm RMS   ·   {errors.max():.3f} mm maximum",
        ),
    ]
    fig = plt.figure(figsize=(9.6, 3.9), dpi=100, facecolor="white")
    renderer = FigureCanvasAgg(fig)
    ax = fig.add_axes([0.01, 0.08, 0.49, 0.91])
    frames, durations = [], []

    def draw(step, points, duration):
        ax.clear()
        canvas(ax)
        title, body, note = steps[step]
        for artist in list(fig.texts):
            artist.remove()
        fig.text(0.545, 0.815, f"STEP {step + 1} OF 4", fontsize=11, color=TEAL, weight="bold")
        fig.text(0.545, 0.66, title, fontsize=20, color=INK, weight="bold")
        fig.text(0.545, 0.57, body, fontsize=13.5, color=MUTED, va="top", linespacing=1.45)
        fig.text(0.545, 0.195, note, fontsize=12, color=TEAL, weight="bold")
        fig.text(0.545, 0.082, "Motion between saved states is illustrative.", fontsize=10.5, color=MUTED)
        for i, bar in enumerate(bars):
            bar.set_color(TEAL if i <= step else "#dbe6eb")
        if step < 3:
            geometry(ax, points, faces, pinned, patch if step == 2 else [], mesh_lines=False)
            scale(ax)
        if step == 1:
            outline(ax, rest, faces, "#879aaa")
            ax.annotate(
                "",
                xy=(-141, 13),
                xytext=(-141, 68),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=2.5, mutation_scale=18),
            )
            ax.text(-149, 78, "Gravity", size=11, weight="bold", color=INK)
        elif step == 2:
            outline(ax, settled, faces, "#879aaa")
            start = settled[patch, :2].mean(axis=0)
            arrow = ax.annotate(
                "",
                xy=start + u[:2],
                xytext=start,
                zorder=5,
                arrowprops=dict(arrowstyle="-|>", lw=2.3, color=INK, shrinkA=0, shrinkB=0, mutation_scale=13),
            )
            arrow.arrow_patch.set_path_effects([patheffects.withStroke(linewidth=4.5, foreground="white")])
        elif step == 3:
            # Colour each triangle by the mean 3D position error at its vertices.
            visible, _ = front_surface(points, faces)
            colors = CMAP(Normalize(0, errors.max())(errors[visible].mean(axis=1)))
            ax.add_collection(
                PolyCollection(points[visible, :2], facecolors=colors, edgecolors="face", linewidths=0.7)
            )
            ax.text(-134, -80, "Position error", color=INK, fontsize=11, weight="bold")
            ax.imshow(np.linspace(0, 1, 256)[None, :], cmap=CMAP, extent=(-134, -14, -99, -90))
            ax.text(-134, -113, "0 mm", color=MUTED, fontsize=10)
            ax.text(-14, -113, f"{errors.max():.2f} mm", ha="right", color=MUTED, fontsize=10)
        renderer.draw()
        image = Image.fromarray(np.asarray(renderer.buffer_rgba())[:, :, :3])
        frames.append(image)
        durations.append(duration)

    bars = [
        Line2D([0.545 + i * 0.102, 0.638 + i * 0.102], [0.905] * 2, lw=3, solid_capstyle="butt")
        for i in range(4)
    ]
    for bar in bars:
        fig.add_artist(bar)
    fig.add_artist(Line2D([0.508] * 2, [0.11, 0.91], color="#dbe6eb", lw=1.25))
    draw(0, rest, 2400)
    for step, start, end in [(1, rest, settled), (2, settled, loaded)]:
        draw(step, start, 550)
        for t in np.linspace(0, 1, 21)[1:-1]:
            draw(step, start + (end - start) * t, 60)
        draw(step, end, 2200)
    draw(3, loaded, 4000)
    # Share a palette while the mesh moves. Reserve a separate one for the error map.
    samples = np.concatenate([np.asarray(frame)[::4, ::4] for frame in frames[:-1]])
    palette = Image.fromarray(samples).quantize(colors=240, method=Image.Quantize.MAXCOVERAGE)
    frames[:-1] = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames[:-1]]
    frames[-1] = frames[-1].quantize(colors=256)
    frames[0].save(
        FIGURES / "liver-protocol.gif",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        disposal=1,
    )
    plt.close(fig)


def main():
    protocol = json.loads((REPRO / "data/protocol.json").read_text())
    with np.load(REPRO / "data/liver_ref_h12.npz") as mesh:
        faces = boundary_faces(mesh)
        rest = mesh["points"][protocol["surface"]] * VIEW
    if not np.array_equal(np.unique(faces), protocol["surface"]):
        raise ValueError("The surface and marker IDs differ")
    patch = protocol["tests"][6]
    u = patch["u"] * VIEW
    FIGURES.mkdir(exist_ok=True)
    states = {}
    for name, folder in SOURCES.items():
        with np.load(folder / "test_6.npz") as trial:
            # FEBio's static equilibrium is archived separately in state zero.
            if "x_settled" in trial:
                settled = trial["x_settled"] * VIEW
            else:
                with np.load(folder / "test_0.npz") as gravity:
                    settled = gravity["x"] * VIEW
            loaded = trial["x"] * VIEW
            if loaded.shape != rest.shape or settled.shape != rest.shape:
                raise ValueError(f"Unexpected surface marker count for {name}")
            reference = rest
            if name == "Newton VBD":
                # Reproduce the float32 world placement in newton_run.py.
                offset = np.array([0.5 * patch["id"], 0, 0], dtype=np.float32)
                world = (rest / VIEW).astype(np.float32) + offset
                reference = (world.astype(float) - offset) * VIEW
            if not np.allclose(trial["x0"] * VIEW, reference, atol=1e-4, rtol=0):
                raise ValueError(f"Unexpected marker order for {name}")
            if not np.isfinite(loaded).all() or not np.isfinite(settled).all():
                raise ValueError(f"Nonfinite marker positions for {name}")
        states[name] = settled, loaded
    setup(rest, states["i4h PBD"][0], faces, protocol["pinned"], patch["patch"], u)
    comparison(states, faces)
    animate(rest, states, faces, protocol["pinned"], patch["patch"], u)


if __name__ == "__main__":
    main()
