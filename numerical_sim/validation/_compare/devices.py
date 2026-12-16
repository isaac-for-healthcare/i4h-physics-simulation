# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Acquire and render catheter, rod and shaft results."""

import json
import re
import shutil
import xml.etree.ElementTree as ET
from decimal import ROUND_CEILING, Decimal
from statistics import median

import numpy as np

from .core import PATHS, number, read, records, require, write

WIRES = ["cookStraight", "cookJ", "rosen", "amplatz", "bentson", "terumoStiff"]
CATHETERS = ["terumoST4F", "terumoST5F", "beacon"]
GROUPS = {"guidewires_profiled": WIRES, "catheters": CATHETERS, "guidewires": WIRES}


def phantom(c):
    folder = c.folder / "repro/elastrat"
    for group in GROUPS:
        # Do not allow a missing run to be filled by a staged baseline file.
        for path in (folder / group).iterdir():
            if path.suffix in (".npy", ".csv"):
                path.unlink()
    c.run(folder / "run.py", "all")
    c.run(folder / "check_lumen.py")
    render_phantom(c)
    c.run(c.folder / "repro/figures.py")
    for slug in WIRES + CATHETERS:
        c.publish(c.folder / f"figures/elastrat-{slug}.png")
    c.publish(c.folder / "figures/guidewire-tip-comparison-yz.png", c.folder / "figures/phantom-insertion.png")


def render_phantom(c):
    folder = c.folder / "repro/elastrat"
    d = c.doc
    main, uniform, lumen = {}, {}, {}
    for group, stems in GROUPS.items():
        expected = {f"{stem}{depth}" for stem in stems for depth in (1, 2, 3)}
        dest = folder / group
        baseline = c.base / "repro/elastrat" / group
        old = {r["reference"]: r for r in records(baseline / "results.csv")}
        current = records(dest / "results.csv")
        checks = records(dest / "lumen_check.csv")
        for rows in (current, checks):
            require(len(rows) == len(expected) and {r["reference"] for r in rows} == expected, f"Incomplete {group}")
        lumen[group] = {r["reference"]: r for r in checks}
        c.publish(dest / "results.csv", dest / "lumen_check.csv")
        for r in current:
            k = r["reference"]
            require(r["matched"] == "True" and int(r["count"]) > 0, f"Missing CT depth {group}/{k}")
            c.publish(dest / f"{k}.npy")
            for field in ("rms_mm", "tip_error_mm"):
                c.score(f"{group}/{k} {field}", old[k][field], r[field], ".2f", detail=True)
            (uniform if group == "guidewires" else main)[k] = r
    summary = []
    for i, field in enumerate(("rms_mm", "tip_error_mm")):
        header = "Instrument | Iliac insertion"
        rows = d.table(header, index=i)
        old_values = [float(v) for row in rows for v in row[1:]]
        new_values = [number(row[field]) for row in main.values()]
        mid = median(new_values)
        c.score(("Median RMS (mm)", "Median tip (mm)")[i], median(old_values), mid, ".2f")
        summary.append(mid)
        d.table(
            header,
            [
                [row[0]] + [f"{number(main[stem+str(j)][field]):.2f}" for j in (1, 2, 3)]
                for row, stem in zip(rows, WIRES + CATHETERS, strict=True)
            ],
            i,
        )
    rms, tip = summary

    def mismatch(row):
        return abs(number(row["reference_length_mm"]) - number(row["simulated_length_mm"]))

    d.between("matched the measured insertion length to within ", " mm.", f"{max(map(mismatch,main.values())):.2f}")
    d.between(
        "Across these 27 configurations, the median centreline RMS error was\n**",
        "**. The additional",
        f"{rms:.2f} mm** and the median tip position error was **{tip:.2f} mm",
    )
    b = main["bentson3"]
    btip, brms = number(b["tip_error_mm"]), number(b["rms_mm"])
    worst = max(main, key=lambda k: number(main[k]["tip_error_mm"]))
    names = dict(zip(WIRES + CATHETERS, [row[0] for row in d.table("Instrument | Iliac insertion")], strict=True))
    d.result(
        "depth",
        "Tip error varied with insertion depth.",
        f"The largest tip error was {number(main[worst]['tip_error_mm']):.2f} mm for {names[worst[:-1]]} "
        f"at insertion depth {worst[-1]}. At the deepest insertion Bentson had {brms:.2f} mm centreline "
        f"RMS error and {btip:.2f} mm tip error.",
    )
    header = "Guidewire | Uniform stiffness"
    rows, improved = [], 0
    for old, stem in zip(d.table(header), WIRES, strict=True):
        a, z = [number(r[stem + "3"]["tip_error_mm"]) for r in (uniform, main)]
        delta = round(z, 2) - round(a, 2)
        improved += delta < 0
        rows.append(
            [
                old[0],
                f"{a:.2f}",
                f"{z:.2f}",
                "Lower error" if delta < 0 else "Higher error" if delta > 0 else "Unchanged",
            ]
        )
    d.table(header, rows)
    d.between(
        "At the deepest insertion (left renal artery origin),",
        "\n\n| Guidewire",
        f" the profiled model reduced the reported tip error for {improved} of the six guidewires.",
    )
    d.between(
        "![CT y–z projections at the deepest insertion.",
        "](figures/",
        " Measured and simulated Bentson and Amplatz tips.",
    )

    def curve(file):
        xyz = np.load(file) * 1000
        require(np.isfinite(xyz).all() and xyz.ndim == 2 and xyz.shape[1] == 3, f"Invalid coordinates {file}")
        return xyz

    def chord(points):
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        require(arc[-1] >= 60, "Insufficient length for tip chord")
        return np.linalg.norm(points[0] - [np.interp(60, arc, col) for col in points.T])

    def ends(stem):
        return curve(folder / f"phantom/references/{stem}3.npy"), curve(folder / f"guidewires_profiled/{stem}3.npy")[
            ::-1
        ]

    ct, sim = ends("bentson")
    offset = np.abs(ct[0] - sim[0])
    d.result(
        "bentson",
        "**Observation.** The simulated guidewire bends",
        f"**Observation.** The tip error was **{btip:.2f} mm**. The straight-line distance from the tip to a point "
        f"60 mm back along the centreline was **{chord(ct):.2f} mm on CT** and **{chord(sim):.2f} mm in the profiled simulation**. "
        f"The inserted lengths differed by {mismatch(b):.2f} mm. The largest offset was {offset.max():.2f} mm along CT {'xyz'[offset.argmax()]}.",
    )
    ct, sim = ends("amplatz")
    x, y, z = np.abs(ct[0] - sim[0])
    check = lumen["guidewires"]["amplatz3"]
    d.result(
        "amplatz",
        "**Observation.** With uniform stiffness,",
        f"**Observation.** At the deepest insertion the [containment check](repro/elastrat/guidewires/lumen_check.csv) found "
        f"{check['sim_outside_over_1mm']} of {check['sim_count']} uniform-model points more than 1 mm outside the lumen. "
        f"The maximum excursion was {number(check['sim_max_outside_mm']):.2f} mm and the tip error was **{number(uniform['amplatz3']['tip_error_mm']):.2f} mm**.\n\n"
        f"With profiled stiffness the tip error was **{number(main['amplatz3']['tip_error_mm']):.2f} mm**. "
        f"The absolute CT offsets were {x:.2f} mm along x, {y:.2f} mm along y and {z:.2f} mm along z.",
        "\n\n**Hypothesis.",
    )
    count = sum(
        number(r["sim_max_outside_mm"]) > 0 for g in ("guidewires_profiled", "catheters") for r in lumen[g].values()
    )
    d.result(
        "containment",
        "All sampled points were inside",
        f"At the saved frames, {count} of the 27 configurations had sampled points outside the reconstructed lumen. "
        "See the [18 profiled guidewire runs](repro/elastrat/guidewires_profiled/lumen_check.csv) and "
        "[nine catheter runs](repro/elastrat/catheters/lumen_check.csv).",
    )


def analytic(folder):
    current = folder / "raw/analytic.json"
    rows = (
        read(current)["metrics"]
        if current.exists()
        else [
            r["metrics"]
            for r in read(folder / "results.json")["final"]["metrics"]
            if r["test"].startswith("test_si_analytic[")
        ]
    )
    cases = {(r["load"], r["nodes"], r["dt"]): r for r in rows}
    expected = {
        (load, n, dt) for load in ("axial", "bending", "torsion") for n in (21, 41, 81) for dt in (1 / 60, 1 / 120)
    }
    require(len(rows) == 18 and set(cases) == expected, "Expected 18 analytical beam cases")
    return cases


def rods(c):
    xml = c.work / "rods.xml"
    c.run(
        "-m",
        "pytest",
        "tests/runtime/test_device_api.py::test_si_analytic",
        "-q",
        "-p",
        "no:cacheprovider",
        "-o",
        "junit_family=legacy",
        "--junitxml",
        xml,
        accept=(0, 1),
    )
    root = ET.parse(xml)
    metrics = [json.loads(p.attrib["value"]) for p in root.findall(".//property[@name='metrics']")]
    failed = len(root.findall(".//failure"))
    require(not root.findall(".//error") and not root.findall(".//skipped"), "Incomplete analytical beam results")
    path = c.folder / "raw/analytic.json"
    write(path, dict(revision=c.revision, metrics=metrics, failed=failed))
    c.publish(path)
    render_rods(c, failed)


def render_rods(c, failed):
    before, after = analytic(c.base), analytic(c.folder)
    d = c.doc

    def errors(r):
        return [100 * abs(number(a) / number(b) - 1) for a, b in zip(r["observed"], r["predicted"], strict=True)]

    worst = {}
    for k, r in after.items():
        require(
            len(r["observed"]) == 2 and (r["frames"], r["substeps"], r["iterations"]) == (120, 16, 16),
            f"Unexpected rod setup {k}",
        )
        c.score(f"{k[0]} {k[1]} nodes {1/k[2]:.0f} Hz (%)", max(errors(before[k])), max(errors(r)), detail=True)
    rows = []
    header = "Response | Beam theory"
    for label, load, unit in zip(d.table(header), ("axial", "bending", "torsion"), ("mm", "mm", "mrad"), strict=True):
        prev, now = [max(max(errors(r)) for key, r in data.items() if key[0] == load) for data in (before, after)]
        c.score(f"Max {load} error (%)", prev, now)
        worst[load] = now
        example = after[load, 81, 1 / 120]
        rows.append(
            [label[0], *[f"{example[key][0]*1000:.5f} {unit}" for key in ("predicted", "observed")], f"{now:.3f}%"]
        )
    d.table(header, rows)
    peak = max(number(r["peak_edge_error"]) * 100 for r in after.values())
    ratio = max(abs(2 * r["observed"][1] / r["observed"][0] - 1) * 100 for r in after.values())
    maximum = max(worst.values())
    d.summary(f"Maximum response error was {maximum:.3f}% across 18 small-load configurations.")
    d.between(
        "in i4h with predictions from beam theory. ",
        "\n\n## Experimental setup",
        f"**{18-failed} of 18 analytical checks passed.** The largest response error was {maximum:.3f}% in {max(worst,key=worst.get)}.",
    )
    d.result(
        "stiffness",
        "Doubling the rigidities halved",
        f"After doubling the rigidities, the largest deviation from half the original response was {ratio:.3f}%. "
        f"The largest segment length change was {peak:.3f}% ({'within' if peak<=1 else 'above'} the 1% limit).",
    )
    d.result(
        "archive",
        "The [archived results](results.json)",
        "The [current analytical results](raw/analytic.json) include the predicted and simulated responses at both stiffness settings. "
        "The [original results](results.json) also retain the earlier trials.",
        None,
    )


def bending(c):
    repro = c.stage / PATHS["phantom"] / "repro"
    out = c.work / "shafts"
    c.run(repro / "rod_coupled_gpu/sweep.py", out, "--device", "cpu")
    raw = c.folder / "raw"
    raw.mkdir(exist_ok=True)
    for src in out.glob("*.csv"):
        path = raw / src.name
        shutil.copy2(src, path)
        c.publish(path)
    render_bending(c)
    c.doc.save()
    c.run(repro / "plot_shaft_comparison.py")
    c.publish(c.folder / "figures/shaft-solver-comparison.png")


def bending_summary(values):
    # Only the two reporting-point force differences are stated as upper bounds.
    bounds = [Decimal(str(v)).quantize(Decimal("0.01"), rounding=ROUND_CEILING) for v in values[:2]]
    return [*bounds, *values[2:]]


def render_bending(c):
    d = c.doc
    rows = records(c.folder / "raw/comparison.csv")
    data = {r["shaft"]: r for r in rows}
    require(len(data) == len(rows) == 15, "Incomplete bending sweep")
    metrics = [f"{kind}_diff_vs_{ref}_pct" for kind in ("force", "curve_rms") for ref in ("sofa", "vbd")]
    oldfile = c.base / "raw/comparison.csv"
    if oldfile.exists():
        previous = {r["shaft"]: r for r in records(oldfile)}
        require(previous.keys() == data.keys(), "Mismatched shafts")
        for name, r in data.items():
            for m in metrics:
                c.score(f"{name} {m}", abs(number(previous[name][m])), abs(number(r[m])), ".2f", detail=True)
        old = [max(abs(number(r[m])) for r in previous.values()) for m in metrics]
    else:
        old = re.findall(r"([0-9.]+)%", d.text.split("Across all 15 shafts,")[1].split("![Reporting-point")[0])
    maxima = bending_summary([max(abs(number(r[m])) for r in rows) for m in metrics])
    for label, a, b in zip(
        ("Force bound vs SOFA (%)", "Force bound vs VBD (%)", "Curve RMS vs SOFA (%)", "Curve RMS vs VBD (%)"),
        bending_summary(old),
        maxima,
        strict=True,
    ):
        c.score(label, a, b, ".2f")
    header = "Instrument | Displacement"
    table = d.table(header)
    for row, slug in zip(
        table,
        ("amplatz-extra-stiff", "lunderquist-extra-stiff", "cordis4", "terumo4", "terumo5", "beacon5"),
        strict=True,
    ):
        r = data[slug]
        require(float(row[1]) == float(r["reporting_displacement_mm"]), "Different reporting point")
        new = number(r["force_N"])
        for j, ref in enumerate(("SOFA", "VBD"), 3):
            c.score(
                f"{slug} vs {ref} (N)",
                abs(float(row[2]) - float(row[j])),
                abs(round(new, 3) - float(row[j])),
                detail=True,
            )
        row[2] = f"{new:.3f}"
    d.table(header, table)
    a, b, x, y = maxima
    d.summary(
        f"Reporting-point force differences over 15 shafts were at most {a:.2f}% from SOFA and {b:.2f}% from Newton VBD."
    )
    d.result(
        "forces",
        "Across all 15 shafts,",
        f"Across all 15 shafts, i4h's force differed by at most **{a:.2f}% from SOFA** and **{b:.2f}% from Newton VBD** "
        f"at the reporting displacements. Over 0.3–4.8 mm, the worst normalized RMS force-curve differences were "
        f"**{x:.2f}%** and **{y:.2f}%**, respectively. See the [per-shaft results](raw/comparison.csv).",
    )
    c.index.between(
        "i4h bending forces differed by at most **",
        "** at the reported displacements.",
        f"{a:.2f}% from SOFA**\nand **{b:.2f}% from VBD",
    )
