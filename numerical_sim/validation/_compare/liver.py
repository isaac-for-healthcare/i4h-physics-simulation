# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare the current liver calibration to the three archived solver references."""

import shutil
from statistics import mean

import numpy as np

from .core import number, read, records, require, write, write_csv

SOLVERS = {"vbd": "Newton VBD", "febio": "FEBio", "sofa": "SOFA"}
METRICS = ("rms_mm", "max_mm", "increment_rms_mm", "increment_max_mm")


def liver(c):
    raw = c.folder / "raw"
    scripts = c.folder / "repro/scripts"
    for solver in SOLVERS:
        dest = c.work / solver
        c.run(
            scripts / "calibrate_pbd.py",
            "--reference",
            solver,
            "--substeps",
            8,
            "--iterations",
            8,
            "--out",
            dest,
            accept=(0, 1),
        )
        result = read(dest / "calibration.json")
        require(result["reference"] == solver and len(result["selected"]["states"]) == 9, "Incomplete fit")
        require(
            result["reference_sha256"] == read(c.base / "raw" / solver / "calibration.json")["reference_sha256"],
            "Reference states differ from the reported study",
        )
        for k in range(9):
            target = raw / solver / f"test_{k}.npz"
            shutil.copy2(dest / target.name, target)
            c.publish(target)
        path = raw / solver / "calibration.json"
        write(path, result)
        path.write_text(path.read_text().replace(str(c.data), "${DATA}"))
        c.publish(path)
    c.run(scripts / "compare_gravity.py", "--output", c.work)
    for src, folder in (("gravity-comparisons.csv", raw), ("gravity-comparison.png", c.folder / "figures")):
        shutil.copy2(c.work / src, folder / src)
        c.publish(folder / src)
    render_liver(c)
    for name in ("render_setup", "plot_results"):
        c.run(scripts / f"{name}.py")
    for image in ("liver-parity.png", "liver-protocol.gif", "liver-setup.png", "liver-solver-views.png"):
        c.publish(c.folder / "figures" / image)


def per_state(folder):
    protocol = read(folder / "repro/data/protocol.json")
    rows = []
    for solver, label in SOLVERS.items():
        trial = folder / "raw" / solver
        fit = read(trial / "calibration.json")["selected"]
        for i, (state, test) in enumerate(zip(fit["states"], protocol["tests"], strict=True)):
            require(i == state["state"] == test["id"] and state["settled"], f"{label} state {i} did not settle")
            with np.load(trial / f"test_{i}.npz") as positions:
                motion = max(float(positions[k]) for k in ("settle_motion", "steady_motion")) * 1000
            inc = state.get("increment", {})
            rows.append(
                dict(
                    reference=label,
                    state=i,
                    group="fit" if i <= 4 else "held out",
                    patch_translation_mm=np.linalg.norm(test["u"]) * 1000,
                    spring=fit["spring"],
                    volume=fit["volume"],
                    rms_mm=number(state["rms_mm"]),
                    max_mm=number(state["max_mm"]),
                    worst_settling_motion_mm_per_s=motion,
                    passed=state["passed"],
                    increment_rms_mm=number(inc["rms_mm"]) if i else "",
                    increment_max_mm=number(inc["max_mm"]) if i else "",
                )
            )
    require(len(rows) == 27, "Missing loading states")
    return rows


def summarize(rows):
    for ref in SOLVERS.values():
        for group in ("all", "fit", "held out"):
            subset = [r for r in rows if r["reference"] == ref and (group == "all" or r["group"] == group)]
            result = dict(reference=ref, group=group, passed=sum(r["passed"] for r in subset), cases=len(subset))
            for key in METRICS:
                worst = max((r for r in subset if r[key] != ""), key=lambda r: r[key])
                result["worst_" + key] = worst[key]
                result["state_" + key] = worst["state"]
            result["mean_state_rms_mm"] = mean(r["rms_mm"] for r in subset)
            yield result


def shape_stats(folder):
    protocol = read(folder / "repro/data/protocol.json")
    free = np.ones(1986, dtype=bool)
    free[protocol["pinned"]] = False
    with np.load(folder / "raw/febio/test_0.npz") as trial, np.load(
        folder / "repro/results/febio_neohookean_h12/test_0.npz"
    ) as ref:
        gap = 1000 * (ref["x"][:, 1] - trial["x"][:, 1])
        x = trial["x0"][:, 0]
        sag = [gap[free & side].mean() for side in (x < 0, x > 0)]
    free[protocol["tests"][6]["patch"]] = False
    with np.load(folder / "raw/vbd/test_6.npz") as trial:
        moved = np.linalg.norm(trial["x"] - trial["x_settled"], axis=1)
    return int(np.sum(moved[free] >= 0.01)), sag


def render_liver(c):
    raw = c.folder / "raw"
    d = c.doc
    rows = per_state(c.folder)
    summary = list(summarize(rows))
    for filename, values in (("liver-parity-by-state.csv", rows), ("liver-parity-summary.csv", summary)):
        write_csv(raw / filename, values)
        c.publish(raw / filename)
    old = {(r["reference"], int(r["state"])): r for r in records(c.base / "raw/liver-parity-by-state.csv")}
    for r in rows:
        for metric in METRICS:
            if r[metric] != "":
                c.score(
                    f"{r['reference']} state {r['state']} {metric}",
                    old[r["reference"], r["state"]][metric],
                    r[metric],
                    detail=True,
                )
    fits = [read(raw / key / "calibration.json")["selected"] for key in SOLVERS]
    header = "Parameter | Newton VBD"
    table = d.table(header)
    for j, field in enumerate(("spring", "volume")):
        table[j][1:] = [str(fit[field]) for fit in fits]
    d.table(header, table)
    count = sum(fit["spring"] == fit["volume"] == 1 for fit in fits)
    d.between(
        "| i4h iterations per substep | 8 | 8 | 8 |\n\n",
        "[i4h liver case]",
        f"{count} of three fits selected the default gains in the\n",
    )
    vals = []
    for label in SOLVERS.values():
        sub = [r for r in rows if r["reference"] == label]
        vals.append(
            [
                v
                for key in ("", "increment_")
                for v in (
                    mean(r[key + "rms_mm"] for r in sub if not key or r["state"]),
                    mean(r[key + "rms_mm"] for r in sub if r["state"] >= 5),
                    max(r[key + "rms_mm"] for r in sub if not key or r["state"]),
                    max(r[key + "max_mm"] for r in sub if not key or r["state"]),
                )
            ]
        )
    header = "Measured error (mm)"
    table = d.table(header)
    for i, row in enumerate(table):
        row[1:] = [f"{v[i]:.3f}" for v in vals]
    d.table(header, table)
    pos, inc = ([v[j] for v in vals] for j in (0, 4))
    for label, v in zip(SOLVERS.values(), pos, strict=True):
        c.score(label + " mean RMS (mm)", mean(float(r["rms_mm"]) for (ref, _), r in old.items() if ref == label), v)
    d.summary(f"Mean RMS position differences ranged from {min(pos):.3f} to {max(pos):.3f} mm across three references.")
    worst = max(rows, key=lambda r: r["rms_mm"])
    d.result(
        "overview",
        "We compared the positions of 1,986",
        f"We compared 1,986 liver surface markers across nine loading states. The mean root mean square (RMS) position "
        f"differences were **{pos[0]:.3f} mm against Newton VBD**, **{pos[1]:.3f} mm against FEBio** and **{pos[2]:.3f} mm against SOFA**. "
        f"The largest single-marker difference was **{max(v[3] for v in vals):.3f} mm**.",
    )
    d.result(
        "worst",
        "**Patch 6** imposed",
        f"The largest position RMS difference was **{worst['rms_mm']:.3f} mm** against {worst['reference']} "
        f"in state {worst['state']} ({worst['group']}). See the heatmap for each load and reference.",
    )
    moved, sag = shape_stats(c.folder)
    d.between("![Loaded liver surfaces in i4h PBD, Newton VBD, FEBio and SOFA.", "](figures/", "")
    d.result(
        "movement",
        "Movement was more localised",
        f"Of the 1,558 free markers outside patch 6, {moved} moved at least 10 mm in i4h, compared with 209 in Newton VBD and 214 in both FEBio and SOFA.",
    )
    gravity = records(raw / "gravity-comparisons.csv")
    pairs = [r for r in gravity if r["series"] == "pair" and r["solver"] == "i4h PBD"]
    require([p["reference"] for p in pairs] == list(SOLVERS.values()), "Incomplete gravity comparisons")
    header = "Solver pair | RMS"
    table = d.table(header)
    for row, record in zip(table[:3], pairs, strict=True):
        row[1:] = [f"{number(record[k]):.3f}" for k in ("rms_mm", "max_mm")]
    d.table(header, table)
    diff = number(pairs[1]["rms_mm"])
    vbd = next(
        number(r["rms_mm"])
        for r in gravity
        if r["series"] == "pair" and r["solver"] == "Newton VBD" and r["reference"] == "FEBio"
    )
    header = "Solver | Substeps per frame"
    table = d.table(header)
    table[0][-1] = f"{diff:.3f}"
    d.table(header, table)
    d.result(
        "gravity",
        "The solvers already differed",
        f"[Under gravity alone](#deformation-under-gravity), the RMS differences from FEBio were **{diff:.3f} mm for i4h** and **{vbd:.3f} mm for Newton VBD** at their respective benchmark settings.",
    )
    d.between(
        "The table uses the ",
        "8 substeps and 8 iterations per substep for i4h PBD",
        "current i4h fits and archived reference runs, with ",
    )
    d.between("The i4h row gives the ", "result for comparison.", "current\n")
    d.between(
        "\n\nAt 8 × 8, ",
        "Increasing either VBD setting",
        f"i4h differed from FEBio by {diff:.3f} mm RMS and Newton VBD by {table[1][-1]} mm. ",
    )
    d.between("![Compared with FEBio,", "](figures/", " vertical movement of free liver markers in i4h and Newton VBD.")
    d.between(
        "In this view, i4h ",
        "Newton VBD at 8 × 8",
        f"minus FEBio downward movement averaged **{sag[0]:+.2f} mm** on the left and **{sag[1]:+.2f} mm** on the right. ",
    )
    d.between(
        "neo-Hookean models. ",
        "The VBD runs show",
        "The opposite directions of the sag differences are consistent with this explanation. "
        if sag[0] * sag[1] < 0
        else "",
    )
    passed = sum(r["passed"] for r in rows)
    d.result(
        "limits",
        "The current worst errors match",
        f"{passed} of 27 comparisons met the historical regression limits. These limits do not define the error a surgical task can tolerate.",
    )
    d.between(
        "We ran i4h at revision [",
        ")\nagainst the",
        f"{c.revision[:7]}](https://github.com/isaac-for-healthcare/i4h-physics-simulation/commit/{c.revision}",
    )
    c.index.between(
        "i4h surface positions differed from FEBio, SOFA and VBD by **",
        " mm RMS** on average.",
        f"{min(pos):.2f}–{max(pos):.2f}",
    )
    c.index.between(
        "the average difference in response to applied loads\n", " mm RMS**.", f"was **{min(inc):.3f}–{max(inc):.3f}"
    )
    closer = "VBD" if vbd < diff else "i4h"
    conclusion = (
        f"{closer} agreed more closely with FEBio."
        if round(vbd, 3) != round(diff, 3)
        else "The reported differences were equal."
    )
    c.index.between(
        "#direct-solver-comparison).\n",
        "\nVBD used 20",
        f"The RMS differences from FEBio were **{vbd:.3f} mm for VBD** and **{diff:.3f} mm for i4h**. {conclusion}",
    )
