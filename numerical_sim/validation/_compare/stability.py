# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Probe refinement and vessel repeatability campaigns."""

import hashlib
import shutil
import xml.etree.ElementTree as ET
from datetime import date

import numpy as np

from .core import ROOT, digest, read, require, write, write_csv

SCHEDULES = ((32, 3), (32, 32), (64, 64), (128, 128), (256, 256))


def probe(c):
    from .figures import probe_plot

    sums = {}
    runs = [(f"contact{i}" if k == i else "loaded", i, k, 4, hz) for i, k in SCHEDULES for hz in (60, 120)]
    for tag, i, k, steps, hz in [*runs, ("same-h", 128, 128, 8, 60)]:
        name = f"{tag}-dt{hz}"
        dest = c.work / f"{name}.json"
        c.run(
            c.base / "repro/probe_study.py",
            "--target",
            0.15,
            "--iterations",
            i,
            "--contact-iterations",
            k,
            "--substeps",
            steps,
            "--dt",
            1 / hz,
            "--output",
            dest,
        )
        s = read(dest)["summary"]
        s["config"]["output"] = dest.name
        sums[name] = s
    rows = c.work / "qualification.rows.json"
    c.run(ROOT / "scripts/qualify_coupling.py", "--json", rows, accept=(0, 1))
    raw = c.folder / "raw"
    write(raw / "qualification.rows.json", read(rows))
    write(raw / "probe-summaries.json", sums)
    files = read(c.base / "raw/provenance.json")["hashes"]
    write(raw / "provenance.json", {"head": c.revision, "hashes": {f: digest(ROOT / f).hex() for f in files}})
    xml = c.work / "guards.xml"
    c.run(
        "-m",
        "pytest",
        "tests/packages/test_coupling_qualification.py",
        "-q",
        "-p",
        "no:cacheprovider",
        "--junitxml",
        xml,
        accept=(0, 1),
    )
    report = ET.parse(xml)
    guards = {case.get("name"): case.find("failure") is None for case in report.findall(".//testcase")}
    require(
        len(guards) == 12 and not report.findall(".//error") and not report.findall(".//skipped"),
        "Incomplete CPU guard checks",
    )
    write(raw / "guards.json", guards)
    render_probe(c)
    c.publish(raw / "guards.json", probe_plot(c.folder))
    c.publish(*(raw / f for f in ("matrix.json", "qualification.rows.json", "probe-summaries.json", "provenance.json")))


def refinement(a, b):
    forces = [np.asarray(s["mean_force"]) for s in (a, b)]
    require(
        all(s["all_finite"] and s["tail_contact_fraction"] == [1.0, 1.0] for s in (a, b))
        and all(f.shape == (2, 3) and np.isfinite(f).all() and (f[:, 2] < 0).all() for f in forces),
        "Probe contact was unloaded, intermittent or nonfinite. A relative score would be invalid.",
    )
    x, y = forces
    return dict(
        normal_force_dt=x[:, 2].tolist(),
        normal_force_half=y[:, 2].tolist(),
        relative_change=(abs((y[:, 2] - x[:, 2]) / x[:, 2])).tolist(),
        full_vector_change=(np.linalg.norm(y - x, axis=1) / np.linalg.norm(x, axis=1)).tolist(),
        all_finite=True,
        contact_fractions=[s["tail_contact_fraction"] for s in (a, b)],
        max_tool_error=max(s["max_tool_error"] for s in (a, b)),
        settling_relative=[
            abs((np.array(s["previous_mean_force"])[:, 2] - f[:, 2]) / f[:, 2]).tolist() for s, f in zip((a, b), forces)
        ],
    )


def render_probe(c):
    raw = c.folder / "raw"
    d = c.doc
    sums = read(raw / "probe-summaries.json")
    old = read(c.base / "raw/matrix.json")
    matrix = []
    table = []
    for previous, (i, k) in zip(old, SCHEDULES, strict=True):
        require((previous["iterations"], previous["contact_iterations"]) == (i, k), "Unexpected contact matrix")
        tag = f"contact{i}" if i == k else "loaded"
        result = refinement(sums[tag + "-dt60"], sums[tag + "-dt120"])
        matrix.append(dict(iterations=i, contact_iterations=k, **result))
        vals = result["relative_change"]
        for world, v in enumerate(vals):
            c.score(
                f"{i}/{k} world {world} change (%)",
                previous["relative_change"][world] * 100,
                v * 100,
                ".4f",
                detail=True,
            )
        if i == 128:
            c.score("Max normal change (%)", max(previous["relative_change"]) * 100, max(vals) * 100, ".4f")
        table.append([i, k, *[f"{v:.2%}" for v in vals], "Yes" if max(vals) <= 0.05 else "No"])
    write(raw / "matrix.json", matrix)
    d.table("Tissue sweeps | Contact", table)
    a, b = matrix[-2:]
    peak = max(a["relative_change"])
    status = "passed" if peak <= 0.05 else "failed"
    d.summary(
        f"The 128-sweep probe {status} the 5% timestep-refinement bound with a maximum normal-force change of {peak:.2%}."
    )
    passed = [r[0] for r in table if r[-1] == "Yes"]
    first = (
        f"The lowest tested sweep count that met the limit in both scenes was {min(passed)}."
        if passed
        else "None of the tested schedules met the limit in both scenes."
    )
    d.result(
        "headline",
        "**At 128 tissue sweeps",
        f"**At 128 tissue sweeps with contact updated every sweep, halving the timestep changed the mean normal force by at most {peak:.2%}.** "
        f"{first} At 256 sweeps, the largest change was {max(b['relative_change']):.2%}.",
    )
    d.result(
        "budgets",
        "**Why 128 sweeps?**",
        f"**Why 128 sweeps?** At 32 sweeps the largest change was {max(matrix[0]['relative_change']):.2%} with three contact updates "
        f"and {max(matrix[1]['relative_change']):.2%} with 32 updates. At 64 sweeps it was {max(matrix[2]['relative_change']):.2%}. "
        f"The 128-sweep setting {status} the 5% check. It costs 512 tissue and contact updates per frame. "
        "These are offline qualification settings. The study does not measure real-time performance.",
    )
    forces = []
    for j, (x, y) in enumerate(zip(a["normal_force_dt"], a["normal_force_half"], strict=True)):
        forces.append([j, f"−{abs(x):.4f}", f"−{abs(y):.4f}", f"{abs(x-y):.4f}"])
    d.table("Scene | Mean at", forces)
    d.between(
        "Negative values indicate a downward reaction on the probe. ",
        "\n\n### What explains",
        f"In scene 0 the mean force changed by {forces[0][3]} N relative to {abs(a['normal_force_dt'][0]):.4f} N, giving {a['relative_change'][0]:.2%}.",
    )
    iso = refinement(sums["same-h-dt60"], sums["contact128-dt120"])["relative_change"]
    original = read(c.base / "raw/probe-summaries.json")
    old_iso = refinement(original["same-h-dt60"], original["contact128-dt120"])["relative_change"]
    for scene, value in enumerate(iso):
        c.score(f"Equal substep scene {scene} (%)", old_iso[scene] * 100, value * 100, ".7f", detail=True)
    finding = (
        "The smaller difference at equal substep duration suggests that the internal solver schedule contributed to the original discrepancy."
        if max(iso) < peak
        else "Matching the internal substep duration did not reduce the largest change."
    )
    d.result(
        "isolation",
        "The mean normal forces differed by",
        f"The mean normal forces differed by **{iso[0]:.7%} in scene 0** and **{iso[1]:.7%} in scene 1**. {finding} This check cannot isolate the cause.",
    )
    qual = read(raw / "qualification.rows.json")
    prev = read(c.base / "raw/qualification.rows.json")
    require(len(qual) == len(prev) == 8, "Incomplete coupling qualification")
    for r, s in zip(prev, qual, strict=True):
        require(r["row"] == s["row"], "Qualification definitions changed")
        c.score(s["row"], int(r["pass"]), int(s["pass"]), ".0f", higher=True, detail=True)
    count = sum(r["pass"] for r in qual)
    c.score("Qualification passes / 8", sum(r["pass"] for r in prev), count, ".0f", higher=True)
    guards = raw / "guards.json"
    oldguards = c.base / "raw/guards.json"
    if guards.exists():
        checks = read(guards)
        baseline = read(oldguards) if oldguards.exists() else dict.fromkeys(checks, True)
        require(checks.keys() == baseline.keys(), "Guard definitions changed")
        for test, passed in checks.items():
            c.score(test, int(baseline[test]), int(passed), ".0f", higher=True, detail=True)
        c.score("CPU guard passes / 12", sum(baseline.values()), sum(checks.values()), ".0f", higher=True)
        d.result(
            "evidence",
            "All ten timestep runs maintained",
            f"All ten timestep runs maintained contact and finite states. The maximum difference between the reaction and ToolForce was "
            f"{max(r['max_tool_error'] for r in matrix):.3g} N. The separate [coupling qualification](raw/qualification.rows.json) "
            f"passed **{count} of 8 checks** and **{sum(checks.values())} of 12 [CPU checks](raw/guards.json)** passed on revision `{c.revision[:8]}`.",
        )
    c.index.between("Halving the timestep changed mean normal force by at most **", "%** with 128", f"{100*peak:.2f}")


def repeatability(c):
    from .figures import vessel_plot

    out = c.work / "campaign"
    c.run(c.base / "repro/measure.py", "--output", out, "--trials", 10, "--data", c.data)
    c.run(c.base / "repro/analyze.py", out, "--output", out / "readback.json", accept=(0, 1))
    result = read(out / "readback.json")
    write(c.folder / "criterion-check.json", result)
    c.publish(c.folder / "criterion-check.json")
    peaks = []
    for mode in ("captured", "eager"):
        for trial in range(1, 11):
            trial_data = read(out / f"{mode}-{trial:02}" / "result.json")
            for region, values in trial_data["region_peak"].items():
                peaks.extend(
                    dict(mode=mode, trial=trial, region=region, env=i, peak_displacement_scene_units=v)
                    for i, v in enumerate(values)
                )
    write_csv(out / "peaks.csv", peaks)
    shutil.copy2(c.base / "repro/measure.py", out / "measured-source.txt")
    write(
        out / "checksums.json",
        {
            str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(out.rglob("*"))
            if p.is_file()
        },
    )
    for path in out.rglob("*"):
        if path.is_file():
            to = c.folder / "raw/current" / path.relative_to(out)
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, to)
            c.publish(to)
    render_repeatability(c, c.folder / "raw/current")
    c.publish(vessel_plot(c.folder, c.folder / "raw/current"))


def current_base(base):
    path = base / "raw/current/summary.json"
    return read(path if path.exists() else base / "raw/2026-12-09/summary.json")["modes"]


def render_repeatability(c, folder):
    d = c.doc
    old = read(c.base / "criterion-check.json")
    new = read(c.folder / "criterion-check.json")
    info = read(folder / "summary.json")["modes"]
    meta = read(folder / "manifest.json")
    rows = []
    notes = []
    modes = ("captured", "eager")
    for mode, label in zip(modes, ("CUDA graph", "Eager")):
        value = new["modes"][mode]
        previous = old["modes"][mode]
        peak = value["largest_peak_difference"]
        node = value["largest_sampled_node_separation"]
        require(
            value["independent_trials"] == 10 and value["pair_comparisons"] == 45 and info[mode]["all_finite"],
            "Incomplete repeatability campaign",
        )
        c.score(f"{label} peak spread", previous["largest_peak_difference"]["difference"], peak["difference"], ".6g")
        c.score(
            f"{label} node spread",
            previous["largest_sampled_node_separation"]["distance"],
            node["distance"],
            ".6g",
            detail=True,
        )
        c.score(
            f"{label} median peak spread",
            previous["median_pair_peak_difference"],
            value["median_pair_peak_difference"],
            ".6g",
            detail=True,
        )
        rows.append(
            [
                label,
                10,
                f"{peak['difference']:.6f}",
                f"{value['median_pair_peak_difference']:.6f}",
                f"{node['distance']:.6f}",
            ]
        )
        notes.append(
            f"{label} had its largest peak difference in environment {peak['env']}, region `{peak['region']}`, "
            f"trials {peak['trials'][0]} and {peak['trials'][1]}. Its largest sampled separation was at node {node['node']} in frame {node['frame']}."
        )
    peak = max(v["largest_peak_difference"]["difference"] for v in new["modes"].values())
    node = max(v["largest_sampled_node_separation"]["distance"] for v in new["modes"].values())
    d.summary(f"Across 20 independent runs the largest same-mode regional peak difference was {peak:.6g} scene units.")
    verdict = "Both execution modes met" if new["pass"] else "At least one execution mode exceeded"
    d.result(
        "peaks",
        "**Both execution modes met",
        f"**{verdict} the 0.001 scene-unit limit for regional peak displacement.** The largest difference was "
        f"**{rows[0][2]}** with CUDA graphs and **{rows[1][2]}** with eager execution. "
        f"Individual sampled nodes differed by up to **{node:.6g} scene units** at the same simulation step.",
    )
    d.table("Execution | Runs", rows)
    d.result(
        "locations",
        "The largest sampled separation in both",
        " ".join(notes) + " These observations do not identify the cause of the variation.",
    )
    d.between(
        "in corresponding regional peaks was **", " scene units**.", f"{new['largest_cross_mode_peak_difference']:.6f}"
    )
    c.score(
        "Cross-mode peak spread",
        old["largest_cross_mode_peak_difference"],
        new["largest_cross_mode_peak_difference"],
        ".6g",
        detail=True,
    )
    header = "Region | CUDA graph"
    regions = ["unassigned", "branch_0", "branch_1", "branch_2"]
    d.table(
        header,
        [
            [row[0], *[f"{v:.6f}" for mode in modes for v in info[mode]["region_ranges"][name]["spread"]]]
            for row, name in zip(d.table(header), regions, strict=True)
        ],
    )
    before = current_base(c.base)
    for name in regions:
        for mode in modes:
            old_spread = before[mode]["region_ranges"][name]["spread"]
            for j, v in enumerate(info[mode]["region_ranges"][name]["spread"]):
                c.score(f"{mode} {name} env {j} spread", old_spread[j], v, ".6f", detail=True)
    d.between(
        "The measured spread ",
        " Other hardware,",
        ("exceeded" if peak > 1e-7 else "did not exceed") + " the earlier proposed `1e-7` tolerance.",
    )
    gpu = info["captured"]["gpu"].splitlines()[0].split(", ")
    packages = info["captured"]["packages"]
    header = "Setting | Value"
    machine = d.table(header)
    origin = read(folder / "captured-01/result.json").get("newton_origin") or {}
    commit = origin.get("vcs_info", {}).get("commit_id")
    fields = [
        f"`{meta['source_commit']}`",
        gpu[0],
        gpu[-1],
        meta["python"].split()[0],
        packages["warp-lang"],
        packages["newton"] + (f", commit `{commit}`" if commit else ""),
        packages["numpy"] + " / " + packages.get("usd-core", packages.get("usd-exchange", "unknown")),
    ]
    for row, item in zip(machine, fields):
        row[1] = item
    d.table(header, machine)
    d.result(
        "retained",
        "The [recorded campaign](raw/2026-12-09/)",
        f"The [current campaign](raw/current/) from {date.today().isoformat()} includes [regional peaks](raw/current/peaks.csv), "
        "[summary statistics](raw/current/summary.json), [checkpoint verification](raw/current/readback.json), "
        "[checksums](raw/current/checksums.json) and the [source manifest](raw/current/manifest.json). "
        "The [original campaign](raw/2026-12-09/) remains available. Tracking reference NVBug 7048561.",
    )
    c.index.between(
        "regional peak displacement varied by up to **",
        " scene units**.",
        f"{peak:.6g} scene units** within a mode. Sampled node positions differed by up to **{node:.6g}",
    )
