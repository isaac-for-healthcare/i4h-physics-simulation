# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run branch-dependent performance experiments, retaining the external SOFA baseline."""

import importlib.metadata
import platform
import re
import shutil
from statistics import median

from .core import ROOT, number, read, records, require, write
from .tables import BATCHES, LARGE_BATCH

# Only the 128-iteration catheter configuration appears in scaling results.
# The iteration study reads the full sweep independently.
CATHETER = ("i4h", "vbd128", "sofa")
TISSUE = ("i4h", "vbd", "sofa")
LAB_TASKS = ("ReachTarget", "GraspTarget")


def performance(c):
    if not c.args.skip_lab:
        require(c.args.lab_python, "Set LAB_PY to the Isaac Lab interpreter or explicitly select --skip-lab.")
    scripts = c.base / "repro"
    raw = c.folder / "raw"
    runs = c.work / "runs"
    c.run(scripts / "catheter_sweep.py", runs)
    for solver in ("i4h", "vbd"):
        c.run(
            scripts / "i4h_scaling.py",
            scripts / "chole_tissue.yaml",
            *(["--vbd"] if solver == "vbd" else []),
            "--controls",
            "random",
            "--seed",
            0,
            "--envs",
            *BATCHES,
            "--warmup",
            10,
            "--frames",
            30,
            "--json",
            runs / f"{solver}-tissue.json",
        )
    for file in runs.iterdir():
        if file.is_file():
            shutil.copy2(file, raw / file.name)
            c.publish(raw / file.name)
    memory = []
    for n in (64, 256, 1024):
        for trial in range(3):
            dest = c.work / f"mem-{n}-{trial}.json"
            c.run(
                ROOT / "scripts/measure.py", "aorta_static", "--envs", n, "--warmup", 20, "--steps", 200, "--json", dest
            )
            (row,) = read(dest)
            require(row["envs"] == n and row["finite"] and all(row["finite"].values()), "Invalid memory trial")
            memory.append({k: v for k, v in row.items() if k != "containment"})
    write(raw / "memory.json", memory)
    c.publish(raw / "memory.json")
    if not c.args.skip_lab:
        timings = {}
        for task in LAB_TASKS:
            timings[task] = []
            for n in BATCHES[:-1]:
                text = c.run(
                    ROOT / "scripts/isaaclab_run.py",
                    "--task",
                    f"I4h-{task}-Direct",
                    "--num_envs",
                    n,
                    "--steps",
                    300,
                    "--policy",
                    "random",
                    "--seed",
                    0,
                    "--visualizer",
                    "none",
                    "--log_dir",
                    c.work / f"{task}-{n}",
                    python=c.args.lab_python,
                )
                match = re.search(
                    rf"{task}-Direct: {n} envs, 300 steps, policy=random, median ([\d.]+) ms/step, p95 ([\d.]+), (\d+) env-steps/s, finite=True",
                    text,
                )
                require(match, f"Incomplete or nonfinite Isaac Lab run for {task} at {n} environments")
                ms, p95, steps = map(number, match.groups())
                timings[task].append(dict(envs=n, median=ms, p95=p95, steps=steps))
        write(raw / "isaaclab.json", timings)
        c.publish(raw / "isaaclab.json")
    render_performance(c)
    render_memory(c, memory)
    if not c.args.skip_lab:
        render_lab(c, timings)
    c.run(scripts / "plot_scaling.py", raw, "--out", c.work / "figures")
    for svg in (c.base / "figures").glob("*.svg"):
        dest = c.folder / "figures" / svg.name
        shutil.copy2(c.work / "figures" / svg.name, dest)
        c.publish(dest)


def render_memory(c, measurements):
    d = c.doc
    header = "Environments | Frame time, median"
    table = d.table(header)
    for row in table:
        n = int(row[0].replace(",", ""))
        group = [r for r in measurements if r["envs"] == n]
        require(len(group) == 3, "Expected three memory trials")

        def mid(field):
            return median(number(r[field]) for r in group)

        times = [mid("step_ms_p50"), mid("step_ms_p95")]
        memory = [mid(k) for k in ("mem_loaded_MB", "mem_after_steps_MB", "mem_high_MB")]
        c.score(f"{n} peak memory (MB)", row[2].split("/")[-1], memory[-1], ".1f", detail=n != 1024)
        c.score(f"{n} zero-control step (ms)", row[1].split("/")[0], times[0], ".2f", detail=True)
        row[1] = " / ".join(f"{v:.2f}" for v in times)
        row[2] = " / ".join(f"{v:.1f}" for v in memory)
    d.table(header, table)
    d.between(
        "Its frame times are therefore not a healthy-hardware baseline.\n",
        "\n\n### Full surgical scene",
        "The current columns report medians over three fresh processes per size. All nine runs finished with finite states.",
    )


def render_lab(c, timings):
    d = c.doc
    header = "Environments | Median / p95"
    for i, task in enumerate(LAB_TASKS):
        rows = d.table(header, index=i)
        for row, measured in zip(rows, timings[task], strict=True):
            n = measured["envs"]
            require(row[0] == f"{n:,}", "Unexpected task batch size")
            ms, p95, rate = map(measured.get, ("median", "p95", "steps"))
            c.score(f"{task} {n} steps/s", row[2].replace(",", ""), rate, ".0f", higher=True, detail=n != 1024)
            row[1:] = [f"{ms:,.1f} / {p95:,.1f}", f"{rate:,.0f}", f"{2000/ms:.1f}"]
        d.table(header, rows, i)
    reach = timings["ReachTarget"][-1]
    d.result(
        "reach",
        "At 1,024 environments a policy step",
        f"At 1,024 environments each two-frame step took {reach['median']:.1f} ms, or {reach['median']/2:.1f} ms per frame. "
        f"Throughput was {reach['steps']:,.0f} policy steps/s across the batch.",
    )
    grasp = timings["GraspTarget"]
    peak = max(grasp, key=lambda v: v["steps"])
    d.result(
        "grasp",
        "The full scene costs more",
        f"At 64 environments a full-scene frame took {grasp[3]['median']/2:.1f} ms. "
        f"The highest measured throughput was {peak['steps']:,.0f} policy steps/s at {peak['envs']:,} environments. "
        f"One environment ran at {2000/grasp[0]['median']:.1f} frames/s.",
    )


def scaling(raw, scene):
    data = {}
    for key in CATHETER if scene == "aorta" else TISSUE:
        rows = read(raw / f"{key}-{scene}.json")
        expected = BATCHES[:-1] if key == "sofa" else BATCHES
        require(tuple(r["envs"] for r in rows) == expected, "Incomplete scaling run")
        for row in rows:
            require(
                row["finite"] and number(row["frame_ms_p50"]) > 0 and number(row["env_frames_per_s"]) > 0,
                "Invalid timing",
            )
            if key == "sofa" and scene == "tissue":
                require(
                    row.get("trajectories") == row["envs"] and row.get("seed") == 0
                    and (row.get("first_state"), row.get("last_state")) == (0, 40)
                    and (row["warmup"], row["frames"]) == (10, 30),
                    f"Unmatched SOFA tissue replay at {row['envs']} environments. Re-export and rerun that batch.",
                )
            row["fps"] = 1000 / row["frame_ms_p50"] if key == "sofa" else row["env_frames_per_s"] / row["envs"]
        data[key] = {r["envs"]: r for r in rows}
    return data


def cell(row, field):
    if not row:
        return "—"
    v = row[field]
    if field == "frame_ms_p50":
        return f"{v:,.2f}"
    if field == "fps" or v < 100:
        return f"{v:.1f}" if v >= 10 else f"{v:.2f}"
    return f"{v:,.0f}"


def dashboard(c, cat, tissue):
    d = c.doc
    a, h, s = [cat[k][64] for k in CATHETER]
    ti, tv, ts = [tissue[k][64] for k in TISSUE]
    gpu = a["device"]
    lead = f"On one {gpu}, i4h ran **64 catheter simulations at {a['fps']:.1f} frames/s each** and **16 tissue simulations at {tissue['i4h'][16]['fps']:.1f} frames/s each**."
    d.result(
        "speed",
        "**On one NVIDIA",
        lead + f" At 1,024 catheters, i4h ran at {cat['i4h'][1024]['fps']:.1f} frames/s per environment. "
        "These timings cover physics alone. The [Isaac Lab tasks](#isaac-lab-tasks-and-memory) also include observations, rewards and resets.",
    )
    header = "Configuration | Frames/s"
    table = d.table(header)
    for row, r in zip(table, (a, h, s), strict=True):
        row[1] = cell(r, "fps")
        if r is not s:
            row[2] = f"{r['mean_pct']:.4f}%"
            row[3] = f"{r['max_pct']:.2f}%"
    d.table(header, table)
    c.index.between("i4h ran at **", " frames/s per catheter**", cell(a, "fps"))
    c.index.between("compared with **", "** for [VBD at 128", cell(h, "fps"))
    c.index.between("SOFA ran at **", " frames/s**", cell(s, "fps"))
    factor = a["fps"] / h["fps"]
    error = round(a["mean_pct"], 4) - round(h["mean_pct"], 4)
    comparison = "a lower" if error < 0 else "a higher" if error > 0 else "the same"
    trade = (
        f"At 64 catheters, **i4h delivered {factor:.2f}× the frame rate of Newton VBD** "
        f"and had {comparison} mean segment length error."
    )
    start = "At 64 catheters, **i4h delivered"
    d.result(
        "tradeoff",
        start,
        trade + " The [iteration study](#how-many-vbd-iterations-does-the-catheter-need) explains why "
        "we used 128 VBD iterations per substep and shows how the [catheter shape](#catheter-shape-comparison) "
        "changed with the iteration count.",
    )
    t = f"With **64 tissue simulations** and five instruments per scene, i4h ran at **{ti['fps']:.1f} frames/s** per environment, VBD at **{tv['fps']:.1f}** and SOFA at **{ts['fps']:.2f}**. Both GPU solvers used eight iterations per substep."
    ratios = [tissue["i4h"][n]["fps"] / tissue["vbd"][n]["fps"] for n in BATCHES]
    d.result(
        "tissue",
        "**Tissue manipulation in 64",
        t
        + f" Across batch sizes, i4h delivered {min(ratios):.2f}–{max(ratios):.2f}× the throughput of VBD in the [tissue benchmark](#results-for-tissue-and-instruments).",
    )
    header = "Scene | Solver and work"
    table = d.table(header)
    for row, series in zip(table, [*cat.values(), *tissue.values()], strict=True):
        best = max(r["env_frames_per_s"] for r in series.values())
        sizes = [f"{n:,}" for n, r in series.items() if r["env_frames_per_s"] == best]
        row[2:] = [
            max(
                (f"{n:,}" for n, r in series.items() if r["fps"] >= threshold),
                key=lambda s: int(s.replace(",", "")),
                default="None",
            )
            for threshold in (60, 30)
        ]
        row.append(f"{best:,.0f} at " + " and ".join(sizes))
    d.table(header, table)


def scaling_tables(c, cat, tissue):
    d = c.doc
    for i, field in enumerate(("fps", "env_frames_per_s", "frame_ms_p50")):
        d.table(
            "Environments | i4h | VBD, 128 iterations | SOFA",
            [[f"{n:,}", *[cell(series.get(n), field) for series in cat.values()]] for n in BATCHES],
            i,
        )
    through, timing = [], []
    for n in BATCHES:
        rows = [series.get(n) for series in tissue.values()]
        rates = [cell(r, "env_frames_per_s") for r in rows[:2]]
        # The SOFA rates at 64 and 256 environments differ by only 0.02.
        rates.append(f"{rows[2]['env_frames_per_s']:.2f}" if rows[2] else "—")
        ratios = [f"{rows[0]['env_frames_per_s']/r['env_frames_per_s']:.2f}×" if r else "—" for r in rows[1:]]
        through.append([f"{n:,}", *rates, *ratios])
        timing.append([f"{n:,}", *[cell(r, key) for key in ("frame_ms_p50", "fps") for r in rows]])
    d.table("Environments | i4h | Newton", through)
    d.table("Environments | i4h ms", timing)
    a, h, s = [cat[k][64] for k in CATHETER]
    d.result(
        "latency",
        "**For interactive use",
        f"**For interactive use, read the frame rate per catheter.** At 64 catheters the median frame took "
        f"{a['frame_ms_p50']:.2f} ms for i4h, {h['frame_ms_p50']:.2f} ms for VBD at 128 iterations per substep, "
        f"and {s['frame_ms_p50']:.2f} ms for SOFA. The real-time budget is 16.67 ms.",
    )
    a, h = [cat[k][4096] for k in CATHETER[:-1]]
    d.result(
        "throughput",
        "**For parallel data generation",
        f"**For parallel data generation, read total throughput.** At 4,096 environments, i4h processed {a['env_frames_per_s']:,.0f} environment frames/s, "
        f"**{a['fps']/h['fps']:.2f}× the throughput of VBD** at 128 iterations. "
        f"SOFA peaked at {max(r['env_frames_per_s'] for r in cat['sofa'].values()):,.0f} environment frames/s.",
    )
    i, v, s = [tissue[k][1] for k in TISSUE]
    small, large = (tissue["sofa"][n] for n in (64, 1024))
    peaks = [max(tissue[k], key=lambda n: tissue[k][n]["env_frames_per_s"]) for k in TISSUE[:2]]
    d.result(
        "tissue-scaling",
        "Both GPU configurations reached",
        f"The highest tissue throughput occurred at {peaks[0]:,} environments for i4h and {peaks[1]:,} for VBD. "
        f"SOFA processed {small['env_frames_per_s']:.2f} environment frames/s at 64 environments and "
        f"{large['env_frames_per_s']:.2f} at 1,024. The corresponding per-environment rates were "
        f"{small['fps']:.2f} and {large['fps']:.2f} fps. "
        f"One environment took {i['frame_ms_p50']:.2f} ms per frame with i4h, {v['frame_ms_p50']:.2f} ms with VBD and {s['frame_ms_p50']:.2f} ms with SOFA. "
        "The largest batch contains nearly 23 million particles and 77 million tetrahedra.",
    )


def sweep(raw):
    rows = records(raw / "catheter-sweep.csv")
    data = {(int(r["envs"]), 0 if r["simulator"] == "i4h" else int(r["iterations"])): r for r in rows}
    require(len(data) == len(rows) == 60 and all(r["finite"] == "True" for r in rows), "Incomplete iteration study")
    return data


def iterations(c, raw):
    d = c.doc
    current, old = sweep(raw), sweep(c.base / "raw")
    require(current.keys() == old.keys(), "Changed iteration settings")
    for (n, k), r in current.items():
        for field, fmt in (("mean_pct", ".4f"), ("max_pct", ".2f"), ("frame_fps", ".2f")):
            c.score(
                f"{n} {'VBD '+str(k) if k else 'i4h'} {field}",
                old[n, k][field],
                r[field],
                fmt,
                higher=field == "frame_fps",
                detail=True,
            )
        if k == 1:
            c.score(f"{n} VBD 1 p95 ms", old[n, k]["frame_ms_p95"], r["frame_ms_p95"], detail=True)
    for k, label in ((0, "i4h"), (128, "VBD 128")):
        c.score(f"{label} mean error (64 envs, %)", old[64, k]["mean_pct"], current[64, k]["mean_pct"], ".4f")
    low, high = current[64, 1], current[64, 128]
    d.result(
        "sweep-64",
        "**64 catheters.** With [one VBD",
        f"**64 catheters.** With [one VBD iteration per substep](raw/vbd-aorta.json), each catheter ran at "
        f"{number(low['frame_fps']):.1f} fps with {number(low['mean_pct']):.4f}% mean segment length error. "
        f"At 128 iterations, the rate was {number(high['frame_fps']):.1f} fps and the error was {number(high['mean_pct']):.4f}%.",
    )
    one = [current[1, k] for k in (0, 1, 128)]
    header = "Final measure for one catheter"
    d.table(
        header,
        [
            [row[0], *[format(number(r[key]), fmt) + unit for r in one]]
            for row, (key, fmt, unit) in zip(
                d.table(header),
                (("length_m", ".3f", " m"), ("mean_pct", ".4f", "%"), ("max_pct", ".4f", "%")),
                strict=True,
            )
        ],
    )
    _, b, h = one
    d.result(
        "shape",
        "All three GPU runs advanced",
        f"All three GPU runs advanced the catheter root by 0.50 m. The final tip distances from i4h were {number(b['avg_tip_gap_mm']):.1f} mm "
        f"with 1 VBD iteration and {number(h['avg_tip_gap_mm']):.1f} mm with 128, in the enlarged scene.",
    )
    d.between("along the entire shaft. ", "*\n\n| Final measure", "The initial segment length was 50 mm.")
    powers = [
        k
        for n, k in current
        if n == 1
        and k > 0
        and k & (k - 1) == 0
        and (64, k) in current
        and all(float(current[j, k]["mean_pct"]) < 0.1 for j in (1, 64))
    ]
    finding = (
        f"The first tested power of two below 0.1% mean error in both batches was {min(powers)}."
        if powers
        else "No tested power of two brought both means below 0.1%."
    )
    r = current[64, 112]
    d.result(
        "iterations",
        "**Why show 128?",
        f"**Why show 128?** The scaling comparison uses the same iteration count as the original benchmark. {finding} "
        f"At 64 catheters, 112 iterations gave {number(r['max_pct']):.2f}% worst error at {number(r['frame_fps']):.1f} fps.",
    )
    candidates = [v for (n, k), v in current.items() if n == 1 and k > 0]
    m, w = [min(candidates, key=lambda r: number(r[key])) for key in ("mean_pct", "max_pct")]
    d.result(
        "single",
        "**One catheter.** The lowest",
        f"**One catheter.** VBD had its lowest mean error ({number(m['mean_pct']):.4f}%) at {m['iterations']} iterations "
        f"and its lowest worst error ({number(w['max_pct']):.4f}%) at {w['iterations']} iterations.",
    )
    header = "Solver per substep | Median ms/frame | Frames/s"
    table = d.table(header)
    for row in table:
        n = int(row[0].split()[1].replace(",", "")) if "VBD" in row[0] else 0
        r = current[1, n]
        row[1:] = [
            format(number(r[key]), fmt) + suffix
            for key, fmt, suffix in (
                ("frame_ms_p50", ",.2f", ""),
                ("frame_fps", ".2f", ""),
                ("mean_pct", ".4f", "%"),
                ("max_pct", ".4f", "%"),
            )
        ]
    d.table(header, table)
    gaps = [number(current[1, n]["avg_tip_gap_mm"]) for n in (128, 160, 192)]
    d.result(
        "shapes",
        "**More iterations did not",
        f"**Tip shape.** At 128, 160 and 192 iterations, the final tip distances from i4h "
        f"were {gaps[0]:.1f}, {gaps[1]:.1f} and {gaps[2]:.1f} mm in the enlarged scene. Only final coordinates were saved.",
    )
    d.between(
        "The study does not isolate these effects",
        "\n\n#### How often",
        " or identify the cause of any difference in tip shape.",
    )
    header = "Solver per substep | Median ms/frame | Mean error"
    table = d.table(header)
    batch_rows = records(raw / "large-batch.csv")
    by_solver = {(r["simulator"], int(r["iterations"])): r for r in batch_rows}
    expected = [("i4h", 1) if k == 0 else ("Newton VBD", k) for k in LARGE_BATCH]
    require(
        len(batch_rows) == len(expected) and by_solver.keys() == set(expected)
        and all(int(r["envs"]) == 4096 for r in batch_rows),
        "Unexpected large-batch solver rows",
    )
    large = [by_solver[k] for k in expected]
    for row, r in zip(table, large, strict=True):
        row[1:] = [
            f"{number(r['frame_ms_p50']):,.1f}",
            f"{number(r['mean_pct']):.4f}%",
            f"{number(r['max_pct']):.2f}%",
            f"{int(r['above_1_pct']):,}",
            f"{int(r['above_10_pct']):,}",
        ]
    d.table(header, table)
    d.result(
        "tails",
        "Across 4,096 catheters there are",
        f"Across 4,096 catheters there are 782,336 segments. {large[0]['above_10_pct']} exceeded 10% error with i4h, "
        f"{large[2]['above_10_pct']} with VBD at 128 iterations and {large[3]['above_10_pct']} at 256 iterations.",
    )


def render_performance(c):
    raw = c.folder / "raw"
    cat, tissue = [scaling(raw, scene) for scene in ("aorta", "tissue")]
    for scene, group in (("aorta", cat), ("tissue", tissue)):
        baseline = scaling(c.base / "raw", scene)
        for key, series in group.items():
            if key == "sofa":
                continue
            for n, r in series.items():
                prev = baseline[key][n]
                if n == 64 or scene == "tissue":
                    solver = {"i4h": "i4h", "vbd128": "VBD 128", "vbd": "VBD 8"}[key]
                    c.score(
                        f"{scene} {solver} ({n} envs) fps", prev["fps"], r["fps"], ".2f", higher=True, detail=n != 64
                    )
                c.score(f"{scene} {key} {n} p95 ms", prev["frame_ms_p95"], r["frame_ms_p95"], detail=True)
    dashboard(c, cat, tissue)
    scaling_tables(c, cat, tissue)
    iterations(c, raw)
    lab = (
        "Isaac Lab timings were retained from the previous report."
        if c.args.skip_lab
        else "Isaac Lab timings were also refreshed."
    )
    d = c.doc
    if c.args.skip_lab:
        for key, start in (("reach", "At 1,024 environments a policy step"), ("grasp", "The full scene costs more")):
            d.result(
                key,
                start,
                "The table retains the previous Isaac Lab measurements. The current run covered standalone physics only.",
            )
    d.result(
        "session",
        "The [saved results](raw/)",
        f"The [current GPU measurements](raw/) use revision `{c.revision[:8]}` on {cat['i4h'][1]['device']}, "
        f"Python {platform.python_version()}, Newton {importlib.metadata.version('newton')} and Warp {importlib.metadata.version('warp-lang')}. "
        f"{lab} The SOFA CPU timings are retained from the published benchmarks. "
        "Cross-session timing differences can include hardware and system load.",
    )
    d.between(
        "## Test machine\n\n",
        "| Part | Details |",
        "The following table records the original benchmark environment.\n\n",
    )
    d.between("The catheter runs used ", "[this i4h revision]", "the current checkout. The original benchmark used ")
