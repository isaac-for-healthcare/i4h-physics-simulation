# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NVBug 7048561: independent-process variation of regional peak displacement.

From numerical_sim/:
uv run python validation/repeatability/endoluminal-repeatability/repro/measure.py --output /path/to/evidence
Every trial is a separate process. No acceptance threshold is inferred or changed.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

WORKSPACE = Path(__file__).resolve().parents[4]


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_case(output):
    """The QA regional_case fixture, with each current material provider present once.

    tests/runtime/helpers.py:regional_case already inserts a vessel provider, while
    current aorta_centreline.yaml now authors one. Retain the authored provider
    rather than inserting a duplicate. Regional membership and actions follow QA.
    """
    from i4h_host.composition import resolve_case

    config = yaml.safe_load(resolve_case("aorta_centreline").read_text())
    config["assets"]["catheter"]["regions"] = "${DATA}/vessels/instrument_regions.yaml"
    # The loader also accepts the mapping itself. Keep the case valid after the campaign is moved.
    config["assets"]["aorta"]["centreline"]["regions"] = {
        "schema_version": 1, "default": "unassigned",
        "branches": {0: "branch_0", 1: "branch_1", 2: "branch_2"},
    }
    materials = {"rod_direct": {"type": "rod_direct_material", "id": "catheter_material", "body": "catheter"},
                 "rod_pbd": {"type": "rod_pbd_material", "id": "vessel_material", "body": "aorta"}}
    providers = {(s["type"], s.get("body")) for s in config["systems"]}
    systems = []
    for system in config["systems"]:
        material = materials.get(system["type"])
        if material and (material["type"], material["body"]) not in providers:
            systems.append(material)
        systems.append(system)
    config["systems"] = systems
    # The fixture's UI declaration is omitted: no UI is constructed by this headless measurement.
    path = output / "case.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def source_hashes(data):
    paths = [WORKSPACE / "uv.lock", Path(__file__).resolve()]
    for package in ("physics", "endoluminal", "host", "surgical", "assessment"):
        paths.extend(sorted((WORKSPACE / package / "src").rglob("*.py")))
        paths.extend(sorted((WORKSPACE / package / "src").rglob("*.yaml")))
    hashes = {p.relative_to(WORKSPACE).as_posix(): digest(p) for p in paths if p.is_file()}
    assets = sorted((data / "vessels" / "aorta_centreline").rglob("*"))
    assets += [data / "vessels" / "AortaWithVesselsStatic.usdc", data / "vessels" / "instrument_regions.yaml"]
    hashes.update({"${DATA}/" + p.relative_to(data).as_posix(): digest(p) for p in assets if p.is_file()})
    return hashes


def gpu_metadata():
    """Keep the same-device check without publishing hardware serials."""
    info = command("nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader")
    devices = []
    for line in info.splitlines():
        name, uuid, driver = line.rsplit(", ", 2)
        devices.append(f"{name}, sha256:{hashlib.sha256(uuid.encode()).hexdigest()}, {driver}")
    return "\n".join(devices)


def worker(args):
    import i4h_physics
    import warp as wp
    from i4h_endoluminal.systems.rods.catheter_control import CatheterControl
    from i4h_host.composition import load_case

    if not Path(i4h_physics.__file__).resolve().is_relative_to(WORKSPACE):
        raise RuntimeError("imported physics from a different checkout")
    target = args.output / f"{args.mode}-{args.trial:02d}"
    target.mkdir()
    started = time.perf_counter()
    sim = load_case(str(args.output / "case.yaml"), envs=2, data=str(args.data))
    sim.cuda_graph = args.mode == "captured"
    sim.prepare()
    if (sim.graph is not None) != sim.cuda_graph:
        raise RuntimeError("requested graph mode was not prepared")
    scene = sim.scene
    body = scene.body("aorta")
    control = next(s for s in sim.systems if isinstance(s, CatheterControl))
    names = list(body.regions.names)
    edges, member = body.tree.edges[0], body.regions.edge
    nodes = [np.unique(edges[member == i].reshape(-1)) for i in range(len(names))]
    if any(not idx.size for idx in nodes):
        raise RuntimeError("region has no nodes")
    initial = scene.field("q", body).numpy().copy()
    trace = np.empty((args.steps, len(names), scene.envs), np.float32)
    checkpoint_frames, checkpoints = [0], [initial]
    actions = np.zeros((args.steps, scene.envs, 3), np.float32)
    actions[:, :, 0] = np.linspace(0.4, 0.7, scene.envs)
    actions[:120, :, 1] = 0.15
    actions[:60, :, 2] = 0.1
    actions[60:120, :, 2] = -0.1
    for frame in range(args.steps):
        control.actions.assign(actions[frame])
        sim.step()
        q = scene.field("q", body).numpy()
        if not (np.isfinite(scene.q.numpy()).all() and np.isfinite(scene.qd.numpy()).all()):
            raise RuntimeError(f"non-finite state at frame {frame + 1}")
        # Match QA: float32 Euclidean node displacement, maximum over each region.
        distance = np.linalg.norm(q - initial, axis=2)
        for region, idx in enumerate(nodes):
            trace[frame, region] = distance[:, idx].max(axis=1)
        if (frame + 1) % 60 == 0 or frame + 1 == args.steps:
            checkpoint_frames.append(frame + 1)
            checkpoints.append(q.copy())
        if (frame + 1) % 120 == 0:
            print(f"{args.mode} trial {args.trial}: {frame + 1}/{args.steps}", flush=True)
    wp.synchronize()
    peak = trace.max(axis=0)
    np.savez_compressed(target / "arrays.npz", region_names=np.asarray(names), regional_displacement=trace,
                        peak=peak, peak_frame=trace.argmax(axis=0) + 1,
                        checkpoint_frames=np.asarray(checkpoint_frames), vessel_q=np.asarray(checkpoints),
                        initial_q=initial, final_scene_q=scene.q.numpy(), final_scene_qd=scene.qd.numpy(),
                        edges=edges, region_membership=member, actions=actions)
    packages = {n: importlib.metadata.version(n) for n in ("numpy", "warp-lang", "newton", "usd-core")}
    # Registry wheels carry the package version but have no direct installation URL.
    origin = importlib.metadata.distribution("newton").read_text("direct_url.json")
    vcs = json.loads(origin).get("vcs_info") if origin else None
    newton_origin = {"vcs_info": vcs} if vcs else None
    result = {"mode": args.mode, "trial": args.trial, "steps": args.steps, "envs": scene.envs,
              "dt": sim.dt, "substeps": sim.substeps, "iterations": sim.iterations,
              "graph_prepared": sim.graph is not None, "units": "scene_units", "finite_all_frames": True,
              "elapsed_seconds_including_load": time.perf_counter() - started,
              "region_peak": {name: peak[i].tolist() for i, name in enumerate(names)},
              "node_counts": {name: len(idx) for name, idx in zip(names, nodes)},
              "initial_q_sha256": hashlib.sha256(initial.tobytes()).hexdigest(),
              "packages": packages, "newton_origin": newton_origin, "python": sys.version,
              "gpu": gpu_metadata(),
              "physics_source": Path(i4h_physics.__file__).resolve().relative_to(WORKSPACE).as_posix()}
    write_json(target / "result.json", result)
    print(json.dumps(result, allow_nan=False), flush=True)


def summarize(output, modes, trials):
    summary = {"metric": "max absolute difference of 600-step regional peak displacement across regions/envs",
               "units": "scene_units", "modes": {}}
    for mode in modes:
        results, arrays = [], []
        for trial in range(1, trials + 1):
            folder = output / f"{mode}-{trial:02d}"
            results.append(json.loads((folder / "result.json").read_text()))
            with np.load(folder / "arrays.npz") as raw:
                # Recompute the peaks from retained per-frame regional measurements.
                np.testing.assert_array_equal(raw["regional_displacement"].max(axis=0), raw["peak"])
                arrays.append(raw["peak"].copy())
        initial = {r["initial_q_sha256"] for r in results}
        if len(initial) != 1:
            raise RuntimeError(f"{mode}: trials have different initial states")
        values = np.asarray(arrays, np.float64)
        pairs = []
        for first in range(trials):
            for second in range(first + 1, trials):
                difference = np.abs(values[first] - values[second])
                region, env = np.unravel_index(difference.argmax(), difference.shape)
                pairs.append({"trials": [first + 1, second + 1], "difference": float(difference[region, env]),
                              "region": list(results[0]["region_peak"])[region], "env": int(env)})
        spread = values.max(axis=0) - values.min(axis=0)
        summary["modes"][mode] = {
            "trials": trials, "pairs": pairs, "largest_pair": max(pairs, key=lambda p: p["difference"]),
            "median_pair_difference": float(np.median([p["difference"] for p in pairs])),
            "region_ranges": {name: {"min": values[:, i].min(axis=0).tolist(),
                                      "max": values[:, i].max(axis=0).tolist(), "spread": spread[i].tolist()}
                              for i, name in enumerate(results[0]["region_peak"])},
            "all_finite": all(r["finite_all_frames"] for r in results),
            "packages": results[0]["packages"], "gpu": results[0]["gpu"]}
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=os.environ.get("I4H_DATA", WORKSPACE / "data"))
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--modes", nargs="+", choices=("captured", "eager"), default=["captured", "eager"])
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("captured", "eager"), help=argparse.SUPPRESS)
    parser.add_argument("--trial", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output, args.data = args.output.resolve(), args.data.resolve()
    if args.steps < 1 or args.trials < 2:
        parser.error("steps must be positive and trials at least two")
    if args.worker:
        worker(args)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    case = make_case(args.output)
    hashes = source_hashes(args.data)
    manifest = {"bug": "7048561", "trials_per_mode": args.trials, "modes": args.modes, "steps": args.steps,
                "case_sha256": digest(case), "source_hashes": hashes,
                "source_commit": command("git", "-C", str(WORKSPACE), "rev-parse", "HEAD"),
                "dirty": bool(command("git", "-C", str(WORKSPACE), "status", "--short")),
                "platform": platform.platform(), "python": sys.version,
                "gpu_start": command("nvidia-smi", "--query-gpu=name,driver_version,utilization.gpu,memory.used",
                                     "--format=csv,noheader")}
    write_json(args.output / "manifest.json", manifest)
    for mode in args.modes:
        for trial in range(1, args.trials + 1):
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--mode", mode,
                   "--trial", str(trial), "--steps", str(args.steps), "--output", str(args.output),
                   "--data", str(args.data)]
            log = args.output / f"{mode}-{trial:02d}.log"
            print(f"Starting {mode} trial {trial}/{args.trials}; log: {log}", flush=True)
            with log.open("w") as stream:
                completed = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=False)
            if completed.returncode:
                raise RuntimeError(f"{mode} trial {trial} failed ({completed.returncode}); see {log}")
            # Keep the original diagnostic log on failure. Successful logs accompany the portable case.
            text = log.read_text()
            for root, label in ((args.output, "${CAMPAIGN}"), (args.data, "${DATA}"), (WORKSPACE, "${WORKSPACE}"),
                                (Path(sys.prefix), "${ENV}"), (Path.home(), "${HOME}")):
                text = text.replace(str(root) + "/", label + "/")
            log.write_text(text)
            print(f"Completed {mode} trial {trial}/{args.trials}", flush=True)
    if hashes != source_hashes(args.data) or manifest["case_sha256"] != digest(case):
        raise RuntimeError("source, assets or case changed during campaign")
    write_json(args.output / "integrity.json", {"source_assets_case_unchanged": True})
    print(json.dumps(summarize(args.output, args.modes, args.trials), indent=2), flush=True)


if __name__ == "__main__":
    main()
