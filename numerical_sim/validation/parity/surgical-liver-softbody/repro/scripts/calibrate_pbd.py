# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fit PBD spring/volume gains separately to frozen VBD, FEBio or SOFA states."""
import argparse
import hashlib
import importlib.metadata
import itertools
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = {"vbd": "newton_vbd_s20i40_h12", "febio": "febio_neohookean_h12", "sofa": "sofa_neohookean_h12"}
TOL = 1e-4  # maximum nodal motion per second, metres
LIMITS = {"rms_mm": 5.0, "max_mm": 11.0, "increment_rms_mm": 2.0, "increment_max_mm": 8.0}


def simulate(proto, spring, volume, substeps, iterations):
    """Nine independent liver worlds; the first 1986 rows are corresponding markers."""
    from i4h_surgical.config import load_case, read_case

    cfg = read_case("liver_h12")
    cfg.pop("render", None)
    cfg.pop("instruments", None)
    cfg["assets"]["liver"]["parts"]["liver"].update(spring=spring, volume=volume)
    cfg["sim"].update(envs=9, dt=1 / 60, substeps=substeps, iterations=iterations)
    cfg["systems"] = [{"type": "particles", "damping": 0.97, "max_velocity": 5.0},
                      {"type": "tet", "body": "liver", "model": "pbd"}]
    sim = load_case(cfg)
    scene, body = sim.scene, sim.scene.body("liver")
    count = body.count
    assert scene.main.width == count and scene.layout(body)[0] == 0

    def positions():
        x = scene.q.numpy().reshape(9, count, 3)
        if not np.isfinite(x).all():
            raise ValueError("nonfinite PBD state")
        return x

    def settle():
        last = positions()
        for second in range(30):
            for _ in range(60):
                sim.step()
            x = positions()
            motion = np.linalg.norm(x - last, axis=2).max(axis=1)
            if motion.max() < TOL:
                return motion, second + 1
            last = x
        return motion, 30

    x0 = positions()
    mesh = np.load(ROOT / "data/liver_ref_h12.npz", allow_pickle=False)
    if not np.allclose(x0, mesh["points"][None, :, :], rtol=0, atol=1e-7):
        raise ValueError("shipped liver_h12 geometry differs from bundled reference mesh")
    im = scene.inv_mass.numpy().reshape(9, count)
    if not np.array_equal(np.flatnonzero(im[0, :1986] == 0), proto["pinned"]):
        raise ValueError("pin IDs differ from reference")
    settle_motion, settle_seconds = settle()
    settled = positions()
    mask = np.zeros((9, count), dtype=bool)
    target = settled.copy()
    for test in proto["tests"]:
        i = test["id"]
        mask[i, test["patch"]] = True
        target[i, test["patch"]] += np.asarray(test["u"])
    im[mask] = 0
    scene.inv_mass.assign(im.reshape(-1))
    ramp = round(proto["ramp_s"] * 60)
    for frame in range(ramp + round(proto["hold_s"] * 60)):
        goal = (settled + min(1.0, (frame + 1) / ramp) * (target - settled))[mask]
        for name in ("q", "q_prev"):
            arr = getattr(scene, name)
            x = arr.numpy().reshape(9, count, 3)
            x[mask] = goal
            arr.assign(x.reshape(-1, 3))
        sim.step()
    motion, seconds = settle()
    return {"x": positions()[:, :1986], "x0": x0[:, :1986], "x_settled": settled[:, :1986],
            "settle_motion": settle_motion, "steady_motion": motion,
            "settle_seconds": settle_seconds, "steady_seconds": seconds, "config": cfg}


def load_reference(name):
    directory = ROOT / "results" / REFERENCES[name]
    states, hashes = [], {}
    for i in range(9):
        p = directory / f"test_{i}.npz"
        with np.load(p, allow_pickle=False) as d:
            state = {k: d[k].copy() for k in d.files}
        if not bool(state.get("ok", True)):
            raise ValueError(f"failed reference state {i}")
        for k in ("x", "x0"):
            if state[k].shape != (1986, 3) or not np.isfinite(state[k]).all():
                raise ValueError(f"invalid reference {i}/{k}")
        if "x_settled" in state and (state["x_settled"].shape != (1986, 3) or not np.isfinite(state["x_settled"]).all()):
            raise ValueError(f"invalid reference equilibrium {i}")
        for residual in ("settle_motion", "steady_motion"):
            if residual in state and (not np.isfinite(state[residual]).all() or np.max(state[residual]) >= TOL):
                raise ValueError(f"reference state {i} did not settle")
        states.append(state)
        hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return states, hashes


def metric(delta, displacement):
    e = np.linalg.norm(delta, axis=1)
    scale = np.sqrt(np.mean(np.sum(displacement**2, axis=1)))
    if scale <= 0:
        raise ValueError("reference displacement is zero")
    return {"rms_mm": float(1000 * np.sqrt(np.mean(e**2))), "max_mm": float(1000 * e.max()),
            "relative_rms": float(np.sqrt(np.mean(e**2)) / scale)}


def score(result, ref, proto, reference):
    rows = []
    for i, test in enumerate(proto["tests"]):
        if reference == "vbd":
            # newton_run.py places each case 0.5 m apart on x in float32 and
            # subtracts its world offset in float64 when exporting coordinates.
            # Require exact rest-marker equality after that same conversion.
            # The final/equilibrium coordinates and all metrics are untouched.
            offset = np.array([0.5 * i, 0., 0.], dtype=np.float32)
            local = result["x0"][i]
            world = local.astype(np.float32) + offset
            expected = world.astype(np.float64) - offset.astype(np.float64)
            if len(np.unique(expected, axis=0)) != 1986 or not np.array_equal(expected, ref[i]["x0"]):
                raise ValueError("Newton rest positions or marker ordering differ after the world transform")
        elif not np.allclose(result["x0"][i], ref[i]["x0"], rtol=0, atol=1e-7):
            raise ValueError("reference rest positions or marker ordering differ")
        row = {"state": i, **metric(result["x"][i] - ref[i]["x"], ref[i]["x"] - ref[i]["x0"])}
        row["within_limits"] = row["rms_mm"] <= LIMITS["rms_mm"] and row["max_mm"] <= LIMITS["max_mm"]
        row["settled"] = bool(max(result["settle_motion"][i], result["steady_motion"][i]) < TOL)
        if i:
            free = np.ones(1986, dtype=bool)
            free[proto["pinned"] + test["patch"]] = False
            ds = result["x"][i] - result["x_settled"][i]
            dr = ref[i]["x"] - ref[i].get("x_settled", ref[0]["x"])
            inc = metric((ds - dr)[free], dr[free])
            row["increment"] = inc
            row["within_limits"] &= inc["rms_mm"] <= LIMITS["increment_rms_mm"] and inc["max_mm"] <= LIMITS["increment_max_mm"]
        row["passed"] = bool(row["within_limits"] and row["settled"])
        rows.append(row)
    return rows


def gains(value):
    values = [float(v) for v in value.split(",")]
    if not values or not all(np.isfinite(v) and v > 0 for v in values):
        raise argparse.ArgumentTypeError("gains must be positive finite comma-separated numbers")
    return values


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", required=True, choices=REFERENCES)
    ap.add_argument("--spring", type=gains, default=gains("0.5,1,1.5"))
    ap.add_argument("--volume", type=gains, default=gains("0.1,0.5,1"))
    ap.add_argument("--substeps", type=int, default=8)
    ap.add_argument("--iterations", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if min(a.substeps, a.iterations) < 1:
        ap.error("substeps and iterations must be positive")
    a.out.mkdir(parents=True, exist_ok=False)
    proto = json.loads((ROOT / "data/protocol.json").read_text())
    ref, hashes = load_reference(a.reference)
    candidates = []
    best = None
    for spring, volume in itertools.product(a.spring, a.volume):
        result = simulate(proto, spring, volume, a.substeps, a.iterations)
        rows = score(result, ref, proto, a.reference)
        # Fit 0-4 only; states 5-8 never select gains.
        objective = float(np.mean([r["relative_rms"] for r in rows[:5]]) +
                          np.mean([r["increment"]["relative_rms"] for r in rows[1:5]]))
        candidate = {"spring": spring, "volume": volume, "objective": objective,
                     "fit_settled": all(r["settled"] for r in rows[:5]), "states": rows}
        candidates.append(candidate)
        rank = (not candidate["fit_settled"], objective)
        if best is None or rank < best[0]:
            best = (rank, candidate, result)
        print(f"spring={spring:g} volume={volume:g} fit objective={objective:.4g}", flush=True)
    _, chosen, result = best
    for i in range(9):
        np.savez_compressed(a.out / f"test_{i}.npz", **{k: result[k][i] for k in
                            ("x", "x0", "x_settled", "settle_motion", "steady_motion")})
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    output = {"reference": a.reference, "reference_sha256": hashes, "commit": commit,
              "fit_states": [0, 1, 2, 3, 4], "held_out_states": [5, 6, 7, 8], "limits": LIMITS,
              "config": result["config"], "selected": chosen, "candidates": candidates,
              "settle_seconds": result["settle_seconds"], "steady_seconds": result["steady_seconds"],
              "passed": all(r["passed"] for r in chosen["states"]),
              "versions": {p: importlib.metadata.version(p) for p in ("newton", "warp-lang", "numpy")}}
    (a.out / "calibration.json").write_text(json.dumps(output, indent=2) + "\n")
    print(f"Selected spring={chosen['spring']:g}, volume={chosen['volume']:g}; all-state pass={output['passed']}")
    return 0 if output["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
