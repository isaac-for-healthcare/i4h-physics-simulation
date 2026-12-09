# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the protocol tests in i4h-sim (cases/liver.yaml, chole 8 x 8 loop), one env per (test, material).

Phase 1: every env settles under gravity from rest (until the max particle motion over one second
drops below TOL, capped at SETTLE_MAX_S). Phase 2: each env's patch particles get inv_mass 0 and are
moved from their settled position by u, ramped over ramp_s, then held. Positions are stored at the
end of the protocol hold (`x_short`, the "short test") and after continuing to steady state (`x`).

    python scripts/i4h_run.py [--mass lumped|uniform] [--scale 1.0] [--spring 1.0] [--volume 1.0] [--mesh data/liver_ref_h8.npz] [--tag name]
    python scripts/i4h_run.py --model xpbd --mesh data/liver_ref_h12.npz --tag xpbd_s8i8_h12

--model xpbd runs i4h's opt-in XPBD tet tissue (tet.model: xpbd; edge distance + tet volume constraints with
compliance 1 / (k dt^2), multipliers kept over the substep, Jacobi-averaged). Unless --spring / --volume are given,
the stiffnesses come from the material (Lister E, nu) by small-strain homogenisation, no fitting:
  edges:  an edge-spring network has mu_net = k sum(L^2) / (15 V) (and lambda_net = mu_net), so k_edge = 15 mu V / sum(L^2)
  volume: C = V - V0 with energy k/2 C^2 = (K_v / V0)/2 dV^2, K_v = K - 5 mu / 3 = lambda - mu (the network's own bulk
          is 5 mu / 3), one value per part: k_vol = (lambda - mu) / mean(V0)

--scale runs the same mesh, pins and displacements scaled up (e.g. 7.2147 = chole_tet_med size) and
divides the results back, so they compare 1:1 with the real-scale FEM. `simulate` is also used by
i4h_sweep.py with a different (spring, volume) per env.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml
from i4h_physics.systems import Tet
from i4h_surgical.config import load_case, read_case

SPLIT = True

ROOT = Path(__file__).resolve().parents[1]
FPS = 60
TOL = 1e-4          # m of max particle motion over one second (at real scale)
SETTLE_MAX_S = 30.0
STEADY_MAX_S = 30.0


def mesh_vtu(mesh):
    """data/liver_ref_h8.npz (refine_liver.py: original surface nodes first, interior after) -> a .vtu next to it."""
    src = ROOT / mesh
    if src.suffix == ".vtu":
        return src
    dst = src.with_suffix(".vtu")
    if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
        import meshio
        m = np.load(src)
        meshio.write(dst, meshio.Mesh(m["points"], [("tetra", m["tets"])]))
    return dst


def xpbd_stiffness(mesh, mat):
    """(k_edge [N/m], k_vol [N/m^5]) for tet.model xpbd from E, nu (see the module docstring)."""
    m = np.load(ROOT / mesh)
    p, t = m["points"].astype(np.float64), m["tets"].astype(np.int64)
    e = np.sort(t[:, [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]].reshape(-1, 2), axis=1)
    e = np.unique(e, axis=0)
    a, b, c, d = (p[t[:, i]] for i in range(4))
    v0 = np.abs(np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))) / 6
    E, nu = mat["E"], mat["nu"]
    mu, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
    k_edge = 15 * mu * v0.sum() / (np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1) ** 2).sum()
    return float(k_edge), float((lam - mu) / v0.mean()), len(e)


def simulate(proto, tests, mass="lumped", scale=1.0, spring=None, volume=None, verbose=True, mesh=None, model=None, loop=None, relaxation=None):
    """tests: protocol test dicts, one per env; spring/volume: per-env gains (None = the case's 1.0); mesh: a refined
    mesh (refine_liver.py npz) instead of the case's. Returns (E, n, 3) arrays at real scale for the first
    len(protocol surface) particles (the shared original nodes; `*_all` keep every particle) plus convergence info."""
    E = len(tests)
    cfg = read_case("liver")
    if mesh:
        cfg["assets"]["liver"]["path"] = str(mesh_vtu(mesh))
    cfg["sim"]["envs"] = E
    if loop:  # (substeps, iterations) instead of the case's 8 x 8
        cfg["sim"]["substeps"], cfg["sim"]["iterations"] = loop
    if model:
        next(x for x in cfg["systems"] if x["type"] == "tet")["model"] = model
    if relaxation is not None:
        next(x for x in cfg["systems"] if x["type"] == "tet")["relaxation"] = relaxation
    if SPLIT:
        cfg.pop("render", None)  # headless: the split packages take no render section
    else:
        cfg["render"] = {"backend": "noop"}
    asset = cfg["assets"]["liver"]
    asset["scale"] = scale
    for p in asset["pins"]:
        p["center"] = [c * scale for c in p["center"]]
        p["radius"] *= scale
    cfg["instruments"]["probe"]["initial"]["position"] = [0.0, -0.2 * scale, 0.0]
    sim = load_case(cfg)
    s = sim.scene
    body = s.body("liver")
    off, stride = s.layout(body)
    n = body.count
    assert s.main.world_major and off == 0 and stride == s.main.width == n, "runner assumes the liver alone in the main block"

    n0 = len(proto["surface"])
    im = s.inv_mass.numpy().reshape(E, n)
    pinned = np.flatnonzero(im[0] == 0)
    assert np.array_equal(pinned[pinned < n0], np.array(proto["pinned"])), "pinned set differs from protocol"
    if mass == "uniform":  # chole_tet_med: every particle the same mass
        im[im > 0] = 1.0 / 0.1
        s.inv_mass.assign(im.reshape(-1))
    tet = next(x for x in sim.systems if isinstance(x, Tet))
    if spring is not None:
        tet.spring.assign(np.asarray(spring, np.float32).reshape(E, 1))
    if volume is not None:
        tet.volume.assign(np.asarray(volume, np.float32).reshape(E, 1))
    q0 = s.q0.numpy().reshape(E, n, 3)

    def q():
        return s.q.numpy().reshape(E, n, 3)

    def run_until_steady(max_s):
        last, f = q(), 0
        while True:
            sim.step()
            f += 1
            if f % FPS == 0:
                cur = q()
                motion = np.linalg.norm(cur - last, axis=2).max(axis=1) / scale  # per env
                last = cur
                if motion.max() < TOL or f >= max_s * FPS:
                    return f, motion

    t0 = time.time()
    settle_frames, settle_motion = run_until_steady(SETTLE_MAX_S)
    settled = q()
    patch_mask = np.zeros((E, n), bool)
    target = settled.copy()
    for e, test in enumerate(tests):
        if test["patch"]:
            idx = np.array(test["patch"])
            patch_mask[e, idx] = True
            target[e, idx] += np.array(test["u"]) * scale
    im = s.inv_mass.numpy().reshape(E, n)
    im[patch_mask] = 0.0
    s.inv_mass.assign(im.reshape(-1))
    ramp = max(1, int(round(proto["ramp_s"] * FPS)))

    def drive(f):  # patch rows of q (and q_prev, so they carry no velocity) to the ramped target
        w = min(1.0, (f + 1) / ramp)
        goal = (settled + w * (target - settled))[patch_mask]
        for name in ("q", "q_prev"):
            arr = getattr(s, name)
            cur = arr.numpy().reshape(E, n, 3)
            cur[patch_mask] = goal
            arr.assign(cur.reshape(-1, 3))

    hold = ramp + int(round(proto["hold_s"] * FPS))
    for f in range(hold):
        drive(f)
        sim.step()
    x_short = q()
    load_frames, load_motion = run_until_steady(STEADY_MAX_S)
    x = q()
    if verbose:
        print(f"settle {settle_frames / FPS:.0f} s (max motion {1000 * settle_motion.max():.3f} mm/s), "
              f"load steady after +{load_frames / FPS:.0f} s (max motion {1000 * load_motion.max():.3f} mm/s), wall {time.time() - t0:.1f} s")
    return {"x": x[:, :n0] / scale, "x_short": x_short[:, :n0] / scale, "x0": q0[:, :n0] / scale,
            "x_settled": settled[:, :n0] / scale, "x_all": x / scale, "x0_all": q0 / scale,
            "settle_motion": settle_motion, "steady_motion": load_motion, "cfg": cfg}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mass", default="lumped", choices=["lumped", "uniform"])
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--spring", type=float, default=None)
    ap.add_argument("--volume", type=float, default=None)
    ap.add_argument("--tag", default="rerun_cj")
    ap.add_argument("--mesh", default="data/liver_ref_h12.npz", help="refined mesh, e.g. data/liver_ref_h8.npz")
    ap.add_argument("--model", default="xpbd", choices=["pbd", "xpbd"], help="tet.model (case default pbd)")
    ap.add_argument("--substeps", type=int, default=8)
    ap.add_argument("--iterations", type=int, default=64)
    ap.add_argument("--relaxation", type=float, default=4.0, help="tet.relaxation (xpbd consistent Jacobi branch)")
    a = ap.parse_args()
    proto = json.loads((ROOT / "data/protocol.json").read_text())
    tests = proto["tests"]
    E = len(tests)
    if a.model == "xpbd" and (a.spring is None or a.volume is None):
        ke, kv, ne = xpbd_stiffness(a.mesh or "data/liver_ref_h12.npz", proto["material"])
        a.spring = ke if a.spring is None else a.spring
        a.volume = kv if a.volume is None else a.volume
        print(f"xpbd stiffness from E, nu: k_edge {a.spring:.4g} N/m, k_vol {a.volume:.4g} N/m^5 ({ne} edges)", flush=True)
    sp = None if a.spring is None else [a.spring] * E
    vo = None if a.volume is None else [a.volume] * E
    r = simulate(proto, tests, a.mass, a.scale, sp, vo, mesh=a.mesh, model=a.model, relaxation=a.relaxation,
                 loop=(a.substeps or 8, a.iterations or 8) if (a.substeps or a.iterations) else None)
    out = ROOT / "results" / f"i4h_{a.tag or a.mass + ('' if a.scale == 1 else f'_x{a.scale:g}')}"
    out.mkdir(parents=True, exist_ok=True)
    for e, test in enumerate(tests):
        np.savez(out / f"test_{test['id']}.npz", x=r["x"][e], x_short=r["x_short"][e], x0=r["x0"][e],
                 x_settled=r["x_settled"][e], steady_motion=r["steady_motion"][e], x_all=r["x_all"][e], x0_all=r["x0_all"][e])
    (out / "config.yaml").write_text(yaml.safe_dump({"mass": a.mass, "scale": a.scale, "spring": a.spring, "volume": a.volume, "mesh": a.mesh,
                                                     "model": a.model or "pbd", "substeps": r["cfg"]["sim"]["substeps"],
                                                     "iterations": r["cfg"]["sim"]["iterations"], "relaxation": a.relaxation, "tol": TOL, "case": r["cfg"]}, sort_keys=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
