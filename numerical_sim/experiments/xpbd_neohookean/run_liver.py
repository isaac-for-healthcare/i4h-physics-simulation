# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the archived coloured Gauss-Seidel neo-Hookean XPBD liver experiment."""
import argparse
import json
import time
from pathlib import Path

import newton
import numpy as np
import warp as wp
import yaml

ROOT = Path(__file__).resolve().parent
FPS = 60
TOL = 1e-4          # m of max node motion over one second
SETTLE_MAX_S = 40.0
STEADY_MAX_S = 40.0
SPACING = 0.5       # m between liver copies along x


@wp.kernel
def damp_velocity(qd: wp.array(dtype=wp.vec3), factor: float):
    i = wp.tid()
    qd[i] = qd[i] * factor


@wp.kernel
def drive_rows(q: wp.array(dtype=wp.vec3), qd: wp.array(dtype=wp.vec3), idx: wp.array(dtype=wp.int32),
               start: wp.array(dtype=wp.vec3), target: wp.array(dtype=wp.vec3), w: wp.array(dtype=float)):
    k = wp.tid()
    i = idx[k]
    q[i] = start[k] + w[0] * (target[k] - start[k])
    qd[i] = wp.vec3(0.0, 0.0, 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.set_defaults(solver="xpbd_fixed")
    ap.add_argument("--mesh", default="data/liver_ref_h12.npz")
    ap.add_argument("--tag", default="s8i8")
    ap.add_argument("--substeps", type=int, default=8)
    ap.add_argument("--iterations", type=int, default=8)
    ap.add_argument("--damp", type=float, default=0.02, help="velocity reduction per substep (settling only)")
    ap.add_argument("--relaxation", type=float, help="XPBD soft_body_relaxation (default: Newton 0.9 for xpbd, 1.0 for xpbd_fixed, 4.0 for xpbd_jacobi)", default=None)
    ap.add_argument("--tests", default=None, help="comma-separated test ids (default all)")
    ap.add_argument("--no-graph", action="store_true", help="launch kernels one by one instead of a CUDA graph per frame")
    a = ap.parse_args()

    proto = json.loads((ROOT / "data/protocol.json").read_text())
    info = json.loads((ROOT / "data/liver_info.json").read_text())
    tests = proto["tests"] if a.tests is None else [proto["tests"][int(t)] for t in a.tests.split(",")]
    E = len(tests)
    m = np.load(ROOT / a.mesh)
    pts, tets = m["points"].astype(np.float64), m["tets"].astype(np.int64)
    n, n0 = len(pts), len(proto["surface"])
    mat = proto["material"]
    Ey, nu, rho = mat["E"], mat["nu"], mat["rho"]
    mu, lam = Ey / (2 * (1 + nu)), Ey * nu / ((1 + nu) * (1 - 2 * nu))

    pinned = np.flatnonzero(np.linalg.norm(pts - np.array(info["pin_center"]), axis=1) <= info["pin_radius"])
    assert np.array_equal(pinned[pinned < n0], np.array(proto["pinned"])), "pinned set differs from protocol"

    wp.init()
    builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=tuple(proto["gravity"]))
    offsets = np.array([[SPACING * e, 0.0, 0.0] for e in range(E)])
    for e in range(E):
        builder.add_soft_mesh(pos=wp.vec3(*offsets[e]), rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(0.0, 0.0, 0.0),
                              vertices=pts.tolist(), indices=tets.reshape(-1).tolist(), density=rho,
                              k_mu=mu, k_lambda=lam, k_damp=0.0, add_surface_mesh_edges=False)
    for e in range(E):
        for i in pinned:
            builder.particle_mass[e * n + i] = 0.0
    if a.solver == "vbd":
        builder.color()
    model = builder.finalize()
    if a.solver != "vbd":
        model.particle_max_radius, model.particle_grid = 0.0, None  # no particle-particle contacts
    assert model.particle_count == E * n
    inv = model.particle_inv_mass.numpy().reshape(E, n)
    assert (inv[:, pinned] == 0).all() and (np.delete(inv, pinned, axis=1) > 0).all()

    from solver import SolverXPBD
    a.relaxation = 1.0 if a.relaxation is None else a.relaxation
    solver = SolverXPBD(model, iterations=a.iterations, soft_body_relaxation=a.relaxation, tet_solver="gauss_seidel")
    print(f"Gauss-Seidel: {solver.tet_color_count} tet colours", flush=True)
    s0, s1, control = model.state(), model.state(), model.control()
    dt = 1.0 / FPS / a.substeps
    factor = 1.0 - a.damp
    drive = {}
    use_graph = not a.no_graph and wp.get_device().is_cuda and wp.is_mempool_enabled(wp.get_device())
    graphs = {}

    def substep():
        nonlocal s0, s1
        if drive:
            wp.launch(drive_rows, dim=drive["n"], inputs=[s0.particle_q, s0.particle_qd, drive["idx"], drive["start"],
                                                          drive["target"], drive["w"]])
        s0.clear_forces()
        solver.step(s0, s1, control, None, dt)
        s0, s1 = s1, s0
        wp.launch(damp_velocity, dim=model.particle_count, inputs=[s0.particle_qd, factor])

    def frame_body():
        nonlocal s0, s1
        start_q = s0
        for _ in range(a.substeps):
            substep()
        if s0 is not start_q:  # odd substeps: put the result back in the frame's start buffers so a replay chains
            wp.copy(start_q.particle_q, s0.particle_q)
            wp.copy(start_q.particle_qd, s0.particle_qd)
            s0, s1 = s1, s0

    def frame():
        key = "driven" if drive else "free"
        if not use_graph:
            frame_body()
        elif key in graphs:
            wp.capture_launch(graphs[key])
        elif key + "_warm" not in graphs:  # first frame of a phase runs eagerly (loads the kernel modules)
            frame_body()
            graphs[key + "_warm"] = True
        else:
            with wp.ScopedCapture() as cap:
                frame_body()
            graphs[key] = cap.graph
            wp.capture_launch(graphs[key])

    def q():
        return s0.particle_q.numpy().reshape(E, n, 3) - offsets[:, None, :]

    def run_until_steady(max_s):
        last, f = q(), 0
        while True:
            frame()
            f += 1
            if f % FPS == 0:
                cur = q()
                if not np.isfinite(cur).all():
                    raise FloatingPointError(f"non-finite positions after {f / FPS:.0f} s")
                motion = np.linalg.norm(cur - last, axis=2).max(axis=1)
                if motion.max() > 2.0:  # m/s: the sag itself moves < 0.1 m/s
                    raise FloatingPointError(f"diverged after {f / FPS:.0f} s (max motion {motion.max():.1f} m/s)")
                last = cur
                if motion.max() < TOL or f >= max_s * FPS:
                    return f, motion

    q0 = q()
    t0 = time.time()
    settle_frames, settle_motion = run_until_steady(SETTLE_MAX_S)
    settled = q()
    print(f"settle {settle_frames / FPS:.0f} s (max motion {1000 * settle_motion.max():.3f} mm/s), sag max "
          f"{1000 * np.linalg.norm(settled[0] - q0[0], axis=1).max():.1f} mm, wall {time.time() - t0:.0f} s", flush=True)

    rows, start, target = [], [], []
    for e, test in enumerate(tests):
        if test["patch"]:
            idx = np.array(test["patch"])
            rows.append(e * n + idx)
            start.append(settled[e, idx] + offsets[e])
            target.append(settled[e, idx] + offsets[e] + np.array(test["u"]))
    if rows:
        rows = np.concatenate(rows).astype(np.int32)
        for arr in (model.particle_mass, model.particle_inv_mass):
            v = arr.numpy()
            v[rows] = 0.0
            arr.assign(v)
        drive.update(n=len(rows), idx=wp.array(rows, dtype=wp.int32), start=wp.array(np.concatenate(start), dtype=wp.vec3),
                     target=wp.array(np.concatenate(target), dtype=wp.vec3), w=wp.zeros(1, dtype=float))
        ramp = max(1, int(round(proto["ramp_s"] * FPS)))
        for f in range(ramp + int(round(proto["hold_s"] * FPS))):
            drive["w"].fill_(min(1.0, (f + 1) / ramp))
            frame()
    load_frames, load_motion = run_until_steady(STEADY_MAX_S)
    x = q()
    print(f"load steady after +{load_frames / FPS:.0f} s (max motion {1000 * load_motion.max():.3f} mm/s), "
          f"wall {time.time() - t0:.0f} s", flush=True)

    out = ROOT / "results" / f"newton_{a.solver}_{a.tag or Path(a.mesh).stem}"
    out.mkdir(parents=True, exist_ok=True)
    for e, test in enumerate(tests):
        np.savez(out / f"test_{test['id']}.npz", x=x[e, :n0], x0=q0[e, :n0], x_settled=settled[e, :n0],
                 x_all=x[e], x0_all=q0[e], steady_motion=load_motion[e], settle_motion=settle_motion[e])
    (out / "config.yaml").write_text(yaml.safe_dump({
        "solver": a.solver, "newton": newton.__version__, "warp": wp.__version__, "mesh": a.mesh, "substeps": a.substeps,
        "iterations": a.iterations, "fps": FPS, "damp_per_substep": a.damp, "relaxation": a.relaxation,
        "particle_contacts": False, "cuda_graph": use_graph,
        "E": Ey, "nu": nu, "rho": rho, "k_mu": mu, "k_lambda": lam, "tol": TOL,
        "settle_s": settle_frames / FPS, "load_steady_s": load_frames / FPS}, sort_keys=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
