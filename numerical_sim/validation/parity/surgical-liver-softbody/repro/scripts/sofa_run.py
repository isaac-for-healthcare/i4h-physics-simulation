# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SOFA v25.12 quasi-static reference for every protocol test (StaticSolver + Newton-Raphson, tet4).

Models: "neohookean" (TetrahedronHyperelasticityFEMForceField, the same compressible ln J form as
FEBio's neo-Hookean) and "corotational" (TetrahedronFEMForceField method=large, as in SOFA's liver
examples). Gravity is ramped in N_LOAD steps, then the patch (added to the fixed set) is moved from
its sagged position by u in N_LOAD steps. Writes results/sofa_<model>/test_<id>.npz.

    scripts/sofa.sh scripts/sofa_run.py [neohookean|corotational] [--mesh data/liver_ref_h8.npz] [--tag name] [--tests 0,1]

With --mesh (refine_liver.py npz: original nodes first, interior after) every node inside the pin sphere is fixed,
interior ones included (as febio_run.py), and x / x_settled keep the original nodes (x_all: every node).
"""
import json
from pathlib import Path

import numpy as np
import Sofa
import SofaRuntime  # noqa: F401  (loads the plugin machinery)

ROOT = Path(__file__).resolve().parents[1]
N_LOAD = 10
PLUGINS = ["Sofa.Component.Constraint.Projective", "Sofa.Component.LinearSolver.Direct", "Sofa.Component.Mass",
           "Sofa.Component.ODESolver.Backward", "Sofa.Component.SolidMechanics.FEM.Elastic",
           "Sofa.Component.SolidMechanics.FEM.HyperElastic", "Sofa.Component.StateContainer",
           "Sofa.Component.Topology.Container.Dynamic"]


def build(model, points, tets, pinned, mat):
    root = Sofa.Core.Node("root")
    for p in PLUGINS:
        root.addObject("RequiredPlugin", name=p)
    root.gravity = [0.0, 0.0, 0.0]
    root.dt = 1.0
    root.addObject("DefaultAnimationLoop")
    n = root.addChild("liver")
    n.addObject("NewtonRaphsonSolver", name="newton", maxNbIterationsNewton=50, absoluteResidualStoppingThreshold=1e-9,
                relativeSuccessiveStoppingThreshold=1e-8, maxNbIterationsLineSearch=5, warnWhenLineSearchFails=False,
                printLog=False)
    n.addObject("StaticSolver", newtonSolver="@newton")
    n.addObject("SparseLDLSolver", template="CompressedRowSparseMatrixMat3x3d")
    n.addObject("TetrahedronSetTopologyContainer", name="topo", position=points.tolist(), tetrahedra=tets.tolist())
    n.addObject("TetrahedronSetTopologyModifier")
    mo = n.addObject("MechanicalObject", name="mo", template="Vec3d", position=points.tolist())
    n.addObject("MeshMatrixMass", massDensity=mat["rho"], topology="@topo")
    fixed = n.addObject("FixedProjectiveConstraint", name="fixed", indices=list(map(int, pinned)))
    E, nu = mat["E"], mat["nu"]
    if model == "neohookean":
        mu, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
        n.addObject("TetrahedronHyperelasticityFEMForceField", materialName="NeoHookean", ParameterSet=f"{mu} {lam}",
                    topology="@topo")
    else:
        n.addObject("TetrahedronFEMForceField", method="large", youngModulus=E, poissonRatio=nu, topology="@topo")
    Sofa.Simulation.init(root)
    return root, mo, fixed


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default="neohookean", choices=["neohookean", "corotational"])
    ap.add_argument("--mesh", default="data/liver_mesh.npz")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--tests", default=None)
    ap.add_argument("--n-load", type=int, default=None, help="start at this many load increments (skips the cheaper attempts)")
    a = ap.parse_args()
    model = a.model
    proto = json.loads((ROOT / "data/protocol.json").read_text())
    m = np.load(ROOT / a.mesh)
    points, tets = m["points"], m["tets"]
    n0 = len(proto["surface"])
    if len(points) > n0:  # pin every node inside the pin sphere, interior ones included
        info = json.loads((ROOT / "data/liver_info.json").read_text())
        inside = np.flatnonzero(np.linalg.norm(points - np.array(info["pin_center"]), axis=1) <= info["pin_radius"])
        assert set(proto["pinned"]) <= set(inside.tolist())
        proto["pinned"] = sorted(set(inside.tolist()))
    out = ROOT / "results" / f"sofa_{a.tag or model}"
    out.mkdir(parents=True, exist_ok=True)
    tests = proto["tests"] if a.tests is None else [proto["tests"][int(i)] for i in a.tests.split(",")]
    for test in tests:
        for n_load in [n for n in (N_LOAD, 4 * N_LOAD, 16 * N_LOAD) if a.n_load is None or n >= a.n_load] or [a.n_load]:  # sliver tets: retry non-finite runs with smaller increments
            x_all, settled_all = solve(model, points, tets, proto, test, n_load)
            if np.isfinite(x_all).all():
                break
        ok = bool(np.isfinite(x_all).all())
        x, settled = x_all[:n0], settled_all[:n0]
        np.savez(out / f"test_{test['id']}.npz", x=x, x0=points[:n0], x_settled=settled, ok=ok, n_load=n_load,
                 x_all=x_all, x0_all=points)
        d = np.linalg.norm(x - points[:n0], axis=1)
        print(f"test {test['id']}: max disp {1000 * d.max():.2f} mm, mean {1000 * d.mean():.2f} mm, finite {ok}, increments {n_load}", flush=True)


def solve(model, points, tets, proto, test, n_load):
    g = np.array(proto["gravity"])
    root, mo, fixed = build(model, points, tets, proto["pinned"], proto["material"])
    for k in range(1, N_LOAD + 1):
        root.gravity = (g * k / N_LOAD).tolist()
        Sofa.Simulation.animate(root, 1.0)
    for _ in range(2):  # gravity reaches the solver one animate step late
        Sofa.Simulation.animate(root, 1.0)
    settled = mo.position.array().copy()
    if test["patch"]:
        idx = np.array(test["patch"])
        fixed.indices = sorted(set(proto["pinned"]) | set(test["patch"]))
        u = np.array(test["u"])
        for k in range(1, n_load + 1):
            with mo.position.writeableArray() as x:
                x[idx] = settled[idx] + u * k / n_load
            Sofa.Simulation.animate(root, 1.0)
        for _ in range(2):
            Sofa.Simulation.animate(root, 1.0)
    x = mo.position.array().copy()
    Sofa.Simulation.unload(root)
    return x, settled


if __name__ == "__main__":
    main()
