# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FEBio 4 quasi-static reference for every protocol test (static, implicit, tet4).

Step 1 ramps gravity (pinned nodes fixed). Step 2 (patch tests) prescribes the patch displacement
relative to the sagged state, gravity held. Materials: "neohookean" (E, nu from the protocol) or
"ogden" (uncoupled 2-term Ogden from Lister 2011, c_i = 2 mu_i, m_i = alpha_i, k from nu).
Writes results/febio_<material>/test_<id>.npz with final positions and patch reaction forces.

    python scripts/febio_run.py [neohookean|ogden] [--mesh data/liver.vtu|data/liver_ref_h8.npz] [--tests 0,1,2] [--tag name]
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

import meshio
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FEBIO = os.environ.get("FEBIO_BIN", "febio4")


CONTROL = ("<Control><analysis>STATIC</analysis><time_steps>10</time_steps><step_size>0.1</step_size>"
           "<solver><max_refs>50</max_refs><diverge_reform>1</diverge_reform><reform_each_time_step>1</reform_each_time_step>"
           "<dtol>0.001</dtol><etol>0.01</etol><rtol>0</rtol><lstol>0.9</lstol><qn_method type=\"BFGS\"><max_ups>10</max_ups></qn_method></solver>"
           "<time_stepper><dtmin>1e-5</dtmin><dtmax>0.1</dtmax><max_retries>20</max_retries><opt_iter>10</opt_iter></time_stepper></Control>")


def material_xml(kind, m):
    if kind == "neohookean":
        return (f'<material id="1" name="liver" type="neo-Hookean"><density>{m["rho"]}</density>'
                f'<E>{m["E"]}</E><v>{m["nu"]}</v></material>')
    o = m["ogden_abaqus"]
    k = 2 * m["mu0"] * (1 + m["nu"]) / (3 * (1 - 2 * m["nu"]))
    terms = "".join(f"<c{i + 1}>{2 * mu}</c{i + 1}><m{i + 1}>{a}</m{i + 1}>" for i, (mu, a) in enumerate(zip(o["mu"], o["alpha"])))
    return f'<material id="1" name="liver" type="Ogden"><density>{m["rho"]}</density>{terms}<k>{k}</k></material>'


def to_tet10(q, t):
    """Quadratic tets from linear ones: one midside node per edge (appended after the corner nodes), FEBio
    tet10 order corners, then edges 01, 12, 20, 03, 13, 23."""
    pairs = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
    e = np.sort(np.concatenate([t[:, list(p)] for p in pairs]), axis=1)
    uniq, inv = np.unique(e, axis=0, return_inverse=True)
    mid = len(q) + inv.reshape(6, -1).T
    return np.vstack([q, 0.5 * (q[uniq[:, 0]] + q[uniq[:, 1]])]), np.hstack([t, mid]), uniq


def ids(a):
    return ",".join(str(int(i) + 1) for i in a)


def write_feb(path, q, t, proto, test, kind, gscale=1.0, domain=None):
    # FEBio 4.12's "const" body load acts opposite to the manual's rho*b convention: b = -g lifts the liver
    # (checked: +13 mm mean dy, energy above rest, residual 23 N), so the gravity vector goes in negated.
    g = -np.asarray(proto["gravity"]) * gscale
    patch = test["patch"]
    L = ['<?xml version="1.0" encoding="ISO-8859-1"?>', '<febio_spec version="4.0">', '<Module type="solid"/>',
         *([] if patch else [CONTROL]),
         f"<Material>{material_xml(kind, proto['material'])}</Material>", "<Mesh>", '<Nodes name="all">']
    L += [f'<node id="{i + 1}">{x:.9g},{y:.9g},{z:.9g}</node>' for i, (x, y, z) in enumerate(q)]
    L += ["</Nodes>", f'<Elements type="tet{t.shape[1]}" name="liver">']
    L += [f'<elem id="{i + 1}">{",".join(str(v + 1) for v in row)}</elem>' for i, row in enumerate(t)]
    L += ["</Elements>", f'<NodeSet name="pinned">{ids(proto["pinned"])}</NodeSet>']
    if patch:
        L.append(f'<NodeSet name="patch">{ids(patch)}</NodeSet>')
    dom = f' type="{domain}"' if domain else ""
    L += ["</Mesh>", f'<MeshDomains><SolidDomain name="liver" mat="liver"{dom}/></MeshDomains>',
          '<Boundary><bc type="zero displacement" node_set="pinned"><x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof></bc></Boundary>',
          f'<Loads><body_load type="const"><x lc="1">{g[0]}</x><y lc="1">{g[1]}</y><z lc="1">{g[2]}</z></body_load></Loads>']
    if patch:
        bcs = "".join(f'<bc type="prescribed displacement" node_set="patch"><dof>{d}</dof><value lc="2">{u}</value><relative>1</relative></bc>'
                      for d, u in zip("xyz", test["u"]))
        L += [f'<Step><step id="1">{CONTROL}</step>', f'<step id="2">{CONTROL}<Boundary>{bcs}</Boundary></step></Step>']
    L += ['<LoadData><load_controller id="1" type="loadcurve"><interpolate>LINEAR</interpolate><points><point>0,0</point><point>1,1</point><point>2,1</point></points></load_controller>',
          '<load_controller id="2" type="loadcurve"><interpolate>LINEAR</interpolate><points><point>0,0</point><point>1,0</point><point>2,1</point></points></load_controller></LoadData>',
          '<Output><logfile><node_data data="x;y;z" name="pos" file="pos.txt"/>',
          *(['<node_data data="Rx;Ry;Rz" name="react" node_set="patch" file="react.txt"/>'] if patch else []),
          "</logfile></Output>", "</febio_spec>"]
    path.write_text("\n".join(L))


def last_block(path, n):
    rows = [ln for ln in path.read_text().splitlines() if ln and not ln.startswith("*")]
    a = np.array([[float(v) for v in ln.replace(",", " ").split()] for ln in rows[-n:]])
    return a[:, 1:]  # drop node id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("material", nargs="?", default="neohookean", choices=["neohookean", "ogden"])
    ap.add_argument("--mesh", default=None)
    ap.add_argument("--tests", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--E", type=float, default=None, help="override E (neo-Hookean), for effective-modulus fits")
    ap.add_argument("--gscale", type=float, default=1.0)
    ap.add_argument("--tet10", action="store_true", help="quadratic tets (midside nodes added)")
    ap.add_argument("--domain", default=None, help="FEBio solid domain type, e.g. ut4-solid (nodally integrated tets)")
    a = ap.parse_args()
    proto = json.loads((ROOT / "data/protocol.json").read_text())
    if a.E:
        proto["material"]["E"] = a.E
    mesh_path = ROOT / (a.mesh or proto["mesh"])
    if mesh_path.suffix == ".npz":  # refined reference (refine_liver.py): original nodes first, interior nodes after
        m = np.load(mesh_path)
        q, t = m["points"], m["tets"]
    else:
        mesh = meshio.read(mesh_path)
        q, t = mesh.points, mesh.cells_dict["tetra"]
    n0 = len(proto["surface"])
    if a.tet10:
        q, t, edges = to_tet10(q, t)
        for test in proto["tests"]:  # midside nodes of edges inside a patch move with it
            if test["patch"]:
                inp = np.isin(edges, test["patch"]).all(axis=1)
                test["patch"] = test["patch"] + (np.flatnonzero(inp) + len(q) - len(edges)).tolist()
    if len(q) > n0:  # pin every node inside the pin sphere, interior ones included
        info = json.loads((ROOT / "data/liver_info.json").read_text())
        inside = np.flatnonzero(np.linalg.norm(q - np.array(info["pin_center"]), axis=1) <= info["pin_radius"])
        assert set(proto["pinned"]) <= set(inside.tolist())
        proto["pinned"] = sorted(set(inside.tolist()))
    out = ROOT / "results" / f"febio_{a.tag or a.material}"
    out.mkdir(parents=True, exist_ok=True)
    tests = proto["tests"] if a.tests is None else [proto["tests"][int(i)] for i in a.tests.split(",")]
    for test in tests:
        work = out / f"test_{test['id']}"
        work.mkdir(exist_ok=True)
        for f in work.glob("*.txt"):
            f.unlink()
        write_feb(work / "model.feb", q, t, proto, test, a.material, a.gscale, a.domain)
        r = subprocess.run([FEBIO, "-i", "model.feb", "-silent"], cwd=work, capture_output=True, text=True)
        log = work / "model.log"
        ok = log.exists() and "N O R M A L   T E R M I N A T I O N" in log.read_text(errors="ignore")
        if not ok:
            (work / "stdout.txt").write_text(r.stdout + r.stderr)
            print(f"test {test['id']}: FAILED (see {work}/stdout.txt)")
            continue
        x_all = last_block(work / "pos.txt", len(q))
        x = x_all[:n0]  # the original (i4h) nodes; compare.py works on these
        res = {"x": x, "x0": q[:n0], "ok": ok, "x_all": x_all, "x0_all": q}
        if test["patch"]:
            res["reaction"] = last_block(work / "react.txt", len(test["patch"]))  # tet10: corner + midside nodes
        np.savez(out / f"test_{test['id']}.npz", **res)
        d = np.linalg.norm(x - q[:n0], axis=1)
        extra = f" patch force {np.linalg.norm(res['reaction'].sum(0)):.3f} N" if test["patch"] else ""
        print(f"test {test['id']}: max disp {1000 * d.max():.2f} mm, mean {1000 * d.mean():.2f} mm{extra}")


if __name__ == "__main__":
    main()
