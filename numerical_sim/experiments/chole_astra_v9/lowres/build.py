# SPDX-License-Identifier: Apache-2.0
"""Build compact, solid CMR anatomy variants from existing V9 cases or source frames."""

from itertools import combinations
from pathlib import Path
import json
import os
import sys
import tempfile

import manifold3d as mf
import numpy as np
import pymeshlab as ml
import trimesh as tm
import yaml
from PIL import Image
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
NUM = HERE.parents[2]
CASES = NUM / "surgical/src/i4h_surgical/cases"
SOURCE = HERE.parent / "source/surg-astra/v9"
NEW_FRAMES = ("04", "05", "07", "10")
sys.path.insert(0, str(SOURCE / "src"))
from gmsh_mesh import tetrahedralize  # noqa: E402

AXES = np.array([1.0, -1.0, -1.0])
FACES = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
BUDGET = dict(liver=6500, fat=10000, gallbladder=5500, biliary=4000, arterial=7600)
SIZES = dict(liver=(6.0, 13.0), fat=(2.4, 3.6), gallbladder=(1.9, 3.5))


def surface(folder):
    q = np.loadtxt(folder / "model.vertices") * AXES * 1000
    faces = np.loadtxt(folder / "model.tris", dtype=int)
    mesh = tm.Trimesh(q, faces, process=False)
    mesh.remove_unreferenced_vertices()
    return mesh


def reduce_surface(mesh, budget):
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(np.asarray(mesh.vertices), np.asarray(mesh.faces)))
    ms.meshing_decimation_quadric_edge_collapse(
        targetfacenum=budget,
        preservetopology=True,
        preservenormal=True,
        qualitythr=0.5,
        optimalplacement=True,
    )
    raw = ms.current_mesh()
    out = tm.Trimesh(raw.vertex_matrix(), raw.face_matrix())
    assert out.is_volume and out.body_count == 1 and out.euler_number == mesh.euler_number
    return out


def merge(parts, routes, tolerance, extend_tips=False):
    """Bridge the cystic neck and both cystic arterial tips with short solid caps."""
    gb = parts["gallbladder"]
    pieces = [gb, parts["arterial"], parts["biliary"]]
    for branch, index, radius in [
        ("biliary__Cystic duct", 0, 1.35),
        ("arterial__Superficial branch", -1, 0.32),
        ("arterial__Deep branch", -1, 0.32),
    ]:
        end = routes[branch][index, :3]
        closest = tm.proximity.closest_point(gb, end[None])[0][0]
        points = [end, closest]
        if extend_tips and branch.startswith("arterial__"):
            # The 07 branches taper below the remesher's edge length.
            # Include the actual terminal surface in the solid bridge.
            tip = tm.proximity.closest_point(parts["arterial"], end[None])[0][0]
            points.append(tip)
        ball = tm.creation.icosphere(subdivisions=1, radius=radius)
        pieces.append(tm.util.concatenate([ball.copy().apply_translation(p) for p in points]).convex_hull)
    joined = tm.boolean.union(pieces, engine="manifold")
    assert joined.body_count == 1 and joined.is_volume
    solid = mf.Manifold(mf.Mesh(np.array(joined.vertices, "f"), np.array(joined.faces, "I")))
    clean = solid.simplify(tolerance).to_mesh()
    result = tm.Trimesh(clean.vert_properties[:, :3], clean.tri_verts)
    # The two arterial insertions form one handle in the exterior surface.
    assert result.is_volume and result.euler_number == 0 and result.body_count == 1
    return result


def clear_interface(outer, inner, smooth=False):
    # Move just the coarse channel walls that intrude on the combined solid.
    for _ in range(15):
        manager = tm.collision.CollisionManager()
        manager.add_object("outer", outer)
        hit, pairs = manager.in_collision_single(inner, return_data=True)
        if not hit:
            return
        ids = np.unique(outer.faces[[p.index("outer") for p in pairs]])
        if smooth:
            # Distribute the displacement onto neighboring vertices to keep
            # narrow fat ridges from folding back onto themselves.
            offset = np.zeros_like(outer.vertices)
            offset[ids] = -0.08 * outer.vertex_normals[ids]
            average = tm.smoothing.laplacian_calculation(outer)
            outer.vertices += offset * 0.6 + (average @ offset) * 0.8
        else:
            outer.vertices[ids] -= 0.08 * outer.vertex_normals[ids]
    raise ValueError("Could not clear coarse tissue interface")


def solid(name, mesh, samples):
    q, t = tetrahedralize(mesh, samples, *SIZES[name])
    f = t[:, FACES].reshape(-1, 3)
    _, first, n = np.unique(np.sort(f, axis=1), axis=0, return_index=True, return_counts=True)
    assert n.max() == 2
    boundary = tm.Trimesh(q, f[first[n == 1]], process=False)
    check = boundary.copy()
    check.remove_unreferenced_vertices()
    assert check.is_volume and check.body_count == 1 and check.euler_number == mesh.euler_number
    print(name, len(q), len(t), round(check.volume), flush=True)
    return boundary, t


def geometry(case):
    if case in NEW_FRAMES:
        from frames import OUT as base, WORK

        routes = dict(np.load(WORK / "routes.npz"))
    else:
        base = NUM / "data" / f"choly-astra-{case}-anatomy"
        routes = dict(np.load(SOURCE / "cases" / case / "work/routes.npz"))
    samples = np.vstack(list(routes.values()))
    original = {name: surface(base / name) for name in BUDGET}
    # Preserve the narrow liver channel walls during decimation.
    budget = dict(BUDGET, liver=8500) if case in ("05", "10") else BUDGET
    parts = {name: reduce_surface(mesh, budget[name]) for name, mesh in original.items()}
    parts["gallbladder"] = merge(parts, routes, 0.018 if case == "08" else 0.03, extend_tips=case == "07")
    # Break nearly coplanar surface configurations at a sub-voxel scale.
    rng = np.random.default_rng(1000 + int(case))
    for name in SIZES:
        mesh = parts[name]
        mesh.vertices += mesh.vertex_normals * rng.uniform(-0.002, 0.002, (len(mesh.vertices), 1))
    for name in ("liver", "fat"):
        clear_interface(parts[name], parts["gallbladder"], smooth=case == "05" and name == "fat")
    solids = {name: solid(name, parts[name], samples) for name in SIZES}
    return base, original, routes, solids


def inspect_meshes(case, solids, base):
    gaps = {}
    meshes = {name: item[0] for name, item in solids.items()}
    for name in ("lining", "floor"):
        meshes[name] = surface(base / name)
    for a, b in combinations(meshes, 2):
        if a not in solids:
            continue
        manager = tm.collision.CollisionManager()
        manager.add_object(a, meshes[a])
        gap = float(manager.min_distance_single(meshes[b]))
        assert gap > 0 and not manager.in_collision_single(meshes[b]), (case, a, b)
        gaps[f"{a}-{b}"] = gap
    return gaps


def project(folder, q):
    # The V9 UVs are a pinhole projection followed by a crop and scale.
    xyz = np.loadtxt(folder / "model.vertices") * AXES
    uv = np.loadtxt(folder / "model.uvs")

    def screen(v):
        return np.c_[v[:, :2] / v[:, 2:], np.ones(len(v))]

    transform = np.linalg.lstsq(screen(xyz), uv, rcond=None)[0]
    assert np.max(np.abs(screen(xyz) @ transform - uv)) < 1e-6
    return (screen(q) @ transform).clip(0, 1)


def face_labels(mesh, original):
    parts = [original[k] for k in ("gallbladder", "biliary", "arterial")]
    groups = np.repeat(np.arange(3), [len(m.faces) for m in parts])
    ref = tm.util.concatenate(parts)
    face = tm.proximity.closest_point(ref, mesh.triangles_center)[2]
    return groups[face]


def write_part(stage, name, mesh, t, base, labels, shift):
    folder = stage / name
    folder.mkdir()
    q, f = mesh.vertices, mesh.faces
    world = (q * AXES * 0.001).astype("f") + np.array(shift, dtype="f")
    x = world[t].astype("d")
    volumes = np.linalg.det(x[:, 1:] - x[:, :1]) * (1e9 / 6)
    assert np.all(volumes > 0), (name, volumes.min())
    pairs = list(combinations(range(4), 2))
    edges = np.unique(np.sort(t[:, pairs].reshape(-1, 2), axis=1), axis=0)
    uv = project(base / name, q)
    # Duplicate only the render vertices at material seams. Physics remains welded.
    groups = np.zeros(len(f), dtype=int) if labels is None else labels
    pairs, inverse = np.unique(
        np.column_stack((f.ravel(), np.repeat(groups, 3))), axis=0, return_inverse=True
    )
    pid, material = pairs.T
    render_tri = inverse.reshape(-1, 3)
    assert np.array_equal(pid[render_tri], f)
    if labels is not None:
        image = Image.open(base / name / "projection.png").convert("RGB")
        w, h = image.size
        atlas = Image.new("RGB", (w + 128, h))
        atlas.paste(image)
        uv[:, 0] *= w / (w + 128)
        render_uv = uv[pid].copy()
        for i, part in enumerate(("biliary", "arterial"), 1):
            color = Image.open(base / part / "projection.png").convert("RGB").getpixel((0, 0))
            left = w + 64 * (i - 1)
            atlas.paste(color, (left, 0, left + 64, h))
            render_uv[material == i] = [(left + 32) / (w + 128), 0.5]
        atlas.save(folder / "projection.png")
    else:
        render_uv = uv[pid]
    for key, values in {
        "vertices": q * AXES * 0.001,
        "tetras": t,
        "tris": f,
        "edges": edges,
        "uvs": uv,
        "render.particles": pid,
        "render.tris": render_tri,
        "render.uvs": render_uv,
    }.items():
        np.savetxt(folder / ("model." + key), values, fmt="%d" if values.dtype.kind in "iu" else "%.11g")
    return dict(
        particles=len(q),
        tetrahedra=len(t),
        minimum_rest_volume_mm3=float(volumes.min()),
        volume_ml=float(volumes.sum() / 1000),
        surface_faces=len(f),
    )


def connect(stage, meshes, source, target, ids, spacing, limit, stiffness, weight):
    src, dest = meshes[source], meshes[target]
    pts = src.vertices[ids]
    near, distance, face = tm.proximity.closest_point(dest, pts)
    # One source per occupied cell. Cap target degree because connector
    # corrections on the three target particles accumulate in each sweep.
    degrees = np.zeros(len(dest.vertices), dtype=int)
    cells = set()
    chosen = []
    for i in np.argsort(distance, kind="stable"):
        if distance[i] > limit:
            break
        cell = tuple(np.floor(pts[i] / spacing))
        triangle = dest.faces[face[i]]
        if cell in cells or degrees[triangle].max() >= (5 if target == "liver" else 2):
            continue
        cells.add(cell)
        degrees[triangle] += 1
        chosen.append(i)
    if len(chosen) < 3:
        raise ValueError(f"Too few {source} to {target} attachments")
    tri = dest.faces[face[chosen]]
    bary = tm.triangles.points_to_barycentric(dest.vertices[tri], near[chosen])
    assert np.isfinite(bary).all() and bary.min() >= -1e-5
    bary = bary.clip(0, 1)
    bary /= bary.sum(axis=1, keepdims=True)
    rows = np.c_[ids[chosen], distance[chosen] * 0.001, tri, bary]
    filename = f"{source}-{target}.connector"
    np.savetxt(stage / filename, rows, fmt="%d %.11g %d %d %d %.11g %.11g %.11g")
    return dict(
        path=filename, particle_part=source, triangle_part=target, stiffness=stiffness, weight_ratio=weight
    ), len(rows)


def configure(case, stage, meshes, routes, labels):
    preset = "08" if case in NEW_FRAMES else case
    cfg = yaml.safe_load((CASES / f"chole_astra_{preset}_1x_anatomy.yaml").read_text())
    tissue = cfg["assets"]["tissue"]
    tissue["type"] = "regional_tet_bundle"  # Standalone 0.9 handles regional pins and UV seams.
    tissue["path"] += "-lowres"
    tissue["parts"] = {name: tissue["parts"][name] for name in SIZES}
    if case in NEW_FRAMES:
        from frames import fit_case

        fit_case(cfg, meshes, routes, stage)
    tissue["parts"]["gallbladder"].update(
        spring=0.9, volume=0.9, visual=dict(diffuse=tissue["path"] + "/gallbladder/projection.png")
    )
    gb = meshes["gallbladder"]
    ends = [
        routes[key][-1, :3]
        for key in (
            "biliary__Hepatic branch A",
            "biliary__Hepatic branch B",
            "arterial__Right hepatic artery",
            "arterial__Left hepatic artery",
            "arterial__Gastroduodenal artery",
        )
    ]
    ends.append(routes["arterial__Common hepatic artery"][0, :3])
    vessel = np.unique(gb.faces[labels != 0])
    roots = vessel[cKDTree(ends).query(gb.vertices[vessel])[0] < 4.0]
    specs = [
        ("fat", "liver", np.unique(meshes["fat"].faces), 2.4, 4.2, 0.55, 0.98),
        ("gallbladder", "fat", np.unique(gb.faces), 1.7, 1.6, 0.45, 0.75),
        ("gallbladder", "liver", roots, 1.6, 18.0, 0.28, 0.99),
    ]
    groups, counts = zip(*(connect(stage, meshes, *spec) for spec in specs))
    tissue["connectors"] = list(groups)
    cfg["sim"].update(substeps=6, iterations=6)
    cfg["systems"] = [s for s in cfg["systems"] if s["type"] != "positive_tets"]
    for s in cfg["systems"]:
        if s["type"] == "tet":
            s.update(iterations=4, volume_epsilon=1e-18)
        elif s["type"] == "particles":
            # Compensate for softer coarse meshes without slowing the grasper.
            s.update(max_velocity=0.08, damping=0.85, gravity_scale=0.035)
        elif s["type"] == "attachments":
            s.update(stiffness=0.06)
        elif s["type"] == "instrument_control":
            s.update(max_velocity=0.06)
        elif s["type"] == "static_contact":
            s.update(parts=list(SIZES), search=0.0006, max_correction=0.00005)
    return cfg, {g["path"]: count for g, count in zip(groups, counts)}


def export(case, base, original, routes, solids):
    dest = NUM / "data" / f"choly-astra-{case}-anatomy-lowres"
    scene = CASES / f"chole_astra_{case}_1x_anatomy_lowres.yaml"
    meshes = {name: pair[0] for name, pair in solids.items()}
    labels = face_labels(meshes["gallbladder"], original)
    assert np.all(np.bincount(labels, minlength=3) > 0)
    stats = dict(case=case, parts={}, gap_mm=inspect_meshes(case, solids, base))
    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
        stage = Path(scratch)
        cfg, stats["connectors"] = configure(case, stage, meshes, routes, labels)
        for name, (mesh, t) in solids.items():
            material = labels if name == "gallbladder" else None
            stats["parts"][name] = write_part(
                stage, name, mesh, t, base, material, cfg["assets"]["tissue"]["translation"]
            )
        if case in NEW_FRAMES:
            from frames import copy_inputs

            copy_inputs(stage)
        stats["tetrahedra"] = sum(part["tetrahedra"] for part in stats["parts"].values())
        stats["material_faces"] = dict(
            zip(("gallbladder", "biliary", "arterial"), np.bincount(labels).tolist())
        )
        assert 50000 <= stats["tetrahedra"] <= 75000
        (stage / "geometry.json").write_text(json.dumps(stats, indent=2) + "\n")
        content = f"# CMR {case} low-res. Combined gallbladder, duct and artery solid. Metres.\n"
        content += yaml.safe_dump(cfg, sort_keys=False)
        # The original meshes and YAML are read-only inputs.
        with tempfile.TemporaryDirectory(dir=dest.parent) as backup:
            old = Path(backup) / "previous"
            pending = scene.with_suffix(".yaml.tmp")
            pending.write_text(content)
            try:
                if dest.exists():
                    dest.rename(old)
                stage.rename(dest)
                pending.replace(scene)
            except Exception:
                if not stage.exists():
                    dest.rename(stage)
                if old.exists():
                    old.rename(dest)
                raise
            finally:
                pending.unlink(missing_ok=True)
    print(case, stats["tetrahedra"], stats["connectors"], flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", default=["03", "08", "12"])
    parser.add_argument(
        "--prepared", action="store_true", help="Use an existing prepared frame scratch directory"
    )
    args = parser.parse_args()
    for case in args.cases:
        if case in NEW_FRAMES:
            if not args.prepared:
                from prepare_frames import prepare

                prepare(case)
                continue
            if (
                len(args.cases) != 1
                or os.environ.get("CMR_CASE") != case
                or not os.environ.get("ASTRA_BUILD_DIR")
            ):
                parser.error("Prepared builds require one matching CMR_CASE and ASTRA_BUILD_DIR")
        elif case not in ("03", "08", "12"):
            parser.error("Unknown CMR case")
        export(case, *geometry(case))
