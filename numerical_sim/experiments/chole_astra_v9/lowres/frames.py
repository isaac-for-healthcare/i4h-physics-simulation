# SPDX-License-Identifier: Apache-2.0
"""Prepare case-specific inputs where there is no pre-existing V9 simulation."""

import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh as tm
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "source/surg-astra/v9/src"))
from common import AXES, BASE, CASE, FRAME_CASE, ORGAN_SOURCE, OUT, PARTS, SHIFT, WORK, read_surface
import projection
import surroundings as walls


def save(folder, q, tri, uv=None):
    folder.mkdir(parents=True, exist_ok=True)
    np.savetxt(folder / "model.vertices", q * AXES * 0.001, fmt="%.11g")
    np.savetxt(folder / "model.tris", tri, fmt="%d")
    if uv is not None:
        np.savetxt(folder / "model.uvs", uv, fmt="%.11g")


def surroundings():
    # Exclude all five structures from the fitted floor before smoothing it.
    obstacles = {name: read_surface(ORGAN_SOURCE / name) for name in PARTS[:3]}
    for name in PARTS[3:]:
        obstacles[name] = tm.load_mesh(WORK / (name + "-floor-channel.ply"))
    v, f, uv = walls.lining()
    lining, _ = walls.checked(v, f, uv, SHIFT, True)
    save(OUT / "lining", v, f, uv)
    a, b = walls.floor(obstacles)
    floor, _ = walls.checked(a, b, np.zeros((len(a), 2)), SHIFT, False)
    assert lining.contains(floor.vertices[::100]).all()
    cm = tm.collision.CollisionManager()
    cm.add_object("lining", lining)
    assert not cm.in_collision_single(floor)
    uv, texture = walls.map_floor(a, b)
    walls.checked(a, b, uv, SHIFT, False)
    save(OUT / "floor", a, b, uv)
    Image.fromarray(texture).save(OUT / "floor/projection.png")


def project_tissue():
    for name in PARTS:
        m = tm.load_mesh(WORK / (name + "-boundary.ply"))
        folder = OUT / name
        folder.mkdir(parents=True, exist_ok=True)
        uv = None
        if name in PARTS[:3]:
            uv, _ = projection.bake(name, m.vertices, folder)
        else:
            color = (193, 164, 89) if name == "biliary" else (158, 46, 51)
            Image.new("RGB", (64, 64), color).save(folder / "projection.png")
        save(folder, m.vertices, m.faces, uv)


def fit_case(cfg, meshes, routes, stage):
    """Recompute support and desk-to-scope transforms from this frame's landmarks."""
    tissue = cfg["assets"]["tissue"]
    delta = SHIFT - tissue["translation"]
    asset_path = "${DATA}/choly-astra-" + CASE + "-anatomy-lowres"
    tissue["path"] = asset_path
    for slot, folder in (("cavity", "lining"), ("fat_floor", "floor")):
        asset = cfg["assets"][slot]
        asset["path"] = asset_path + "/" + folder
        shutil.copytree(OUT / folder, stage / folder)
        if slot == "cavity":
            asset["visual"] = yaml.safe_load((BASE / "chole_tet_med_1x_deformation.yaml").read_text())[
                "assets"
            ]["cavity"]["visual"]
        else:
            asset["visual"]["diffuse"] = asset["path"] + "/projection.png"
    for asset in cfg["assets"].values():
        asset["translation"] = SHIFT.tolist()
    for name in ("fat", "liver"):
        tissue["parts"][name]["visual"]["diffuse"] = asset_path + "/" + name + "/projection.png"
    liver = meshes["liver"]
    center = np.array([*liver.center_mass[:2], liver.bounds[1, 2] + 55.0])
    radius = float(np.quantile(np.linalg.norm(liver.vertices - center, axis=1), 0.19))

    def world(p):
        return (np.asarray(p) * AXES * 0.001 + SHIFT).tolist()

    tissue["pin"] = dict(center=world(center), radius=radius * 0.001)
    for name in ("fat", "gallbladder"):
        assert np.linalg.norm(meshes[name].vertices - center, axis=1).min() > radius
    tips = [routes["biliary__Hepatic branch " + k][-1, :3] for k in ("A", "B")]
    nearest, _, face = tm.proximity.closest_point(liver, [np.mean(tips, axis=0)])
    support = nearest[0] - liver.face_normals[face[0]] * 5
    tissue["pin_regions"] = [dict(part="liver", center=world(support), radius=0.025)]
    # Keep the tool above the gallbladder and in front of tissue at startup.
    gb = read_surface(ORGAN_SOURCE / "gallbladder")
    start = np.array([*gb.center_mass[:2], gb.bounds[0, 2] - 33.0])
    camera = [0, 0, -40]
    floor = read_surface(OUT / "floor")
    assert not floor.contains([start, camera]).any()
    for mesh in [*meshes.values(), floor]:
        assert tm.proximity.closest_point(mesh, start[None])[1][0] > 6
    cfg["render"]["camera"]["position"] = world(camera)
    grasper = cfg["instruments"]["grasper"]
    grasper["initial"]["position"] = world(start)
    grasper["trocar"] = (np.array(grasper["trocar"]) + delta).tolist()
    primary = cfg["inputs"]["primary"]["settings"]
    primary["position_offset"] = (np.array(primary["position_offset"]) + delta).tolist()
    bounds = next(s for s in cfg["systems"] if s["type"] == "bounds")
    for key in ("lower", "upper"):
        bounds[key] = (np.array(bounds[key]) + delta).tolist()


def copy_inputs(stage):
    for part in ("liver", "fat"):
        shutil.copyfile(OUT / part / "projection.png", stage / part / "projection.png")
    for name in ("reconstruction.json", "work/routes.npz"):
        shutil.copyfile(WORK.parent / name, stage / Path(name).name)


if __name__ == "__main__":
    if not FRAME_CASE:
        raise ValueError("Only new source frames are supported")
    {"surroundings": surroundings, "project": project_tissue}[sys.argv[1]]()
