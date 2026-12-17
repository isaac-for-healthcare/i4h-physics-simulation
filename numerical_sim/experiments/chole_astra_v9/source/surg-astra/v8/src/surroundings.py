# SPDX-License-Identifier: Apache-2.0
"""Fit V6 lining and fixed supporting fat to the exported CMR rest geometry."""

import subprocess


import trimesh as tm
from PIL import Image
import numpy as np
from scipy import ndimage as nd
from skimage.measure import marching_cubes
from labels import ROOT, V8, CASE, raster
from physics_path import NUM
import projection

V6 = ROOT / "v6_cavity/work"
HOME = V8 / "cases" / CASE
HERE = HOME / "cavity"
DATA = NUM / "data"
AXES = np.array([1.0, -1.0, -1.0])
WALL = DATA / "choly/cavity"


def source(name):
    with np.load(V6 / (name + ".npz")) as z:
        return z["verts"].T, z["faces"]


def lining():
    (x, y, z), faces = source("Vault")
    xyz = np.c_[-1.96 * (x - 12) * 0.84, -2.30 * (z - 12) * 0.84, -1.83 * (y - 104) * 0.85]
    xyz = xyz * [1.10, 1.15, 1.07] + [8, 10, 1]
    # The V6 donor and the bundled wall share authored topology and UV seams.
    assert np.array_equal(faces, np.loadtxt(WALL / "cavity.tris", int))
    return xyz, faces, np.loadtxt(WALL / "cavity.uvs")


def floor(tissue):
    (x, y, z), faces = source("Apron")
    xyz = np.c_[
        -1.43 * (x - 13) * 0.97 + 6,
        (91 - 1.07 * z - 4 * np.sin(x / 34) - 2 * np.cos(y / 8)) * 0.85 - 9,
        -1.18 * (y - 125) * 1.12 + 4,
    ]
    xyz[:, 0] += dict(zip(("04", "05", "07", "10"), (3, 8, 1, 9)))[CASE]
    xyz[:, 1] += 14
    src = np.load(ROOT / f"v4/organs/{CASE}/Fat.npz")
    # Camera coordinates are in model mm with +Y down. Use one common grid.
    h = 0.85
    lo = np.array([-162.013, -83.019, 10.005])
    size = tuple(np.ceil((np.array([195.0, 172.0, 280.0]) - lo) / h).astype(int).tolist())

    def solid(v, f):
        assert np.all(v.min(0) > lo + h) and np.all(v.max(0) < lo + h * (np.array(size) - 2))
        return raster(dict(v=v, f=f), lo, size, h).astype(bool)

    apron = solid(xyz, faces)
    top = solid(src["v"], src["f"])

    # Continue the frame-limited fat pad into the apron with overlapping lobes.
    # Taper the rolls below the visible texture band instead of extending straight
    # vertical sides from the crop boundary.
    def lobe(center, radius, angle):
        rx, ry, rz = radius
        x0, y0, z0 = center
        bounds = np.array([max(rx, ry), max(rx, ry), rz]) + 4
        region = tuple(
            slice(max(0, int((c - r - o) / h)), min(n, int((c + r - o) / h) + 1))
            for c, r, o, n in zip(center, bounds, lo, size)
        )
        i, j, k = np.ix_(*[o + np.arange(q.start, q.stop) * h for o, q in zip(lo, region)])
        sn, cs = np.sin(np.deg2rad(angle)), np.cos(np.deg2rad(angle))
        u = (i - x0) * cs + (j - y0) * sn
        v = -(i - x0) * sn + (j - y0) * cs
        top[region] |= (u / rx) ** 2 + (v / ry) ** 2 + ((k - z0) / rz) ** 2 < 1

    # Extend each frame's foreground mask into the apron below the field.
    offset = {"04": (4, 2), "05": (5, 4), "07": (-6, -2), "10": (-3, 6)}[CASE]
    for (x0, y0, z0), radius, angle in [
        ((0, 74, 98), (102, 27, 32), -3),
        ((-63, 53, 90), (41, 25, 32), -14),
        ((-86, 36, 93), (30, 31, 24), -14),
        ((-43, 48, 82), (36, 19, 21), 10),
        ((-24, 56, 86), (36, 22, 20), -9),
        ((12, 54, 92), (39, 21, 24), -14),
        ((48, 58, 94), (41, 24, 22), 10),
        ((84, 58, 104), (43, 22, 31), -4),
        ((107, 30, 113), (28, 36, 24), -16),
    ]:
        lobe((x0 + offset[0], y0 + offset[1], z0), radius, angle)
    joined = nd.gaussian_filter((apron | top).astype("f"), 1.65) > 0.48
    obstacles = np.zeros(size, bool)
    for m in tissue.values():
        obstacles |= solid(m.vertices, m.faces)
    # The fused tree and organs all contribute to hidden floor clearance.
    joined &= nd.distance_transform_edt(~obstacles) * h > 4.65
    field = nd.gaussian_filter(joined.astype("f"), 1.45)
    v, f, *_ = marching_cubes(field, 0.5, allow_degenerate=False)
    m = tm.Trimesh(lo + v * h, f)
    m = max(m.split(only_watertight=False), key=lambda x: x.area)
    m.fix_normals()
    print("floor raw", len(m.faces), m.bounds, m.euler_number, m.is_volume, flush=True)
    assert m.is_volume
    m = m.simplify_quadric_decimation(face_count=36000)
    tm.smoothing.filter_taubin(m, lamb=0.45, nu=0.46, iterations=4)
    m.fix_normals()
    assert m.is_volume
    return np.asarray(m.vertices), np.asarray(m.faces)


def map_floor(v, triangles):
    """Reproject observed fat into a larger atlas with native i4h detail beyond it."""
    import ctypes as ct

    rgb, labels = projection.inputs()
    h, w = labels.shape
    # Parameterize from behind the scope to keep the outer folds away from grazing rays.
    focal = 1450.0
    xy = v[:, :2] * focal / (v[:, 2:] + 65)
    low = np.floor(xy.min(0)) - 20
    tw, th = np.ceil(xy.max(0) - low + 20).astype(int)
    uv = (xy - low) / (tw, th)
    uv[:, 1] = 1 - uv[:, 1]
    work = HERE.parent / "work"
    work.mkdir(exist_ok=True)
    lib = work / "floor_project.so"
    subprocess.run(
        ["g++", "-O3", "-fPIC", "-shared", str(ROOT / "v4/src/project.cpp"), "-o", str(lib)], check=True
    )
    rasterize = ct.CDLL(str(lib)).project
    rasterize.restype = None
    f = np.ascontiguousarray(triangles, "i")

    def nearest(p, width, height):
        p = np.ascontiguousarray(p, "f")
        front = np.full((height, width), 1.0e4, "f")
        back = np.zeros_like(front)

        def ptr(a):
            return ct.c_void_p(a.ctypes.data)

        rasterize(len(f), ptr(p), ptr(f), int(height), int(width), ptr(front), ptr(back))
        return front

    front = nearest(np.c_[xy - low - 0.5, v[:, 2] + 65], tw, th)
    other = nearest(np.c_[projection.pixels(v, w, h) - 0.5, v[:, 2]], w, h)
    # Keep projected source pixels only on the visible, segmented fat.
    border = nd.distance_transform_edt(labels == 2)
    extended, _ = projection.extend(rgb, labels == 2)
    native = np.asarray(Image.open(DATA / "textures/fat/diffuse-base.png").convert("RGB"))
    tex = np.empty((th, tw, 3), "B")
    srcf = (w / 2) / np.tan(np.radians(projection.FOV / 2))
    for start in range(0, th, 128):
        block = front[start : start + 128]
        j, i = np.indices(block.shape, dtype="f")
        j += start
        x, y = i + low[0] + 0.5, j + low[1] + 0.5
        scale = block / (block - 65) * (srcf / focal)
        px, py = x * scale + w / 2 - 0.5, y * scale + h / 2 - 0.5

        def lookup(image):
            return nd.map_coordinates(image, [py, px], order=1, mode="constant")

        # Extend details smoothly over the frame edge, then feather into the
        # donor texture. Do not leave a rectangular footprint at the source crop.
        dx = np.maximum(-px, px - w + 1)
        dy = np.maximum(-py, py - h + 1)
        reach = np.maximum(dx, dy)
        outside = projection.smooth((reach + 8) / 155)
        coords_ext = [
            py + outside * (72 * np.sin(px / 86) + 37 * np.cos(py / 73)),
            px + outside * (60 * np.cos(py / 72) + 35 * np.sin(px / 110)),
        ]

        def reflect(image):
            return nd.map_coordinates(image, coords_ext, order=1, mode="reflect")

        same = projection.smooth((reflect(border) + 24) / 58)
        confidence = projection.smooth((3 - np.abs(lookup(other) - (block - 65))) / 2)
        edge = projection.smooth((reach + 80) / 80)
        visibility = confidence * (1 - edge) + edge
        falloff = projection.smooth((300 + 50 * np.sin(px / 72) + 45 * np.cos(py / 95) - reach) / 370)
        conf = same * visibility * falloff
        # Warp the fallback sample positions in atlas space to avoid visible tiling.
        coords = [j * 0.86 + i * 0.24 + 24 * np.cos(i / 95), i * 0.86 - j * 0.24 + 25 * np.sin(j / 85)]
        for c, tint in enumerate([1.12, 0.93, 0.68]):
            fallback = nd.map_coordinates(native[..., c], coords, order=1, mode="reflect")
            value = reflect(extended[..., c]) * conf + fallback * tint * (1 - conf)
            tex[start : start + len(block), :, c] = np.clip(value + 0.5, 0, 255)
    return uv, tex


def checked(v, t, uv, translation, inside):
    # Recreate the micrometre weld after float32 rounding, retaining UV seams on disk.
    q = (v * AXES * 0.001).astype("f")
    world = q + np.asarray(translation, "f")
    _, idx, inv = np.unique(
        np.rint(world.astype("d") * 1e6).astype(np.int64), axis=0, return_index=True, return_inverse=True
    )
    m = tm.Trimesh((world[idx].astype("d") - translation) * AXES * 1000, inv.reshape(-1)[t], process=False)
    assert m.is_watertight and m.is_winding_consistent and m.body_count == 1
    assert m.area_faces.min() > 0 and (m.volume < 0) == inside
    assert len(uv) == len(v) and np.isfinite(uv).all() and uv.min() >= 0 and uv.max() <= 1
    print("validated", len(v), len(m.faces), m.bounds.round(1), m.volume * 0.001, flush=True)
    return m, q
