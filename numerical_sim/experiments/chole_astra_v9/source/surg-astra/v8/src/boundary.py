# SPDX-License-Identifier: Apache-2.0
"""Make one label map, then independent deformable solids for the native i4h connector model."""

import numpy as np
from scipy import ndimage as nd
from labels import CASE, W, HOME, PARTS
import trimesh
import pymeshlab as ml
from skimage.measure import marching_cubes
from scipy.ndimage import gaussian_filter as blur


def roi(mask, pad):
    return tuple(
        slice(max(0, t.start - pad), t.stop + pad) for t in nd.find_objects(mask.astype("B"), max_label=1)[0]
    )


def largest(b):
    lab, n = nd.label(b)
    return lab == (1 + np.argmax(np.bincount(lab.ravel())[1:]))


def partition():
    d = np.load(W / "raw.npz")
    a = d["raw"]
    h = d["h"].item()
    crop = roi((a & 6) > 0, 24)
    liver, f, g = [(a[crop] & i) > 0 for i in (1, 2, 4)]
    dl, dg = [nd.distance_transform_edt(~x) * h for x in (liver, g)]
    # Thin synthetic bed in the closest region, following the existing fat pad.
    bed = (dl + dg < 6.0) & (dg < 4.5)
    # Restrict the *added* tissue to rays behind the gallbladder. The earlier
    # distance-only bed produced a bright collar around the visible outline.
    from projection import pixels

    origin = d["origin"] + h * np.array([s.start for s in crop])

    def rays(mask):
        xyz = origin + np.argwhere(mask) * h
        uv = np.floor(pixels(xyz, 384, 384)).astype(int)
        return (*uv.T, xyz[:, 2])

    x, y, z = rays(g)
    front = np.full((384, 384), np.inf)
    np.minimum.at(front, (x, y), z)
    interior = nd.distance_transform_edt(np.isfinite(front))
    x, y, z = rays(bed)
    bed[bed] = (interior[x, y] > 3.0) & (z >= front[x, y] + 1.5)
    pad = nd.binary_fill_holes(blur((f | bed).astype("f"), 1.35) > 0.49)
    pad = largest(pad & ~g)
    ids = (a & 1).copy()
    ids[crop][pad] = 2
    ids[crop][g] = 3
    ids[(ids == 1) & ~largest(ids == 1)] = 0
    print("mL by label", np.bincount(ids.flatten()) * h**3 / 1000, flush=True)
    np.savez_compressed(
        HOME / "labels.npz", labels=ids, origin_mm=d["origin"], spacing_mm=h, names=["background", *PARTS]
    )
    return ids, d["origin"], h


def boundary(mask, o, h, sigma, threshold, stride, nfaces, spacing):
    crop = roi(mask, 14)
    v = mask[crop].astype("f")
    field = blur(v, sigma)[::stride, ::stride, ::stride]
    p, f, *_ = marching_cubes(field, threshold, allow_degenerate=False)
    p = o + np.array([s.start for s in crop]) * h + p * h * stride
    m = trimesh.Trimesh(p, f, process=False)
    if m.body_count > 1:
        m = max(m.split(only_watertight=False), key=lambda a: a.area)
    m.fix_normals()
    m = m.simplify_quadric_decimation(face_count=nfaces * 2)
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(np.asarray(m.vertices), np.asarray(m.faces)))
    ms.meshing_isotropic_explicit_remeshing(
        iterations=7, targetlen=ml.PureValue(spacing), featuredeg=165.0, checksurfdist=False
    )
    base = ms.current_mesh()
    m = trimesh.Trimesh(base.vertex_matrix(), base.face_matrix())
    m.fix_normals()
    trimesh.smoothing.filter_taubin(m, lamb=0.45, nu=0.46, iterations=6)
    print("boundary", m.is_volume, m.euler_number, m.volume / 1000, len(m.faces), flush=True)
    assert m.is_volume and m.euler_number == 2
    return m


def main():
    ids, o, h = partition()
    opts = [
        (2.2 if CASE == "10" else 3.4, 0.54, 2, 8500, 4.35),
        (1.38, 0.59, 1, 7600, 1.85),
        (1.45, 0.59, 1, 5200, 2.35),
    ]
    for i, (name, params) in enumerate(zip(PARTS, opts), 1):
        print(name, flush=True)
        mask = ids == i
        if i == 1:
            crop = roi(ids == 2, 15)
            mask[crop] &= nd.distance_transform_edt(ids[crop] != 2) * h > 2.0
            mask = largest(mask)
        m = boundary(mask, o, h, *params)
        folder = HOME / name
        folder.mkdir(exist_ok=True)
        np.savetxt(folder / "model.vertices", m.vertices * [0.001, -0.001, -0.001], fmt="%.11g")
        np.savetxt(folder / "model.tris", m.faces, fmt="%d")


if __name__ == "__main__":
    main()
