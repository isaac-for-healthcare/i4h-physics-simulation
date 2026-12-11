# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Copy a GTC bundle and correct inverted tetrahedron winding for the life-size case.

Vertices, cell membership, surface/connector/centreline indices and materials stay
unchanged. Reject flat cells or winding that cannot be positive both in source
precision and in the native loader's scaled float32 coordinates.
"""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import yaml


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def signed_volume(points, tets):
    a, b, c, d = [points[tets[:, k]].astype(np.float64) for k in range(4)]
    return np.einsum('ij,ij->i', np.cross(b-a, c-a), d-a) / 6.


def prepare(source, output, *, scene=None):
    source, output = Path(source).expanduser().resolve(), Path(output).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}; choose a fresh output directory')
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('source and output must be separate, non-nested directories')
    if scene is not None:
        scene = Path(scene).expanduser().resolve()
        if scene.is_relative_to(source) or scene.is_relative_to(output):
            raise ValueError('scene settings must be outside the source and output anatomy directories')
        if scene.exists():
            raise FileExistsError(f'Refusing to overwrite scene settings {scene}')
    records = {}
    repaired = {}
    for part in ('liver', 'fat', 'gallbladder'):
        vertices = np.loadtxt(source / part / 'model.vertices', dtype=np.float64)
        tets = np.loadtxt(source / part / 'model.tetras', dtype=np.int32, ndmin=2)
        if not np.isfinite(vertices).all():
            raise ValueError(f'{part}: nonfinite vertex coordinates')
        scaled = vertices.astype(np.float32) * np.float32(0.142857143) + np.asarray([0., -.428571, 0.], np.float32)
        original = signed_volume(vertices, tets)
        native = signed_volume(scaled, tets)
        indices = np.flatnonzero((original <= 0.) | (native <= 0.))
        fixed = tets.copy()
        fixed[indices, :2] = fixed[indices, 1::-1]
        source_volume, scaled_volume = signed_volume(vertices, fixed), signed_volume(scaled, fixed)
        if not (np.isfinite(source_volume).all() and np.isfinite(scaled_volume).all()
                and (source_volume > 0.).all() and (scaled_volume > 0.).all()):
            raise ValueError(f'{part}: winding alone cannot repair flat or precision-dependent cells; remeshing is required')
        repaired[part] = fixed
        records[part] = dict(tetrahedra=len(tets), reordered_cells=indices.tolist(),
                             source_tetras_sha256=digest(source/part/'model.tetras'),
                             source_vertices_sha256=digest(source/part/'model.vertices'),
                             minimum_scaled_volume=float(signed_volume(scaled, fixed).min()))
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output.name + '-prepare-', dir=output.parent))
    try:
        shutil.copytree(source, staging, dirs_exist_ok=True)
        for part, fixed in repaired.items():
            if records[part]['reordered_cells']:
                np.savetxt(staging/part/'model.tetras', fixed, fmt='%d')
            records[part]['output_tetras_sha256'] = digest(staging/part/'model.tetras')
        # Every file except a corrected tetrahedron table must remain byte-identical.
        changed = {f'{part}/model.tetras' for part, spec in records.items() if spec['reordered_cells']}
        hashes = {}
        for path in source.rglob('*'):
            if path.is_file():
                relative = path.relative_to(source).as_posix()
                hashes[relative] = digest(path)
                if relative not in changed and digest(staging/relative) != hashes[relative]:
                    raise RuntimeError(f'Unexpected asset change: {relative}')
        report = dict(source=str(source), output=str(output), scale=0.142857143,
                      translation=[0., -.428571, 0.], parts=records, source_files_sha256=hashes,
                      operation='swap first two corners of inverted tetrahedra; no vertices or cells removed')
        (staging/'three-psm-provenance.json').write_text(json.dumps(report, indent=2)+'\n')
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    if scene is not None:
        from .config import DEFAULTS
        authored = {**DEFAULTS, 'tissue':str(output), 'centrelines_at_root':True,
                    'connector_parts': {'gallbladder-fat.connector': ['fat', 'gallbladder']},
                    'materials': {part: {'spring': 1., 'volume': 1.} for part in ('fat', 'gallbladder')},
                    'solver': {'substeps': 8, 'iterations': 8}, 'attachment_stiffness': 1.,
                    'fluids': False, 'cavity_contact': False}
        scene.parent.mkdir(parents=True, exist_ok=True)
        scene.write_text(yaml.safe_dump(authored, sort_keys=False))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--scene', type=Path, help='write new three-PSM scene YAML pointing at the copied bundle')
    args = parser.parse_args(argv)
    result = prepare(args.source, args.output, scene=args.scene)
    print(json.dumps({part:spec['reordered_cells'] for part,spec in result['parts'].items()}, indent=2))


if __name__ == '__main__':
    main()
