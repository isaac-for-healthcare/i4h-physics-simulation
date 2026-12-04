# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json

import numpy as np
import pytest
import yaml
from i4h_isaaclab.three_psm.prepare_anatomy import prepare, signed_volume


def bundle(tmp_path, *, flat=False):
    root = tmp_path / 'source'
    for part in ('liver', 'fat', 'gallbladder'):
        path = root / part
        path.mkdir(parents=True)
        points = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0 if flat else 1.]])
        np.savetxt(path / 'model.vertices', points)
        np.savetxt(path / 'model.tetras', [[1, 0, 2, 3]] if part == 'fat' else [[0, 1, 2, 3]], fmt='%d')
        (path / 'untouched.bin').write_bytes(b'original data\x00')
    return root


def test_repair_preserves_source_vertices_and_unrelated_files(tmp_path):
    source = bundle(tmp_path)
    before = {p.relative_to(source): p.read_bytes() for p in source.rglob('*') if p.is_file()}
    output, scene = tmp_path / 'copy', tmp_path / 'scene.yaml'
    report = prepare(source, output, scene=scene)
    assert report['parts']['fat']['reordered_cells'] == [0]
    assert report['parts']['liver']['reordered_cells'] == []
    assert json.loads((output / 'three-psm-provenance.json').read_text()) == report
    for name, content in before.items():
        assert (source / name).read_bytes() == content
        if str(name) != 'fat/model.tetras':
            assert (output / name).read_bytes() == content
    for part in report['parts']:
        points = np.loadtxt(output / part / 'model.vertices')
        cells = np.loadtxt(output / part / 'model.tetras', dtype=int, ndmin=2)
        assert (signed_volume(points, cells) > 0).all()
    authored = yaml.safe_load(scene.read_text())
    assert authored['tissue'] == str(output)
    assert authored['connector_parts']['gallbladder-fat.connector'] == ['fat', 'gallbladder']
    with pytest.raises(FileExistsError):
        prepare(source, output)
    with pytest.raises(FileExistsError):
        prepare(source, tmp_path / 'other', scene=scene)


def test_flat_cells_and_nested_outputs_are_rejected(tmp_path):
    source = bundle(tmp_path, flat=True)
    with pytest.raises(ValueError, match='remeshing'):
        prepare(source, tmp_path / 'copy')
    assert not (tmp_path / 'copy').exists()
    with pytest.raises(ValueError, match='non-nested'):
        prepare(source, source / 'copy')


@pytest.mark.parametrize('scene_path', ['source/new-scene.yaml', 'copy/liver/model.vertices'])
def test_scene_settings_cannot_modify_anatomy_directories(tmp_path, scene_path):
    source = bundle(tmp_path)
    before = {p.relative_to(source): p.read_bytes() for p in source.rglob('*') if p.is_file()}
    with pytest.raises(ValueError, match='outside the source and output'):
        prepare(source, tmp_path / 'copy', scene=tmp_path / scene_path)
    assert not (tmp_path / 'copy').exists()
    assert {p.relative_to(source): p.read_bytes() for p in source.rglob('*') if p.is_file()} == before
