# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Portable loads follow mount identities through body and mapping permutations."""
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp
from i4h_physics.proxy_feedback import ProxyFeedback


def feedback_runtime(bodies, *, aitken, rotation=0., configuration=None):
    bodies = np.asarray(bodies, np.int32)
    count = int(bodies.max()) + 1
    mappings = [np.unique(row) for row in bodies] if aitken else [np.unique(bodies)]
    mappings = [SimpleNamespace(proxy_ids_global=wp.array(ids, dtype=int, device='cpu'),
                                coupling_forces=wp.zeros(count, dtype=wp.spatial_vector, device='cpu'))
                for ids in mappings]
    q = wp.quat_from_axis_angle(wp.vec3(0., 0., 1.), rotation)
    transforms = wp.array([wp.transform(wp.vec3(0.), q)]*len(bodies), dtype=wp.transform, device='cpu')
    solver = SimpleNamespace(proxy_bodies=bodies, _proxy_mappings=mappings,
        model=SimpleNamespace(body_com=wp.zeros(count, dtype=wp.vec3, device='cpu')),
        mounts=SimpleNamespace(env_xform=transforms, groups=[]))
    return ProxyFeedback(solver, configuration or dict(mode='lagged', relaxation_mode='aitken' if aitken else 'fixed'), mappings)


@pytest.mark.parametrize('aitken', [False, True])
def test_shared_bodies_deduplicate_and_scatter_through_destination_mappings(aitken):
    source = feedback_runtime([[1, 1, 3], [2, 2, 4]], aitken=aitken)
    for mapping in source.solver._proxy_mappings:
        data = mapping.coupling_forces.numpy()
        for body in mapping.proxy_ids_global.numpy():
            data[body] = np.arange(6, dtype=np.float32) + 10*body
        mapping.coupling_forces.assign(data)
    bundle = source.export_worlds(np.array([1, 0]))
    assert bundle['proxy_feedback_v1'].shape == (2, 2, 6)
    destination = feedback_runtime([[5, 5, 7], [1, 1, 3], [2, 2, 4]], aitken=aitken, rotation=np.pi/2)
    for mapping in destination.solver._proxy_mappings:
        mapping.coupling_forces.fill_(wp.spatial_vector(99.))
    before = [mapping.coupling_forces.numpy().copy() for mapping in destination.solver._proxy_mappings]
    writes = destination.validate_worlds(bundle, np.array([0, 2]))
    for array, data in writes:
        array.assign(data)
    restored = destination.export_worlds(np.array([0, 2]))
    np.testing.assert_allclose(restored['proxy_feedback_v1'], bundle['proxy_feedback_v1'], atol=1e-5, rtol=0)
    for mapping, previous in zip(destination.solver._proxy_mappings, before):
        np.testing.assert_array_equal(mapping.coupling_forces.numpy()[[1, 3]], previous[[1, 3]])
    incompatible = dict(bundle)
    incompatible['proxy_feedback_layout_v1'] = bundle['proxy_feedback_layout_v1'].copy()
    incompatible['proxy_feedback_layout_v1'][0, 0] ^= 1
    with pytest.raises(ValueError, match='configuration/layout/frame'):
        destination.validate_worlds(incompatible, np.array([0, 2]))
