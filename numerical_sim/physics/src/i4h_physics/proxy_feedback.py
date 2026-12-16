# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Portable next-step proxy loads, addressed by mount order and destination mapping.

Wrenches are expressed in component axes about the mounted body's COM. This
makes translated and rotated world replicas portable without mixing mappings.
Aitken's within-step residual history is reset by Newton before each interval.
"""
import json

import numpy as np

FORCES = 'proxy_feedback_v1'
LAYOUT = 'proxy_feedback_layout_v1'
KEYS = {FORCES, LAYOUT}


class ProxyFeedback:
    def __init__(self, solver, configuration, mappings):
        self.solver = solver
        self.mappings = tuple(mappings)
        # First declaration wins when several mounts share a Newton body.
        columns = list(dict.fromkeys(map(int, solver.proxy_bodies[0])))
        self.columns = [list(map(int, solver.proxy_bodies[0])).index(body) for body in columns]
        self.bodies = solver.proxy_bodies[:, self.columns]
        self.mapping = np.full(self.bodies.shape, -1, np.int32)
        for index, mapping in enumerate(self.mappings):
            selected = np.isin(self.bodies, mapping.proxy_ids_global.numpy())
            if np.any(self.mapping[selected] >= 0):
                raise ValueError('ambiguous proxy feedback mapping')
            self.mapping[selected] = index
        if np.any(self.mapping < 0):
            raise ValueError('missing proxy feedback mapping')
        com = solver.model.body_com.numpy()[self.bodies]
        if not np.all(com == com[0]):
            raise ValueError('portable proxy feedback requires replicated body COM layout')
        configuration = dict(configuration, columns=self.columns, com=com[0].tolist(),
                             frame='component_axes_body_com', version=1)
        self.header = np.frombuffer(json.dumps(configuration, sort_keys=True).encode(), dtype=np.uint8).copy()

    def _rotations(self):
        # Portable conversion is a host boundary. Normalize in float64 so a
        # round trip does not scale loads through float32 quaternion norm error.
        quaternions = self.solver.mounts.env_xform.numpy()[:, 3:].astype(np.float64)
        norms = np.linalg.norm(quaternions, axis=1, keepdims=True)
        if not np.isfinite(quaternions).all() or np.any(norms == 0):
            raise ValueError('invalid proxy feedback coordinate frame')
        quaternions /= norms
        rotations = []
        for x, y, z, w in quaternions:
            rotations.append([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                              [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                              [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
        return np.asarray(rotations)

    def _headers(self, ids):
        rows = [np.tile(self.header, (len(ids), 1))]
        for group in self.solver.mounts.groups:
            # Compare the selected patients only. A shared offset and the
            # same row in a heterogeneous per_env table are equivalent.
            offsets = group.offset.numpy()[ids]
            if not np.isfinite(offsets).all():
                raise ValueError('invalid proxy mount offset')
            packed = np.ascontiguousarray(offsets, dtype='<f4').view(np.uint8)
            rows.append(packed.reshape(len(ids), np.prod(packed.shape[1:])))
            enabled = group.feedback_enabled.numpy()[ids]
            if not np.isin(enabled, [0, 1]).all():
                raise ValueError('invalid proxy feedback enable mask')
            rows.append(enabled.astype(np.uint8))
        return np.concatenate(rows, axis=1)

    def export_worlds(self, ids):
        values = np.empty((len(ids), self.bodies.shape[1], 6), np.float32)
        buffers = [p.coupling_forces.numpy() for p in self.mappings]
        rotations = self._rotations()
        for i, world in enumerate(ids):
            inverse = rotations[world]
            for j, body in enumerate(self.bodies[world]):
                value = buffers[self.mapping[world, j]][body]
                values[i, j, :3] = value[:3] @ inverse
                values[i, j, 3:] = value[3:] @ inverse
        return {FORCES: values, LAYOUT: self._headers(ids)}

    def validate_worlds(self, bundle, ids):
        if not KEYS <= set(bundle):
            raise ValueError('proxy continuation requires proxy_feedback_v1 and layout')
        header, values = np.asarray(bundle[LAYOUT]), np.asarray(bundle[FORCES])
        expected = self._headers(ids)
        if header.dtype != np.uint8 or header.shape != expected.shape or not np.array_equal(header, expected):
            raise ValueError('proxy feedback configuration/layout/frame mismatch')
        if values.dtype != np.float32 or values.shape != (len(ids), self.bodies.shape[1], 6) or not np.isfinite(values).all():
            raise ValueError('proxy feedback shape/type/finite mismatch')
        arrays = [p.coupling_forces for p in self.mappings]
        buffers = [a.numpy().copy() for a in arrays]
        rotations = self._rotations()
        # Clear all selected body rows in every mapping before scattering. This
        # also discards loads left in a destination's nonowning mappings.
        selected = self.bodies[ids].ravel()
        for buffer in buffers:
            buffer[selected] = 0
        for i, world in enumerate(ids):
            rotation = rotations[world].T
            for j, body in enumerate(self.bodies[world]):
                value = values[i, j]
                buffer = buffers[self.mapping[world, j]]
                buffer[body, :3] = value[:3] @ rotation
                buffer[body, 3:] = value[3:] @ rotation
        return list(zip(arrays, buffers))
