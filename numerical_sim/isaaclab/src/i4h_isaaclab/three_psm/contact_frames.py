# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Attach proximal contact chains to the PSM links, independently of its jaws."""
from dataclasses import dataclass
from functools import partial

import newton
import numpy as np
import warp as wp
from i4h_physics.mount_storage import find_body
from i4h_physics.storage import Field, Owner
from i4h_physics.systems.base import System


def link_indices(builder, *, names, envs, link):
    return np.asarray([[find_body(builder, 'PSM_' + name + '/' + link, e)
                        for name in names] for e in range(envs)], np.int32)


@dataclass(eq=False)
class PsmContactFrames(System):
    instruments: object
    refs = ('instruments',)

    @classmethod
    def declare_storage(cls, authoring, declarations, spec, records):
        scene = authoring.scene
        record = scene.instrument_domains[spec['instruments']]
        domain, names = record['domains']['runtime'], record['names']
        sid = spec.get('id', spec['type'])
        fields = {}
        for key, link in [('wrist_base', 'psm_tool_roll_link'),
                          ('shaft_base', 'psm_main_insertion_link')]:
            field = Field(domain, sid + '_' + key, Owner.MODEL, wp.int32,
                          domain.shape, 'world, instrument', 'persistent host link mapping',
                          references=newton.Model.AttributeFrequency.BODY,
                          attribute_name=sid + '_' + key)
            declarations.add(field, partial(link_indices, names=names, envs=scene.envs, link=link))
            fields[key] = field
        declarations.register_package(records=((scene, 'psm_contact_domains', {sid: fields}),))
        return fields

    def __post_init__(self):
        fields = self.scene.psm_contact_domains[self.id]
        for name in ('wrist_base', 'shaft_base'):
            field = fields[name]
            setattr(self, name, self.scene.attr(field.domain, field.key))
        field = self.scene.mount_domains['env_xform']
        self.env_xform = self.scene.attr(field.domain, field.key)
        self.scene.storage.register_package(identities=tuple(
            (self, name, getattr(self, name)) for name in ('wrist_base', 'shaft_base', 'env_xform')))

    def step_start(self, scene, dt):
        self.place(scene, None, False)

    def reset(self, scene, mask):
        self.place(scene, mask, True)

    def place(self, scene, mask, reset):
        ic = self.instruments
        wp.launch(place_proximal_chains, dim=(scene.envs, ic.sphere_count),
                  inputs=[mask, int(reset), scene.state.body_q, self.env_xform,
                          self.wrist_base, self.shaft_base, ic.sphere_instrument,
                          ic.sphere_chain, ic.sphere_chain_index, ic.sphere_chain_count,
                          ic.shaft_spacing, ic.root],
                  outputs=[ic.sphere_q, ic.sphere_q_prev, ic.sphere_active], device=scene.device)


@wp.kernel
def place_proximal_chains(mask: wp.array(dtype=wp.bool), reset: int,
                         body_q: wp.array(dtype=wp.transform),
                         env_xform: wp.array(dtype=wp.transform),
                         wrist_base: wp.array2d(dtype=wp.int32),
                         shaft_base: wp.array2d(dtype=wp.int32),
                         owner: wp.array(dtype=wp.int32), chain: wp.array(dtype=wp.int32),
                         index: wp.array(dtype=wp.int32), count: wp.array(dtype=wp.int32),
                         spacing: wp.array(dtype=wp.float32), root: wp.array2d(dtype=wp.vec3),
                         points: wp.array2d(dtype=wp.vec3), previous: wp.array2d(dtype=wp.vec3),
                         active: wp.array2d(dtype=wp.int32)):
    e, s = wp.tid()
    if mask and not mask[e]:
        return
    kind = chain[s]
    if kind != 1 and kind != 2:
        return  # distal chains retain their existing tip mount and jaw skinning
    k = owner[s]
    inverse = wp.transform_inverse(env_xform[e])
    wrist = wp.transform_point(inverse, wp.transform_get_translation(body_q[wrist_base[e, k]]))
    start = root[e, k]
    end = wrist
    if kind == 2:
        start = wrist
        end = wp.transform_point(inverse, wp.transform_get_translation(body_q[shaft_base[e, k]]))
    delta = end - start
    length = wp.length(delta)
    point = start
    enabled = wp.int32(0)
    if length > 1.0e-8:
        distance = spacing[k] * wp.float32(index[s])
        point = start + delta * (wp.min(distance, length) / length)
        if index[s] == 0 or distance < length:
            enabled = 1
        if kind == 1 and index[s] == count[s] - 1:
            point = end
            enabled = 1
    points[e, s] = point
    active[e, s] = enabled
    if reset:
        previous[e, s] = point
