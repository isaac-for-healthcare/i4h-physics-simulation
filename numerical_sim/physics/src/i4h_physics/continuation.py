# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint copy of i4h-owned rows between State and Control containers of one finalized Model.

The copied set is every declared State and Control field plus the scene's own rows of the native particle
position, velocity and force arrays. Rows are selected by world; foreign host rows and padding are never written.
"""
from typing import Any

import newton
import numpy as np
import warp as wp
from i4h_physics.storage import Owner

NATIVE = ("particle_q", "particle_qd", "particle_f")
FOREIGN = -2  # row map entry of a row this scene does not own


@wp.kernel
def copy_rows(world: wp.array(dtype=wp.int32), mask: wp.array(dtype=wp.bool), width: int,
              src: wp.array2d(dtype=Any), dst: wp.array2d(dtype=Any)):
    """Copy row ``r`` when its world is selected; shared rows (world -1) follow the last mask slot."""
    r = wp.tid()
    w = world[r]
    if w < -1:
        return
    if w < 0:
        w = mask.shape[0] - 1
    if mask[w]:
        for j in range(width):
            dst[r, j] = src[r, j]


def words(array):
    """``(rows, n)`` unsigned view of an array's rows without copying; keeps the backing array alive."""
    row_bytes = wp.types.type_size_in_bytes(array.dtype)
    dtype, size = (wp.uint32, 4) if row_bytes % 4 == 0 else (wp.uint8, 1)
    view = wp.array(ptr=array.ptr, dtype=dtype, shape=(array.shape[0], row_bytes // size), device=array.device,
                    capacity=array.shape[0] * row_bytes, copy=False)
    view._ref = array
    return view


def layout(array):
    return None if array is None else (array.ptr, array.shape, array.strides, array.dtype, array.device)


class Continuation:
    """Row maps and word views of one binding, built once at binding."""

    def __init__(self, scene):
        self.scene, self.storage = scene, scene.storage
        declarations, model, dev, E = self.storage.declarations, scene.model, scene.device, scene.envs
        self.state, self.control = self.storage.container(Owner.STATE), self.storage.container(Owner.CONTROL)
        particles = np.full(max(1, model.particle_count), FOREIGN, np.int32)
        if scene.main.width and model.particle_count:
            base, stride, col = scene.main.place(E)
            for world in range(E):
                start = base + col + world * stride
                particles[start:start + scene.main.width] = world
        maps = {}

        def particle_map():
            if "particles" not in maps:
                maps["particles"] = (wp.array(particles, dtype=wp.int32, device=dev), bool((particles != FOREIGN).all()))
            return maps["particles"]

        def row_map(domain, rows):
            if domain in maps:
                return maps[domain]
            if domain.custom:
                host = declarations.rows(domain)[0] if domain.count else np.full(1, FOREIGN, np.int32)
                device = getattr(model.i4h, f"{domain.frequency[4:]}_world") if domain.count else None
            elif domain.frequency == newton.Model.AttributeFrequency.PARTICLE:
                return particle_map()
            elif domain.frequency == newton.Model.AttributeFrequency.WORLD:
                # The optional trailing global row belongs to the host, not this scene.
                host, device = np.full(rows, FOREIGN, dtype=np.int32), None
                host[:E] = np.arange(E, dtype=np.int32)
            else:
                raise NotImplementedError(f"no world layout for native frequency {domain.frequency}")
            if host.shape[0] != rows:
                raise ValueError(f"row identities of {domain.instance} do not cover its backing rows")
            if device is None:
                device = wp.array(host, dtype=wp.int32, device=dev)
            maps[domain] = (device, bool((host != FOREIGN).all()))
            return maps[domain]

        # (owner, key or native name, row map, whole-array copy allowed without a mask, bound array, bound words)
        self.entries = []
        for key, field in declarations.fields.items():
            if field.owner is Owner.MODEL:
                continue
            array = self.storage.backing(key)
            world, whole = row_map(field.domain, array.shape[0])
            self.entries.append((field.owner, key, world, whole, array, words(array)))
        if model.particle_count:
            world, whole = particle_map()
            for name in NATIVE:
                array = getattr(self.state, name)
                if array is not None:
                    self.entries.append((Owner.STATE, name, world, whole, array, words(array)))
        self._all = wp.ones(E + 1, dtype=wp.bool, device=dev)
        #: the bound Control is the Model's template (``model.control(clone_variables=False)``)
        self.shared = any(owner is Owner.CONTROL and bound.size and bound.ptr == getattr(model.i4h, declarations.name(key)).ptr
                          for owner, key, _, _, bound, _ in self.entries)
        owned = [device for device, _ in maps.values() if not any(device is a for a in vars(model.i4h).values())]
        #: device bytes this object allocated: its row maps and the all-worlds mask
        self.allocated_bytes = sum(a.size * wp.types.type_size_in_bytes(a.dtype) for a in (*owned, self._all))

    def _other(self, state, control, save):
        """Validated arrays and word views of another State and Control of this Model. Nothing is retained: the
        views do not own memory, and a host may allocate checkpoints freely."""
        if state is self.state or control is self.control:
            raise ValueError("continuation needs a State and Control other than the bound ones")
        self.storage.check_containers(state, control)
        if self.shared and not save:
            raise ValueError("the bound Control shares its buffers with the Model's initialization templates; "
                             "restoring into it would rewrite them")
        model, arrays = self.scene.model, []
        for owner, key, _, _, bound, _ in self.entries:
            container = state if owner is Owner.STATE else control
            array = getattr(container, key, None) if isinstance(key, str) else self.storage.backing(key, container)
            if layout(array) is None or layout(array)[1:] != layout(bound)[1:]:
                raise ValueError(f"incompatible continuation buffer: {key}")
            if owner is Owner.CONTROL and array.ptr == getattr(model.i4h, self.storage.declarations.name(key)).ptr:
                raise ValueError("this Control shares its buffers with the Model's initialization templates; "
                                 "continuation needs a Control created with clone_variables=True")
            arrays.append(array)
        return arrays, [words(a) for a in arrays]

    def copy(self, state, control, mask, save):
        """``save``: bound containers to ``state`` and ``control``; otherwise the reverse. ``mask`` is ``(E+1,)``
        bool or None for every row this scene owns."""
        arrays, views = self._other(state, control, save)
        dev = self.scene.device
        for (_, _, world, whole, bound, bound_words), other, other_words in zip(self.entries, arrays, views):
            if not bound.size:
                continue
            if mask is None and whole:
                wp.copy(other if save else bound, bound if save else other)
                continue
            src, dst = (bound_words, other_words) if save else (other_words, bound_words)
            wp.launch(copy_rows, dim=world.shape[0], inputs=[world, self._all if mask is None else mask, src.shape[1], src], outputs=[dst], device=dev)

    def portable_layout(self):
        """Named arrays and world rows, independent of batching and host padding."""
        result = {}
        for owner, key, world, _, array, _ in self.entries:
            name = key if isinstance(key, str) else self.storage.declarations.name(key)
            name = f"{owner.value}_{name}"
            if name in result:
                raise ValueError(f"duplicate continuation field {name}")
            result[name] = (array, world.numpy())
        return result

    def export_worlds(self, env_ids=None):
        """Export episode rows; shared rows repeat, foreign rows and padding are omitted.

        Source and configuration identity must be supplied and validated by the host.
        """
        ids = np.arange(self.scene.envs) if env_ids is None else np.asarray(env_ids, dtype=np.int64)
        if ids.ndim != 1 or np.any(ids < 0) or np.any(ids >= self.scene.envs) or len(np.unique(ids)) != len(ids):
            raise ValueError("invalid continuation world selection")
        result = {}
        for name, (array, worlds) in self.portable_layout().items():
            data = array.numpy()
            rows = [data[(worlds == world) | (worlds == -1)] for world in ids]
            if rows and any(row.shape != rows[0].shape for row in rows):
                raise ValueError(f"nonuniform continuation rows: {name}")
            result[name] = np.stack(rows) if rows else np.empty((0, 0, *data.shape[1:]), data.dtype)
        feedback = getattr(self, "proxy_feedback", None)
        if feedback is not None:
            result.update(feedback.export_worlds(ids))
        return result

    def validate_worlds(self, bundle, env_ids=None):
        """Validate every field before writes, including shared-row peer isolation."""
        ids = np.arange(self.scene.envs) if env_ids is None else np.asarray(env_ids, dtype=np.int64)
        if ids.ndim != 1 or np.any(ids < 0) or np.any(ids >= self.scene.envs) or len(np.unique(ids)) != len(ids):
            raise ValueError("invalid continuation world selection")
        layout = self.portable_layout()
        from i4h_physics.proxy_feedback import KEYS
        feedback = getattr(self, "proxy_feedback", None)
        expected = set(layout) | (KEYS if feedback is not None else set())
        if set(bundle) != expected:
            raise ValueError("continuation fields differ")
        writes = []
        for name, (array, worlds) in layout.items():
            data, source = array.numpy().copy(), np.asarray(bundle[name])
            rows = [np.flatnonzero((worlds == world) | (worlds == -1)) for world in ids]
            count = len(rows[0]) if rows else 0
            if source.shape != (len(ids), count, *data.shape[1:]) or source.dtype != data.dtype:
                raise ValueError(f"continuation shape/dtype mismatch: {name}")
            shared = np.flatnonzero(worlds == -1)
            shared_value = None
            for index, selected in enumerate(rows):
                values = source[index]
                if len(shared):
                    value = values[np.isin(selected, shared)]
                    if shared_value is not None and value.tobytes() != shared_value.tobytes():
                        raise ValueError(f"conflicting shared continuation rows: {name}")
                    if len(ids) != self.scene.envs and value.tobytes() != data[shared].tobytes():
                        raise ValueError(f"shared continuation would change unselected peers: {name}")
                    shared_value = value
                data[selected] = values
            writes.append((array, data))
        if feedback is not None:
            writes.extend(feedback.validate_worlds(bundle, ids))
        return writes

    def import_worlds(self, bundle, env_ids=None):
        """Restore episode rows without reset, history initialization or cache mutation."""
        for array, data in self.validate_worlds(bundle, env_ids):
            array.assign(data)
