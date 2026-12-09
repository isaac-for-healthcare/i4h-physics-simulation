# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded GPU handoff and host commands, independent of domains and viewers."""
import queue
import threading
import time

import warp as wp


class Pacer:
    def __init__(self, period):
        self.period = float(period)
        self.reset()

    def reset(self):
        self.next = time.perf_counter() + self.period

    def wait(self):
        remaining = self.next - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)
        elif remaining < -self.period:
            self.next = time.perf_counter()
        self.next += self.period


class CommandQueue(queue.SimpleQueue):
    """Ordered mutations; callbacks execute only on the owning worker."""

    def drain(self, block=False):
        while True:
            try:
                command = self.get(timeout=.05) if block else self.get_nowait()
            except queue.Empty:
                return
            block = False
            yield command


class LatestValue:
    """A replaceable input sample, never a backlog of old motion commands."""

    def __init__(self, value=None):
        self.lock = threading.Lock()
        self.value = value
        self.time = time.perf_counter()

    def put(self, value):
        with self.lock:
            self.value, self.time = value, time.perf_counter()

    def get(self):
        with self.lock:
            return self.value, self.time


class FrameRing:
    """Single producer/consumer ring over preallocated, application-owned slots.

    Slots expose arrays, event, release, held, step, time and t. The caller owns
    domain collection and any additional host-copy work. Event queries, capture
    and buffer rebuilding must use the same lock.
    """

    def __init__(self, live, slots, device, copy_extra=None):
        if len(slots) < 2:
            raise ValueError('frame handoff requires at least two slots')
        self.device = wp.get_device(device)
        if not self.device.is_cuda:
            raise ValueError('GPU handoff requires CUDA')
        if any(not a.is_contiguous for a in live.arrays):
            raise ValueError('snapshot sources must be contiguous')
        self.live, self.slots, self.copy_extra = live, slots, copy_extra
        self.lock = threading.RLock()
        self.count = self.generation = 0
        self.last = None
        for slot in slots:
            slot.generation = -1
            if len(slot.arrays) != len(live.arrays):
                raise ValueError('snapshot array layouts differ')
            for dst, src in zip(slot.arrays, live.arrays):
                if dst.shape != src.shape or dst.dtype != src.dtype or not dst.is_contiguous:
                    raise ValueError('snapshot array layouts differ')

    def invalidate(self):
        with self.lock:
            self.generation += 1

    def publish(self, t=0.):
        if self.last is not None:
            wp.synchronize_event(self.last.event)
        stream = wp.get_stream(self.device)
        with self.lock:
            free = [s for s in self.slots if not s.held]
            if len(free) > 1:
                free.remove(max(free, key=lambda s: s.step))
            slot = min(free, key=lambda s: s.step)
            stream.wait_event(slot.release)
            for dst, src in zip(slot.arrays, self.live.arrays):
                wp.copy(dst, src, stream=stream)
            if self.copy_extra is not None:
                self.copy_extra(slot, stream)
            stream.record_event(slot.event)
            slot.step, slot.time, slot.t = self.count, time.perf_counter(), float(t)
            slot.generation = self.generation
            self.count += 1
            self.last = slot

    def acquire(self):
        with self.lock:
            held = next((s for s in self.slots if s.held), None)
            floor = held.step if held is not None else -1
            ready = [s for s in self.slots if s.step > floor and s.generation == self.generation and s.event.is_complete]
            if not ready:
                return held if held is not None and held.generation == self.generation else None
            newest = max(ready, key=lambda s: s.step)
            if held is not None:
                held.held = False
            newest.held = True
            return newest
