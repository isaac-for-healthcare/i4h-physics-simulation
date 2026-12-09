# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ownership and command semantics without a CUDA runtime or window."""
import subprocess
import sys
import threading
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from i4h_host import handoff


def test_worker_yields_at_step_boundary_to_a_waiting_renderer(monkeypatch):
    from i4h_isaaclab.interactive import RobotWorker
    stream = SimpleNamespace(cuda_stream=1)
    initialized, ticked = threading.Event(), threading.Event()
    monkeypatch.setattr(handoff.wp, 'get_stream', lambda device: stream)
    monkeypatch.setattr(handoff.wp, 'synchronize_stream', lambda stream: None)
    monkeypatch.setattr(handoff.wp, 'ScopedStream', lambda stream: nullcontext())
    monkeypatch.setattr('torch.cuda.stream', lambda stream: nullcontext())

    def external_stream(*args, **kwargs):
        initialized.set()
        return stream

    monkeypatch.setattr('torch.cuda.ExternalStream', external_stream)
    env = SimpleNamespace(step_dt=1 / 30, one_way=True, device='cuda:0',
                          i4h=SimpleNamespace(scene=SimpleNamespace(device='cuda:0')))
    worker = RobotWorker(env, None, None, steps=1, realtime=False)

    def tick():
        ticked.set()
        worker.steps += 1
        return True

    worker.tick = tick
    worker.reader_finished.clear()
    worker.reader_waiting.set()
    worker.start()
    try:
        assert initialized.wait(1.)
        assert not ticked.wait(.05)
        worker.reader_waiting.clear()
        worker.reader_finished.set()
        worker.join(1.)
        worker.check()
        assert ticked.is_set() and worker.steps == 1 and not worker.is_alive()
    finally:
        worker.stopping = True
        worker.reader_finished.set()
        worker.join(1.)


def test_renderer_exception_releases_its_turn(monkeypatch):
    from i4h_isaaclab.interactive import RenderSession
    monkeypatch.setattr(handoff.wp, 'ScopedStream', lambda stream: nullcontext())
    session = RenderSession.__new__(RenderSession)
    session.worker = SimpleNamespace(check=lambda: None, reader_waiting=threading.Event(),
                                     reader_finished=threading.Event())
    session.ring = SimpleNamespace(lock=threading.RLock(), acquire=lambda: None)
    session.stream = None
    with pytest.raises(RuntimeError, match='viewer failure'):
        with session.reading():
            assert session.worker.reader_waiting.is_set()
            raise RuntimeError('viewer failure')
    assert not session.worker.reader_waiting.is_set()
    assert session.worker.reader_finished.is_set()


def test_kit_geometry_request_accepts_default_format_without_reading_live_backend():
    from i4h_isaaclab.interactive import SnapshotBackend, prepare_kit

    class LiveBackend:
        def get_geometry_batches(self, output_format=None):
            raise AssertionError('renderer must not request live geometry')

    backend = SnapshotBackend(LiveBackend())
    provider = SimpleNamespace(backend=backend)
    calls = []
    visualizer = SimpleNamespace(_scene_data_provider=provider, _fabric=SimpleNamespace(
        update_transforms=lambda provider: calls.append(provider.backend.current),
        update_geometries=lambda provider, step: calls.append((step, provider.backend.get_geometry_batches()))))
    frame = SimpleNamespace(step=17)
    prepare_kit(visualizer, backend, frame)
    assert calls == [frame, (17, [])]
    assert backend.get_geometry_batches(object()) == []


def test_viewer_argument_imports_do_not_load_usd_before_kit():
    # A fresh process matters: other package checks may already have loaded USD.
    subprocess.run([sys.executable, '-c', '''
import sys
import i4h_isaaclab.three_psm.run
from i4h_isaaclab.interactive import add_arguments
for prefix in ('i4h_physics', 'i4h_surgical', 'newton', 'pxr'):
    assert not any(name == prefix or name.startswith(prefix + '.') for name in sys.modules), prefix
'''], check=True, capture_output=True, text=True)


class Array:
    is_contiguous = True
    shape, dtype = (1,), int

    def __init__(self):
        self.value = 0


class Event:
    is_complete = False


@pytest.fixture
def ring(monkeypatch):
    stream = SimpleNamespace(wait_event=lambda event: None,
                             record_event=lambda event: setattr(event, 'is_complete', True))
    monkeypatch.setattr(handoff.wp, 'get_device', lambda device: SimpleNamespace(is_cuda=True))
    monkeypatch.setattr(handoff.wp, 'get_stream', lambda device: stream)
    monkeypatch.setattr(handoff.wp, 'synchronize_event', lambda event: None)
    monkeypatch.setattr(handoff.wp, 'copy', lambda dst, src, **kw: setattr(dst, 'value', src.value))
    live = SimpleNamespace(arrays=[Array()])
    slots = [SimpleNamespace(arrays=[Array()], held=False, step=-1, event=Event(), release=Event()) for _ in range(3)]
    return handoff.FrameRing(live, slots, 'cuda:0')


def test_slow_consumer_retains_its_buffers_and_skips_superseded_frames(ring):
    ring.live.arrays[0].value = 7
    ring.publish()
    held = ring.acquire()
    for value in range(20):
        ring.live.arrays[0].value = value
        ring.publish()
    assert held.arrays[0].value == 7
    latest = ring.acquire()
    assert latest is not held
    assert latest.arrays[0].value == 19
    assert latest.step == 20
    assert len(ring.slots) == 3


def test_incomplete_frame_is_not_visible(ring):
    ring.publish()
    held = ring.acquire()
    ring.publish()
    ring.last.event.is_complete = False
    assert ring.acquire() is held
    ring.last.event.is_complete = True
    assert ring.acquire().step == 1


def test_reset_generation_rejects_old_frames_until_new_publication(ring):
    ring.publish()
    old = ring.acquire()
    ring.invalidate()
    assert ring.acquire() is None
    ring.live.arrays[0].value = 42
    ring.publish()
    new = ring.acquire()
    assert new is not old and not old.held
    assert new.generation == 1 and new.arrays[0].value == 42


def test_motion_replaces_old_samples_without_a_backlog():
    motion = handoff.LatestValue()
    for value in range(1000):
        motion.put(value)
    value, stamp = motion.get()
    assert value == 999 and stamp > 0


def test_commands_are_ordered_and_execute_on_the_draining_thread():
    commands, results = handoff.CommandQueue(), []
    for value in range(3):
        commands.put(lambda value=value: results.append((value, threading.get_ident())))
    owner = threading.get_ident()
    assert not results
    for command in commands.drain():
        command()
    assert results == [(0, owner), (1, owner), (2, owner)]


def test_command_exception_is_not_swallowed():
    commands = handoff.CommandQueue()

    def fail():
        raise RuntimeError('invalid solver edit')

    commands.put(fail)
    with pytest.raises(RuntimeError, match='invalid solver edit'):
        for command in commands.drain():
            command()


def test_native_render_model_keeps_body_indices_without_live_particles():
    from i4h_isaaclab.interactive import rigid_render_model

    class Model(SimpleNamespace):
        @property
        def deformable_visual_meshes(self):
            return self._deformable_visual_meshes

    model = Model(body_count=4, particle_count=10, tri_count=8,
                  shape_body=object(), _deformable_visual_meshes=(object(),))
    rendered = rigid_render_model(model)
    assert rendered.body_count == model.body_count and rendered.shape_body is model.shape_body
    assert rendered.particle_count == rendered.tri_count == 0
    assert not rendered.deformable_visual_meshes
    assert model.particle_count == 10 and model.tri_count == 8 and model.deformable_visual_meshes


def test_recapture_cannot_overlap_a_snapshot_reader(ring):
    reader_entered, attempted, finished = threading.Event(), threading.Event(), threading.Event()

    def recapture():
        attempted.set()
        with ring.lock:
            ring.invalidate()
            finished.set()

    with ring.lock:
        reader_entered.set()
        thread = threading.Thread(target=recapture)
        thread.start()
        assert attempted.wait(1.)
        assert not finished.is_set()
    thread.join(1.)
    assert reader_entered.is_set() and finished.is_set() and not thread.is_alive()


def test_worker_startup_failure_clears_output_and_remains_reportable(monkeypatch):
    from i4h_isaaclab.interactive import RobotWorker
    calls = []
    stream = SimpleNamespace(cuda_stream=1)
    monkeypatch.setattr(handoff.wp, 'get_stream', lambda device: stream)
    monkeypatch.setattr(handoff.wp, 'synchronize_stream', lambda stream: calls.append('sync'))
    env = SimpleNamespace(step_dt=1 / 30, one_way=True, device='cuda:0',
                          i4h=SimpleNamespace(scene=SimpleNamespace(device='cuda:0')))
    controller = SimpleNamespace(idle=lambda: calls.append('idle'))
    worker = RobotWorker(env, None, None, controller=controller)

    def fail(*args, **kwargs):
        raise RuntimeError('stream startup failed')

    monkeypatch.setattr('torch.cuda.ExternalStream', fail)
    worker.run()
    assert calls == ['idle', 'sync'] and worker.done
    with pytest.raises(RuntimeError, match='robot physics worker failed') as error:
        worker.check()
    assert str(error.value.__cause__) == 'stream startup failed'


def test_robot_reset_and_single_step_execute_only_on_the_owner(monkeypatch):
    from i4h_isaaclab.interactive import RobotWorker
    calls = []
    stream = SimpleNamespace()
    monkeypatch.setattr(handoff.wp, 'get_stream', lambda device: stream)
    monkeypatch.setattr(handoff.wp, 'synchronize_stream', lambda stream: None)
    env = SimpleNamespace(step_dt=1 / 30, one_way=True,
                          i4h=SimpleNamespace(scene=SimpleNamespace(device='cpu')),
                          reset=lambda: calls.append('reset'))
    ring = SimpleNamespace(lock=threading.RLock(), live=SimpleNamespace(),
                           publish=lambda t: calls.append('publish'),
                           invalidate=lambda: calls.append('invalidate'))
    controller = SimpleNamespace(idle=lambda: calls.append('idle'), reset=lambda: calls.append('input-reset'))
    worker = RobotWorker(env, ring, lambda value, paused: calls.append('step'), controller=controller)
    worker.pause(True)
    worker.reset()
    assert calls == []
    assert worker.tick() is False
    assert calls.index('reset') < calls.index('input-reset') < calls.index('invalidate')
    assert 'step' not in calls
    worker.step_once()
    worker.tick()
    assert calls.count('step') == 1 and worker.steps == 1
    worker.tick()
    assert calls.count('step') == 1
