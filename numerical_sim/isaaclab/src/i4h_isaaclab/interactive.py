# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Interactive robot worker and completed render frames; no viewer dependency."""
import argparse
import copy
import math
import sys
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace

import torch
import warp as wp
from i4h_host.handoff import CommandQueue, FrameRing, LatestValue, Pacer

CONTROL_FIELDS = ('root', 'shaft_q', 'wrist_q', 'jaw_q', 'jaw_angle', 'sphere_q', 'sphere_active')


def add_arguments(parser):
    parser.add_argument('--threaded', action=argparse.BooleanOptionalAction, default=True,
                        help='independent physics worker for interactive CUDA robot viewing')
    parser.add_argument('--render-fps', type=float, default=60., help='display cap, independent of control rate')


class RobotFrame:
    """The Slang snapshot protocol plus native articulation transforms."""

    def __init__(self, env, allocate=False):
        # CLI parsing imports this module before Kit starts. Domain imports load
        # Newton/USD, so defer them until the environment already exists.
        from i4h_physics.systems.mechanics.surface import Surface
        from i4h_physics.systems.rods.rod_direct import RodDirect
        from i4h_physics.systems.rods.rod_pbd import RodPbd

        try:
            from i4h_surgical.systems.fluids.smoke import Smoke
            from i4h_surgical.systems.instruments.clipping import Clipping
            from i4h_surgical.systems.instruments.instrument_control import InstrumentControl
            from i4h_surgical.systems.mechanics.centreline import Centreline
        except ModuleNotFoundError as error:
            if error.name != 'i4h_surgical':
                raise
            Smoke = Clipping = InstrumentControl = Centreline = ()

        sim = env.i4h.sim
        mk = wp.empty_like if allocate else lambda a: a
        scene = sim.scene
        self.q, self.pool_q, self.pool_flags = mk(scene.q), mk(scene.pool.q), mk(scene.pool.flags)
        self.tris = {s: mk(s.tris) for s in sim.systems if isinstance(s, Surface)}
        self.visual = {s: mk(s.appearance.visual) for s in self.tris if getattr(s, 'appearance', None) is not None}
        self.frame = {s: mk(s.frame) for s in sim.systems if isinstance(s, (RodDirect, RodPbd))}
        self.smoke = {s: (mk(s.pos_age), mk(s.vel_life)) for s in sim.systems if isinstance(s, Smoke)}
        self.clip = {s: (mk(s.node), mk(s.active)) for s in sim.systems if isinstance(s, Clipping)}
        self.centreline = {s: mk(s.positions) for s in sim.systems if isinstance(s, Centreline)}
        control = next((s for s in sim.systems if isinstance(s, InstrumentControl)), None)
        self.control = None if control is None else SimpleNamespace(
            **{name: mk(getattr(control, name)) for name in CONTROL_FIELDS},
            **{name: getattr(control, name) for name in ('wrist_pivot', 'jaw_anchor', 'sphere_radius', 'sphere_count')})
        self.native = SimpleNamespace(body_q=mk(sim.state.body_q), particle_q=None)
        self.arrays = [self.q, self.pool_q, self.pool_flags, self.native.body_q,
                       *self.tris.values(), *self.visual.values(), *self.frame.values(),
                       *(a for pair in self.smoke.values() for a in pair),
                       *(a for pair in self.clip.values() for a in pair), *self.centreline.values()]
        if control is not None:
            self.arrays += [getattr(self.control, name) for name in CONTROL_FIELDS]
        self.readout_arrays = {(s.id, name): mk(a) for s in sim.systems for name, a in s.readouts().items()}
        self.arrays += list(self.readout_arrays.values())
        self.readout_host_arrays, self.readout_host = {}, {}
        if allocate:
            for key, a in self.readout_arrays.items():
                host = wp.empty(a.shape, dtype=a.dtype, device='cpu', pinned=True)
                self.readout_host_arrays[key] = host
                self.readout_host[key] = host.numpy()
        self.task_rows = self.task_host = self.task_progress = self.task_history = None
        self.event, self.release = wp.Event(scene.device), wp.Event(scene.device)
        self.held, self.step, self.time, self.t = False, -1, 0., 0.
        self.status = {}

    def wait(self, stream):
        stream.wait_event(self.event)

    def done(self, stream):
        stream.record_event(self.release)


class RobotWorker(threading.Thread):
    """Only this thread may access a running environment or its input controller."""

    def __init__(self, env, ring, step, controller=None, steps=0, realtime=True, status=None):
        super().__init__(name='i4h-robot-physics', daemon=True)
        self.env, self.ring, self.step_action = env, ring, step
        self.controller, self.status_callback = controller, status
        self.commands, self.motion = CommandQueue(), LatestValue()
        self.reader_waiting, self.reader_finished = threading.Event(), threading.Event()
        self.reader_finished.set()
        self.limit, self.steps, self.realtime = steps, 0, realtime
        self.paused = self.single = self.stopping = self.done = False
        self.error = None
        self.pacer = Pacer(env.step_dt)
        self.started_at = self.finished_at = 0.
        self.status = {'one_way': env.one_way, 'failed': False}

    @property
    def sim(self):
        return self.env.i4h.sim

    def edit(self, fn):
        def command():
            self._idle()
            fn(self.sim)
            if hasattr(self.ring, 'refresh'):
                self.ring.refresh()
        self.commands.put(command)

    def pause(self, on=None):
        def command():
            self.paused = not self.paused if on is None else bool(on)
            self.single = False
            self._idle()
            self.motion.put(None)
            self.pacer.reset()
        self.commands.put(command)

    def step_once(self):
        def command():
            self.paused = self.single = True
            self._idle()
        self.commands.put(command)

    def reset(self, env_ids=None):
        def command():
            self._idle()
            self.motion.put(None)
            if env_ids is None:
                self.env.reset()
            else:
                ids = torch.as_tensor(env_ids, device=self.env.device, dtype=torch.long)
                self.env.reset(env_ids=ids)
            if hasattr(self.ring, 'refresh'):
                self.ring.refresh()
            if self.controller is not None:
                self.controller.reset()
            self.ring.invalidate()
            self.status.update(failed=False, reasons=[])
            self.pacer.reset()
        self.commands.put(command)

    def set_one_way(self, enabled):
        def command():
            self.env.set_one_way(enabled)
            self.status['one_way'] = enabled
        self.commands.put(command)

    def set_realtime(self, on):
        def command():
            self.realtime = bool(on)
            self.pacer.reset()
        self.commands.put(command)

    def _idle(self):
        if self.controller is not None:
            self.controller.idle()

    def check(self):
        if self.error is not None:
            raise RuntimeError('robot physics worker failed') from self.error

    def stop(self):
        self.stopping = True
        self.join(10.)
        if self.is_alive():
            raise RuntimeError('robot physics worker did not stop; resources remain owned by it')

    def _publish(self):
        if self.status_callback is not None and (self.steps % 5 == 0 or self.status.get('failed')):
            self.status.update(self.status_callback())
            self.status['status_step'] = self.steps
            self.status['status_time'] = time.perf_counter()
        self.ring.live.status = {**self.status, 'steps': self.steps,
                                'control_hz': self.steps / max(time.perf_counter() - self.started_at, 1e-6)}
        self.ring.publish(self.steps * self.env.step_dt)

    def run(self):
        device = self.env.i4h.scene.device
        stream = wp.get_stream(device)
        self.started_at = time.perf_counter()
        try:
            torch_stream = torch.cuda.ExternalStream(stream.cuda_stream, device=self.env.device)
            with wp.ScopedStream(stream), torch.cuda.stream(torch_stream):
                while not self.stopping and (not self.limit or self.steps < self.limit):
                    # RLock is not fair: an over-budget worker can otherwise
                    # reacquire it for many steps before a waiting viewer runs.
                    # Give that reader one turn at the completed-step boundary.
                    if self.reader_waiting.is_set():
                        self.reader_finished.wait(.01)
                        continue
                    if self.realtime and not self.paused:
                        self.pacer.wait()
                    if not self.tick():
                        time.sleep(.002)
        except BaseException as error:
            self.error = error
        finally:
            try:
                self._idle()
                wp.synchronize_stream(stream)
            except BaseException as error:
                if self.error is None:
                    self.error = error
            self.finished_at = time.perf_counter()
            self.done = True

    def tick(self):
        stream = wp.get_stream(self.env.i4h.scene.device)
        with self.ring.lock:
            changed = False
            for command in self.commands.drain():
                wp.synchronize_stream(stream)
                command()
                changed = True
            if changed:
                self._publish()
            if self.paused and not self.single:
                return False
            motion, stamp = self.motion.get()
            self.status['input_age_ms'] = 1000 * (time.perf_counter() - stamp)
            if not getattr(self.controller, 'live_device', False) and time.perf_counter() - stamp > .2:
                motion = None
            advanced = self.step_action(motion, self.paused)
            if advanced is not False:
                self.steps += 1
            self._publish()
            self.single = False
            return True


class RenderSession:
    """Detach automatic Lab rendering while a main-thread viewer consumes frames."""

    def __init__(self, env, step, *, controller=None, steps=0, realtime=True, status=None):
        self.env = env
        self.visualizers = list(env.sim.visualizers)
        self.render_enabled = env.render_enabled
        self.stream = wp.Stream(env.i4h.scene.device)
        live = RobotFrame(env)
        slots = [RobotFrame(env, allocate=True) for _ in range(3)]
        env.i4h.scene.check_memory({'robot_snapshots': sum(a.size * wp.types.type_size_in_bytes(a.dtype)
                                                        for a in live.arrays) * 3})
        self.ring = FrameRing(live, slots, env.i4h.scene.device, self._copy_extra)
        self.ring.refresh = self._refresh
        self.worker = RobotWorker(env, self.ring, step, controller, steps, realtime, status)
        if status is not None:
            self.worker.status.update(status())
        self.ring.live.status = dict(self.worker.status)
        self.frame = None
        self.frame_ages = []
        self.started = False
        env._interactive_session = self

    def _refresh(self):
        # A reset/edit may reconstruct source storage. Finish outstanding reads
        # before rebinding it, even when the displayed generation is unchanged.
        wp.synchronize_stream(self.stream)
        fresh = RobotFrame(self.env)
        old = self.ring.live
        def layout(frame):
            return [(a.shape, a.dtype) for a in frame.arrays]
        if layout(fresh) != layout(old) or set(fresh.tris) != set(old.tris):
            raise RuntimeError('scene storage layout changed; stop the viewer before rebuilding geometry')
        fresh.status = old.status
        self.ring.live = fresh
        self.ring.invalidate()

    def _copy_extra(self, slot, stream):
        for key, host in slot.readout_host_arrays.items():
            wp.copy(host, slot.readout_arrays[key], stream=stream)
        slot.status = copy.deepcopy(self.ring.live.status)

    def start(self, threaded=True):
        self.threaded = threaded
        self.switch_interval = sys.getswitchinterval()
        self.ring.publish()
        wp.synchronize_event(self.ring.last.event)
        self.frame = self.ring.acquire()
        self.env.sim.visualizers.clear()
        self.env.render_enabled = False
        sys.setswitchinterval(.0002)
        self.started = True
        self.worker.started_at = time.perf_counter()
        if threaded:
            self.worker.start()

    def advance(self):
        if not self.threaded:
            self.worker.tick()
            self.worker.done = bool(self.worker.limit and self.worker.steps >= self.worker.limit)

    @contextmanager
    def reading(self):
        self.worker.check()
        self.worker.reader_finished.clear()
        self.worker.reader_waiting.set()
        try:
            with self.ring.lock:
                frame = self.ring.acquire()
                if frame is not None:
                    self.frame = frame
                    self.frame_ages.append(1000 * (time.perf_counter() - frame.time))
                    if len(self.frame_ages) > 600:
                        del self.frame_ages[:-600]
                with wp.ScopedStream(self.stream):
                    if frame is not None:
                        frame.wait(self.stream)
                    try:
                        yield frame
                    finally:
                        if frame is not None:
                            frame.done(self.stream)
        finally:
            self.worker.reader_waiting.clear()
            self.worker.reader_finished.set()

    def close(self):
        if self.started:
            if self.threaded and self.worker.ident is not None:
                self.worker.stop()
            else:
                self.worker._idle()
            self.started = False
        wp.synchronize_stream(self.stream)
        self.env.sim.visualizers[:] = self.visualizers
        self.env.render_enabled = self.render_enabled
        if hasattr(self, 'switch_interval'):
            sys.setswitchinterval(self.switch_interval)
        self.worker.check()

    def metrics(self):
        elapsed = (self.worker.finished_at or time.perf_counter()) - self.worker.started_at
        return {'control_hz': self.worker.steps / max(elapsed, 1e-6),
                'snapshot_age_ms': sum(self.frame_ages) / max(len(self.frame_ages), 1),
                'command_age_ms': self.frame.status.get('input_age_ms', 0.) if self.frame is not None else None}


def require_stopped(env):
    session = getattr(env, '_interactive_session', None)
    if session is not None and session.worker.is_alive():
        raise RuntimeError('physics worker is still running; environment and device resources must remain alive')


def validate_fps(value):
    if not math.isfinite(value) or value <= 0:
        raise ValueError('render-fps must be positive and finite')
    return value


class SnapshotBackend:
    """Static Lab scene metadata, with transforms supplied only by a held frame.

    The robot examples publish deformable meshes separately. Native SDK geometry
    batches and sensors are deliberately not borrowed from the live environment.
    """

    def __init__(self, backend):
        self.original = backend
        self.current = None

    def __getattr__(self, name):
        return getattr(self.original, name)

    @property
    def transforms_timestamp(self):
        return self.current.step if self.current is not None else -1

    @property
    def geometry_timestamp(self):
        return self.transforms_timestamp

    def get_transforms(self, output_format):
        from isaaclab.scene_data import SceneDataFormat

        result = SceneDataFormat.Transform()
        result.transforms = self.current.native.body_q
        return result

    @property
    def transforms(self):
        return self.get_transforms(None)

    def get_geometry_batches(self, output_format=None):
        return []


def snapshot_provider(visualizer):
    from isaaclab.scene_data import SceneDataProvider

    backend = SnapshotBackend(visualizer._scene_data_provider.backend)
    provider = SceneDataProvider(backend)
    visualizer._scene_data_provider = provider
    return backend


def rigid_render_model(model):
    """Keep rigid body indices while excluding solver-owned particle rendering.

    Newton GL processes particles even when its particle visibility is off.
    i4h geometry is published separately from completed snapshots, so giving GL
    the live particle model would both duplicate tissue and borrow mutable flags.
    """
    render_model = copy.copy(model)
    render_model.particle_count = render_model.tri_count = 0
    # Newton exposes this tuple through a read-only property. Rebind the
    # shallow copy's storage; never mutate the original model's collection.
    render_model._deformable_visual_meshes = ()
    return render_model


def prepare_gl(visualizer, frame):
    """Enqueue GPU reads before releasing the slot; draw/UI follow outside."""
    visualizer._viewer.begin_frame(frame.t)
    visualizer._viewer.log_state(frame.native)
    visualizer._log_pending_meshes()


def prepare_kit(visualizer, backend, frame):
    backend.current = frame
    visualizer._fabric.update_transforms(visualizer._scene_data_provider)
    visualizer._fabric.update_geometries(visualizer._scene_data_provider, frame.step)


def draw_kit(visualizer):
    # Never call SimulationContext.render(): it would access the live backend.
    visualizer._app_pumped_this_step = visualizer._pump_kit_app_update()
