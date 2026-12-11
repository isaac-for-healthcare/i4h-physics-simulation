# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent native GL/Kit display cadence for the three-arm example."""
import time

import numpy as np
import torch
from i4h_host.handoff import Pacer
from i4h_isaaclab.interactive import (
    RenderSession,
    draw_kit,
    prepare_gl,
    prepare_kit,
    rigid_render_model,
    snapshot_provider,
)


def action_step(env, controller):
    def step(motion, paused):
        if motion is None:
            values, selected, clutch = np.zeros(24, np.float32), 0, True
            values.reshape(3, 8)[:, 6] = env.grip[0].detach().cpu().numpy()
        else:
            values, selected, clutch = motion
        if controller is not None:
            values = controller.action(selected, clutch=clutch or paused)
        else:
            values = values.copy()
            if clutch or paused:
                values.reshape(3, 8)[:, :6] = 0
                values.reshape(3, 8)[:, 7] = 0
        env.step(torch.as_tensor(values, device=env.device).repeat(env.num_envs, 1))
        env.assert_finite()
    return step


def native_loop(env, args, mode, controller=None):
    if mode == 'lab':
        from .lab_viewer import LabView
        view = LabView(env)
        visualizer, controls = view.viz, None
        visualizer._viewer.set_model(rigid_render_model(env.i4h.sim.model))
        visualizer._viewer.set_world_offsets((0., 0., 0.))
        visualizer._viewer.show_particles = False
        visualizer._viewer.picking_enabled = False
    else:
        from .kit_geometry import KitGeometry
        from .kit_viewer import KitControls
        view = KitGeometry(env)
        visualizer = view.visualizer
    view.has_device = controller is not None
    view.device_paused = False
    if mode == 'kit':
        controls = KitControls(view)
        backend = snapshot_provider(visualizer)
    session = RenderSession(env, action_step(env, controller), controller=controller,
                            steps=args.steps, realtime=args.realtime)
    pacer = Pacer(1. / args.render_fps)
    requested_one_way, paused = env.one_way, False
    frames, first = 0, time.perf_counter()
    try:
        session.start()
        while visualizer.is_running():
            session.worker.check()
            if view.reset or visualizer.consume_reset_request():
                session.worker.reset()
                view.grip[:] = view.action[:] = 0
                view.reset = False
            if view.one_way != requested_one_way:
                session.worker.set_one_way(view.one_way)
                requested_one_way = view.one_way
            now_paused = visualizer.is_training_paused()
            if now_paused != paused:
                session.worker.pause(now_paused)
                paused = now_paused
            values = view.action.copy()
            values[:, 6] = view.grip
            clutch = view.device_clutch() if mode == 'lab' else view.device_paused
            session.worker.motion.put((values.reshape(-1), view.selected, clutch))
            with session.reading() as frame:
                if frame is not None:
                    view.publish(frame)
                    if mode == 'lab':
                        prepare_gl(visualizer, frame)
                    else:
                        prepare_kit(visualizer, backend, frame)
            if frame is not None:
                if mode == 'lab':
                    visualizer._viewer.end_frame()
                else:
                    draw_kit(visualizer)
                frames += 1
            if args.save_frame and frame is not None and frames == 30:
                if mode == 'lab':
                    from PIL import Image
                    Image.fromarray(visualizer.render_rgb_array()).save(args.save_frame)
                else:
                    import omni.kit.viewport.utility as viewport
                    viewport.capture_viewport_to_file(viewport.get_active_viewport(), str(args.save_frame))
            if session.worker.done:
                break
            pacer.wait()
        elapsed = time.perf_counter() - first
        return dict(steps=session.worker.steps, frames=frames, render_fps=frames / max(elapsed, 1e-6),
                    viewer=mode, threaded=True, finite=True, **session.metrics(),
                    one_way=session.frame.status.get('one_way', requested_one_way))
    finally:
        try:
            session.close()
        finally:
            if controls is not None:
                controls.close()
            if mode == 'kit':
                view.close()
