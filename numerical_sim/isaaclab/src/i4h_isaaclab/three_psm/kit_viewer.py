# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Isaac Sim RTX viewport and controls for the three-PSM example.

Lab supplies robot transforms; the example publishes tissue, tools and fluids
to GPU Fabric meshes between control steps. These meshes have no physics APIs.
"""
import time

import torch

from .kit_geometry import KitGeometry


class KitControls:
    def __init__(self, view):
        import omni.ui as ui

        self.view = view
        self.window = ui.Window('Three PSM', width=340, height=440)
        with self.window.frame:
            with ui.VStack(spacing=6):
                ui.Label('Select an arm; hold a button to move.')
                if view.has_device:
                    ui.Label('MiniMou: pose and grip control the selected arm.')
                    with ui.HStack():
                        self.device_pause = ui.SimpleBoolModel(False)
                        self.device_pause.add_value_changed_fn(lambda m: setattr(view, 'device_paused', m.as_bool))
                        ui.CheckBox(model=self.device_pause, width=24)
                        ui.Label('Pause device / recenter')
                selection = ui.ComboBox(0, 'Left grasper', 'Right grasper', 'Diathermy hook')
                selection.model.add_item_changed_fn(
                    lambda model, item: self.select(model.get_item_value_model().as_int))
                for axis, name in enumerate(('X', 'Y', 'Z', 'Roll', 'Pitch', 'Yaw')):
                    with ui.HStack(spacing=6):
                        for sign, label in ((-1, '-'), (1, '+')):
                            ui.Button(label + name,
                                      mouse_pressed_fn=lambda *_, a=axis, s=sign: self.motion(a, s),
                                      mouse_released_fn=lambda *_, a=axis: self.motion(a, 0))
                with ui.HStack(spacing=6):
                    ui.Button('Close grasper', clicked_fn=lambda: self.grip(1))
                    ui.Button('Open grasper', clicked_fn=lambda: self.grip(0))
                ui.Button('Hold: hook energy', mouse_pressed_fn=lambda *_: self.energy(1),
                          mouse_released_fn=lambda *_: self.energy(0))
                with ui.HStack():
                    model = ui.SimpleBoolModel(view.one_way)
                    model.add_value_changed_fn(lambda m: setattr(view, 'one_way', m.as_bool))
                    ui.CheckBox(model=model, width=24)
                    ui.Label('One-way coupling')
                ui.Button('Stop motion', clicked_fn=self.stop_motion)
                ui.Button('Reset anatomy and arms', clicked_fn=lambda: setattr(view, 'reset', True))
                with ui.HStack(spacing=6):
                    ui.Button('Arm overview', clicked_fn=lambda: self.camera((.9, -1.2, .7)))
                    ui.Button('Anatomy close-up', clicked_fn=lambda: self.camera((.22, -.30, .13)))

    def stop(self):
        self.view.action[:] = 0

    def stop_motion(self):
        self.stop()
        if self.view.has_device:
            self.device_pause.set_value(True)

    def select(self, index):
        self.stop()
        self.view.selected = index

    def motion(self, axis, sign):
        self.view.action[self.view.selected, axis] = sign

    def grip(self, closed):
        if self.view.selected < 2:
            self.view.grip[self.view.selected] = closed

    def energy(self, enabled):
        self.view.action[2, 7] = enabled if self.view.selected == 2 else 0

    def camera(self, offset):
        self.view.camera_offset, self.view.camera_pending = offset, True

    def close(self):
        self.stop()
        self.window.destroy()


def view_loop(env, args, *, controller=None):
    if getattr(args, "threaded", True) and env.i4h.scene.device.is_cuda:
        from .threaded import native_loop
        return native_loop(env, args, "kit", controller=controller)
    view = KitGeometry(env)
    view.has_device = controller is not None
    view.device_paused = False
    controls = None
    visualizer = view.visualizer
    steps = 0
    try:
        controls = KitControls(view)
        print('THREE_PSM_KIT_READY: Isaac Sim RTX viewport; use the Three PSM window', flush=True)
        while env.sim.is_running() and (not args.steps or steps < args.steps):
            started = time.perf_counter()
            if view.reset or visualizer.consume_reset_request():
                env.reset()
                if controller is not None:
                    controller.reset()
                view.grip[:] = 0
                controls.stop()
                view.reset = False
            if view.one_way != env.one_way:
                env.set_one_way(view.one_way)
            view.publish()
            if visualizer.is_training_paused():
                if controller is not None:
                    controller.idle()
                controls.stop()
                env.sim.render()
            else:
                view.action[:, 6] = view.grip
                values = (view.action.reshape(-1) if controller is None else
                          controller.action(view.selected, clutch=view.device_paused))
                env.step(torch.as_tensor(values.reshape(1, -1), device=env.device).repeat(env.num_envs, 1))
                env.assert_finite()
                steps += 1
                # Let RTX ingest Fabric geometry/materials before capturing.
                if args.save_frame and steps == min(30, args.steps or 30):
                    import omni.kit.viewport.utility as viewport
                    viewport.capture_viewport_to_file(viewport.get_active_viewport(), str(args.save_frame))
            if args.realtime or visualizer.is_training_paused():
                time.sleep(max(0., env.step_dt - (time.perf_counter() - started)))
        return dict(steps=steps, viewer='isaacsim_kit_rtx', one_way=env.one_way)
    finally:
        if controls is not None:
            controls.close()
        view.close()
