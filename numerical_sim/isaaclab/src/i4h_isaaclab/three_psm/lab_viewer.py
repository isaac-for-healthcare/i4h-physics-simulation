# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Publish this example's live geometry to Isaac Lab's Newton GL visualizer.

No standalone viewer imports. Robot drawing, the window and camera belong to Lab;
the example supplies its custom tissue, catalog tool pieces and fluid particles.
"""
import time

import numpy as np
import torch
import warp as wp
from i4h_host.appearance import appearance
from i4h_physics.systems.mechanics.surface import Surface

from .geometry import FLUID_FACES, fluid_points, surface_indices, tool_points, world_points


class LabView:
    def __init__(self, env):
        self.env = env
        self.focus = env.focus()[0].detach().cpu().numpy()
        self.viz = next(
            v for v in env.sim.visualizers if v.cfg.visualizer_type == 'newton_gl')
        self.scene, self.control = env.i4h.scene, env.control
        self.device = self.scene.device
        position, quaternion = env.cfg.component_pose
        origin = env.scene.env_origins[0].detach().cpu().numpy()
        self.pose = wp.transform(tuple(np.asarray(position) + origin), quaternion)
        self.meshes, self.parts, self.pieces, self.fluids = [], [], [], []
        surfaces = {id(s.body): s for s in env.i4h.systems if isinstance(s, Surface)}
        colors = {'liver': (.45, .08, .07), 'fat': (.95, .72, .36), 'gallbladder': (.18, .42, .16)}
        for mesh in self.scene.static_meshes:
            look = appearance(mesh)
            points = wp.array(mesh.points, dtype=wp.vec3, device=self.device)
            output = wp.empty_like(points)
            wp.launch(world_points, len(points), [points, self.pose, output], device=self.device)
            self.meshes.append((mesh.name, output,
                                wp.array(mesh.indices.reshape(-1), dtype=wp.int32, device=self.device),
                                tuple(look.get('color', (.6, .6, .6)))))
        for body in self.scene.bodies:
            if body.tet is None:
                continue
            source = surfaces[id(body)]
            for name, part in body.parts.items():
                points = self.scene.part_view(self.scene.q, body, name)[0]
                self.parts.append((body.name + '/' + name, part, points, source,
                                   wp.empty_like(points), wp.zeros(3 * part.tri_count, dtype=wp.int32, device=self.device),
                                   tuple(appearance(part).get('color', colors.get(name, (.6, .6, .6))))))
        for k, instrument in enumerate(self.scene.instruments.values()):
            for piece in instrument.pieces:
                local = wp.array(piece.points, dtype=wp.vec3, device=self.device)
                self.pieces.append((k, piece, local, wp.empty_like(local),
                                    wp.array(piece.indices.reshape(-1), dtype=wp.int32, device=self.device)))
        for body in self.scene.pools:
            if body.fluid is not None:
                look = appearance(body.fluid)
                indices = (FLUID_FACES[None] + np.arange(body.count, dtype=np.int32)[:, None, None] * 6).reshape(-1)
                self.fluids.append((body, float(look.get('render_radius', body.fluid.rest_distance)),
                                    tuple(look.get('color', (.32, .015, .02))),
                                    wp.empty(6 * body.count, dtype=wp.vec3, device=self.device),
                                    wp.array(indices, dtype=wp.int32, device=self.device)))
        self.selected = 0
        self.grip = np.zeros(3, np.float32)
        self.action = np.zeros((3, 8), np.float32)
        self.reset = False
        self.device_paused = False
        self.has_device = False
        self.one_way = env.one_way
        self.camera_offset = (.9, -1.2, .7)
        self.camera_pending = True
        self.viz.register_ui_callback(self.draw_controls)

    def draw_controls(self, imgui):
        imgui.separator()
        imgui.text('Three PSM: hold a movement button')
        if self.has_device:
            imgui.text('MiniMou controls the selected arm; grip closes jaws / fires hook')
            imgui.text('Hold Left Ctrl: device clutch; release to reanchor')
            _, self.device_paused = imgui.checkbox('Pause device / recenter', self.device_paused)
        self.action[:] = 0
        for k, label in enumerate(('Left grasper', 'Right grasper', 'Hook')):
            if imgui.radio_button(label, self.selected == k):
                self.selected = k
        for axis, label in enumerate(('X', 'Y', 'Z', 'Roll', 'Pitch', 'Yaw')):
            imgui.button('-' + label)
            if imgui.is_item_active():
                self.action[self.selected, axis] = -1
            imgui.same_line()
            imgui.button('+' + label)
            if imgui.is_item_active():
                self.action[self.selected, axis] = 1
        if self.selected < 2:
            if imgui.button('Close grasper'):
                self.grip[self.selected] = 1
            imgui.same_line()
            if imgui.button('Open grasper'):
                self.grip[self.selected] = 0
        else:
            imgui.button('Hold: hook energy')
            if imgui.is_item_active():
                self.action[2, 7] = 1
        _, self.one_way = imgui.checkbox('One-way coupling', self.one_way)
        if imgui.button('Reset anatomy and arms'):
            self.reset = True
        if imgui.button('Arm overview'):
            self.camera_offset, self.camera_pending = (.9, -1.2, .7), True
        imgui.same_line()
        if imgui.button('Anatomy close-up'):
            self.camera_offset, self.camera_pending = (.22, -.30, .13), True

    def device_clutch(self):
        # Newton's "ctrl" key name selects Left Ctrl specifically. Poll outside
        # the UI callback so clutch also works while the sidebar is hidden.
        return self.device_paused or self.viz.is_key_down('ctrl')

    def publish(self, frame=None):
        for name, points, indices, color in self.meshes:
            self.viz.log_mesh('i4h/static/' + name, points, indices, color=color, backface_culling=True)
        for name, part, points, surface, output, indices, color in self.parts:
            if frame is not None:
                body_name, part_name = name.split("/", 1)
                points = self.scene.part_view(frame.q, self.scene.body(body_name), part_name)[0]
            wp.launch(world_points, len(points), [points, self.pose, output], device=self.device)
            wp.launch(surface_indices, part.tri_count,
                      [(surface.tris if frame is None else frame.tris[surface])[0], part.tri_start, part.particle_start, indices], device=self.device)
            self.viz.log_mesh('i4h/tissue/' + name, output, indices, color=color, dynamic=True, backface_culling=False)
        c = self.control if frame is None else frame.control
        for k, piece, local, output, indices in self.pieces:
            wp.launch(tool_points, len(local),
                      [local, wp.mat44(*np.asarray(piece.bind, np.float32).reshape(16)), int(piece.role),
                       float(piece.jaw_sign), k, c.root, c.shaft_q, c.wrist_q, c.jaw_q, c.jaw_angle,
                       c.wrist_pivot, c.jaw_anchor, self.pose, output], device=self.device)
            self.viz.log_mesh(f'i4h/tools/{k}/{piece.name}', output, indices, color=tuple(piece.color),
                              backface_culling=False)
        for body, radius, color, output, indices in self.fluids:
            wp.launch(fluid_points, (body.count, 6),
                      [self.scene.view(self.scene.pool.q if frame is None else frame.pool_q, body)[0],
                       self.scene.view(self.scene.pool.flags if frame is None else frame.pool_flags, body)[0],
                       radius, self.pose, output], device=self.device)
            self.viz.log_mesh('i4h/fluid/' + body.name, output, indices, color=color)
        if self.camera_pending:
            target = self.focus
            self.viz.set_camera_view(tuple(target + self.camera_offset), tuple(target))
            self.camera_pending = False


def view_loop(env, args, *, controller=None):
    if getattr(args, "threaded", True) and env.i4h.scene.device.is_cuda:
        from .threaded import native_loop
        return native_loop(env, args, "lab", controller=controller)
    view = LabView(env)
    view.has_device = controller is not None
    steps = 0
    print('THREE_PSM_LAB_READY: use the Three PSM controls in the Isaac Lab sidebar', flush=True)
    while env.sim.is_running() and (not args.steps or steps < args.steps):
        started = time.perf_counter()
        if view.reset or view.viz.consume_reset_request():
            env.reset()
            if controller is not None:
                controller.reset()
            view.grip[:] = 0
            view.action[:] = 0
            view.reset = False
        if view.one_way != env.one_way:
            env.set_one_way(view.one_way)
        view.publish()
        if view.viz.is_training_paused():
            if controller is not None:
                controller.idle()
            env.sim.render()
        else:
            view.action[:, 6] = view.grip
            values = (view.action.reshape(-1) if controller is None else
                      controller.action(view.selected, clutch=view.device_clutch()))
            action = torch.as_tensor(values.reshape(1, -1), device=env.device).repeat(env.num_envs, 1)
            env.step(action)
            env.assert_finite()
            steps += 1
            if args.save_frame and steps == 1:
                from PIL import Image
                Image.fromarray(view.viz.render_rgb_array()).save(args.save_frame)
        if args.realtime or view.viz.is_training_paused():
            time.sleep(max(0., env.step_dt - (time.perf_counter() - started)))
    return dict(steps=steps, viewer='isaaclab_newton_gl', one_way=env.one_way)
