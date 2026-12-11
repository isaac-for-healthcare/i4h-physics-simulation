# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Example-local GPU geometry publication to Isaac Sim's Fabric mesh buffers.

USD authors materials and fixed buffer capacities once. Warp writes world-space
points, normals and UVs into Fabric on the GPU; solver storage remains private.
Shared surface vertices retain smooth shading; live face indices also stay on
the GPU. The static cavity uses the same geometry as organ contact.
"""
import numpy as np
import usdrt
import warp as wp
from i4h_host.appearance import appearance
from i4h_physics.scene import ACTIVE
from i4h_physics.systems.mechanics.surface import Surface
from pxr import Gf, Sdf, Tf, UsdGeom, UsdLux, UsdUtils, Vt

from .geometry import FLUID_FACES, tool_points
from .kit_materials import bind_material


@wp.kernel
def accumulate_normals(points: wp.array(dtype=wp.vec3), tris: wp.array(dtype=wp.vec3i),
                       start: int, offset: int, normals: wp.array(dtype=wp.vec3)):
    t = tris[start + wp.tid()] - wp.vec3i(offset)
    n = wp.cross(points[t[1]] - points[t[0]], points[t[2]] - points[t[0]])
    for k in range(3):
        wp.atomic_add(normals, t[k], n)


@wp.kernel
def publish_vertices(points: wp.array(dtype=wp.vec3), normals: wp.array(dtype=wp.vec3),
                     uvs: wp.array(dtype=wp.vec2), pose: wp.transform, row: int,
                     output: wp.fabricarrayarray(dtype=wp.vec3),
                     out_normals: wp.fabricarrayarray(dtype=wp.vec3),
                     out_uvs: wp.fabricarrayarray(dtype=wp.vec2)):
    i = wp.tid()
    output[row, i] = wp.transform_point(pose, points[i])
    out_normals[row, i] = wp.transform_vector(pose, wp.normalize(normals[i]))
    out_uvs[row, i] = uvs[i]


@wp.kernel
def publish_indices(tris: wp.array(dtype=wp.vec3i), start: int, offset: int,
                    row: int, output: wp.fabricarrayarray(dtype=wp.int32)):
    i = wp.tid()
    t = tris[start + i // 3]
    output[row, i] = t[i % 3] - offset


@wp.kernel
def publish_fluid(points: wp.array(dtype=wp.vec3), flags: wp.array(dtype=wp.int32),
                  previous: wp.array(dtype=wp.int32), radius: float, pose: wp.transform,
                  row: int, output: wp.fabricarrayarray(dtype=wp.vec3),
                  normals: wp.fabricarrayarray(dtype=wp.vec3)):
    i = wp.tid()
    alive = flags[i] & ACTIVE
    if alive != 0 or previous[i] != 0:
        for corner in range(6):
            axis = wp.vec3(0.)
            axis[corner // 2] = wp.float32(1 - 2 * (corner % 2))
            delta = wp.vec3(0.)
            if alive != 0:
                delta = axis * radius
            output[row, 6 * i + corner] = wp.transform_point(pose, points[i] + delta)
            normals[row, 6 * i + corner] = wp.transform_vector(pose, axis)
    previous[i] = alive


class KitGeometry:
    """Display environment zero, borrowing GPU solver arrays only for reading."""

    def __init__(self, env):
        self.env, self.scene, self.control = env, env.i4h.scene, env.control
        self.focus = env.focus()[0].detach().cpu().numpy()
        self.device = self.scene.device
        self.visualizer = next(v for v in env.sim.visualizers if v.cfg.visualizer_type == 'kit')
        self.usd_stage = env.sim.stage
        self.root = '/World/envs/env_0/I4hThreePSMVisuals'
        UsdGeom.Xform.Define(self.usd_stage, self.root).SetResetXformStack(True)
        dome = UsdLux.DomeLight.Define(self.usd_stage, self.root + '/Lighting/Dome')
        dome.CreateIntensityAttr(700.)
        key = UsdLux.DistantLight.Define(self.usd_stage, self.root + '/Lighting/Key')
        key.CreateIntensityAttr(1500.)
        key.CreateAngleAttr(20.)
        UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(315., 0., 45.))
        origin = env.scene.env_origins[0].detach().cpu().numpy()
        position, quaternion = env.cfg.component_pose
        self.pose = wp.transform(tuple(np.asarray(position) + origin), quaternion)
        # Conservative display bounds for this bounded surgical fixture. No CPU
        # min/max readback is needed as tools, tissue and fluid move inside it.
        self.bounds = np.stack((origin - 2., origin + 2.)).astype(np.float32)
        self.paths, self.parts, self.pieces, self.fluids = [], [], [], []
        self.statics = []
        for static in self.scene.static_meshes:
            look = appearance(static)
            mesh = self.mesh('static/' + static.name, len(static.points),
                             static.indices.reshape(-1), look.get('color', (.6, .6, .6)),
                             visual=look, double_sided=False)
            points = wp.array(static.points, dtype=wp.vec3, device=self.device)
            normals = wp.array(static.normals, dtype=wp.vec3, device=self.device)
            uvs = wp.array(static.uvs if static.uvs is not None else
                           np.zeros((len(static.points), 2), np.float32),
                           dtype=wp.vec2, device=self.device)
            self.statics.append((mesh, points, normals, uvs))
        surfaces = {id(s.body): s for s in env.i4h.systems if isinstance(s, Surface)}
        colors = {'liver': (.45, .08, .07), 'fat': (.95, .72, .36), 'gallbladder': (.18, .42, .16)}
        for body in self.scene.bodies:
            if body.tet is None:
                continue
            surface = surfaces[id(body)]
            for name, part in body.parts.items():
                if part.tri_count == 0:
                    continue
                points = self.scene.part_view(self.scene.q, body, name)[0]
                variant = int(body.variant_of_env[0])
                indices = body.tet.tris[variant, part.tri_start:part.tri_start + part.tri_count]
                mesh = self.mesh('tissue/' + body.name + '/' + name, len(points),
                                 (indices - part.particle_start).reshape(-1),
                                 appearance(part).get('color', colors.get(name, (.6, .6, .6))),
                                 visual=appearance(part))
                normals = wp.zeros_like(points)
                uvs = wp.array(body.tet.uvs[variant, part.particle_start:part.particle_start + part.particle_count],
                               dtype=wp.vec2, device=self.device)
                self.parts.append((mesh, part, points, surface, normals, uvs))
        for k, instrument in enumerate(self.scene.instruments.values()):
            for piece in instrument.pieces:
                indices = np.asarray(piece.indices, np.int32).reshape(-1, 3)
                mesh = self.mesh(f'tools/arm{k}/' + piece.name, len(piece.points),
                                 indices.reshape(-1), piece.color)
                local = wp.array(piece.points, dtype=wp.vec3, device=self.device)
                self.pieces.append((mesh, k, piece, local, wp.empty_like(local),
                                    wp.array(indices, dtype=wp.vec3i, device=self.device),
                                    wp.zeros_like(local),
                                    wp.zeros(len(local), dtype=wp.vec2, device=self.device)))
        for body in self.scene.pools:
            if body.fluid is None or body.count == 0:
                continue
            look = appearance(body.fluid)
            indices = (FLUID_FACES[None] + np.arange(body.count, dtype=np.int32)[:, None, None] * 6).reshape(-1)
            mesh = self.mesh('fluid/' + body.name, 6 * body.count, indices,
                             look.get('color', (.32, .015, .02)))
            self.fluids.append((mesh, body, float(look.get('render_radius', body.fluid.rest_distance)),
                                wp.zeros(body.count, dtype=wp.int32, device=self.device)))
        self.stage = usdrt.Usd.Stage.Attach(UsdUtils.StageCache.Get().GetId(self.usd_stage).ToLongInt())
        self.stage.SynchronizeToFabric()
        self.tag = 'i4h:threePsmMeshIndex'
        for index, path in enumerate(self.paths):
            prim = self.stage.GetPrimAtPath(path)
            usdrt.Rt.Xformable(prim).SetWorldXformFromUsd()
            usdrt.Rt.Boundable(prim).SetWorldExtentFromUsd()
            prim.CreateAttribute(self.tag, usdrt.Sdf.ValueTypeNames.Int, custom=True).Set(index)
        # Use Fabric's reported type: role handling differs between normals and UVs.
        first = self.stage.GetPrimAtPath(self.paths[0])
        uv_type = first.GetAttribute('primvars:st').GetTypeName()
        normal_type = first.GetAttribute('primvars:normals').GetTypeName()
        attrs = [(usdrt.Sdf.ValueTypeNames.Point3fArray, 'points', usdrt.Usd.Access.Read),
                 (normal_type, 'primvars:normals', usdrt.Usd.Access.Read),
                 (uv_type, 'primvars:st', usdrt.Usd.Access.Read),
                 (usdrt.Sdf.ValueTypeNames.IntArray, 'faceVertexIndices', usdrt.Usd.Access.Read),
                 (usdrt.Sdf.ValueTypeNames.Int, self.tag, usdrt.Usd.Access.Read)]
        self.selection = self.stage.SelectPrims(require_attrs=attrs, device=str(self.device))
        self.writes = self.stage.SelectPrims(require_attrs=[
            (*attrs[0][:2], usdrt.Usd.Access.ReadWrite),
            (*attrs[1][:2], usdrt.Usd.Access.ReadWrite),
            (*attrs[2][:2], usdrt.Usd.Access.ReadWrite),
            (*attrs[3][:2], usdrt.Usd.Access.ReadWrite), attrs[4]], device=str(self.device))
        self.output = self.normals = self.uvs = self.indices = None
        self.selected = 0
        self.action = np.zeros((3, 8), np.float32)
        self.grip = np.zeros(3, np.float32)
        self.reset = False
        self.one_way = env.one_way
        self.camera_offset, self.camera_pending = (.9, -1.2, .7), True

    def mesh(self, name, count, indices, color, *, visual=None, double_sided=True):
        path = self.root + '/' + '/'.join(Tf.MakeValidIdentifier(p) for p in name.split('/'))
        mesh = UsdGeom.Mesh.Define(self.usd_stage, path)
        mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreateDoubleSidedAttr(double_sided)
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * (len(indices) // 3)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices))
        seed = Vt.Vec3fArray.FromNumpy(np.zeros((count, 3), np.float32))
        mesh.CreatePointsAttr(seed)
        # Keep shared vertices and explicitly interpolate their smooth normals.
        normal_seed = np.zeros((count, 3), np.float32)
        normal_seed[:, 2] = 1.
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            'normals', Sdf.ValueTypeNames.Normal3fArray, 'vertex').Set(
                Vt.Vec3fArray.FromNumpy(normal_seed))
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, 'vertex').Set(
            Vt.Vec2fArray.FromNumpy(np.zeros((count, 2), np.float32)))
        mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(self.bounds))
        bind_material(self.usd_stage, mesh, path, color, visual)
        self.paths.append(path)
        return len(self.paths) - 1

    def faces(self, mesh, points, normals, uvs, tris, start, offset, count, pose):
        normals.zero_()
        wp.launch(accumulate_normals, count, [points, tris, start, offset, normals], device=self.device)
        wp.launch(publish_vertices, len(points),
                  [points, normals, uvs, pose, self.rows[mesh],
                   self.output, self.normals, self.uvs],
                  device=self.device)
        wp.launch(publish_indices, 3 * count,
                  [tris, start, offset, self.rows[mesh], self.indices], device=self.device)

    def publish(self, frame=None):
        changed = self.selection.PrepareForReuse()
        self.writes.PrepareForReuse()
        if self.output is None or changed:
            # Only binding IDs cross to CPU at setup/rebinding; geometry stays GPU resident.
            ids = wp.fabricarray(self.selection, self.tag).numpy()
            self.rows = {int(index): row for row, index in enumerate(ids)}
            if len(self.rows) != len(self.paths):
                raise RuntimeError(
                    f'Incomplete three-PSM Fabric mesh binding: {len(self.rows)}/{len(self.paths)}')
            self.output = wp.fabricarrayarray(data=self.writes, attrib='points', dtype=wp.vec3)
            self.normals = wp.fabricarrayarray(data=self.writes, attrib='primvars:normals', dtype=wp.vec3)
            self.uvs = wp.fabricarrayarray(data=self.writes, attrib='primvars:st', dtype=wp.vec2)
            self.indices = wp.fabricarrayarray(data=self.writes, attrib='faceVertexIndices', dtype=wp.int32)
            # Fixed cavity buffers need publication only at binding/rebinding.
            for mesh, points, normals, uvs in self.statics:
                wp.launch(publish_vertices, len(points),
                          [points, normals, uvs, self.pose, self.rows[mesh],
                           self.output, self.normals, self.uvs], device=self.device)
        for mesh, part, points, surface, normals, uvs in self.parts:
            if frame is not None:
                name = next(name for name, item in surface.body.parts.items() if item is part)
                points = self.scene.part_view(frame.q, surface.body, name)[0]
            self.faces(mesh, points, normals, uvs, (surface.tris if frame is None else frame.tris[surface])[0], part.tri_start,
                       part.particle_start, part.tri_count, self.pose)
        c = self.control if frame is None else frame.control
        for mesh, k, piece, local, points, tris, normals, uvs in self.pieces:
            wp.launch(tool_points, len(local),
                      [local, wp.mat44(*np.asarray(piece.bind, np.float32).reshape(16)), int(piece.role),
                       float(piece.jaw_sign), k, c.root, c.shaft_q, c.wrist_q, c.jaw_q, c.jaw_angle,
                       c.wrist_pivot, c.jaw_anchor, self.pose, points], device=self.device)
            self.faces(mesh, points, normals, uvs, tris, 0, 0, len(tris), wp.transform_identity())
        for mesh, body, radius, previous in self.fluids:
            wp.launch(publish_fluid, body.count,
                      [self.scene.view(self.scene.pool.q if frame is None else frame.pool_q, body)[0],
                       self.scene.view(self.scene.pool.flags if frame is None else frame.pool_flags, body)[0],
                       previous, radius, self.pose, self.rows[mesh], self.output, self.normals], device=self.device)
        if self.camera_pending:
            target = self.focus
            self.visualizer.set_camera_view(tuple(target + self.camera_offset), tuple(target))
            self.camera_pending = False

    def close(self):
        self.output = self.normals = self.uvs = self.indices = self.selection = self.writes = self.stage = None
