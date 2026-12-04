# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""USD Preview Surface materials using the case's existing base tissue maps."""
from pathlib import Path

from i4h_physics.config import require_asset
from pxr import Gf, Sdf, UsdShade


def bind_material(stage, mesh, path, color, visual=None):
    visual = visual or {}
    maps = {}
    if 'set' in visual:
        root = Path(visual['set'])
        maps = {kind: root / f'{prefix}-base.png'
                for kind, prefix in [('diffuse', 'diffuse'), ('normal', 'normal'), ('specular', 'spec')]}
    maps.update({key: visual[key] for key in ('diffuse', 'normal', 'specular') if key in visual})
    material = UsdShade.Material.Define(stage, path + '/Material')
    shader = UsdShade.Shader.Define(stage, path + '/Material/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.35 if maps else .4)
    if maps:
        reader = UsdShade.Shader.Define(stage, path + '/Material/UV')
        reader.CreateIdAttr('UsdPrimvarReader_float2')
        reader.CreateInput('varname', Sdf.ValueTypeNames.String).Set('st')
        reader.CreateOutput('result', Sdf.ValueTypeNames.Float2)
        for kind, asset in maps.items():
            texture = UsdShade.Shader.Define(stage, path + '/Material/' + kind)
            texture.CreateIdAttr('UsdUVTexture')
            texture.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(
                Sdf.AssetPath(str(require_asset(asset).resolve())))
            texture.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set(
                'sRGB' if kind == 'diffuse' else 'raw')
            texture.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
            texture.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
            texture.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
            texture.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
            if kind == 'normal':
                texture.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2., 2., 2., 1.))
                texture.CreateInput('bias', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1., -1., -1., 0.))
                target, dtype = 'normal', Sdf.ValueTypeNames.Normal3f
            elif kind == 'specular':
                shader.CreateInput('useSpecularWorkflow', Sdf.ValueTypeNames.Int).Set(1)
                target, dtype = 'specularColor', Sdf.ValueTypeNames.Color3f
            else:
                target, dtype = 'diffuseColor', Sdf.ValueTypeNames.Color3f
            shader.CreateInput(target, dtype).ConnectToSource(texture.ConnectableAPI(), 'rgb')
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
