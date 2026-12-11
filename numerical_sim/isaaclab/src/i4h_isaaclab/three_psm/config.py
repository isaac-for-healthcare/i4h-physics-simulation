# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compose native anatomy/solver YAML with the existing dVRK instrument catalog."""
import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml

NAMES = ("left", "right", "hook")
TRANSLATION_SPEED = .1  # m/s for three-PSM manual control
# The published PSM tip frame is 9.3 mm beyond its jaw hinge, along local -Z.
MOUNT_OFFSET = (0., 0., .0093)
DEFAULTS = dict(base_case="chole_tet_med_1x", tools=dict(left="420049", right="420049", hook="420183"),
                tissue=None, centrelines_at_root=False, connector_parts={},
                materials={}, solver={}, attachment_stiffness=None, fluids=True, cavity_contact=True)
# All three approaches enter from the surgical camera side (world -Y).
AXES = np.asarray([[-.75, -.4, .53], [.75, -.4, .53], [0., -.7, .714]], np.float32)
AXES /= np.linalg.norm(AXES, axis=1, keepdims=True)


def settings(path=None):
    result = deepcopy(DEFAULTS)
    if path:
        authored = yaml.safe_load(Path(path).read_text())
        if not isinstance(authored, dict) or set(authored) - set(DEFAULTS):
            raise ValueError(f"scene settings must contain only {sorted(DEFAULTS)}")
        result.update(authored)
    if set(result['tools']) != set(NAMES):
        raise ValueError(f"tools must name exactly {NAMES}")
    for name in ('fluids', 'cavity_contact'):
        if not isinstance(result[name], bool):
            raise ValueError(f'{name} must be true or false')
    return result


def make_case(options=None, *, catalog=None):
    from i4h_host.composition import read_case

    options = deepcopy(options or DEFAULTS)
    data = os.environ.get('I4H_DATA')
    if catalog is None and not data:
        raise ValueError('Set I4H_DATA or provide an explicit dVRK instrument catalog')
    catalog = Path(catalog) if catalog else Path(data) / 'instruments/dvrk/instruments.yaml'
    definitions = yaml.safe_load(catalog.read_text())['instruments']
    case = deepcopy(read_case(options['base_case']))
    body = case['assets']['tissue']
    for part, values in options.get('materials', {}).items():
        if part not in body['parts'] or set(values) - {'spring', 'volume'}:
            raise ValueError('materials accepts existing parts with spring/volume coefficients')
        body['parts'][part].update(values)
    solver = options.get('solver', {})
    if set(solver) - {'substeps', 'iterations'}:
        raise ValueError('solver accepts substeps and iterations')
    case['sim'].update(solver)
    if options.get('tissue'):
        body['path'] = str(Path(options['tissue']).expanduser().resolve())
    if options.get('centrelines_at_root'):
        for line in body['centrelines']:
            line['path'] = Path(line['path']).name
    overrides = options.get('connector_parts', {})
    known = {c['path'] for c in body['connectors']}
    if set(overrides) - known:
        raise ValueError(f'Unknown connector files: {set(overrides) - known}')
    for connector in body['connectors']:
        if connector['path'] in overrides:
            particle, triangle = overrides[connector['path']]
            if particle not in body['parts'] or triangle not in body['parts']:
                raise ValueError('Connector parts must name existing tissue parts')
            connector.update(particle_part=particle, triangle_part=triangle)
    # The simplified energy hook uses native local tet cutting plus heat damage.
    body['parts']['gallbladder']['heat'] = True
    body['parts']['gallbladder']['deletable'] = True
    case['assets'] = {k: v for k, v in case['assets'].items() if k in ('tissue', 'cavity', 'blood')}
    case['assets']['bile'] = deepcopy(case['assets']['blood'])
    case['assets']['bile']['visual']['color'] = [.46, .36, .015]
    tools = {}
    for name in NAMES:
        tool = deepcopy(definitions[str(options['tools'][name])])
        expected = 'hook' if name == 'hook' else 'grasper'
        if tool['kind'] != expected:
            raise ValueError(f'{name} requires a {expected} instrument')
        tool['mesh'] = str((catalog.parent / tool['mesh']).resolve())
        tool['scale'] /= 7
        for key in ('radius', 'distance'):
            tool['jaw_spheres'][key] /= 7
        if 'offset' in tool['jaw_spheres']:
            tool['jaw_spheres']['offset'] = [x / 7 for x in tool['jaw_spheres']['offset']]
        # The base case owns the authored proxy geometry for matching meshes.
        # Keep catalog defaults for other selectable tools, whose geometry is
        # not authored in this case.
        reference = next((source for source in case['instruments'].values()
                          if source['kind'] == expected
                          and Path(source.get('mesh', '')).resolve() == Path(tool['mesh'])), None)
        if reference is not None:
            for key in ('scale', 'prims', 'jaw_spheres', 'shaft_spheres', 'trocar', 'wrist_end', 'grasp'):
                tool.pop(key, None)
                if key in reference:
                    tool[key] = deepcopy(reference[key])
        # Retaining the source trocar allocates wrist/shaft contact chains.
        # Mounted InstrumentControl ignores its constraint. PsmContactFrames
        # places proximal chains from the shaft/wrist links after jaw skinning.
        # The robot supplies the shaft and wrist. Replace its original jaws with
        # the catalog's distal pieces, rendered by the same skinning as contact.
        roles = ('hook',) if name == 'hook' else ('jaw_left', 'jaw_right')
        tool['prims'] = {role: tool['prims'][role] for role in roles}
        tool['initial'] = dict(position=[0., 0., -100.])
        tools[name] = tool
    case['instruments'] = tools
    # This manipulation example supports intentional energy cuts, not stretch tears.
    excluded = {'cutting', 'clipping', 'bleeding', 'emitter', 'suction', 'stretch_breaking'}
    case['systems'] = [s for s in case['systems'] if s['type'] not in excluded and s.get('id') != 'irrigation_cavity']
    if options.get('attachment_stiffness') is not None:
        next(s for s in case['systems'] if s['type'] == 'attachments')['stiffness'] = options['attachment_stiffness']
    cavity = next((s for s in case['systems'] if s.get('id') == 'blood_cavity'), None)
    if cavity:
        case['systems'].insert(-1, {**cavity, 'id': 'bile_cavity', 'body': 'bile'})
    thermal = next(s for s in case['systems'] if s['type'] == 'thermal')
    case['systems'].insert(case['systems'].index(thermal),
        dict(type='cutting', id='hook_cut', surface='surface', instruments='instrument_control',
             instrument='hook', trigger='fire', margin=.000285714))
    # The native cut geometry and cut signal are shared with leak detection.
    for pool, line in [('blood', 'cystic_artery'), ('bile', 'cystic_duct')]:
        spec = dict(type='bleeding', id=pool + '_leaks', fluid='fluid', body=pool,
                    centreline='centreline', instruments='instrument_control', instrument='hook', cutting='hook_cut',
                    line=line, margin=.000571429, spawn_radius=.00142857)
        case['systems'].insert(-1, spec)
    case['render']['tip']['instrument'] = 'left'
    # Opaque blood/bile at metre scale; the general viewer defaults are watery.
    case['render']['fluid'] = dict(thickness_scale=1., absorption_strength=300.,
                                   reflection_strength=.1, refraction_strength=.1)
    if not options.get('fluids', True):
        pools = {name for name, asset in case['assets'].items() if asset.get('type') == 'fluid'}
        case['assets'] = {name: asset for name, asset in case['assets'].items() if name not in pools}
        fluid_systems = {'fluid', 'fluid_contact', 'bleeding', 'emitter', 'suction'}
        case['systems'] = [system for system in case['systems']
                           if system['type'] not in fluid_systems and system.get('body') not in pools]
        case['render'].pop('fluid', None)
    if not options.get('cavity_contact', True):
        for system in case['systems']:
            if system['type'] == 'static_contact' and system.get('mesh') == 'cavity':
                system['enabled'] = False
    case.pop('inputs', None)
    case.pop('haptics', None)
    return case


def spawn_psm(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Keep the published articulation; remove only its superseded jaw meshes."""
    import re

    from isaaclab.sim.spawners.from_files import spawn_from_usd
    from pxr import UsdGeom

    root = spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    pattern = re.compile(prim_path + r'/psm_tool_gripper[12]_link/.*')
    meshes = [prim for prim in root.GetStage().Traverse()
              if prim.IsA(UsdGeom.Mesh) and pattern.fullmatch(str(prim.GetPath()))]
    for prim in meshes:
        prim.SetActive(False)
    return root


def configuration(options=None, *, catalog=None, usd=None, envs=1, graph=True, device='cuda:0'):
    import torch
    from i4h_host.composition import load_scene, maps
    from i4h_isaaclab.component import I4hComponent, I4hComponentCfg
    from i4h_isaaclab.coupled_poke.psm import TCP_BODY, robot_configuration
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    from .contact_frames import PsmContactFrames
    from .env import ThreePSMCfg

    case = make_case(options, catalog=catalog)
    rest = load_scene(case, device='cpu', envs=1)
    body = rest.body('tissue')
    focus = body.centrelines.rest[0].mean(0)
    rotation = np.asarray([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
    shift = np.asarray([0., 0., .25]) - rotation @ focus
    pose = (tuple(shift), (2**-.5, 0., 0., 2**-.5))
    control_index = next(i for i, spec in enumerate(case['systems']) if spec['type'] == 'instrument_control')
    case['systems'].insert(control_index + 1,
                           dict(type='psm_contact_frames', instruments='instrument_control'))
    _, loaders, systems = maps(case)
    systems['psm_contact_frames'] = PsmContactFrames
    cfg = ThreePSMCfg()
    cfg.scene.num_envs = envs
    cfg.sim.device = device
    cfg.sim.physics = NewtonCfg(solver_cfg=MJWarpSolverCfg(integrator='implicitfast'), load_visual_shapes=True,
                               num_substeps=5, use_cuda_graph=graph)
    quaternions = []
    for name, axis in zip(NAMES, AXES):
        q = np.r_[np.cross([0., 0., 1.], axis), 1. + axis[2]]
        q /= np.linalg.norm(q)
        quaternions.append(q)
        robot = robot_configuration(usd)
        robot.prim_path = '{ENV_REGEX_NS}/PSM_' + name
        robot.spawn.func = spawn_psm
        robot.init_state.joint_pos['psm_main_insertion_joint'] = .07
        robot.init_state.pos = tuple(np.asarray([0., 0., .25]) + axis * .20)
        robot.init_state.rot = tuple(q)
        setattr(cfg.scene, name, robot)
    component = I4hComponent(I4hComponentCfg.from_case(
        case, pose=pose, coupling_mode='two_way', loaders=loaders, systems_registry=systems,
        mounts={name: dict(body='PSM_' + name + '/' + TCP_BODY,
                          offset=(MOUNT_OFFSET, (0., 0., 0., 1.))) for name in NAMES}))
    case['sim']['gravity'] = cfg.sim.gravity
    component.cfg.sim['gravity'] = cfg.sim.gravity
    component.configure(cfg.sim, gravity_from_case=False)
    # Only small immutable configuration values cross into the host runtime.
    cfg.tool_orientations = torch.tensor(np.asarray(quaternions), dtype=torch.float32).tolist()
    cfg.component_pose = pose
    return cfg, case
