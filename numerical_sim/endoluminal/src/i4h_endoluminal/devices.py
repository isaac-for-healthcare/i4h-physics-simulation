# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed endoluminal device definitions and runtime handles.

Authoring values use SI units. Definitions compile into the existing physics
composition; runtime state, reset, continuation and capture keep one owner.
"""

import copy
import math
from dataclasses import dataclass, field

import numpy as np
from i4h_physics.loaders.rod import material_frames
from i4h_physics.quat import axis_angle_quat, quat_mul
from i4h_physics.rod_material import CircularSection, RodStiffness


@dataclass(frozen=True)
class CurvedTip:
    """Passive circular distal rest shape: angle [rad], radius [m], bend direction.

    ``plane`` is a world vector pointing toward the centre of curvature at the
    start of the bend, perpendicular to the shaft. Zero active steering retains
    this material rest shape; it is not an actuator target.
    """

    angle: float
    radius: float
    plane: tuple[float, float, float] = (0.0, 1.0, 0.0)

    def __post_init__(self):
        if not math.isfinite(self.angle) or not 0 < self.angle < math.pi:
            raise ValueError("passive tip angle must be in (0, pi) radians")
        if not math.isfinite(self.radius) or self.radius <= 0:
            raise ValueError("passive tip radius must be positive [m]")
        vector = np.asarray(self.plane, dtype=float)
        if vector.shape != (3,) or not np.isfinite(vector).all() or np.linalg.norm(vector) < 1e-12:
            raise ValueError("tip plane must be a finite nonzero 3-vector")


@dataclass(frozen=True)
class DeviceDefinition:
    name: str
    length: float
    nodes: int
    section: CircularSection
    stiffness: RodStiffness
    density: float = 1000.0  # kg/m³
    start: tuple[float, float, float] = (0.0, 0.0, 0.0)
    direction: tuple[float, float, float] = (1.0, 0.0, 0.0)
    passive_tip: CurvedTip | None = None
    track_length: float = 0.0
    insertion_rate: float = 0.01  # m/s at command 1
    rotation_rate: float = 1.0  # rad/s at command 1

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name or not self.name.isidentifier():
            raise ValueError("device name must be an identifier")
        if not isinstance(self.section, CircularSection) or not isinstance(self.stiffness, RodStiffness):
            raise TypeError("device requires a CircularSection and SI RodStiffness")
        if self.passive_tip is not None and not isinstance(self.passive_tip, CurvedTip):
            raise TypeError("passive_tip must be a CurvedTip")
        if isinstance(self.nodes, bool) or not isinstance(self.nodes, int) or self.nodes < 3:
            raise ValueError("device requires at least three nodes")
        if not all(math.isfinite(x) and x > 0 for x in (self.length, self.density)):
            raise ValueError("device length and density must be finite and positive")
        if not all(math.isfinite(x) and x >= 0 for x in
                   (self.track_length, self.insertion_rate, self.rotation_rate)):
            raise ValueError("track length and command rates must be finite and nonnegative")
        start, direction = np.asarray(self.start), np.asarray(self.direction)
        if start.shape != (3,) or not np.isfinite(start).all():
            raise ValueError("device start must be a finite 3-vector")
        if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-12:
            raise ValueError("device direction must be a finite nonzero 3-vector")
        if self.passive_tip is not None:
            if self.passive_tip.angle * self.passive_tip.radius >= self.length:
                raise ValueError("passive tip arc must be shorter than the device")
            normal = np.asarray(self.passive_tip.plane, dtype=float)
            if abs(np.dot(normal, direction) / np.linalg.norm(normal) / np.linalg.norm(direction)) > 1e-6:
                raise ValueError("tip plane direction must be perpendicular to the shaft")

    def rest_geometry(self):
        """Node directors and positions satisfying the direct rod's midpoint constraint.

        Integrate normalized averaged node directors. At the tip, circular samples have
        radius error O(ds²/R²); authoring rejects resolutions above 1%.
        """
        step = self.length / (self.nodes - 1)
        direction = np.asarray(self.direction, dtype=float)
        direction /= np.linalg.norm(direction)
        coordinates = np.arange(self.nodes) * step
        angles = np.zeros(self.nodes)
        axis = np.zeros(3)
        if self.passive_tip is not None:
            tip = self.passive_tip
            angles = np.maximum(0.0, coordinates - (self.length - tip.radius * tip.angle)) / tip.radius
            axis = np.cross(direction, np.asarray(tip.plane) / np.linalg.norm(tip.plane))
            if tip.radius * tip.angle < 3 * step or np.max(np.diff(angles)) > 0.28:
                raise ValueError("passive tip needs finer resolution for <=1% chord error")
        straight = np.asarray(self.start) + coordinates[:, None] * direction
        initial, _ = material_frames(straight)
        frames = np.asarray([quat_mul(axis_angle_quat(axis, angle), initial[0])
                             if angle else initial[0] for angle in angles], dtype=np.float32)
        normal = np.cross(axis, direction)
        tangents = np.cos(angles)[:, None] * direction + np.sin(angles)[:, None] * normal
        positions = np.empty((self.nodes, 3), dtype=np.float64)
        positions[0] = self.start
        average = tangents[:-1] + tangents[1:]
        average /= np.linalg.norm(average, axis=1)[:, None]
        positions[1:] = positions[0] + np.cumsum(step * average, axis=0)
        rest = np.zeros((self.nodes - 1, 3), dtype=np.float32)
        for i in range(len(rest)):
            conjugate = frames[i] * np.array([-1, -1, -1, 1])
            relative = quat_mul(conjugate, frames[i + 1])
            rest[i] = relative[:3] * (1 if relative[3] >= 0 else -1)
        return positions, frames, np.full(self.nodes - 1, step), rest

    def compile(self):
        """Lower to the existing asset, elasticity and controller specifications."""
        positions, frames, lengths, curvature = self.rest_geometry()
        asset = dict(type="rod", start=self.start, direction=self.direction, count=self.nodes,
                     segment_length=self.length / (self.nodes - 1), radius=self.section.outer_radius,
                     mass=self.density * self.section.area * self.length / self.nodes,
                     startup_positions=positions.tolist(), startup_frames=frames.tolist(),
                     rest_lengths=lengths.tolist(), rest_curvature=curvature.tolist())
        rod = dict(type="rod_direct", id=self.name + "_elasticity", body=self.name,
                   stretch_model="director", inertia="physical", inner_radius=self.section.inner_radius,
                   **self.stiffness.solver_settings())
        control = dict(type="catheter_control", id=self.name + "_control", rod=rod["id"],
                       track_length=self.track_length, rates=(self.insertion_rate, self.rotation_rate, 0.0),
                       lower=(-1e9, -1e9, 0.0), upper=(1e9, 1e9, 0.0),
                       guide_tip=True)
        return asset, rod, control


@dataclass(frozen=True)
class Catheter(DeviceDefinition):
    """A steerable catheter with an optional passive curved tip."""

    steering_edges: int = 0
    steering_rate: float = 1.0  # rad/s
    steering_limit: float = 1.5  # rad

    def __post_init__(self):
        super().__post_init__()
        if (isinstance(self.steering_edges, bool) or not isinstance(self.steering_edges, int)
                or not 0 <= self.steering_edges < self.nodes - 1):
            raise ValueError("steering_edges must be in [0, nodes-1)")
        if not all(math.isfinite(x) and x >= 0 for x in (self.steering_rate, self.steering_limit)):
            raise ValueError("steering rate and limit must be finite and nonnegative")

    def compile(self):
        asset, rod, control = super().compile()
        control.update(tip_edges=self.steering_edges, tip_mapping="polyline",
                       rates=(self.insertion_rate, self.rotation_rate, self.steering_rate),
                       lower=(-1e9, -1e9, -self.steering_limit), upper=(1e9, 1e9, self.steering_limit))
        return asset, rod, control


@dataclass(frozen=True)
class Guidewire(DeviceDefinition):
    """An independently inserted/rotated guidewire; curvature is passive."""


class DeviceHandle:
    """Views owned by the shared runtime. Reset the assembly, never a single handle."""

    def __init__(self, definition, sim):
        from .bindings import CatheterBinding
        self.definition = definition
        self.binding = CatheterBinding(sim, definition.name)
        self.control = next(s for s in sim.systems if s.id == definition.name + "_control")
        self.q, self.qd = self.binding.q, self.binding.qd
        self.targets = self.binding.targets
        self.stiffness = self.binding.materials

    action_width: int

    def command(self, values):
        """Assign normalized rates outside capture, shape (envs, action_width)."""
        self.binding.owner.check_valid()
        values = np.asarray(values, dtype=np.float32)
        if values.shape != (self.binding.envs, self.action_width) or not np.isfinite(values).all():
            raise ValueError("device command requires finite (envs, action_width) values")
        if np.any(np.abs(values) > 1):
            raise ValueError("device command rates must be in [-1, 1]")
        actions = np.zeros((self.binding.envs, 3), dtype=np.float32)
        actions[:, :self.action_width] = values
        self.binding.commands.assign(actions)


class CatheterHandle(DeviceHandle):
    """Insertion, rotation and active steering over a Catheter definition."""

    action_width = 3


class GuidewireHandle(DeviceHandle):
    """Insertion and rotation over a Guidewire definition; no active steering."""

    action_width = 2


@dataclass(frozen=True)
class DeviceAssembly:
    """Typed device layer over an explicit existing physics composition.

    This class adds devices, elasticity and their independent controls. Contact
    systems remain explicitly ordered by the caller in the composition.
    """

    devices: tuple[Catheter | Guidewire, ...]

    def __post_init__(self):
        object.__setattr__(self, "devices", tuple(self.devices))
        if not self.devices or any(not isinstance(d, (Catheter, Guidewire)) for d in self.devices):
            raise ValueError("assembly requires typed Catheter/Guidewire definitions")
        if len({d.name for d in self.devices}) != len(self.devices):
            raise ValueError("device names must be unique")

    def case(self, base=None):
        cfg = copy.deepcopy(base) if base is not None else dict(
            sim=dict(dt=1/120, substeps=8, iterations=16, gravity=[0, 0, 0]),
            assets={}, systems=[dict(type="particles", damping=0.99)])
        assets, systems = cfg.setdefault("assets", {}), cfg.setdefault("systems", [])
        names = {s.get("id", s["type"]) for s in systems}
        for device in self.devices:
            asset, rod, control = device.compile()
            if device.name in assets or names.intersection((rod["id"], control["id"])):
                raise ValueError("device conflicts with an existing asset/system")
            assets[device.name] = asset
            systems.extend((rod, control))
            names.update((rod["id"], control["id"]))
        return cfg

    def build(self, *, base=None, device="cpu", envs=1):
        from .config import load_case
        return self.bind(load_case(self.case(base), device=device, envs=envs))

    def bind(self, sim):
        """Bind typed handles after a host has constructed the compiled composition."""
        return DeviceRuntime(self, sim)


@dataclass
class DeviceRuntime:
    definition: DeviceAssembly
    sim: object
    devices: dict[str, CatheterHandle | GuidewireHandle] = field(init=False)

    def __post_init__(self):
        self.devices = {d.name: (CatheterHandle if isinstance(d, Catheter) else GuidewireHandle)(d, self.sim)
                        for d in self.definition.devices}

    def __getitem__(self, name):
        return self.devices[name]

    def reset(self, envs=None):
        self.sim.physics.reset(envs)
