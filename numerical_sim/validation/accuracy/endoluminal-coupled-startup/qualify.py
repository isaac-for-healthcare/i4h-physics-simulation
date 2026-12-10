# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed startup gate for the experimental elasticity/contact schedule.

This prototype is deliberately outside the runtime registry. It repeats rod
elasticity as well as sliding/vessel projection, retains XPBD multipliers, and
never advances time/commands inside a coupled pass. No shipping defaults change.
"""

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import warp as wp
from geometry_oracles import VesselResidual, clearance, edge_strain
from i4h_endoluminal.loaders import LOADERS
from i4h_endoluminal.systems import SYSTEMS
from i4h_endoluminal.systems.rods.catheter_control import CatheterControl
from i4h_endoluminal.systems.rods.guidewire_containment import GuidewireContainment
from i4h_host.composition import load_case, read_case
from i4h_physics.systems.base import System
from i4h_physics.systems.contact.graph_containment import GraphContainment
from i4h_physics.systems.contact.rod_containment import RodContainment
from i4h_physics.systems.rods.rod_direct import RodDirect


@dataclass(eq=False)
class CoupledContactProbe(System):
    catheter_rod: object
    wire_rod: object
    catheter_control: object
    wire_control: object
    sliding: object
    catheter_contact: object
    wire_contact: object
    passes: int

    refs = ("catheter_rod", "wire_rod", "catheter_control", "wire_control", "sliding", "catheter_contact", "wire_contact")
    structural = System.structural + refs + ("passes",)

    def __post_init__(self):
        if isinstance(self.passes, bool) or self.passes not in (4, 8, 16, 32, 64):
            raise ValueError("coupled probe requires an explicit budget in {4,8,16,32,64}")
        if not all(isinstance(s, RodDirect) for s in (self.catheter_rod, self.wire_rod)):
            raise TypeError("coupled probe requires two direct rods")
        if not all(isinstance(s, CatheterControl) for s in (self.catheter_control, self.wire_control)):
            raise TypeError("coupled probe requires independent rod controls")
        if not isinstance(self.sliding, GuidewireContainment):
            raise TypeError("coupled probe requires guidewire containment")
        contacts = self.catheter_contact, self.wire_contact
        if not all(isinstance(s, (RodContainment, GraphContainment)) for s in contacts):
            raise TypeError("coupled probe requires vessel containment")
        members = [getattr(self, name) for name in self.refs]
        if any(s.scene is not self.scene or not s.enabled for s in members):
            raise ValueError("coupled members must be enabled in the same scene")
        if (self.catheter_control.rod is not self.catheter_rod or self.wire_control.rod is not self.wire_rod
                or self.catheter_contact.body is not self.sliding.catheter
                or self.wire_contact.body is not self.sliding.body
                or self.catheter_rod.body is not self.sliding.catheter
                or self.wire_rod.body is not self.sliding.body):
            raise ValueError("coupled members must address the same catheter/wire pair")
        self.freeze(*self.refs, "passes")

    def iteration(self, scene, dt, k, iterations):
        if k != iterations - 1:
            return
        for _ in range(self.passes):
            # k=1 retains the current substep's multipliers, including when
            # the ordinary outer budget was one. Never reset lambda mid-solve.
            self.catheter_rod.iteration(scene, dt, 1, iterations)
            self.wire_rod.iteration(scene, dt, 1, iterations)
            self.catheter_control.iteration(scene, dt, k, iterations)
            self.wire_control.iteration(scene, dt, k, iterations)
            self.sliding.iteration(scene, dt, k, iterations)
            self.catheter_contact.iteration(scene, dt, k, iterations)
            self.wire_contact.iteration(scene, dt, k, iterations)


def run(args, passes):
    cfg = read_case(args.case)
    cfg["sim"].update(device=args.device, envs=2, cuda_graph=args.capture)
    if not args.baseline:
        for entry in cfg["systems"]:
            if entry["type"] == "rod_direct":
                entry["stretch_model"] = args.stretch_model
        cfg["systems"].append(dict(
            type="coupled_contact_probe", catheter_rod="rod", wire_rod="guidewire_rod",
            catheter_control="catheter_control", wire_control="guidewire_control", sliding="sliding",
            catheter_contact="catheter_vessel", wire_contact="guidewire_vessel", passes=passes,
        ))
    sim = load_case(cfg, loaders=LOADERS, systems={**SYSTEMS, "coupled_contact_probe": CoupledContactProbe})
    for system in sim.systems:
        if isinstance(system, CatheterControl):
            amount = (.1 if system.body.name == "catheter" else .4)
            enabled = args.command == "both" or args.command == system.body.name
            system.actions.assign(np.float32([[amount if enabled else 0, 0, 0], [0, 0, 0]]))
    sim.prepare()
    assert (sim.graph is not None) == args.capture
    contacts = [s for s in sim.systems if s.id in ("catheter_vessel", "guidewire_vessel")]
    oracles = [VesselResidual(sim, s) for s in contacts]
    frames = []
    vessel_limit = 1e-6 if args.case == "aorta_static_guidewire" else .01
    for frame in range(1, args.frames + 1):
        sim.step()
        distance, excess, location = clearance(sim)
        strain = edge_strain(sim)
        vessel = [oracle.measure().tolist() for oracle in oracles]
        gates = dict(clearance=excess <= 1e-6, strain=strain <= .01,
                     vessel=max(max(row) for row in vessel) <= vessel_limit)
        frames.append(dict(frame=frame, maximum_clearance_distance=distance, clearance_excess=excess,
                           worst_clearance_location=location, peak_edge_error=strain,
                           vessel_residual=vessel, gates=gates))
        if not args.baseline and not all(gates.values()):
            break
    return dict(case=args.case, device=args.device, captured=args.capture, envs=2,
                baseline=args.baseline, command=args.command, passes=passes,
                stretch_model="original" if args.baseline else args.stretch_model,
                requested_frames=args.frames, completed_frames=len(frames),
                accepted=all(all(f["gates"].values()) for f in frames) and len(frames) == args.frames,
                vessel_limit=vessel_limit, frames=frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("aorta_static_guidewire", "aorta_centreline_guidewire"),
                        default="aorta_static_guidewire")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--command", choices=("zero", "catheter", "guidewire", "both"), default="zero")
    parser.add_argument("--stretch-model", choices=("midpoint", "director"), default="director")
    parser.add_argument("--passes", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("frames must be positive")
    if args.capture and args.device == "cpu":
        parser.error("capture requires a CUDA device")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[4]
    result = dict(source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
                  warp=wp.__version__, gpu=wp.get_device("cuda:0").name if wp.is_cuda_available() else None,
                  rows=[])
    for budget in [0] if args.baseline else args.passes:
        row = run(args, budget)
        result["rows"].append(row)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({key: value for key, value in row.items() if key != "frames"}), flush=True)
    expected = all(not row["accepted"] for row in result["rows"]) if args.baseline else all(row["accepted"] for row in result["rows"])
    raise SystemExit(0 if expected else 1)


if __name__ == "__main__":
    main()
