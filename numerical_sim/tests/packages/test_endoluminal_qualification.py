# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the real qualification loop and CLI with controlled per-frame diagnostics."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def qualification():
    path = Path(__file__).parents[2] / "scripts/qualify_endoluminal.py"
    spec = importlib.util.spec_from_file_location("endoluminal_qualification", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Array:
    def __init__(self, value):
        self.value = np.array(value)

    def numpy(self):
        return self.value

    def assign(self, value):
        self.value[...] = value


@pytest.fixture
def simulation(qualification, monkeypatch):
    body = SimpleNamespace(name="catheter", rest=SimpleNamespace(inv_mass=np.ones((2, 1))))
    q = Array(np.zeros((2, 1, 3)))
    scene = SimpleNamespace(envs=2, bodies=[body], q=q, qd=Array(np.zeros((2, 1, 3))), field=lambda *args: q)
    control = SimpleNamespace(id="catheter_control", body=body, actions=Array(np.zeros((2, 3))))
    contact = SimpleNamespace(id="shell_containment", contact_depth=Array(np.zeros(2, np.float32)),
                              contact_count=Array(np.zeros(2, np.int32)))
    sim = SimpleNamespace(scene=scene, systems=[control, contact], graph=None, frame=0, schedule={})

    def prepare():
        sim.graph = object() if sim.cuda_graph else None

    def step():
        sim.frame += 1
        contact.contact_depth.assign(sim.schedule.get(sim.frame, [0, 0]))
        contact.contact_count.assign([1, 2])

    def reset(envs):
        sim.reset_envs = envs
        contact.contact_depth.value[envs] = 0
        contact.contact_count.value[envs] = 0

    sim.prepare, sim.step, sim.reset = prepare, step, reset
    sim.contact = contact
    monkeypatch.setattr(qualification, "CatheterControl", type(control))
    # Contact is the same SimpleNamespace type, but the control is deliberately first.
    monkeypatch.setattr(qualification, "load_case", lambda *args, **kwargs: sim)
    return sim


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("case", ["aorta_shell", "aorta_centreline"])
@pytest.mark.parametrize("depth", [0.0, 0.001, 0.002])
def test_within_budget_runs_all_frames_and_reset(qualification, simulation, case, graph, depth):
    simulation.contact.id = qualification.CASES[case][0]
    simulation.schedule = {1: [0, depth], 61: [depth, 0]}
    result = qualification.qualify(case, graph, steps=61)
    assert result["pass"] and result["first_depth_failure"] is None
    assert result["count_sample_sum"][simulation.contact.id] == 61 * 3
    assert simulation.frame == 61 and simulation.reset_envs == [0]
    assert result["units"] == "scene_units" and result["depth_semantics"] == "last_substep_projection"
    assert result["depth_sample_max"][simulation.contact.id] == pytest.approx(depth)


@pytest.mark.parametrize("frame", [1, 2, 59, 60, 61])
@pytest.mark.parametrize("env", [0, 1])
def test_depth_failure_is_latched_even_between_old_sample_points(qualification, simulation, frame, env):
    depths = np.zeros(2, np.float32)
    depths[env] = np.nextafter(np.float32(0.002), np.float32(np.inf))
    simulation.schedule[frame] = depths
    result = qualification.qualify("aorta_shell", False, steps=61)
    assert not result["pass"]
    failure = result["first_depth_failure"]
    assert failure["frame"] == frame and failure["env"] == env
    assert failure["depth"] > failure["budget"]
    assert result["depth_peak"]["shell_containment"]["frame"] == frame
    assert simulation.frame == 61 and simulation.reset_envs == [0]


@pytest.mark.parametrize("field,value", [("contact_depth", np.nan), ("contact_depth", np.inf),
                                        ("contact_depth", -1), ("contact_count", np.nan),
                                        ("contact_count", np.inf), ("contact_count", -1)])
def test_invalid_diagnostics_fail_with_location(qualification, simulation, field, value):
    # A stable external readout lets the real loop encounter malformed telemetry after step().
    getattr(simulation.contact, field).numpy = lambda: np.array([0, value])
    with pytest.raises(ValueError, match="frame 1, env 1"):
        qualification.qualify("aorta_shell", False, steps=1)


def test_missing_expected_containment_and_wrong_shape_fail(qualification, simulation):
    simulation.contact.id = "unexpected"
    with pytest.raises(RuntimeError, match="missing expected containment"):
        qualification.qualify("aorta_shell", False, steps=1)
    simulation.contact.id = "shell_containment"
    simulation.contact.contact_depth.numpy = lambda: np.zeros(1)
    with pytest.raises(ValueError, match="per-environment"):
        qualification.qualify("aorta_shell", False, steps=1)


@pytest.mark.parametrize("steps", [0, -1, 0.5, True])
def test_empty_or_invalid_run_is_rejected_before_loading(qualification, monkeypatch, steps):
    monkeypatch.setattr(qualification, "load_case", lambda *args, **kwargs: pytest.fail("must not load"))
    with pytest.raises(ValueError, match="positive integer"):
        qualification.qualify("aorta_shell", False, steps)


@pytest.mark.parametrize("failure", [None, "depth", "invalid", "missing", "state", "graph", "reset"])
def test_cli_returns_structured_status(qualification, simulation, monkeypatch, capsys, failure):
    if failure == "depth":
        simulation.schedule[1] = [0, 0.003]
    elif failure == "invalid":
        simulation.schedule[1] = [0, np.nan]
    elif failure == "missing":
        simulation.contact.id = "unexpected"
    elif failure == "state":
        simulation.scene.qd.value[:] = np.inf
    elif failure == "graph":
        simulation.prepare = lambda: None
    elif failure == "reset":
        simulation.reset = lambda envs: None
    monkeypatch.setattr(sys, "argv", ["qualify", "--case", "aorta_shell", "--steps", "1"])
    assert qualification.main() == int(failure is not None)
    output = capsys.readouterr().out
    result = json.loads(output)
    assert result["pass"] == (failure is None)
    assert result["case"] == "aorta_shell" and result["depth_budget"] == 0.002
    assert "NaN" not in output and "Infinity" not in output


@pytest.mark.parametrize("steps", ["0", "-1"])
def test_cli_rejects_empty_run(qualification, monkeypatch, steps):
    monkeypatch.setattr(sys, "argv", ["qualify", "--steps", steps])
    with pytest.raises(SystemExit) as error:
        qualification.main()
    assert error.value.code == 2


def test_parent_runs_all_modes_and_propagates_child_failure(qualification, monkeypatch):
    calls = []
    run = subprocess.run

    def child(cmd, check):
        calls.append(cmd)
        status = int(len(calls) == 1)
        return run([sys.executable, "-c", f"print('child result {len(calls)}'); raise SystemExit({status})"],
                   check=check)

    monkeypatch.setattr(qualification.subprocess, "run", child)
    monkeypatch.setattr(sys, "argv", ["qualify", "--steps", "3"])
    assert qualification.main() == 1
    assert len(calls) == 4
    assert ["--no-cuda-graph" in cmd for cmd in calls] == [False, True, False, True]
    assert [cmd[cmd.index("--case") + 1] for cmd in calls] == ["aorta_shell"] * 2 + ["aorta_centreline"] * 2
