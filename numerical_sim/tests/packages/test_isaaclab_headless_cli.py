# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NVBug 7188316: reject non-GL --headless before optional Lab/Kit initialization."""

import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
from i4h_isaaclab.run import parse


@pytest.mark.parametrize("task", ["I4h-ReachTarget-Direct", "I4h-Chole-Direct", "I4h-Aorta-Direct"])
@pytest.mark.parametrize("render", [[], ["--render", "none"], ["--render=none"]])
def test_non_gl_headless_fails_before_lab_import(monkeypatch, capsys, task, render):
    monkeypatch.setitem(sys.modules, "isaaclab.app.sim_launcher", None)
    with pytest.raises(SystemExit) as error:
        parse(["--task", task, "--headless", *render])
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "--headless requires --render gl" in message
    assert "--visualizer none" in message


@pytest.fixture
def launcher_arguments(monkeypatch):
    # Exercise the real i4h parser; only the optional launcher's flag registration
    # is replaced. These checks do not launch or qualify Isaac Lab or a GL renderer.
    module = ModuleType("isaaclab.app.sim_launcher")

    def add_launcher_args(parser):
        parser.add_argument("--visualizer", default="none")

    module.add_launcher_args = add_launcher_args
    monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.mark.parametrize("render", [["--render", "gl"], ["--render=gl"], ["--rend", "gl"]])
@pytest.mark.parametrize("headless", [False, True])
def test_gl_keeps_interactive_and_offscreen_options(launcher_arguments, render, headless):
    args = parse([*render, *(["--headless"] if headless else [])])
    assert args.render == "gl" and args.headless is headless


def test_documented_headless_lab_command(launcher_arguments):
    args = parse(["--task", "I4h-ReachTarget-Direct", "--visualizer", "none"])
    assert args.visualizer == "none" and args.render == "none" and not args.headless


def test_abbreviated_headless_is_also_rejected(launcher_arguments, capsys):
    with pytest.raises(SystemExit) as error:
        parse(["--headl"])
    assert error.value.code == 2
    assert "--headless requires --render gl" in capsys.readouterr().err


@pytest.mark.parametrize("render", [[], ["--render=none"]])
def test_real_entrypoint_rejects_non_gl_headless(render):
    script = Path(__file__).parents[2] / "scripts/isaaclab_run.py"
    result = subprocess.run([sys.executable, str(script), "--headless", *render],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "--headless requires --render gl" in result.stderr
    assert "--visualizer none" in result.stderr
