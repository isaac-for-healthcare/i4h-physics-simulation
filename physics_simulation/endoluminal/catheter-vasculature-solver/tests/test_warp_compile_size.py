# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep the first-run Warp compile of the solver small (NVBug 7066711).

Warp compiles a Python module as one unit, the first time one of its kernels launches,
and the compile time grows with the generated code. When every XPBD kernel lived in one
module, the README example compiled about 240,000 generated CUDA lines, and its install
and first run took 17-25 minutes on a clean x86 or DGX Station machine. These tests generate the CUDA source on the CPU
(no GPU or compiler needed) and fail when a module, or the set of modules the README
example loads, grows past its budget again.
"""

from __future__ import annotations

import importlib
import pkgutil

import pytest

wp = pytest.importorskip("warp")

# Generated CUDA lines. Measured at the split with warp-lang 1.20.0 (1.19.0): README path
# 10,303 (10,035) = xpbd_rod_solver 6,253 + rod_linear_system 4,050; largest module 21,906
# (20,513). Before the split the README path compiled 260,656 (242,093). The budgets leave
# room for Warp version differences, not for another backend's kernels.
README_PATH_BUDGET = 15_000
MODULE_BUDGET = 30_000


def _module_builder():
    for path in ("warp._src.context", "warp.context"):
        try:
            return importlib.import_module(path).ModuleBuilder
        except (ImportError, AttributeError):
            continue
    pytest.skip("this warp-lang version has no ModuleBuilder to generate kernel source")


def _generated_cuda_lines(module_name: str) -> int:
    builder = _module_builder()
    module = wp.get_module(module_name)
    options = dict(module.options)
    options.update(block_dim=256, output_arch=120)
    return len(builder(module, options, target="cuda").codegen("cuda").splitlines())


def _solver_kernel_modules() -> list[str]:
    import catheter_vasculature_solver

    names = []
    for info in pkgutil.iter_modules(catheter_vasculature_solver.__path__):
        if info.name.startswith("xpbd_rod_") and info.name != "xpbd_rod_funcs":
            names.append(f"catheter_vasculature_solver.{info.name}")
    return sorted(names)


def _readme_example_modules(cfg, monkeypatch) -> set[str]:
    """Run the README example and return the Warp modules whose kernels it launched."""
    from catheter_vasculature_solver import XPBDRodSolver

    launched: set[str] = set()
    launch = wp.launch

    def recording_launch(kernel, *args, **kwargs):
        launched.add(kernel.module.name)
        return launch(kernel, *args, **kwargs)

    monkeypatch.setattr(wp, "launch", recording_launch)
    solver = XPBDRodSolver(cfg)
    for _ in range(2):
        solver.step(cfg.solver.dt)
    return launched


def test_solver_kernel_modules_are_split():
    """The kernels of the non-default paths live outside the module every caller loads."""
    modules = _solver_kernel_modules()
    for expected in (
        "catheter_vasculature_solver.xpbd_rod_solver",
        "catheter_vasculature_solver.xpbd_rod_batched_kernels",
        "catheter_vasculature_solver.xpbd_rod_block_jacobi_kernels",
        "catheter_vasculature_solver.xpbd_rod_banded_kernels",
        "catheter_vasculature_solver.xpbd_rod_split_thomas_kernels",
    ):
        assert expected in modules


@pytest.mark.parametrize("module_name", _solver_kernel_modules())
def test_kernel_module_builds_without_adjoints(module_name):
    """No caller differentiates through the solver, so no backward code is generated."""
    importlib.import_module(module_name)
    assert wp.get_module(module_name).options["enable_backward"] is False


@pytest.mark.parametrize("module_name", _solver_kernel_modules())
def test_kernel_module_keeps_cubin_output(module_name):
    """Every kernel module asks for CUBIN, so the compiled binary stays in Warp's cache.

    i4h-workflows Arena used to set this on xpbd_rod_solver only; the multi-env kernels
    now live in their own module and must carry it themselves.
    """
    importlib.import_module(module_name)
    assert wp.get_module(module_name).options["cuda_output"] == "cubin"


@pytest.mark.parametrize("module_name", _solver_kernel_modules())
def test_kernel_module_generated_code_within_budget(module_name):
    importlib.import_module(module_name)
    lines = _generated_cuda_lines(module_name)
    assert lines <= MODULE_BUDGET, f"{module_name} generates {lines} CUDA lines (budget {MODULE_BUDGET})"


def test_readme_example_compiles_within_budget(cpu_rod_config, monkeypatch):
    """The README example loads only small modules: the first run on a clean machine stays short."""
    modules = _readme_example_modules(cpu_rod_config, monkeypatch)
    assert "catheter_vasculature_solver.xpbd_rod_solver" in modules
    assert not any(name.endswith("_kernels") for name in modules), sorted(modules)
    total = sum(_generated_cuda_lines(name) for name in modules)
    assert total <= README_PATH_BUDGET, f"README example compiles {total} CUDA lines in {sorted(modules)}"
