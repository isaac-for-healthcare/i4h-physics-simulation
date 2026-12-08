# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Memory preflight on discrete and shared-DRAM GPUs, without allocating on CUDA."""

import ctypes
from types import SimpleNamespace

import pytest
from i4h_physics import memory
from i4h_physics.scene import Scene


@pytest.fixture
def meminfo(tmp_path, monkeypatch):
    path = tmp_path / "meminfo"
    monkeypatch.setattr(memory, "_MEMINFO", path)
    return path


def device(free=2_821_000_000, total=128_000_000_000):
    return SimpleNamespace(is_cuda=True, ordinal=2, free_memory=free, total_memory=total)


def test_spark_cache_does_not_refuse_the_reported_fluid_allocation(meminfo, monkeypatch):
    meminfo.write_text("MemFree: 2821000 kB\nMemAvailable: 117000000 kB\nSwapFree: 200000000 kB\n")
    monkeypatch.setattr(memory, "_is_integrated_cuda", lambda ordinal: ordinal == 2)
    # NVBug 7203927: the shared Scene guard is also used by Fluid's neighbour allocation.
    scene = SimpleNamespace(device=device())
    Scene.check_memory(scene, {"neighbours": 6_442_000_000, "span": 503_000_000, "other": 303_000_000})
    assert memory.available_device_memory(scene.device) == 117000000 * 1024
    # Passing preflight does not disable it for a genuinely oversized scene.
    with pytest.raises(MemoryError, match=r"largest: neighbours .*span"):
        Scene.check_memory(scene, {"neighbours": 130_000_000_000, "span": 503_000_000})


def test_discrete_gpu_cannot_borrow_host_ram(meminfo, monkeypatch):
    meminfo.write_text("MemAvailable: 117000000 kB\n")
    monkeypatch.setattr(memory, "_is_integrated_cuda", lambda ordinal: False)
    with pytest.raises(MemoryError, match="2.821 GB available"):
        Scene.check_memory(SimpleNamespace(device=device()), {"neighbours": 7_248_000_000})


@pytest.mark.parametrize("contents,expected", [
    ("MemAvailable: 117000000 kB\n", 8_000_000_000),  # capped by CUDA total
    ("MemAvailable: 1000000 kB\n", 2_821_000_000),  # never reduce CUDA's budget
    ("MemAvailable: 0 kB\n", 2_821_000_000),
])
def test_shared_dram_estimates_are_not_added(meminfo, monkeypatch, contents, expected):
    meminfo.write_text(contents)
    monkeypatch.setattr(memory, "_is_integrated_cuda", lambda ordinal: True)
    assert memory.available_device_memory(device(total=8_000_000_000)) == expected


@pytest.mark.parametrize("contents", [
    None, "MemFree: 117000000 kB\nSwapFree: 200000000 kB\n", "MemAvailable:\n",
    "MemAvailable: invalid kB\n", "MemAvailable: -1 kB\n", "MemAvailable: 117000000 MB\n",
])
def test_missing_or_invalid_memavailable_keeps_cuda_guard(meminfo, monkeypatch, contents):
    if contents is not None:
        meminfo.write_text(contents)
    monkeypatch.setattr(memory, "_is_integrated_cuda", lambda ordinal: True)
    with pytest.raises(MemoryError):
        Scene.check_memory(SimpleNamespace(device=device()), {"neighbours": 7_248_000_000})


def test_cpu_needs_no_cuda_memory_query():
    Scene.check_memory(SimpleNamespace(device=SimpleNamespace(is_cuda=False)), {"large": 10**15})


@pytest.mark.parametrize("integrated,device_status,attribute_status,expected", [
    (1, 0, 0, True), (0, 0, 0, False), (1, 1, 0, False), (1, 0, 1, False),
])
def test_driver_identifies_the_selected_device(monkeypatch, integrated, device_status, attribute_status, expected):
    calls = []

    def get_device(output, ordinal):
        calls.append(("device", ordinal))
        ctypes.cast(output, ctypes.POINTER(ctypes.c_int))[0] = 7
        return device_status

    def get_attribute(output, attribute, cuda_device):
        calls.append(("attribute", attribute, cuda_device.value))
        ctypes.cast(output, ctypes.POINTER(ctypes.c_int))[0] = integrated
        return attribute_status

    monkeypatch.setattr(memory.sys, "platform", "linux")
    monkeypatch.setattr(memory.ctypes, "CDLL", lambda name: SimpleNamespace(
        cuDeviceGet=get_device, cuDeviceGetAttribute=get_attribute))
    # Bypass only the cache, so the real ctypes signature setup and error handling run.
    assert memory._is_integrated_cuda.__wrapped__(2) is expected
    assert calls == ([("device", 2)] if device_status else [("device", 2), ("attribute", 18, 7)])


@pytest.mark.parametrize("error", [OSError("driver unavailable"), AttributeError("symbol unavailable")])
def test_driver_query_failure_retains_cuda_only_budget(monkeypatch, error):
    def unavailable(name):
        raise error

    monkeypatch.setattr(memory.sys, "platform", "linux")
    monkeypatch.setattr(memory.ctypes, "CDLL", unavailable)
    assert not memory._is_integrated_cuda.__wrapped__(2)


def test_non_linux_keeps_cuda_only_budget(monkeypatch):
    monkeypatch.setattr(memory.sys, "platform", "win32")
    assert not memory._is_integrated_cuda.__wrapped__(2)
