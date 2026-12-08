# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Allocation preflight estimates; the allocator remains the authority on what fits."""

import ctypes
import sys
from functools import lru_cache
from pathlib import Path

_MEMINFO = Path("/proc/meminfo")


@lru_cache(maxsize=None)
def _is_integrated_cuda(ordinal: int) -> bool:
    # Warp 1.19 does not expose CUDA's INTEGRATED attribute. Query the driver for
    # this visible ordinal; aarch64 and unified virtual addressing alone do not
    # imply shared physical memory (e.g. a discrete GPU in a Grace system).
    if sys.platform != "linux":
        return False
    try:
        driver = ctypes.CDLL("libcuda.so.1")
        get_device = driver.cuDeviceGet
        get_device.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        get_device.restype = ctypes.c_int
        get_attribute = driver.cuDeviceGetAttribute
        get_attribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        get_attribute.restype = ctypes.c_int
        device, integrated = ctypes.c_int(), ctypes.c_int()
        if get_device(ctypes.byref(device), ordinal) != 0:
            return False
        # CU_DEVICE_ATTRIBUTE_INTEGRATED = 18. Warp has already initialized CUDA.
        return get_attribute(ctypes.byref(integrated), 18, device) == 0 and integrated.value == 1
    except (OSError, AttributeError):
        return False


def _host_available_memory() -> int | None:
    try:
        for line in _MEMINFO.read_text().splitlines():
            fields = line.split()
            if fields and fields[0] == "MemAvailable:":
                if len(fields) == 3 and fields[2] == "kB" and int(fields[1]) >= 0:
                    return int(fields[1]) * 1024
                return None
    except (OSError, UnicodeError, ValueError):
        pass
    return None


def available_device_memory(device) -> int:
    """Include reclaimable RAM only on Linux integrated CUDA devices (NVBug 7203927).

    CUDA free memory undercounts reclaimable page cache on DGX Spark. Follow
    https://docs.nvidia.com/dgx/dgx-spark/known-issues.html and consider Linux's
    MemAvailable, capped by CUDA total memory. These describe the same DRAM:
    never add them, or count swap as GPU memory. Missing information retains
    the CUDA-only preflight; actual allocation failures still propagate.
    """
    free = device.free_memory
    if _is_integrated_cuda(device.ordinal):
        available = _host_available_memory()
        if available is not None:
            free = max(free, min(available, device.total_memory))
    return free
