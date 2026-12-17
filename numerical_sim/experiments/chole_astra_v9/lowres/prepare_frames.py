# SPDX-License-Identifier: Apache-2.0
"""Rebuild a low-resolution case directly from a CMR frame and organ reconstructions."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
NUM = HERE.parents[2]
SRC = HERE.parent / "source/surg-astra"


def prepare(case):
    # Source stages select their frame at import time. Isolate both their Python
    # state and the temporary surfaces, compiled helpers and voxel volumes.
    with tempfile.TemporaryDirectory(prefix=f"cmr-{case}-") as folder:
        sdf = Path(folder) / "sdf.so"
        env = dict(
            os.environ,
            CMR_CASE=case,
            ASTRA_ROOT=str(SRC),
            I4H_NUM=str(NUM),
            ASTRA_BUILD_DIR=folder,
            ASTRA_SDF=str(sdf),
            V9_VARIANT="",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        subprocess.run(
            ["g++", "-O3", "-fPIC", "-shared", SRC / "v71/src/sdf.cpp", "-o", sdf],
            cwd=NUM,
            env=env,
            check=True,
        )
        for args in (
            (SRC / "v8/src/labels.py",),
            (SRC / "v8/src/boundary.py",),
            (SRC / "v9/src/reconstruct.py",),
            (HERE / "frames.py", "surroundings"),
            (SRC / "v9/src/mesh.py",),
            (HERE / "frames.py", "project"),
            (HERE / "build.py", "--prepared", case),
        ):
            subprocess.run([sys.executable, "-u", *args], cwd=NUM, env=env, check=True)
