# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Row identities for the tables refreshed by compare.py.

Each table has a header prefix, a number of occurrences and ordered keys. Tuples
identify rows that need more than one column, such as a solver and its schedule.
"""

WIRES = {
    "cookStraight": "Cook Straight",
    "cookJ": "Cook Safe-T-J",
    "rosen": "Cook Rosen",
    "amplatz": "Amplatz Super Stiff",
    "bentson": "Bentson",
    "terumoStiff": "Terumo Stiff Angled",
}
CATHETERS = {
    "terumoST4F": "Terumo Straight 4 Fr",
    "terumoST5F": "Terumo Straight 5 Fr",
    "beacon": "Cook Beacon 5 Fr",
}
INSTRUMENTS = WIRES | CATHETERS
SHAFTS = {
    "amplatz-extra-stiff": "Amplatz Extra Stiff",
    "lunderquist-extra-stiff": "Lunderquist Extra Stiff",
    "cordis4": "Cordis Angiographic 4 Fr",
    "terumo4": "Terumo Straight 4 Fr",
    "terumo5": "Terumo Straight 5 Fr",
    "beacon5": "Cook Beacon Royal Flush 5 Fr",
}
BATCHES = (1, 4, 16, 64, 256, 1024, 4096)
BATCH_LABELS = [f"{n:,}" for n in BATCHES]
SCHEDULES = ((32, 3), (32, 32), (64, 64), (128, 128), (256, 256))
LARGE_BATCH = (0, 1, 128, 256)  # 0 denotes the direct solve.


def solver_labels(iterations):
    return ["i4h, direct" if n == 0 else f"VBD, {n:,} iteration{'s' if n != 1 else ''}" for n in iterations]


TABLES = {
    "phantom": [
        ("Instrument | Iliac insertion", 2, INSTRUMENTS.values()),
        ("Guidewire | Uniform stiffness", 1, WIRES.values()),
    ],
    "rods": [("Response | Beam theory", 1, ["Axial extension", "Transverse deflection", "Twist angle"])],
    "bending": [("Instrument | Displacement", 1, SHAFTS.values())],
    "liver": [
        ("Parameter | Newton VBD", 1, [
            "Selected spring gain", "Selected volume gain", "i4h substeps per frame", "i4h iterations per substep",
        ]),
        ("Measured error (mm)", 1, [
            "Mean position RMS", "Mean position RMS on held-out loads", "Highest position RMS",
            "Largest position error at one marker", "Mean incremental displacement RMS",
            "Mean incremental displacement RMS on held-out loads", "Highest incremental displacement RMS",
            "Largest incremental displacement error at one marker",
        ]),
        ("Solver pair | RMS", 1, [
            "i4h PBD vs Newton VBD", "i4h PBD vs FEBio", "i4h PBD vs SOFA",
            "Newton VBD vs FEBio", "Newton VBD vs SOFA", "FEBio vs SOFA",
        ]),
        ("Solver | Substeps per frame", 1, [
            ("i4h PBD", 8, 8), ("Newton VBD", 8, 8), ("Newton VBD", 8, 40),
            ("Newton VBD", 20, 8), ("Newton VBD", 20, 40),
        ]),
    ],
    "probe": [("Tissue sweeps | Contact", 1, SCHEDULES), ("Scene | Mean at", 1, ["0", "1"])],
    "repeatability": [
        ("Execution | Runs", 1, ["CUDA graph", "Eager"]),
        ("Region | CUDA graph", 1, ["Other branches", "Branch 0", "Branch 1", "Branch 2"]),
        ("Setting | Value", 1, [
            "Physics commit", "GPU", "Driver", "Python", "Warp", "Newton", "NumPy / USD",
            "Physical step", "Insertion rates", "Steering inputs",
        ]),
    ],
    "performance": [
        ("Configuration | Frames/s", 1, ["i4h, one direct solve", "Newton VBD, 128 iterations", "SOFA, CPU"]),
        ("Scene | Solver and work", 1, [
            ("Catheter", "i4h, direct"), ("Catheter", "Newton VBD, 128 iterations"), ("Catheter", "SOFA, CPU"),
            ("Tissue", "i4h, 8 iterations"), ("Tissue", "Newton VBD, 8 iterations"), ("Tissue", "SOFA, CPU"),
        ]),
        ("Environments | i4h | VBD, 128 iterations | SOFA", 3, BATCH_LABELS),
        ("Environments | i4h | Newton", 1, BATCH_LABELS),
        ("Environments | i4h ms", 1, BATCH_LABELS),
        ("Environments | Frame time, median", 1, BATCH_LABELS[3:6]),
        ("Environments | Median / p95", 2, BATCH_LABELS[:-1]),
        ("Final measure for one catheter", 1, [
            "Total length, initially 9.55 m", "Mean segment error", "Worst segment error",
        ]),
        ("Solver per substep | Median ms/frame | Frames/s", 1,
         solver_labels((0, 1, 32, 64, 88, 112, 128, 160, 192, 512, 4096))),
        ("Solver per substep | Median ms/frame | Mean error", 1, solver_labels(LARGE_BATCH)),
    ],
}
