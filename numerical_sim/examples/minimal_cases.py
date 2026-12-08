# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Author the tutorial cases in Python; no case YAML is read."""

from pathlib import Path

CASES = ("liver", "aorta_static", "aorta_centreline")


def liver_case(data):
    data = Path(data).expanduser().resolve()
    return {
        "sim": {"device": "cuda:0", "dt": 0.016666667, "substeps": 8,
                "iterations": 8, "envs": 1, "gravity": [0.0, -9.81, 0.0]},
        "assets": {
            "liver": {
                "type": "tet_vtu", "path": str(data / "liver/liver.vtu"), "density": 1060.0,
                "pins": [{"type": "sphere", "center": [0.043204, 0.049667, -0.161994],
                          "radius": 0.138611}],
                "parts": {"liver": {"spring": 1.0, "volume": 1.0,
                                    "visual": {"set": str(data / "textures/liver")}}},
            },
        },
        "instruments": {
            "grasper": {
                "kind": "grasper", "mesh": str(data / "instruments/dvrk/dvrk_420049.usdc"),
                "prims": {"shaft": "/Instrument/shaft", "body": "/Instrument/body",
                          "jaw_left": "/Instrument/jaw_left", "jaw_right": "/Instrument/jaw_right"},
                "scale": 1.0, "trocar": [-0.15, 0.25, 0.2],
                "initial": {"position": [0.04, 0.02, 0.12]}, "input": "primary",
                "shaft_spheres": {"radius": 0.00554444, "distance": 0.00277222},
                "jaw_spheres": {"count": 13, "radius": 0.002079165,
                                "distance": 0.002079165, "offset": [0.0, -0.002079165, 0.0]},
            },
        },
        "systems": [
            {"type": "particles", "max_velocity": 5.0},
            {"type": "tet", "body": "liver"},
            {"type": "surface", "tet": "tet"},
            {"type": "instrument_control"},
            {"type": "instrument_contact", "instruments": "instrument_control", "surface": "surface"},
            {"type": "grasp", "instruments": "instrument_control", "contacts": "instrument_contact"},
            {"type": "volumetric_grasp", "instruments": "instrument_control", "body": "liver"},
        ],
        "render": {
            "backend": "slang", "size": [1280, 720], "env": 0,
            "camera": {"position": [0.0, 0.03, 0.45], "fov": 45.0, "pitch": -5.0, "yaw": 0.0,
                       "up": [0.0, 1.0, 0.0], "near": 0.005, "far": 10.0},
            "environment": {"path": str(data / "environments/abdomen.hdr"), "intensity": 0.84,
                            "pitch_degrees": -90.0, "lighting": True},
            "headlight": {"color": [1.0, 0.92, 0.78], "intensity": 0.59},
        },
    }


def aorta_case(data, *, deformable=False):
    data = Path(data).expanduser().resolve()
    # Keep the shipped anatomy transform, catheter dimensions and tuned solver settings.
    cfg = {
        "sim": {"device": "cuda:0", "dt": 0.016666667, "substeps": 8,
                "iterations": 1, "envs": 1, "gravity": [0.0, 0.0, 0.0]},
        "assets": {
            "catheter": {"type": "rod", "start": [0.0, 0.0, 1.0], "direction": [1.0, 0.0, 0.0],
                         "count": 192, "segment_length": 0.05, "radius": 0.02, "mass": 1.0,
                         "visual": {"color": [0.9, 0.3, 0.2]}},
            "aorta": {"type": "lumen_geometry", "path": str(data / "vessels/AortaWithVesselsStatic.usdc"),
                      "prim": "/root/Mesh/Mesh_004", "scale": 0.01,
                      "translation": [9.833, 0.111, 0.503],
                      "rotation_euler_degrees": [-76.375273, 78.437867, 0.0],
                      "visual": {"color": [0.6, 0.6, 0.6], "cull": "back"}},
        },
        "systems": [
            {"type": "particles", "damping": 0.99},
            {"type": "rod_direct", "id": "rod", "body": "catheter", "torsion": 1.0e9, "bend": 0.1},
            {"type": "rod_drive_control", "id": "catheter_control", "rod": "rod", "track_length": 6.35,
             "tip_edges": 16, "upper": [6.35, 1.0e9, 1.5]},
        ],
        "render": {
            "backend": "noop", "env": 0,
            "camera": {"position": [9.8, -9.0, 3.0], "pitch": -14.8, "yaw": 0.0,
                       "up": [0.0, 0.0, 1.0], "near": 0.05, "far": 100.0},
        },
    }
    if not deformable:
        cfg["systems"].append({"type": "rod_containment", "body": "catheter", "mesh": "aorta", "search": 0.09})
        return cfg

    # Begin with the catheter outside the vessel; deform the tree and skin together.
    cfg["assets"]["catheter"]["count"] = 128
    cfg["assets"]["aorta"]["centreline"] = {
        "path": str(data / "vessels/aorta_centreline"), "root_position": [6.35, 0.0, 1.0],
        "radius_scale": 1.0, "mass": 0.1, "inertia": 0.1,
        "endpoints_locked": True, "skinning": True,
    }
    cfg["systems"][2]["guide_tip"] = True
    cfg["systems"] += [
        {"type": "rod_pbd_material", "id": "vessel_material", "body": "aorta"},
        {"type": "rod_pbd", "id": "tree", "body": "aorta", "sweeps": 4,
         "bend": 0.1, "twist": 0.1, "angular_damping": 0.01},
        {"type": "lumen_containment", "body": "catheter", "centreline": "aorta",
         "catheter_max_delta": 0.01, "vessel_max_delta": 0.01},
        {"type": "drag", "body": "aorta"},
    ]
    cfg["render"]["tip"] = {"body": "catheter", "distance": 0.0}
    return cfg


def create_case(name, data):
    if name == "liver":
        return liver_case(data)
    if name in ("aorta_static", "aorta_centreline"):
        return aorta_case(data, deformable=name == "aorta_centreline")
    raise ValueError(f"unknown case {name!r}; choose from {CASES}")


if __name__ == "__main__":
    import argparse

    import yaml

    parser = argparse.ArgumentParser(description="Export a Python-authored case for the stock YAML launchers.")
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x") as output:  # preserve an existing user-authored case
        yaml.safe_dump(create_case(args.case, args.data), output, sort_keys=False)
