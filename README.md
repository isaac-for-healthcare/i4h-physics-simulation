# Isaac for Healthcare - Medical Physics Simulation

GPU simulation of anatomy, surgical instruments and catheters for healthcare robotics, built on NVIDIA
[Newton](https://github.com/newton-physics/newton) and [Warp](https://github.com/NVIDIA/warp), with Isaac Lab tasks
for policy training and a generative model for synthetic surgical video.

| Component | Path | Status |
| --- | --- | --- |
| [Numerical simulation](#numerical-simulation) | [`numerical_sim/`](numerical_sim) | Available, v0.9.0 |
| [Generative simulation (Cosmos3-H-Dreams)](#generative-simulation-cosmos3-h-dreams) | [`neural_sim/cosmos3_h_dreams`](neural_sim/cosmos3_h_dreams) | Available, git submodule |
| [Endoluminal catheter solver](#endoluminal-catheter-solver-deprecated) | [`physics_simulation/`](physics_simulation) | Deprecated |

## Numerical simulation

Soft tissue, catheters, fluids and instruments that step standalone from Python or inside Isaac Lab.

- Tetrahedral soft tissue (XPBD) with grasp, contact, stretch/breaking and thermal stages
- Deformable organ surfaces, organ–organ contact, and particle-based fluids (PBF) with suction
- YAML-authored surgical cases: cholecystectomy (`chole_tet_med`, `chole_grasp`), `liver`, `tissue_contact`,
  `two_worlds`
- Endoluminal catheter cases in an aorta (`aorta_static`, `aorta_shell`, `aorta_centreline` and their `_reach`
  variants), with an endoscope view from the catheter tip
- Isaac Lab tasks `I4h-TwoWorlds-Direct`, `I4h-Aorta-Direct`, `I4h-ReachTarget-Direct`, `I4h-GraspTarget-Direct` and
  `I4h-Chole-Direct`, each also available as a manager-based `-Manager` env

Not available yet: bronchoscopes and other non-catheter endoluminal devices; airway and colon cases.

```bash
cd numerical_sim
uv sync --locked --group dev
uv run python examples/core_synthetic.py --device cpu
```

Next steps:

- [Numerical simulation README](numerical_sim/README.md): packages, assets and installation
- [Documentation index](numerical_sim/DOCUMENTATION.md): guides, architecture and migration
- [Isaac Lab guide](numerical_sim/isaaclab/README.md): compatibility, tasks and custom environments

Interactive viewers, device backends, capture and XR live in the separate
[standalone simulator](https://github.com/isaac-for-healthcare/i4h-standalone-simulator).

## Generative simulation (Cosmos3-H-Dreams)

Cosmos3-H-Dreams uses [FlashDreams](https://github.com/NVIDIA/flashdreams) to generate surgical video from an initial
scene image and a sequence of instrument actions. It replays recorded actions to MP4 and can be driven live from a
WebXR headset.

```bash
git submodule update --init --recursive neural_sim/cosmos3_h_dreams
cd neural_sim/cosmos3_h_dreams
uv sync --package flashdreams-cosmos3-h-dreams --locked

# Replay the bundled action trajectory using your Cosmos3-H-Dreams checkpoint.
uv run --no-sync --package flashdreams-cosmos3-h-dreams \
  flashdreams-run cosmos3-h-dreams \
  --output mp4 --output-path replay.mp4 \
  --config wan-taehv-chunk2-block-compile \
  --checkpoint checkpoints/model.safetensors \
  --initial-frame assets/example_data/scenes/example_frame.png \
  --actions assets/example_data/scenes/trajectory.npy
```

See the [Cosmos3-H-Dreams README](https://github.com/isaac-for-healthcare/cosmos3-h-dreams/blob/v1.0.1/README.md) for
checkpoint setup, live headset control and system requirements.

## Endoluminal catheter solver (deprecated)

The Cosserat rod / XPBD catheter solver in
[`physics_simulation/endoluminal/catheter-vasculature-solver`](physics_simulation/endoluminal/catheter-vasculature-solver)
will be replaced by `i4h-endoluminal` in [`numerical_sim/`](numerical_sim) in an upcoming release. It remains here
because the i4h-workflows catheter scenes still install it. New work should use `numerical_sim`; see the
[solver README](physics_simulation/endoluminal/catheter-vasculature-solver/README.md) for existing users.

## Getting started

```bash
git clone --recurse-submodules https://github.com/isaac-for-healthcare/i4h-physics-simulation.git
cd i4h-physics-simulation
```

If you cloned without submodules, run `git submodule update --init --recursive`.

## Requirements

| Requirement | Notes |
| --- | --- |
| OS | Linux x86_64; `numerical_sim` also supports aarch64 |
| Python | `numerical_sim`: 3.12; Cosmos3-H-Dreams: 3.12+; deprecated catheter solver: 3.10+ |
| GPU | NVIDIA GPU. `numerical_sim` examples and package tests also run on CPU. Cosmos3-H-Dreams recommends ≥12 GB VRAM |
| Driver | Cosmos3-H-Dreams needs driver R580+ (CUDA 13.x); Newton/Warp need a CUDA-capable driver |
| Isaac Lab | Optional, for `numerical_sim` tasks. See [Isaac Lab compatibility](numerical_sim/isaaclab/README.md#isaac-lab-compatibility) for exact pins and required patches |

## Repository layout

```text
numerical_sim/            # Six Warp / Newton packages: physics, surgical, endoluminal, assessment, isaaclab, host
├── DOCUMENTATION.md      # Documentation index
├── examples/  scripts/  tests/
└── data/                 # Production assets
neural_sim/
└── cosmos3_h_dreams/     # Git submodule: generative surgical video
physics_simulation/
└── endoluminal/catheter-vasculature-solver/   # Deprecated catheter solver
```

## Security

See [SECURITY.md](SECURITY.md). Do not report security vulnerabilities through public GitHub issues.

## Support

This repository is under active development (experimental). For questions and support, open an issue in the GitHub
repository.

## License

The root [LICENSE](LICENSE) (Apache-2.0) applies except where a part carries its own terms; [NOTICE](NOTICE) lists
each part. The `numerical_sim` packages and original production assets in `numerical_sim/data/` are licensed under
Apache-2.0, except the MIT-licensed dVRK instruments. Cosmos3-H-Dreams source code is licensed under Apache-2.0, and
separately supplied model assets retain their own terms; see the
[Cosmos3-H-Dreams LICENSE](https://github.com/isaac-for-healthcare/cosmos3-h-dreams/blob/v1.0.1/LICENSE). Third-party
notices are in [THIRD-PARTY-NOTICES](THIRD-PARTY-NOTICES), and contributions follow [CONTRIBUTING.md](CONTRIBUTING.md).

The `numerical_sim` subpackages `assessment`, `endoluminal`, `host`, `isaaclab`, `physics` and `surgical` each carry
their own [LICENSE](numerical_sim/assessment/LICENSE) (Apache-2.0) and NOTICE file. The dVRK instrument assets in
[`numerical_sim/data/instruments/dvrk/`](numerical_sim/data/instruments/dvrk/LICENSE) are MIT-licensed.

### Notice and disclaimer for external materials

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those
retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and
licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and
licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use
case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or
warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal
consequences from your use or inability to use this software or any retrieved materials. Use this software and the
retrieved materials at your own risk.
