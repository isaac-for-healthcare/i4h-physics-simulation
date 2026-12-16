# CMR low-resolution standalone cases

Choose `chole_astra_03_1x_anatomy_lowres.yaml`, `chole_astra_08_1x_anatomy_lowres.yaml` or `chole_astra_12_1x_anatomy_lowres.yaml`. The existing high-resolution cases retain their original assets and settings. The new variants share their static cavity, floor, liver texture and fat texture, so keep the original data directories installed.

From the standalone simulator checkout, set `PHYSICS` to the physics worktree's `numerical_sim` directory. For a keyboard launch, use

```bash
uv run --extra usd --extra render i4h-sim \
  "$PHYSICS/surgical/src/i4h_surgical/cases/chole_astra_12_1x_anatomy_lowres.yaml" \
  --data "$PHYSICS/data" --render slang --input keyboard
```

For the MiniMou setup, add `--with ../follou-sdk` before `i4h-sim` and switch to `--input devices`. The low-resolution YAMLs use standalone's `regional_tet_bundle` for the existing liver supports and UV seams. They work with the pinned standalone packages without a physics source path override.

## Measurements

| CMR | Original → low-res tets | Original → low-res connectors | Physics median / p95 (ms) | Live physics (Hz) | Slang (fps) | Peak sampled inverted cells |
|---|---:|---:|---:|---:|---:|---:|
| 03 | 485,316 → 54,972 | 12,114 → 1,135 | 10.65 / 10.80 | 59.9 | 59.8 | 6 |
| 08 | 554,419 → 56,853 | 13,365 → 1,381 | 10.74 / 10.94 | 59.6 | 59.7 | 3 |
| 12 | 548,327 → 58,283 | 11,978 → 1,165 | 11.96 / 12.56 | 59.8 | 57.0 | 10 |

Measured on one RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb partition using standalone `1262e08`, its pinned Python packages and CUDA graphs. Each physics measurement uses 300 synchronized steps after compilation and reset. Positions and inverted cells were sampled every 30 steps. The separate live runs used 600 steps, Slang at 1280×720, a 60 fps target, real-time pacing, keyboard input with no tool movement and shader hot reload disabled. Startup and frame pacing can cause occasional gaps. Physical device input and grasping under load were not measured. See `benchmark-*.json` and `live-*.json` for details.

## Model choices

- Liver and fat are separate solids. Short solid bridges join the cystic duct neck and two arterial tips to the gallbladder. The combined part has one connected exterior and shared tetrahedral nodes. UV seams preserve distinct surface colors. All tissues are filled.
- Three groups connect fat to liver, the combined organ to fat, and vessel roots to liver. Coarse interface walls are adjusted locally to clear the combined surface. Each bundle records its minimum rest volumes, surface gaps and counts in `geometry.json`.
- The low-resolution solve uses six substeps, six global iterations and four tet sweeps. It omits the positive-volume guard and permits dynamic inversions. The coarser model has different mechanical behavior. Particle gravity is scaled to 0.035 to reduce sag, with damping 0.85 and particle and tool speed limits of 80 and 60 mm/s. These are settings for interactive use. The original high-resolution traction results do not apply to them.

## Regeneration

Run from `numerical_sim` using the generation environment described in the parent experiment. The builder reads the high-resolution bundles and saved layout-A routes. It writes only the low-resolution variants. To rebuild one case and then measure it with the standalone Python environment, use

```bash
/path/to/astra/bin/python experiments/chole_astra_v9/lowres/build.py 12
/path/to/i4h-standalone-simulator/.venv/bin/python experiments/chole_astra_v9/lowres/benchmark.py 12
```

The liver includes modified BodyParts3D geometry, © The Database Center for Life Science, CC BY 4.0. See the [source credits](../source/surg-astra/v71/CREDIT.md).
