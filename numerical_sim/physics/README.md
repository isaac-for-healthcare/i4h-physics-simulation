# i4h-physics

Batched particle, tetrahedral, rod and fluid mechanics on Warp and Newton.
Provides scene construction, staged systems, the solver and physical reset.

Install the [workspace](../README.md#quick-start), then run from `numerical_sim/`:

```bash
uv run python examples/core_synthetic.py --device cpu
```

The example builds two worlds with generated geometry, steps rod/tissue/fluid
contact, checks finite positions and resets one world. Use `--device cuda:0`
for eager and captured CUDA execution. No production assets are needed.

For custom simulations, `i4h_physics.load_case(mapping)` accepts `sim`, `assets`
and an ordered `systems` list. See [core_synthetic.py](../examples/core_synthetic.py)
for a complete mapping. It returns a `Stepper` with `step()`, `reset()` and `prepare()`.

[Usage and integration](../DOCUMENTATION.md) covers state views, save/restore and
host coupling. Dependency pins are in [pyproject.toml](pyproject.toml); use the
`coupled` extra for MuJoCo-Warp and `vtu` for meshio-based assets.

Allocation prechecks use CUDA free memory. On Linux integrated GPUs such as DGX
Spark, they also consider reclaimable RAM (`/proc/meminfo`'s `MemAvailable`),
capped by CUDA total memory, following [NVIDIA's Spark guidance](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html).
The two memory figures are not added, and swap is not counted. If the device or
host-memory query is unavailable, the CUDA-only check remains in effect.
Passing preflight does not reserve memory or suppress allocator errors.
