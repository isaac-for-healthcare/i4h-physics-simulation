# Experimental tetrahedral XPBD work

This draft carries two independent November 2026 experiments. Default softbody
cases continue to select PBD. Neither experiment has current-release numerical
qualification, and the standalone prototype is not a new production backend.

| Experiment | Location | Reproduction setting |
| --- | --- | --- |
| Consistent-Jacobi distance + volume XPBD | [Current i4h Tet port and liver driver](../experiments/tet_xpbd_cj/README.md) | 8 substeps × 64 iterations, relaxation 4 |
| Stable neo-Hookean XPBD, coloured Gauss–Seidel | [Standalone Newton 1.6.1 prototype](../experiments/xpbd_neohookean/README.md) | 8 substeps × 8 iterations |

The consistent-Jacobi change scales the multiplier and position increments
identically, and sums the resulting corrections. It retains current storage
binding and the volume cutoff. The standalone experiment retains the original
Newton-derived source and uses a separate pinned environment, leaving production
dependency pins intact. The iteration counts above reproduce the experiment
setups; they are not universal accuracy or stability settings.

Before merge, run the full suite from `numerical_sim/`:

```bash
I4H_DATA="$PWD/data" uv run pytest tests/runtime tests/packages -q
```

The shared opt-in solver change also needs eager/CUDA-graph equivalence, finite
state, masked reset, environment isolation and topology-deletion checks. The
static-energy equilibrium regression is included, but was not run for this
port. Retain the previous coupled-probe failures/baselines until that qualification
has been repeated; a changed XPBD equilibrium changes those results.

The standalone prototype needs a separate port/review before participating in
i4h's reset, contact, cutting or live material/mesh contracts. Its private Newton
imports intentionally enforce the historical version. Original experiments
observed free-body float32 drift and residual settling jitter. No historical
solver measurements are promoted to a current-release validation claim.
