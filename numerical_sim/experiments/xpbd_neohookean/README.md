# Experimental stable neo-Hookean XPBD: coloured Gauss–Seidel

This standalone experiment preserves the November 2026 Newton 1.6.1 prototype.
It copies Newton's XPBD solver, replacing the tet path with stable neo-Hookean
constraints, greedy tet colouring and persistent per-substep multipliers. Each
colour has disjoint particles and updates positions in place. The other copied
Newton paths remain for source fidelity; this experiment exercises tets only.
Source file hashes and the exact Newton commit are in [SOURCE.json](SOURCE.json).
Newton's Apache-2.0 headers and [license](LICENSE) are retained. Import ordering
and a lint annotation were normalised for repository hooks.

The tet constraints are `C_H = det(F) − gamma` and `C_D = ||F||`, with
`lambda_NH = lambda + mu` and `gamma = 1 + mu/lambda_NH`. They use the same
stable neo-Hookean energy as VBD. The original source also carries Jacobi and
stock-kernel modes; the supplied runner explicitly selects `gauss_seidel`.

From `numerical_sim/`, use the **isolated** experiment environment:

```bash
experiment=experiments/xpbd_neohookean
uv run --project "$experiment" python "$experiment/run_liver.py" \
  --substeps 8 --iterations 8 --tag s8i8
```

This uses the bundled 12 mm liver mesh, pin sphere, material and nine-state
protocol. Particle contacts are disabled. Outputs, residuals, versions and
configuration go to `results/newton_xpbd_fixed_s8i8/` inside this experiment.
The script can capture a CUDA graph per frame; `--no-graph` selects eager mode.
The original per-colour solve is expensive at large iteration counts.

The prototype imports Newton private modules and is pinned to **Newton 1.6.1**
(commit `713fecdc41caf0c9d726f5c016939f36e66e3dff`). Importing it in the main
repository environment deliberately raises an error. It does not change the
production dependency pins or add a new `tet.model` selection. Porting it into
the current i4h lifecycle, contact, topology deletion, reset and storage
contracts remains review work. Free-body float32 drift and residual settling
jitter were observed in the original experiments. Historical accuracy results
do not qualify this copy on the current release.
