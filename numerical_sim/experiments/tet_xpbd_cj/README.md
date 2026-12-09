# Experimental i4h distance/volume XPBD: consistent Jacobi

The production `Tet` class on this draft branch uses a consistent Jacobi update
when `model: xpbd` is selected. Each constraint's multiplier increment is scaled
by `relaxation / maximum active constraints at its particles`; the identical
scaled increment produces the positional correction. Corrections are summed.
The former implementation took a full multiplier step but averaged positions,
which changed the equilibrium. Active incidence is recounted each substep, so
tet/edge deletion is reflected. Scratch is overwritten before use after reset.

Default `model: pbd` and its gains/averaged update are retained. The new
structural `tet.relaxation` defaults to 4.0 and requires a positive finite value.
Do not treat that default as a stability guarantee on arbitrary geometry.
The current volume cutoff and storage declarations are retained by the port.

From `numerical_sim/`, use the normal pinned repository environment and assets:

```bash
export I4H_DATA="$PWD/data"
uv run python experiments/tet_xpbd_cj/scripts/i4h_run.py \
  --model xpbd --substeps 8 --iterations 64 --relaxation 4 \
  --mesh data/liver_ref_h12.npz --tag cj_s8i64
```

The driver maps literature E/nu to edge and volume stiffness, without fitting,
and writes `results/i4h_cj_s8i64/` inside this experiment. It retains all nine
loading states, original surface marker IDs and settling residuals. It requires
`meshio` for the bundled NPZ-to-VTU conversion (`uv sync --extra vtu` in the
repository environment). This is an edge/volume energy, distinct from the
neo-Hookean prototype in [the adjacent experiment](../xpbd_neohookean/README.md).

The original static-equilibrium regression was ported alongside the current
volume-cutoff regressions. Runtime tests and liver experiments have not been
rerun for this draft. Full runtime/package tests and eager/CUDA-graph, reset,
environment-isolation and topology-deletion qualification are required before
merge; historical experiment success is not current integration acceptance.
