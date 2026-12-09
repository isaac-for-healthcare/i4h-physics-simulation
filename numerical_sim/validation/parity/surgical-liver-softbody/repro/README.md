# Liver PBD calibration sample

Run from `numerical_sim/` after the normal locked environment setup. Set
`I4H_DATA` to the production assets. The script runs only liver deformation;
it omits the probe and contact systems to match the reference problem.

```bash
export I4H_DATA="$PWD/data"
study=validation/parity/surgical-liver-softbody/repro

# Three independent fits; outputs must be new directories.
uv run python "$study/scripts/calibrate_pbd.py" --reference vbd \
  --substeps 8 --iterations 8 --out /tmp/liver-fit-vbd
uv run python "$study/scripts/calibrate_pbd.py" --reference febio \
  --substeps 8 --iterations 8 --out /tmp/liver-fit-febio
uv run python "$study/scripts/calibrate_pbd.py" --reference sofa \
  --substeps 8 --iterations 8 --out /tmp/liver-fit-sofa
```

Defaults search `spring=0.5,1,1.5` and `volume=0.1,0.5,1`; use `--spring` and
`--volume` with comma-separated values to refine the grid manually. Every pair
runs nine independent environments. The objective on states 0–4 is mean relative
RMS position error plus mean relative RMS patch-increment error; relative means
normalised by the reference RMS displacement. Settled fits rank before unsettled
fits. Held-out states 5–8 do not select parameters. `calibration.json` records
the candidate scores, selected gains, per-state verdicts, reference hashes,
commit, dependency versions, settings and settling durations. NPZ files export
rest, gravity-equilibrium and final marker positions in metres, row i = marker i.

Exit 0 requires all nine states to settle and meet the report's four limits;
exit 1 records a completed comparison that failed those requirements. Invalid
inputs or nonfinite states stop the run with an error. Reaching a time cap does
not count as convergence. Nonfinite candidates are not silently discarded.
The same gain pair must be used for all states of a reference. Inspect the
best pair, extend the grid as appropriate, and copy its gains into the liver
part of a case with the **same mesh, units, mass, damping and solver schedule**.
Default particle damping 0.97 scales i4h gravity by 0.97; this load bias is part
of the fixed calibration setup. These are engineering comparisons rather than
anatomical validation. The eight translations are independent loading cases,
not a uniform strain sweep; use these exact loading states for PHYS-SUR-F05.

## Frozen references and regeneration

`data/liver_ref_h12.npz` and `data/protocol.json` specify the mesh and experiment.
The script checks the shipped `liver_h12` rest geometry and surface pins against
them. `data/liver_info.json` gives the transform and full pin sphere, including
interior fixed nodes. Reference arrays preserve the 1,986 original surface
markers. FEBio/SOFA are static; VBD is sampled after dynamic settling.

`MANIFEST.json` records source and packaged hashes for the archived references.
No experimental or i4h solver measurement arrays are included. The reference
versions are historical; regenerate before claiming parity with another version.
Commands below are samples, not current-release runs performed for this report.

```bash
# Current repository Newton, using the same inputs; retains config/version data.
uv run python "$study/scripts/newton_run.py" vbd \
  --substeps 20 --iterations 40 --tag rerun

# FEBio 4.12; Python needs numpy and meshio, FEBio is installed separately.
export FEBIO_BIN=/absolute/path/to/febio4
python "$study/scripts/febio_run.py" neohookean \
  --mesh data/liver_ref_h12.npz --tag rerun

# Use a Python environment with SOFA v25.12 and SofaPython3 configured.
python "$study/scripts/sofa_run.py" neohookean \
  --mesh data/liver_ref_h12.npz --tag rerun --n-load 40
```

New results use distinct `results/*_rerun/` directories. Review them before
replacing frozen references and updating `MANIFEST.json`. FEBio logs must show
NORMAL TERMINATION; its `const` body load uses the archived driver's negated
gravity convention. SOFA retries nonfinite solves with smaller increments;
finite coordinates alone do not prove nonlinear convergence—retain solver logs.
Newton references must retain their settling residuals and version metadata.
Do not overwrite reference files during gain fitting. Reference regeneration
is deliberately separate from calibration and can change the fitted values.
