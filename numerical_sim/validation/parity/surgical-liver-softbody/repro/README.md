# Reproducing the liver PBD comparison

Run from `numerical_sim/` with CUDA and the locked environment, including the
VTU loader (`uv sync --locked --extra vtu`). Set `I4H_DATA` to the production
asset directory. The calibration isolates liver deformation by omitting the
probe and contact systems.

```bash
export I4H_DATA="$PWD/data"
study=validation/parity/surgical-liver-softbody/repro

# Three independent fits; outputs must be new directories.
uv run --locked --extra vtu python "$study/scripts/calibrate_pbd.py" --reference vbd \
  --substeps 8 --iterations 8 --out /tmp/liver-fit-vbd
uv run --locked --extra vtu python "$study/scripts/calibrate_pbd.py" --reference febio \
  --substeps 8 --iterations 8 --out /tmp/liver-fit-febio
uv run --locked --extra vtu python "$study/scripts/calibrate_pbd.py" --reference sofa \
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

Exit 0 requires all nine states to settle and meet the four
[historical regression limits](../REPORT.md#historical-regression-limits).
Exit 1 records a completed comparison that failed those requirements. Invalid
inputs or nonfinite states stop the run with an error. Reaching a time cap does
not count as convergence. Nonfinite candidates are not silently discarded.
The same gain pair must be used for all states of a reference. Inspect the
best pair, extend the grid as appropriate, and copy its gains into the liver
part of a case with the **same mesh, units, mass, damping and solver schedule**.
Default particle damping 0.97 scales i4h gravity by 0.97; this load bias is part
of the fixed calibration setup. These are engineering comparisons rather than
anatomical validation. The eight translations are independent loading cases,
not a uniform strain sweep; use these exact loading states for PHYS-SUR-F05.

## Recorded comparisons

The [report](../REPORT.md) uses i4h revision `82fbc97` with the Newton
coordinate check below. The three fits ran sequentially on an NVIDIA RTX PRO
6000 Blackwell Workstation Edition with Warp 1.19.0, NumPy 2.4.6 and Newton
1.9.0 installed. The archived VBD reference used Newton 1.6.1.

The [i4h results](../raw/) include a calibration record and nine sets of
selected marker positions for each reference. The two local asset paths in
each calibration record use the portable `${DATA}` prefix. The
[per-state CSV](../raw/liver-parity-by-state.csv) lists the selected gains,
errors and settling motion. The [summary CSV](../raw/liver-parity-summary.csv)
identifies the worst state for each metric over all states, the calibration
subset and the held-out subset.

### Redrawing the figures

The [rendering script](scripts/render_setup.py) uses saved positions to draw
the [animation](../figures/liver-protocol.gif), [setup diagram](../figures/liver-setup.png)
and [four solver views](../figures/liver-solver-views.png). It extracts the
3,968 boundary triangles from the tetrahedral mesh and checks their vertices
against the 1,986 surface markers.
Run from `numerical_sim/` without rerunning the simulations.

```bash
uv run --no-project --with matplotlib python validation/parity/surgical-liver-softbody/repro/scripts/render_setup.py
```

The script reads `test_6.npz` from [the i4h run](../raw/vbd/) and each
[reference](results/). It takes gravity equilibrium from `x_settled` for
i4h, Newton VBD and SOFA, and from `test_0.npz` for FEBio. Each triangle’s
colour in the four solver views gives the mean of its three vertices’
3D displacement magnitudes. The views use the same camera and show the
deformation at its original scale.

For the animation, the script linearly interpolates each i4h marker between
the rest, gravity and loaded positions. Playback timing is illustrative.
The last frame colours the i4h surface by the mean 3D position error at each
triangle’s vertices. It calculates the RMS and maximum errors directly from
all 1,986 saved i4h and Newton VBD marker pairs for patch 6.

To redraw the [heatmap](../figures/liver-parity.png) from the per-state CSV,
run the [plotting script](scripts/plot_results.py) from `numerical_sim/`.
Each metric’s colour scale runs from zero to its largest recorded error
across all three references and all applicable states.

```bash
uv run --no-project --with matplotlib python validation/parity/surgical-liver-softbody/repro/scripts/plot_results.py
```

### Newton rest coordinates

The [Newton driver](scripts/newton_run.py) spaces liver copies 0.5 m apart
along x. It stores world positions in single precision and subtracts each
offset in double precision on export. The round trip changed some starting
coordinates by up to 0.000238 mm, exceeding the original 0.0001 mm check.

For the VBD reference, the [calibration script](scripts/calibrate_pbd.py)
applies the same conversion to the i4h rest coordinates and requires all
1,986 transformed markers to be distinct and match the archived markers
exactly in their original order. Only the starting coordinates undergo this
check. The error calculations use the original final and gravity-equilibrium
positions. The FEBio and SOFA checks and all historical regression limits are unchanged.

## Frozen references and regeneration

`data/liver_ref_h12.npz` and `data/protocol.json` specify the mesh and experiment.
The script checks the shipped `liver_h12` rest geometry and surface pins against
them. `data/liver_info.json` gives the transform and full pin sphere, including
interior fixed nodes. Reference arrays preserve the 1,986 original surface
markers. FEBio/SOFA are static; VBD is sampled after dynamic settling.

[`MANIFEST.json`](MANIFEST.json) records the source and packaged hashes for
the 27 archived reference states in [results/](results/). The reported fits
used these arrays directly. The commands below generate new references if
you need to compare with another solver version.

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
