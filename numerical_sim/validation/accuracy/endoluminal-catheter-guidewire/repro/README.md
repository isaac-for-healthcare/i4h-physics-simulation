# Reproducing catheter and guidewire validation

These scripts use the workspace RodDirect solver to reproduce the
[CT phantom comparison](../REPORT.md) and the
[shaft bending parity study](../../../parity/endoluminal-guidewire-bending/REPORT.md). The shared directory includes experimental inputs, reference geometry, saved
predictions and three-dimensional error metrics. Run the commands below from
`numerical_sim/`. The plotting script saves the shaft comparison figure with
the parity report.

## Published-table reproduction criterion

For NVBug 7198269, a rerun reproduces a published table when **every reported
output rounds to the same value at the table's displayed decimal precision**.
This is a reporting criterion, not a measured repeatability bound, a numerical
accuracy tolerance, or a full-trace equivalence claim. One output is compared
differently: a regenerated Newton VBD force, described under
[Regenerated Newton VBD forces](#regenerated-newton-vbd-forces).

| Reported output | Decimal places | Reporting increment | Half increment |
| --- | ---: | ---: | ---: |
| Shaft force, N (i4h, SOFA and the archived Newton VBD curves) | 3 | 0.001 N | 0.0005 N |
| Elastrat centreline RMS and tip error, mm | 2 | 0.01 mm | 0.005 mm |

Round to nearest with ties to even. For an unambiguous decimal comparison, use
`Decimal(str(value)).quantize(Decimal("0.001"), rounding=ROUND_HALF_EVEN)` for
forces and `Decimal("0.01")` for shape errors. Compare the result with the
published decimal value. For example, 2.6334 N reproduces 2.633 N; 2.6336 N does
not. At a tie, 2.6325 N rounds to 2.632 N and therefore fails that cell.
The half increments describe rounding bins around the printed numbers; they
are not extra error allowances added to the unrounded archived results.

Apply the criterion as follows:

1. Keep the published material inputs, mesh, registration, timestep, substeps,
   iterations and reporting displacements fixed. Use the documented dependency
   pins and record the source revision, device and execution mode of the rerun.
   Displacement and other input columns are prescribed settings, not outputs
   to vary within a rounding bin.
2. For shaft forces, use the coupled fixture's `force_N` in `comparison.csv` for
   i4h. Interpolate the archived or regenerated SOFA displacement/force curves
   and the archived Newton VBD curves at the same reporting displacement, as
   `rod_coupled_gpu/sweep.py` does. Compare each of the six published rows and
   all three solver force columns. Compare regenerated Newton VBD curves as
   described under [Regenerated Newton VBD forces](#regenerated-newton-vbd-forces).
3. For the Elastrat [centreline RMS](../REPORT.md#centreline-rms-error) and
   [tip position](../REPORT.md#tip-position-error) tables, compare both
   `rms_mm` and `tip_error_mm` at all three scan suffixes (1, 2 and 3).
   Use the [profiled guidewire results](elastrat/guidewires_profiled/results.csv)
   for the six guidewires and the [catheter results](elastrat/catheters/results.csv)
   for the three catheters. All 27 rows must be present, finite and have
   `matched=True`. Check all 54 values at two decimal places in millimetres.
   For the [stiffness comparison](../REPORT.md#influence-of-guidewire-stiffness-and-analysis-of-positional-errors),
   compare `tip_error_mm` at suffix 3 in the [uniform](elastrat/guidewires/results.csv)
   and profiled guidewire results. The profiled values already appear in the
   main tip table. The six additional uniform values use the same rounding
   rule. A complete `all` campaign includes 18 uniform-guidewire rows (45 total).
4. Report pass only when every required output cell matches. Report missing,
   nonfinite, unmatched or differently rounded values as failures, and a
   regenerated Newton VBD force outside its tolerance; do not replace the
   baseline or change the precision or the tolerance to make a rerun pass.

The reported solver-to-solver percentage differences and CT errors describe
the archived campaign; they are not rerun acceptance thresholds. Historical
statements about exact or sample-for-sample replay record a past observation.
They do not require a new platform to produce identical CSV bytes or arrays.
A table match alone does not qualify changed inputs, cross-device full traces,
mesh containment, or physical accuracy. The runners currently produce data;
this section defines the review criterion and does not add an automatic gate.
Preserve the committed baseline before rerunning commands that overwrite it.

### Regenerated Newton VBD forces

For NVBug 7241844: the report's Newton VBD column comes from the archive
`rod_coupled_gpu/reference_curves.npz`, and the archive stays the source of the
published values. Native Newton VBD runs on the GPU, and a rerun of the
[Newton VBD commands](#newton-vbd-and-xpbd) does not give the same forces on
every platform. A platform repeats its own forces on every rerun, but
platforms differ from each other by enough to change a force's third decimal.

A regenerated Newton VBD force must be within **0.5%** of the archived Newton VBD
force of the same shaft at the same reporting displacement:
`abs(regenerated / archived - 1) <= 0.005`. It is not required to round to the
published value. Interpolate both curves at the reporting displacement, as for
the other columns, and do not round before comparing.

The six archived Newton VBD table values were reproduced exactly on Linux x86_64
with an NVIDIA RTX PRO 5000 Blackwell GPU. On the other platforms tried (Linux
x86_64 with A40, L40, L40S and RTX 6000 Ada GPUs, and Linux aarch64 with GB300
and GB10), regenerated forces differed from the archive by up to 0.16% over the
15 shafts, so the tolerance is about three times the largest difference seen.
It bounds platform differences of the same commands and inputs. It is not a
solver accuracy claim, and it does not apply to SOFA or i4h, whose forces
reproduce at the table's three decimals.

## Environment and quick check

```bash
uv sync --locked --group dev
export BENCH_PYTHON="$PWD/.venv/bin/python"
V=validation/accuracy/endoluminal-catheter-guidewire/repro
"$BENCH_PYTHON" "$V/guidewire_solver_bench.py" --wire amplatz-extra-stiff --dt .016 --substeps 16 --stroke-mm .3 --output /tmp/amplatz-bend.csv
uv run --locked --with matplotlib python "$V/figures.py"
```

The figure command uses the two saved fine-step force traces, the coarse-step
baselines and saved phantom predictions. It produces both overview figures,
the nine instrument overlays and the
[Bentson and Amplatz y–z comparison](../figures/guidewire-tip-comparison-yz.png).
The silhouettes show the registered x–z projection. All reported distances
use three-dimensional coordinates.

For the y–z comparison, use `bentson3.npy` and `amplatz3.npy` in
`elastrat/phantom/references/` (CT, tip first) and `elastrat/guidewires_profiled/`
(simulation, tip last). Convert metres to millimetres. For Bentson, measure
60 mm along each centreline from the tip, interpolating linearly within the
segment that crosses 60 mm. Report the Euclidean distance from the tip to
that point. For both wires, take the absolute difference between corresponding
tip coordinates on each CT axis.

Regenerate the separate i4h/SOFA/Newton VBD reporting-point comparison from the
rounded values in the [shaft bending table](../../../parity/endoluminal-guidewire-bending/REPORT.md#shaft-bending) without running a simulation:

```bash
uv run --locked --with matplotlib python "$V/plot_shaft_comparison.py"
```

This produces the [shaft comparison figure](../../../parity/endoluminal-guidewire-bending/figures/shaft-solver-comparison.png). The historical
`guidewire-bending.png` compares i4h traces with Harrison's digitized points;
it is a different figure.

## i4h guidewire bending

```bash
"$BENCH_PYTHON" "$V/harrison_i4h/run.py" --jobs 4
uv run --locked --with matplotlib python "$V/harrison_i4h/analyze.py"
"$BENCH_PYTHON" "$V/harrison_i4h/baseline_1ms.py"
"$BENCH_PYTHON" "$V/harrison_i4h/1ms_stiffness_sweep/calibrate.py"
```

The first campaign runs the 11 Harrison shafts across timestep, mesh, damping and force-control configurations. The analyzer reconstructs the digitized points from saved figure-pixel coordinates. The second campaign runs 16 substeps per 16 ms frame. The sweep uses these traces to fit EI multipliers, then reruns the fitted inputs. See [fine-step results](harrison_i4h/summary.csv), [1 ms results](harrison_i4h/16ms_16substeps/comparison.csv) and [verified fits](harrison_i4h/1ms_stiffness_sweep/verified_fits.csv).

## Coupled i4h three-point bend on CPU and CUDA

The [coupled fixture](rod_coupled_gpu/README.md) runs all 15 prescribed-displacement
cases at a 1 ms substep and compares them with the archived SOFA and Newton VBD
curves. It solves the sliding-guide and nose reactions together with RodDirect's
internal constraints. The original split-projection benchmark remains the
reference for the historical measurements in the report.

## SOFA and Newton comparisons

Export `SOFA_ROOT` to the SOFA 25.12 installation directory containing `lib/` and `plugins/SofaPython3/` for Python 3.12. Export `NEWTON_ROOT` to a Newton v1.8.0 source checkout at commit `425db81f01e402b51f96f560e154d529d645c6de`. Native VBD and XPBD use a CUDA device. The launchers put these packages on the path only for the relevant subprocess. i4h continues to use the workspace’s locked Newton dependency.

### Platform support

For NVBug 7234008: the SOFA commands need **Linux x86_64**. The
[SOFA v25.12.00 release](https://github.com/sofa-framework/sofa/releases/tag/v25.12.00)
provides binaries for Linux x86_64 (Python 3.10 and 3.12), macOS and Windows,
and none for Linux aarch64. On DGX Spark and DGX Station there is therefore no
release to export as `SOFA_ROOT`, and `harrison_sofa/run.sh` stops at its
`SOFA_ROOT` check. A source build of SOFA for aarch64 was not tried for this
campaign.

The Newton VBD and XPBD commands need only `NEWTON_ROOT` and a CUDA device.
They and every other section of this page run on Linux x86_64 and aarch64.
On aarch64, use the committed SOFA results in place of the x86_64-only commands:

| x86_64-only command | Committed SOFA result |
| --- | --- |
| `harrison_sofa/run.sh`, with and without `--force-control`, and `compare_harrison_backends.py` | [SOFA summary](harrison_sofa/summary.csv) for the 11 Harrison shafts |
| `imperial/catheter_bending/run.py` and `analyze.py` | [Catheter forces](imperial/catheter_bending/summary.csv) for SOFA, Newton VBD and i4h |
| Recreating the [coupled fixture](rod_coupled_gpu/README.md) reference archive | `rod_coupled_gpu/reference_curves.npz`, the SOFA 25.12 and Newton VBD curves behind the report's shaft table; the coupled sweep reads it on either architecture |

The [published-table reproduction criterion](#published-table-reproduction-criterion)
accepts the archived SOFA and VBD curves for the shaft table, so the table can
be checked on aarch64. Only regenerating the SOFA traces needs x86_64. Newton
VBD curves regenerated on either architecture are compared with the archive
within the [stated tolerance](#regenerated-newton-vbd-forces).

### Newton VBD and XPBD

Linux x86_64 and aarch64:

```bash
"$V/harrison_vbd/run.sh"
"$V/harrison_vbd/run.sh" --iterations 32 --output "$V/harrison_vbd/refinement_32_iterations"
"$V/harrison_vbd/run.sh" --force-control
for n in 8 32; do
  PYTHONPATH="$NEWTON_ROOT" "$BENCH_PYTHON" "$V/xpbd/bench.py" --iterations "$n" --output "$V/xpbd/xpbd$n.csv"
done
"$BENCH_PYTHON" "$V/xpbd/summarize.py"
```

### SOFA, backend comparison and catheter shafts

Linux x86_64 only. Run these after the Newton VBD commands: the backend
comparison reads the traces of both backends, and the catheter runner runs
SOFA, Newton VBD and i4h.

```bash
"$V/harrison_sofa/run.sh"
"$V/harrison_sofa/run.sh" --force-control
uv run --locked --with matplotlib python "$V/compare_harrison_backends.py"
"$BENCH_PYTHON" "$V/imperial/catheter_bending/run.py"
"$BENCH_PYTHON" "$V/imperial/catheter_bending/analyze.py"
```

The native cable uses VBD. The XPBD script first checks that the pinned solver rejects native rod joints, then runs the separate D6 articulated model on all four catheters. Compare [catheter forces](imperial/catheter_bending/summary.csv) and [XPBD results](xpbd/summary.csv).

## Elastrat phantom

The public worktree uses `cap_open_ends: false` in the Elastrat fixture to
preserve the original open query mesh. With that option, the public replay
reproduced all 45 archived centrelines and comparison rows exactly. This is a
historical observation; new table reruns use the
[published-table reproduction criterion](#published-table-reproduction-criterion).

```bash
"$BENCH_PYTHON" "$V/imperial/shaft_inputs.py"
"$BENCH_PYTHON" "$V/elastrat/run.py" all
"$BENCH_PYTHON" "$V/elastrat/check_lumen.py"
uv run --locked --with matplotlib python "$V/figures.py"
```

The headless runner generates case YAMLs and per-edge material presets, loads them through i4h-endoluminal and measures each scan at its own inserted length.
Profiled guidewire presets are validated and applied through i4h-physics; the standalone simulator and its viewer dependencies are not required.
Use `catheters`, `guidewires` (uniform straight shafts) or `guidewires_profiled` in place of `all` for a subset.
The catheter cases use the saved [310 mm station inputs](imperial/catheter_bending/inputs.csv), regenerated by the catheter bending runner.
Compare [catheter](elastrat/catheters/results.csv), [uniform guidewire](elastrat/guidewires/results.csv) and [profiled guidewire](elastrat/guidewires_profiled/results.csv) results.
Each folder also has the saved rod centrelines (metres, root to tip) and closest-face lumen diagnostic.

## Experimental inputs and provenance

Rebuild the 676 station measurements and the 388 Cook P1 force samples from the [two original workbooks and Figure 4](imperial/sources/) with the command below. The archive names were `Final result for catheter bending test.xls` and `Guidewire bending test results.xls`. The P1 curve records tester travel in mm and force in N.

```bash
uv run --locked --with xlrd --with pillow python "$V/imperial/extract_inputs.py"
```

| Input | Source and interpretation |
| --- | --- |
| Harrison bending targets | Published slopes in N/mm and standard deviations from Harrison et al. (2011). Larger-bend points come from Figure 2 and use the common onset estimate described in the report. |
| [Imperial modulus profiles](imperial/measured/flexural_modulus_profiles_SI.csv) | 514 guidewire and 162 catheter station measurements extracted from the Imperial guidewire and catheter bending workbooks. Distance from distal tip in metres and effective flexural modulus in Pa. |
| [Cook Straight P1](imperial/digitized/digitized_P1.csv) | Digitized tester travel and force from the Imperial guidewire bending figure. Linear regression over 2–5 mm with a 40 mm support span sets Cook’s shaft EI. Other wire rigidities use relative shaft-average modulus with a common effective section. |
| [CT centrelines](elastrat/phantom/references/) and [surface](elastrat/phantom/phantom.usdc) | Imperial Elastrat archive. The 27 NPY files contain original samples in metres, distal tip first. The mesh contains the inward-wound open phantom surface. Scan registration is common to every run. Depth suffixes 1–3 denote iliac bifurcation, aortic bifurcation and left renal origin. |

Source campaign: `korzen-nv/i4h-vascular`, revision `01831f0da4646d5bbc6ae45f86d23e6b1ad3a287`, report `CATH_GDWR_VALIDATION.md`. The original i4h campaign used revision `f772f330` with Warp 1.17.0. Harrison fixture results depend on numerical mass, mesh, substep and solver configuration. The CT comparison also depends on the assumed inlet, roll and frictionless contact.
