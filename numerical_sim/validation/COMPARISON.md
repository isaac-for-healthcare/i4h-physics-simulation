# Compare a checkout with the published validation results

Run [compare.py](compare.py) from `numerical_sim/` to measure the current working tree,
including local source edits. It compares each selected study with the values in
this checkout’s reports and their saved measurement files. It builds candidate reports,
figures and evidence in a temporary directory. It never commits or pushes.

## Run a comparison

For a small CPU-only comparison, run the two endoluminal studies below. The phantom
uses the bundled CT data. The bending study uses the archived SOFA and Newton VBD
force curves.

```bash
uv run --locked --with matplotlib python validation/compare.py --only phantom bending --diff
```

For all seven studies, use the production assets, a CUDA device and an
[Isaac Lab environment](../isaaclab/README.md#isaac-lab-compatibility).
Set `LAB_PY` to that environment's Python executable or pass `--lab-python PATH`.
Set `I4H_DATA` if the assets are outside `numerical_sim/data/`.

```bash
uv run --locked --all-packages --extra coupled --extra vtu --group dev --with matplotlib \
  python validation/compare.py --diff
```

Before starting any simulations, the script checks the row labels in every selected
report against the [expected instruments, solver settings and measurements](_compare/tables.py).
It checks them again after generating each report. Missing, duplicated, renamed or
reordered rows stop the update, even with `--answer Y`. If the layout changes
intentionally, update the row definitions and the corresponding renderer together.

The studies run sequentially. The performance study includes batches of up to
4,096 environments and can require substantial GPU and host memory. Keep the
machine free of other heavy workloads for timing comparisons. If Isaac Lab
is unavailable, add `--skip-lab` to retain the earlier Isaac Lab measurements
while running all seven physics studies.

## Review or discard

The summary shows **Report**, **Current** and **Change** for each main metric.
Use `--details` for individual runs and configurations. Lower errors, run-to-run
differences, frame times and memory use score better. Higher frame rates,
throughput and pass counts score better. Each verdict compares values at the
precision shown in the console. A timing difference can reflect system load.
A better score does not imply that a physical accuracy or qualification limit was met.

Use `--diff` to inspect the proposed report and validation README changes before
the prompt. The script updates the result tables, measured claims, conclusions,
plots and supporting files for the selected studies. Setup descriptions,
experimental inputs, analytical equations, historical measurements, qualification
limits and reference solver data stay in place. Invisible Markdown comments mark
regenerated result paragraphs for later updates.

| Response | Effect |
| --- | --- |
| `Y` | Replace the reviewed results in the working tree. Inspect the resulting files with `git status` and `git diff`. |
| `N`, Enter or end of input | Discard the temporary directory and leave the reports and measurements alone. |
| `--answer Y`, `--default Y` or `--yes` | Apply automatically after all selected studies complete. |
| `--answer N`, `--default N` or `--no` | Print the comparison and discard the candidates without prompting. |

For example, compare the analytical beam cases on CUDA without applying changes.

```bash
uv run --locked --group dev python validation/compare.py --only rods --details --answer N
```

A measured failure can be reviewed and accepted as a new observation. A missing
dependency, incomplete run, invalid measurement or unrecognised report layout
blocks the whole update, including with `--answer Y`. The command returns a
nonzero status on such errors. A completed comparison can include worse scores
and still return zero. Applying results also checks for changes to the revision
and destination files since the comparison began.

## Coverage

| `--only` name | Measurements refreshed | Reference |
| --- | --- | --- |
| [phantom](accuracy/endoluminal-catheter-guidewire/REPORT.md) | 27 primary and 18 uniform-guidewire CT comparisons, containment and instrument overlays | Physical CT centrelines and tips |
| [rods](accuracy/endoluminal-rod-mechanics/REPORT.md) | 18 beam cases at two stiffness settings | Beam theory |
| [bending](parity/endoluminal-guidewire-bending/REPORT.md) | 15 coupled CPU bending traces, force differences and plot | Archived SOFA and VBD traces |
| [liver](parity/surgical-liver-softbody/REPORT.md) | Three fits, nine loading states per fit, gravity comparisons, maps and animation | Archived VBD, FEBio and SOFA positions |
| [probe](convergence/coupled-probe-xpbd/REPORT.md) | Five tissue/contact settings at two timesteps, equal-substep check, eight coupling checks and twelve CPU guard cases | Original 5% normal-force rule |
| [repeatability](repeatability/endoluminal-repeatability/REPORT.md) | Ten fresh processes per execution mode, regional peaks and sampled node positions | Previous campaign and fixed regional peak criterion |
| [performance](performance/sofa-scaling/REPORT.md) | GPU catheter sweep, tissue timings, memory, plots and both Isaac Lab tasks unless excluded | Previous GPU measurements and fixed CPU SOFA timings |

The first bending comparison uses the two published upper bounds on force
differences, two curve RMS differences and six individual force rows. The script
rounds force bounds up to the next hundredth of a percentage point so they
cover every shaft. Accepting a run saves all 15 shafts for later comparisons.

The catheter summary shows i4h and VBD at 128 iterations per substep. The
scaling plots also show the saved SOFA timings. The
[iteration study](performance/sofa-scaling/REPORT.md#how-many-vbd-iterations-does-the-catheter-need)
and `--details` retain the full sweep, including one iteration. The tissue comparison
uses eight iterations per substep for both GPU solvers.

The performance study uses the current i4h adapter and controls for VBD. It reuses
the [SOFA tissue measurements](performance/sofa-scaling/raw/sofa-tissue.json).
To refresh those timings, follow the [benchmark instructions](performance/sofa-scaling/REPORT.md#reproduce-the-measurements)
and export a separate trajectory file for each batch size. The liver and shaft
parity studies use fixed VBD references.

Use the individual reports for commands that retain every intermediate file.
The comparison command keeps the evidence needed to support the selected
reports and discards temporary solver files when it exits.

## Related checks and new studies

See the [coupled poke example and STAR verification status](../examples/coupled_poke/README.md)
and the [catheter comparison scripts](../scripts/parity/) with their [tolerances](../scripts/parity/catheter.py).

To add a study, create `<kind>/<domain>-<subject>/REPORT.md` with its kind, domain,
status and summary. Link it in the [validation overview](README.md#validation-studies)
and register the report path in [PATHS](_compare/core.py), the runner in [STUDIES](compare.py)
and the expected row labels in [TABLES](_compare/tables.py).
