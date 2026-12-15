# Validation

These studies measure accuracy against reference values, agreement with other simulators, numerical convergence, repeatability across runs and computational performance. Each study is a folder with a `REPORT.md` and, as needed, `figures/`, `repro/` and `raw/`. The front matter at the top of each `REPORT.md` gives its kind, domain, status and a one-line summary.

To add a study, create `<kind>/<domain>-<subject>/REPORT.md` and add a row here.

| Kind | Question |
| --- | --- |
| [accuracy](accuracy/) | Does the simulator match ground truth (measurements, CT, analytic values)? |
| [parity](parity/) | Does the simulator agree with another simulator on the same inputs? |
| [convergence](convergence/) | Do the results approach a stable value as the timestep decreases, the mesh gets finer or the solver runs more iterations? |
| [repeatability](repeatability/) | How consistent are repeated runs with the same inputs and settings? |
| [performance](performance/) | How fast is it, and how does it scale? |

## Studies

| Study | Kind | Domain | What it shows |
| --- | --- | --- | --- |
| [endoluminal-catheter-guidewire](accuracy/endoluminal-catheter-guidewire/REPORT.md) | accuracy | endoluminal | Catheter and guidewire centrelines in the Elastrat phantom against CT; per-instrument RMS and tip error. Figures in `figures/`. |
| [endoluminal-rod-mechanics](accuracy/endoluminal-rod-mechanics/REPORT.md) | accuracy | endoluminal | Catheter shaft extension, bending and twist compared with beam theory. Maximum response error was below 0.18% across 18 small-load configurations. |
| [endoluminal-guidewire-bending](parity/endoluminal-guidewire-bending/REPORT.md) | parity | endoluminal | Three-point bend force of 15 shafts in i4h, SOFA and Newton VBD; i4h within 0.42% of SOFA. Data in the [catheter and guidewire study](accuracy/endoluminal-catheter-guidewire/repro/). |
| [surgical-liver-softbody](parity/surgical-liver-softbody/REPORT.md) | parity | surgical | The default i4h PBD gains passed all nine liver loading states against each of Newton VBD, FEBio and SOFA, including four held-out loads per solver. |
| [coupled-probe-xpbd](convergence/coupled-probe-xpbd/REPORT.md) | convergence | coupling | With 128 tissue and contact iterations per substep, halving the timestep changed the mean normal force on the probe by at most 2.02%, within the 5% limit. |
| [endoluminal-repeatability](repeatability/endoluminal-repeatability/REPORT.md) | repeatability | endoluminal | Regional peak vessel displacement and sampled node positions across 10 runs with CUDA graphs and 10 with eager execution. |
| [sofa-scaling](performance/sofa-scaling/REPORT.md) | performance | endoluminal, surgical | i4h against SOFA throughput and frame rate versus parallel environments, aorta and gallbladder tissue. Charts in `figures/`. |

## Elsewhere

- [Coupled poke](../examples/coupled_poke/README.md): replacement STAR task and current validation status. Historical checks of the previous robot configuration do not qualify STAR.
- [Catheter parity scripts](../scripts/parity/): the harness that compares the workflow catheter rod with the i4h rod. Tolerances are defined in the [comparison implementation](../scripts/parity/catheter.py).
