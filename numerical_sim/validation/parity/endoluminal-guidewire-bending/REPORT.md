---
kind: parity
domain: endoluminal
status: current
summary: Three-point bend force of 15 guidewire and catheter shafts in i4h, SOFA and Newton VBD for the same inputs; i4h within 0.42% of SOFA.
---

# Guidewire and catheter shaft bending: i4h, SOFA and Newton VBD

This study compares solvers with each other. The Harrison et al. (2011) guidewire slopes and the Imperial catheter modulus set the inputs, so it measures agreement among the three solvers on the same inputs, not agreement with a physical measurement.

Table reruns use the
[published-table reproduction criterion](../../accuracy/endoluminal-catheter-guidewire/repro/README.md#published-table-reproduction-criterion):
each i4h, SOFA and archived Newton VBD force must round to the published value
at three decimal places in N; a regenerated Newton VBD force must be within 0.5%
of the archived one. This defines agreement at reporting precision, not a
measured numerical repeatability bound or a full-trace equivalence requirement.

The results table and discussion are in the [catheter and guidewire report](../../accuracy/endoluminal-catheter-guidewire/REPORT.md). The data and scripts live with that study because the two share one harness (`harrison_inputs.py`, `guidewire_solver_bench.py`):

![Reporting-point shaft forces for i4h RodDirect, SOFA and Newton VBD.](../../accuracy/endoluminal-catheter-guidewire/figures/shaft-solver-comparison.png)

*Rounded values from the linked report table: guidewires at 4.407 mm displacement,
catheters at 4 mm. This is a solver comparison for matched material inputs.*

| What | Where |
| --- | --- |
| i4h results | [`repro/harrison_i4h/`](../../accuracy/endoluminal-catheter-guidewire/repro/harrison_i4h/) |
| SOFA results and launcher | [`repro/harrison_sofa/`](../../accuracy/endoluminal-catheter-guidewire/repro/harrison_sofa/) |
| Newton VBD results and launcher | [`repro/harrison_vbd/`](../../accuracy/endoluminal-catheter-guidewire/repro/harrison_vbd/) |
| XPBD results | [`repro/xpbd/`](../../accuracy/endoluminal-catheter-guidewire/repro/xpbd/) |
| Three-way comparison | [`compare_harrison_backends.py`](../../accuracy/endoluminal-catheter-guidewire/repro/compare_harrison_backends.py) |
| Reproduction commands | [`repro/README.md`](../../accuracy/endoluminal-catheter-guidewire/repro/README.md) |
