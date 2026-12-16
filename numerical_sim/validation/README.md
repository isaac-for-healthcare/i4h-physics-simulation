# Validation

i4h runs parallel simulations in [Isaac Lab](../isaaclab/README.md#train-and-evaluate)
for **healthcare robot learning**. We check accuracy against CT scans and beam theory,
then compare i4h with two other simulation tools.

- **[SOFA](https://github.com/sofa-framework/sofa)** is a medical simulation framework.
  We use its CPU-based beam and finite element models as independent references for
  instrument bending and tissue deformation. Under gravity, SOFA and FEBio predict nearly identical liver shapes.
- **[Newton VBD](https://newton-physics.github.io/newton/latest/solvers/vbd.html)** (Vertex Block Descent)
  is a GPU-accelerated solver that closely matches SOFA in the liver study. We vary its
  iteration count to measure the trade-off between speed and catheter stretch.

## Validation studies

| Type | Study | What we check |
| --- | --- | --- |
| Accuracy | [Catheters and guidewires](accuracy/endoluminal-catheter-guidewire/REPORT.md) | How closely do simulated shafts and tips match CT scans of real instruments at three insertion depths? |
| Accuracy | [Rod mechanics](accuracy/endoluminal-rod-mechanics/REPORT.md) | Does a catheter stretch, bend and twist as beam theory predicts? |
| Parity | [Three-point bending](parity/endoluminal-guidewire-bending/REPORT.md) | How much force does each solver predict when bending the same shaft? |
| Parity | [Liver deformation](parity/surgical-liver-softbody/REPORT.md) | How closely do i4h, VBD, SOFA and FEBio agree under gravity and applied loads? |
| Convergence | [Probe contact](convergence/coupled-probe-xpbd/REPORT.md) | How much does probe force change when we halve the timestep? |
| Repeatability | [Vessel motion](repeatability/endoluminal-repeatability/REPORT.md) | How much does aortic deformation vary when we repeat the same catheter motion? |
| Performance | [Speed and memory](performance/sofa-scaling/REPORT.md) | How do speed and memory use change as we run more catheter or tissue simulations in parallel? |

## How does i4h compare with Newton VBD and SOFA?

**Catheter speed.** With 64 catheters in parallel, i4h ran at **95.7 frames/s per catheter**,
compared with **42.6** for [VBD at 128 iterations per substep](performance/sofa-scaling/REPORT.md#how-many-vbd-iterations-does-the-catheter-need)
on the same GPU. SOFA ran at **2.79 frames/s** on 24 CPU cores using a different physics model.

**Shaft bending.** Across 15 shafts, i4h bending forces differed by at most **0.42% from SOFA**
and **0.54% from VBD** at the reported displacements.

**Liver shape.** Under [gravity alone](parity/surgical-liver-softbody/REPORT.md#direct-solver-comparison),
the root mean square difference from SOFA was **3.765 mm for i4h** and **0.123 mm for VBD**.
VBD used more substeps and iterations than i4h.

[Run the comparison script](COMPARISON.md) to compare your branch with the published results
and review proposed updates.
