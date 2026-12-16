# Validation

i4h is well suited to **healthcare robot learning**. With [Isaac Lab](../isaaclab/README.md#train-and-evaluate),
you can run many simulations in parallel to train and evaluate policies for tasks such as steering a
catheter through the aorta or grasping tissue with a surgical instrument.

On one NVIDIA RTX PRO 6000 Blackwell GPU, i4h ran **64 catheter simulations at 95.7 frames/s each**
and **16 tissue simulations at 105 frames/s each**. Both exceeded the benchmark’s real-time
target of 60 frames/s.

In the [Isaac Lab ReachTarget task](performance/sofa-scaling/REPORT.md#isaac-lab-reachtarget-task-with-i4h),
i4h processed **15,577 policy steps/s across 1,024 environments**, including observations, rewards and resets.
The benchmark used a random policy to measure simulation throughput.

## How does i4h compare with Newton VBD and SOFA?

The [physics benchmark](performance/sofa-scaling/REPORT.md) ran 64 catheters in parallel without rendering.
We measured speed and how much each shaft segment stretched or compressed after two simulated seconds.

| Catheter solver | Frames/s per catheter | Mean segment length error |
| --- | ---: | ---: |
| i4h on GPU, one direct solve | 95.7 | 0.0135% |
| Newton VBD on GPU, 1 iteration | 651.4 | 18.1209% |
| Newton VBD on GPU, 128 iterations | 42.6 | 0.0212% |
| SOFA on CPU | 2.79 | No shape recorded |

One VBD iteration per substep was fastest, but the catheter shortened substantially.
At 128 iterations VBD preserved shaft length much better, and **i4h ran 2.25× as fast**.
See the [iteration study and catheter shapes](performance/sofa-scaling/REPORT.md#catheter-shape-comparison).

With **64 tissue simulations** and five instruments per scene, i4h ran at **30.4 frames/s** per environment,
VBD at **17.7** and SOFA at **0.27**. Both GPU solvers used eight iterations per substep.

Newton VBD used i4h controls and contact. SOFA used up to 24 CPU workers and its own physics models.
These timings do not establish equal physical accuracy.

## How closely does i4h match real instruments?

Researchers scanned six guidewires and three catheters inside an Elastrat vascular phantom at three
insertion depths. Across [27 comparisons with CT](accuracy/endoluminal-catheter-guidewire/REPORT.md),
the median root mean square (RMS) error along the inserted shaft was **2.66 mm**.
The median tip error was **6.08 mm**.

![Simulated and CT-measured paths of three instruments at the deepest insertion.](accuracy/endoluminal-catheter-guidewire/figures/phantom-insertion.png)

*Circles mark measured tips and crosses mark simulated tips. The Bentson guidewire (middle) illustrates
why tip placement needs a separate check. Its shaft RMS error was 5.21 mm, but its tip error reached 32.77 mm.*

## Where do the solvers agree or differ?

**Shaft bending.** Across [15 simulated shafts](parity/endoluminal-guidewire-bending/REPORT.md),
i4h bending forces differed by at most **0.42% from SOFA** and **0.54% from VBD** at the reported displacements.

**Liver deformation.** Across [nine loading states](parity/surgical-liver-softbody/REPORT.md),
i4h surface positions differed from FEBio, SOFA and VBD by **3.84–3.85 mm RMS** on average.
After subtracting each solver’s gravity deformation, the average difference in response to applied loads
fell to **0.803–0.815 mm RMS**.

If static liver shape matters, [compare the gravity results](parity/surgical-liver-softbody/REPORT.md#direct-solver-comparison).
VBD agreed more closely with FEBio than i4h did (**0.123 vs 3.764 mm RMS**).
VBD used 20 substeps and 40 iterations per substep, compared with 8 and 8 for i4h.
The study did not measure FEBio performance.

## Other validation results

| Question | Finding |
| --- | --- |
| [Does the catheter follow beam theory?](accuracy/endoluminal-rod-mechanics/REPORT.md) | The largest error was **0.175%** across 18 small-load extension, bending and twist cases. |
| [Does probe force change with timestep?](convergence/coupled-probe-xpbd/REPORT.md) | Halving the timestep changed mean normal force by at most **2.02%** with 128 tissue and contact iterations per substep. These offline settings await release verification. |
| [How repeatable is vessel motion?](repeatability/endoluminal-repeatability/REPORT.md) | Across ten runs per execution mode, regional peak displacement varied by up to **0.000465 scene units** within a mode. Sampled node positions differed by up to **0.00805 scene units**. |

## Reproduction and related checks

[Compare the current checkout with these results](COMPARISON.md) to see which scores improved or
regressed. Review the proposed changes before updating the reports and figures.

See the [coupled poke example and STAR verification status](../examples/coupled_poke/README.md)
and the [catheter comparison scripts](../scripts/parity/) with their [tolerances](../scripts/parity/catheter.py).

To add a study, create `<kind>/<domain>-<subject>/REPORT.md` with its kind, domain, status and summary,
then link it here. Use `accuracy`, `parity`, `convergence`, `repeatability` or `performance` for the kind.
