---
kind: performance
domain: endoluminal, surgical
status: current
summary: Frame rate, throughput and catheter shape for i4h, Newton VBD and SOFA, including a VBD iteration study and tissue benchmark.
---

# Performance of catheter and tissue simulations

**On one NVIDIA RTX PRO 6000 Blackwell GPU, i4h advanced 64 catheters at 95.7 frames/s each.**
At 1,024 catheters, i4h sustained 31.4 frames/s each. With five instruments interacting with
gallbladder tissue, i4h ran at 105 frames/s per environment at a batch of 16 and 30.4 at a batch of 64.
These timings cover physics alone. The [Isaac Lab tasks](#isaac-lab-tasks-and-memory) also include
observations, rewards and resets.

## Key results

**Catheter navigation in 64 parallel environments.** Each environment advances the same enlarged
aorta scene at a different insertion speed. The last two columns measure how much the 191 segments
of each catheter stretched or compressed relative to their initial lengths after two simulated seconds.

| Configuration | Frames/s per catheter | Mean segment error | Worst segment error |
| --- | ---: | ---: | ---: |
| i4h, one direct solve | 95.7 | 0.0135% | 3.81% |
| Newton VBD, 128 iterations | 42.6 | 0.0212% | 4.27% |
| SOFA, CPU | 2.79 | — | — |

At 64 catheters, **i4h delivered 2.25× the frame rate of Newton VBD** and had a lower mean
segment length error. The [iteration study](#how-many-vbd-iterations-does-the-catheter-need) explains why
we used 128 VBD iterations per substep and shows how the [catheter shape](#catheter-shape-comparison)
changed with the iteration count.

**Tissue manipulation in 64 parallel environments.** With eight iterations per substep for both GPU
solvers, i4h ran at **30.4 fps** per environment, Newton VBD at **17.7 fps** and the CPU SOFA
replica at **0.27 fps**. Across all tested batch sizes, i4h delivered 1.59–2.75× the throughput of
VBD in the [tissue benchmark](#results-for-tissue-and-instruments).

Newton’s Vertex Block Descent solver (VBD) runs on the GPU inside the [i4h benchmark](repro/vbd_backend.py) with i4h controls and contact.
SOFA uses up to 24 CPU workers and its own physics models. The SOFA runs did not save catheter shapes.
These comparisons measure the cost of each configuration. For accuracy against a physical catheter,
see the [CT phantom study](../../accuracy/endoluminal-catheter-guidewire/REPORT.md).

### How many environments keep up with real time?

Each frame advances 1/60 s in eight substeps. The two fps columns show the largest **tested** batch
meeting each target. A simulation at 60 fps keeps pace with real time. At 30 fps it runs at half speed.
The last column gives the highest total throughput, which can occur at a much lower frame rate per environment.

| Scene | Solver and work per substep | ≥60 fps | ≥30 fps | Peak throughput (env frames/s) |
| --- | --- | ---: | ---: | ---: |
| Catheter | i4h, direct | 64 | 1,024 | 93,233 at 4,096 |
| Catheter | Newton VBD, 128 iterations | None | 256 | 12,088 at 1,024 |
| Catheter | SOFA, CPU | None | None | 199 at 256 and 1,024 |
| Tissue | i4h, 8 iterations | 16 | 64 | 1,944 at 64 |
| Tissue | Newton VBD, 8 iterations | 16 | 16 | 1,131 at 64 |
| Tissue | SOFA, CPU | None | None | 21 at 64 |

![i4h throughput relative to VBD and SOFA by batch size, with 128 VBD iterations for catheters and eight for tissue](figures/speedup.svg)

*Above 1×, i4h processes more environment frames per second. Below 1×, the other configuration
processes more. Each point compares the same batch size. The panels use different logarithmic scales.*

## How to read the numbers

- **Environment** means one independent copy of the anatomy, instruments and physical state.
- **Frame time** is the time to advance one batch. **Frame rate** is 1,000 divided by the median batch time
  in milliseconds. At 60 fps the simulation keeps pace with real time.
- **Throughput** is the total number of environment frames per wall-clock second. The GPU runs use batch
  size divided by median step time. SOFA uses completed environment frames divided by elapsed wall time across
  workers. Its median frame time is the median of the slowest worker's time for each frame index. We use that median
  for the SOFA frame-rate column and charts. Aggregate throughput divided by batch size can differ.
- **Batch sizes** were 1, 4, 16, 64, 256, 1,024 and 4,096 on the GPU. SOFA used up to 24 CPU workers and
  stopped at 1,024 environments. A dash marks an unmeasured result. Ratios use the stored throughput values
  before display rounding.

## Catheter navigation in the aorta

### Catheter experiment

In the [catheter case](../../../endoluminal/src/i4h_endoluminal/cases/aorta_static.yaml), a thin flexible tube advances
from the leg artery up the aorta towards the heart. The simulator computes how the catheter stretches, bends and twists along its length, and keeps it inside the vessel by detecting
where it touches the vessel wall and pushing it back into the lumen. The vessel itself does not move. Each environment
pushes its catheter at its own constant speed (environment `e` of `E` at `0.25 (e + 1) / E` m/s) while slowly
twisting it back and forth and bending its tip. The catheter starts straight on its insertion guide. The vessel geometry
uses the enlarged scale of the source scene for all solvers. The dimensions below are simulation
coordinates. The separate CT phantom experiment uses physical dimensions.

The following i4h screenshots illustrate a separate viewer run. The timed catheter runs last 2 s including warm-up.

| Start (0 s) | Middle (1.9 s) | End (3.9 s) |
| --- | --- | --- |
| ![Catheter at the start](figures/aorta-start.png) | ![Catheter after 1.9 s](figures/aorta-middle.png) | ![Catheter after 3.9 s](figures/aorta-end.png) |

### Catheter scene size, per environment

| Component | Vertices | Triangles | Simulated nodes | Role |
| --- | --- | --- | --- | --- |
| Aorta with branches | 22,539 | 44,688 | none (static) | Vessel wall the catheter must stay inside; shared by all environments |
| Catheter | n/a | n/a | 192 nodes, 5 cm apart (9.55 m) | Cosserat rod: 191 stretch/shear segments and 191 bend/twist constraints; 2 cm radius, 1 kg per node |
| Insertion guide | n/a | n/a | none | Straight 6.35 m track that holds the catheter's proximal part |

### Catheter physics setup

| Setting | i4h | Newton VBD | SOFA replica |
| --- | --- | --- | --- |
| Rod | Cosserat rod with XPBD constraints | 192 bodies joined by 191 Newton rod joints | BeamAdapter Timoshenko beams |
| Per substep | One direct block-Thomas solve along the full rod | 128 internal sweeps over two body colors in the scaling comparison | Implicit Euler with a direct block-tridiagonal solve |
| Contact | Node projection inside the vessel, 9 cm search | Same i4h projection | Frictional line and point contact against triangles, 3 cm search |
| Control | Insertion, rotation, guide and tip bend | Same script, root, guide and bend targets | Insertion and rotation, no tip bend |
| Gravity | Off | Off | Off |

All GPU catheter runs use the same initial positions, 1 kg dynamic node masses, unit rotational inertia
and midpoint anchors. For VBD we used a finite stretch and shear penalty of 10⁹ N/m. We mapped the
i4h bend and twist coefficients to 1,250 and 12,500,000 N·m/rad using
the small-angle approximation for the vector part of the relative quaternion. These choices approximate
the rod constraints. We did not calibrate them for equal deflection.

### Catheter frame rate and throughput

**For interactive use, read the frame rate per catheter.** With 64 catheters, i4h took 10.44 ms
to advance the batch, within the 16.67 ms budget for real-time physics. VBD took 23.47 ms at
128 iterations per substep. SOFA took 357.80 ms on the CPU.

![Frames per second per catheter, with reference lines at 30 and 60 fps](figures/aorta-frame-rate.svg)

**Frames per second per catheter** at each batch size. VBD uses 128 iterations per substep.

| Environments | i4h | VBD, 128 iterations | SOFA |
| --- | ---: | ---: | ---: |
| 1 | 134.5 | 43.9 | 13.8 |
| 4 | 124.5 | 45.4 | 12.3 |
| 16 | 119.3 | 45.2 | 9.68 |
| 64 | 95.7 | 42.6 | 2.79 |
| 256 | 46.3 | 31.6 | 0.74 |
| 1,024 | 31.4 | 11.8 | 0.19 |
| 4,096 | 22.8 | 1.48 | — |

**For parallel data generation, read the total throughput.** At 4,096 environments, i4h processed
93,233 environment frames/s, **15.36× the throughput of VBD** at 128 iterations. SOFA throughput
leveled off near 200 environment frames/s as the 24 CPU cores filled.

![Total catheter throughput for i4h, VBD at 128 iterations and SOFA](figures/aorta-throughput.svg)

**Total environment frames per second** across the batch.

| Environments | i4h | VBD, 128 iterations | SOFA |
| --- | ---: | ---: | ---: |
| 1 | 134 | 43.9 | 13.7 |
| 4 | 498 | 182 | 50.0 |
| 16 | 1,909 | 723 | 164 |
| 64 | 6,128 | 2,727 | 191 |
| 256 | 11,840 | 8,102 | 199 |
| 1,024 | 32,150 | 12,088 | 199 |
| 4,096 | 93,233 | 6,071 | — |

**Median time in milliseconds** to advance the entire batch by one frame. Lower is faster.

| Environments | i4h | VBD, 128 iterations | SOFA |
| --- | ---: | ---: | ---: |
| 1 | 7.44 | 22.78 | 72.66 |
| 4 | 8.03 | 22.01 | 81.31 |
| 16 | 8.38 | 22.13 | 103.26 |
| 64 | 10.44 | 23.47 | 357.80 |
| 256 | 21.62 | 31.60 | 1,344.81 |
| 1,024 | 31.85 | 84.71 | 5,303.98 |
| 4,096 | 43.93 | 674.70 | — |

The full timing records include the 95th percentile for [i4h](raw/i4h-aorta.json),
[VBD at 128 iterations](raw/vbd128-aorta.json)
and [SOFA](raw/sofa-aorta.json). At 1,024 environments, SOFA used 52 GB of the workstation's
64 GB of host memory.

### How many VBD iterations does the catheter need?

We varied only the number of internal Newton VBD iterations per substep. Each substep still had one
guide update and one vessel contact projection. The controls, stiffness, timestep and starting shape
stayed fixed for each batch. We tested 23 VBD settings for one catheter and 19 for 64 catheters.

**64 catheters.** With [one VBD iteration per substep](raw/vbd-aorta.json), each catheter ran at
651.4 fps with 18.1209% mean segment length error. At 128 iterations, the rate fell to 42.6 fps
and the error fell to 0.0212%.

**Why show 128?** Of the powers of two tested, 128 was the first to bring mean segment error below
0.1% in both batches. We use it to illustrate the cost of reducing length error. Intermediate
counts sometimes performed better. With 64 catheters, 112 iterations gave a lower worst error
(0.53%) than either 128 iterations (4.27%) or i4h (3.81%), at 47.5 fps.

![Mean and worst segment errors and frame rate as VBD iterations increase for 64 catheters](figures/aorta-iterations-64.svg)

*The upper chart shows segment errors after two seconds. The lower chart shows the cost of increasing
the iteration count. Dashed lines mark the i4h results and the 60 fps target.*

#### Catheter shape comparison

All three GPU runs advanced the root of a single catheter by 0.50 m. With one VBD iteration, the shaft
shortened by **1.39 m** and the tip stayed close to the guide exit. At 128 iterations the projected
shape closely followed i4h, although the final tips were still 60.5 mm apart in the enlarged scene.

![Single catheter after two seconds, showing the guide exit above and all 191 segment lengths below](figures/aorta-centerlines.svg)

*The top panel shows a side view. Markers identify each tip. The lower panel uses 3D distances
along the entire shaft. The blue and dashed green lines nearly overlap at 50 mm.*

| Final measure for one catheter | [i4h](raw/i4h-centerline.json) | [VBD, 1 iteration](raw/vbd-centerline.json) | [VBD, 128 iterations](raw/vbd128-centerline.json) |
| --- | ---: | ---: | ---: |
| Total length, initially 9.55 m | 9.549 m | 8.163 m | 9.550 m |
| Mean segment error | 0.0103% | 14.5437% | 0.0350% |
| Worst segment error | 0.3255% | 89.9576% | 0.2314% |

For each segment we take the absolute difference between its final length and 50 mm, divide by 50 mm
and express the result as a percentage. The mean and maximum cover all segments in the batch at the
final frame. This measures how well the solver preserves shaft length. It cannot establish whether
the catheter follows the correct path or exerts realistic forces. SOFA simulated only the deployed part
of the shaft and its timing files contain no corresponding centerlines.

#### Single-catheter iteration results

**One catheter.** The lowest mean error for VBD was 0.0268% at 512 iterations, when frame rate fell to
12.3 fps. The smallest maximum error for VBD was 0.1272% at 112 iterations. No tested count matched or
improved on both i4h error measures for this single catheter.

| Solver per substep | Median ms/frame | Frames/s | Mean error | Worst error |
| --- | ---: | ---: | ---: | ---: |
| i4h, direct | 7.44 | 134.48 | 0.0103% | 0.3255% |
| VBD, 1 iteration | 1.24 | 805.58 | 14.5437% | 89.9576% |
| VBD, 32 iterations | 6.12 | 163.46 | 4.1023% | 44.7597% |
| VBD, 64 iterations | 11.42 | 87.57 | 2.7381% | 46.1000% |
| VBD, 88 iterations | 15.50 | 64.53 | 0.0423% | 0.1823% |
| VBD, 112 iterations | 19.93 | 50.18 | 0.0331% | 0.1272% |
| VBD, 128 iterations | 22.78 | 43.90 | 0.0350% | 0.2314% |
| VBD, 160 iterations | 27.10 | 36.90 | 1.4800% | 133.0388% |
| VBD, 192 iterations | 32.23 | 31.02 | 0.0354% | 0.1365% |
| VBD, 512 iterations | 81.05 | 12.34 | 0.0268% | 0.3825% |
| VBD, 4,096 iterations | 632.99 | 1.58 | 0.0337% | 0.9370% |

![Single-catheter iteration study from 1 to 4,096 VBD iterations against the i4h reference](figures/aorta-iterations-1.svg)

**More iterations did not consistently reduce error.** The tip doubled back at 160 iterations, even
though the total shaft length was 9.545 m, close to the 9.55 m starting length. At 128 and 192 iterations
the shaft remained close to the i4h centerline. Only final coordinates were saved, so these
views cannot tell us when the shapes diverged.

![Side and top views of the last 40 catheter nodes with 128, 160 and 192 Newton VBD iterations](figures/aorta-tip-shapes.svg)

*The dashed blue line shows i4h. The solid line shows VBD at [128](raw/vbd128-centerline.json),
[160](raw/vbd160-centerline.json) and [192](raw/vbd192-centerline.json) iterations. All panels
use the same enlarged scene coordinates.*

**Hypothesis.** The i4h direct solve couples the whole rod. A single VBD sweep updates local groups
of bodies, which may leave large length errors. The finite stretch penalty and interactions with the
guide and vessel wall may also affect the final shape. The study does not isolate these effects or
explain the fold at 160 iterations.

#### How often do large errors occur?

Across 4,096 catheters there are 782,336 segments. VBD at 128 iterations had fewer segments above
1% error than i4h, but four exceeded 10%. None exceeded 10% with i4h. Doubling VBD iterations
again roughly doubled the frame time and left a worst error above 50%.

| Solver per substep | Median ms/frame | Mean error | Worst error | Segments >1% | Segments >10% |
| --- | ---: | ---: | ---: | ---: | ---: |
| i4h, direct | 43.9 | 0.0136% | 4.59% | 478 | 0 |
| VBD, 1 iteration | 14.6 | 17.1221% | 252.86% | 480,991 | 279,053 |
| VBD, 128 iterations | 674.7 | 0.0208% | 52.86% | 106 | 4 |
| VBD, 256 iterations | 1,334.5 | 0.0215% | 53.97% | 139 | 2 |

![Number of segments at or above each percentage deviation across 4,096 environments](figures/aorta-segment-distribution.svg)

*Read up from an error on the horizontal axis to see how many segments reached it. The dot at
the end of each curve marks the worst error. Both axes use logarithmic scales. The curves use
[sampled ranks](raw/segment-ranks.csv) and the table counts every segment.*

The 1% and 10% cutoffs describe the distribution. We did not set an acceptance limit.
The [large-batch data](raw/large-batch.csv) include the worst segment location for each run.
The [complete iteration study](raw/catheter-sweep.csv) includes all 60 GPU runs, the 95th percentile of
segment error and the mean distance between corresponding i4h and VBD tips.

## Gallbladder tissue and instruments

### Tissue experiment

The liver, the fat around the gallbladder and the gallbladder itself are soft tissue, modelled as volumes made of
small tetrahedra. Gravity pulls the tissue down; it hangs from a region on the back of the liver, the three organs are
glued together where they touch, and the fat and gallbladder rest against the inside of the abdominal cavity. Five
laparoscopic instruments (grasper, hook, clip applier, scissors and suction tube) enter through fixed ports in the
abdominal wall and push into the tissue. Here every environment moves its instruments randomly within 0.5 units
of their starting poses.

- The **tissue and instruments** case includes the soft tissue, the hanging region, the
  connections between organs, cavity contact and instrument contact
  ([`chole_tissue.yaml`](repro/chole_tissue.yaml)). All three solvers run this case.
- The **full surgical scene** uses the shipped `chole_tet_med` case with grasping, cautery heating and
  burning fat, cutting, clipping and bleeding of the cystic artery and duct, tearing, blood and irrigation fluids,
  suction and smoke. Only i4h was measured for this task.

| | Start (0 s) | Middle | End |
| --- | --- | --- | --- |
| Tissue and instruments | ![Tissue scene at the start](figures/chole-tissue-start.jpg) | ![Tissue scene after 1.9 s](figures/chole-tissue-middle.jpg) | ![Tissue scene after 3.9 s](figures/chole-tissue-end.jpg) |
| Full surgical scene | ![Full scene at the start](figures/chole-full-start.jpg) | ![Full scene after 2.4 s](figures/chole-full-middle.jpg) | ![Full scene after 4.9 s](figures/chole-full-end.jpg) |

The screenshots come from the standalone viewer's scripted instrument motion (the middle and end frames are at
1.9 s and 3.9 s for the tissue scene, and at 2.4 s and 4.9 s for the full scene); the timed runs below use the
random motion described above.

### Tissue scene size, per environment

| Component | Vertices | Tetrahedra | Surface triangles | Role |
| --- | --- | --- | --- | --- |
| Liver | 1,986 | 6,653 | 3,968 | Stiffest tissue; 391 particles on its back rim hold the tissue up |
| Fat | 2,688 | 9,102 | 5,372 | Softest tissue; can be burnt, cut and torn in the full scene |
| Gallbladder | 938 | 3,068 | 1,872 | Carries the cystic artery (14 nodes) and duct (11 nodes) in the full scene |
| Tissue total | 5,612 particles | 18,823 | 11,212 | One soft body; 30,038 edges; 1,479 connectors glue fat to liver and gallbladder to fat |
| Abdominal cavity | 12,427 | n/a | 18,868 | Static wall the fat and gallbladder rest on; shared by all environments |
| Instruments (5) | 149,012 (render meshes) | n/a | 197,361 (render meshes) | Visual only; collisions use 408 spheres and 17 capsules |
| Blood and irrigation (full scene only) | 12,288 particle slots | n/a | n/a | 4,096 blood + 8,192 irrigation fluid particles |

### Tissue physics setup

| Setting | i4h | Newton VBD | SOFA replica |
| --- | --- | --- | --- |
| Elasticity | PBD edge and volume constraints | Neo-Hookean tetrahedra | Corotational finite elements |
| Per substep | Eight Jacobi sweeps | Eight VBD sweeps, each over eight vertex colors | Implicit Euler, 25 conjugate-gradient iterations |
| Hanging region | Soft attachment of 391 particles | Same i4h attachment | Springs to rest positions |
| Organ connections | 1,479 particle-to-triangle connectors | Same i4h connectors | Three barycentrically weighted springs per connector |
| Cavity contact | Fat and gallbladder particles projected out of the cavity | Same i4h projection | Penalty contact against cavity triangles |
| Instrument contact | 408 spheres and 17 capsules | Same i4h collision proxies | 408 spheres replaying the recorded motions |
| Gravity | −9.81 m/s² | −9.81 m/s² | −9.81 m/s² |

The [tissue case](repro/chole_tissue.yaml) uses the [default PBD model](../../../physics/src/i4h_physics/systems/mechanics/tet.py). Edge stiffness factors are
1.0, 0.1 and 0.8 for liver, fat and gallbladder. Volume factors are 1.0, 0.1 and 0.1.
VBD and SOFA use Young's moduli of 200, 20 and 160 kPa respectively and Poisson's ratio 0.45.
Their constitutive laws differ. The original SOFA study measured 0.23 m mean displacement under gravity
against 0.22 m for i4h. We did not repeat that calibration for VBD.

### Results for tissue and instruments

Both GPU solvers used eight iterations per substep for tissue. The tissue timings
cover the instruments and tissue physics.
The [full Isaac Lab task](#full-surgical-scene-in-isaac-lab-with-i4h) also includes cutting and fluids.

![Total throughput for the three tissue configurations](figures/tissue-throughput.svg)

**Total throughput** in environment frames per second. Higher is faster.

| Environments | i4h | Newton VBD | SOFA | i4h / VBD | i4h / SOFA |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 470 | 171 | 2.46 | 2.75× | 191.08× |
| 4 | 1,040 | 565 | 8.58 | 1.84× | 121.16× |
| 16 | 1,686 | 1,062 | 20.04 | 1.59× | 84.11× |
| 64 | 1,944 | 1,131 | 21.13 | 1.72× | 91.98× |
| 256 | 1,870 | 941 | 21.11 | 1.99× | 88.59× |
| 1,024 | 1,785 | 919 | 20.96 | 1.94× | 85.18× |
| 4,096 | 1,761 | 902 | — | 1.95× | — |

![Frame rate per tissue environment at each batch size](figures/tissue-frame-rate.svg)

**Median batch time and per-environment frame rate.** A batch advances every environment by one frame.

| Environments | i4h ms | VBD ms | SOFA ms | i4h fps | VBD fps | SOFA fps |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.13 | 5.84 | 404.85 | 470 | 171 | 2.47 |
| 4 | 3.85 | 7.08 | 468.85 | 260 | 141 | 2.13 |
| 16 | 9.49 | 15.06 | 920.81 | 105 | 66.4 | 1.09 |
| 64 | 32.93 | 56.59 | 3,658.08 | 30.4 | 17.7 | 0.27 |
| 256 | 136.88 | 272.02 | 13,590.34 | 7.31 | 3.68 | 0.07 |
| 1,024 | 573.52 | 1,113.67 | 53,218.99 | 1.74 | 0.90 | 0.02 |
| 4,096 | 2,325.75 | 4,539.06 | — | 0.43 | 0.22 | — |

Both GPU configurations reached their highest measured throughput at 64 environments.
With 24 CPU workers, SOFA processed 21.13 environment frames/s at 64 environments
and 20.96 at 1,024. Its frame rate per environment fell from 0.27 to 0.02 fps.
For one environment, the median frame took 2.13 ms for i4h,
5.84 ms for VBD and 404.85 ms for SOFA.
The largest batch contains nearly 23 million particles and 77 million tetrahedra. At 4,096 environments,
i4h delivered 1,761 environment frames/s and VBD delivered 902. Building this VBD batch used host swap
space on the 64 GB workstation. Its timed median frame was 4.54 s and its 95th percentile was 4.55 s.

## Isaac Lab tasks and memory

These measurements cover i4h only.

### Isaac Lab ReachTarget task with i4h

`I4h-ReachTarget-Direct` is the same scene as an Isaac Lab task: the policy must bring the catheter tip within 10 cm
of a target point in the aorta and hold it there for 0.5 s. The policy sends insertion, rotation and tip-bend rates.
Here a random policy drives it, and every policy step advances 2 frames (decimation 2). The time includes Isaac
Lab's observation, reward and reset work, which the standalone measurements above do not have.

| Environments | Median / p95 ms per policy step | Policy steps per second (all environments) | Frames per second, each environment |
| ---: | ---: | ---: | ---: |
| 1 | 15.6 / 16.3 | 64 | 128.5 |
| 4 | 17.1 / 17.8 | 234 | 117.1 |
| 16 | 18.0 / 18.6 | 888 | 111.0 |
| 64 | 21.9 / 22.7 | 2,918 | 91.2 |
| 256 | 44.6 / 45.6 | 5,734 | 44.8 |
| 1,024 | 65.7 / 66.5 | 15,577 | 30.4 |

The manager-based variant was not rerun for this revision; the earlier measurement (22.0 / 23.4 ms at 64 environments, +1.8% against `-Direct`) used the previous Isaac Lab and Newton stack.

At 1,024 environments a policy step (two frames) takes 65.7 ms, or 32.9 ms per frame, compared with
31.9 ms in the standalone measurement. Policy throughput keeps growing with the number
of environments, to 15,577 policy steps per second at 1,024 environments, while every environment stays above
30 frames/s.

### Memory as the number of environments grows

`scripts/measure.py aorta_static` with zero controls, three fresh-process trials per size, 20 warm-up and
200 timed frames. Warp memory is what i4h allocates for the simulation; whole-GPU memory includes the CUDA runtime
and display.

| Environments | Frame time, median / p95 (ms) | Warp memory, loaded / after frames / peak (MB) | Earlier GB300 run: median / p95 (ms), Warp peak (MB) |
| ---: | ---: | ---: | ---: |
| 64 | 10.30 / 10.94 | 21.3 / 21.3 / 23.6 | 125.8 / 131.7, 20.0 |
| 256 | 21.43 / 22.27 | 62.2 / 62.2 / 64.3 | 266.1 / 272.3, 56.2 |
| 1,024 | 32.63 / 34.16 | 225.4 / 225.4 / 226.9 | 301.3 / 313.6, 201.0 |

The last column comes from the previous version of this page: an NVIDIA GB300 that reported hardware power-brake
slowdown in every telemetry sample, with Newton 1.6.1. Its frame times are therefore not a healthy-hardware baseline.
Memory agrees within 10 to 20%. All nine runs here exited normally with finite final positions and velocities.

### Full surgical scene in Isaac Lab with i4h

`I4h-GraspTarget-Direct` is the full scene as an Isaac Lab task: the policy must close the grasper on a point of the
gallbladder and hold it for 0.5 s. A random policy drives all five instruments, including cautery, clip firing,
cutting and irrigation, so the work per frame grows as the random actions burn, cut and fill the scene with fluid.
Every policy step advances 2 frames.

| Environments | Median / p95 ms per policy step | Policy steps per second (all environments) | Frames per second, each environment |
| ---: | ---: | ---: | ---: |
| 1 | 39.9 / 50.0 | 25 | 50.1 |
| 4 | 55.9 / 66.2 | 72 | 35.8 |
| 16 | 87.1 / 97.1 | 184 | 23.0 |
| 64 | 182.1 / 234.7 | 351 | 11.0 |
| 256 | 680.3 / 918.2 | 376 | 2.9 |
| 1,024 | 2,607.9 / 3,609.6 | 393 | 0.8 |

The manager-based variant was not rerun for this revision; the earlier measurement (168.0 / 210.8 ms at 64 environments, +1.5% against `-Direct`) used the previous Isaac Lab and Newton stack.

The full scene costs more than the matched tissue scene: at 64 environments a frame takes 91 ms (half a 182.1 ms
policy step) against 32.9 ms, about 2.8 times as much, and throughput levels off at about 790 frames per second
(393 policy steps per second). One environment runs at 50 frames/s and four at 36 frames/s each. The p95 times are
well above the medians because random burning, cutting and fluid make some frames much more expensive than others.

## Is the comparison fair?

**What the GPU timings include.** Both use one CUDA graph per frame for the full batch. The
[measurement script](repro/i4h_scaling.py) times the physics step and GPU synchronization. It excludes
scene construction, graph capture, rendering and writing actions. The catheter runs use 20 warm-up and
100 timed frames of scripted navigation. Tissue runs use 10 warm-up and 30 timed frames, with random
instrument actions from seed 0. Each solver setting and batch size has one timed run. The raw files include median and p95 frame
times. All measured batches finished with finite positions. This check alone cannot detect a shortened rod.

**What VBD replaces.** Newton's rigid-body `SolverVBD` advances the rod bodies. The adapter transfers node data
into and out of the body representation on every substep. For tissue, the adapter runs one Newton particle
sweep between successive updates of the i4h constraints, retaining the inertial target for that substep.
The same attachments, instrument controls and contacts run in the same order as in i4h. These results include the overhead of
the adapter. Newton's own collision pipeline was disabled.

**What the comparison establishes.** The GPU configurations share a timestep. Each solver does different
work per iteration. The catheter end states differ, and the tissue study has no
matched deformation target. Establishing performance at equal accuracy would require a common deformation
or force criterion and a separate convergence study for each solver.

**SOFA tissue replay.** The [exporter](repro/export_scene.py) records a separate trajectory
for each environment at each batch size. The random actions depend on the batch size as well
as the seed. [SOFA](repro/sofa_tissue.py) starts at the initial pose, advances through states
1–10 to warm up and times the next 30 steps through state 40. It interpolates each instrument
sphere’s position across eight substeps.

**What differs in SOFA.** SOFA uses the same source geometry with its own CPU integration and
contact methods. It replays the instrument spheres without capsule contact. For the catheter,
it simulates only the deployed rod, omits tip bending and uses a shorter contact search.
The GPU-to-CPU ratios reflect both the hardware and the work each model performs.

## Test machine

| Part | Details |
| --- | --- |
| GPU | NVIDIA RTX PRO 6000 Blackwell Workstation Edition: 188 streaming multiprocessors, 96 GB (97,887 MiB) GDDR7, 600 W power limit, PCIe 5.0 x16, compute capability 12.0 |
| GPU driver | 595.112.07 (CUDA 13.2) |
| CPU | AMD Ryzen Threadripper PRO 7965WX: 24 cores / 48 threads, up to 5.36 GHz, 128 MiB L3 cache |
| Memory | 64 GB (62 GiB usable) |
| Operating system | Ubuntu 24.04.5 LTS, Linux 7.0.0 |
| Original i4h tissue and memory timings | `main` at `7840fd8`; Python 3.12.12, Warp 1.19.0, Newton 1.9.0rc1 (`8cb799e`), NumPy 2.4.6, Torch 2.14.0+cu130 from the locked numerical environment |
| VBD tissue timings | i4h source at `e0925f0`, Newton [`8cb799e`](https://github.com/newton-physics/newton/commit/8cb799e785406b25c800de2a55a0599695e5d3a0), Warp 1.19.0, Python 3.12.12 and NumPy 2.4.6 |
| i4h and VBD catheter runs | i4h source at `7ff85a1`, Newton `8cb799e`, Warp 1.19.0, Python 3.12.12 and NumPy 2.4.6 |
| Isaac Lab | `release/3.0.0` at `39394453` with the Newton 1.9 patches from i4h-workflows, in its own environment: Newton `8cb799e`, Warp 1.19.0, MuJoCo Core/Warp 4.1.0, Torch 2.11.0+cu130, Isaac Sim 6.2.0.0 |
| SOFA | v26.06.00 binary release for Python 3.12 (`7c18e95`), SofaPython3 and BeamAdapter from the release, NumPy 2.5.5 |

The [saved results](raw/) combine runs on the same workstation. Each GPU catheter timing
and its final shape came from the same run. The original GPU session peaked at 372 W and
69 °C with no reported throttling. Those readings apply only to that session.

We reran all six [SOFA tissue batches](raw/sofa-tissue.json) on 15 December 2026 with
[the corrected replay](https://github.com/isaac-for-healthcare/i4h-physics-simulation/commit/eda98d975127f67c3299ca5d961faf96dcad4540).
The earlier replay started one frame late and used a single 64-environment recording for
every batch, repeating trajectories in larger batches. The new export used Python 3.12.12,
Warp 1.19.0 and Newton 1.9.0. SOFA used Python 3.12.13 and the CPU setup above.
This rerun covered only SOFA tissue timings.

## Reproduce the measurements

Run from `numerical_sim/` with the production assets in `data/`. To regenerate the ten plots directly
from the [saved timing summaries and centerlines](raw/), run the following command.

```bash
P=validation/performance/sofa-scaling
uv run --with matplotlib python "$P/repro/plot_scaling.py" "$P/raw" --out "$P/figures"
```

The [catheter sweep](repro/catheter_sweep.py) reproduces all 60 GPU runs. The scaling plots use
i4h and VBD at 128 iterations across seven batch sizes, alongside the saved SOFA timings. The
[iteration study](#how-many-vbd-iterations-does-the-catheter-need) retains the full range of VBD
settings. The sweep saves individual timings and final coordinates under `results/runs/`.
To rebuild the summaries from those files without rerunning the simulation, add `--summarize-only` to
the sweep command. Reading the saved coordinates and making the plots are outside the timed interval.

The catheter runs used [this i4h revision](https://github.com/isaac-for-healthcare/i4h-physics-simulation/commit/7ff85a117a24920b649b0deb93579b67dd61129d)
with the benchmark settings above. The commands below use the current checkout. The Newton source override keeps
the benchmark on the measured revision without changing the workspace lock. This matters because the
[adapter](repro/vbd_backend.py) calls Newton's internal particle sweep and rod rest-angle routines.

```bash
export I4H_DATA="$PWD/data"
mkdir -p results
P=validation/performance/sofa-scaling
uv sync --locked
uv pip install --target results/newton-pin --no-deps "newton @ git+https://github.com/newton-physics/newton.git@8cb799e785406b25c800de2a55a0599695e5d3a0"
# Each GPU configuration runs in its own process.
(
export PYTHONPATH="$PWD/results/newton-pin${PYTHONPATH:+:$PYTHONPATH}"
uv run --locked python "$P/repro/catheter_sweep.py" results
for solver in i4h vbd; do
    extra=()
    if [ "$solver" = vbd ]; then extra=(--vbd); fi
    uv run --locked python "$P/repro/i4h_scaling.py" "$P/repro/chole_tissue.yaml" "${extra[@]}" --controls random \
        --seed 0 --envs 1 4 16 64 256 1024 4096 --warmup 10 --frames 30 --json "results/$solver-tissue.json"
done
)
# Export the initial pose and 40 steps for each tissue batch.
uv run --locked python "$P/repro/export_scene.py" aorta --out results/aorta.npz
for n in 1 4 16 64 256 1024; do
    uv run --locked python "$P/repro/export_scene.py" tissue --out "results/tissue-$n.npz" \
        --record-envs "$n" --frames 40 --seed 0
done
# SOFA: download, verify and set up v26.06.00, then run the replicas on every physical core
validation/performance/sofa-scaling/repro/setup_sofa.sh results/sofa
source results/sofa/sofa-env.sh
"$SOFA_PYTHON" validation/performance/sofa-scaling/repro/sofa_scaling.py aorta --scene results/aorta.npz --envs 1 4 16 64 256 1024 --warmup 20 --frames 100 --json results/sofa-aorta.json
"$SOFA_PYTHON" "$P/repro/sofa_scaling.py" tissue --scene 'results/tissue-{envs}.npz' \
    --envs 1 4 16 64 256 1024 --warmup 10 --frames 30 --json results/sofa-tissue.json
# charts
uv run --with matplotlib python validation/performance/sofa-scaling/repro/plot_scaling.py results --out validation/performance/sofa-scaling/figures
```

Memory (three trials per size):

```bash
for trial in 1 2 3; do
    for envs in 64 256 1024; do
        uv run python scripts/measure.py aorta_static --envs "$envs" --warmup 20 --steps 200 --json "measure-aorta-static-$envs-$trial-rows.json"
    done
done
```

Isaac Lab tasks, with `LAB_PY` the interpreter of an Isaac Lab `39394453` environment with the six i4h wheels
installed (see the [Isaac Lab task guide](../../../isaaclab/README.md#run-a-task)):

```bash
for task in ReachTarget GraspTarget; do
    for envs in 1 4 16 64 256 1024; do
        "$LAB_PY" scripts/isaaclab_run.py --task "I4h-$task-Direct" --num_envs "$envs" --steps 300 --policy random --seed 0 --visualizer none
    done
done
```

Screenshots: the standalone viewer from [i4h-standalone-simulator](https://github.com/isaac-for-healthcare/i4h-standalone-simulator)
(`i4h-sim <case> --render slang --input scripted --capture DIR`), with the case's `render` block set to
`window: false`, then the first, middle and last captured frames.

## Earlier measurements

These results come from the previous version of this page. They used other machines or code revisions and are kept
for reference. The measurements above replace them.

**Isaac Lab schedules, 64 environments (v0.9.0).** Median environment physics steps per second over three
fresh-process trials, each with 64 warm-up and 1,024 measured physics samples per environment. `arena` and `newton`
were the Arena and direct Newton schedules; decimation is the number of physics samples per policy step. These runs
predate the last v0.9.0 setup and rendering changes, and the command that produced them is not recorded.

| Schedule | Execution | Decimation | Median environment physics steps/s |
| --- | --- | --- | --- |
| arena | eager | 1 | 5739 |
| arena | eager | 8 | 6077 |
| arena | captured | 1 | 5704 |
| arena | captured | 8 | 5986 |
| newton | eager | 1 | 6030 |
| newton | eager | 8 | 5926 |
| newton | captured | 1 | 5950 |
| newton | captured | 8 | 6068 |

**Direct and manager-based Isaac Lab tasks, 64 environments (2026-10-29).** The same `isaaclab_run.py` command as above
on this workstation with Isaac Lab 6864dd1 and Newton 1.6.1: ReachTarget 22.592 / 23.729 ms (`-Direct`, median / p95)
and 22.582 / 23.467 ms (`-Manager`); GraspTarget 174.158 / 221.695 ms and 176.934 / 220.776 ms.

**Larger environment counts on a remote server (2026-10-29).** Two NVIDIA RTX PRO 6000 Blackwell Server Edition GPUs,
Isaac Lab 6864dd1, `-Direct` on GPU 0 and `-Manager` on GPU 1 at the same time, one run each (branch commit
`29bf9b8`). Median ms per policy step:

| Task, environments | `-Direct` | `-Manager` |
| --- | --- | --- |
| ReachTarget, 64 | 27.0 | 27.6 |
| ReachTarget, 256 | 61.4 | 62.3 |
| ReachTarget, 1024 | 101.2 | 103.4 |
| GraspTarget, 64 | 552 | 557 |
| GraspTarget, 256 | 2,278 | 2,291 |
| GraspTarget, 1024 | 10,102 | 10,152 |

GraspTarget used 15.7 GB of device memory at 1024 environments.

**Training (2026-10-29).** `--task I4h-ReachTarget-{Direct,Manager} --num_envs 64 --train 50 --seed 0` (the
[Isaac Lab training guide](../../../isaaclab/README.md#train-and-evaluate)): 0.58 and 0.59 s per iteration, the same logged mean reward
at every iteration (0.00 for the first three, 0.94 by iteration 25, 0.93 at the end) and the same final losses
(value 0.0001475, surrogate -0.003574, entropy 4.229). The two `model_49.pt` checkpoints were byte-identical
(SHA256 `7ba558d6...672a83`).
