---
kind: performance
domain: endoluminal, surgical
status: current
summary: Throughput and frame rate for i4h, Newton VBD and SOFA on catheter navigation and gallbladder tissue workloads.
---

# Performance of catheter and tissue simulations

How many copies of a surgical scene can run in parallel while each still advances at 60 frames/s?
We measured a catheter moving through a static aorta and five instruments interacting with gallbladder tissue.
Each frame advances 1/60 s of simulated time in eight substeps of 1/480 s.

**Newton VBD** means Newton's Vertex Block Descent solver running inside the i4h benchmark.
The [benchmark adapter](repro/vbd_backend.py) replaces the rod or tissue solve and keeps i4h controls, contact
and scene constraints. The [catheter case](../../../endoluminal/src/i4h_endoluminal/cases/aorta_static.yaml)
and [tissue case](repro/chole_tissue.yaml) set the iteration counts for both GPU configurations. We time the whole physics step, including data transfers between the two representations
on the GPU. SOFA runs separate CPU replicas. The Isaac Lab tasks and the memory study below cover i4h only.

## Key results

- **Catheter.** With one iteration per substep, a single environment took 1.25 ms per frame with
  VBD and 7.42 ms with i4h. **The catheter shapes differed substantially.**
  At the end of the run, the mean absolute change in segment length was 14.5% for VBD and
  0.010% for i4h. See the [final catheter shapes](#catheter-shape-at-the-same-iteration-count)
  before using the timing comparison.
- **Tissue.** At eight iterations per substep, i4h delivered 1.59–2.75× the throughput of VBD across
  the measured batch sizes. Both reached 60 fps at 16 environments. At 64, i4h ran at 30.4 fps per
  environment and VBD at 17.7 fps.
- **SOFA.** A single catheter ran at 13.8 fps and a single tissue scene at 2.4 fps on the CPU.
  Peak throughput across the measured batches was about 199 and 21 environment frames/s respectively.

The 60 and 30 fps columns give the **largest tested batch** meeting each threshold. Peak throughput sums the work
across all environments. These are timing thresholds. The VBD catheter exceeded 60 fps even where its shaft shortened substantially.

| Scene | Solver | ≥60 fps | ≥30 fps | Peak throughput (env frames/s) |
| --- | --- | ---: | ---: | ---: |
| Catheter | i4h | 64 | 1,024 | 93,758 at 4,096 |
| Catheter | Newton VBD | 4,096 | 4,096 | 279,963 at 4,096 |
| Catheter | SOFA | None | None | 199 at 256 |
| Tissue | i4h | 16 | 64 | 1,944 at 64 |
| Tissue | Newton VBD | 16 | 16 | 1,131 at 64 |
| Tissue | SOFA | None | None | 21 at 256 |

![Throughput ratios for i4h versus Newton VBD and SOFA for both scenes](figures/speedup.svg)

*Each point compares the same environment count. Above 1×, i4h has higher throughput. Below 1×, the other
configuration has higher throughput. The panels use different logarithmic scales.*

## How to read the numbers

- **Environment** means one independent copy of the anatomy, instruments and physical state.
- **Frame time** is the time to advance one batch. **Frame rate** is 1,000 divided by the median batch time
  in milliseconds. At 60 fps the simulation keeps pace with real time.
- **Throughput** is the total number of environment frames per wall-clock second. The two GPU runs use batch
  size divided by median step time. SOFA uses completed environment frames divided by elapsed wall time across
  workers. Its median frame time is the median of the slowest worker's time for each frame index. We use that median
  for the SOFA frame-rate column and charts. Aggregate throughput divided by batch size can differ.
- **Batch sizes** were 1, 4, 16, 64, 256, 1,024 and 4,096 on the GPU. SOFA used up to 24 CPU workers and
  stopped at 1,024 environments. A dash marks an unmeasured result. Ratios use the stored throughput values
  before display rounding.

## Test machine

| Part | Details |
| --- | --- |
| GPU | NVIDIA RTX PRO 6000 Blackwell Workstation Edition: 188 streaming multiprocessors, 96 GB (97,887 MiB) GDDR7, 600 W power limit, PCIe 5.0 x16, compute capability 12.0 |
| GPU driver | 595.112.07 (CUDA 13.2) |
| CPU | AMD Ryzen Threadripper PRO 7965WX: 24 cores / 48 threads, up to 5.36 GHz, 128 MiB L3 cache |
| Memory | 64 GB (62 GiB usable) |
| Operating system | Ubuntu 24.04.5 LTS, Linux 7.0.0 |
| Original i4h timings | `main` at `7840fd8`; Python 3.12.12, Warp 1.19.0, Newton 1.9.0rc1 (`8cb799e`), NumPy 2.4.6, Torch 2.14.0+cu130 from the locked numerical environment |
| VBD timings and catheter shape check | i4h source at `e0925f0`, Newton [`8cb799e`](https://github.com/newton-physics/newton/commit/8cb799e785406b25c800de2a55a0599695e5d3a0), Warp 1.19.0, Python 3.12.12 and NumPy 2.4.6 |
| Isaac Lab | `release/3.0.0` at `39394453` with the Newton 1.9 patches from i4h-workflows, in its own environment: Newton `8cb799e`, Warp 1.19.0, MuJoCo Core/Warp 4.1.0, Torch 2.11.0+cu130, Isaac Sim 6.2.0.0 |
| SOFA | v26.06.00 binary release for Python 3.12 (`7c18e95`), SofaPython3 and BeamAdapter from the release, NumPy 2.5.5 |

The [original i4h and SOFA timings and new VBD results](raw/) come from separate sessions on the same
workstation. The original GPU runs peaked at 372 W and 69 °C with no reported GPU throttling. Those telemetry readings
apply to the original session only.

## Experiment 1: catheter navigation in the aorta

### What is simulated: catheter

A catheter, a thin flexible tube, is pushed from the leg artery up the aorta towards the heart. The simulator
computes how the catheter stretches, bends and twists along its length, and keeps it inside the vessel by detecting
where it touches the vessel wall and pushing it back into the lumen. The vessel itself does not move. Each environment
pushes its catheter at its own constant speed (environment `e` of `E` at `0.25 (e + 1) / E` m/s) while slowly
twisting it back and forth and bending its tip. The catheter starts straight on its insertion guide. The vessel geometry
uses the enlarged scale of the source scene in all three configurations.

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
| Per substep | One direct block-Thomas solve along the full rod | One VBD sweep over two body colors | Implicit Euler with a direct block-tridiagonal solve |
| Contact | Node projection inside the vessel, 9 cm search | Same i4h projection | Frictional line and point contact against triangles, 3 cm search |
| Control | Insertion, rotation, guide and tip bend | Same script, root, guide and bend targets | Insertion and rotation, no tip bend |
| Gravity | Off | Off | Off |

The two GPU configurations use the same initial positions, 1 kg dynamic node masses, unit rotational inertia
and midpoint anchors. For VBD we used a finite stretch and shear penalty of 10⁹ N/m. We mapped the
i4h bend and twist coefficients to 1,250 and 12,500,000 N·m/rad using
the small-angle approximation for the vector part of the relative quaternion. These choices approximate
the rod constraints. We did not calibrate them for equal deflection.

### Catheter shape at the same iteration count

![Final catheter centerlines in the x–z plane and the length of each of the 191 segments](figures/aorta-centerlines.svg)

*One environment after 120 frames (2 s), including warm-up. The upper panel shows the guide exit and the distal
catheter in the enlarged simulation coordinates. The lower panel uses three-dimensional distances for the
entire shaft. Each segment starts at 50 mm in this enlarged scene.*

| Final shape measure | i4h | Newton VBD |
| --- | ---: | ---: |
| Total centerline length, initially 9.55 m | 9.549 m | 8.163 m |
| Mean absolute deviation from segment rest length | 0.010% | 14.54% |
| Largest absolute deviation from segment rest length | 0.325% | 89.96% |

Both roots advanced 0.50 m. The VBD tip ended near the guide exit. The i4h tip ended farther
into the vessel. We computed each segment's absolute length change relative to 50 mm, then averaged over
191 segments. The [i4h](raw/i4h-centerline.json) and [VBD](raw/vbd-centerline.json) coordinates come from
the same script on the review branch.

**Hypothesis.** One direct solve couples the whole rod. One VBD sweep updates local groups of
bodies, so it may leave substantial constraint error. The finite stiffness mapping may also contribute.
This experiment does not separate those effects or establish a VBD iteration count for equivalent motion.

### Results

![Total throughput for catheter navigation across batch sizes](figures/aorta-throughput.svg)

**Total throughput** in environment frames per second. Higher is faster.

| Environments | i4h | Newton VBD | SOFA | i4h / VBD | i4h / SOFA |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 135 | 799 | 13.7 | 0.17× | 9.85× |
| 4 | 498 | 2,969 | 50.0 | 0.17× | 9.98× |
| 16 | 1,909 | 11,016 | 164 | 0.17× | 11.61× |
| 64 | 6,136 | 41,257 | 191 | 0.15× | 32.06× |
| 256 | 11,857 | 139,937 | 199 | 0.08× | 59.61× |
| 1,024 | 32,216 | 266,638 | 199 | 0.12× | 161.96× |
| 4,096 | 93,758 | 279,963 | — | 0.33× | — |

![Frame rate per catheter at each batch size](figures/aorta-frame-rate.svg)

**Median batch time and per-environment frame rate.** A batch advances every environment by one frame.

| Environments | i4h ms | VBD ms | SOFA ms | i4h fps | VBD fps | SOFA fps |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 7.42 | 1.25 | 72.66 | 135 | 799 | 13.8 |
| 4 | 8.03 | 1.35 | 81.31 | 125 | 742 | 12.3 |
| 16 | 8.38 | 1.45 | 103.26 | 119 | 689 | 9.68 |
| 64 | 10.43 | 1.55 | 357.80 | 95.9 | 645 | 2.79 |
| 256 | 21.59 | 1.83 | 1,344.81 | 46.3 | 547 | 0.74 |
| 1,024 | 31.79 | 3.84 | 5,303.98 | 31.5 | 260 | 0.19 |
| 4,096 | 43.69 | 14.63 | — | 22.9 | 68.4 | — |

At 4,096 environments the VBD configuration ran at 68.4 fps per environment and
i4h at 22.9 fps. Across all 4,096 VBD catheters, the mean absolute segment length deviation was
17.1% at the final frame. These rates describe the cost of the tested schedules at different levels of deformation.

SOFA throughput leveled off near 200 environment frames/s as the 24 CPU cores filled.
At 1,024 environments its processes used 52 GB of the machine's 64 GB. The original i4h runs used
0.2 GB of GPU simulation memory at 1,024 environments and 0.9 GB at 4,096.

### Isaac Lab reinforcement-learning task: ReachTarget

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

Isaac Lab adds little on top of the simulation: at 1,024 environments a policy step (2 frames) takes 65.7 ms, which
is 32.9 ms per frame against 31.8 ms in the standalone measurement. Policy throughput keeps growing with the number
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

## Experiment 2: gallbladder removal (cholecystectomy) tissue

### What is simulated: tissue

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

![Total throughput for the three tissue configurations](figures/tissue-throughput.svg)

**Total throughput** in environment frames per second. Higher is faster.

| Environments | i4h | Newton VBD | SOFA | i4h / VBD | i4h / SOFA |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 470 | 171 | 2.44 | 2.75× | 192.64× |
| 4 | 1,040 | 565 | 8.35 | 1.84× | 124.50× |
| 16 | 1,686 | 1,062 | 20.6 | 1.59× | 81.75× |
| 64 | 1,944 | 1,131 | 21.2 | 1.72× | 91.55× |
| 256 | 1,870 | 941 | 21.4 | 1.99× | 87.60× |
| 1,024 | 1,785 | 919 | 21.0 | 1.94× | 84.98× |
| 4,096 | 1,761 | 902 | — | 1.95× | — |

![Frame rate per tissue environment at each batch size](figures/tissue-frame-rate.svg)

**Median batch time and per-environment frame rate.** A batch advances every environment by one frame.

| Environments | i4h ms | VBD ms | SOFA ms | i4h fps | VBD fps | SOFA fps |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.13 | 5.84 | 410.26 | 470 | 171 | 2.44 |
| 4 | 3.85 | 7.08 | 481.95 | 260 | 141 | 2.07 |
| 16 | 9.49 | 15.06 | 915.66 | 105 | 66.4 | 1.09 |
| 64 | 32.93 | 56.59 | 3,711.12 | 30.4 | 17.7 | 0.27 |
| 256 | 136.88 | 272.02 | 13,660.35 | 7.31 | 3.68 | 0.07 |
| 1,024 | 573.52 | 1,113.67 | 53,690.22 | 1.74 | 0.90 | 0.02 |
| 4,096 | 2,325.75 | 4,539.06 | — | 0.43 | 0.22 | — |

Both GPU configurations reached their highest measured throughput at 64 environments.
For one environment, the median frame took 2.13 ms for i4h,
5.84 ms for VBD and 410 ms for SOFA.
The largest batch contains nearly 23 million particles and 77 million tetrahedra. At 4,096 environments,
i4h delivered 1,761 environment frames/s and VBD delivered 902. Building this VBD batch used host swap
space on the 64 GB workstation. Its timed median frame was 4.54 s and its 95th percentile was 4.55 s.

### Results: full surgical scene in Isaac Lab (GraspTarget)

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
instrument actions from seed 0. Each size has one timed run. The raw files include median and p95 frame
times. All measured batches finished with finite positions. This check alone cannot detect a shortened rod.

**What VBD replaces.** Newton's rigid-body `SolverVBD` advances the rod bodies. The adapter transfers node data
into and out of the body representation on every substep. For tissue, the adapter runs one Newton particle
sweep between successive updates of the i4h constraints, retaining the inertial target for that substep.
The same attachments, instrument controls and contacts run in the same order as in i4h. These results include the overhead of
the adapter. Newton's own collision pipeline was disabled.

**What the comparison establishes.** The GPU configurations share a timestep and nominal iteration budget.
Each iteration performs different work. The catheter end states differ, and the tissue study has no
matched deformation target. Establishing performance at equal accuracy would require a common deformation
or force criterion and a separate convergence study for each solver.

**SOFA differences.** The [scene exporter](repro/export_scene.py) supplies the same source geometry.
SOFA runs on the CPU and uses its own integration and contact methods. It simulates only the deployed rod,
omits tip bending, uses a shorter contact search and replays instrument spheres without capsule contact.
These differences limit what the GPU-to-CPU ratios can tell us about the solvers themselves.

## Reproduce the measurements

Run from `numerical_sim/` with the production assets in `data/`. To regenerate the six figures directly
from the [saved timing summaries and centerlines](raw/), run the following command.

```bash
P=validation/performance/sofa-scaling
uv run --with matplotlib python "$P/repro/plot_scaling.py" "$P/raw" --out "$P/figures"
```

For new measurements, the commands below run both GPU configurations on the current checkout.
The original i4h timing rows came from [`7840fd8`](https://github.com/isaac-for-healthcare/i4h-physics-simulation/commit/7840fd88889370464afaa8cf8ff1e836a0dfd044). The added VBD measurements and the separate single-world
i4h shape check used [`e0925f0`](https://github.com/isaac-for-healthcare/i4h-physics-simulation/commit/e0925f00170d15d8755249f13ebae1f917e10d22) with the benchmark files in this directory. The Newton source override keeps
the benchmark on the original revision without changing the workspace lock. This matters because the
[adapter](repro/vbd_backend.py) calls Newton's internal particle sweep and rod rest-angle routines.

```bash
export I4H_DATA="$PWD/data"
mkdir -p results
P=validation/performance/sofa-scaling
uv sync --locked
uv pip install --target results/newton-pin --no-deps "newton @ git+https://github.com/newton-physics/newton.git@8cb799e785406b25c800de2a55a0599695e5d3a0"
# Each GPU batch size runs in its own process. Only the single-world runs save centerlines.
(
export PYTHONPATH="$PWD/results/newton-pin${PYTHONPATH:+:$PYTHONPATH}"
for solver in i4h vbd; do
    extra=()
    if [ "$solver" = vbd ]; then extra=(--vbd); fi
    uv run --locked python "$P/repro/i4h_scaling.py" aorta_static "${extra[@]}" --controls navigation \
        --envs 1 4 16 64 256 1024 4096 --warmup 20 --frames 100 --json "results/$solver-aorta.json" \
        --centerline "results/$solver-centerline.json"
    uv run --locked python "$P/repro/i4h_scaling.py" "$P/repro/chole_tissue.yaml" "${extra[@]}" --controls random \
        --seed 0 --envs 1 4 16 64 256 1024 4096 --warmup 10 --frames 30 --json "results/$solver-tissue.json"
done
)
# the scenes as i4h builds them, with 64 recorded instrument trajectories for SOFA
uv run python validation/performance/sofa-scaling/repro/export_scene.py aorta --out results/aorta.npz
uv run python validation/performance/sofa-scaling/repro/export_scene.py tissue --out results/tissue.npz --record-envs 64 --frames 41 --seed 0
# SOFA: download, verify and set up v26.06.00, then run the replicas on every physical core
validation/performance/sofa-scaling/repro/setup_sofa.sh results/sofa
source results/sofa/sofa-env.sh
"$SOFA_PYTHON" validation/performance/sofa-scaling/repro/sofa_scaling.py aorta --scene results/aorta.npz --envs 1 4 16 64 256 1024 --warmup 20 --frames 100 --json results/sofa-aorta.json
"$SOFA_PYTHON" validation/performance/sofa-scaling/repro/sofa_scaling.py tissue --scene results/tissue.npz --envs 1 4 16 64 256 1024 --warmup 10 --frames 30 --json results/sofa-tissue.json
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
for reference; the measurements above replace them.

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
