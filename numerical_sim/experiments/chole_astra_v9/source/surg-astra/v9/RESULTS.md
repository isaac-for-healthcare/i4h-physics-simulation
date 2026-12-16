# V9 qualification results

All three cases passed sequential geometry, simulation, native keyboard grasp, browser and extracted-download launch checks. Each has five independently deformable solid tissue parts. The six original V8 cases remain unchanged.

| CMR | Tetrahedra | V9 step median / p95 (ms) | V8.3 median (ms) | V8.3 maximum inverted cells | V9 maximum attachment extension (mm) |
|---|---:|---:|---:|---:|---:|
| 03 | 485,316 | 197.141 / 209.413 | 13.855 | 154 | 1.9929 |
| 08 | 554,419 | 218.456 / 226.345 | 14.096 | 249 | 1.3849 |
| 12 | 548,327 | 207.821 / 213.343 | 13.142 | 722 | 1.5230 |

Synchronized production timing excludes loading, compilation and graph capture. Hardware: RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb. Topology and case settings differ from V8.3.

| CMR | Traction (mm) | Duct response (mm) | Artery response (mm) | Fat response (mm) | Recovery |
|---|---:|---:|---:|---:|---:|
| 03 | 5 | 1.146 | 4.282 | 5.189 | 96.4% |
| 03 | 10 | 2.614 | 9.105 | 10.286 | 86.7% |
| 03 | 15 | 4.751 | 13.972 | 15.373 | 58.4% |
| 08 | 5 | 1.113 | 3.769 | 4.963 | 97.9% |
| 08 | 10 | 3.126 | 8.372 | 10.063 | 84.6% |
| 08 | 15 | 5.420 | 13.040 | 15.152 | 58.0% |
| 12 | 5 | 0.748 | 2.489 | 4.213 | 97.0% |
| 12 | 10 | 1.793 | 6.461 | 9.217 | 79.9% |
| 12 | 15 | 3.083 | 10.384 | 14.436 | 54.0% |

Every V9 case completed 300 gravity steps and prescribed 5/10/15 mm gallbladder patch traction, hold and release against a matched stationary control. The complete observed runs had zero inverted tetrahedra and zero diagnostic global fallbacks. Duct, artery and fat responses included measurable nonrigid shape change. See each REPORT.md for patch error, nonrigid RMS, volume changes and exact source hashes.

The separate native Slang/X11 checks closed the instrument jaws on the gallbladder, moved the tool and released it. Browser checks covered independent structure visibility, fat transparency, tet and attachment overlays, voxel cross-sections and mobile layout. Extracted archives launched in an isolated physics base checkout.

Twenty-four focused native loader and numerical safeguard checks passed. All six V8 cases passed five-step finite-state compatibility checks with the new features disabled. The full native suite was recommended for the optional shared engine extensions and was not run automatically.

These are synthetic hidden reconstructions with assumed scale, stiffness and supports. The optional positive-volume system adds numerical stabilization. The copied V9 foreground floor has approved hidden channels. Inter-tissue collision refinement, biomechanical calibration, lumens, cutting and dissection remain deferred. The original V8.3 baselines can contain inverted cells; their measurements are reported without claiming long-term stability.

- CMR 03: [report](cases/03/REPORT.md), [inspection](cases/03/Inspect.html), launch with `./v9/run.sh 03`.
- CMR 08: [report](cases/08/REPORT.md), [inspection](cases/08/Inspect.html), launch with `./v9/run.sh 08`.
- CMR 12: [report](cases/12/REPORT.md), [inspection](cases/12/Inspect.html), launch with `./v9/run.sh 12`.
