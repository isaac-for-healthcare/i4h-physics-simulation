# V9 implementation status

CMR03 and CMR08 are qualified and published. CMR12 is under construction after both preceding cases passed complete runtime, viewer and delivery checks. All six original V8 cases and assets are unchanged. No push has occurred yet.

CMR03 passed independent topology and connector checks, liver/GB silhouette IoU1.0,300 gravity steps, exact5/10/15mm moving-boundary trials with matched stationary controls, positive recovery, coupled nonrigid duct/artery/fat deformation, zero inverted cells, zero diagnostic fallbacks, and maximum connector extension1.992861mm. Native Slang/X11 grasp held64 GB particles, moved the tool1.5mm, and released cleanly with zero inversions/fallbacks. Chromium controls and mobile layout passed. The ZIP was extracted and launched in a separate22309b7 base checkout. Published files are checksum-verified snapshots.

Production CMR03 median/p95 physics step is197.141/209.413ms on the RTX PRO6000 Blackwell MIG partition. Unchanged V8.3 baseline median13.855ms, with154 maximum inverted cells in300 steps; no long-term V8 stability claim is made. All six V8 scenes passed five-step finite-state compatibility checks with V9 features disabled. Twenty-four focused native loader/solver checks passed. The full native suite was recommended and was not run automatically.

The user approved hidden channels in the V9 copied foreground floor. Original V8 surfaces remain untouched. Five independent solid tet parts use shared0.6mm / local0.1mm labels, adaptive Gmsh meshes and explicit mechanical attachments. GB-fat links have disjoint fat target vertices. Only liver particles receive direct support pins. Proximal artery supports and all material/scale/hidden-anatomy choices are synthetic assumptions.

The opt-in positive_tets system repairs near-collapsed cells on movable nodes, then locally backtracks. V9 explicitly uses32 repair passes and64 backtracking attempts. Any diagnostic global fallback rejects qualification. Moving-boundary fixtures interpolate before tissue projection and verify actual particle targets; failed earlier fixtures and parameter trials remain local for diagnosis. Neither existing Particles nor Connectors behavior was changed. The optional tet_bundle pin_regions field preserves the legacy path when absent.

Per-case REPORT.md, acceptance.json, delivery.json and qualification-context.json describe observed scope and exact source/asset hashes. Inter-tissue collision refinement, lumens, cutting, dissection and biomechanical calibration remain deferred.
