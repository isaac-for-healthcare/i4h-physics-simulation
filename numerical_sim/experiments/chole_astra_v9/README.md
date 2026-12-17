# CMR V9 anatomy experiment

For live simulation, see the [seven low-resolution cases](lowres/README.md), including CMR 04, 05, 07 and 10. These combine vessels with the gallbladder and have separate performance measurements. The qualification reports below cover the original high-resolution cases.

This pipeline builds separate tet bundles with independently deformable solid biliary and layout-A arterial trees. Accepted cases are listed in the per-case reports. Existing six V8 scenes are retained. Case-specific reports and acceptance evidence are in `reports/`. Read their status before use.

The source snapshot includes the synthetic centreline definitions, original case metadata, source images, region masks, coarse label inputs, generator, inspection page and validation scripts. Reconstruct one case with `ASTRA_PYTHON=/path/to/astra/python bash rebuild.sh 03`. Install `source/surg-astra/v9/requirements.txt` in a separate generation environment. C++17 and the system libraries required by Gmsh/PyMeshLab are needed. Compile `source/surg-astra/v71/src/sdf.cpp` to `sdf.so` with `g++ -O3 -shared -fPIC source/surg-astra/v71/src/sdf.cpp -o source/surg-astra/v71/src/sdf.so` before meshing. Output is the existing checkout's `numerical_sim/data` and a new anatomy YAML; V8 assets remain inputs.

`source-manifest.json` records the copied input hashes. The copied locator adds an explicit I4H_NUM override for this repository layout. Runtime scripts additionally expect I4H_ROOT to contain the physics and standalone simulator checkouts. Use each downloadable case's launcher with the standalone Python environment for a direct launch from an installed physics checkout.

The optional `positive_tets` system repairs near-collapsed cells and backtracks local updates. Qualification rejects global fallbacks. The optional tet_bundle `pin_regions` list restricts additional soft supports to a named part. V9 supports the liver; all four other tissues deform without direct pins. Three-direction proximal arterial springs apply corrections to the artery to avoid concentrated liver loads. These choices are synthetic support assumptions, not calibrated biomechanics.

The focused native tests cover compatibility, restricted supports, unequal variant capacities, eager and captured CUDA, environment isolation and masked reset. The full native suite is recommended for these opt-in engine additions and has not run automatically.

Includes modified BodyParts3D liver geometry, © The Database Center for Life Science, CC BY 4.0. Full source attribution is in `source/surg-astra/v71/CREDIT.md`.
