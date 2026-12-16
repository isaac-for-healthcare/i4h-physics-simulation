# V9 — Deformable biliary and arterial anatomy for all three CMR cases

## 1. Objective

Build and validate **CMR 03, 08 and 12 sequentially**, each with independently deformable solid duct and artery trees, starting with V7.1 arterial layout A.

Preserve all six existing V8 cases. Develop a reusable generation pipeline so improvements discovered in one case can be applied to the others.

## 2. Anatomy and voxel reconstruction

Reuse the existing V7.1 centreline models, V8 anatomical volumes and V8.3 surrounding cavities.

| Structure | V9 representation |
|---|---|
| Liver | Deformable solid with locally refined geometry |
| Gallbladder | Deformable solid with refined neck |
| Cystic duct | Connected to the gallbladder neck |
| Common hepatic and bile ducts | Independently deformable biliary tree |
| Hepatic branches | Connected branches extending towards liver |
| Cystic artery | Independently deformable arterial tree |
| Hepatic arteries | Supporting branches using layout A |
| Calot’s triangle fat | Deformable tissue surrounding the trees |
| Cavity and foreground fat | Existing fixed V8.3 surfaces |

Maintain a unified multi-label voxel representation with five tissue labels and background.

- Retain the 0.6 mm global resolution.
- Introduce 0.1 mm local resolution around ducts and arteries.
- Resolve intersections and create dedicated channels through surrounding tissues.
- Preserve the original visible anatomy and projected appearance.
- Maintain continuous branches and anatomically meaningful junctions.

The hidden anatomy will remain a synthetic reconstruction with explicit modelling assumptions.

## 3. Tetrahedralization and physics

Generate independent tetrahedral meshes using adaptive resolution.

| Tissue | Target local edge length |
|---|---:|
| Liver bulk | Existing V8 resolution |
| Liver near branches | 1–2 mm |
| Gallbladder neck | 0.6–1.2 mm |
| Fat surrounding branches | 0.4–0.8 mm |
| Biliary tree | 0.4–0.8 mm |
| Arterial tree | 0.15–0.5 mm |

Use the existing i4h `tet_bundle` loader with five independently deformable parts.

**Mechanical attachments**

- Liver ↔ fat
- Gallbladder ↔ fat
- Gallbladder neck ↔ cystic duct
- Hepatic duct branches ↔ liver
- Arterial roots ↔ liver
- Terminal cystic artery branches ↔ gallbladder
- Ducts and arteries ↔ surrounding fat through compliant attachments

Retain the existing liver support, five tet iterations, eight global iterations and eight substeps as the starting configuration.

Evaluate the volume constraint cutoff, particle contact radii and stiffness parameters for the smaller structures. Prefer case-level configuration changes and preserve shared solver behaviour.

## 4. Sequential implementation

| Stage | Case | Primary objective |
|---|---|---|
| **V9.0–9.2** | CMR 03 | Develop reconstruction, meshing and attachment pipeline |
| **V9.3** | CMR 03 | Validate gravity, traction and interactive grasping |
| **V9.4** | CMR 08 | Generalize the pipeline to different anatomy and fat coverage |
| **V9.5** | CMR 12 | Validate reconstruction with greater foreground occlusion |
| **V9.6** | All three | Regression checks, comparison and packaging |

Complete each case through runtime validation before moving to the next. Rebuild earlier cases whenever subsequent improvements affect shared generation logic.

Use both RTX 6000 GPUs where independent experiments permit, while keeping performance measurements isolated.

## 5. Validation

Apply the same checks to every case.

### Geometry

- Connected duct and arterial trees.
- Watertight surfaces and positive tetrahedral rest volumes.
- No unintended initial intersections.
- Valid connector indices and attachment distributions.
- Preserved gallbladder and liver silhouettes.
- Verification that the smallest branches retain active volume constraints.

### Simulation

- Run 300 gravity-settling steps.
- Apply controlled gallbladder traction of 5, 10 and 15 mm.
- Release and measure recovery.
- Monitor inverted tetrahedra, connector stretching, tissue displacement and numerical stability.
- Compare performance against the corresponding V8.3 case.
- Verify interactive grasping in the standalone viewer.

Iterate on failed checks before accepting each case.

## 6. Visualization and deliverables

Add three new standalone cases alongside the existing six.

| Case | New YAML |
|---|---|
| CMR 03 | `chole_astra_03_1x_anatomy.yaml` |
| CMR 08 | `chole_astra_08_1x_anatomy.yaml` |
| CMR 12 | `chole_astra_12_1x_anatomy.yaml` |

Each will have its own asset bundle, projected textures, surrounding cavity and hidden anatomy.

Update the existing [experiment homepage](http://10.80.37.73:8080/d01713c6ccafd6619306a5fa031bccaa/) with:

- Opaque and transparent fat views.
- Independently selectable anatomical structures.
- Voxel cross-sections.
- Tetrahedral and attachment overlays.
- Gravity and traction recordings.
- V8.3 versus V9 comparisons.
- Downloadable archives and validation reports.

Keep development in a separate V9 directory and the existing physics worktree. Commit and push after review.

## 7. Deferred work

Once all three cases are stable, the subsequent experiments can address:

- Alternative arterial configurations B–G.
- Hollow ducts and gallbladder.
- Inter-organ collision refinement.
- Breakable attachments and fat dissection.
- Clipping, cutting and fluid effects.
- Hybrid projected and procedural volumetric materials.

**The V9 acceptance milestone is three independently runnable simulations where gallbladder traction produces mechanically coupled deformation of the underlying ducts, arteries and surrounding fat.**
