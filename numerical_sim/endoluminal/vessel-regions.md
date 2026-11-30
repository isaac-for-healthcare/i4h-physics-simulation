# Vessel regions and material properties

i4h-digital-twin sets vessel wall stiffness and this simulation consumes it. The
vessel region sidecar (`vessel_regions.yaml`, below) is the contract between them:
the twin writes each region's wall Young's modulus and arterial territory, and the
`rod_pbd_material` system turns moduli into regional PBD multipliers. The simulation
holds no stiffness values of its own; `vascular_templates.yaml` is a tested copy of
the twin's territory table.

`aorta_centreline` ships four coarse groups: right iliac/femoral (branch 0),
aortic trunk (1), left iliac/femoral (2), and arch outlets (3–11). The configured
right-femoral entry identifies branch 0. Arch outlets deliberately carry no more
specific arterial labels. These groups cover all 254 original edges.

The centreline asset `data/vessels/aorta_centreline/` uses the i4h-digital-twin
array layout (see the [endoluminal README](../endoluminal/README.md#vessel-centrelines-from-i4h-digital-twin)):
`centerline_regions.npy` holds each edge's region ID (here its VMTK branch) and
`vessel_regions.yaml` names the regions. The centreline's `vessel_regions.yaml` is
the default; `assets.aorta.centreline.regions` may replace it with an inline mapping
or a YAML file path. File paths are relative to the process working directory, not
the case; `${DATA}` expands from explicit `--data` or `I4H_DATA`. The shipped sidecar
(its header comment omitted) is:

```yaml
schema_version: 1
default: unassigned
branches:
  0: right_iliac_femoral
  1: aortic_trunk
  2: left_iliac_femoral
  3: arch_outlets
  4: arch_outlets
  5: arch_outlets
  6: arch_outlets
  7: arch_outlets
  8: arch_outlets
  9: arch_outlets
  10: arch_outlets
  11: arch_outlets
young_modulus_kpa:
  right_iliac_femoral: 800.0
  aortic_trunk: 400.0
  left_iliac_femoral: 800.0
  arch_outlets: 400.0
territory:
  right_iliac_femoral: peripheral
  aortic_trunk: aortic
  left_iliac_femoral: peripheral
  arch_outlets: aortic
```

Its moduli and territories are copied from the twin's territory table, as the twin's
export would write them. The mesh is not a segmented patient, so each coarse region
takes a territory value: the trunk and arch outlets (brachiocephalic, common carotid
and subclavian arteries) are aortic; each iliac/femoral group, from a femoral end to
the aortic bifurcation and in typical anatomy mostly external iliac and femoral, is
peripheral.

Version 1 allows only `schema_version`, `default`, `branches` and the optional
`young_modulus_kpa` and `territory` (below). Region names must be nonempty strings. `default` is
optional and defaults to `unassigned`; `branches` defaults to an empty mapping.
Keys are the integer region IDs of `centerline_regions.npy` (the string "0"
differs from 0); a bundle's own sidecar may also list vessels without centreline
edges. Other unknown branch IDs fail. Unlisted branches use the default region.
Welding preserves source provenance; conflicting assignments on a deduplicated
edge fail. Artificial stitching edges use the default region.

A `rod_pbd_material` system must precede the matching `rod_pbd` solver.
Each regional stretch multiplier multiplies the solver's stretch setting and
layout scale. Bend and twist use the harmonic average of the adjoining regional
values, multiplied by their solver settings (and the bend layout scale).
Radius weighting is disabled in this case. The multipliers are numerical PBD
factors, not material moduli; each region's initial values come from its modulus.

## Wall moduli and territories

A sidecar may give each region a wall Young's modulus in kPa and an arterial
territory. Patient bundles from i4h-digital-twin write both with literature
defaults per segmented vessel; their region IDs are the centreline's branch IDs:

```yaml
schema_version: 1
default: unassigned
branches: {0: aorta, 1: iliac_artery_right, 2: iliac_artery_left}
young_modulus_kpa: {aorta: 400.0, iliac_artery_right: 400.0, iliac_artery_left: 400.0}
territory: {aorta: aortic, iliac_artery_right: aortic, iliac_artery_left: aortic}
```

Names in either mapping must be regions of the same sidecar; moduli must be positive
and finite, and territories one of `vascular_templates.yaml`. A region's modulus is
its `young_modulus_kpa` entry, else its territory's template modulus; a region with
neither, such as `unassigned`, has none. An own modulus wins, as for the internal
iliac artery, which Wang & Parker give 1600 kPa within the peripheral territory.

The territory templates copy `patient_digital_twin.vessels.TERRITORY_STIFFNESS`:

| Territory | E (kPa) | Twin's vessels | Source |
| --- | --- | --- | --- |
| `aortic` | 400 | Aorta, brachiocephalic trunk, common carotid, subclavian, renal, common iliac | Wang & Parker 2004, Table 1, [doi:10.1016/j.jbiomech.2003.09.007](https://doi.org/10.1016/j.jbiomech.2003.09.007) |
| `peripheral` | 800 | Cervical internal and external carotid, vertebral, external iliac, femoral, popliteal, other arteries | Wang & Parker 2004, Table 1 |
| `cerebral` | 1600 | Basilar, middle, anterior and posterior cerebral, communicating arteries | Alastruey et al. 2007, Table 1, [doi:10.1016/j.jbiomech.2006.07.008](https://doi.org/10.1016/j.jbiomech.2006.07.008) |
| `coronary` | 1480 | Left and right coronary, left main, LAD, LCx | Seo et al. 2020, [doi:10.1002/cnm.3351](https://doi.org/10.1002/cnm.3351), from the tensile tests of Karimi et al. 2013, [doi:10.1016/j.msec.2013.02.016](https://doi.org/10.1016/j.msec.2013.02.016) |

`tests/runtime/test_regions.py` checks that both shipped copies of the templates
match; with `I4H_DIGITAL_TWIN` set to an i4h-digital-twin checkout, or the twin
installed, it also checks them against the twin's table.

## From modulus to multipliers

`rod_pbd_material` starts each region that has a modulus with bend and twist
multipliers of its modulus over `reference_young_modulus_kpa`; stretch stays 1. The
reference defaults to 400 kPa, the aortic value, because the shipped vessel PBD
settings were tuned on the aorta: an aortic region keeps them, a peripheral one
starts at 2, a coronary one at 3.7 and a cerebral one at 4. Veins in a twin bundle
start far below 1: about 0.05 to 0.17 for the systemic veins (inferior vena cava
0.0575, any unlisted vein 0.125), and 0.65 for pulmonary vessels. They bend and
twist much more freely than the aorta settings, and no venous case has been run
with them. Regions without a modulus keep 1. A ratio above the multiplier limit of
10 fails at declaration. Set the reference to the modulus other solver settings were
tuned for, or set it to `null` to keep every multiplier at 1:

```yaml
- type: rod_pbd_material
  id: vessel_material
  body: aorta
  reference_young_modulus_kpa: 400   # the default; null ignores the sidecar moduli
```

The mapping is linear in the modulus and its limits are deliberate. A thin-walled
tube of radius r and wall thickness h has bending stiffness E·πr³h and torsional
stiffness G·2πr³h; the multiplier carries only E. With `radius_weighting` the solver
also scales bend and twist by (r/r_max)³, which assumes one wall thickness for the
whole tree; without it, radius plays no part. Wall thickness is not modelled: the
sources' h/r ratios (0.11 to 0.14 for the aorta and 0.25 for intracranial arteries
in Alastruey et al., Table 1) are not applied. Stretch stays 1: axial wall
stiffness is not mapped. The moduli are literature values
for young adults at about 100 mmHg, not patient measurements; arteries stiffen with
age. No bench or patient measurement has been compared with the resulting motion.

A multiplier scales a PBD coefficient, which is not a compliance. In a pinned
cantilever with small deflection, at the aorta case's settings (bend and twist 0.1,
4 sweeps), static bend stiffness followed the multiplier to within about 12 % from
0.06 to 4: a multiplier of 2 gave 1.9 to 2.1 times the stiffness, 4 gave 3.5 to 3.8.
The stiffness a coefficient gives depends on the timestep, though: each doubling of
`substeps` made the same coefficient about four times stiffer. Changing `dt` or
`substeps` therefore changes every region's stiffness, and the shipped coefficients
stand for the aorta only at the shipped timestep.

The existing physics API edits regional tables between steps:

```python
body = sim.scene.body("aorta")
body.region_properties.edit({"bend": 0.5}, "aortic_trunk", envs=[0])
sim.reset([0])  # episode reset preserves regional material edits
body.region_properties.restore(envs=[0])  # restore every region's initial values
```

Omitting `envs` applies a material edit or restoration to every environment.
Restoration uses each region's initial value: 1, or the Young's-modulus ratio
for bend and twist. The physics API accepts multipliers in [0, 10].
`tests/runtime/test_regions.py` covers eager and captured edits, environment
isolation, masked episode reset and restoration of modulus-derived defaults.
