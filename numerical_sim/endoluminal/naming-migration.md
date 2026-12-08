# Endoluminal naming migration

NVBug 7048566: the five names proposed in [PR #55](https://github.com/isaac-for-healthcare/i4h-physics-simulation/pull/55)
are available as additive aliases. Existing imports and YAML types remain supported.
The implementation classes and modules retain their original identities.

| Existing API | Preferred API |
| --- | --- |
| `i4h_endoluminal.bindings.CatheterBinding` | `i4h_endoluminal.bindings.RodDriveBinding` |
| `systems.rods.catheter_control.CatheterControl` | `systems.rods.rod_drive_control.RodDriveControl` |
| YAML `catheter_control` | YAML `rod_drive_control` |
| YAML `vessel_mesh` | YAML `lumen_geometry` |
| `loaders.vessel_mesh.add_vessel_mesh` | `loaders.lumen_geometry.add_lumen_geometry` |

The abbreviated module paths above are within `i4h_endoluminal`. The original
control and loader modules also export the new names, as do the system and
loader registries' modules. The new class names are the same Python objects as
the old ones; `isinstance`, `__name__` and `__module__` retain their existing behavior.
Loader parameters, return variants and validation errors are unchanged. Lumen
geometry supports static surfaces, deformable shells and centreline bodies;
the name does not guarantee watertightness or valid lumen topology.

## Preserve system IDs

When changing a type, retain its previous effective ID explicitly:

```yaml
systems:
  - type: rod_drive_control
    id: catheter_control
    rod: rod
    track_length: 6.35
```

If the original configuration had a custom ID, retain that value instead.
Without `id`, both spellings still use the type as the default ID. Merely changing
`type: catheter_control` to `type: rod_drive_control` therefore changes the ID.
Bundled examples specify their previous IDs so command and state keys, recorded
targets, overrides and references continue to resolve. Changing IDs requires a
separate schema migration.

Storage declaration helpers, internal storage kinds, serialized fields, body and
case names, patient bundles and clinical workflow terminology remain unchanged.
There are no deprecation warnings or scheduled removals.

## Downstream adoption

Standalone and Workflows should adopt the new spellings only after their physics
pins include these aliases. Existing consumers can continue unchanged: Standalone
uses the original class/module identity for panel dispatch, and Workflows resolves
`catheter_control` by its explicit ID. This implementation changes neither
repository nor its dependency pins. Interactive panel and recording/replay
qualification belongs to that later adoption step.

Moving the implementation classes or renaming their actual identities is deferred;
continuation signatures and UI dispatch need a separate compatibility review.
This migration does not establish compliance with the complete PoR naming rules
or close NVBug 7048566; owner confirmation of the naming list or waiver remains
separate.
