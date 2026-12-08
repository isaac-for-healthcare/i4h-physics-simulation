# Endoluminal API naming proposal

Status: **proposed, awaiting naming approval**. This document addresses the
decision requested by NVBug 7048566 / PoR `v9-PoR-NAME`; it does not approve the
names, implement a rename, or close the bug. The current PoR's full naming rules
were not supplied for this review, so compliance remains for the owner to confirm.

## Proposed names

| Current name | Proposed name | Reason |
| --- | --- | --- |
| `CatheterBinding` | `RodDriveBinding` | Binds one driven rod's state, commands, targets, material views and tip evidence. The binding requires a matching drive control; it is not a binding for arbitrary rod assets. |
| `CatheterControl` | `RodDriveControl` | Controls insertion, axial rotation and distal bending for straight rod assets using the direct or PBD solver. It can drive guidewires as well as catheters. |
| YAML system type `catheter_control` | `rod_drive_control` | Matches the proposed control class. This is a type name, not a requirement to rename a user-selected system ID. |
| YAML asset type `vessel_mesh` | `lumen_geometry` | Loads a lumen surface with an optional deformable shell or centreline representation; the result is not always a mesh body. The name describes its intended use, not a guarantee of watertightness or valid lumen topology. |
| Loader function `add_vessel_mesh` | `add_lumen_geometry` | Matches the proposed asset type while preserving all existing parameters and return variants. |

Keep these APIs in `i4h_endoluminal`; a naming change does not justify moving
ownership to the core physics package. Avoid `RodControl`: the existing
`i4h_physics.regions.RodControls` already names a different, low-level material
control allocation. Keep anatomical body names, case/task IDs, patient bundle
schemas and clinical terminology in user-facing workflows unchanged.

## Migration after approval

1. Add the proposed Python names as aliases of the current objects, including a
   `systems/rods/rod_drive_control.py` re-export and a `loaders/lumen_geometry.py`
   re-export. Keep the existing implementation classes and modules initially.
   This preserves object identity, `isinstance`, and class-name-based dispatch.
2. Register the new YAML type names to the same constructors as the old names.
   Retain old imports and type keys as compatibility aliases. Do not select a
   removal release until owners approve the naming list and deprecation window.
3. Use explicit, unchanged system IDs in migrated examples. A declaration using
   `type: rod_drive_control` can retain `id: catheter_control`. Otherwise the
   default ID changes with the type and breaks consumers of targets, overrides
   and recorded command/state keys. Changing both type and ID is a separate
   schema migration, not a mechanical rename.
4. Update examples and downstream consumers together once their pinned physics
   version exposes the aliases. Keep old recordings, override files and patient
   assets usable. Import/config warnings, if introduced, belong outside stepping
   and CUDA capture.
5. Treat moving the implementation class to a new module or changing its actual
   `__name__` as a later compatibility decision. Aliases alone do not rename a
   class. Review continuation signatures and UI dispatch before that transition;
   do not silently accept incompatible saved state.

## Consumers found in this review

- Physics: `endoluminal/bindings.py`, control/storage declarations, YAML
  registries and bundled cases. Runtime structural signatures in
  `physics/src/i4h_physics/stepper.py` include class names.
- Standalone simulator: `app/cli.py` imports `CatheterControl`; the panel adapter
  registry dispatches on the class's module and name. Integration helpers also
  import the existing class and storage declaration function.
- Workflows: the endoluminal numerical configuration declares type and ID
  `catheter_control`. `medical/numerical_catheter.py` and `medical/mounted_catheter.py`
  resolve that ID directly; observation fixtures use `catheter_control.targets`.

This is a scoped inspection of the local checkouts, not an exhaustive audit of
external users. A future implementation must check the actual downstream pins.

## Verification required for implementation

Verify old/new imports refer to identical objects, old/new type keys construct
equivalent scenes with explicit stable IDs, and both direct/PBD paths retain
their existing commands and outputs. Cover UI panels, overrides, recordings,
continuation and selected reset across the affected repositories. Follow their
test-authorization policies; this proposal runs no runtime checks and changes
no solver behavior or numerical acceptance thresholds.
