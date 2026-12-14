# Numerical navigation anatomy batches

This change prepares numerical navigation for retirement of the legacy package.
The legacy source and build jobs remain available until downstream Workflows qualification.

## Implementation

- Anatomy variants keep fixed environment strides, inactive topology padding, their own routes, roots and radii.
- Rod variants accept rest lengths and masses. Physical inertia, regional compliance and controller guidance select each environment's variant.
- Live rod parameters accept explicit `per_env` rows while existing shared parameters retain their meaning.
- Mounted coupling accepts a full transform per environment. Selected drive masks preserve peers.
- Centreline loading accepts explicit recorded node, segment and bend-pair padding for selected-episode reconstruction.
- The numerical package declares the setup capabilities required by downstream navigation.

Implementation input: Cristiana's `44a400c`, `6f6f184`, `b09f401`, integrated on `1675b89`.

## Validation

On local RTX PRO 6000 GPU 0, pinned numerical workspace environment:

```bash
I4H_DATA=<production-assets> .venv/bin/python -m pytest tests/runtime tests/packages -q --disable-warnings --tb=short
```

Result: **1,549 passed, 22 skipped**, 1,526.34 seconds. Eager/captured mixed anatomy, unequal length/inertia and masked reset cases are included. Skipped tests remain unqualified; the run does not establish physical-device readiness.

The first full run exposed two inertia regressions caused by changing reciprocal rounding. Restoring float64 reciprocal-before-float32 conversion fixed them; the current full suite above passed.

Also passed:

- Six maintained package wheels and source distributions built with `uv build --all-packages`.
- `scripts/check_artifacts.py dist` and `scripts/check_private_reaches.py`.
- Repository pre-commit checks on changed files.

Raw logs are retained in the companion Workflows checkout under `runs/endoluminal_navigation/20261214_legacy_retirement/`, including `physics-final-full.log`, `physics-focused.log` and the initial failed run. This PR does not claim Workflows visible, recording/replay, checkpoint or performance qualification. Only s0011 real patient bundles were found for that downstream work; synthetic fixtures establish structural coverage.

## Deletion stage

Prepared as a separate draft after the numerical support and Workflows migration.
Merge is gated on Workflows PR #411 qualification and merge; the support PR keeps
the legacy source until then. No release tag is changed.

The deprecated source, tests, lock and dedicated CI/build job are removed. General
lock/link/lint jobs no longer refer to that tree. The maintained insertion check
now uses numerical controls only, with unchanged acceptance limits. Kernel source
attributions and historical parity tooling remain; parity installs the old solver
only in its pinned detached reference checkout.

All six maintained wheels and source archives build without the deleted tree.
Artifact boundaries and the packaged capability manifest pass. A separate wheel
installation imports all six packages from its installed wheel directory, finds
no legacy package, and reads the capability manifest. It reuses pinned numerical
dependencies; the independent Workflows clean installation is reported separately.
All four CPU insertion/hold/withdrawal cases pass their existing limits. The
unchanged solver code retains the support stage's full-suite result (1,549 passed,
22 skipped). Final Workflows Arena tests pass (1,717 passed, 8 skipped).

Raw build, artifact, wheel-import and insertion evidence is retained in Workflows
`runs/endoluminal_navigation/20261214_legacy_retirement/physics-deletion-*`.
Performance and remaining live qualification results belong to the Workflows
report and do not imply performance parity.
