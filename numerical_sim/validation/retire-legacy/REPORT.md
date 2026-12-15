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
