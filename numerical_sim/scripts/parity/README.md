# Catheter parity reference setup

The deprecated package is absent from the maintained tree. This historical
reference is installed only in its own pinned detached checkout/environment;
maintained numerical packages and Workflows do not import it.

Run from `numerical_sim/`:

```bash
scripts/parity/setup_reference.sh
.parity/reference/venv/bin/python scripts/parity/catheter.py run --engine reference --out parity/reference.npz
```

Setup requires the local `v0.9.0` tag at revision
`50056196775fc0ed8cca03bf16144fe71d183ca7`, matching the harness's
`REFERENCE_REVISION`. If the tag is missing, fetch it with:

```bash
git fetch --no-recurse-submodules origin tag v0.9.0
```

The source is a detached Git worktree in `.parity/reference/src`, and the
reference environment is in `.parity/reference/venv`. The Git metadata lets
the harness verify the imported package's revision and record its source status.
Setup reuses an existing checkout only when its revision matches and it has no
tracked changes. It never resets or overwrites an existing source directory.

Earlier setup versions extracted an archive without Git metadata. Preserve that
directory and choose a new destination when migrating:

```bash
scripts/parity/setup_reference.sh .parity/reference-versioned
.parity/reference-versioned/venv/bin/python scripts/parity/catheter.py run --engine reference --out parity/reference.npz
```

Manage the reference source with `git worktree` commands; deleting the parent
setup directory directly leaves a stale worktree registration.
