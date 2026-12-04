# External composition

A generated catheter drives a grasper that picks up, moves and releases a tissue
block in two worlds. Runs eager and captured CUDA physics. The mount is one-way:
tool reactions are not fed back into the catheter.

From `numerical_sim/`, using a new environment path:

```bash
uv build --all-packages
uv venv --python 3.12.12 /tmp/i4h-composition
uv pip install --python /tmp/i4h-composition/bin/python \
  dist/i4h_physics-*.whl dist/i4h_endoluminal-*.whl dist/i4h_surgical-*.whl
uv pip install --python /tmp/i4h-composition/bin/python ./examples/composition \
  "newton @ git+https://github.com/newton-physics/newton.git@8cb799e785406b25c800de2a55a0599695e5d3a0"
uv pip check --python /tmp/i4h-composition/bin/python
/tmp/i4h-composition/bin/i4h-mount-example
```

Newton's Git URL must be a direct requirement on the example install too; see
[built-package installation](../../README.md#install-built-packages-with-uv).
The simulation requires CUDA but no production assets. The implementation is in
[src/i4h_mount_example](src/i4h_mount_example).
