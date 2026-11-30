# External composition example

Install this directory separately after installing the physics, endoluminal and
surgical wheels. From `numerical_sim/`, using a new environment path:

```bash
uv build --all-packages
uv venv --python 3.12.12 /tmp/i4h-composition
uv pip install --python /tmp/i4h-composition/bin/python \
  dist/i4h_physics-*.whl dist/i4h_endoluminal-*.whl dist/i4h_surgical-*.whl
uv pip install --python /tmp/i4h-composition/bin/python ./examples/composition \
  "newton @ git+https://github.com/newton-physics/newton.git@b70ad54cfcaf7570907d3a3aad6c60acc7443c33"
uv pip check --python /tmp/i4h-composition/bin/python
```

Although the wheels are already installed, uv resolves this example's
`i4h-physics==0.9.0` requirement by name. Supply Newton's Git URL as a direct
requirement on this install too; otherwise uv rejects the transitive URL
dependency (NVBug 7163738). The URL must match the qualified pin in
`physics/pyproject.toml`; see the [built-package installation guide](../../README.md#install-built-packages-with-uv).

Then run `/tmp/i4h-composition/bin/i4h-mount-example` in a CUDA-capable environment.
All rod, tet and jaw geometry is generated; no production assets are replaced or
required. Installing the packages itself does not require a GPU.

At `step_start`, the custom OneWayMount copies the last completed rod-tip position into tool commands before instrument control executes. Its ordinary MountState sidecar owns grip, sample count and copied pose arrays and resets them explicitly. The example grasps, displaces and releases a block with two isolated environments in eager and captured execution. This is an explicitly one-way mount; tool reaction is not fed back into the rod. It does not demonstrate two-way robot coupling.
