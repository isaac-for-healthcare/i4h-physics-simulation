# Build a simulation case

This tutorial builds a liver with a grasper, then a catheter in a static and a
deformable aorta. Start with the asset descriptions, add the systems that act on
them, then choose a host. Assets alone do not simulate anything.

There are two equivalent ways to author these cases:

- **YAML:** write `sim`, `assets`, `instruments`, `systems` and `render` sections.
- **Python:** build those descriptions in code and explicitly construct the Newton
  Model, State, Control and solver. No case YAML needs to be loaded.

The Python versions follow Newton's
[construction, step and render pattern](https://github.com/newton-physics/newton/blob/main/newton/examples/cloth/example_cloth_hanging.py).
They use i4h systems for the tissue and catheter mechanics.

## 1. Build the liver and grasper YAML

Create a file called `liver_grasper.yaml`. The complete result is
[provided here](liver_grasper.yaml); the steps below explain how it is assembled.
The meshes already exist in `data/`: this tutorial authors a simulation, not new anatomy.

### Set the clock and coordinate frame

```yaml
sim:
  device: cuda:0
  dt: 0.016666667
  substeps: 8
  iterations: 8
  envs: 1
  gravity: [0.0, -9.81, 0.0]
```

This is 60 physics samples per simulated second, with eight substeps and eight constraint
iterations per substep. The liver is Y-up. Keep these settings while building the
case; changing them also changes the response of the position-based constraints.

### Load and support the tissue

```yaml
assets:
  liver:
    type: tet_vtu
    path: "${DATA}/liver/liver.vtu"
    density: 1060.0
    pins:
      - {type: sphere, center: [0.043204, 0.049667, -0.161994], radius: 0.138611}
    parts:
      liver: {spring: 1.0, volume: 1.0, visual: {set: "${DATA}/textures/liver"}}
```

`tet_vtu` loads vertices and tetrahedra; density sets particle masses. The sphere
selects vertices to hard-pin so the liver does not fall away. Its centre and radius
come from the bundled liver fixture. `spring` and `volume` are numerical constraint
coefficients, not Young's modulus. `visual` selects appearance without changing mechanics.
`${DATA}` is resolved from the explicit data path or `I4H_DATA`.

### Add the grasper

Add an `instruments.grasper` entry. In the complete file:

- `kind: grasper` selects jaw kinematics and grasp behavior.
- `mesh` points to `dvrk_420049.usdc`; `prims` identifies its shaft, body and two jaws.
- `initial.position: [0.04, 0.02, 0.12]` places the tip in front of the liver.
- `trocar: [-0.15, 0.25, 0.2]` defines the pivot through which the shaft passes.
- `shaft_spheres` and `jaw_spheres` define collision proxies. The visual mesh alone
  does not create tissue contact; retain proxy dimensions matched to this instrument.

### Add the systems in dependency order

```yaml
systems:
  - {type: particles, max_velocity: 5.0}
  - {type: tet, body: liver}
  - {type: surface, tet: tet}
  - {type: instrument_control}
  - {type: instrument_contact, instruments: instrument_control, surface: surface}
  - {type: grasp, instruments: instrument_control, contacts: instrument_contact}
  - {type: volumetric_grasp, instruments: instrument_control, body: liver}
```

| System | Why it is present |
| --- | --- |
| `particles` | Integrates velocities and positions |
| `tet` | Solves tissue edge and volume constraints |
| `surface` | Maintains the tissue surface used by contact and rendering |
| `instrument_control` | Updates the grasper pose and jaws from commands |
| `instrument_contact` | Resolves tool/tissue contact |
| `grasp` | Maintains grasps using surface contacts |
| `volumetric_grasp` | Maintains particle bindings to jaw spheres |

References name earlier system IDs. An omitted `id` defaults to the system type,
so `tet: tet` refers to the earlier `tet` entry. Give repeated system types unique IDs.
Keep contact before grasp. There are no cutting, thermal, fluid or reward systems.

### Add a camera

The file's `render` block selects Slang, a camera at `[0.0, 0.03, 0.45]`, Y-up,
a near plane of `0.005`, and environment lighting. Camera and texture settings
change presentation; they do not add physical constraints. First check that the
liver is supported and the grasper is visible, then test contact, jaw closure and release.
A visible scene alone does not establish a successful grasp or calibrated mechanics.

## 2. Build the static aorta case

Use [aorta_static.yaml](../endoluminal/src/i4h_endoluminal/cases/aorta_static.yaml)
as the complete result, or read `aorta_case()` in [minimal_cases.py](minimal_cases.py).
Assemble it in this order:

1. Set Z-up coordinates, zero gravity, 60 Hz, eight substeps and one iteration.
2. Add a `rod` asset named `catheter`: start `[0, 0, 1]`, direction `[1, 0, 0]`,
   192 nodes, segment length `0.05`, radius `0.02` and mass `1.0` per node.
3. Add a `lumen_geometry` asset named `aorta`. Load `AortaWithVesselsStatic.usdc`,
   prim `/root/Mesh/Mesh_004`. Apply the file's scale, rotation and translation
   together so the lumen entrance aligns with the catheter track.
4. Add the following systems. The vessel has no deformation solver, so it stays fixed.

```yaml
systems:
  - {type: particles, damping: 0.99}
  - {type: rod_direct, id: rod, body: catheter, torsion: 1.0e9, bend: 0.1}
  - type: rod_drive_control
    id: catheter_control
    rod: rod
    track_length: 6.35
    tip_edges: 16
    upper: [6.35, 1.0e9, 1.5]
  - {type: rod_containment, body: catheter, mesh: aorta, search: 0.09}
```

`rod_direct` solves catheter mechanics. `rod_drive_control` integrates insertion,
rotation and tip-bend commands, then `rod_containment` projects catheter nodes
inside the fixed vessel. Use the supplied Z-up camera initially.
These are the shipped case's coordinate units; do not assume the dimensions are SI-calibrated.

## 3. Make the aorta deformable

Start with the static description. Make these changes, as shown in
[aorta_centreline.yaml](../endoluminal/src/i4h_endoluminal/cases/aorta_centreline.yaml):

1. Set the catheter node count to 128. Its 127 segments now span the `6.35`-unit
   guide, so the retracted tip starts at the entrance rather than inside the vessel.
2. Add this `centreline` block under `assets.aorta`:

```yaml
centreline:
  path: "${DATA}/vessels/aorta_centreline"
  root_position: [6.35, 0.0, 1.0]
  radius_scale: 1.0
  mass: 0.1
  inertia: 0.1
  endpoints_locked: true
  skinning: true
```

The bundle supplies centreline points, edges and lumen radii. `root_position`
selects the access root. Locked endpoints tether the tree; skinning makes the
visible mesh follow it. Geometry and centreline share the same vessel transform.

Set `guide_tip: true` on `rod_drive_control`, keeping the bent tip straight while
it remains in the guide. Finally replace `rod_containment` with these systems:

```yaml
  - {type: rod_pbd_material, id: vessel_material, body: aorta}
  - {type: rod_pbd, id: tree, body: aorta, sweeps: 4, bend: 0.1, twist: 0.1, angular_damping: 0.01}
  - {type: lumen_containment, body: catheter, centreline: aorta, catheter_max_delta: 0.01, vessel_max_delta: 0.01}
  - {type: drag, body: aorta}
```

The regional material system precedes the vessel solver. `rod_pbd` deforms the
tree; `lumen_containment` couples the catheter to that deforming lumen. `drag`
provides optional interactive tree manipulation. The bundle's small region YAML
supplies material metadata; it is separate from case authoring.

## 4. Author and run everything in Python

[minimal_cases.py](minimal_cases.py) creates all three descriptions directly in
Python. `liver_case()` adds the tissue and instrument; `aorta_case()` creates the
static case, then explicitly adds the tree when `deformable=True`.
It does not load or edit any existing case YAML.

In a new script saved under `examples/`, import and modify the descriptions:

```python
from minimal_cases import liver_case, aorta_case

case = liver_case("/absolute/path/to/data")
case["sim"]["envs"] = 2
case["instruments"]["grasper"]["initial"]["position"] = [0.04, 0.02, 0.14]

static_case = aorta_case("/absolute/path/to/data")
deformable_case = aorta_case("/absolute/path/to/data", deformable=True)
```

These are the descriptions consumed by the existing i4h authoring API. Persistent
fields must be declared before Newton finalization, so constructing runtime system
objects after `builder.finalize()` is not sufficient.

### Standalone: construct, step, render

[minimal_standalone.py](minimal_standalone.py) contains a small `Example` class:

1. `__init__()` resolves asset/system constructors, calls `author_case()`, creates a
   `newton.ModelBuilder`, adds each world, completes declarations, and finalizes
   the Model. It then allocates State/Control, binds systems and creates a Stepper.
2. `step()` writes commands, calls `sim.step()` and advances simulation time.
3. `render()` publishes the completed state and draws with Slang, outside capture.

The example advances the catheter with normalized rates `[0.1, 0, 0]`. For the liver,
it holds the tool pose and closes the jaws between one and two seconds. To implement
an approach-and-grasp controller, edit `step()` to move the tip before closing.
This simple jaw demonstration does not attempt automatic tissue acquisition.

Standalone instrument commands are physical `(envs, tools, 10)` arrays:
`[px, py, pz, qx, qy, qz, qw, grip, energy, fire]`. Quaternions are XYZW.
Catheter commands are `(envs, 3)` normalized insertion, rotation and bend rates.

### Isaac Lab: hand the description to the host

[minimal_isaaclab.py](minimal_isaaclab.py) passes the same mapping as
`I4hEnvCfg(case=case)`, selects `observe`, sets the world count and decimation,
constructs `I4hEnv`, and calls `env.step(actions)`.
Lab owns model allocation and physics stepping; do not create a second Stepper
inside its loop. Lab's default action interface is a flat normalized `(envs, actions)`
Torch tensor. Zero actions hold the instrument reset pose; the catheter example
sets insertion to `0.1`. No procedure means zero rewards and timeout-only episodes.

## Setup and commands

Requires Linux, Python 3.12, uv and an NVIDIA GPU. From the repository root:

```bash
cd numerical_sim
export NUMERICAL="$PWD"
export I4H_DATA="$NUMERICAL/data"
export STANDALONE="$NUMERICAL/../../i4h-standalone-simulator"
uv build --all-packages
```

For Slang, use a separate viewer environment. The standalone checkout pins older
numerical packages, so install this checkout's wheels and matching Newton afterward:

```bash
export VIEWER_ENV="$NUMERICAL/.venvs/tutorial-standalone"
UV_PROJECT_ENVIRONMENT="$VIEWER_ENV" uv sync --project "$STANDALONE" --locked --extra usd --extra render
uv pip install --python "$VIEWER_ENV/bin/python" --no-deps \
  "$NUMERICAL"/dist/i4h_{physics,surgical,endoluminal,assessment,host}-*.whl \
  "newton @ git+https://github.com/newton-physics/newton.git@8cb799e785406b25c800de2a55a0599695e5d3a0" \
  "warp-lang==1.19.0"
uv pip check --python "$VIEWER_ENV/bin/python"

"$VIEWER_ENV/bin/python" examples/minimal_standalone.py liver --data "$I4H_DATA" --render slang
"$VIEWER_ENV/bin/python" examples/minimal_standalone.py aorta_static --data "$I4H_DATA" --render slang
"$VIEWER_ENV/bin/python" examples/minimal_standalone.py aorta_centreline --data "$I4H_DATA" --render slang
```

Run one case at a time. This Python viewer is driven by `step()`; it does not install
the app's keyboard driver. Use `--steps 0` to keep its window open, `--render noop`
for headless physics, `--eager` to disable graph capture, or `--envs 2` to replicate it.
`--offscreen --save-frame /tmp/case.png` saves a Slang frame without opening a window.
Invoke the environment's Python directly: another project sync would restore older
packages. Keep the Newton URL equal to [physics/pyproject.toml](../physics/pyproject.toml).

For Lab, first complete its [patched environment setup](../isaaclab/README.md#isaac-lab-compatibility)
and simulator license setup. Install the six wheels without replacing host dependencies:

```bash
export LAB_PY=/absolute/path/to/qualified-lab-venv/bin/python
uv pip install --python "$LAB_PY" --no-deps "$NUMERICAL"/dist/*.whl
"$LAB_PY" examples/minimal_isaaclab.py liver --data "$I4H_DATA" --visualizer none
"$LAB_PY" examples/minimal_isaaclab.py aorta_static --data "$I4H_DATA" --visualizer none
"$LAB_PY" examples/minimal_isaaclab.py aorta_centreline --data "$I4H_DATA" --visualizer none
```

Use `--num-envs 2` for two Lab worlds. Slang remains the standalone viewer;
Lab uses its own rendering and camera APIs.

## Optional YAML export and keyboard control

To keep physics authored in Python but use the stock app's keyboard/UI driver,
export the description to a new YAML file:

```bash
"$VIEWER_ENV/bin/python" examples/minimal_cases.py liver --data "$I4H_DATA" --output /tmp/my_liver.yaml
"$VIEWER_ENV/bin/i4h-sim" /tmp/my_liver.yaml --data "$I4H_DATA" --render slang --input keyboard
```

Choose `aorta_static` or `aorta_centreline` to export the other cases. Existing output
files are not overwritten. Liver keys: I/K forward/back, J/L left/right, U/O down/up,
Space closes the jaws. Catheter keys: I/K insert/retract, J/L rotate, U/O bend.
P pauses, N single-steps and Backspace resets the app.

## More examples

[Core mechanics](core_synthetic.py) · [External composition](composition/README.md) ·
[Liver policy](liver_grasp/README.md) · [Coupled poke](coupled_poke/README.md) ·
[PSM coupled poke](psm_coupled_poke/README.md) ·
[ReachTarget training](../isaaclab/README.md#train-and-evaluate)

[Three PSM chole](three_psm/README.md): two graspers and a diathermy hook, with
energy cutting, heat damage and blood/bile in the standalone Slang viewer.
