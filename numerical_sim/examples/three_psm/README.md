# Three PSM chole

A partial GTC scene: three dVRK PSM arms, two Cadiere graspers (`420049`) and a
diathermy hook (`420183`). Isaac Lab runs the robots; i4h runs tissue, grasping,
heat and thermal cuts, with optional blood and bile. Isaac Lab or Slang shows the arms and anatomy
together.

The supplied scene and newly prepared ultra scenes use 8 substeps and 8 constraint
iterations, with fluid pools, fluid contacts and bleeding removed. Set
`fluids: true` in the scene YAML to restore blood and bile.
Static organ contact with the abdominal cavity is enabled by default
(`cavity_contact: true`). Set it to `false` to disable those collision systems.

Use the [supported Lab environment](../../isaaclab/README.md#isaac-lab-compatibility)
and production data. From `numerical_sim/`, open Isaac Lab's Newton GL viewer
without the standalone simulator:

```bash
export I4H_DATA=/absolute/path/to/data
python -m i4h_isaaclab.three_psm.run --render lab --config examples/three_psm/scene.yaml
```

Physics stays at 60 Hz with 30 Hz control and 100 mm/s translation.

Tools matching a mesh in the base case inherit that case's collision geometry.
The default graspers use the standalone jaw radius, spacing and mirrored offset;
graspers and hook retain the wrist and shaft contact chains. The robot supplies
the mounted pose, while i4h handles these proxies against tissue. Jaw proxies
follow the tip mount; the wrist chain joins the jaw hinge to `psm_tool_roll_link`,
and the shaft chain extends proximally toward `psm_main_insertion_link`. These
proximal chains use native link positions rather than the articulated tip's axis.
Other catalog tools keep their catalog geometry. Distal-only tool rendering avoids duplicating
the robot's visible shaft and wrist.

Use the **Three PSM** sidebar to select an arm, hold movement/rotation buttons,
open/close graspers or hold hook energy. Mouse and keyboard control the camera.
The sidebar also has reset, one-way coupling and camera presets. This is a flat
colour geometry view; Slang's textures and solver/system panels are unavailable.

For the full Isaac Sim UI and RTX viewport, activate Isaac Sim's Python environment
alongside the supported Lab dependencies and run:

```bash
python -m i4h_isaaclab.three_psm.run --render kit --config examples/three_psm/scene.yaml
```

Use the **Three PSM** window for arm controls and the Isaac Sim viewport for the
camera. Newton/i4h still run the physics. Tissue uses the case's base diffuse,
normal and specular maps; burn and blood texture layers are currently Slang-only.
This view does not require the standalone simulator or OVRTX. Moving geometry
with shared vertices, smooth normals, UVs and live cut indices is written to
Fabric on the GPU without per-frame CPU vertex copies. The static abdominal cavity
is visible in this view; organ collisions against it follow `cavity_contact`
(enabled by default).

For Slang, install the standalone bridge with its Slang dependencies and run
`python examples/three_psm/run.py --config examples/three_psm/scene.yaml`.

## MiniMou control

With the standalone bridge and Follou SDK installed in the Lab environment, use
the bridge entry point with any viewer (`lab`, `kit` or `slang`):

```bash
python -m i4h_isaaclab_standalone.three_psm --input minimou --render lab \
  --config examples/three_psm/scene.yaml
```

One MiniMou controls the selected arm. Select an arm in the viewer (Slang also
accepts **1/2/3**); other arms hold position and grip. Device translation and
rotation drive the robot, and squeezing closes the selected grasper. For the
hook, release fully after selecting it, then squeeze to energise; release stops
energy. Hold **Left Ctrl** in Slang or Lab to clutch: arms and grasps hold while you
reposition MiniMou, with hook energy off. Release to reanchor tracking. Right Ctrl
retains the camera slow-motion modifier. **Pause device / recenter** in Lab/Kit,
or **Space** in Slang, toggles input pause. Resuming, switching arms, resetting or recovering tracking
re-anchors the pose without a jump.

Use `--follou-device-index 1` for another device, `--motion-gain 0.5` for smaller
movements, or `--no-device-rotation` to keep orientation fixed. `--axis-map x,-z,y`
is the default mapping after the device adapter's X mirror.

Force feedback is off by default. `--haptics` enables the existing servo,
conditioning, stale-sample cutoff and shutdown zeroing, with a 0.5 N ceiling
(`--max-force-n` can lower it) and `--force-gain 0.01` N per simulation force unit.
It is independent of one-way robot coupling. This mapping is not calibrated for
the three-arm anatomy; physical-device operation and force direction still need
hardware verification. Device control requires one environment and a visible
viewer. The native Lab/Kit commands above retain no standalone dependency unless
you launch through this optional device bridge.

The included [scene.yaml](scene.yaml) uses life-size medium anatomy. For the GTC
ultra bundle, prepare a separate copy first:

```bash
python -m i4h_isaaclab.three_psm.prepare_anatomy \
  --source /absolute/path/to/choly-ultra \
  --output /absolute/path/to/choly-ultra-repaired \
  --scene /absolute/path/to/scene-ultra.yaml
python -m i4h_isaaclab.three_psm.run --render lab --config /absolute/path/to/scene-ultra.yaml
```

Preparation corrects inverted tetrahedron winding without moving vertices or
removing cells. It rejects flat cells and records source hashes and changed cell
IDs in `three-psm-provenance.json`. Original files stay unchanged. The generated
YAML selects root-level centrelines and the ultra bundle's connector directions.
Existing output paths are never overwritten.

The generated ultra profile also uses experimental stiffer fat/gallbladder PBD
coefficients, fixed liver attachments and 8 substeps/iterations to limit the
large sag seen with the medium profile. These are explicit YAML settings, not
mesh edits or calibrated tissue properties. Stretch tearing is disabled; tissue
removal comes from hook energy.

The scene YAML selects the base anatomy/solver case and catalog instrument IDs.
`--catalog /path/to/instruments.yaml` selects a catalog;
`--usd /path/to/psm.usd` overrides the published PSM asset.

Slang keyboard controls:

- **1/2/3:** select left grasper, right grasper or hook. Other arms hold position.
- **A/D, W/S, Q/E:** move along world X/Y/Z.
- **U/O, I/K, J/L:** roll, pitch and yaw.
- **F/V:** close/open the selected grasper. Holds persist when changing arms.
- **Hold Shift:** energise the selected hook. Release to stop.
- **R:** reset all anatomy, tools, cuts and fluids. **Space:** pause input.
- **Hold Left Ctrl:** clutch MiniMou; release to resume from its new pose.
- **F1:** standard solver/system panels. **P/N:** pause physics/single step.

One-way coupling starts on: contact forces are reported without arm feedback.
Uncheck it in **Three PSM** for two-way coupling. The setting survives resets.

Hook energy drives native local tetrahedron cutting and heat damage. With fluids
enabled, reaching a vessel's centreline with the energised cutting geometry starts blood or bile
emission; pressing energy in free space creates no cut. This is a simplified
energy-cut model, without a thermal dose requirement for vessel severing.
This version uses the native cystic artery/duct model, without the GTC branch
extensions or clip tools. It retains the life-size case's uncalibrated mechanics
and thermal settings and is an interactive example, not a qualified training task.

Headless construction check (no viewer):

```bash
python -m i4h_isaaclab.three_psm.run --steps 10 --num-envs 2
```

## Threaded viewing (draft)

CUDA `--render lab` and `--render kit` runs use independent physics and display
loops. `--render-fps 30` caps display updates; `--no-threaded` uses the serial
loop. The Slang bridge needs the coordinated standalone update. Existing scene
physics, tool speeds and control mappings are unchanged by this threading work.
See [threaded viewing qualification](../../isaaclab/README.md#threaded-interactive-robot-viewing-draft)
for the architecture and remaining validation.
