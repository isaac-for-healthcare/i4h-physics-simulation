# Usage and integration

Start with the [quick start](README.md#quick-start). Package READMEs cover
[physics](physics/README.md), [surgical cases](surgical/README.md),
[catheters](endoluminal/README.md), [assessment](assessment/README.md),
[host utilities](host/README.md) and [Isaac Lab](isaaclab/README.md).
Runnable workflows are listed in [examples](examples/README.md).

## Cases and assets

Case loaders accept a bundled name, YAML path or Python mapping. A case contains
`sim`, `assets` and an ordered `systems` list; surgical cases can add `instruments`,
and task cases can add `procedure`. System references name earlier entries by `id`.
Use an existing domain case as the starting point for a custom case.

Pass `data="/absolute/path"` to a Python loader, or set `I4H_DATA`, to resolve
`${DATA}` paths. Command-line launchers also accept `--data`. Packages neither
search for a checkout nor download missing assets.

## Stepping and reset

`load_case()` returns a `Stepper`. `sim.step()` advances one physics sample and
prepares the runtime on first use. Change structural settings on the Stepper,
then prepare again:

```python
sim.substeps = 8
sim.iterations = 8
sim.prepare()
sim.step()
sim.reset([0])
```

Reset restores selected worlds' physical state and command defaults. An empty
selection does nothing; other worlds remain unchanged. Hosts construct and update
[assessment](assessment/README.md) separately, once per completed physics sample,
and reset it after physics and any reset events.

Newton Model, State and Control own persistent numerical data. Systems hold views
and run in order: `step_start`, `substep_start`, iterations, `substep_end`, `step_end`.
`step_commit` then publishes accepted-step evidence once. A proxy trial runs all
physical hooks; only the final successful coupled solve commits evidence.
Structural changes require preparation outside CUDA capture. Preparation rejects
active instrument consumers and catheter controllers whose required producer is
disabled, and clears disabled producers' transient signals and reactions.

## Positions and commands

For standalone physics, read a body's positions with:

```python
import warp as wp

body = sim.scene.body("block")  # two_worlds case
positions = sim.scene.field("q", body)
xyz = wp.to_torch(positions)  # shape (envs, capacity, 3), no copy
```

Use `flags & 1` from the body's `flags` field to select active particles. A
centreline body's positions are its nodes, not its rendered skin. Control systems
are available through `i4h_host.controls.controls(sim)`; each exposes an `actions`
array. Domain READMEs describe the action layouts.

Hosted components expose `component.positions(body)` as `(envs, 3 * capacity)`
Torch views. Call `component.sync_views()` before reading outside the host's
physics callback. Standalone CUDA consumers must order their stream after Warp.
After teleporting particles, call `initialize_particle_history` on the component
or physics binding; direct binding callers must also order their writes.
Discard old views after a hard rebuild or close.

## Save and restore

Rod and centreline loaders accept `variants`, selected in environment order as
`environment % variant_count`. Rod variants can override placement, startup
frames, rest curvature, rest lengths and per-node mass; node count and radius
remain shared. Normalized instrument region membership must agree across variants.
Mixed centreline trees retain their own edges, radii, roots and pins. Spare nodes,
segments and bend pairs are inactive. `padding: [nodes, segments, bend_pairs]`
reconstructs a recorded world's capacities and is rejected if it truncates any
anatomy or omits required spare slots.

Rod live parameters retain shared scalar/vector inputs. An explicit
`{per_env: [value_for_env_0, value_for_env_1]}` mapping supplies one row per world.
Catheter `distal_free_nodes` accepts a shared integer or one integer per geometry
variant, so the same physical free-tip length can use different segment counts.
Mount `offset` retains its shared `(position, quaternion_xyzw)` form and also
accepts `{per_env: [(position, quaternion_xyzw), ...]}` for patient-specific
introducers. Per-world inputs must match the environment count.

Allocate a separate State and cloned Control from the same Model, prepare, then
save or restore at a completed step boundary:

```python
sim.prepare()
saved_state = sim.model.state()
saved_control = sim.model.control(clone_variables=True)
sim.physics.save(saved_state, saved_control)
sim.step()
sim.physics.restore(saved_state, saved_control)
```

These calls copy i4h State/Control fields and owned particle rows. They exclude
host rigid state, rigid solver history, time, episode counters, assessment and
recordings. Both rebuild contact search trees, which can affect later floating-point
rounding. CUDA bitwise continuation is not guaranteed. In Lab, restore host state,
call `forward()`, then restore i4h rows last.

## Host integration

`I4hComponent` embeds physics in an Isaac Lab scene. Lab owns allocation, stepping
and decimation; the hosted binding has no `step()` method. MuJoCo-Warp handles rigid
bodies. Featherstone is rejected because it also integrates particles.

Mounted tool poses follow their rigid bodies. With `two_way` coupling, the rigid
solver receives the previous physics step's reaction. Catheter reactions require
`rod_direct`; physical rotational inertia is needed for meaningful root moments.
Haptic `ToolForce` output is separate from the coupling reaction.
`mounts.set_feedback(bool)` clears pending loads on either transition; captured
steps read the live device mask while diagnostic reaction estimates remain active.
Ordinary manager resets restore Physics first, run host events, flush host writes
and selected robot FK, then place mounted geometry before history and assessment.
Straight catheters rebase from their previous mount; patient-fixed routes stay fixed.
Restored episodes use their separate host restore path.

`i4h_physics.proxy_coupling.ProxyCoupledSolver` runs the same mounts through Newton's
`SolverCoupledProxy` instead, where Newton 1.8 or newer is available. The rigid solver
is the proxy source and owns every body, joint and shape; the i4h entry owns no Newton
rows and steps the bound `I4hSolver` in place. The harvest is the constraint-multiplier
wrench in the world frame about the body's centre of mass, because Newton's default
momentum harvest reads zero for a kinematic root. One `staggered` pass reproduces
`CoupledSolver`; `iterations >= 2` re-solve each step against the relaxed reaction and
restore the i4h rows between passes through `Continuation`. Reset clears the selected
worlds' feedback and diagnostic estimates; cache-only reset preserves them.
Isaac Lab keeps sequential coupling as its default. Proxy coupling is opt-in.

Portable component continuation includes `proxy_feedback_v1`, a float32 array
`[selected_worlds, unique_mounted_bodies_per_world, 6]`, plus a validated layout
identity. Body order follows mount declarations, deduplicating shared bodies.
Force and torque use component axes about the body's COM; restore rotates into
the destination world and scatters through its Newton body and mapping tables,
including per-world Aitken mappings. All fields validate before writes. Hosts
still own robot, controller, task and provenance state. Raw `feedback_state()`
arrays are for same-allocation snapshots, not portable recordings. New proxy
recordings require this format; replay older recordings with their original revisions.

Positions and commands use the component frame; quaternions use XYZW. The host
applies environment placement at the boundary. Shipped cases do not share a verified
SI calibration: report case-coordinate units unless a case is independently calibrated.
This includes the wall and vessel displacement of the shipped endoluminal cases: no
case-unit to millimetre scale is defined, so a millimetre value or tolerance for them is
not claimed. Cases explicitly authored and calibrated in metres are not affected.

## Known limitations

- Change `substeps`, `iterations` and `debug` on the Stepper, not `sim.physics`,
  then call `prepare()`; binding setters can bypass graph invalidation.
- Rebuild the runtime when changing system membership; observable publishers can
  otherwise retain removed sources.
- Stock Warp 1.17.0 has known HashGrid capture failures; the opt-in regression tests
  remain in the suite. A CPU pass does not establish fluid CUDA-graph correctness.
- GPU float atomics can produce run-to-run trajectory differences. Tests retain
  their numerical limits; save/restore does not guarantee bitwise GPU replay.
