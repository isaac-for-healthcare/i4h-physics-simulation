# Draft QA handoff for NVBug7203807 — not posted

Keep the bug open. The typed catheter/guidewire and SI section-stiffness API is
implemented separately, with small-load analytic and passive-tip qualification.
This does not establish full DLV-010-38 / PHYS-END-F11–F14 completion.

F14 remains blocked: an elasticity-aware contact schedule fails from frame 1
at every tested coupled budget {4,8,16,32,64}. At 64 passes it retains 3.169%
peak edge error, 4.539 mm excess catheter/guidewire clearance and 0.649 mm static
vessel residual. The original negative control still reproduces 31.558 mm
centerline distance at frame 3 against 7 mm available clearance.

For API QA, use the public `Catheter`, `Guidewire`, `CurvedTip`, `DeviceAssembly`
and distinct runtime handles in `examples/endoluminal_devices.md`. A guidewire's
curve is passive material rest shape; its commands are insertion and rotation.
The SI material path accepts EA/GA/EI/GJ or E/nu with an annular/solid section.
Only the stated local fixture, loads, resolutions and timesteps are qualified;
this is not a clinical-device calibration or hardware qualification.

Do not record a dual-device Workflows acceptance or close this bug until a
contact candidate passes all every-frame geometry/strain gates and the complete
CPU/CUDA, reset/continuation, recording/replay and visible-workflow matrix. No
release tag, release-default dependency pin, merge or NVBug update was performed
as part of this draft handoff.
