# Draft QA handoff for NVBug7203807 — not posted

Keep the bug open. The typed catheter/guidewire and SI section-stiffness API is
implemented separately, with small-load analytic and passive-tip qualification.
This does not establish full DLV-010-38 / PHYS-END-F11–F14 completion.

Latest update: the user selected a provisional static-vessel tolerance of 1e-4
scene units (0.5% of catheter radius); 1e-6 was a numerical test choice, not a
demonstrated physical requirement. Clearance remains 1e-6 and edge error 1%.
Full-speed corrected-startup CPU reruns still fail: 4 passes at frame 912 and
8 passes at 988 on edge length; 16 passes at 989 on edge length and vessel;
32 passes at 990 on vessel residual (7.161982e-4); 64 passes at frame 987 on
vessel residual (5.594883e-4) with edge error 0.533867% and passing clearance.
All five CPU budgets fail before reaching the full insertion limits.
See results/vessel-1e-4/summary.json for completed rows. The stricter-tolerance
results below remain historical evidence, not the current acceptance verdict.

F14 remains blocked, but the corrected startup changes the failure substantially.
The previous straight instruments extended into the vessel before insertion.
Their roots are now retracted so the catheter tip starts at entry and the wire
tip starts one scene unit behind; both guides end at entry and guide the tips.
Travel limits match the full track lengths. With that placement all CPU budgets
{4,8,16,32,64} pass 300 zero-command frames, and 300 low-rate insertion frames
pass both the ordinary CPU schedule and the 4-pass CUDA eager candidate.

At full keyboard insertion speed, every CPU candidate still fails the unchanged
vessel-residual gate before reaching its travel limit. Budget 64 first fails at
frame 665, insertion 5.541668, residual 1.428463e-5 scene units against 1e-6.
Peak edge error through that frame is 0.075591% (limit 1%); wire clearance passes.
CUDA graphs also fail deeper insertion for completed budgets 4,8,16; remaining
CUDA budgets were stopped after all CPU budgets failed. No full-depth pass is
claimed. The archived original negative control still reproduces 0.031558262
scene-unit centerline distance at frame 3 against 0.007 available clearance.
See REPORT.md and results/retracted-startup/summary.json for exact local source,
case snapshots, actual frame counts and raw per-frame data.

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
