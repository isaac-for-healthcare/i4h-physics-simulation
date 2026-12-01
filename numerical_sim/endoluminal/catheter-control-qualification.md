# Catheter control qualification: NVBugs 7048506, 7048540, 7048555

## Contracts

**7048506:** compare an uncommanded environment with its matched zero-command
trajectory, using identical initial state, step count, timestep and execution
mode. Retain the componentwise position ceiling `atol=1e-3, rtol=1e-4` in
case-coordinate units. Settling from the initial state is not command leakage.
Masked reset must preserve unselected state exactly.

**7048540:** public selection of `block_jacobi` raises `ValueError` before solver
allocation or kernel compilation and directs callers to `block_thomas`. This
disables an unqualified backend; it does not repair or qualify that backend.
The default backend and internal local-block contact solve remain unchanged.

**7048555:** measure every completed frame through 60 insertion, 60 hold and
60 withdrawal frames, with a straight hard guide and no gravity, wall collision,
rotation command or tip-bend command. The guide is tested both along +X and
rotated to +Y with a translated origin, in one and two environments.

| Measurement | Approved limit, case-coordinate units |
| --- | --- |
| Integrated-target error, when exposed by the control API | <= `1e-4` |
| Root axial advance error against commanded velocity integral | <= `1e-5` |
| Guided-shaft Euclidean distance from guide line | <= `1e-4` |

Target and root bars retain the ceilings in
`tests/runtime/test_rods.py::test_insertion_follows_the_target`; the shaft bar
applies the existing guide-coordinate ceiling to Euclidean lateral distance.
Exclude the root and the
configured free distal nodes from the shaft metric, checking the root separately.
Only shaft nodes currently inside the guide interval participate; empty
eligibility fails. Free-tip motion is not constrained by the shaft contract.
The legacy API exposes no target accumulator, so its target error is explicitly
unavailable; its root is still checked against the commanded velocity integral.
These numerical regression bars are not physical calibration claims.

Negative fixtures reject insufficient root advance/withdrawal, incorrect targets,
lateral shaft drift, non-finite positions and empty eligibility, and accept
excluded free-tip motion. Qualification helpers live outside production packages.

## Reproduction

From `numerical_sim/`, install the locked environment with
`uv sync --locked --group dev`. Set `I4H_DATA` to the production asset directory.
Keep GPU jobs sequential. Create the ignored output directory before running:

```bash
mkdir -p .tmp_tests/catheter-control
uv run pytest tests/runtime/test_rods.py::test_aorta_env_isolation tests/packages/test_insertion_qualification.py -q
PYTHONPATH=../physics_simulation/endoluminal/catheter-vasculature-solver/src uv run pytest ../physics_simulation/endoluminal/catheter-vasculature-solver/tests/test_backend_qualification.py -q
PYTHONPATH=../physics_simulation/endoluminal/catheter-vasculature-solver/src uv run python scripts/qualify_track_insertion.py --device cpu --output .tmp_tests/catheter-control/insertion-cpu.json
PYTHONPATH=../physics_simulation/endoluminal/catheter-vasculature-solver/src uv run python scripts/qualify_track_insertion.py --device cuda:0 --output .tmp_tests/catheter-control/insertion-cuda.json
uv run pytest tests/runtime tests/packages -q -rs
```

`qualify_track_insertion.py` records measurements, limits, per-phase acceptance
and first failing frame, and returns nonzero if any fixture fails. Raw output
stays in the ignored directory. No scene, physical coefficient, dependency pin
or consumer repository changes are required by these fixes.

## Evidence and limits

The original qualification campaign used x86_64, RTX PRO 6000 Blackwell, Python
3.12.12, Warp 1.17.0 and pinned Newton `b70ad54`. It recorded 12 passing isolation
cases (static/shell/centreline, 60/100 steps, eager/captured), seven passing backend
tests, eight passing CPU insertion fixtures and 16 passing CUDA fixtures. Worst
root error was `5.34e-6`. Every measured uncommanded-world catheter/wall difference
was zero. Tests compare with the unchanged tolerances, not those observed zeros.

The broader campaign's numerical suite passed, while the optional legacy Newton
wrapper failed on removed `Model.contacts()` under this Newton pin. The same
failure reproduced on untouched main. That compatibility problem is not fixed
by disabling `block_jacobi`. Missing Isaac Lab, optional rendering and opt-in
HashGrid coverage must be reported separately from passing headless tests.
No AArch64, physical-device or new visible-simulator qualification is claimed.

Coupling convergence, lumen-containment failures, original benchmark/patient
evidence, calibration and naming approval remain separate work.

## Patient-frame follow-up

[Patient-track qualification](patient-track-qualification.md) records the
construction-time pose API, the corrected patient-bundle insertion recipe and
revalidation of the same insertion limits for NVBugs 7048529/7047862/7048555.
