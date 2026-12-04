# Testing policy

Follow [CONTRIBUTING.md](CONTRIBUTING.md) for setup, implementation conventions and
available checks. Run commands from `numerical_sim/`.

- Do not run tests automatically. Run them only when explicitly requested by the
  developer; a request to implement or fix something does not itself request tests.
- Changes to shared solvers, batching, CUDA capture, stream ordering or reset
  require notifying the developer that the full test suite is recommended. Explain
  briefly which change warrants it, but do not run the suite automatically.
  Recommended command:
  `I4H_DATA="$PWD/data" uv run pytest tests/runtime tests/packages -q`.
  Set `I4H_DATA` to the actual production asset directory if it differs.
- When tests are requested, choose checks relevant to the change. For numerical
  changes, consider eager and CUDA-graph execution, finite state, environment
  isolation and masked reset. Recommend rendering, recording, Isaac Lab,
  teleoperation, parity or performance checks when those paths change; do not run
  them automatically. Physical devices require separate hardware qualification;
  fake-device checks do not establish hardware readiness.
- Documentation-only changes need documentation and whitespace review rather
  than runtime tests.
- Reuse the pinned environment and compilation caches. Avoid concurrent GPU test
  runs that introduce contention, especially for performance measurements.
- State when tests were not run. Report passed, failed, skipped and unavailable
  checks clearly when tests are requested. Missing CUDA or
  production assets can skip substantial coverage; report those limits explicitly.
  Do not weaken assertions or numerical tolerances to make tests pass.

Do not rerun or broaden tests beyond the developer's request. Keep timing estimates out of this policy; use
`pytest --durations=20` to identify slow tests when needed.
