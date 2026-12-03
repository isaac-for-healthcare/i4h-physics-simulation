# i4h-assessment

Measures procedure progress, rewards, success and timeout after physics steps.
It does not step physics or own a viewer.

Use the [workspace setup](../README.md#quick-start). This example also uses
`i4h-host` and `i4h-endoluminal`:

```python
from i4h_host.composition import read_case, load_case, build_procedure

cfg = read_case("aorta_static_reach", data="/absolute/path/to/data")
sim = load_case(cfg, device="cpu")
procedure = build_procedure(cfg, sim, horizon_s=120.0)

for _ in range(60):
    sim.step()
    procedure.update(sim.dt)
print(procedure.results())

sim.reset([0])
procedure.reset([0])
```

Call `update()` once per completed physics sample, before reading rewards or
terminations. Reset physics and any host reset events before resetting assessment.
`load_case()` alone does not construct or advance a procedure.

Custom measurements are passed explicitly to
[Procedure](src/i4h_assessment/executor.py). The earlier host horizon or procedure
timeout wins. Assessment state is separate from physics save/restore.
