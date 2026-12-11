# i4h-host

Shared case composition, procedure construction, camera geometry, appearance and
control enumeration. `i4h_host.handoff` provides a bounded GPU frame ring, ordered
worker commands, a latest-value input mailbox and pacing, without a renderer or
device dependency. Viewers and domain packages collect their own snapshot data.

Install the [workspace](../README.md#quick-start), or install the domains you need
alongside `i4h-host`. Procedure construction requires `i4h-host[assessment]`.

```python
from i4h_host.composition import load_case
from i4h_host.controls import controls

sim = load_case("two_worlds", device="cpu", data="/absolute/path/to/data")
for control in controls(sim):
    print(control.id, control.actions.shape)
sim.step()
sim.reset([0])
```

Composition discovers installed surgical and endoluminal domains. Explicit
`loaders` and `systems` mappings select custom constructors instead.
See the [assessment example](../assessment/README.md) to add a procedure and
[usage and integration](../DOCUMENTATION.md) for reset and state ownership.
