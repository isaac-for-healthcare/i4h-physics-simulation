# CMR 03 V9 anatomy add-on

Extract this archive at the physics repository root. Existing V8 cases are untouched.
Common i4h grasper, environment and texture assets must already be installed.
This archive includes the opt-in positive-volume system and the tet_bundle loader
extension for part-restricted soft supports. The launcher binds those source files;
use the standalone simulator’s existing Python environment.

From the standalone simulator checkout, using its pinned environment:

```bash
/path/to/i4h-standalone-simulator/.venv/bin/python /path/to/i4h-physics-simulation/run_cmr_03_v9.py --render slang --input keyboard
```

Space closes the jaw; I/K move forward/back, J/L left/right and U/O down/up.
G toggles gravity, Backspace resets and Home restores the camera.

Read REPORT.md before interpreting this experimental reconstruction. Units are metres;
hidden anatomy, scale and mechanics are assumptions. No lumens, cutting or dissection.

Validated against physics base 22309b7 plus the included opt-in extensions, and standalone simulator 1262e08.
