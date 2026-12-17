# SPDX-License-Identifier: Apache-2.0
"""Time the low-resolution YAML using the standalone simulator's normal environment."""

import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import warp as wp
from i4h_standalone.config import load_case

HERE = Path(__file__).resolve().parent
NUM = HERE.parents[2]


def benchmark(case):
    scene = NUM / "surgical/src/i4h_surgical/cases" / f"chole_astra_{case}_1x_anatomy_lowres.yaml"
    sim = load_case(str(scene), data=NUM / "data")
    sim.prepare()
    sim.step()
    wp.synchronize_device(sim.scene.device)
    sim.reset()
    body = sim.scene.body("tissue")
    q = sim.scene.field("q", body)
    initial = q.numpy()[0].copy()
    tets = body.tet.tets[0]
    times, samples = [], []
    for frame in range(300):
        wp.synchronize_device(sim.scene.device)
        start = perf_counter()
        sim.step()
        wp.synchronize_device(sim.scene.device)
        times.append((perf_counter() - start) * 1000)
        if (frame + 1) % 30 == 0:
            pos = q.numpy()[0]
            if not np.isfinite(pos).all():
                raise ValueError(f"Nonfinite coordinates at frame {frame + 1}")
            corners = pos[tets].astype("d")
            signed = np.linalg.det(corners[:, 1:] - corners[:, :1])
            motion = {}
            for name, part in body.parts.items():
                sl = slice(part.particle_start, part.particle_start + part.particle_count)
                delta = (pos[sl] - initial[sl]) * 1000
                motion[name] = float(np.linalg.norm(delta, axis=1).max())
            samples.append(
                dict(step=frame + 1, inverted=int((signed <= 0).sum()), max_displacement_mm=motion)
            )
    result = dict(
        case=case,
        particles=body.count,
        tetrahedra=len(tets),
        connectors=int(body.connectors.particle.shape[1]),
        gpu=sim.scene.device.name,
        cuda_graph=sim.graph is not None,
        steps=len(times),
        physics_ms_median_p95=np.percentile(times, [50, 95]).tolist(),
        samples=samples,
    )
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    for case in sys.argv[1:] or ("03", "08", "12"):
        if case not in ("03", "04", "05", "07", "08", "10", "12"):
            raise ValueError("Unknown CMR case")
        result = benchmark(case)
        (HERE / f"benchmark-{case}.json").write_text(json.dumps(result, indent=2) + "\n")
