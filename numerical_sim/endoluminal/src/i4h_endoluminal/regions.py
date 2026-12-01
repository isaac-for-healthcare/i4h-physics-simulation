# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import numpy as np
import yaml
from i4h_physics.regions import RegionMembership

TEMPLATES = Path(__file__).parent / 'data' / 'vascular_templates.yaml'


def territory_moduli(path=TEMPLATES):
    """Territory -> wall Young's modulus (kPa): a copy of i4h-digital-twin's ``vessels.TERRITORY_STIFFNESS``."""
    data = yaml.safe_load(Path(path).read_text())
    templates = data.get('templates') if isinstance(data, dict) and data.get('schema_version') == 2 else None
    if not isinstance(templates, dict) or any(not isinstance(v, dict) or set(v) != {'young_modulus_kpa'}
                                              for v in templates.values()):
        raise ValueError(f'{path}: expected schema_version: 2 and templates of young_modulus_kpa')
    return {name: float(value['young_modulus_kpa']) for name, value in templates.items()}


def region_sidecar(value, kind):
    data = value if isinstance(value, dict) else yaml.safe_load(Path(value).read_text())
    keys = {'branches', 'young_modulus_kpa', 'territory'} if kind == 'vessel' else {'regions'}
    if not isinstance(data, dict) or set(data) - {'schema_version', 'default', *keys} or data.get('schema_version') != 1:
        raise ValueError('regions: expected schema_version: 1 and a valid region mapping')
    default = data.get('default', 'unassigned')
    if not isinstance(default, str) or not default.strip():
        raise ValueError('regions.default must be a nonempty name')
    return data, default


def instrument_regions(value, lengths):
    data, default = region_sidecar(value, 'instrument')
    names, intervals = [default], []
    for row in data.get('regions', []):
        if not isinstance(row, dict) or set(row) != {'name', 'interval'}:
            raise ValueError('instrument region needs name and interval')
        name = row['name']
        bounds = np.asarray(row['interval'], dtype=float)
        if not isinstance(name, str) or not name.strip() or name in names or bounds.shape != (2,) or not np.isfinite(bounds).all():
            raise ValueError('invalid or duplicate instrument region')
        a, b = bounds
        if not 0 <= a < b <= 1 or any(a < d and c < b for c, d, _ in intervals):
            raise ValueError('instrument region bounds invalid or overlapping')
        names.append(name)
        intervals.append((a, b, len(names) - 1))
    lengths = np.asarray(lengths, dtype=np.float64)
    midpoint = (np.cumsum(lengths) - 0.5 * lengths) / lengths.sum()
    edge = np.zeros(len(lengths), np.int32)
    for a, b, index in intervals:
        edge[(midpoint >= a) & ((midpoint < b) | ((b == 1) & (midpoint == 1)))] = index
    edge.flags.writeable = False
    return RegionMembership(tuple(names), edge)


def vessel_regions(value, known):
    """Region names, branch ID -> region index, and region -> Young's modulus (kPa).

    A region's modulus is its ``young_modulus_kpa`` entry, else its ``territory``'s template modulus."""
    data, default = region_sidecar(value, 'vessel')
    mapping = data.get('branches', {})
    if not isinstance(mapping, dict) or set(mapping) - set(known):
        raise ValueError('regions: unknown branch IDs')
    if any(not isinstance(n, str) or not n.strip() for n in mapping.values()):
        raise ValueError('regions: region names must be nonempty strings')
    names = tuple(dict.fromkeys([default, *mapping.values()]))
    moduli = data.get('young_modulus_kpa', {})
    if not isinstance(moduli, dict) or set(moduli) - set(names):
        raise ValueError('regions.young_modulus_kpa: unknown region names')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0 for v in moduli.values()):
        raise ValueError('regions.young_modulus_kpa: values must be positive finite numbers')
    territories = data.get('territory', {})
    if not isinstance(territories, dict) or set(territories) - set(names):
        raise ValueError('regions.territory: unknown region names')
    templates = territory_moduli() if territories else {}
    if any(not isinstance(t, str) or t not in templates for t in territories.values()):
        raise ValueError(f'regions.territory: territories must be one of {sorted(templates)}')
    moduli = {**{n: templates[t] for n, t in territories.items()}, **{n: float(v) for n, v in moduli.items()}}
    return names, {b: names.index(mapping.get(b, default)) for b in known}, moduli
