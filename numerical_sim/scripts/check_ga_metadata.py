# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check GA distribution metadata, installed provenance and optional built wheels."""
import sys
import tomllib
import zipfile
from email.parser import Parser
from importlib.metadata import distribution, version
from pathlib import Path


def check(metadata):
    requirements = metadata.get_all('Requires-Dist', [])
    assert any(r.replace(' ', '') == 'newton==1.9.0' for r in requirements), requirements
    assert not any('newton' in r.lower() and '@' in r for r in requirements), requirements


def check_lock():
    lock = tomllib.loads((Path(__file__).resolve().parents[1] / 'uv.lock').read_text())
    newton = next(package for package in lock['package'] if package['name'] == 'newton')
    assert newton['version'] == '1.9.0', newton
    assert newton['source'] == {'registry': 'https://pypi.org/simple'}, newton['source']
    assert newton.get('wheels') and all(wheel['hash'].startswith('sha256:') for wheel in newton['wheels'])
    physics = next(package for package in lock['package'] if package['name'] == 'i4h-physics')
    requirement = next(item for item in physics['metadata']['requires-dist'] if item['name'] == 'newton')
    assert requirement == {'name': 'newton', 'specifier': '==1.9.0'}, requirement


check_lock()


if len(sys.argv) > 1:
    wheels = list(Path(sys.argv[1]).glob('i4h_physics-*.whl'))
    assert len(wheels) == 1, wheels
    for wheel in wheels:
        with zipfile.ZipFile(wheel) as archive:
            name = next(n for n in archive.namelist() if n.endswith('.dist-info/METADATA'))
            check(Parser().parsestr(archive.read(name).decode()))
else:
    check(distribution('i4h-physics').metadata)
    for name, expected in [('newton', '1.9.0'), ('warp-lang', '1.19.0')]:
        assert version(name) == expected, (name, version(name))
    for name in ('mujoco-core', 'mujoco-warp'):
        from importlib.metadata import PackageNotFoundError
        try:
            installed = version(name)
        except PackageNotFoundError:
            continue
        assert installed == '4.1.0', (name, installed)
    direct = distribution('newton').read_text('direct_url.json')
    assert direct is None, direct
