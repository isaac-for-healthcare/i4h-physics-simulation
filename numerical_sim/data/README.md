# Production assets

Meshes, textures, centrelines and USD files used by the bundled cases.
The checkout includes these files; wheels and source distributions do not.

## Usage

Pass this directory as `data="/absolute/path/to/numerical_sim/data"`, or set
`I4H_DATA`. Command-line launchers also accept `--data`.

From `numerical_sim/`, verify the files against [asset-manifest.json](asset-manifest.json):

```bash
uv run python scripts/fetch_assets.py --check
```

Copy from an existing asset tree or catalog URL when installing assets separately:

```bash
uv run python scripts/fetch_assets.py --source /path/to/source/data --dest /path/to/destination/data
```

Every file is checked by size and SHA-256. Missing or mismatching files fail;
assets are never substituted automatically.

## License

Original production assets were created by Przemyslaw Korzeniowski and are
licensed under Apache-2.0. The [dVRK instruments](instruments/dvrk/README.md) use MIT.
The manifest records individual file attribution and licenses.
