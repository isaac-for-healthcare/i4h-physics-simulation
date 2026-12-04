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

## Public download source

The public distribution source is the
[data tree in i4h-physics-simulation](https://github.com/isaac-for-healthcare/i4h-physics-simulation/tree/main/numerical_sim/data).
Use the raw GitHub URL at the **same commit as the checkout providing the manifest**.
From `numerical_sim/`, download into a separate asset directory with:

```bash
ASSET_REVISION=$(git rev-parse HEAD)
ASSET_SOURCE="https://raw.githubusercontent.com/isaac-for-healthcare/i4h-physics-simulation/$ASSET_REVISION/numerical_sim/data"
uv run python scripts/fetch_assets.py --source "$ASSET_SOURCE" --dest /path/to/destination/data
```

Set `I4H_DATA` to that destination when running the simulator. No asset-catalog
version or asset ID is needed for this GitHub source.

For the published v0.10 release candidates, the concrete revisions are:

| Release | Commit |
| --- | --- |
| v0.10.0-rc1 | `eabd29d3fd3060e9d9f8729a5c71c8080715f059` |
| v0.10.0-rc2 | `1630135a897e63fee1ff7bc73533d0c2255a1f35` |

For example, when using the **rc2 checkout and its manifest**, set:

```bash
ASSET_REVISION=1630135a897e63fee1ff7bc73533d0c2255a1f35
ASSET_SOURCE="https://raw.githubusercontent.com/isaac-for-healthcare/i4h-physics-simulation/$ASSET_REVISION/numerical_sim/data"
uv run python scripts/fetch_assets.py --source "$ASSET_SOURCE" --dest /path/to/destination/data
```

A newer checkout can have different asset hashes; use its own commit rather
than mixing a release's source with another revision's manifest.

Alternatively, copy from an existing asset tree of the matching revision:

```bash
uv run python scripts/fetch_assets.py --source /path/to/source/data --dest /path/to/destination/data
```

Every file is checked by size and SHA-256. Missing or mismatching files fail;
assets are never substituted automatically.

## License

Original production assets were created by Przemyslaw Korzeniowski and are
licensed under Apache-2.0. The [dVRK instruments](instruments/dvrk/README.md) use MIT.
The manifest records individual file attribution and licenses.
