#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
case "${1:-03}" in 03|08|12) id=${1:-03};; *) echo "Usage: $0 [03|08|12] [i4h-sim flags...]" >&2; exit 2;; esac
if (( $# )); then shift; fi
exec "$here/runtime.sh" -c '
import functools
import slangpy as spy
from i4h_standalone.app.cli import main
spy.create_device=functools.partial(spy.create_device,enable_hot_reload=False)
raise SystemExit(main())
' "$here/cases/$id/chole_astra_${id}_1x_anatomy.yaml" --render slang --input keyboard "$@"
