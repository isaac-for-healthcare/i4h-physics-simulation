#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
export I4H_NUM="${I4H_NUM:-$(cd -- "$here/../.." && pwd)}"
exec bash "$here/source/surg-astra/v9/build.sh" "${1:-03}"
