#!/usr/bin/env bash
set -euo pipefail
base=${STRATA_OFFICIAL_ROOT:?请设置 STRATA_OFFICIAL_ROOT}
export LD_LIBRARY_PATH="$base${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$base/strata" "$@"
