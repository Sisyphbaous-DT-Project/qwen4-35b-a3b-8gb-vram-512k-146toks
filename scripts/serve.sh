#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export STRATA_ROOT MODEL_ROOT
: "${STRATA_ROOT:?请设置 STRATA_ROOT}" "${MODEL_ROOT:?请设置 MODEL_ROOT}" "${STRATA_API_KEY:?请设置 STRATA_API_KEY}"
profile=${1:-"$root/profiles/run-optimized-512k.json"}
if (($#)); then shift; fi
mkdir -p "$MODEL_ROOT/runtime"
config="$MODEL_ROOT/runtime/$(basename "$profile")"
address=$(python - "$profile" "$config" <<'PY'
import json
import os
import sys
from pathlib import Path

source, destination = map(Path, sys.argv[1:])
config = source.read_text(encoding="utf-8")
for name in ("STRATA_ROOT", "MODEL_ROOT"):
    value = json.dumps(str(Path(os.environ[name]).resolve()))[1:-1]
    config = config.replace(f"@{name}@", value)
config = json.loads(config)
destination.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
print(config.get("host", "127.0.0.1"), config.get("port", 18080))
PY
)
read -r host port <<< "$address"
cuda=${CUDA_ROOT:-/usr/local/cuda-13.2}
export LD_LIBRARY_PATH="$cuda/targets/x86_64-linux/lib:$cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$STRATA_ROOT/terminal${PYTHONPATH:+:$PYTHONPATH}"
exec python -u "$STRATA_ROOT/terminal/serve/server.py" --engine strata --config "$config" --host "$host" --port "$port" "$@"
