#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
model_root=${MODEL_ROOT:?请设置 MODEL_ROOT}
python - "$root/model-artifacts.json" "$model_root" "${1:-}" <<'PY'
import hashlib
import json
import subprocess
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
raw = Path(sys.argv[2]) / "weights"
for item in manifest["artifacts"]:
    repo, path = item["repository"], item.get("path")
    if not path or (path.startswith("MTP/") and sys.argv[3] != "--mtp"):
        continue
    folder = raw / repo.split("/")[0]
    file = folder / path
    if not file.exists():
        subprocess.run(["hf", "download", repo, path, "--local-dir", str(folder)], check=True)
    with file.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != item["sha256"] or file.stat().st_size != item["size_bytes"]:
        raise SystemExit(f"文件校验失败，请重新下载 {file}")
    print(f"SHA-256 OK {file}", flush=True)
PY
