#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
model_root=${MODEL_ROOT:?请设置 MODEL_ROOT}
python - "$root/model-artifacts.json" "$model_root" "$@" <<'PY'
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--q4", action="store_true")
parser.add_argument("--mtp", action="store_true")
args = parser.parse_args(sys.argv[3:])
manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
raw = Path(sys.argv[2]) / "weights"
shared = [item for item in manifest["artifacts"] if not item.get("path", "").startswith("UD-IQ2_XXS/")]
artifacts = manifest["q4_artifacts"] + shared if args.q4 else manifest["artifacts"]
for item in artifacts:
    repo, path = item["repository"], item.get("path")
    if not path or (path.startswith("MTP/") and not args.mtp):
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
