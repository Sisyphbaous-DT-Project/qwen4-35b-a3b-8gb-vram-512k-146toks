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
selection = parser.add_mutually_exclusive_group()
selection.add_argument("--q4", action="store_true")
selection.add_argument("--sc117", action="store_true")
parser.add_argument("--mtp", action="store_true")
args = parser.parse_args(sys.argv[3:])
manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
raw = Path(sys.argv[2]) / "weights"
shared = [item for item in manifest["artifacts"] if not item.get("path", "").startswith("UD-IQ2_XXS/")]
q4_shared = manifest.get("q4_shared_artifacts", [])
if args.sc117:
    engram = [item for item in manifest["q4_artifacts"] if "Engram shard 2" in item["name"]]
    artifacts = manifest["sc117_q4_artifacts"] + engram + q4_shared + shared
elif args.q4:
    artifacts = manifest["q4_artifacts"] + q4_shared + shared
else:
    artifacts = manifest["artifacts"]
for item in artifacts:
    repo, path = item["repository"], item.get("path")
    if not path or (path.startswith("MTP/") and not args.mtp):
        continue
    folder = raw / repo.split("/")[0]
    file = folder / path
    if not file.exists():
        command = ["hf", "download", repo, path]
        if revision := item.get("revision"):
            command.extend(("--revision", revision))
        command.extend(("--local-dir", str(folder)))
        subprocess.run(command, check=True)
    with file.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != item["sha256"] or file.stat().st_size != item["size_bytes"]:
        raise SystemExit(f"文件校验失败，请重新下载 {file}")
    print(f"SHA-256 OK {file}", flush=True)
PY
