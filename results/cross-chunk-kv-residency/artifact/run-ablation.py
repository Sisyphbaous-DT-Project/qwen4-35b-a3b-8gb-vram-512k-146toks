"""Run paired cross-chunk KV staging measurements with Strata's engine protocol."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import threading
import time


PREFIX = re.compile(
    r"paper-kv-prefix tokens=(\d+) stages=(\d+) reuses=(\d+) pages=(\d+)(?: bytes=\d+)? page_size=(\d+)"
)
LAYER_MAJOR = re.compile(
    r"layer-major .*?: (\d+) tokens in (\d+) super-chunk\(s\) of up to (\d+)"
)


def load_tools(path):
    spec = importlib.util.spec_from_file_location("strata_benchmark", path)
    tools = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tools)
    return tools


def hardware():
    values = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=temperature.gpu,memory.used,memory.total",
         "--format=csv,noheader,nounits"], text=True,
    ).splitlines()[0]
    temperature, memory_used, memory_total = (int(x.strip()) for x in values.split(","))
    return {"temperature_c": temperature, "gpu_used_mib": memory_used, "gpu_total_mib": memory_total}


def trim_log(path, offset):
    with path.open("rb") as log:
        log.seek(offset)
        return log.read().decode("utf-8", errors="replace")


def run_arm(tools, exe, cfg, mode, pair, cases, output, runs, max_tokens):
    env = {
        **os.environ, **cfg["env"], "STRATA_QSA_STAGE_REUSE": str(mode),
        "STRATA_QSA_SPARSE_PREFILL": "0",
    }
    command = [str(exe), "--serve", *cfg["args"], "--spec", "6",
               "--draft-tap", "block-input", "--draft-fallback", "none", "--draft", "dflash2"]
    before_start = hardware()
    log_path = runs / f"pair-{pair}-reuse-{mode}.log"
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
            text=True, encoding="ascii", errors="replace", env=env,
        )
        messages = queue.Queue()
        threading.Thread(target=tools.read_output, args=(process.stdout, messages), daemon=True).start()
        try:
            ready = tools.wait_for(messages, "READY ", 170).split()
            if int(ready[1]) != 524288:
                raise RuntimeError(f"Unexpected capacity: {ready[1]}")
            boot = tools.read_boot(log_path)
            print(f"Pair {pair}, reuse {mode}, ready: {boot}", flush=True)
            for case, ids, _, needles in cases:
                count = max_tokens if needles else 48
                emitted = []
                first = None
                started = time.monotonic()
                offset = log_path.stat().st_size

                def on_token(token):
                    nonlocal first
                    if first is None:
                        first = time.monotonic() - started
                    emitted.append(token)

                print(f"Pair {pair}, reuse {mode}, starting {case} ({len(ids)} tokens)", flush=True)
                process.stdin.write(f"GEN {count} temperature=0 " + ",".join(map(str, ids)) + "\n")
                process.stdin.flush()
                last_update = started

                def show_progress(line):
                    nonlocal last_update
                    now = time.monotonic()
                    if now - last_update >= 60:
                        print(f"Pair {pair}, reuse {mode}, {case}: {line[:120]}", flush=True)
                        last_update = now

                done = tools.wait_for(messages, "DONE ", 2400, on_token, show_progress).split()
                elapsed = time.monotonic() - started
                decoded = tools.tokenizer.decode(emitted)
                excerpt = trim_log(log_path, offset)
                prefix = [tuple(map(int, parts)) for parts in PREFIX.findall(excerpt)]
                schedule = [tuple(map(int, parts)) for parts in LAYER_MAJOR.findall(excerpt)]
                result = {
                    "pair": pair, "reuse": bool(mode), "case": case,
                    "input_tokens": int(done[2]), "new_tokens": int(done[14]),
                    "cached_tokens": int(done[8]), "output_tokens": len(emitted),
                    "prefill_ms": float(done[3]), "decode_ms": float(done[4]),
                    "first_token_s": first, "wall_s": elapsed,
                    "output_sha256": hashlib.sha256(
                        ",".join(map(str, emitted)).encode("ascii")
                    ).hexdigest(),
                    "prompt_sha256": hashlib.sha256(
                        ",".join(map(str, ids)).encode("ascii")
                    ).hexdigest(),
                    "retrieval_correct": sum(needle in decoded for needle in needles),
                    "retrieval_total": len(needles),
                    "prefix": [dict(zip(
                        ("layer_major_tokens", "stages", "reuses", "pages", "page_size"),
                        parts, strict=True,
                    )) for parts in prefix],
                    "schedule": [dict(zip(("tokens", "super_chunks", "super_chunk_cap"), parts, strict=True))
                                 for parts in schedule],
                    "sub_chunk": next((int(field.split("=")[1]) for field in done[16:]
                                       if field.startswith("chunk=")), None),
                    "pcie_gbs": boot.get("pcie"), "expert_slots": boot.get("expert_slots"),
                    "free_vram_mib": boot.get("free_vram_mib"),
                    "gpu_before_engine": before_start, "gpu_after_request": hardware(),
                }
                if needles:
                    if not prefix or not schedule or not first or not emitted or result["cached_tokens"]:
                        raise RuntimeError(f"Missing cold layer-major sample: {result}")
                    print(
                        f"Pair {pair}, reuse {mode}, {case}: {result['prefill_ms']/1000:.2f}s prefill, "
                        f"{first:.2f}s first token, {sum(x['pages'] for x in result['prefix']):,} prefix pages",
                        flush=True,
                    )
                    output.write(json.dumps(result, sort_keys=True) + "\n")
                    output.flush()
        finally:
            tools.stop_engine(process)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-module", type=Path, required=True)
    parser.add_argument("--tokenizer-files", type=Path, required=True)
    parser.add_argument("--tokenizer-tools", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", required=True)
    parser.add_argument("--order", type=int, choices=(0, 1), nargs="+", default=[0, 1])
    parser.add_argument("--pair", default="1")
    parser.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args()
    config_text = args.config.read_text(encoding="utf-8")
    for name in ("STRATA_ROOT", "MODEL_ROOT"):
        value = json.dumps(str(Path(os.environ[name]).resolve()))[1:-1]
        config_text = config_text.replace(f"@{name}@", value)
    cfg = json.loads(config_text)
    tools = load_tools(args.bench_module)
    import sys

    sys.path.insert(0, str(args.tokenizer_tools))
    from strata_tokenizer import Tokenizer

    folder = args.tokenizer_files
    meta = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    merges = (folder / "merges.txt").read_text(encoding="utf-8").splitlines()
    types = json.loads((folder / "token_type.json").read_text(encoding="utf-8"))
    tools.tokenizer = Tokenizer(
        sorted(vocab, key=vocab.get), merges, types, pre=meta["pre"], special_ids=meta["special_ids"],
    )
    cases = [next(tools.short_cases(tools.tokenizer))]
    cases.extend(tools.long_cases(tools.tokenizer, sorted(args.sizes), 630822, False))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as output:
        for mode in args.order:
            run_arm(
                tools, args.engine, cfg, mode, args.pair, cases, output, args.output.parent, args.max_tokens,
            )


if __name__ == "__main__":
    main()
