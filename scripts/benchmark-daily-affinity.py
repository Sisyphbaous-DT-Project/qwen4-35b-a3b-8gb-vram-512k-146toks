"""测量日用档专家准备线程绑核前后的预填充与生成速度。"""

import argparse
from datetime import datetime, timezone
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


LAYER_MAJOR = re.compile(
    r"layer-major .*?: (\d+) tokens in (\d+) super-chunk\(s\) of up to (\d+)"
)
STORAGE_READ = re.compile(r"file tier I/O this request: the OS read ([\d.]+) MB from storage")


def load_tools():
    path = Path(__file__).with_name("benchmark-q4.py")
    spec = importlib.util.spec_from_file_location("strata_benchmark", path)
    tools = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tools)
    return tools


def hardware():
    values = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=temperature.gpu,memory.used,memory.total,clocks.sm,clocks.mem,pstate,utilization.gpu,pcie.link.gen.current,pcie.link.width.current",
         "--format=csv,noheader,nounits"], text=True,
    ).splitlines()[0]
    fields = ("temperature_c", "gpu_used_mib", "gpu_total_mib", "sm_mhz", "memory_mhz",
              "pstate", "gpu_util_pct", "pcie_gen", "pcie_width")
    return {key: int(value) if value.isdigit() else value
            for key, value in zip(fields, (item.strip() for item in values.split(",")), strict=True)}


def trim_log(path, offset):
    with path.open("rb") as log:
        log.seek(offset)
        return log.read().decode("utf-8", errors="replace")


def inspect_stagers(pid, expected):
    host = sorted(os.sched_getaffinity(pid))
    tids = [int(t.name) for t in Path(f"/proc/{pid}/task").glob("[0-9]*")
            if (t / "comm").read_text().strip() == "strata-stage"]
    if not tids:
        raise RuntimeError("No expert staging threads after warm-up")
    masks = sorted({tuple(sorted(os.sched_getaffinity(t))) for t in tids})
    if expected and masks != [tuple(expected)]:
        raise RuntimeError(f"Unexpected affinity: host {host}, stagers {masks}, expected {expected}")
    return {"host": host, "threads": len(tids), "after": masks}


def run_arm(tools, exe, cfg, profile, pair, cases, output, runs, max_tokens,
            max_start_temp, attempt):
    env = {
        **{k: v for k, v in os.environ.items() if not k.startswith("STRATA_")},
        **cfg["env"],
    }
    command = [str(exe), "--serve", *cfg["args"]]
    expected = sorted(map(int, cfg["env"]["STRATA_STAGER_CPUS"].split(","))) if cfg["env"]["STRATA_STAGER_CPUS"] else []
    before_start = hardware()
    log_path = runs / f"{profile}-pair-{pair}-attempt-{attempt}.log"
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
            print(f"{profile} {pair}, attempt {attempt}, ready: {boot}", flush=True)
            if boot.get("pcie") is None or not 12.5 <= boot["pcie"] <= 14.0:
                print("  PCIe startup gate requires 12.5–14.0 GB/s; retrying before timing", flush=True)
                return False
            placement = None
            for case, ids, _, needles in cases:
                if needles and placement is None:
                    placement = inspect_stagers(process.pid, expected)
                    print(f"{pair} staging threads: {placement}", flush=True)
                count = max_tokens if needles else 48
                emitted = []
                token_s = []
                first = None
                gpu_before = hardware()
                if needles and max_start_temp:
                    deadline = time.monotonic() + 600
                    while gpu_before["temperature_c"] > max_start_temp:
                        if time.monotonic() > deadline:
                            raise RuntimeError(f"GPU did not cool to {max_start_temp} C: {gpu_before}")
                        time.sleep(3)
                        gpu_before = hardware()
                started = time.monotonic()
                started_utc = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
                offset = log_path.stat().st_size

                def on_token(token):
                    nonlocal first
                    if first is None:
                        first = time.monotonic() - started
                    emitted.append(token)
                    if needles:
                        token_s.append(time.monotonic() - started)

                print(f"Pair {pair}, starting {case} ({len(ids)} tokens)", flush=True)
                process.stdin.write(f"GEN {count} temperature=0 " + ",".join(map(str, ids)) + "\n")
                process.stdin.flush()
                last_update = started

                def show_progress(line):
                    nonlocal last_update
                    now = time.monotonic()
                    if now - last_update >= 60:
                        print(f"Pair {pair}, {case}: {line[:120]}", flush=True)
                        last_update = now

                done = tools.wait_for(messages, "DONE ", 2400, on_token, show_progress).split()
                elapsed = time.monotonic() - started
                decoded = tools.tokenizer.decode(emitted)
                excerpt = trim_log(log_path, offset)
                schedule = [tuple(map(int, parts)) for parts in LAYER_MAJOR.findall(excerpt)]
                storage_read = STORAGE_READ.search(excerpt)
                result = {
                    "profile": profile, "pair": pair, "reuse": cfg["env"].get("STRATA_QSA_STAGE_REUSE") == "1", "case": case,
                    "engine_pid": process.pid, "affinity": placement,
                    "draft_accepted": int(done[6]), "draft_offered": int(done[7]),
                    "input_tokens": int(done[2]), "new_tokens": int(done[14]),
                    "cached_tokens": int(done[8]), "output_tokens": len(emitted),
                    "prefill_ms": float(done[3]), "decode_ms": float(done[4]),
                    "request_started_utc": started_utc,
                    "first_token_s": first, "wall_s": elapsed, "token_s": token_s, "finish": done[5],
                    "output_sha256": hashlib.sha256(
                        ",".join(map(str, emitted)).encode("ascii")
                    ).hexdigest(),
                    "prompt_sha256": hashlib.sha256(
                        ",".join(map(str, ids)).encode("ascii")
                    ).hexdigest(),
                    "retrieval_correct": sum(needle in decoded for needle in needles),
                    "retrieval_total": len(needles),
                    "schedule": [dict(zip(("tokens", "super_chunks", "super_chunk_cap"), parts, strict=True))
                                 for parts in schedule],
                    "sub_chunk": next((int(field.split("=")[1]) for field in done[16:]
                                       if field.startswith("chunk=")), None),
                    "pcie_gbs": boot.get("pcie"), "expert_slots": boot.get("expert_slots"),
                    "free_vram_mib": boot.get("free_vram_mib"),
                    "gpu_before_engine": before_start, "gpu_before_request": gpu_before,
                    "gpu_after_request": hardware(),
                }
                if storage_read:
                    result["storage_read_mb"] = float(storage_read[1])
                if needles:
                    if not schedule or not first or not emitted or result["cached_tokens"]:
                        raise RuntimeError(f"Missing cold layer-major sample: {result}")
                    print(
                        f"Pair {pair}, {case}: {result['prefill_ms']/1000:.2f}s prefill, "
                        f"{first:.2f}s first token, {len(emitted)*1000/result['decode_ms']:.1f} tok/s decode",
                        flush=True,
                    )
                    output.write(json.dumps(result, sort_keys=True) + "\n")
                    output.flush()
        finally:
            tools.stop_engine(process)
    return True


def main():
    parser = argparse.ArgumentParser(description="Benchmark the daily Q4 profile, with and without staging affinity.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", required=True)
    parser.add_argument("--arms", nargs="+", default=["A", "B"])
    args = parser.parse_args()
    tools = load_tools()
    model, strata = tools.benchmark_roots(parser)
    cfg = tools.expand_paths(json.loads(args.config.read_text(encoding="utf-8")), model, strata)
    affinity = cfg["env"]["STRATA_STAGER_CPUS"]
    # 沿用日用启动器的草稿、显存和多模态参数。
    import sys
    sys.path.insert(0, str(strata / "terminal"))
    from serve.server import child_env, effort_end_args, engine_args
    tools.tokenizer = tools.load_tokenizer(strata, Path(cfg["tokenizer"]))
    cfg["args"] = engine_args(cfg, cfg["exe"], announce=False) + (effort_end_args(cfg, cfg["exe"], tools.tokenizer) or [])
    env = child_env(cfg, offline=False)
    cfg["env"] = {key: value for key, value in env.items() if key.startswith("STRATA_") or key == "CUDA_VISIBLE_DEVICES"}
    cuda = Path(os.environ.get("CUDA_ROOT", "/usr/local/cuda-13.2"))
    cfg["env"]["LD_LIBRARY_PATH"] = ":".join(filter(None, (str(cuda / "targets/x86_64-linux/lib"), str(cuda / "lib64"), env.get("LD_LIBRARY_PATH"))))
    cases = [next(tools.short_cases(tools.tokenizer))]
    cases.extend(tools.long_cases(tools.tokenizer, sorted(args.sizes), 630822, False,
                                 guide_words=2000))
    if any(len(ids) + 1024 > 524288 for _, ids, _, _ in cases):
        parser.error("The prompt and output budget must fit the daily window.")
    if len(set(args.arms)) != len(args.arms) or any(not re.fullmatch(r"[AB][a-zA-Z0-9-]*", arm) for arm in args.arms):
        parser.error("Arm labels must be distinct and start with A (default) or B (affinity).")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as output:
        for pair in args.arms:
            cfg["env"]["STRATA_STAGER_CPUS"] = affinity if pair.startswith("B") else ""
            for attempt in range(1, 16):
                if run_arm(tools, Path(cfg["exe"]), cfg, "daily", pair, cases, output,
                           args.output.parent, 1024, 70, attempt):
                    break
            else:
                raise RuntimeError(f"No eligible PCIe probe for {pair}")


if __name__ == "__main__":
    main()
