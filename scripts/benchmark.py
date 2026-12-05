import argparse
import copy
import hashlib
import json
import os
import pathlib
import queue
import random
import re
import subprocess
import sys
import threading
import time


def load_tokenizer(strata_root, model_root):
    sys.path.insert(0, str(strata_root / "terminal/tools"))
    from strata_tokenizer import Tokenizer

    folder = model_root / "pack-trunk40/tokenizer"
    meta = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    merges = (folder / "merges.txt").read_text(encoding="utf-8").splitlines()
    types = json.loads((folder / "token_type.json").read_text(encoding="utf-8"))
    tokens = sorted(vocab, key=vocab.get)
    return Tokenizer(tokens, merges, types, pre=meta["pre"], special_ids=meta["special_ids"])


def encode_chat(tokenizer, text):
    return tokenizer.encode(
        f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think></think>",
        parse_special=True,
    )


def short_cases(tokenizer):
    catalog = "\n".join(
        f"    ('item_{i:03d}', {i * 11 + 1}, '{color}'),"
        for i, color in enumerate(["cedar", "blue", "frost", "orbit"] * 20)
    )
    prompts = [
        ("warmup", "Write a detailed recipe for vegetable soup.", []),
        ("chat", "Write a practical 750-word guide to maintaining and cleaning a household espresso machine. Explain daily, weekly, and monthly routines, with concrete examples.", []),
        ("code", "Write a complete Python program for validating CSV records. Include a streaming parser, line-specific error messages, duplicate handling, command-line arguments, and several test examples. Put the program before any explanation.", []),
        ("copy", f"Return exactly this Python code block. Copy its rows unchanged.\n```python\nCATALOG = [\n{catalog}\n]\n```", ["item_000", "item_010"]),
        ("quality", 'Calculate 17 multiplied by 23. On the first line output an object with the key "result" and the integer answer, then explain the calculation.', ["391"]),
    ]
    for name, text, expected in prompts:
        budget = 48 if name in {"warmup", "quality"} else 256
        yield name, encode_chat(tokenizer, text), budget, expected


def long_cases(tokenizer, caps, seed, followup, shared=False):
    words = (
        "amber willow sleet stream copper valley harbor velvet dawn moss pine plum cloud "
        "frosty meadow canyon tide rusty lake quartz ember silver blue leaf cedar orbit"
    ).split()
    rng = random.Random(seed)
    segments = ["Synthetic engineering archive. Use only the records below for inventory codes.\n"]
    estimated = len(tokenizer.encode(segments[0]))
    row = 0
    previous = 0
    for cap in caps:
        requested = cap - 1664
        if shared:
            positions = [max(previous + 1, int(requested * x)) for x in (0.12, 0.53, 0.89)]
            if previous > positions[0] - 2048:
                positions[0] = previous + max(2048, (requested - previous) // 8)
        else:
            rng = random.Random(seed + cap)
            segments = [f"Archive {cap}: synthetic engineering records. Use only the records below for inventory codes.\n"]
            estimated = len(tokenizer.encode(segments[0]))
            row = 0
            positions = [int(requested * x) for x in (0.12, 0.53, 0.89)]
        marker = 0
        answers = [f"VFY-{rng.randrange(12345, 99999)}-{rng.choice(words).upper()}" for _ in positions]
        labels = [f"CHECK-{cap}-{part}" for part in ("A", "B", "C")]
        while estimated < requested:
            while marker < len(positions) and estimated >= positions[marker]:
                entry = f"\nAt inventory checkpoint {labels[marker]}, the verification code is {answers[marker]}.\n"
                segments.append(entry)
                estimated += len(tokenizer.encode(entry))
                marker += 1
            fragment = "".join(
                f"\nRecord {i:07d} | {rng.choice(words)} monitor | status {rng.choice(words)} | notes "
                f"{' '.join(rng.choices(words, k=13))} | quantity {rng.randrange(10000, 99999)}."
                for i in range(row, row + 24)
            )
            row += 24
            segments.append(fragment)
            estimated += len(tokenizer.encode(fragment))
        if marker != len(positions):
            raise ValueError(f"Some retrieval markers were not inserted for {cap}")
        previous = estimated
        question = (
            f"\n\nOn the first line of your response list all three verification codes for "
            f"{', '.join(labels)}, in labeled order. Use the exact spelling above. Then write a 500-word "
            "operations guide to importing sensor records into a database. Cover schema validation, duplicate "
            "keys, transactions, observability and test cases. Include worked examples and complete paragraphs."
        )
        prompt = "".join(segments) + question
        ids = encode_chat(tokenizer, prompt)
        if len(ids) + 256 > cap:
            raise ValueError(f"Prompt exceeds {cap}: {len(ids)}")
        yield str(cap), ids, 256, answers
        if followup and cap == caps[-1]:
            changed = encode_chat(tokenizer, prompt + " Use the examples to explain how a rejected record is retried.")
            yield f"{cap}-followup", changed, 256, answers


def read_output(stream, output):
    try:
        for line in stream:
            output.put(line.rstrip("\r\n"))
    finally:
        output.put(None)


def wait_for(output, kind, seconds, on_token=None, on_progress=None):
    deadline = time.monotonic() + seconds
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(kind)
        line = output.get(timeout=remaining)
        if line is None:
            raise RuntimeError("Engine stdout closed")
        if line.startswith("ERR "):
            raise RuntimeError(line)
        if line.startswith(kind):
            return line
        if line.startswith("T ") and on_token is not None:
            on_token(int(line.split()[1]))
        if line.startswith("PP ") and on_progress is not None:
            on_progress(line)


def stop_engine(process):
    if process.poll() is not None:
        return
    try:
        process.stdin.write("STOP\nQUIT\n")
        process.stdin.flush()
        process.stdin.close()
        process.wait(timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def start_config(cfg, variant, cuda):
    args = copy.copy(cfg["args"])
    values = {"--spec": "6", "--draft-tap": "block-input", "--draft-fallback": "none", "--draft": "dflash2"}
    values.update({key: str(value) for key, value in variant.get("args", {}).items()})
    for flag, value in values.items():
        if flag in args:
            args[args.index(flag) + 1] = value
        else:
            args.extend((flag, value))
    for flag in variant.get("omit", []):
        if flag in args:
            index = args.index(flag)
            del args[index:index + 2]
    args.extend(variant.get("flags", []))
    env = {**os.environ, **cfg.get("env", {}), **variant.get("env", {})}
    libraries = [str(cuda / "targets/x86_64-linux/lib"), str(cuda / "lib64")]
    if env.get("LD_LIBRARY_PATH"):
        libraries.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(libraries)
    return [variant.get("exe", cfg["exe"]), "--serve", *args], env


def read_settings(path, roots):
    text = path.read_text(encoding="utf-8")
    for name, directory in roots.items():
        text = text.replace(f"@{name}@", json.dumps(str(directory.resolve()))[1:-1])
    return json.loads(text)


def read_boot(path):
    with path.open(encoding="utf-8", errors="replace") as f:
        text = f.read()
    summary = {}
    patterns = {
        "pcie": r"PCIe probe: ([\d.]+) GB/s",
        "expert_slots": r"expert cache (\d+) slots",
        "free_vram_mib": r"(\d+) MiB of VRAM free with everything loaded",
        "resident_kv_cells": r"KV streaming: (\d+) of \d+ cells",
        "draft_vram_mib": r"drafter (\d+) MiB of VRAM",
    }
    for name, pat in patterns.items():
        m = re.search(pat, text)
        if m:
            summary[name] = float(m[1]) if name == "pcie" else int(m[1])
    return summary


def benchmark(cfg, cuda, variant, tokenizer, cases, out_file, log_path):
    cmd, env = start_config(cfg, variant, cuda)
    name = variant["name"]
    print(f"{name}: starting {pathlib.Path(cmd[0]).name}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                   env=env, text=True, encoding="ascii", errors="replace")
        output = queue.Queue()
        threading.Thread(target=read_output, args=(process.stdout, output), daemon=True).start()
        try:
            ready = wait_for(output, "READY", 160)
            boot = read_boot(log_path)
            print(name, ready, boot, flush=True)
            for case, ids, count, expected in cases:
                emitted = []
                first = None
                last_notice = started = time.monotonic()
                print(name, case, f"begin {len(ids)} tokens", flush=True)

                def on_token(token):
                    nonlocal first
                    if first is None:
                        first = time.monotonic() - started
                    emitted.append(token)

                def on_progress(line):
                    nonlocal last_notice
                    now = time.monotonic()
                    if now > last_notice + 45:
                        print(name, case, line[:150], flush=True)
                        last_notice = now

                pin = f" pin={len(ids) - 128}" if variant.get("pin_tail") and case.isdigit() else ""
                process.stdin.write(f"GEN {count}{pin} " + ",".join(map(str, ids)) + "\n")
                process.stdin.flush()
                done = wait_for(output, "DONE ", 7200, on_token, on_progress).split()
                wall = time.monotonic() - started
                prompt_ms, decode_ms = float(done[3]), float(done[4])
                new = int(done[14])
                body = tokenizer.decode(emitted)
                result = {
                    "arm": name, "case": case, "prompt": int(done[2]), "new": new, "reused": int(done[8]),
                    "out": len(emitted), "finish": done[5], "first_s": round(first, 5) if first is not None else None,
                    "wall_s": round(wall, 5), "prefill_ms": prompt_ms, "decode_ms": decode_ms,
                    "prefill_tps": new * 1000 / prompt_ms if prompt_ms else None,
                    "decode_tps": len(emitted) * 1000 / decode_ms if decode_ms else None,
                    "accepted": int(done[6]), "offered": int(done[7]), "expert_file_reads": int(done[12]),
                    "chunk": next((int(x.split("=")[1]) for x in done[16:] if x.startswith("chunk=")), None),
                    "quality_n": len(expected), "quality_passed": sum(x in body for x in expected),
                    "token_hash": hashlib.sha256(str(emitted).encode()).hexdigest()[:16],
                    **boot,
                }
                line = json.dumps(result)
                print(line, flush=True)
                out_file.write(line + "\n")
                out_file.flush()
        finally:
            stop_engine(process)


def main():
    repo = pathlib.Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="运行 Qwen4 原档与优化档的同输入 A/B")
    parser.add_argument("--strata-root", type=pathlib.Path, default=os.environ.get("STRATA_ROOT"), required=not os.environ.get("STRATA_ROOT"))
    parser.add_argument("--model-root", type=pathlib.Path, default=os.environ.get("MODEL_ROOT"), required=not os.environ.get("MODEL_ROOT"))
    parser.add_argument("--baseline-strata-root", type=pathlib.Path, default=os.environ.get("BASE_STRATA_ROOT"))
    parser.add_argument("--cuda-root", type=pathlib.Path, default=os.environ.get("CUDA_ROOT", "/usr/local/cuda-13.2"))
    parser.add_argument("--variants", type=pathlib.Path, required=True)
    parser.add_argument("--config", type=pathlib.Path, default=repo / "profiles/run-dflash2-lookup-512k.json")
    parser.add_argument("--out", type=pathlib.Path, default=repo / "runtime/bench")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--sizes", type=int, nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=630822)
    parser.add_argument("--short", action="store_true")
    parser.add_argument("--followup", action="store_true")
    parser.add_argument("--shared-archive", action="store_true", help="复现早期筛选使用的语料")
    parser.add_argument("--list-cases", action="store_true", help="仅列出实际输入长度")
    args = parser.parse_args()
    roots = {"STRATA_ROOT": args.strata_root, "MODEL_ROOT": args.model_root}
    cfg_roots = {**roots, "STRATA_ROOT": args.baseline_strata_root or args.strata_root}
    cfg = read_settings(args.config, cfg_roots)
    variants = read_settings(args.variants, roots)
    tokenizer = load_tokenizer(args.strata_root, args.model_root)
    cases = list(short_cases(tokenizer)) if args.short else [next(short_cases(tokenizer))]
    cases += list(long_cases(tokenizer, args.sizes, args.seed, args.followup, args.shared_archive))
    if args.list_cases:
        for case, ids, count, expected in cases:
            print(case, len(ids), count, len(expected))
        return
    results = args.out
    results.mkdir(parents=True, exist_ok=True)
    failed = False
    for variant in variants:
        label = f"{args.tag}-{variant['name']}"
        try:
            with (results / f"{label}.jsonl").open("x", encoding="utf-8") as out:
                benchmark(cfg, args.cuda_root, variant, tokenizer, cases, out, results / f"{label}.log")
        except (OSError, RuntimeError, TimeoutError, queue.Empty) as error:
            failed = True
            print(f"{label}: {type(error).__name__}: {error}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
