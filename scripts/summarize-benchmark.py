import argparse
import json
import statistics
from pathlib import Path


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return {row["case"]: row for row in map(json.loads, stream)}


def signed_change(before, after, lower=False):
    change = (before - after) / before if lower else after / before - 1
    return f"{change:+.1%}"


def table(results):
    original = read_rows(results / "final-int8-old.jsonl")
    improved = read_rows(results / "final-int8-optimized.jsonl")
    labels = {
        "chat": "短聊", "code": "短代码", "copy": "代码复制",
        "32768": "32K", "65536": "64K", "131072": "128K", "262144": "256K", "524288": "512K",
    }
    print("| 档位 | 实际输入 | 原档读入 → 优化档 | 读入领先 | 原档生成 → 优化档 | 生成领先 | 首字缩短 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for key, title in labels.items():
        a, b = original[key], improved[key]
        assert a["prompt"] == b["prompt"] and a["out"] == b["out"] == 256
        assert a["new"] == a["prompt"] == b["new"]
        assert a["quality_passed"] == b["quality_passed"] == a["quality_n"] == b["quality_n"]
        p, q, t = ("prefill_tps", "decode_tps", "first_s")
        print(
            f"| {title} | {a['prompt']:,} | {a[p]:,.1f} → {b[p]:,.1f} | "
            f"{signed_change(a[p], b[p])} | {a[q]:.1f} → {b[q]:.1f} | "
            f"{signed_change(a[q], b[q])} | {signed_change(a[t], b[t], lower=True)} |"
        )
    tiers = ("32768", "65536", "131072", "262144", "524288")
    old_time = sum(original[t]["wall_s"] for t in tiers)
    new_time = sum(improved[t]["wall_s"] for t in tiers)
    print(f"五档综合：{old_time:.2f} → {new_time:.2f} 秒，{signed_change(new_time, old_time)}")
    fusion_path = results / "hybrid-fused-fit-fused-layer-major.jsonl"
    if fusion_path.is_file():
        fused = read_rows(fusion_path)["65536"]
        mixed = new_time - improved["65536"]["wall_s"] + fused["wall_s"]
        print(f"64K 选用融合档：{old_time:.2f} → {mixed:.2f} 秒，{signed_change(mixed, old_time)}")
    key = "524288-followup"
    a, b = original[key], improved[key]
    assert a["prompt"] == b["prompt"] and a["out"] == b["out"] == 256
    for column, label, lower in (
        ("first_s", "首字秒", True), ("wall_s", "总秒", True),
        ("new", "重读 token", True), ("decode_tps", "生成 token/s", False),
    ):
        print(label, f"{a[column]:,.2f} → {b[column]:,.2f}", signed_change(a[column], b[column], lower))
    print("质量检索", a["quality_passed"], b["quality_passed"], "/", a["quality_n"])
    for r in (a, b):
        print(r["arm"], "PCIe", r["pcie"], "专家槽", r["expert_slots"], "草稿 MiB", r["draft_vram_mib"])


def fused_table(results):
    names = ("fp16-a", "fused-same-chunk", "fused-layer-major", "fp16-b")
    rows = {name: read_rows(results / f"fused-controlled-{name}.jsonl") for name in names}
    for case in ("32768", "65536"):
        print("Fused", case)
        ref = statistics.mean(rows[name][case]["prefill_tps"] for name in ("fp16-a", "fp16-b"))
        for name, data in rows.items():
            row = data[case]
            print(name, round(row["prefill_tps"], 1), signed_change(ref, row["prefill_tps"]),
                  row["chunk"], row["expert_slots"], row["pcie"], row["quality_passed"], row["quality_n"])


def recheck_table(results):
    pairs = {
        arm: [
            read_rows(results / f"recheck-{arm}-{rep}.jsonl")
            for rep in ("a", "b")
        ]
        for arm in ("old", "optimized")
    }
    for case in ("32768", "131072"):
        print(f"Retest {case}")
        for measurement in ("prefill_tps", "decode_tps", "first_s"):
            old, new = [[s[case][measurement] for s in v] for v in pairs.values()]
            change = signed_change(statistics.mean(old), statistics.mean(new), measurement == "first_s")
            print(measurement, [round(n, 2) for n in old], [round(n, 2) for n in new], change)
        for arm, series in pairs.items():
            print(arm, [(r[case]["pcie"], r[case]["chunk"], r[case]["expert_slots"]) for r in series])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fused", action="store_true")
    group.add_argument("--recheck", action="store_true")
    group.add_argument("--decode", action="store_true")
    args = parser.parse_args()
    if args.fused:
        fused_table(args.results)
    elif args.recheck:
        recheck_table(args.results)
    elif args.decode:
        for path in sorted(args.results.glob("decode-controlled-*.jsonl")):
            rows = read_rows(path)
            print(path.stem, [
                (task, round(rows[task]["decode_tps"], 2), rows[task]["accepted"], rows[task]["out"])
                for task in ("chat", "code", "copy") if task in rows
            ])
    else:
        table(args.results)
