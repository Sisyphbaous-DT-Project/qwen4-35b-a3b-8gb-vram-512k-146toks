"""用 64K 冷读和续聊解码耗时复现 Q4 配方排序。"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    groups = defaultdict(list)
    for line in args.results.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        groups[row["arm"]].append(row)

    entries = []
    for name, rows in groups.items():
        cold = next((row for row in rows if row["phase"] == "fresh"), None)
        cached = [row for row in rows if row["phase"] == "cached"]
        if cold is None or len(cached) < 2:
            continue
        if any(row["quality_passed"] != row["quality_n"] for row in [cold, *cached]):
            continue
        entries.append({
            "name": name,
            "prefill": cold["prefill_tps"],
            "decode_cached": mean(row["decode_tps"] for row in cached),
            "decode_fresh": cold["decode_tps"],
            "pcie": cold.get("pcie", 0),
            "score_s": cold["new"] / cold["prefill_tps"] + mean(row["decode_ms"] for row in cached) / 1000,
        })
    if not entries:
        parser.error("结果需要包含通过三处检索的冷读和两轮续聊")
    comparable = [entry for entry in entries if entry["pcie"] >= 12.0]
    chosen = min(comparable or entries, key=lambda entry: entry["score_s"])
    print(json.dumps({"chosen": chosen, "all": entries}, indent=2))


if __name__ == "__main__":
    main()
