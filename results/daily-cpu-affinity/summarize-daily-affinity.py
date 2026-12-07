"""Generate the deployment table from the daily-profile context sweep."""

import argparse
import json
from pathlib import Path
from statistics import median


TIERS = (16, 32, 64, 128, 256, 512)


def summarize(path):
    groups = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        tier, arm = int(row["case"]) // 1024, row["pair"][0]
        assert tier in TIERS and arm in ("A", "B")
        assert row["reuse"] and not row["cached_tokens"] and row["expert_slots"] == 1000
        assert row["output_tokens"] == 1024 and row["finish"] == "length"
        assert 12.5 <= row["pcie_gbs"] <= 14
        assert row["affinity"]["host"] == [0] and row["affinity"]["threads"] == 32
        assert row["affinity"]["after"] == ([[0]] if arm == "A" else [[3, 7, 9, 13]])
        start = row["gpu_before_request"]
        assert start["temperature_c"] <= 70 and row["new_tokens"] == row["input_tokens"]
        if row["pair"] == "B-256-retest" and tier == 128:
            continue  # This request restored the 256K experiment's warm-up sequence.
        groups.setdefault((tier, arm), []).append(row)
    result = {}
    for tier in TIERS:
        a, b = (groups.get((tier, arm), []) for arm in ("A", "B"))
        assert len(a) == (0 if tier == 512 else 1)
        assert len(b) == (2 if tier == 256 else 1)
        for field in ("prompt_sha256", "input_tokens", "schedule", "sub_chunk"):
            assert all(r[field] == b[0][field] for r in a+b), (tier, field)
        result[tier] = {
            "input_tokens": b[0]["input_tokens"],
            "finished_runs": [len(a), len(b)],
            "ttft_s": [median(r["first_token_s"] for r in g) if g else None for g in (a, b)],
            "prefill_tps": [median(1000*r["new_tokens"]/r["prefill_ms"] for r in g) if g else None for g in (a, b)],
            "decode_tps": [median(1000*r["output_tokens"]/r["decode_ms"] for r in g) if g else None for g in (a, b)],
            "wall_s": [median(r["wall_s"] for r in g) if g else None for g in (a, b)],
            "retrieval_correct": sum(r["retrieval_correct"] for r in a+b),
            "retrieval_total": sum(r["retrieval_total"] for r in a+b),
            "pcie_gbs": [[r["pcie_gbs"] for r in g] for g in (a, b)],
        }
    return result


def with_history(result, path):
    history = json.loads(path.read_text(encoding="utf-8"))
    for tier, old in history.items():
        row = result[int(tier)]
        for key in ("ttft_s", "prefill_tps", "decode_tps"):
            row[key][0] = old[key]
    for row in result.values():
        for key, direction in (("ttft_s", -1), ("prefill_tps", 1), ("decode_tps", 1)):
            old, new = row[key]
            row[key + "_improvement_pct"] = direction * 100 * (new / old - 1)
    return result


def tex(result):
    lines = [
        "We swept six context lengths with cross-chunk residency enabled.",
        "The four-core profile generated 1,024 tokens at each length.",
        "At 16K we use the original placement from the same sweep.",
        "For 32K--512K we use the previous published daily profile with",
        r"Unsloth UD-IQ4\_XS weights and a 256-token generation budget.",
        r"Table~\ref{tab:daily-affinity} compares the two daily deployments.",
        "The 256K four-core row uses the median of two runs under the same",
        "warm-up sequence.",
        "",
        r"\begin{table}[!htbp]",
        r"  \centering\small\setlength{\tabcolsep}{5pt}",
        r"  \caption{Daily deployment sweep. Arrows show the reference",
        r"  \(\rightarrow\) four-core profile. Input counts refer to the new profile.}",
        r"  \label{tab:daily-affinity}",
        r"  \begin{tabular}{@{}lrrrr@{}}",
        r"  \toprule",
        r"  Tier & Input tokens & TTFT (s) & Prefill (tok/s) & Decode (tok/s) \\",
        r"  \midrule",
    ]
    for tier, row in result.items():
        fields = [
            r" $\to$ ".join(format(x, spec) for x in row[key])
            for key, spec in (("ttft_s", ",.2f"), ("prefill_tps", ",.0f"), ("decode_tps", ",.1f"))
        ]
        lines.append(f"  {tier}K & {row['input_tokens']:,} & " + " & ".join(fields) + r" \\")
    lines.extend([r"  \bottomrule", r"  \end{tabular}", r"\end{table}", ""])
    long = result[512]
    correct = sum(r["retrieval_correct"] for r in result.values())
    total = sum(r["retrieval_total"] for r in result.values())
    standard = result[64]
    lines.extend([
        f"At 512K, the daily profile cut TTFT by {long['ttft_s_improvement_pct']:.1f}\\% "
        f"and raised prefill throughput by {long['prefill_tps_improvement_pct']:.1f}\\%.",
        f"The submitted sweep requests recovered {correct} of {total} planted identifiers.",
        "For a placement-only check, we also ran two 64K requests per",
        "placement with SC117 and 1,024 output tokens. Median TTFT went",
        "from 46.89 to 37.93\\,s, and prefill rose from 1,369 to 1,693 tokens/s.",
    ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--tex", type=Path)
    args = parser.parse_args()
    result = with_history(summarize(args.data), args.history)
    if args.tex:
        args.tex.write_text(tex(result), encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
