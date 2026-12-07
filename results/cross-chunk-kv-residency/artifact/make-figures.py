"""Generate the paper's vector figures, result macros, and LaTeX table."""

import argparse
import json
import math
from pathlib import Path
import re
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator


LAYERS = 10
BYTES_PER_CELL = 1056
GIB = 2**30
INK = "#18283C"
MUTED = "#4E6276"
RELOAD = "#9C452E"
RESIDENCY = "#136780"
NEW_KV = "#116D59"


def textfile(path, text):
    path.write_text(text, encoding="utf-8", newline="\n")


def save(fig, path):
    fig.savefig(path, metadata={"Creator": "Matplotlib", "CreationDate": None, "ModDate": None})
    plt.close(fig)


def draw_schedule(path):
    fig, ax = plt.subplots(figsize=(7.6, 2.93))
    fig.subplots_adjust(left=0.008, right=0.992, bottom=0.045, top=0.98)
    ax.set(xlim=(0, 12), ylim=(0.0, 4.5))
    ax.axis("off")
    cell = 0.57
    width = cell - 0.045
    height = 0.48
    groups = [2.83, 5.74, 8.65]

    for i, x in enumerate(groups):
        ax.text(x + 1.11, 4.03, f"Subchunk {i + 1}", ha="center", va="center",
                fontsize=10, color=INK, weight="bold")
        if i:
            ax.axvline(x - 0.34, ymin=0.19, ymax=0.82, color="#DCE2E6", lw=0.8)

    def draw_slot(x, y, label, role):
        fills = {"copy": "#F8E5DC", "keep": "#DAECF3", "append": "#DEF1E8", "empty": "#F7F9FB"}
        edges = {"copy": RELOAD, "keep": RESIDENCY, "append": NEW_KV, "empty": "#DCE2E6"}
        ax.add_patch(Rectangle((x, y), width, height, linewidth=0.9,
                               facecolor=fills[role], edgecolor=edges[role]))
        if label:
            ax.text(x + width / 2, y + height / 2, label, ha="center", va="center",
                    fontsize=9.2, color=edges[role], weight="bold")

    for title, y in (("Prefix reload", 2.78), ("Cross-chunk\nresidency", 1.44)):
        ax.text(0.10, y + height / 2, title, ha="left", va="center",
                fontsize=10.7, color=INK, weight="bold", linespacing=1.05)
        for i, x in enumerate(groups):
            for j in range(4):
                if j < i + 1:
                    role = "copy" if y > 2 or i == 0 else "keep"
                elif j == i + 1:
                    role = "append"
                else:
                    role = "empty"
                draw_slot(x + j * cell, y, ("H" if j == 0 else str(j)) if role != "empty" else "", role)
            desc = ("H2D prefix copy" if y > 2 or i == 0 else "Staged prefix reused")
            ax.text(x + 1.11, y - 0.21, desc, va="top", ha="center", fontsize=8.2, color=MUTED)

    for x, label, face, edge in (
        (2.78, "Copy from host", "#F8E5DC", RELOAD),
        (5.70, "Keep on GPU", "#DAECF3", RESIDENCY),
        (8.61, "Append new KV", "#DEF1E8", NEW_KV),
    ):
        ax.add_patch(Rectangle((x, 0.30), 0.30, 0.23, facecolor=face, edgecolor=edge, linewidth=0.8))
        ax.text(x + 0.43, 0.41, label, va="center", fontsize=8.5, color=INK)
    save(fig, path)


def staging_counts(tokens, cap, sub_chunk, page_size, reuse):
    stages = reuses = pages = 0
    for first in range(0, tokens, cap):
        for position in range(first, min(first + cap, tokens), sub_chunk):
            if not position:
                continue
            if reuse and position != first:
                reuses += LAYERS
            else:
                stages += LAYERS
                pages += LAYERS * ((position + page_size - 1) // page_size)
    return stages, reuses, pages


def validate(rows):
    groups = {}
    for row in rows:
        assert row["new_tokens"] == row["input_tokens"] and row["cached_tokens"] == 0, row
        assert row["output_tokens"] > 0 and row["first_token_s"] > 0 and row["prefill_ms"] > 0, row
        assert len(row["prefix"]) == len(row["schedule"]) == 1, row
        slot, = row["prefix"]
        schedule, = row["schedule"]
        chunks = row["sub_chunk"]
        assert slot["page_size"] == 4 and chunks == 2048, row
        assert schedule["tokens"] == slot["layer_major_tokens"], row
        assert schedule["super_chunks"] == math.ceil(schedule["tokens"] / schedule["super_chunk_cap"]), row
        counts = staging_counts(
            schedule["tokens"], schedule["super_chunk_cap"], chunks, slot["page_size"], row["reuse"],
        )
        assert counts == (slot["stages"], slot["reuses"], slot["pages"]), (row, counts)
        row["payload_bytes"] = slot["pages"] * slot["page_size"] * BYTES_PER_CELL
        if "payload_bytes" in slot:
            assert row["payload_bytes"] == slot["payload_bytes"], row
        pair = groups.setdefault(int(row["case"]), {}).setdefault(row["pair"], {})
        assert row["reuse"] not in pair
        pair[row["reuse"]] = row

    all_pairs = {}
    for context, pairs in sorted(groups.items()):
        complete = []
        for pair in pairs.values():
            assert set(pair) == {False, True}, (context, pair)
            off, on = pair[False], pair[True]
            for field in ("input_tokens", "prompt_sha256", "schedule", "sub_chunk", "expert_slots"):
                assert off[field] == on[field], (field, context, pair)
            complete.append((off, on))
        assert all(len({pair[i]["payload_bytes"] for pair in complete}) == 1 for i in range(2))
        all_pairs[context] = complete
    return all_pairs


def summarize(pairs):
    off, on = zip(*pairs)
    payload = tuple(arm[0]["payload_bytes"] / GIB for arm in (off, on))
    tps = tuple(median(row["new_tokens"] * 1000 / row["prefill_ms"] for row in arm) for arm in (off, on))
    ttft = tuple(median(row["first_token_s"] for row in arm) for arm in (off, on))
    ttft_changes = [100 * (1 - new["first_token_s"] / old["first_token_s"]) for old, new in pairs]
    prefill_changes = [100 * (old["prefill_ms"] / new["prefill_ms"] - 1) for old, new in pairs]
    return {
        "tokens": off[0]["input_tokens"], "payload": payload, "tps": tps, "ttft": ttft,
        "ttft_changes": ttft_changes, "prefill_changes": prefill_changes,
        "payload_reduction": 100 * (1 - payload[1] / payload[0]), "pairs": len(pairs),
        "identical_outputs": sum(old["output_sha256"] == new["output_sha256"] for old, new in pairs),
        "retrieval_correct": sum(row["retrieval_correct"] for pair in pairs for row in pair),
        "retrieval_total": sum(row["retrieval_total"] for pair in pairs for row in pair),
    }


def draw_ablation(summary, path):
    fig, (traffic, latency) = plt.subplots(1, 2, figsize=(7.6, 3.1))
    fig.subplots_adjust(left=0.105, right=0.974, bottom=0.20, top=0.87, wspace=0.39)
    xs = list(range(len(summary)))
    labels = [f"{c // 1024}K" for c in summary]
    values = list(summary.values())

    def style(ax, title, units):
        ax.set_xticks(xs, labels)
        ax.set_xlim(-0.46, len(xs) - 0.54)
        ax.set(xlabel="Context tier", ylabel=units, title=title)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="y", color="#E2E8EB", linewidth=0.65)
        ax.set_axisbelow(True)
        for key in ("top", "right"):
            ax.spines[key].set_visible(False)
        for key in ("bottom", "left"):
            ax.spines[key].set_color("#A7B2BB")

    for side, offset, color, label in ((0, -0.18, RELOAD, "Reload"), (1, 0.18, RESIDENCY, "Residency")):
        bars = traffic.bar([i + offset for i in xs], [r["payload"][side] for r in values],
                           width=0.32, color=color, label=label)
        traffic.bar_label(bars, fmt="%.0f", padding=2.3, color=color, fontsize=7.5)
    traffic.margins(y=0.12)
    traffic.legend(frameon=False, loc="upper left", fontsize=8.2)
    style(traffic, "(a) H2D prefix payload", "GiB")
    latency.axhline(0, color="#8B969F", linewidth=0.85)
    for i, row in enumerate(values):
        changes = row["ttft_changes"]
        dx = [0.0] if len(changes) == 1 else [(j / (len(changes) - 1) - 0.5) * 0.18 for j in range(len(changes))]
        latency.scatter([i + j for j in dx], changes, s=29, zorder=4, color=RESIDENCY,
                        edgecolors="white", linewidths=0.45)
        latency.scatter(i, median(changes), marker="D", s=32, zorder=5, facecolor="white",
                        edgecolor=INK, linewidth=1.15)
    latency.margins(y=0.23)
    latency.legend(handles=[
        Line2D([], [], marker="o", linestyle="none", markersize=5,
               color=RESIDENCY, label="Paired run"),
        Line2D([], [], marker="D", linestyle="none", markersize=4.6, markerfacecolor="white",
               markeredgecolor=INK, label="Pair median"),
    ], frameon=False, loc="best", fontsize=8.0)
    style(latency, "(b) Change in time to first token", "TTFT reduction (%)")
    save(fig, path)


def generate_table(summary, path):
    rows = [
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"Tier & Prompt & Pairs & Prefix payload (GiB) & Prefill (tok/s) & TTFT (s) \\",
        r"\midrule",
    ]
    for context, row in summary.items():
        payload = r" $\to$ ".join(f"{v:,.2f}" for v in row["payload"])
        tps = r" $\to$ ".join(f"{v:,.0f}" for v in row["tps"])
        ttft = r" $\to$ ".join(f"{v:,.2f}" for v in row["ttft"])
        rows.append(f"{context // 1024}K & {row['tokens']:,} & {row['pairs']} & {payload} & {tps} & {ttft} \\\\")
    rows.extend((r"\bottomrule", r"\end{tabular}"))
    textfile(path, "\n".join(rows) + "\n")


def generate_macros(summary, path):
    longest = summary[max(summary)]
    baseline, reuse = longest["payload"]
    macros = {
        "LongPrompt": f"{longest['tokens']:,}",
        "LongBaselineTraffic": f"{baseline:,.2f}",
        "LongReuseTraffic": f"{reuse:,.2f}",
        "LongSavedTraffic": f"{baseline - reuse:,.2f}",
        "LongTrafficReduction": f"{longest['payload_reduction']:.1f}",
        "LongBaselineTTFT": f"{longest['ttft'][0]:,.2f}",
        "LongReuseTTFT": f"{longest['ttft'][1]:,.2f}",
    }
    textfile(path, "".join(r"\newcommand{\%s}{%s}" % (name, value) + "\n" for name, value in macros.items()))


def describe_results(summary, rows, parity, out):
    values = list(summary.values())
    reductions = [row["payload_reduction"] for row in values]
    retrieval = sum(row["retrieval_correct"] for row in values)
    retrieval_total = sum(row["retrieval_total"] for row in values)
    n_identical = sum(row["identical_outputs"] for row in values)
    n_pairs = sum(row["pairs"] for row in values)
    pcs = sorted({row["pcie_gbs"] for row in rows if row["pcie_gbs"] is not None})
    temperatures = [row["gpu_before_engine"]["temperature_c"] for row in rows]
    latencies = []
    for context, row in summary.items():
        observed = row["ttft_changes"]
        if len(observed) == 1:
            report = f"{observed[0]:+.1f}\\%"
        else:
            report = " and ".join(f"{v:+.1f}\\%" for v in observed)
        latencies.append(f"{context // 1024}K: {report}")
    latency_text = "; ".join(latencies)
    all_changes = [v for row in values for v in row["ttft_changes"]]
    latency_abstract = (
        "Observed first-token time decreased in some pairs and increased in others."
        if min(all_changes) < 0 < max(all_changes) else
        "Observed first-token time varied across the measured prompt tiers."
    )
    parity_bytes = None
    if parity:
        check = re.search(r"INT8 staging comparison: (\d+) valid bytes, (\d+) failed array checks", parity)
        assert check, "Missing CUDA comparison totals"
        parity_bytes, failures = map(int, check.groups())
        assert parity_bytes > 0 and failures == 0
    textfile(out / "abstract.tex", "\n".join([
        "Long-context inference can keep the key--value (KV) cache in host memory",
        "and stage it on the GPU during prompt prefill. Under a layer-major",
        "schedule, reloading the same historical prefix for consecutive subchunks",
        "duplicates host-to-device transfers. We implement cross-chunk KV residency",
        "in Strata: a staging tag records the owner and valid end position,",
        "allowing a contiguous subchunk to reuse the existing prefix and append",
        "only its new KV. We derive the resulting transfer volume and measure",
        "it while running Qwen4-35B-A3B with host-backed INT8 KV on an 8\\,GiB",
        "RTX 4070 Laptop GPU.",
        f"Across {len(values)} prompt tiers the method removes {min(reductions):.1f}--{max(reductions):.1f}\\%",
        "of historical prefix staging payload. At \\LongPrompt{} input tokens,",
        "it reduces that payload from \\LongBaselineTraffic{} to",
        f"\\LongReuseTraffic{{}}\\,GiB. {latency_abstract}",
        f"The runs recover {retrieval} of {retrieval_total} planted identifiers.",
        *(
            [f"A CUDA byte comparison finds matching staged KV across {parity_bytes:,} valid bytes."]
            if parity_bytes else []
        ),
    ]) + "\n")
    interpretation = [
        f"The paired TTFT reductions were {latency_text}. Positive values indicate",
        "shorter time to first token. At \\LongPrompt{} tokens, the arm medians",
        "were \\LongBaselineTTFT{}\\,s for reload and \\LongReuseTTFT{}\\,s for residency.",
        "The traffic counts cover one copy path. The first-token time also",
        "includes expert streaming, attention, and the first decode step.",
        f"The startup PCIe probe ranged from {pcs[0]:.1f} to {pcs[-1]:.1f}\\,GB/s.",
        f"GPU temperature before launch ranged from {min(temperatures)} to {max(temperatures)}\\,\\({{}}^\\circ\\)C.",
        "",
        f"The runs recovered {retrieval} of {retrieval_total} planted identifiers.",
        f"The generated token sequence matched in {n_identical} of {n_pairs} pairs.",
    ]
    if parity_bytes:
        interpretation.extend([
            "",
            "\\paragraph{Staging byte comparison.}",
            "We drove the CUDA staging, append, and writeback functions with",
            "the same synthetic INT8 KV inputs in both schedules. Four subchunks",
            "exercise non-page-aligned starts, a one-token append, and a boundary",
            "that overwrites the staging buffer before refilling it. The two schedules",
            f"matched on all {parity_bytes:,} valid staging bytes compared across",
            "the four subchunks, including the scale arrays. The host copy and",
            "resident slot checks also matched.",
        ])
    textfile(out / "ablation-interpretation.tex", "\n".join(interpretation) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--parity", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    out = args.output
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK,
        "axes.labelcolor": INK, "axes.titlecolor": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "pdf.fonttype": 42, "axes.titleweight": "bold",
        "figure.facecolor": "white",
    })
    draw_schedule(figures / "schedule.pdf")
    if args.data is None:
        return
    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines()]
    grouped = validate(rows)
    summary = {tier: summarize(pairs) for tier, pairs in grouped.items()}
    draw_ablation(summary, figures / "ablation.pdf")
    generate_table(summary, out / "ablation-table.tex")
    generate_macros(summary, out / "generated-results.tex")
    describe_results(summary, rows, args.parity.read_text(encoding="utf-8") if args.parity else "", out)
    textfile(args.data.with_name("summary.json"), json.dumps(summary, indent=2) + "\n")
    for tier, pairs in grouped.items():
        print(tier, summary[tier])
        print("  paired identical outputs:", sum(
            new["output_sha256"] == old["output_sha256"] for old, new in pairs
        ), "/", len(pairs))
    print("Retrieval:", sum(row["retrieval_correct"] for row in rows), "/", sum(row["retrieval_total"] for row in rows))


if __name__ == "__main__":
    main()
