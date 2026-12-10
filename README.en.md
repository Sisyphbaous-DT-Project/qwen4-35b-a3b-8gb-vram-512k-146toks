<p align="center"><a href="README.md">简体中文</a> · <b>English</b></p>

# Qwen4-35B-A3B on 8GB VRAM + 32GB RAM (RTX 4070 Laptop): 512K Context at 51–146 tok/s

**Run 4-bit (`UD-IQ4_XS`) Qwen4-35B-A3B locally with a single uncompromised 512K context daily profile on an 8 GiB laptop GPU + 32 GiB RAM — powered by Strata, DFlash2 speculative decoding, K8V4 mixed-precision KV cache, and Full-Pool Hot Promotion.**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/kpi-banner-en-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/kpi-banner-en-light.svg">
    <img alt="Qwen4-35B-A3B on 8GB VRAM + 32GB RAM RTX 4070 Laptop: 146.4 tok/s 512K Daily Peak, 127.2 tok/s Structured Code Editing, 77.7 tok/s Real-World Coding, 147.7 tok/s 128K Elastic Turbo Peak, 51.0 tok/s 512K Full-Context Decode (+66.7%) with 18/18 Retrieval" src="assets/kpi-banner-en-dark.svg" width="100%">
  </picture>
</p>

> On an **RTX 4070 Laptop 8 GiB + 32 GiB DDR5 (26 GiB WSL2)**, the uncompromised **512K single daily profile** ingests **522,913 tokens** and sustains **51.0 tok/s** decode (**+66.7%** over the INT8 baseline), lifts prefill to **1,208.5 tok/s**, cuts TTFT by **38.3 s**, passes **18/18 (100%)** multi-needle long-context retrieval across 16K–512K, runs with **zero expert disk reads (`expert_file_reads = 0`)** and **zero swap-in (`pswpin = 0`)**, and serves a full **OpenAI-compatible API** with vision input.

[中文版 README](README.md) · [Quick Start](#build-and-prepare-q4-weights) · [512K Daily Profile](profiles/run-q4-sc117-512k-vision.json) · [128K Turbo Profile](profiles/run-q4-sc117-128k-turbo.json) · [Full Benchmark Report](results/q4-512k-full-arena/README.md) · [Benchmark Methodology](#benchmark-methodology-and-reproducibility)

---

## Core Architecture: Full-Pool Hot Promotion

Running a 35B MoE model at 512K context on an 8 GiB GPU typically forces a trade-off between context length and generation speed. This release eliminates that trade-off by coupling VRAM, PCIe Gen4, system RAM, and physical CPU cores into a single non-blocking pipeline:

- **K8V4 Mixed-Precision KV Cache**: Keeps attention Keys in full INT8 for exact long-range retrieval while compressing rotated Values to Q4_0, shrinking each KV slot from **1,056 B to 816 B**. At 512K context, pinned host KV drops from **5.16 GiB to 3.98 GiB (−1.18 GiB)** and resident VRAM KV shrinks by **~47 MiB** — freeing the exact memory budget that unlocks the full expert arena below.
- **16.25 GiB Full Expert RAM Arena**: Loads all 40 layers × 256 experts (**16.25 GiB** total) into a resident host memory arena with **10 GiB pinned** for direct GPU access, completely eliminating NVMe expert I/O (**`expert_file_reads = 0`** across the entire run). Seven physical CPU worker cores serve cold experts at **37.1 GB/s (46 μs/expert)** while keeping **`pswpin = 0`** and **1.67 GiB** minimum available RAM even through a full 16K–512K sweep.
- **Hot-Slot Promotion (`1,100` VRAM Expert Slots + PCIe Share + `STRATA_ADAPT_FETCH=2`)**: Resident full-pool experts simultaneously unlock two hardware accelerators — the GPU offloads high-traffic misses directly across the **13.3 GB/s** PCIe link (PCIe Share), and `STRATA_ADAPT_FETCH=2` promotes hot misses on the fly into **1,100 VRAM expert slots** (+100 slots over the previous profile), while still holding **600+ MiB** free VRAM headroom after capturing 1–8 token CUDA Graphs so 6K layer-major prefill super-chunks stay active throughout.
- **4-Core Expert Staging + Cross-Chunk KV Residency**: Pins the 32 expert staging threads to **4 dedicated physical cores** (`STRATA_STAGER_CPUS=3,7,9,13`) instead of contending with the host thread on CPU 0, cutting 64K host scheduling wait from **20–21 s to under 1 s**. Adjacent sub-chunks in the same layer reuse already-staged historical KV in VRAM, cutting 512K redundant KV transfers from **657.42 GiB to 220.85 GiB**. [4-Core Staging Patch](patches/qwen4-stager-cpus.patch) · [Cross-Chunk KV Report](results/cross-chunk-kv-residency/README.md)
- **Three Long-Session Serving Stability Upgrades** ([qwen4-serve-stability.patch](patches/qwen4-serve-stability.patch), applied automatically by `scripts/build-q4.sh`):
  - **Elastic Draft Windowing**: Dynamically steps down the 8-token DFlash2 verification window and retries in-place under transient VRAM pressure, keeping long sessions uninterrupted.
  - **Code-Fence Boundary Guard**: Accurately separates reasoning-end markers from immediately adjacent Markdown triple-backtick code fences even across streamed chunk boundaries.
  - **Deterministic Cancel & Drain**: Fixes request queueing and cancel-flag reset ordering so client disconnects or stop signals halt generation cleanly without wasting decode budget.

## Benchmarks

### 1. Daily Workloads and Peak Speed (512K Daily Profile vs. 128K Elastic Turbo)

On the same **RTX 4070 Laptop 8 GiB**, the uncompromised **512K daily profile** hits **77.7 tok/s** on real-world coding, **127.2 tok/s** on structured code editing, and **146.4 tok/s** peak. The optional **128K Elastic Turbo profile** (`--kv-grow` + **1,475 VRAM expert slots** + **14 GiB** pinned expert arena) pushes peak decode further to **147.7 tok/s**.

| Workload | Input → Output | **512K Daily Profile (1,100 slots)**<br>TTFT / Decode / VRAM Hit | **128K Elastic Turbo (1,475 slots)**<br>TTFT / Decode / VRAM Hit |
|---|---:|---|---|
| **Chat (`chat`)** | 41 → 256 tok | 0.42s / **55.0 tok/s** / 64.3% | 0.40s / **57.3 tok/s** / 69.8% |
| **Real-World Coding (`code`)** | 49 → 256 tok | 0.52s / **77.7 tok/s** / 64.8% | 0.50s / **78.3 tok/s** / 70.1% |
| **Structured Code Editing (`code_edit`)** | 1,627 → 512 tok | 2.95s / **127.2 tok/s** / 71.1% | 2.30s / **136.2 tok/s** / 78.4% |
| **Structured Sequence Peak (`seq_peak`)** | 38 → 512 tok | 0.42s / **146.4 tok/s** / 80.5% | 0.40s / **147.7 tok/s** / 86.8% |

### 2. 16K to 512K Long-Context Six-Tier Comparison

All three generations are measured with the exact same benchmark script `scripts/benchmark-daily-affinity.py`, random seed (`630822`), greedy decoding, and **1,024-token** output budget, starting from cold prefill and verifying three needle passcodes per tier. All six tiers achieve **18/18 (100%)** exact retrieval.

| Context Tier | Prompt Tokens | Original INT8<br>(TTFT / Prefill / Decode) | Previous K8V4 (1,000 slots)<br>(TTFT / Prefill / Decode) | **Full-Pool Hot Promotion 512K (1,100 slots)**<br>(TTFT / Prefill / Decode) | Decode Gain<br>(vs. INT8 / vs. K8V4) |
|---|---:|---|---|---|---:|
| **16K** | 15,413 | 19.43s / 800 / 46.2 | 10.84s / 1,427 / 51.0 | **10.18s / 1,519.2 / 63.0** | **+36.4% / +23.5%** |
| **32K** | 31,729 | 19.53s / 1,629 / 51.5 | 22.44s / 1,416 / 52.3 | **20.30s / 1,566.4 / 63.1** | **+22.5% / +20.7%** |
| **64K** | 64,080 | 39.10s / 1,648 / 50.1 | 44.18s / 1,455 / 47.4 | **40.84s / 1,570.8 / 57.9** | **+15.6% / +22.2%** |
| **128K** | 130,232 | 83.99s / 1,552 / 45.0 | 95.16s / 1,372 / 48.8 | **85.42s / 1,525.7 / 53.9** | **+19.8% / +10.5%** |
| **256K** | 261,017 | 187.32s / 1,397 / 40.6 | 210.81s / 1,240 / 41.2 | **185.62s / 1,406.8 / 57.6** | **+41.9% / +39.8%** |
| **512K** | 522,913 | 471.12s / 1,112 / 30.6 | 491.43s / 1,065 / 34.7 | **432.83s / 1,208.5 / 51.0** | **+66.7% / +47.0%** |

Full per-request JSONL traces and sanitized engine logs are available in [Full-Pool Hot Promotion Results](results/q4-512k-full-arena/README.md). Earlier INT8 and K8V4 baselines are archived in [4-Core Staging Baseline](results/daily-cpu-affinity/README.md) and [K8V4 Historical Sweep](results/q4-k8v4-512k/README.md).

## Profile Matrix

| Variant | Main Weights | Vision Input | **Default 512K Full-Pool Profile** | Optional 512K INT8 | 128K Elastic Turbo |
|---|---|---|---|---|---|
| Standard | Unsloth UD-IQ4_XS | CPU Vision Encoder | [run-q4-512k.json](profiles/run-q4-512k.json) | [run-q4-512k-int8.json](profiles/run-q4-512k-int8.json) | — |
| SC117 Abliterated | SC117 UD-IQ4_XS abliterated | CPU Vision Encoder | [run-q4-sc117-512k-vision.json](profiles/run-q4-sc117-512k-vision.json) | [run-q4-sc117-512k-int8-vision.json](profiles/run-q4-sc117-512k-int8-vision.json) | [run-q4-sc117-128k-turbo.json](profiles/run-q4-sc117-128k-turbo.json) |

- Both default 512K profiles (as well as `run-q4-512k-k8v4.json` and `run-q4-sc117-512k-k8v4-vision.json`) ship with **Full-Pool Hot Promotion** enabled (K8V4 + 16.25 GiB full expert RAM arena + 1,100 VRAM expert slots + 20,480 resident VRAM KV slots + DFlash2 Q4 drafter). Artifact origins, sizes, and SHA-256 checksums are listed in [model-artifacts.json](model-artifacts.json).
- **System RAM & WSL2 Setup**: **24 GB** allocated to WSL2 is enough to run the complete 512K pipeline smoothly. On 32 GB Windows hosts, setting `memory=26GB` in `%USERPROFILE%\.wslconfig` keeps Windows responsive while comfortably fitting the 16.25 GiB full expert arena and 3.98 GiB pinned K8V4 KV cache.

## Additional Profiles & Historical IQ2 Baselines

- **IQ2 Historical Daily Profile**: Preserved in [run-optimized-512k.json](profiles/run-optimized-512k.json) with 512K INT8, DFlash2, and prompt lookup measurements.
- **Fused Experts Experimental Profile**: Dedicated CUDA fused kernels for Qwen4's IQ2/IQ3 expert layouts, delivering **1,334 → 1,520 tok/s (+14.0%)** 64K prefill under matched chunking and cache settings. [Fused Profile](profiles/run-fused-experts-512k.json) · [A/B Data](results/optimization-512k/hybrid-fused-fit-fused-layer-major.jsonl)

DFlash2 shares identical layer routing between prefill and decode with causal-masked draft blocks. Quantizing both selector codebooks from BF16 to Q4_0 reduces drafter VRAM from **416 MiB to 242 MiB**. Each QSA layer holds 20,480 resident VRAM KV slots backed by 3.98 GiB pinned host KV, a 16.25 GiB resident full expert arena, and `mmap`-backed Engram tables. [Build Log](results/optimization-512k/build-config.log) · [512K Engine Log](results/q4-512k-full-arena/engine-512k-6tiers.log)

### IQ2 Matched-Input Historical Sweep

Each row generates 256 tokens from a cold prompt (unit: tok/s).

| Tier | Prompt Tokens | Prefill Base → Daily | Gain | Decode Base → Daily | Gain |
|---|---:|---:|---:|---:|---:|
| Short Chat | 41 | 87.8 → 75.5 | −14.0% | 56.3 → 55.8 | −0.9% |
| Short Code | 49 | 86.7 → 52.8 | −39.1% | 67.9 → 69.0 | +1.6% |
| Code Copy | 1,425 | 445.4 → 451.5 | +1.4% | 105.0 → 98.8 | −5.9% |
| 32K | 31,716 | 1,060.1 → 1,304.2 | **+23.0%** | 49.3 → 49.7 | +0.8% |
| 64K | 64,067 | 1,128.5 → 1,306.4 | **+15.8%** | 44.4 → 52.3 | **+17.9%** |
| 128K | 130,219 | 986.9 → 1,325.9 | **+34.4%** | 49.5 → 48.8 | −1.4% |
| 256K | 261,004 | 907.1 → 1,193.4 | **+31.6%** | 40.6 → 53.3 | **+31.4%** |
| 512K | 522,900 | 751.3 → 977.8 | **+30.2%** | 34.2 → 40.0 | **+17.2%** |

**512K TTFT drops from 11m 37s to 8m 55s, and decode rises from 34.2 to 40.0 tok/s.** Follow-up turns drop from 27.2 s to 21.1 s TTFT with decode rising from 33.9 to 45.4 tok/s, and all long-context retrieval checks hit 3/3. Fixed-prefix 64K reuse caches 63,939 tokens, reads 141 new tokens, and returns the first token in 2.02 s. [IQ2 Raw Data](results/optimization-512k/) · [All Results & 1M Q4 KV](results/README.md)

## Build and Prepare Q4 Weights

Built with Strata engine 0.1.73, CUDA 13.2, CMake, Ninja, and GCC (`sm_89` for RTX 4070 Laptop). Run from the repository root:

```bash
export CONFIG_REPO="$PWD"
export STRATA_ROOT="$HOME/Strata-Qwen4"
export MODEL_ROOT="$HOME/qwen4-models"
export CUDA_ROOT="${CUDA_ROOT:-/usr/local/cuda-13.2}"

git clone --no-checkout https://github.com/saatvik-viniak/Strata.git "$STRATA_ROOT"
git -C "$STRATA_ROOT" checkout --detach 18d4670a1a0bd08a683dfff98c446feaa86dc739
for patch in strata-qwen4-dflash2-pr-7797 qwen4-iq2-down-support qwen4-dflash2-config qwen4-512k-optimization; do
  git -C "$STRATA_ROOT" apply "$CONFIG_REPO/patches/$patch.patch"
done

python -m venv .venv
source .venv/bin/activate
python -m pip install -r "$STRATA_ROOT/terminal/requirements.txt" huggingface_hub gguf
bash scripts/build-q4.sh --with-baseline
bash scripts/build-vision.sh

# Standard edition
bash scripts/download-models.sh --q4
bash scripts/prepare-models.sh --q4

# SC117 abliterated edition
bash scripts/download-models.sh --sc117
bash scripts/prepare-models.sh --sc117
```

The standard build places weights under `trunk-iq4-xs-40.gguf` and `pack-iq4-xs-40/` with a shared Engram file. The SC117 build writes to an isolated `q4-sc117/` directory while sharing the DFlash2 Q4 drafter pack, KV settings, and vision projector. Pass `--mtp` to prepare standard MTP and 327 MiB lightweight MTP comparison weights. [Artifacts & SHA-256](model-artifacts.json) · [Licenses & Notices](NOTICE.md)

## Launch Local OpenAI-Compatible API

```bash
export STRATA_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(36))')"
# Default standard edition (512K Full-Pool Hot Promotion)
bash scripts/serve.sh
# SC117 abliterated edition (512K Full-Pool Hot Promotion)
bash scripts/serve.sh profiles/run-q4-sc117-512k-vision.json
# SC117 128K Elastic Turbo profile (147.7 tok/s peak)
bash scripts/serve.sh profiles/run-q4-sc117-128k-turbo.json
# SC117 512K INT8 optional profile
bash scripts/serve.sh profiles/run-q4-sc117-512k-int8-vision.json
```

The Windows one-click launcher `scripts/qwen4-start.cmd` automatically starts the 512K Full-Pool Hot Promotion daily profile out of the box.

The server listens on `127.0.0.1:18086` and implements the OpenAI Chat Completions API. To expose it to a remote NewAPI instance via reverse SSH tunnel:

```bash
ssh -N -R 127.0.0.1:3147:127.0.0.1:18086 <server-alias>
```

Set the same `STRATA_API_KEY` and Base URL `http://127.0.0.1:3147` in your NewAPI channel. [Standard Channel](integration/newapi-test-channel.json) · [SC117 Channel](integration/newapi-test-channel-sc117.json) · [Standard Registry](integration/test-registry-model.json) · [SC117 Registry](integration/test-registry-model-sc117.json)

All source patches, profiles, engine logs, GPU telemetry, and raw JSONL traces are open in this repository: [Patches](patches/) · [Scripts](scripts/) · [Benchmarks](bench/) · [Results Index](results/README.md)

---

## Benchmark Methodology and Reproducibility

<sub>
All measurements were recorded on Ryzen 7 7745HX, RTX 4070 Laptop 8 GiB (dGPU direct mode, PCIe Gen4 x8 measured at 13.3 GB/s), 32 GiB DDR5 (26 GiB assigned to WSL2), SC117 UD-IQ4_XS + DFlash2 Q4 (<code>--draft-conf 0.55</code>, 8-token speculative verification window), greedy decoding, and zero expert disk reads (<code>expert_file_reads = 0</code>).
<br><br>
<b>512K Daily Profile Peak (146.4 tok/s)</b>: 512K Full-Pool Hot Promotion profile (<code>profiles/run-q4-sc117-512k-vision.json</code>, 1,100 VRAM expert slots, 713 MiB free VRAM) generating an ascending integer sequence (38 → 512 tokens, 0.42 s TTFT, DFlash2 acceptance 424/433 = 97.9%, VRAM expert hit rate 80.5%). Raw records: <a href="results/q4-512k-full-arena/peak-bench.jsonl">peak-bench.jsonl</a> and <a href="results/q4-512k-full-arena/engine-512k-peak.log">engine-512k-peak.log</a>.
<br>
<b>512K Structured Code Editing (127.2 tok/s)</b>: Same 512K daily profile performing verbatim structured Python list output/editing (1,627 → 512 tokens, 2.95 s TTFT, DFlash2 acceptance 428/448 = 95.5%, VRAM expert hit rate 71.1%).
<br>
<b>512K Real-World Coding (77.7 tok/s)</b>: Same 512K daily profile on standalone code generation (49 → 256 tokens, 0.52 s TTFT, DFlash2 acceptance 164/207 = 79.2%, VRAM expert hit rate 64.8%); open-ended chat (41 → 256 tokens) under the same profile runs at 55.0 tok/s.
<br>
<b>128K Elastic Turbo Peak (147.7 tok/s)</b>: 128K elastic all-VRAM KV profile (<code>profiles/run-q4-sc117-128k-turbo.json</code>, K8V4 <code>--kv-grow</code>, 1,475 VRAM expert slots, 14 GiB pinned expert arena, 702 MiB free VRAM) on the same structured sequence workload (38 → 512 tokens, 0.40 s TTFT, 97.9% draft acceptance, 86.8% VRAM hit rate); structured code editing hits 136.2 tok/s, real-world coding 78.3 tok/s, and chat 57.3 tok/s. Engine log: <a href="results/q4-512k-full-arena/engine-128k-turbo.log">engine-128k-turbo.log</a>.
<br>
<b>512K Full-Context Decode (51.0 tok/s, +66.7%)</b>: 512K Full-Pool Hot Promotion profile running <code>scripts/benchmark-daily-affinity.py</code> (seed <code>630822</code>, greedy decoding, 1,024-token generation per tier). After ingesting 522,913 tokens, continuous 1,024-token decode runs at 51.0 tok/s (+66.7% vs. 30.6 tok/s INT8 baseline, +47.0% vs. 34.7 tok/s previous K8V4), with 1,208.5 tok/s prefill, 432.83 s TTFT, 18/18 exact needle retrieval across 16K–512K, and <code>pswpin = 0</code>. Raw records: <a href="results/q4-512k-full-arena/6tiers.jsonl">6tiers.jsonl</a> and <a href="results/q4-512k-full-arena/engine-512k-6tiers.log">engine-512k-6tiers.log</a>.
</sub>
