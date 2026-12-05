# Community benchmark: Qwen4-35B-A3B UD-IQ2_XXS, no drafter

Measured on 2026-12-05 with `tools/strata_bench.py` (suite 1, 1 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 4070 Laptop GPU, 8 GiB VRAM
- CPU: AMD Ryzen 7 7745HX with Radeon Graphics (8 cores, 16 threads); installed RAM: 23.5 GiB; storage: WSL2 virtual ext4 disk on host NVMe
- OS: Linux 6.6.114.1-microsoft-standard-WSL2; NVIDIA driver 596.36; CUDA 13.2
- Strata: project 0.1.73, base commit 18d4670a1a0bd08a683dfff98c446feaa86dc739; engine 0.1.73

## Model and configuration

- Model and quantization: Qwen4-35B-A3B, Unsloth UD-IQ2_XXS experts and IQ4_NL Engram
- Context: 262144 tokens; parallel slots: 1
- Settings: Native IQ expert GPU path, 262144 context, INT8 KV, 32768 VRAM-resident KV cells with host streaming, 4096 prefill, automatically profiled expert cache; --spec 2 is required by the native verifier but MTP, DFlash2, suffix lookup and extended lookup are all disabled. Thinking off, temperature 0.

## Method

Run by `python tools/strata_bench.py --long --runs 1` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 1 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 1 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 1 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 3 | — | 46.0 (43.6-46.6) | 1.02 (0.96-1.12) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 1 | 423.7 (423.7-423.7) | — | 9.52 (9.52-9.52) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 1 | 1239.4 (1239.4-1239.4) | — | 12.99 (12.99-12.99) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 1 | 1826.0 (1826.0-1826.0) | — | 17.61 (17.61-17.61) |
| agent session, follow-up turns | 14956 (14956-14956) at the last turn | see below | up to 64 | 1 | see below | 57.0 (47.7-65.3) | 5.08 (4.21-12.78) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14134 (14134-14134) new tokens of the files are read once); first turn (nothing cached) first token: 3.69 s (3.69-3.69). Corpus: `repo_docs` (7b2fb029303d) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 149.6 | 3.694 | 46.2 |
| 1 | 5005 | 565 | 4440 | 351.0 | 12.783 | 47.7 |
| 2 | 6539 | 5068 | 1471 | 291.8 | 5.082 | 61.4 |
| 3 | 9834 | 6602 | 3232 | 582.4 | 5.603 | 57.0 |
| 4 | 11966 | 9897 | 2069 | 495.3 | 4.211 | 65.3 |
| 5 | 14956 | 12029 | 2927 | 634.0 | 4.653 | 51.2 |

Per-request data: [results.json](results.json). Engine trace: [no-drafter.log](../engine-logs/no-drafter.log). Suite time: 105 s.
