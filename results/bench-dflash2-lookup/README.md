# Community benchmark on NVIDIA GeForce RTX 4070 Laptop GPU

Measured on 2026-12-05 with `tools/strata_bench.py` (suite 1, 1 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 4070 Laptop GPU, 8 GiB VRAM
- CPU: AMD Ryzen 7 7745HX with Radeon Graphics (8 cores, 16 threads); installed RAM: 23.5 GiB; storage: WSL2 virtual ext4 disk on host NVMe
- OS: Linux 6.6.114.1-microsoft-standard-WSL2; NVIDIA driver 596.36; CUDA 13.2
- Strata: project 0.1.73, base commit 18d4670a1a0bd08a683dfff98c446feaa86dc739; engine 0.1.73

## Model and configuration

- Model and quantization: Qwen4-35B-A3B-UD-IQ2_XXS
- Context: 262144 tokens; parallel slots: 1
- Settings: Native IQ expert GPU path, 262144 context, INT8 KV, 32768 VRAM-resident KV cells with host streaming, 4096 prefill, automatically profiled expert cache; DFlash2 Q4_0 with block-input tap, window 6, confidence 0.8, plus suffix lookup 3 and lookup windows up to 8. MTP disabled. Thinking off, temperature 0.

## Method

Run by `python tools/strata_bench.py --long --runs 1` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 1 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 1 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 1 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 3 | — | 60.1 (51.3-89.5) | 0.51 (0.48-0.61) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 1 | 598.3 (598.3-598.3) | — | 6.75 (6.75-6.75) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 1 | 1785.7 (1785.7-1785.7) | — | 9.03 (9.03-9.03) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 1 | 1845.5 (1845.5-1845.5) | — | 17.42 (17.42-17.42) |
| agent session, follow-up turns | 14903 (14903-14903) at the last turn | see below | up to 64 | 1 | see below | 70.4 (51.3-72.7) | 4.62 (3.60-8.03) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14130 (14130-14130) new tokens of the files are read once); first turn (nothing cached) first token: 2.31 s (2.31-2.31). Corpus: `repo_docs` (7b2fb029303d) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 238.9 | 2.315 | 83.1 |
| 1 | 5005 | 565 | 4440 | 558.4 | 8.026 | 70.4 |
| 2 | 6529 | 5059 | 1470 | 411.4 | 3.605 | 72.7 |
| 3 | 9811 | 6580 | 3231 | 645.8 | 5.041 | 70.4 |
| 4 | 11929 | 9861 | 2068 | 550.6 | 3.791 | 69.1 |
| 5 | 14903 | 11977 | 2926 | 638.4 | 4.623 | 51.3 |

Per-request data: [results.json](results.json). Engine trace: [dflash2-lookup.log](../engine-logs/dflash2-lookup.log). Suite time: 80 s.
