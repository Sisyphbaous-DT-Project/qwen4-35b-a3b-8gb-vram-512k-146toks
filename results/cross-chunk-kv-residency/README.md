# 跨块续驻

**跨块续驻**在层主序预填充中记录 GPU 暂存缓冲区当前承载的 KV 前缀及其有效末端位置。连续子块进入同一 QSA 层时，复用已经驻留的历史 INT8 KV，只把当前子块新增的 KV 追加到缓冲区。

同输入、同层主序调度的 64K、256K、512K 对照中，历史前缀的主机到显卡搬运量减少 **66.4%–66.7%**。512K 档处理 522,900 个输入 token 时，载荷从 **657.42 GiB 降到 220.85 GiB**。36 个检索标记全部命中；CUDA 字节对照覆盖的 **9,601,152** 个有效字节完全一致。

| 输入档位 | 输入 token | 原载荷 → 续驻载荷 | 载荷减少 | 检索结果 |
|---|---:|---:|---:|---:|
| 64K | 64,067 | 9.99 → 3.32 GiB | 66.7% | 12/12 |
| 256K | 261,004 | 163.71 → 54.56 GiB | 66.7% | 12/12 |
| 512K | 522,900 | 657.42 → 220.85 GiB | 66.4% | 12/12 |

[KV 载荷对照图](figures/ablation.pdf) · [层主序调度图](figures/schedule.pdf)

## 复现实验

数据、逐请求记录、CUDA 字节校验日志、测量补丁和图表生成脚本都在 `artifact/`。实验使用普通审查版 UD-IQ4_XS、仓库 `d7b8d6688ab430e6c8b90c9bc3bcc1648a3e1cc8` 的 Q4 配置和固定种子的合成检索提示。

先按 [Q4 日用档构建说明](../q4-512k/README.md#复现日用档)准备 Strata 和权重，再设置运行环境：

```bash
export CONFIG_REPO="$PWD"
export STRATA_ROOT="$HOME/Strata-Qwen4"
export MODEL_ROOT="$HOME/qwen4-models"
export RESULT_DIR="$PWD/kv-results"
export CUDA_ROOT="${CUDA_ROOT:-/usr/local/cuda-13.2}"
export LD_LIBRARY_PATH="$CUDA_ROOT/targets/x86_64-linux/lib:$CUDA_ROOT/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$RESULT_DIR"
```

应用 Q4 基础补丁后，再应用测量补丁并重新构建：

```bash
git -C "$STRATA_ROOT" apply "$CONFIG_REPO/results/cross-chunk-kv-residency/artifact/timing-build.patch"
bash scripts/build-strata.sh strata

# CUDA staging 字节校验
git -C "$STRATA_ROOT" apply "$CONFIG_REPO/results/cross-chunk-kv-residency/artifact/check-stage-parity.patch"
bash scripts/build-strata.sh kv_host_dma_parity
"$STRATA_ROOT/build-q4lite/kv_host_dma_parity" | tee "$RESULT_DIR/stage-parity.log"
```

运行两组交错顺序：

```bash
python results/cross-chunk-kv-residency/artifact/run-ablation.py \
  --bench-module "$CONFIG_REPO/scripts/benchmark-q4.py" \
  --tokenizer-files "$MODEL_ROOT/pack-iq4-xs-40/tokenizer" \
  --tokenizer-tools "$STRATA_ROOT/terminal/tools" \
  --engine "$STRATA_ROOT/build-q4lite/strata" \
  --config "$CONFIG_REPO/profiles/run-q4-512k.json" \
  --output "$RESULT_DIR/ablation.jsonl" \
  --sizes 65536 262144 524288 --max-tokens 64 --pair A --order 0 1

python results/cross-chunk-kv-residency/artifact/run-ablation.py \
  --bench-module "$CONFIG_REPO/scripts/benchmark-q4.py" \
  --tokenizer-files "$MODEL_ROOT/pack-iq4-xs-40/tokenizer" \
  --tokenizer-tools "$STRATA_ROOT/terminal/tools" \
  --engine "$STRATA_ROOT/build-q4lite/strata" \
  --config "$CONFIG_REPO/profiles/run-q4-512k.json" \
  --output "$RESULT_DIR/ablation.jsonl" \
  --sizes 65536 262144 524288 --max-tokens 64 --pair B --order 1 0

python results/cross-chunk-kv-residency/artifact/make-figures.py \
  --data "$RESULT_DIR/ablation.jsonl" \
  --parity "$RESULT_DIR/stage-parity.log" \
  --output "$RESULT_DIR"
```

`artifact/instrument-prefill.patch` adds page counters. `artifact/check-stage-parity.patch` builds the CUDA staging comparison. The checked-in `ablation.jsonl`, `summary.json`, and `stage-parity.log` preserve the reported run.
