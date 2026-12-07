# Qwen4-35B-A3B + Strata：双 Q4 主推方案

**8 GiB 显卡，Qwen4 35B 的四位主权重，512K INT8 上下文。** RTX 4070 Laptop 上的普通审查版 UD-IQ4_XS 日用档，相比同权重原档，32K 到 512K 五档合计 **预填充 +92.1%、解码 +59.9%、整体 +91.0%**。总耗时从 **33 分 17 秒缩到 17 分 26 秒**。512K 实读 522,900 token，预填充从 **478.8 跑到 920.0 token/s**，解码从 **16.89 跑到 29.53 token/s**，三处长文检索全中。

这套配方把 **跨块续驻、热谱驻留、分层连读** 叠在一起。读入时，同层相邻块沿用已搬到显存的 INT8 KV。输出时，实测热度表与低频换入让高频专家优先留在显卡上。显存、内存和 NVMe 一起承担 35B 模型和 512K 历史。 [Q4 完整实测与复现](results/q4-512k/README.md) · [Q4 日用配置](profiles/run-q4-512k.json) · [Q4 源码补丁](patches/qwen4-iq4-512k.patch)

前一版 UD-IQ2_XXS 方案在同一台机器上，将 32K 到 512K 五个请求的合计吞吐提高了 **29.5%**。搭配 64K 融合专家档，合计吞吐提高 **30.4%**。 [IQ2 实测与复现](results/optimization-512k/README.md)

## 四核备料：让显卡少等权重

主线程要给显卡发任务，权重准备线程要把下一批专家备好。原先这两拨活挤在 CPU 0；现在主线程留在原处，32 个备料线程去另外四个物理核。CUDA 调度、专家计算池和模型参数照旧。

在 Ryzen 7 7745HX + RTX 4070 Laptop 的 SC117 日用档上，读入约 64K、生成 1,024 token：**首字 46.89 → 37.93 秒，读入 1,369 → 1,693 token/s，整条请求 70.05 → 58.39 秒。** 主线程等 CPU 调度从约 20–21 秒降到不到 1 秒（64 token 输出的独立诊断轮）。跨块续驻负责少搬历史 KV，四核备料负责及时把专家权重送到 GPU，两项都已写进日用配方。 [分核实测与复现](results/daily-cpu-affinity/README.md)

## 两套 Q4 主推方案

| 方案 | 主权重 | 图片输入 | 运行配置 |
|---|---|---|---|
| 普通审查版 | Unsloth UD-IQ4_XS | CPU 视觉读取器 | [run-q4-512k.json](profiles/run-q4-512k.json) |
| SC117 无审查版 | SC117 UD-IQ4_XS abliterated | CPU 视觉读取器 | [run-q4-sc117-512k-vision.json](profiles/run-q4-sc117-512k-vision.json) |

两套配置共用 512K INT8 KV、DFlash2 Q4 草稿、20,480 个显存 KV 槽和 1,000 个专家显存槽。SC117 首片与视觉投影器的来源、版本和 SHA-256 见 [Q4 制品清单](model-artifacts.json)。

## 补充配方

- **IQ2 历史日用档**仍保存在 `run-optimized-512k.json`，包含对应的 512K INT8、DFlash2 和 prompt lookup 实测。 [IQ2 配置](profiles/run-optimized-512k.json)
- **融合专家实验档**适合集中读入。CUDA 融合内核处理 Qwen4 使用的三组 IQ2/IQ3 专家格式；同分块和同专家缓存的 64K 对照，预填充 **1,334 → 1,520 token/s（+14.0%）**。 [融合档](profiles/run-fused-experts-512k.json) · [对照数据](results/optimization-512k/hybrid-fused-fit-fused-layer-major.jsonl)

DFlash2 在读入和生成阶段使用同一种取层方式，草稿块使用因果遮罩。两张候选词表从 BF16 转为 Q4_0，草稿显存从 **416 MiB 降到 242 MiB**。每个 QSA 层保留 20,480 个显存 KV 槽，约 5.16 GiB 的长历史 KV 由锁页内存承担。显卡保留热专家，CPU 分担冷专家，Engram 用 `mmap` 按需读取。 [构建记录](results/optimization-512k/build-config.log) · [512K 引擎日志](results/optimization-512k/final-int8-optimized.log)

## IQ2 同输入测速

表中各行生成 256 token。长档从头读入。正百分比表示优化档更快，速度单位为 token/s。

| 档位 | 实际输入 | 读入 原档 → 日用档 | 提升 | 生成 原档 → 日用档 | 提升 |
|---|---:|---:|---:|---:|---:|
| 短聊 | 41 | 87.8 → 75.5 | −14.0% | 56.3 → 55.8 | −0.9% |
| 短代码 | 49 | 86.7 → 52.8 | −39.1% | 67.9 → 69.0 | +1.6% |
| 代码复制 | 1,425 | 445.4 → 451.5 | +1.4% | 105.0 → 98.8 | −5.9% |
| 32K | 31,716 | 1,060.1 → 1,304.2 | **+23.0%** | 49.3 → 49.7 | +0.8% |
| 64K | 64,067 | 1,128.5 → 1,306.4 | **+15.8%** | 44.4 → 52.3 | **+17.9%** |
| 128K | 130,219 | 986.9 → 1,325.9 | **+34.4%** | 49.5 → 48.8 | −1.4% |
| 256K | 261,004 | 907.1 → 1,193.4 | **+31.6%** | 40.6 → 53.3 | **+31.4%** |
| 512K | 522,900 | 751.3 → 977.8 | **+30.2%** | 34.2 → 40.0 | **+17.2%** |

**512K 首字 11 分 37 秒 → 8 分 55 秒，生成 34.2 → 40.0 token/s。** 续聊首字 27.2 → 21.1 秒，生成 33.9 → 45.4 token/s。原档和优化档的长文检索每档均为 3/3。固定文档前缀的 64K 实验复用 63,939 token，重读 141 token，2.02 秒出首字。 [同输入原始数据](results/optimization-512k/) · [原版数据与 1M Q4 KV 实测](results/README.md)

## 构建与准备 Q4 权重

使用 Strata engine 0.1.73、CUDA 13.2、CMake、Ninja 和 GCC。RTX 4070 Laptop 使用 `sm_89`。在配置仓库根目录执行以下命令。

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

# 普通审查版
bash scripts/download-models.sh --q4
bash scripts/prepare-models.sh --q4

# SC117 无审查版
bash scripts/download-models.sh --sc117
bash scripts/prepare-models.sh --sc117
```

普通版使用 `trunk-iq4-xs-40.gguf`、`pack-iq4-xs-40/` 和共用 Engram 文件。SC117 版写入独立的 `q4-sc117/` 目录，两套权重各自保留主干、pack 和专家索引。DFlash2 Q4 草稿包、INT8 KV 参数和视觉投影器共用。`--mtp` 可生成普通 MTP 与 327 MiB 轻量 MTP 对照权重。 [权重来源、大小与 SHA-256](model-artifacts.json) · [代码来源与许可](NOTICE.md)

## 启动本机 Q4 API

```bash
export STRATA_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(36))')"
bash scripts/serve.sh
# 启动 SC117 无审查版
bash scripts/serve.sh profiles/run-q4-sc117-512k-vision.json
```

服务监听 `127.0.0.1:18086`，兼容 OpenAI Chat Completions。接入 NewAPI 时，配置服务密钥和回环 SSH 转发。

```bash
ssh -N -R 127.0.0.1:3147:127.0.0.1:18086 <server-alias>
```

在 NewAPI 渠道填入相同的 `STRATA_API_KEY`，Base URL 为 `http://127.0.0.1:3147`。 [普通 Q4 渠道](integration/newapi-test-channel.json) · [SC117 渠道](integration/newapi-test-channel-sc117.json) · [普通 Q4 条目](integration/test-registry-model.json) · [SC117 条目](integration/test-registry-model-sc117.json)

源码补丁、实验配置、性能日志、GPU 遥测和生成对照均可直接查看。 [补丁](patches/) · [复现脚本](scripts/) · [实验配置](bench/) · [测试索引](results/README.md)
