# Qwen4-35B-A3B + Strata：RTX 4070 Laptop 8 GiB

**8 GiB 显卡，Qwen4 35B 的四位主权重，512K INT8 上下文。** RTX 4070 Laptop 上的 UD-IQ4_XS 日用档，相比同权重原档，32K 到 512K 五档合计 **预填充 +92.1%、解码 +59.9%、整体 +91.0%**。总耗时从 **33 分 17 秒缩到 17 分 26 秒**。512K 实读 522,900 token，预填充从 **478.8 跑到 920.0 token/s**，解码从 **16.89 跑到 29.53 token/s**，三处长文检索全中。

这套配方把 **跨块续驻、热谱驻留、分层连读** 叠在一起。读入时，同层相邻块沿用已搬到显存的 INT8 KV。输出时，实测热度表与低频换入让高频专家优先留在显卡上。显存、内存和 NVMe 一起承担 35B 模型和 512K 历史。 [Q4 完整实测与复现](results/q4-512k/README.md) · [Q4 日用配置](profiles/run-q4-512k.json) · [Q4 源码补丁](patches/qwen4-iq4-512k.patch)

前一版 UD-IQ2_XXS 方案在同一台机器上，将 32K 到 512K 五个请求的合计吞吐提高了 **29.5%**。搭配 64K 融合专家档，合计吞吐提高 **30.4%**。 [IQ2 实测与复现](results/optimization-512k/README.md)

## 推荐配置

- **四位主权重日用档**用 `run-q4-512k.json`。UD-IQ4_XS 主权重、IQ4_NL Engram、DFlash2 Q4 草稿和 INT8 KV 共用 524,288 token 总窗口。每个 QSA 层有 20,480 个显存 KV 槽，专家有 1,000 个显存槽及 10.5 GiB 主机内存预算。 [构建和启动 Q4](results/q4-512k/README.md#复现日用档)
- **IQ2 日用档**用 `run-optimized-512k.json`。512K 总窗口包含输入和输出，使用 UD-IQ2_XXS 主权重、INT8 KV、DFlash2 和 prompt lookup。读入采用 FP16 专家路径，并按层聚合多个子块。生成使用 `--spec 6 --draft-conf 0.55`。 [IQ2 日用档](profiles/run-optimized-512k.json)
- **大段代码审阅、文档问答和集中读入**推荐 `run-fused-experts-512k.json`。这个配置用 CUDA 融合内核读 Qwen4 实际使用的三组 IQ2/IQ3 专家格式。对照两边同为 2048 token 子块、6144 token 大块和 2066 个专家槽，64K 读入 **1,334 → 1,520 token/s（+14.0%）**，首字 **48.1 → 42.2 秒**，整轮 **52.9 → 47.8 秒**。生成速度为 **53.0 → 46.0 token/s**，三处长文检索都答对。 [融合档](profiles/run-fused-experts-512k.json) · [对照数据](results/optimization-512k/hybrid-fused-fit-fused-layer-major.jsonl)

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

## IQ2 构建与准备权重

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
bash scripts/build-strata.sh
bash scripts/download-models.sh
bash scripts/prepare-models.sh
```

两个运行档共用主模型和 Engram 文件。准备脚本生成 `trunk40.gguf`、`pack-trunk40/`、`engram-iq4-nl.gguf`、专家索引、原 DFlash2 草稿包以及优化包 `dflash2-selector-q4.pack`。用 `--mtp` 运行下载和准备脚本，可以生成普通 MTP 与 327 MiB 轻量 MTP 测试所需的权重。 [权重来源、大小与 SHA-256](model-artifacts.json) · [代码来源与许可](NOTICE.md)

## 启动 IQ2 本机 API

```bash
export STRATA_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(36))')"
bash scripts/serve.sh                                        # 日用档
# 融合专家档使用这条命令启动
bash scripts/serve.sh profiles/run-fused-experts-512k.json
```

服务监听 `127.0.0.1:18080`，兼容 OpenAI Chat Completions。接入 NewAPI 时，配置独立服务密钥和回环 SSH 转发。

```bash
ssh -N -R 127.0.0.1:3147:127.0.0.1:18080 <server-alias>
```

在 NewAPI 渠道填入相同的 `STRATA_API_KEY`，Base URL 为 `http://127.0.0.1:3147`。 [渠道模板](integration/newapi-test-channel.json) · [注册表条目](integration/test-registry-model.json)

源码补丁、实验配置、性能日志、GPU 遥测和生成对照均可直接查看。 [补丁](patches/) · [复现脚本](scripts/) · [实验配置](bench/) · [测试索引](results/README.md)
