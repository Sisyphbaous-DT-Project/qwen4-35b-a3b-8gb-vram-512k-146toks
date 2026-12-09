# Qwen4-35B-A3B + Strata：8 GiB 显卡的 512K 日用档

**四位主权重、512K INT8 上下文，读完还能接着生成 1,024 token。** RTX 4070 Laptop 8 GiB 上，512K 实读 **522,913 token**，首字从上一版的 **569.29 秒降到 471.12 秒**，预填充从 **920 提到 1,112 token/s**。

[快速上手](#构建与准备权重) · [当前日用配置](profiles/run-q4-sc117-512k-vision.json) · [四核备料源码](patches/qwen4-stager-cpus.patch) · [逐请求数据和复现](results/daily-cpu-affinity/README.md) · [键精值压与稳态更新](#本次更新键精值压可选档与三项长对话稳态升级)

## 四核备料：给 GPU 发活的线程，不用再跟 32 个帮手抢核

主线程负责给显卡发任务，准备线程把下一批专家权重搬到暂存区。原先两拨活都挤在 CPU 0；这一版把 **32 个准备线程分给另外 4 个物理核**，主线程留在原位。单独的 64K 诊断里，主线程等 CPU 调度从 **20–21 秒降到不到 1 秒**。用相同的 SC117 模型和 1,024 token 输出复测，首字从 **46.89 降到 37.93 秒**，预填充从 **1,369 提到 1,693 token/s**。

- **跨块续驻**让同一层的相邻子块沿用已经搬上显存的 KV 历史，新块只追加自己那部分。512K 消融实验里，重复搬运的历史 KV 从 **657.42 GiB 降到 220.85 GiB**。[跨块续驻实测](results/cross-chunk-kv-residency/README.md)
- **分层连读和热谱驻留**把相邻子块按层一起处理，让热专家留在显卡，余下权重由内存和 NVMe 接力。[Q4 运行配方](results/q4-512k/README.md)

## 16K 到 512K 实测

| 输入档位 | 首字等待 | 预填充（token/s） | 生成（token/s） |
|---|---:|---:|---:|
| 16K | 43.89 → 19.43 秒（-55.7%） | 359 → 800（+122.7%） | 37.3 → 46.2（+23.8%） |
| 32K | 28.88 → 19.53 秒（-32.4%） | 1,103 → 1,629（+47.7%） | 41.3 → 51.5（+24.7%） |
| 64K | 51.90 → 39.10 秒（-24.7%） | 1,238 → 1,648（+33.1%） | 41.5 → 50.1（+20.8%） |
| 128K | 115.56 → 83.99 秒（-27.3%） | 1,130 → 1,552（+37.4%） | 37.5 → 45.0（+19.9%） |
| 256K | 245.00 → 187.32 秒（-23.5%） | 1,067 → 1,397（+30.9%） | 34.3 → 40.6（+18.4%） |
| 512K | 569.29 → 471.12 秒（-17.2%） | 920 → 1,112（+20.9%） | 29.5 → 30.6（+3.6%） |

16K 采用本轮的同条件开关对照；32K–512K 的参考值取自[上一版 Q4 日用档](results/q4-512k/README.md#同权重对照)，当时使用 Unsloth UD-IQ4_XS、生成 256 token。本轮四核档每次生成 1,024 token。256K 四核版跑了两次，表中三项指标均取整条请求用时最短的一轮；百分比按未舍入数据计算。

## 两套 Q4 主推方案

| 方案 | 主权重 | 图片输入 | 默认 INT8 主档 | 键精值压 K8V4 可选档 |
|---|---|---|---|---|
| 普通审查版 | Unsloth UD-IQ4_XS | CPU 视觉读取器 | [run-q4-512k.json](profiles/run-q4-512k.json) | [run-q4-512k-k8v4.json](profiles/run-q4-512k-k8v4.json) |
| SC117 无审查版 | SC117 UD-IQ4_XS abliterated | CPU 视觉读取器 | [run-q4-sc117-512k-vision.json](profiles/run-q4-sc117-512k-vision.json) | [run-q4-sc117-512k-k8v4-vision.json](profiles/run-q4-sc117-512k-k8v4-vision.json) |

两套配置共用 512K INT8 KV、DFlash2 Q4 草稿、20,480 个显存 KV 槽和 1,000 个专家显存槽。SC117 首片与视觉投影器的来源、版本和 SHA-256 见 [Q4 制品清单](model-artifacts.json)。

- **内存与 WSL2 建议**：WSL2 分配 **24 GB** 内存即可稳妥跑通全套 512K 流程；32 GB 主机推荐在 Windows 用户目录 `.wslconfig` 中将 WSL2 内存设为 **`26GB`** 左右（如 `memory=26GB`），既为 Windows 保留顺畅运行空间互不干扰，也让模型长上下文缓存跑得更宽松舒服。

## 本次更新：键精值压可选档与三项长对话稳态升级

主推日用档继续采用 **512K INT8**，兼顾全档位读入速度与精度；本次同步新增 **K8V4 键精值压可选档** 与三项面向长时间服务运行的稳态更新，全部补丁（[qwen4-serve-stability.patch](patches/qwen4-serve-stability.patch)）、配置与实测记录随本仓库一并开源，并由 `scripts/build-q4.sh` 自动接入构建。

- **键精值压（K8V4 可选档）**：在长上下文 KV 缓存中，负责检索定位的 Key 继续保留 INT8 全精度，负责承载内容的 Value 经旋转变换压缩为 Q4_0（单槽由 1,056 字节降至 816 字节）。512K 上下文主机锁页 KV 从 **5.16 GiB 降至 3.98 GiB（立省 1.18 GiB）**，512K 满载生成提速至 **34.7 token/s（+13.4%）**，16K–512K 六档共 18 项长文检索全部命中。适合内存余量偏紧或重度 512K 连续生成场景按需选用；日常高频 32K–256K 读入仍推荐默认 INT8 主档。[K8V4 可选配置](profiles/run-q4-sc117-512k-k8v4-vision.json) · [六档实测数据](results/q4-k8v4-512k/README.md)
- **草稿弹性缩窗**：面向 DFlash2 投机解码在 8 GiB 显存高负载下的验证阶段，单请求与批处理服务路径均加入动态缩窗重试机制。显存充裕时维持满幅 8-token 验证窗口；遇到瞬时显存吃紧时自动逐级收窄验证窗口、同步重建重复惩罚历史并原位重试，保住整条长对话稳定跑完。
- **围栏边界护航**：升级流式输出解析器的思维链收尾判定，当思考结束标记紧贴 Markdown 三反引号代码围栏或被网络分块截断时，精准切分推理内容与正式代码正文，彻底杜绝代码被吞或返回空正文。
- **精准中断收口**：修正引擎输入线程与主循环在请求入队和取消标记清理之间的并发顺序，仅在队列后方无待执行生成请求时复位过期停止信号。客户端点击停止或连接中断后，引擎即时终止当前窗口并安全收口，不空耗剩余生成配额，后续请求无缝衔接。

### 键精值压（K8V4）与默认 INT8 六档同口径对照

两套配置共用四核备料、跨块续驻、DFlash2 Q4 草稿与 1,024 token 贪心生成；16K–512K 六档三处检索均达到 **3/3 全中**。

| 输入档位 | 主机 KV（INT8 → K8V4） | 首字等待（INT8 → K8V4） | 预填充 tok/s（INT8 → K8V4） | 生成 tok/s（INT8 → K8V4） |
|---|---:|---:|---:|---:|
| 16K | 5.16 → 3.98 GiB | 19.43 → **10.84 秒** | 800 → **1,427** | 46.2 → **51.0** |
| 32K | 5.16 → 3.98 GiB | 19.53 → 22.44 秒 | 1,629 → 1,416 | 51.5 → **52.3** |
| 64K | 5.16 → 3.98 GiB | 39.10 → 44.18 秒 | 1,648 → 1,455 | 50.1 → 47.4 |
| 128K | 5.16 → 3.98 GiB | 83.99 → 95.16 秒 | 1,552 → 1,372 | 45.0 → **48.8** |
| 256K | 5.16 → 3.98 GiB | 187.32 → 210.81 秒 | 1,397 → 1,240 | 40.6 → **41.2** |
| 512K | 5.16 → **3.98 GiB** | 471.12 → 491.43 秒 | 1,112 → 1,065 | 30.6 → **34.7（+13.4%）** |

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
# 启动 SC117 无审查版（默认 INT8 主档）
bash scripts/serve.sh profiles/run-q4-sc117-512k-vision.json
# 启动 SC117 键精值压 K8V4 可选档（省 1.18 GiB 主机内存）
bash scripts/serve.sh profiles/run-q4-sc117-512k-k8v4-vision.json
```

服务监听 `127.0.0.1:18086`，兼容 OpenAI Chat Completions。接入 NewAPI 时，配置服务密钥和回环 SSH 转发。

```bash
ssh -N -R 127.0.0.1:3147:127.0.0.1:18086 <server-alias>
```

在 NewAPI 渠道填入相同的 `STRATA_API_KEY`，Base URL 为 `http://127.0.0.1:3147`。 [普通 Q4 渠道](integration/newapi-test-channel.json) · [SC117 渠道](integration/newapi-test-channel-sc117.json) · [普通 Q4 条目](integration/test-registry-model.json) · [SC117 条目](integration/test-registry-model-sc117.json)

源码补丁、实验配置、性能日志、GPU 遥测和生成对照均可直接查看。 [补丁](patches/) · [复现脚本](scripts/) · [实验配置](bench/) · [测试索引](results/README.md)
