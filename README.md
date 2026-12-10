<p align="center"><b>简体中文</b> · <a href="README.en.md">English</a></p>

# Qwen4-35B-A3B on 8GB VRAM + 32GB RAM：RTX 4070 Laptop 512K 全能日用档

**8 GiB 笔记本显卡（RTX 4070 Laptop）+ 32 GiB 内存、4-bit（UD-IQ4_XS）MoE 主权重、单一 512K 长上下文日用主档——基于 Strata + DFlash2 投机解码 + K8V4 混合精度 KV 与全池热晋架构，不用为速度砍上下文，也不用为长文忍受慢吐字。**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/kpi-banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/kpi-banner-light.svg">
    <img alt="Qwen4-35B-A3B 8GB VRAM 32GB RAM RTX 4070 Laptop 512K 单一主档极速峰值 146.4 tok/s、结构化代码编辑 127.2 tok/s、日常手写代码 77.7 tok/s、128K 弹性极限档峰值 147.7 tok/s、512K 满载生成 51.0 tok/s（+66.7%）" src="assets/kpi-banner-dark.svg" width="100%">
  </picture>
</p>

> 在 **RTX 4070 Laptop 8 GiB + 32 GiB DDR5（WSL2 26 GiB）** 上本地部署 **Qwen4-35B-A3B**，**不缩水 512K 单一主档**一口气吞下 **522,913 token** 后依然保持 **51.0 tok/s** 流畅生成（较原版 **+66.7%**），预填充拉升至 **1,208.5 tok/s**，首字提速 **38.3 秒**，全六档 18 项长文检索 **100% 精确命中**，全程 **零专家磁盘读取（`expert_file_reads = 0`）**、**零 Swap 读入（`pswpin = 0`）**，提供完整 **OpenAI 兼容 API** 与多模态视觉支持。

[English README](README.en.md) · [快速上手](#构建与准备-q4-权重) · [512K 新主档配置](profiles/run-q4-sc117-512k-vision.json) · [128K 极限档配置](profiles/run-q4-sc117-128k-turbo.json) · [全池热晋完整实测](results/q4-512k-full-arena/README.md) · [测试说明与复现口径](#测试说明与复现口径)

---

## 核心架构升级：全池热晋（全池常驻 + 热槽直晋 + 键精值压）

这轮更新把 **512K 日用主档** 推上了一个全新台阶。以前 8 GiB 显卡跑 35B MoE 模型，长上下文和高速吐字往往互相掣肘：显存装不下全部专家，主机内存又只敢留一部分热专家补集，剩下的冷专家每次调用都得去翻 SSD；这一版通过一套紧密咬合的组合拳，把显存、PCIe、内存与 CPU 彻底打通成一条无阻塞流水线：

- **键精值压（K8V4 混合精度 KV）**：把注意力机制里负责「找位置」的 Key 保留 INT8 全精度、负责「取内容」的 Value 经旋转变换压缩为 Q4_0，每槽 KV 体积从 **1,056 B 降至 816 B**。512K 上下文主机锁页 KV 从 **5.16 GiB 骤降至 3.98 GiB（立省 1.18 GiB）**，显存常驻 KV 池同步瘦身约 **47 MiB**——正是这口宝贵的内存与显存余量，直接撬动了下面的全量专家常驻。
- **全池常驻（16.25 GiB 全专家内存池）**：把全模型 40 层 × 256 个专家共 **16.25 GiB** 权重一次性全部装入主机内存常驻池，其中 **10 GiB** 直接锁页注册给 GPU 高速直访，彻底告别 NVMe 专家磁盘读取（全程 **`expert_file_reads = 0`**）。7 个物理核 CPU 专家池以 **37.1 GB/s（46 μs/expert）** 满速协同供给，512K 全六档跑完 `pswpin = 0`、最低可用内存仍稳守 **1.67 GiB**。
- **热槽直晋（1,100 显存热槽 + PCIe 异构分担 + 热点直晋）**：全池常驻同步解锁两道隐藏加速器——GPU 直接通过 **13.3 GB/s** PCIe 通道分担高热冷专家计算（PCIe Share），并在开启 `STRATA_ADAPT_FETCH=2` 后将高频命中的冷专家「边算边顺手晋升」进 **1,100 个显存热专家槽**（较旧版再扩 **+100 槽**，录完 1–8 token CUDA Graph 后依然稳留 **600+ MiB** 显存安全垫，6K 分层连读大块全程不降级）。
- **四核备料 + 跨块续驻**：32 个专家准备线程独占 **4 个物理核**（`STRATA_STAGER_CPUS=3,7,9,13`），不再与主线程争抢 CPU 0，单 64K 主线程调度等待从 **20–21 秒压至 1 秒以内**；同层相邻子块直接沿用已上显存的历史 KV，512K 历史 KV 重复搬运量由 **657.42 GiB 锐减至 220.85 GiB**。[四核备料补丁](patches/qwen4-stager-cpus.patch) · [跨块续驻实测](results/cross-chunk-kv-residency/README.md)
- **三项长对话稳态护航**（[qwen4-serve-stability.patch](patches/qwen4-serve-stability.patch)，由 `scripts/build-q4.sh` 自动接入）：
  - **草稿弹性缩窗**：8-token DFlash2 投机验证遇瞬时显存紧张时自动逐级缩窗并原位重试，保住整条超长对话不中断；
  - **围栏边界护航**：精准识别思考收尾标记紧贴 Markdown 三反引号代码围栏或跨分块截断的场景，杜绝代码被吞或空正文；
  - **精准中断收口**：修正请求入队与取消标记复位时序，客户端点击停止或断流后即时收口，不空耗生成配额。

## 全场景实测成绩

### 1. 日常高频与极速峰值（512K 日用主档 vs 128K 极限档）

在同一台 RTX 4070 Laptop 8 GiB 上，不砍上下文的 **512K 主档** 即可在真实写代码场景跑出 **77.7 tok/s**、结构化代码编辑跑出 **127.2 tok/s**、极速峰值直冲 **146.4 tok/s**；搭配 **128K 弹性全显存极限档**（`--kv-grow` + **1,475 显存热槽** + **14 GiB** 锁页专家池），峰值进一步刷新至 **147.7 tok/s**。

| 测试场景 | 输入 → 输出 | **512K 日用主档（1,100 槽）**<br>首字 / 生成 / 显存命中 | **128K 弹性极限档（1,475 槽）**<br>首字 / 生成 / 显存命中 |
|---|---:|---|---|
| **日常对话（`chat`）** | 41 → 256 tok | 0.42s / **55.0 tok/s** / 64.3% | 0.40s / **57.3 tok/s** / 69.8% |
| **手写代码（`code`）** | 49 → 256 tok | 0.52s / **77.7 tok/s** / 64.8% | 0.50s / **78.3 tok/s** / 70.1% |
| **结构化代码编辑（`code_edit`）** | 1,627 → 512 tok | 2.95s / **127.2 tok/s** / 71.1% | 2.30s / **136.2 tok/s** / 78.4% |
| **高规律序列峰值（`seq_peak`）** | 38 → 512 tok | 0.42s / **146.4 tok/s** / 80.5% | 0.40s / **147.7 tok/s** / 86.8% |

### 2. 16K 到 512K 全六档长上下文三方同卷对照

三套版本使用同一套脚本 `scripts/benchmark-daily-affinity.py`、同一随机种子（`630822`）、贪心采样与 **1,024-token** 生成预算，每档从头冷预填充并校验三处长文暗号。全六档 **18/18 精确命中**。

| 输入档位 | 实测输入 | 原版 INT8<br>（首字 / 预填充 / 生成） | 上版 K8V4（1,000 槽）<br>（首字 / 预填充 / 生成） | **全池热晋 512K 主档（1,100 槽）**<br>（首字 / 预填充 / 生成） | 生成提速<br>（对比 INT8 / 上版 K8V4） |
|---|---:|---|---|---|---:|
| **16K** | 15,413 | 19.43s / 800 / 46.2 | 10.84s / 1,427 / 51.0 | **10.18s / 1,519.2 / 63.0** | **+36.4% / +23.5%** |
| **32K** | 31,729 | 19.53s / 1,629 / 51.5 | 22.44s / 1,416 / 52.3 | **20.30s / 1,566.4 / 63.1** | **+22.5% / +20.7%** |
| **64K** | 64,080 | 39.10s / 1,648 / 50.1 | 44.18s / 1,455 / 47.4 | **40.84s / 1,570.8 / 57.9** | **+15.6% / +22.2%** |
| **128K** | 130,232 | 83.99s / 1,552 / 45.0 | 95.16s / 1,372 / 48.8 | **85.42s / 1,525.7 / 53.9** | **+19.8% / +10.5%** |
| **256K** | 261,017 | 187.32s / 1,397 / 40.6 | 210.81s / 1,240 / 41.2 | **185.62s / 1,406.8 / 57.6** | **+41.9% / +39.8%** |
| **512K** | 522,913 | 471.12s / 1,112 / 30.6 | 491.43s / 1,065 / 34.7 | **432.83s / 1,208.5 / 51.0** | **+66.7% / +47.0%** |

完整逐请求 JSONL 与脱敏引擎日志见 [全池热晋实测报告](results/q4-512k-full-arena/README.md)；历史四核 INT8 与上一版 K8V4 报告见 [四核备料基线](results/daily-cpu-affinity/README.md) 与 [键精值压历史对照](results/q4-k8v4-512k/README.md)。

## 主推与可选配置矩阵

| 方案 | 主权重 | 图片输入 | **默认 512K 全池热晋主档** | 512K INT8 可选档 | 128K 弹性极限档 |
|---|---|---|---|---|---|
| 普通审查版 | Unsloth UD-IQ4_XS | CPU 视觉读取器 | [run-q4-512k.json](profiles/run-q4-512k.json) | [run-q4-512k-int8.json](profiles/run-q4-512k-int8.json) | — |
| SC117 无审查版 | SC117 UD-IQ4_XS abliterated | CPU 视觉读取器 | [run-q4-sc117-512k-vision.json](profiles/run-q4-sc117-512k-vision.json) | [run-q4-sc117-512k-int8-vision.json](profiles/run-q4-sc117-512k-int8-vision.json) | [run-q4-sc117-128k-turbo.json](profiles/run-q4-sc117-128k-turbo.json) |

- 两套默认 512K 主档（以及同步更新的 `run-q4-512k-k8v4.json`、`run-q4-sc117-512k-k8v4-vision.json`）均已开启 **全池热晋（K8V4 + 16.25 GiB 全专家池 + 1,100 显存热槽 + 20,480 显存 KV 槽 + DFlash2 Q4 草稿）**。SC117 首片与视觉投影器的来源、版本和 SHA-256 见 [Q4 制品清单](model-artifacts.json)。
- **内存与 WSL2 建议**：WSL2 分配 **24 GB** 内存即可稳妥跑通全套 512K 流程；32 GB 主机推荐在 Windows 用户目录 `.wslconfig` 中将 WSL2 内存设为 **`26GB`** 左右（如 `memory=26GB`），既为 Windows 保留顺畅运行空间互不干扰，也能完整容纳 16.25 GiB 全专家常驻池与 3.98 GiB 锁页 KV，跑得又快又稳。

## 补充配方与历史基线

- **IQ2 历史日用档**保存在 [run-optimized-512k.json](profiles/run-optimized-512k.json)，包含对应的 512K INT8、DFlash2 和 prompt lookup 实测。
- **融合专家实验档**面向集中读入，CUDA 融合内核处理 Qwen4 使用的三组 IQ2/IQ3 专家格式；同分块和同专家缓存的 64K 对照，预填充 **1,334 → 1,520 token/s（+14.0%）**。[融合档](profiles/run-fused-experts-512k.json) · [对照数据](results/optimization-512k/hybrid-fused-fit-fused-layer-major.jsonl)

DFlash2 在读入和生成阶段使用同一种取层方式，草稿块使用因果遮罩。两张候选词表从 BF16 转为 Q4_0，草稿显存从 **416 MiB 降到 242 MiB**。每个 QSA 层保留 20,480 个显存 KV 槽，3.98 GiB 锁页主机 KV 与 16.25 GiB 全专家常驻池协同运转，Engram 用 `mmap` 按需读取。[构建记录](results/optimization-512k/build-config.log) · [全池热晋 512K 引擎日志](results/q4-512k-full-arena/engine-512k-6tiers.log)

### IQ2 同输入历史测速

表中各行生成 256 token，长档从头读入，速度单位为 token/s。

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

**512K 首字 11 分 37 秒 → 8 分 55 秒，生成 34.2 → 40.0 token/s。** 续聊首字 27.2 → 21.1 秒，生成 33.9 → 45.4 token/s。原档和优化档的长文检索每档均为 3/3。固定文档前缀的 64K 实验复用 63,939 token，重读 141 token，2.02 秒出首字。[同输入原始数据](results/optimization-512k/) · [原版数据与 1M Q4 KV 实测](results/README.md)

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

普通版使用 `trunk-iq4-xs-40.gguf`、`pack-iq4-xs-40/` 和共用 Engram 文件。SC117 版写入独立的 `q4-sc117/` 目录，两套权重各自保留主干、pack 和专家索引。DFlash2 Q4 草稿包、KV 参数和视觉投影器共用。`--mtp` 可生成普通 MTP 与 327 MiB 轻量 MTP 对照权重。[权重来源、大小与 SHA-256](model-artifacts.json) · [代码来源与许可](NOTICE.md)

## 启动本机 Q4 API

```bash
export STRATA_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(36))')"
# 启动默认普通审查版（512K 全池热晋主档）
bash scripts/serve.sh
# 启动 SC117 无审查版（512K 全池热晋主档）
bash scripts/serve.sh profiles/run-q4-sc117-512k-vision.json
# 启动 SC117 128K 弹性全显存极限档（峰值 147.7 tok/s）
bash scripts/serve.sh profiles/run-q4-sc117-128k-turbo.json
# 启动 SC117 512K INT8 可选档
bash scripts/serve.sh profiles/run-q4-sc117-512k-int8-vision.json
```

Windows 一键启动脚本 `scripts/qwen4-start.cmd` 已自动对接新版 512K 全池热晋主档，开箱即用。

服务监听 `127.0.0.1:18086`，兼容 OpenAI Chat Completions。接入 NewAPI 时，配置服务密钥和回环 SSH 转发。

```bash
ssh -N -R 127.0.0.1:3147:127.0.0.1:18086 <server-alias>
```

在 NewAPI 渠道填入相同的 `STRATA_API_KEY`，Base URL 为 `http://127.0.0.1:3147`。[普通 Q4 渠道](integration/newapi-test-channel.json) · [SC117 渠道](integration/newapi-test-channel-sc117.json) · [普通 Q4 条目](integration/test-registry-model.json) · [SC117 条目](integration/test-registry-model-sc117.json)

源码补丁、实验配置、性能日志、GPU 遥测和生成对照均可直接查看。[补丁](patches/) · [复现脚本](scripts/) · [实验配置](bench/) · [测试索引](results/README.md)

---

## 测试说明与复现口径

<sub>
全部数据实测于 Ryzen 7 7745HX、RTX 4070 Laptop 8 GiB（独显直连，PCIe Gen4 x8 实测 13.3 GB/s）、32 GiB DDR5（WSL2 分配 26 GiB）、SC117 UD-IQ4_XS + DFlash2 Q4（<code>--draft-conf 0.55</code>，8-token 投机验证窗口）、贪心采样、零专家磁盘读取（<code>expert_file_reads = 0</code>）。
<br><br>
<b>512K 单一主档极速峰值（146.4 tok/s）</b>：512K 全池热晋日用主档（<code>profiles/run-q4-sc117-512k-vision.json</code>，1,100 显存专家槽，剩余显存 713 MiB）执行高规律递增整数序列生成（输入 38 token，输出 512 token，首字 0.42 秒，DFlash2 草稿接受率 424/433 = 97.9%，解码显存命中率 80.5%）。原始记录见 <a href="results/q4-512k-full-arena/peak-bench.jsonl">peak-bench.jsonl</a> 与 <a href="results/q4-512k-full-arena/engine-512k-peak.log">engine-512k-peak.log</a>。
<br>
<b>512K 结构化代码编辑（127.2 tok/s）</b>：同一 512K 日用主档执行结构化 Python 列表原样输出与编辑负载（输入 1,627 token，输出 512 token，首字 2.95 秒，DFlash2 草稿接受率 428/448 = 95.5%，解码显存命中率 71.1%）。
<br>
<b>512K 日常手写代码（77.7 tok/s）</b>：同一 512K 日用主档执行独立手写代码生成任务（输入 49 token，输出 256 token，首字 0.52 秒，DFlash2 草稿接受率 164/207 = 79.2%，解码显存命中率 64.8%）；同条件下日常开放对话（41 → 256 token）为 55.0 tok/s。
<br>
<b>128K 弹性极限档峰值（147.7 tok/s）</b>：128K 弹性全显存极限档（<code>profiles/run-q4-sc117-128k-turbo.json</code>，K8V4 <code>--kv-grow</code> 弹性显存 KV，1,475 显存专家槽，14 GiB 锁页全专家池，剩余显存 702 MiB）执行相同高规律递增序列负载（38 → 512 token，首字 0.40 秒，草稿接受率 97.9%，显存命中率 86.8%）；同档结构化代码编辑 136.2 tok/s、手写代码 78.3 tok/s、日常对话 57.3 tok/s。原始日志见 <a href="results/q4-512k-full-arena/engine-128k-turbo.log">engine-128k-turbo.log</a>。
<br>
<b>512K 满载生成（51.0 tok/s，较原版 +66.7%）</b>：512K 全池热晋日用主档运行 <code>scripts/benchmark-daily-affinity.py</code>（种子 <code>630822</code>，贪心采样，每档 1,024-token 生成），实读 522,913 token 后持续生成 1,024 token 实测 51.0 tok/s（对比原版 INT8 30.6 tok/s 提升 +66.7%，对比上一版 K8V4 34.7 tok/s 提升 +47.0%），预填充 1,208.5 tok/s，首字 432.83 秒，16K–512K 六档共 18 项长文检索 18/18 全部精确命中，全程 Swap 读入 <code>pswpin = 0</code>。完整数据见 <a href="results/q4-512k-full-arena/6tiers.jsonl">6tiers.jsonl</a> 与 <a href="results/q4-512k-full-arena/engine-512k-6tiers.log">engine-512k-6tiers.log</a>。
</sub>
