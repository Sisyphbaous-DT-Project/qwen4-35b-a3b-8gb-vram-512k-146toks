# Qwen4 Q4 · 8 GiB 跑满 512K INT8

一张 RTX 4070 Laptop 8 GiB，读入 **522,900 token**，生成 **256 token**。UD-IQ4_XS 主权重、IQ4_NL Engram 和 INT8 KV 同时运行，512K 的三处检索全中。原档到新档，首字从 **18 分 13 秒缩到 9 分 29 秒**，整轮省下 **8 分 50 秒**。

## 六处关键技术

- **跨块续驻**：同一个 QSA 层处理相邻子块时，首块搬入已有 INT8 KV，后续块沿用已暂存的历史并追加新页。层和连续位置共同决定能否复用。 [Q4 补丁](../../patches/qwen4-iq4-512k.patch)
- **热谱驻留**：用合成的短聊、代码和复制请求标定 40 层、10,240 个专家位置的顺序。显存先装入前 1,000 个专家，运行中每 12 个验证窗口最多换入 64 个专家，并用衰减计数更新热点。 [热度表](../../profiles/q4/) · [配置](../../profiles/run-q4-512k.json)
- **分层连读**：将最多三个 2,048 token 子块合成 6,144 token 大块，以层为外循环复用专家权重和投影。512K 冷读用 86 个大块覆盖 40 层。 [512K 日志](q4-int8-final-win-hot-lazy-reuse.log)
- **双态路由缓冲**：专家索引和路由分组表支持锁页内存与普通内存。路由拷贝和 GPU 消费保持同一 CUDA 流上的顺序。 [路由表实验](q4-int8-screen-route-tables.jsonl) · [Q4 补丁](../../patches/qwen4-iq4-512k.patch)
- **三阶权重池**：显卡负责驻留的热专家，10.5 GiB 主机内存缓存其余常用专家，文件层按需读取冷专家和 Engram。每个 QSA 层另有 20,480 个显存 KV 槽，长历史的 INT8 KV 放在约 5.16 GiB 锁页内存。 [收官引擎日志](q4-int8-final-win-hot-lazy-reuse.log)
- **量化草稿索引**：DFlash2 用 Q4_0 候选词表查找草稿 token，收官实测的 GPU 草稿驻留为 242 MiB。长文基准使用 6 token 草稿验证窗口和 0.55 置信阈值。 [DFlash2 制品](../../model-artifacts.json) · [收官配方](../../bench/q4/q4-final-variant.json)

## 同权重对照

硬件为 RTX 4070 Laptop 8 GiB、Ryzen 7 7745HX、32 GiB RAM 和 NVMe，环境为 Windows 11 + WSL2 Arch。两边用相同 UD-IQ4_XS、IQ4_NL Engram、INT8 KV、单路贪婪解码与同一份合成长文，每档生成 256 token。

| 档位 | 输入 token | 预填充 原档 → 日用档 | 解码 原档 → 日用档 | 日用档首字 | 检索 |
|---|---:|---:|---:|---:|---:|
| 32K | 31,716 | 613.1 → 1,102.9（**+79.9%**） | 30.45 → 41.27（**+35.5%**） | 28.88 s | 3/3 |
| 64K | 64,067 | 612.4 → 1,237.8（**+102.1%**） | 26.16 → 41.50（**+58.7%**） | 51.90 s | 3/3 |
| 128K | 130,219 | 593.2 → 1,129.5（**+90.4%**） | 23.87 → 37.50（**+57.1%**） | 115.56 s | 3/3 |
| 256K | 261,004 | 555.4 → 1,067.2（**+92.1%**） | 20.63 → 34.32（**+66.3%**） | 245.00 s | 3/3 |
| 512K | 522,900 | 478.8 → 920.0（**+92.1%**） | 16.89 → 29.53（**+74.9%**） | 569.29 s | 3/3 |

速度单位为 token/s。五档合计读入 **1,009,906 token**、生成 **1,280 token**。合计吞吐用固定工作量除以各档耗时之和，提升用「原档耗时 ÷ 日用档耗时 − 1」计算。32K 和 512K 使用原引擎首轮，64K、128K、256K 使用同一原引擎的补测。两次原档均为 953 个显存专家槽和 1,280 token 子块。首轮的专家内存预算为 10.87 GiB，实锁 8.87 GiB。补测预算 10.50 GiB，实锁 5.00 GiB。 [原档首轮](q4-int8-baseline-local-strata.jsonl) · [原档补测](q4-int8-baseline-headroom-original-pinned-reserve.jsonl) · [日用档](q4-int8-final-win-hot-lazy-reuse.jsonl)

| 五档合计 | 原档 | Q4 日用档 | 吞吐提升 |
|---|---:|---:|---:|
| 预填充耗时 | 1,937.87 s | 1,008.73 s | **92.1%** |
| 解码耗时 | 56.49 s | 35.32 s | **59.9%** |
| 请求整轮耗时 | 1,997.40 s | 1,045.79 s | **91.0%** |

**512K 续聊**复用 **509,952 token**，新读 **12,961 token**。原档复用 508,160 token，新读 14,753 token。首字 **42.84 → 23.98 秒**，预填充 **353.3 → 558.2 token/s**，解码 **27.22 → 30.95 token/s**，两档续聊均通过三处检索。 [续聊实测](q4-int8-final-win-hot-lazy-reuse.jsonl)

## 融合专家与实验配方

- **四位融合专家**：CUDA 融合专家新增 IQ4_XS 门控、上投影和 Q4_K 下投影组合，直接处理压缩专家，并为 Q4_K 下投影补回权重最小值和组内激活和的乘积。数值测试通过。在单独的长文检索配方中，64K 和 128K 分别读到 **1,214.0** 和 **966.2 token/s**，两档检索均为 3/3。 [融合实测](q4-int8-fit-q4-fusion.jsonl) · [数值测试](iq4-fused-parity.log)
- **稀页直送**：QSA 先选出历史页，再按查询批次把选中页载入显存页缓存。64K 与 128K 记录分别为 **872.1** 和 **791.5 token/s**，两档三处检索全中。 [稀页配方](../../bench/q4/q4-fit-variants.json) · [实测](q4-int8-fit-sparse-pages.jsonl)
- **冷专家宽算**：CPU 侧的 Q4_K 下投影复用 AVX-512 多 token 向量内核，运行前检查结果逐位一致。16K 冷读配方实测 **522.0 → 814.7 token/s**。 [CPU 配方](../../bench/q4/q4-decode-cpu-variants.json) · [实测](q4-int8-decode-cpu.jsonl)

64K 组合筛选使用同一份 **64,067 token** 输入，冷读后生成 128 token，再对同一前缀跑两轮 192 token 续聊。完整记录包含组合耗时、验收率、PCIe 探测和缓存状态。 [五组原始数据](q4-int8-combinations.jsonl) · [组合配方](../../bench/q4/q4-combinations.json) · [组合排序](q4-final-selection.json)

| 64K 配方 | 冷预填充 | 首轮解码 | 续聊解码均速 | 首轮整轮 |
|---|---:|---:|---:|---:|
| 固定热点 | 607.2 | 40.01 | 40.85 | 108.93 s |
| 热谱驻留 | 1,096.6 | 33.19 | 42.95 | 62.33 s |
| 热谱驻留＋跨块续驻 | **1,131.7** | 34.00 | 41.24 | **60.59 s** |
| 热谱驻留＋跨块续驻＋QSA 解码 | 1,110.6 | 31.62 | 40.43 | 61.90 s |
| 热谱驻留＋跨块续驻＋四位融合专家 | 484.2 | 31.81 | **43.36** | 136.39 s |

## 复现日用档

在配置仓库根目录的 Linux 或 WSL Shell 执行。编译用 NVIDIA CUDA 13.2、CMake、Ninja 和 GCC。目录通过环境变量传入。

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
bash scripts/download-models.sh --q4
bash scripts/prepare-models.sh --q4
```

下载脚本校验 Unsloth 的两个 GGUF 分片和 RadixArk 草稿文件的 SHA-256。准备脚本拆出 40 层主干、生成运行包和草稿词表、布置专家热度表。 [文件指纹](../../model-artifacts.json) · [源码和权重来源](../../NOTICE.md)

```bash
export STRATA_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(36))')"
bash scripts/serve.sh profiles/run-q4-512k.json
```

本机 API 使用 `http://127.0.0.1:18086/v1`，支持流式生成。 [Windows 转发与实时指标](../../integration/q4-windows.md)

## 复现实验

基准独立启动引擎，合成同一份语料并核对三处检索。冷读和续聊基准使用默认种子 `630822`，组合筛选使用 `714276`。结果写进 `$MODEL_ROOT/runtime`。

```bash
python scripts/benchmark-q4.py --variants bench/q4/local-strata.json \
  --tag baseline --short --sizes 32768 524288 --followup
python scripts/benchmark-q4.py --variants bench/q4/q4-baseline-headroom.json \
  --tag baseline-headroom --sizes 32768 65536 131072 262144
python scripts/benchmark-q4.py --variants bench/q4/q4-final-variant.json \
  --tag final --sizes 32768 65536 131072 262144 524288 --followup
python scripts/benchmark-q4-decode.py --variants bench/q4/q4-combinations.json \
  --tag combinations --depth 65536
python scripts/rank-q4-combinations.py "$MODEL_ROOT/runtime/combinations.jsonl"
STRATA_QWEN4_IQ4_PREFILL=1 "$STRATA_ROOT/build-q4lite/prefill_fused_iq_test" --only="Qwen4 IQ4_XS"
```

冷读对照、DFlash2 验证长度、专家驻留、CPU 下投影、稀疏选页和融合专家共用基准入口，更换 `--variants` 即可重跑相应配方。MTP 对照使用 `download-models.sh --q4 --mtp` 与 `prepare-models.sh --q4 --mtp` 生成轻量 MTP 包。官方引擎对照通过 `STRATA_OFFICIAL_ROOT` 指向解包后的 Strata q4-lite 0.1.75.1。 [全部配方](../../bench/q4/) · [结构化结果与原始日志](./)
