# 512K 优化实测与复现

设备为 RTX 4070 Laptop 8 GiB、Ryzen 7 7745HX、32 GiB DDR5-4800、NVMe，运行 Windows 11 与 Arch WSL2。引擎为 Strata 0.1.73 的 `q4_lite`、CUDA 13.2 和 `sm_89` 构建。主模型使用 Qwen4-35B-A3B UD-IQ2_XXS，Engram 使用 IQ4_NL。

| 五个长输入请求 | 总耗时 | 综合速度 |
|---|---:|---:|
| 原档 | 1233.45 秒 | 基线 |
| 优化日用档 | 952.42 秒 | **+29.5%** |
| 日用档加上 64K 选用融合专家档 | 946.19 秒 | **+30.4%** |

统计 32K、64K、128K、256K、512K 各一轮的端到端耗时，包含 1,009,906 个新读入 token 和 1,280 个生成 token。两套方案的速度按同样工作量的总耗时之比计算。混合选档取融合档的 64K 实测，其他四档取日用档实测。

## 正式 A/B

两档使用相同输入、主模型权重和输出预算。表里的长档每次从头读入，生成 256 token。输入长度为实际值，读入和生成速度的单位均为 token/s。领先百分比以原档速度为分母。负百分比表示优化档在该项较慢。

| 档位 | 实际输入 | 原档读入 | 优化档读入 | 读入领先 | 原档生成 | 优化档生成 | 生成领先 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 短聊 | 41 | 87.8 | 75.5 | −14.0% | 56.3 | 55.8 | −0.9% |
| 短代码 | 49 | 86.7 | 52.8 | −39.1% | 67.9 | 69.0 | +1.6% |
| 代码复制 | 1,425 | 445.4 | 451.5 | +1.4% | 105.0 | 98.8 | −5.9% |
| 32K | 31,716 | 1,060.1 | 1,304.2 | +23.0% | 49.3 | 49.7 | +0.8% |
| 64K | 64,067 | 1,128.5 | 1,306.4 | +15.8% | 44.4 | 52.3 | +17.9% |
| 128K | 130,219 | 986.9 | 1,325.9 | +34.4% | 49.5 | 48.8 | −1.4% |
| 256K | 261,004 | 907.1 | 1,193.4 | +31.6% | 40.6 | 53.3 | +31.4% |
| 512K | 522,900 | 751.3 | 977.8 | +30.2% | 34.2 | 40.0 | +17.2% |

512K 首字从 696.85 秒降到 535.28 秒，缩短 23.2%。两边实际子块都是 2048 token，PCIe 探测分别是 13.4 和 13.3 GB/s。正式长档中，原档和优化档每档三个检索点都通过。

| 512K 续聊 | 原档 | 优化档 | 变化 |
|---|---:|---:|---:|
| 重读 token | 15,009 | 15,009 | 0% |
| 首字 | 27.21 秒 | 21.14 秒 | 快 22.3% |
| 生成 | 33.91 token/s | 45.38 token/s | 快 33.8% |
| 整轮 | 34.73 秒 | 26.75 秒 | 快 23.0% |

512K 的续聊在同一条长消息末尾改写一小段。该请求没有命中额外近尾检查点，收益来自实际读入和生成更快。历史固定、提问可分条时，客户端可显式指定 `strata_prefix`。64K 单独验证时，显式固定文档前缀后续聊只读入 141 token，约 2.02 秒出首字，三个检索点全通过。

## 32K 与 128K 交错复测

按原档、优化档、优化档、原档运行，使用正式 A/B 的相同文本。下表比较两轮平均。四次 PCIe 探测都在 13.3–13.4 GB/s。原档这次两次都只分到 1024 token 子块和约 1500 个专家槽，优化档两次为 2048 token 和约 1800–1900 个槽。读入结果体现整套运行配置在当时显存预算下的表现。

| 档位 | 读入 | 读入领先 | 生成 | 生成领先 | 首字缩短 |
|---|---:|---:|---:|---:|---:|
| 32K | 557.1 → 1,408.0 | +152.8% | 42.9 → 44.7 | +4.2% | 60.6% |
| 128K | 676.7 → 1,248.7 | +84.5% | 44.1 → 48.2 | +9.4% | 45.8% |

32K 的优化档两次生成分别为 47.9 和 41.4 token/s，原档为 43.4 和 42.3，单轮区间有交叠。128K 的两次优化档分别为 47.0 和 49.4，原档为 46.3 和 41.8 token/s。每次均通过三个检索点。

## 融合专家实验

原生 CUDA 融合覆盖模型实际使用的三对专家格式，分别为 IQ2_XXS/IQ2_XS、IQ2_XS/IQ2_S 和 IQ2_S/IQ3_XXS。三组 CUDA 数值对照均通过。经验性能取决于 I/O 和专家分组，因此固定同一读入路径再比较。

| 实际子块 2048、逐块读入 | FP16 读入（两轮平均） | 融合读入 | 读入领先 | FP16 生成 → 融合生成 |
|---|---:|---:|---:|---:|
| 32K | 766.6 | 825.9 | +7.7% | 53.2 → 45.7 |
| 64K | 914.6 | 1,359.0 | +48.6% | 53.3 → 49.6 |

两种内核走逐块方案时，全部通过长文检索。在其中一次带融合的按层读入中，64K 达到 1,499.7 token/s，32K 为 644.7 token/s。短档一次冷读的 Engram 等待很容易掩盖专家计算的收益。

两边同为 2048 子块、6144 大块、2066 专家槽的按层对照中，64K 的首次读入从 1,333.9 到 1,520.5 token/s，领先 14.0%。生成从 53.0 到 46.0 token/s，慢 13.2%。两边均通过三处检索。这组说明融合值得保留作为偏读入的实验档，512K 日用表仍采用已经完整验证的 FP16 路径。

## 草稿与生成参数

Strata 候选的实际显存专家槽均为 2066。两轮默认值夹住另外三个实验。三列单位为生成 token/s。

| DFlash2 参数 | 短聊 | 短代码 | 代码复制 |
|---|---:|---:|---:|
| 窗口 6，置信阈值 0.55，两轮平均 | 61.9 | 79.2 | 101.0 |
| 窗口 6，置信阈值 0.35 | 62.8 | 78.1 | 100.3 |
| 窗口 8，置信阈值 0.55 | 57.7 | 70.2 | 104.0 |
| 窗口 6，阈值 0.55，长匹配时跳过草稿 | 58.0 | 75.1 | 99.4 |

另测了一套 327 MiB 的轻量 MTP。它用 Q2_0 草稿专家、复用主模型的词表，移除了草稿包里多余的两张词表权重。短聊 67.7、短代码 60.0、代码复制 93.3，32K 生成 48.1 token/s。配置保留为备选。

## 资源放置

- GPU 放主模型的常用计算、热点专家、20,480 槽 KV 和草稿。优化档启动时记录 1,913 个专家槽，原档是 1,821 个。草稿从 416 MiB 降到 242 MiB。
- CPU 从 RAM 执行部分冷专家，Strata 按实际链路和 CPU 专家池测速自动分担。
- WSL 的约 24 GiB RAM 预算优先留给约 5.16 GiB 的 INT8 KV 和专家池。Engram 保持 `mmap`，NVMe 提供冷页。
- 结果覆盖单请求、温度 0 及合成长文本检索。不同启动的实际专家槽数和读入块会波动。1M Q4 KV 的原始实测见[原版数据索引](../README.md)。

32K 部署筛选中，`mmap` 约 1436 读入和 52.4 生成，Engram 直读约 1442 和 54.4。两轮实际块大小不同，支持继续以 `mmap` 为日用设置。把 CPU 专家线程设为 12 的那轮约 1462 和 44.5，默认使用七个工作线程和一个主线程。

BigMoeOnEdge v0.52.1 使用现有 IQ2 主干和 IQ4_NL Engram 的重新打包文件。在同一张卡上，两组 4K 窗口的短请求均算对题，生成分别为 10.1 和 9.8 token/s。第二组将显存专家缓存增至约 2.8 GiB，并让 CPU 处理 25% 的缓存缺失。现有 Strata 组合继续作为本机部署方案。

## 验证与使用范围

- 本地 HTTP 服务以 524,288 窗口启动，短请求返回 `OK.`。CUDA 标量和 Tensor Core 草稿遮罩均通过数值对照。
- 草稿缓存回退、停放和分支恢复在使用同一 CUDA 算法时逐位通过。默认批量与短窗口算法之间存在约 9×10⁻⁸ 的相对 RMS 舍入差异。在原引擎和优化引擎中复现了相同差异。
- 本机 API 以回环地址通过 512K 窗口及 Chat Completions 验证。

## 原始记录

- [正式 A/B 原档](final-int8-old.jsonl) 和 [优化档](final-int8-optimized.jsonl) 各包含短聊、短代码、复制任务、长输入和续聊。
- [交错复测汇总](recheck.log) 与 [GPU 遥测](recheck-gpu.csv) 记录每次重启的上下文块、实际专家槽、PCIe、温度与频率。GPU 采样以相对时间记录。
- [融合专家完整对照](fused-controlled.log)、[同分组按层对照](hybrid-fused-fit.log) 与 [融合数值验证](gpu-fused-iq-parity.log) 对应逐块和按层两种调度。
- [生成参数对照](decode-controlled.log)、[轻量 MTP](mtp-slim-screen.log)、[资源放置](deployment-choices.log)、[固定前缀](tail-pin-screen.log) 和 [BigMoeOnEdge](bmoe-tuned.log) 记录各实验的参数和逐请求结果。引擎日志中的路径使用通用变量。

## 复现测速

先用[构建说明](../../README.md#构建与准备权重)准备优化引擎。在同一 Git 基线上为原档创建独立工作树，仅应用前三份补丁，并构建该工作树里的原档二进制。

```bash
export BASE_STRATA_ROOT="$HOME/Strata-Qwen4-baseline"
git -C "$STRATA_ROOT" worktree add --detach "$BASE_STRATA_ROOT" 18d4670a1a0bd08a683dfff98c446feaa86dc739
for patch in strata-qwen4-dflash2-pr-7797 qwen4-iq2-down-support qwen4-dflash2-config; do
  git -C "$BASE_STRATA_ROOT" apply "$PWD/patches/$patch.patch"
done
STRATA_ROOT="$BASE_STRATA_ROOT" bash scripts/build-strata.sh
```

保持 `STRATA_ROOT`、`BASE_STRATA_ROOT`、`MODEL_ROOT` 与构建时一致，在配置仓库根目录运行。两个引擎顺序运行，每次从 `strata --serve` 的标准输入直接送入相同 token 序列。每份合成长输入在约 12%、53% 和 89% 处各放一个检索码，温度为 0。

```bash
python scripts/benchmark.py --variants bench/final-int8.json --tag final-int8 \
  --short --sizes 32768 65536 131072 262144 524288 --followup
python scripts/benchmark.py --variants bench/recheck.json --tag recheck --sizes 32768 131072
python scripts/benchmark.py --variants bench/fused-ab.json --tag fused-controlled --sizes 32768 65536
python scripts/benchmark.py --variants bench/hybrid-fused-fit.json --tag hybrid-fused-fit --sizes 65536
python scripts/benchmark.py --variants bench/decode-ab.json --tag decode-controlled --short
python scripts/benchmark.py --variants bench/system-check.json --tag deployment-choices --sizes 32768
python scripts/benchmark.py --variants bench/tail-pin.json --tag tail-pin-screen --sizes 65536 --followup
python scripts/summarize-benchmark.py runtime/bench
```

筛选阶段使用旧一版测试文本，传 `--shared-archive` 运行 `bench/screen.json --short --sizes 32768` 或 `bench/stacks.json --short --sizes 65536 --followup`。轻量 MTP 在模型准备完成后，使用 `bench/rival-mtp.json --short --sizes 32768` 复现。

## 内核验证与框架对照

```bash
bash scripts/build-strata.sh strata tap_plan_test dflash2_attention_mode_test dflash2_q4lite_test dflash2_ring_test prefill_fused_iq_test
export LD_LIBRARY_PATH="$CUDA_ROOT/targets/x86_64-linux/lib:$CUDA_ROOT/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ctest --test-dir "$STRATA_ROOT/build-q4lite" -R '^(tap_plan_test|dflash2_attention_mode_test)$' --output-on-failure
STRATA_DF2_ATTN_TC=0 "$STRATA_ROOT/build-q4lite/dflash2_q4lite_test"
STRATA_DF2_ATTN_TC=1 "$STRATA_ROOT/build-q4lite/dflash2_q4lite_test"
STRATA_DF2_CTX_BATCH=0 "$STRATA_ROOT/build-q4lite/dflash2_ring_test" "$MODEL_ROOT/dflash2-q4.pack"
STRATA_QWEN4_IQ_PREFILL=1 "$STRATA_ROOT/build-q4lite/prefill_fused_iq_test" --only=Qwen4 --no-timing
```

BigMoeOnEdge 对照使用 v0.52.1 Linux x86_64 CLI 和同版本 CUDA pack。解压放至同一目录，将该目录写入 `BMOE_ROOT`。 [BigMoeOnEdge v0.52.1](https://github.com/Helldez/BigMoeOnEdge/releases/tag/v0.52.1)

```bash
python scripts/prepare-bmoe.py --strata-root "$STRATA_ROOT" --model-root "$MODEL_ROOT" "$MODEL_ROOT/qwen4-bmoe.gguf"
bash scripts/benchmark-bmoe.sh baseline
bash scripts/benchmark-bmoe.sh tuned
```
