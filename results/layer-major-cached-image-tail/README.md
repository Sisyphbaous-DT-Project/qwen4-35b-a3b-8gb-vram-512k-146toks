# 图文续聊快车道恢复（Cached-Image Text-Tail `layer-major` 实测）

本目录记录 [qwen4-layer-major-cached-image-tail.patch](../../patches/qwen4-layer-major-cached-image-tail.patch) 在 **RTX 4070 Laptop 8 GiB + 32 GiB DDR5（WSL2 26 GiB）** 上的完整复现、真机 A/B 测速与边界验证结果。

## 问题根因与修复设计

在多轮 OpenAI 多模态对话中，客户端每轮都会重传包含历史图片的完整消息列表，服务端持续向引擎发送 `GENI` 并在 `generate.cpp` 中挂载整条请求的 `sp.embd_rows`。此前 `engine/src/prefill/prefill.cpp` 的 `lm_prepare()` 仅凭整指针判空 `if (embd_rows != nullptr)` 便直接拒绝 `layer-major`，导致历史图片命中前缀缓存后，同一场对话后续所有纯文本长续聊均退回普通 chunk-major 路径。

本次采用克制的区间级准入修复：

- 在单请求入口 `Prefill::run(tokens, n, pos0, err, allow_cached_images)` 中扫描本次实际新读区间 `[pos0, pos0 + n)` 是否存在非空视觉行，并将结果显式传入 `lm_prepare_chain()` / `lm_prepare()`；
- 完整保留设备端 mRoPE 三维位置表与 `sp.embd_rows` 指针，确保图片之后的旋转坐标与非对齐索引块续读语义严格一致；
- 多请求合并 `run_multi()`、多卡 `--layer-split`（`split && embd_rows != nullptr`）与批槽 `BGENI`（`admit_slot >= 0`）保持原有门禁，专注单卡单请求热路径。

## 一、干净显存余量真机 A/B 测速

- **硬件与配置**：Ryzen 7 7745HX、RTX 4070 Laptop 8 GiB（独显直连，PCIe Gen4 x8 实测 **13.3–13.4 GB/s**）、32 GiB DDR5（WSL2 26 GiB）、SC117 `UD-IQ4_XS`、K8V4、`--expert-cache 1000`（启动后余量 **841–848 MiB**，大块前 **624–649 MiB**，全程零 `<512 MiB` 告警）、`--prefill 2048`、`STRATA_PREFILL_LM_TOKENS=6144`、`STRATA_QSA_STAGE_REUSE=1`、`STRATA_STAGER_CPUS=3,7,9,13`、DFlash2 Q4、CPU `strata-vision`、贪心采样、真实 OpenAI HTTP 流式接口。
- **测试流程**：首轮发送 `640×480` 验证码图片（`CODE 4217`）建立缓存前缀（`RESUME = 359`，非对齐起点），随后连续追加两段多样化长日志文本并各接一轮 220-token 追问。

| 测试阶段 | 实际新读 / 总上下文（token） | 修前路径（`LM=0`）<br>TTFT / 预填充 / 生成 | **修后路线 A（`LM=1`）**<br>TTFT / 预填充 / 生成 | 实测提升 |
|---|---:|---|---|---:|
| **首轮读图**（`image_initial`） | 353 / 353 | 4.15s / 203.0 / 61.6 | 5.63s / 181.1 / 46.3（正常走普通视觉路径，准确读出 `CODE 4217`） | 保持原路径 |
| **第一段纯文本续聊**（`tail_16k`） | **21,592** / 21,951 | 29.07s / **744.9 tok/s** | **14.62s** / **1,485.3 tok/s**（4 个 5,889 大块） | **+99.4%（2.00×，省 14.45 秒）** |
| **第一段 220-tok 追问**（`recall_16k`） | 67 / 22,024 | 0.93s / — / 47.3 tok/s（草稿 62.3%） | 1.14s / — / **45.3 tok/s**（草稿 **70.7%**） | 图码 + 首尾暗号 **3/3 全中** |
| **第二段纯文本续聊**（`tail_32k`） | **42,915** / 65,158 | 60.22s / **715.2 tok/s** | **28.97s** / **1,485.8 tok/s**（7 个 6,132 大块） | **+107.7%（2.08×，省 31.26 秒）** |
| **65K 220-tok 追问**（`recall_32k`） | 82 / 65,246 | 1.41s / — / 50.9 tok/s（草稿 79.7%） | 1.24s / — / **60.0 tok/s**（草稿 **85.0%**） | 图码 + 前后四暗号 **5/5 全中** |

## 二、完整功能与边界验证（11/11 全通）

在 1,100 槽全配视觉日用档下同步完成了全套边界与反例实测（全程零 `nonfinite` 或 CUDA 报错）：

- **专家搬运量直降 86.6%**：16,073 token 纯文本续聊（`RESUME=327`）命中 3 个 `layer-major` 大块，专家流式搬运由 **78,952 blobs 降至 10,568 blobs（-86.6%）**；35-token 图文综合追问逐字完全一致。
- **非对齐续读**：`RESUME=327`（`327 % 4 = 3`）与 `RESUME=359`（`359 % 4 = 3`）均稳定命中 `layer-major`，旧图验证码与新增文本暗号全部精确召回。
- **检查点恢复**：分支切换恢复至 `RESUME=316` 后命中 3 个 6,048-token 大块，图文记忆与文本暗号均正确。
- **同网格换图保护**：相同分辨率换图后引擎因 `embeddings changed` 正确拒绝复用旧状态（`RESUME=0`），准确读出新图 `CODE 7351`。
- **尾段新图回退**：续聊尾段新增图片时（`RESUME=327`，新读 5,295 token），区间检查准确识别新视觉行并回退普通视觉路径，正确读出 `NEW_IMAGE_42`。
