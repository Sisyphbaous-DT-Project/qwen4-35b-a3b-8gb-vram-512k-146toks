# RTX 4070 Laptop 实测数据

[图文续聊快车道恢复（Cached-Image Text-Tail `layer-major` 实测）](layer-major-cached-image-tail/README.md)收录历史图片进缓存后纯文本长续聊恢复 `layer-major` 的 21K / 43K（65K 上下文）真机 A/B 测速（最高 +107.7% / 2.08×）与 11/11 边界验证记录。

[全池热晋（512K 全专家常驻 + 热槽直晋 + K8V4）与极速峰值实测](q4-512k-full-arena/README.md)收录 16K 至 512K 全六档 1,024-token 三方对比、日常对话/写代码/结构化编辑与极速峰值测试记录、以及脱敏后的引擎日志与原始 JSONL。

[键精值压（K8V4）历史六档实测](q4-k8v4-512k/README.md)收录上一版 1,000 槽与 10.5 GiB 补集下的 16K 至 512K K8V4 对照数据与原始 JSONL。

[跨块续驻](cross-chunk-kv-residency/README.md)收录 64K、256K、512K 的 INT8 KV 搬运载荷、逐请求记录、CUDA 字节校验和可复现实验脚本。

[新版 512K 配置与完整 A/B](optimization-512k/README.md)包含综合速度、融合专家内核、交错复测、草稿窗口、资源分配及框架对照。以下为第一版配置的历史实测。

三个 256K 对照档使用 Qwen4-35B-A3B UD-IQ2_XXS、INT8 KV、单请求、关闭思考和温度 0。每档跑一轮短聊、4K/16K/32K 新文本和六轮工具对话。逐请求数据和引擎输出收录在下列目录。

- [无草稿](bench-no-drafter/)、[DFlash2](bench-dflash2/)、[DFlash2 + lookup](bench-dflash2-lookup/)
- [MTP 独立运行记录](mtp-observation.json)和[引擎日志](engine-logs/mtp-exploratory.log)
- [32K 至 512K INT8 数据](context-sweep/int8-512-profile.jsonl)、[512K 首轮与续聊](context-sweep/int8-512-near-limit.jsonl)、[1M Q4 KV 首轮与续聊](context-sweep/q4kv-1m-near-limit.jsonl)
- [`kv-grow` 测试请求](context-sweep/q4kv-1m-grow-512.jsonl)和[显存分配日志](engine-logs/context-sweep/engine-1m-q4-grow.log)
- [引擎日志](engine-logs/)包含 INT8、K8V4 和 Q4 KV 的启动与试跑记录。日志路径统一写为 `$QWEN4_ROOT`。

长文测试生成固定随机种子的记录集，使用 Qwen4 tokenizer 控制实际输入长度。每档请求输出 256 token，并检查开头是否返回中段的验证短语。`cached` 是复用的前缀 token，`ttft_s` 是客户端收到首个正文 token 的时间，`prefill_tps` 和 `decode_tps` 来自引擎。各档连续运行时会复用公共前缀。512K 与 1M 的续聊请求在同一提示末尾追加一句。

启动相应 profile 并在另一个终端沿用 `STRATA_ROOT`、`MODEL_ROOT` 和 `STRATA_API_KEY` 后，运行对应测试。

```bash
SWEEP_HEADROOM=768 python scripts/context-sweep.py int8-512-profile \
  32768 65536 131072 262144 524288
SWEEP_MIN=524288 SWEEP_FOLLOWUP=1 python scripts/context-sweep.py int8-512-near-limit \
  32768 65536 131072 262144 524288
SWEEP_FOLLOWUP=1 python scripts/context-sweep.py q4kv-1m-near-limit 1048576
```

第一条保留 512K 边界探针，与原始数据采用相同预留设置。第二条预留 1,664 token，完成 512K 首轮和续聊。第三条使用 `profiles/run-q4kv-1m.json`，完成约 1.047M token 的首轮与续聊。
