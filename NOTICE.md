# 来源与许可

本仓库的配置、文档、测试脚本和本地适配补丁使用 MIT License，Strata 上游代码保留其 MIT 授权声明。 [仓库许可](LICENSE) · [Strata 授权](patches/STRATA-LICENSE)

- Qwen4 架构基线为 `saatvik-viniak/Strata` 提交 `18d4670a1a0bd08a683dfff98c446feaa86dc739`。CUDA 几何与加载适配来自 Strata PR #7797 的 `e57ee194eebfdb82f2ef917ad446f3562b96de7b`，补丁已对齐这份基线。 [架构基线](https://github.com/saatvik-viniak/Strata/commit/18d4670a1a0bd08a683dfff98c446feaa86dc739) · [PR #7797](https://github.com/Niko1221/Strata/pull/7797)
- 512K 补丁整合 Strata PR #7949 的读入取层对齐、#7810 的草稿因果遮罩以及同 CUDA 流的缓存重建，加入针对 Qwen4 三组专家格式的融合读入和数值测试。 [PR #7949](https://github.com/Niko1221/Strata/pull/7949) · [PR #7810](https://github.com/Niko1221/Strata/pull/7810) · [完整补丁](patches/qwen4-512k-optimization.patch)
- Q4 增量补丁实现同层连续子块复用 INT8 KV 暂存、路由表的普通内存分配、选页预填充、IQ4_XS / Q4_K 融合专家和 CPU Q4_K 下投影。它沿用 512K 补丁的分层预填充以及 Strata 的专家缓存和自适应换入。 [Q4 增量补丁](patches/qwen4-iq4-512k.patch) · [Q4 实验](results/q4-512k/README.md)
- Qwen4 主模型和 Unsloth GGUF 标注 Apache-2.0。下载脚本从各自的原仓库获取主权重、Engram、RadixArk DFlash2 checkpoint 和 MTP 权重。准备脚本在本地生成草稿包，制品清单记录完整文件指纹。 [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [模型制品清单](model-artifacts.json)
- 双 Q4 配方包含 Unsloth UD-IQ4_XS 审查版和 SC117 UD-IQ4_XS abliterated 版；两个模型来源均标注 Apache-2.0。SC117 视觉投影器与文件指纹写入 [模型制品清单](model-artifacts.json)。[SC117 模型来源](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF)
- 跨块续驻实现、逐请求记录、传输载荷统计和 CUDA 字节校验见 [实验复现包](results/cross-chunk-kv-residency/README.md)。

- 专家准备线程的 Linux 专用绑核实现见 [绑核补丁](patches/qwen4-stager-cpus.patch)，配置、测试数据和复现步骤见 [四核备料](results/daily-cpu-affinity/README.md)。
