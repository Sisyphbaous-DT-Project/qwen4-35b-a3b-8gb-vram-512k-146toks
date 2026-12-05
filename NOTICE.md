# 来源与许可

本仓库的配置、文档、测试脚本和本地适配补丁使用 MIT License，Strata 上游代码保留其 MIT 授权声明。 [仓库许可](LICENSE) · [Strata 授权](patches/STRATA-LICENSE)

- Qwen4 架构基线为 `saatvik-viniak/Strata` 提交 `18d4670a1a0bd08a683dfff98c446feaa86dc739`。CUDA 几何与加载适配来自 Strata PR #7797 的 `e57ee194eebfdb82f2ef917ad446f3562b96de7b`，补丁已对齐这份基线。 [架构基线](https://github.com/saatvik-viniak/Strata/commit/18d4670a1a0bd08a683dfff98c446feaa86dc739) · [PR #7797](https://github.com/Niko1221/Strata/pull/7797)
- 512K 补丁整合 Strata PR #7949 的读入取层对齐、#7810 的草稿因果遮罩以及同 CUDA 流的缓存重建，加入针对 Qwen4 三组专家格式的融合读入和数值测试。 [PR #7949](https://github.com/Niko1221/Strata/pull/7949) · [PR #7810](https://github.com/Niko1221/Strata/pull/7810) · [完整补丁](patches/qwen4-512k-optimization.patch)
- Qwen4 主模型和 Unsloth GGUF 标注 Apache-2.0。下载脚本从各自的原仓库获取主权重、Engram、RadixArk DFlash2 checkpoint 和 MTP 权重。准备脚本在本地生成草稿包，制品清单记录完整文件指纹。 [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [模型制品清单](model-artifacts.json)
