# Qwen4-35B-A3B + Strata：RTX 4070 Laptop 实测配置

这套配置在 **RTX 4070 Laptop 8 GiB、Ryzen 7 7745HX、32 GiB RAM、NVMe、Windows 11 + WSL2 Arch** 上跑通了 Qwen4-35B-A3B。仓库收录运行配置、CUDA 适配补丁、复现脚本和完整测试数据。

## 日用配置

**推荐 512K 总上下文、INT8 KV、UD-IQ2_XXS、DFlash2 Q4_0 草稿和 Strata prompt lookup。** 总上下文包含输入和输出。

读入速度按当轮实际读取的 token 计算。生成速度按开始输出后的 token 计算。下表是单请求实测，每档输出 256 token。

| 实际输入 | KV | 读入速度 | 生成速度 | 用途 |
|---:|---|---:|---:|---|
| 32.7K | INT8 | 1,030 token/s | 62.0 token/s | 常规文档 |
| 65.1K | INT8 | 1,277 token/s | 54.6 token/s | 中长会话 |
| 131.1K | INT8 | 1,141 token/s | 58.3 token/s | 长会话 |
| 262.1K | INT8 | 974 token/s | 48.9 token/s | 256K 文档 |
| 523.1K | INT8 | 877 token/s | 37.5 token/s | 512K 日用档，续聊 41.3 token/s |
| 1,047K | Q4_0 | 435 token/s | 10.2 token/s | 1M 实验档，续聊 11.5 token/s |

每档都正确找回了输入中段的验证短语。512K 第一轮在复用 16,384 token 前缀后约 578 秒出首字，追加一轮复用 507,904 token，约 25.7 秒出首字。1M 从头读入约 2,406 秒出首字，追加一轮复用 1,032,192 token，约 52.3 秒出首字。

**1M + Q4_0 KV 是实验档。** 这一轮中段检索通过，生成约 10 token/s。Q4 KV 压缩可能影响长文检索、相似条目辨别和多步推理。主权重仍使用 UD-IQ2_XXS。

## 加速方式实测

下表是在同一台机器、Strata 0.1.73、单请求、同一天各跑一轮的结果。工具会话包含 6 个连续轮次；lookup 在反复出现的工具代码上下文里容易复用相同 token。

| 模式 | 短聊生成中位数 | 工具会话生成中位数 | 全新 32K 文档读取 |
|---|---:|---:|---:|
| MTP | 独立 128 token 问题：4.0 token/s | — | 草稿侧车占 1.91 GiB 显存 |
| 无草稿、无 lookup | 46.0 token/s | 57.0 token/s | 1,826 token/s |
| DFlash2 单开 | 48.3 token/s | 61.0 token/s | 2,058 token/s |
| **DFlash2 + lookup（日用）** | **60.1 token/s** | **70.4 token/s** | **1,846 token/s** |

DFlash2 + lookup 在这次工具会话中从 61.0 提到 70.4 token/s。单独的海陆风问答中，DFlash2 单开输出 128 token，测得 79.2 token/s。组合档输出 119 token，测得 55.1 token/s。

## 512K、1M 与 `kv-grow`

512K 和 1M 的成功结果均采用 KV streaming，将一部分 KV 常驻显存，其余放在系统内存。另一次 `--kv-grow` 实验在 1M 上限下启动时映射了约 0.12 GiB KV。完整分配日志和 512K 请求结果收录在 [results](results/)。

## 本机 KV/会话缓存

512K INT8 日用档在每个 QSA 层保留 32,768 个显存 KV 槽，其余 KV 由锁页内存承担。Strata 按可用内存分配旧会话缓存，最多保留 4 份。256K 日用档的一次运行分配了 2.5 GiB 旧会话缓存，48.4K 输入复用了 44.8K token。

## 准备模型

构建下文的 Strata 后，在 Python 3.11 及以上的虚拟环境安装 Strata 运行依赖、Hugging Face CLI 和 GGUF 工具。模型清单记录下载来源、大小与 SHA-256。 [model-artifacts.json](model-artifacts.json)

```bash
export STRATA_ROOT="$HOME/Strata" MODEL_ROOT="$HOME/qwen4-models"
python -m pip install -r "$STRATA_ROOT/terminal/requirements.txt" huggingface_hub gguf
bash scripts/download-models.sh
bash scripts/prepare-models.sh
```

准备目录包含：

```text
$MODEL_ROOT/
├── trunk40.gguf
├── engram-iq4-nl.gguf
├── expert-profile.bin
├── pack-trunk40/
│   └── tokenizer/
└── dflash2-q4.pack
```

`prepare-models.sh` 调用 Strata 的 Qwen4 splitter、IQ packer、expert profile 生成器和 DFlash2 Q4_0 packer。权重文件在本地生成、校验并保存。

## Strata 源码与 CUDA 构建

使用 Strata engine 0.1.73、CUDA 13.2 和 sm_89 构建。源代码和适配补丁固定到以下提交。

- Qwen4 架构基线：[`18d4670a1a0bd08a683dfff98c446feaa86dc739`](https://github.com/saatvik-viniak/Strata/commit/18d4670a1a0bd08a683dfff98c446feaa86dc739)
- Qwen4 DFlash2 CUDA 核：[`e57ee194eebfdb82f2ef917ad446f3562b96de7b`](https://github.com/li-yifei/Strata/commit/e57ee194eebfdb82f2ef917ad446f3562b96de7b)

```bash
export CONFIG_REPO="$PWD"
git clone https://github.com/saatvik-viniak/Strata.git "$HOME/Strata"
cd "$HOME/Strata"
git checkout --detach 18d4670a1a0bd08a683dfff98c446feaa86dc739
patch -p1 < "$CONFIG_REPO/patches/strata-qwen4-dflash2-pr-7797.patch"
patch -p1 < "$CONFIG_REPO/patches/qwen4-iq2-down-support.patch"
patch -p1 < "$CONFIG_REPO/patches/qwen4-dflash2-config.patch"
```

在 Arch WSL 中安装 CMake、Ninja、GCC 和 CUDA 13.2 toolkit。以下是本次 GCC 16 构建命令：

```bash
export CUDA_ROOT="${CUDA_ROOT:-/usr/local/cuda-13.2}"
cmake -S engine -B build-q4lite -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" \
  -DCUDAToolkit_ROOT="$CUDA_ROOT" \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
  -DCMAKE_CUDA_STANDARD=20 \
  '-DCMAKE_CUDA_FLAGS=--allow-unsupported-compiler -std=c++20 -D_GLIBCXX_CLANG -D_GLIBCXX_DO_NOT_USE_BUILTIN_TRAITS' \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_BUILD_TESTS=ON \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_BUILD_INKLING=OFF \
  -DSTRATA_BUILD_INKLING2=OFF \
  -DSTRATA_BUILD_LING32=OFF \
  -DSTRATA_BUILD_HY4_FLASH=OFF \
  -DSTRATA_BUILD_HY4=OFF
cmake --build build-q4lite --target strata native_expert_parity --parallel 8
LD_LIBRARY_PATH="$CUDA_ROOT/targets/x86_64-linux/lib:$CUDA_ROOT/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  ctest --test-dir build-q4lite -R native_expert_parity_qwen4_iq2_down --output-on-failure
cd "$CONFIG_REPO"
```

## 启动本机 API

`serve.sh` 使用 `STRATA_ROOT` 和 `MODEL_ROOT` 渲染启动配置。默认启动 512K 日用档。

```bash
export STRATA_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(36))')"
bash scripts/serve.sh
```

API 监听 `127.0.0.1:18080`，兼容 OpenAI Chat Completions。NewAPI 接入使用独立的模型服务密钥与回环 SSH 隧道。 [渠道模板](integration/newapi-test-channel.json) · [注册表条目](integration/test-registry-model.json)

```bash
ssh -N -R 127.0.0.1:3147:127.0.0.1:18080 <server-alias>
```

在 NewAPI 渠道中填入相同的 `STRATA_API_KEY`，Base URL 设为 `http://127.0.0.1:3147`。

## 完整测试数据

`results/` 收录三组 benchmark 的原始 JSON、逐档长上下文结果、MTP 记录和脱敏引擎日志。长文测试用固定随机种子生成合成文本，在中段插入验证短语。 [测试方法与数据](results/README.md)

## 仓库内容

- `profiles/`：256K、512K 日用、纯 DFlash2、无草稿、MTP、1M Q4 KV 与 1M Q4 `kv-grow` 配置。
- `patches/`：Qwen4 DFlash2 核、IQ2 down GPU 支持、Qwen4 显式草稿配置路由。
- `scripts/`：权重下载、模型准备、profile 渲染、服务启动及长上下文检索。
- `results/`：所有有效测速与上下文测试数据。
- `model-artifacts.json`：上游权重仓库、文件大小、SHA-256 与本地生成 DFlash2 pack 的指纹。
