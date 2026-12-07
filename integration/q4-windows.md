# Windows 本机直连

先按 [Q4 复现步骤](../results/q4-512k/README.md#复现日用档)准备引擎、Python 环境和权重。Windows 端使用 Python 3.11 或更新版本。CMD 中把发行版名和两个 WSL 路径换成实际值。

```cmd
set "STRATA_API_KEY=<本机自选的随机密钥>"
call scripts\qwen4-start.cmd archlinux /home/your-user/Strata-Qwen4 /home/your-user/qwen4-models
```

启动器在后台加载普通审查版，等待 `/v1/models` 通过认证后报告就绪。重复运行会复用服务。Windows 客户端的 Base URL 为 `http://127.0.0.1:18786/v1`，普通 Q4 模型 ID 为 `Qwen4-35B-A3B-UD-IQ4_XS-DFlash2-512K`。客户端使用上面设置的密钥。CUDA 的默认位置是 `/usr/local/cuda-13.2`，自定义路径可作为第四个参数传入。

先停止当前模型服务，再用 `--variant sc117` 启动 SC117 无审查版：

```cmd
call scripts\qwen4-start.cmd archlinux /home/your-user/Strata-Qwen4 /home/your-user/qwen4-models --variant sc117
```

它加载 `profiles/run-q4-sc117-512k-vision.json`，模型 ID 为 `Qwen4-35B-A3B-SC117-UD-IQ4_XS-DFlash2-512K-Vision`。两个 Q4 profile 都启用 CPU 图片读取器。

在同一个 CMD 中监控实时速度和每条请求的首字耗时、预填充速度、解码速度、缓存命中和草稿通过数。

```cmd
python -X utf8 scripts\qwen4-monitor.py
```

监控也支持从 Kimi Code 的 `local-qwen4` provider 读取连接信息。加 `--once` 可输出当前数据后退出。
