# 四核备料：主线程发活，准备线程备料

在 WSL2 的日用档里，负责提交 GPU 任务的主线程和 32 个专家权重准备线程原先都在 CPU 0。给准备线程另外四个物理核后，主线程能及时把活送给 GPU。这个设置只移动准备线程，保留专家计算池、线程数量、读取批量和模型参数。

| SC117 日用档，64K 输入 / 1,024 输出 | 原样 | 四核备料 | 变化 |
|---|---:|---:|---:|
| 首字等待 | 46.89 秒 | 37.93 秒 | 缩短 19.1% |
| 预填充 | 1,369 token/s | 1,693 token/s | 提升 23.6% |
| 生成 | 44.2 token/s | 50.0 token/s | 提升 13.1% |
| 整条请求 | 70.05 秒 | 58.39 秒 | 缩短 16.6% |

机器：Ryzen 7 7745HX、RTX 4070 Laptop 8 GiB、32 GiB RAM、WSL2。两种配置各跑两轮，表中是各组中位数；四轮提示相同、均从头预填充、都跑满 1,024 token。原档和四核版分批测试，PCIe 启动探针为 13.3–13.4 GB/s。两边均启用 DFlash2 和跨块续驻。

### 怎么选的

32 个准备线程分别用 1、2、4、7 个物理核，64K 预填充中位数为 39.57、38.13、37.87、39.89 秒；4 核在这台机器上最快。计算池任务切分和准备批量继续用默认值，主线程留在 CPU 0。原始数据包括 [16K/64K 初次分核](daily-sc117-16k-64k-cpu-affinity.json)、[1,024 token 生成对照](daily-sc117-64k-decode-1024.json) 以及 [核数、批量和主线程位置](daily-sc117-cpu-tuning.json)。

### 启用与复现

先按 [Q4 构建步骤](../q4-512k/README.md#复现日用档) 构建引擎。`scripts/build-q4.sh` 会应用 [专家准备绑核补丁](../../patches/qwen4-stager-cpus.patch)。两套 Q4 日用档使用 `STRATA_STAGER_CPUS=3,7,9,13`，对应这台机器四个不同物理核的 SMT 兄弟线程。换机器时用 `lscpu -e=CPU,CORE,SOCKET` 查看拓扑，选出与主线程分开、且未分给计算池的逻辑 CPU；清空该环境变量即可恢复原样。引擎在 Linux 启动时检查 CPU 列表，列表不可用时沿用原有分配并在日志说明。

```bash
python scripts/benchmark-daily-affinity.py \
  --config profiles/run-q4-sc117-512k-vision.json \
  --sizes 16384 32768 65536 131072 262144 524288 \
  --output /tmp/q4-affinity/ablation.jsonl
```

脚本为两个模式分别启动引擎，用相同合成语料、贪心生成和 1,024 token 输出预算；每个档位记录实际输入和输出数、首字耗时、预填充和生成耗时、检索是否命中、PCIe 探针与起止 GPU 状态。每个子组可用 `--arms` 指定执行顺序，例如短档 `--arms B-short A-short`、长档 `--arms A-long B-long`。A 组沿用引擎默认绑核，B 组启用配置中的备料核列表。
