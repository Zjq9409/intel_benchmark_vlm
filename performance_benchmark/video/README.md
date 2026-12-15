# 视频推理性能测试

本目录提供两类测试入口：

- `run_blog_benchmark.sh`：主基准入口，支持单配置测试和完整 GPU/CPU 矩阵；负责启动/停止 vLLM 服务并汇总性能数据。
- `run_video_bench_serve.sh`：对已运行的 OpenAI 兼容视频服务执行一次 `vllm bench serve` 压测。

性能矩阵视频位于 `videos_captioning/`，容器内路径为 `/llm/performance_benchmark/video/videos_captioning/`。仓库根目录挂载为 `/llm`。

## 初始化容器

可指定容器名和权重目录：

```bash
bash performance_benchmark/video/setup_container.sh vllm-video-nv /DISK0
```

```bash
bash performance_benchmark/video/setup_container.sh vllm-video-xpu /DISK0
```


## benchmark_config.sh 文件介绍

模型、权重路径、`TP_SIZE`、量化及并发等默认值集中在 `benchmark_config.sh`。修改该文件即可切换模型；环境变量的优先级高于配置文件。也可通过 `BENCHMARK_CONFIG` 指向另一份可信的 shell 配置文件。

模型与运行参数集中在 `benchmark_config.sh`。默认模型为 `Qwen3.5-9B`、`TP_SIZE=1`，默认源路径为 `/DISK0/$MODEL_NAME`，容器内模型路径为 `/llm/models/$MODEL_NAME`。

## 配置模型和 TP

`TP_SIZE` 是每个 vLLM 副本使用的 GPU 数；`replicas` 是副本数，总 GPU 数为 `replicas × TP_SIZE`。`GPU_LIST` 按顺序每 `TP_SIZE` 张卡分成一组，例如 TP=2、两个副本、`GPU_LIST=0,1,2,3` 会分别使用 `0,1` 和 `2,3`。单配置运行时 `GPU_LIST` 的长度必须与总 GPU 数一致，且不能重复。

矩阵模式中的 1/2/4/8 表示**总 GPU 数**，只运行能被 `TP_SIZE` 整除的档位；例如 TP=2 会运行 2/4/8 卡，分别对应 1/2/4 个副本。矩阵模式不接受固定 `GPU_LIST`，单配置模式可以指定。汇总结果记录模型名、TP 大小、总 GPU 数和副本数。

例如 8 张 GPU、`TP_SIZE=2` 时，矩阵各档位的副本和 GPU 分配如下（档位依次运行，不是把三档同时启动）：

| 档位总 GPU 数 | 并行副本数 | 各副本使用的 GPU |
|---:|---:|---|
| 2 | 1 | 副本 0：GPU `0,1` |
| 4 | 2 | 副本 0：GPU `0,1`；副本 1：GPU `2,3` |
| 8 | 4 | 副本 0：GPU `0,1`；副本 1：GPU `2,3`；副本 2：GPU `4,5`；副本 3：GPU `6,7` |

### 视频矩阵说明

| 编码 | 目标码率 | 文件覆盖 |
|---|---:|---|
| H.264 | 约 4 Mb/s | 720p、1080p、1440p；每种 10s / 30s / 60s |
| H.265 | 约 4 Mb/s | 720p、1080p、1440p；每种 10s / 30s / 60s |

H.264 和 H.265 现在都以约 4 Mb/s 为目标码率，实际码率会随内容和编码器略有偏差。1440p 视频由 1080p 源放大生成，只适合测处理负载，不代表原生 2K 画质。素材是性能测试视频，不用于评估驾驶标签准确率。

## 完整 GPU 矩阵

正式运行前可先预览计划：

```bash
cd performance_benchmark/video
MODEL_NAME=Qwen3.8-27B TP_SIZE=2 DRY_RUN=1 bash run_blog_benchmark.sh --matrix
```

每个启用的 GPU 配置会逐个运行以下负载：

- 编码：H.264、H.265
- 分辨率：720p、1080p、1440p（2K）
- 时长：默认 30 秒；用 `DURATIONS` 可选 10 秒、60 秒（见下文）
- 解码后端：OpenCV、PyNvVideoCodec
- 默认每副本并发 32（不测并发 1）、每副本 100 个请求、抽取 16 帧、输出 100 token
- 默认 FP8；每组视频单独运行，不把编码、分辨率或时长混在一起

每个 GPU 配置共 6 种视频条件 × 2 个后端。TP=2 且主机有 8 张 GPU 时是 3 个 GPU 档位（2/4/8 卡，即 1/2/4 个副本），共 18 条视频配置结果。




结束时脚本会输出 `End-to-end runtime`；结果在 `performance_benchmark/video/blog_repro/` 下。

### 单卡 Qwen3.5-9B 参数（RTX 4090 D）

```bash
VLLM_CONTAINER=vllm-video-nv \
DURATIONS="10 30 60" \
MODEL_NAME=Qwen3.5-9B \
MODEL_SRC=/DISK0/Qwen3.5-9B \
TP_SIZE=1 QUANT=fp8 \
GPU_MEM_UTIL=0.92 MAX_MODEL_LEN=16384 MAX_NUM_SEQS=120 \
API_SERVER_COUNT=2 HW_DECODERS=2 MM_IPC_GB=2 \
CONCURRENCY=32 NUM_PROMPTS=100 FRAMES=16 OUTPUT_LEN=100 USE_MPS=1 \
bash run_blog_benchmark.sh --matrix
```

| 参数 | 值 |
|---|---|
| `MODEL_NAME` | `Qwen3.5-9B` |
| `MODEL_SRC` | `/DISK0/Qwen3.5-9B` |
| `TP_SIZE` | `1` |
| `QUANT` | `fp8` |
| `GPU_MEM_UTIL` | `0.92` |
| `MAX_MODEL_LEN` | `16384` |
| `MAX_NUM_SEQS` | `120` |
| `API_SERVER_COUNT` | `2` |
| `HW_DECODERS` | `2` |
| `MM_IPC_GB` | `2` |
| `CONCURRENCY` | `32` |
| `NUM_PROMPTS` | `100` |
| `FRAMES` / `OUTPUT_LEN` | `16` / `100` | 抽取帧数 / 最大输出长度 |
| `USE_MPS` | `1` |

### Qwen3.8-27B 参数（2×/4×/8×RTX 4090 D，TP=2）

```bash
VLLM_CONTAINER=vllm-video-nv \
DURATIONS="10 30 60" \
MODEL_NAME=Qwen3.8-27B \
MODEL_HOST_DIR=/DISK0/Qwen3.8-27B \
TP_SIZE=2 QUANT=fp8 \
GPU_MEM_UTIL=0.92 MAX_MODEL_LEN=16384 MAX_NUM_SEQS=120 \
API_SERVER_COUNT=2 HW_DECODERS=1 MM_IPC_GB=1 \
CONCURRENCY=32 NUM_PROMPTS=64 FRAMES=16 OUTPUT_LEN=100 USE_MPS=1 \
bash performance_benchmark/video/run_blog_benchmark.sh --matrix
```

本配置是当前在 24 GB RTX 4090 D 上实际使用的 27B 参数。权重放在 `/DISK0/Qwen3.8-27B`，每个 TP=2 副本使用两张 GPU；矩阵运行 2、4、8 卡，分别对应 1、2、4 个副本。

| 参数 | 值 | 说明 |
|---|---|---|
| `MODEL_NAME` | `Qwen3.8-27B` | 实际运行模型 |
| `MODEL_SRC` / `MODEL_HOST_DIR` | `/DISK0/Qwen3.8-27B` | 宿主机源目录和容器挂载目录 |
| `TP_SIZE` | `2` |
| `QUANT` | `fp8` | FP8 权重和量化推理 |
| `GPU_MEM_UTIL` | `0.92` |
| `MAX_MODEL_LEN` | `16384` | 实际运行值 |
| `MAX_NUM_SEQS` | `120` | 实际运行值 |
| `API_SERVER_COUNT` | `2` | API server 与 renderer 数量 |
| `HW_DECODERS` | `1` | 仅 PyNvVideoCodec 使用；多个解码器会占用 KV cache 显存 |
| `MM_IPC_GB` | `1` | 仅 PyNvVideoCodec 使用 |
| `CONCURRENCY` | `32` | 不再测试并发 1 |
| `NUM_PROMPTS` | `64` | 每副本每档 64 个请求 |
| `FRAMES` / `OUTPUT_LEN` | `16` / `100` | 抽取帧数 / 最大输出长度 |
| `USE_MPS` | `1` | 启用 CUDA MPS |



使用 `HW_DECODERS=2` 时，PyNvVideoCodec 会额外预留约 5.1 GiB；Qwen3.8-27B 的 TP=2 启动中会使 KV cache 可用空间不足。实际使用 `HW_DECODERS=1` 后可启动并继续矩阵。

### Qwen3.6-35B-A3B 参数（2×/4×/8×RTX 4090 D，TP=2）

```bash
VLLM_CONTAINER=vllm-video-nv \
DURATIONS="10 30 60" \
MODEL_NAME=Qwen3.6-35B-A3B \
MODEL_HOST_DIR=/DISK0/Qwen3.6-35B-A3B \
TP_SIZE=2 \
API_SERVER_COUNT=1 HW_DECODERS=1 MM_IPC_GB=0.25 \
GPU_MEM_UTIL=0.94 MAX_NUM_SEQS=16 MAX_MODEL_LEN=8192 USE_MPS=1 \
CONCURRENCY=16 NUM_PROMPTS=32 \
bash run_blog_benchmark.sh --matrix
```

权重在 `/DISK0`，使用 `setup_container.sh vllm-video-disk0 /DISK0` 创建的容器（`/DISK0` 挂载为 `/llm/models`）。单卡权重约 16.9 GiB，24 GB 显存下 PyNvVideoCodec 的预留是主要限制：预留 = `API_SERVER_COUNT × (128 MiB × HW_DECODERS + CUDA context) + MM_IPC_GB`，必须小于 KV cache 可用显存。

| 参数 | 值 | 说明 |
|---|---|---|
| `VLLM_CONTAINER` | `vllm-video-disk0` | |
| `MODEL_NAME` | `Qwen3.6-35B-A3B` | |
| `MODEL_SRC` / `MODEL_HOST_DIR` | `/DISK0/Qwen3.6-35B-A3B` | |
| `TP_SIZE` | `2` | |
| `API_SERVER_COUNT` | `1` | 设为 2 时 PyNv 预留超过 KV cache，启动失败 |
| `HW_DECODERS` | `1` | 仅 PyNv 使用 |
| `MM_IPC_GB` | `0.25` | 仅 PyNv 使用；OpenCV 可设为 `0` |
| `GPU_MEM_UTIL` | `0.94` | 0.97 时 CUDA graph 捕获 OOM |
| `MAX_NUM_SEQS` | `16` | 受 Mamba cache 块数限制，0.97 时上限为 24 |
| `MAX_MODEL_LEN` | `8192` | |
| `USE_MPS` | `0` | |


## RTX 5090（32 GB）参数建议

以下是在 5090 上的起点参数，**均未实测**，Qwen3.5-9B 沿用 4090 D 已验证值。5090 比 4090 D 多约 8 GB，PyNv 预留更容易放下，所以先尽量不降配，启动失败再按下表降级。要和 4090 D 结果对比时，两边参数最好一致，不一致要在结果里注明。

| 模型 | `TP_SIZE` | `API_SERVER_COUNT` | `HW_DECODERS` | `MM_IPC_GB` | `GPU_MEM_UTIL` | `MAX_MODEL_LEN` | `MAX_NUM_SEQS` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-9B | 1 | 2 | 2 | 2 | 0.92 | 16384 | 120 |
| Qwen3.8-27B | 2 | 2 | 2 | 2 | 0.92 | 16384 | 120 |
| Qwen3.6-35B-A3B | 2 | 2 | 2 | 2 | 0.92 | 8192 | 32 |

27B 在 4090 D 上因 `HW_DECODERS=2` 超限而降到 `1`，5090 可先试回 `2`。

启动失败时按下面顺序降级（每次只改一项，PyNv 与 OpenCV 保持同一组参数）：

1. `API_SERVER_COUNT` 降到 `1`。
2. `MM_IPC_GB` 降到 `1`，再降到 `0.25`。
3. `HW_DECODERS` 降到 `1`。
4. 降低 `MAX_MODEL_LEN` 或 `MAX_NUM_SEQS`。
5. `GPU_MEM_UTIL` 不要调到 `0.97`（35B 在 4090 D 上会在 CUDA graph 捕获时 OOM），最多试 `0.94`。

脚本在单配置启动失败时会读取 `startup.log` 并打印建议的下一项参数，不会自动修改参数。验证可启动后，把组合补进上文"已验证可启动的组合"表。


5090（32 GB）上运行 Qwen3.6-35B-A3B 的命令（未实测；权重需先放到 `/home/sdf/weights/Qwen3.6-35B-A3B`）：

```bash
VLLM_CONTAINER=vllm-video-5090 \
DURATIONS="10 30 60" \
MODEL_NAME=Qwen3.6-35B-A3B \
MODEL_SRC=/home/sdf/weights/Qwen3.6-35B-A3B \
TP_SIZE=2 API_SERVER_COUNT=2 HW_DECODERS=2 MM_IPC_GB=2 \
GPU_MEM_UTIL=0.92 MAX_NUM_SEQS=32 MAX_MODEL_LEN=8192 USE_MPS=1 \
bash run_blog_benchmark.sh --matrix
```

## Intel B70（32 GB，仅 OpenCV）

B70 没有 PyNvVideoCodec，只能跑 OpenCV。显存同为 32 GB，参数与上文 5090 的 OpenCV 运行一致，容器用 `vllm-video-xpu`（创建方式见"初始化容器"）。**未实测**。

```bash
VLLM_CONTAINER=vllm-video-xpu \
BACKEND=opencv \
DURATIONS="10 30 60" \
MODEL_NAME=Qwen3.6-35B-A3B \
MODEL_SRC=/home/sdf/weights/Qwen3.6-35B-A3B \
TP_SIZE=2 \
GPU_MEM_UTIL=0.92 MAX_NUM_SEQS=32 MAX_MODEL_LEN=8192 \
bash run_blog_benchmark.sh --matrix
```

- `API_SERVER_COUNT`、`HW_DECODERS`、`MM_IPC_GB` 只影响 PyNv，OpenCV 下无需设置，上文 OOM 章节不适用。
- 结果只有 OpenCV 一行，没有 PyNv 对照，关注 `host_cpu_util_pct`；可与其他机器的 OpenCV 结果横向比较，Excel 里的"PyNv÷OpenCV比值"表对 B70 为空。
- 没有 `nvidia-smi` 时脚本按 XPU 处理：不启用 MPS，用 `ZE_AFFINITY_MASK` 选卡，跳过显存和 NVDEC 采样。GPU 数量取自 `xpu-smi discovery`，可用 `GPU_TOTAL=8` 覆盖；结果目录里的型号标签默认 `XPU`，可用 `GPU_MODEL_TAG=B70` 指定。

### 矩阵结果和监控

默认结果目录：

```text
performance_benchmark/video/blog_repro/<时间戳>_<模型>_tp<TP>_<GPU型号>/
├── summary.json
├── host_all_<模型>_1gpu_tp<TP>/
│   ├── h264_720p_30s/
│   └── ...
└── host_all_<模型>_8gpu_tp<TP>/
    └── ...
```

目录名格式为 `<时间戳>_<模型>_tp<TP>_<GPU型号>`，例如 `20261127_065324_Qwen3.8-27B_tp2_4090D`。根目录的 `summary.json` 是完整汇总，包含 CPU/GPU 配置、视频编码/分辨率/时长及后端性能指标。各测试子目录保留 `benchmark.log`、`startup.log`、`utilization.csv`，便于排障。

- OpenCV 主要查看 `host_cpu_util_pct`：测试期间的**整台主机** CPU 利用率。
- PyNvVideoCodec 主要查看 `nvdec_mean_util_pct` / `nvdec_max_util_pct`：NVDEC 解码器利用率。

CPU 利用率通过主机 `/proc/stat` 采样，不是容器独占统计。CPU 利用率与 NVDEC 利用率属于不同硬件单元，不应直接比较数值大小。

### 导出结果到 Excel

`export_excel.py` 把一个或多个结果目录的 `summary.json` 汇总成一个 Excel 文件，方便整理数据和制作 PPT。需要 `openpyxl`（`pip install openpyxl`）。

```bash
cd performance_benchmark/video
python3 export_excel.py 输出.xlsx 标签=结果目录 [标签=结果目录 ...]

# 例 1：只导出一个结果目录
python3 export_excel.py my_result.xlsx 4090D=blog_repro/20261207_091102_Qwen3.5-9B_tp1_4090D

# 例 2：4090D 的 10 / 30 / 60 s 与 5090 的 30 s 汇总到一个表
python3 export_excel.py benchmark_raw_data.xlsx \
  4090D=blog_repro/20261207_091102_Qwen3.5-9B_tp1_4090D \
  4090D=blog_repro/20261209_021544_Qwen3.5-9B_tp1_4090D \
  4090D=blog_repro/20261209_031536_Qwen3.5-9B_tp1_4090D \
  5090=blog_repro/20261208_094704_Qwen3.5-9B_tp1_5090
```

输出文件默认写在当前目录，要放到别处就写完整路径。运行成功会打印行数，例 2 为 `benchmark_raw_data.xlsx: 192 rows, 96 ratio rows`（原始数据 192 行，PyNv÷OpenCV 比值 96 行）；不带参数或参数缺少 `=` 时会显示用法。


- `标签` 写在“机器”列，标签相同的目录归为同一台机器（例如同一机器上不同视频时长的多次运行），不同机器用不同底色区分。
- 生成三个工作表：**原始数据**（每行 = 机器 × 视频时长 × GPU 数 × 编码 × 分辨率 × 解码后端）、**PyNv÷OpenCV比值**（同一条件下的吞吐、TTFT、CPU 忙核数比值）、**说明**（数据来源、启动参数取值和口径）。
- 原始数据包含吞吐、TTFT、输入/输出 token、抽取帧数、输出长度上限、最大模型长度、`API_SERVER_COUNT`、`HW_DECODERS`、`MM_IPC_GB`、主机 CPU 和 NVDEC 利用率等列。`HW_DECODERS` 和 `MM_IPC_GB` 只对 PyNvVideoCodec 有意义，OpenCV 行标注“不适用”。
- 启动参数和帧数、输出长度从各 GPU 档位子目录的 `startup.log` 与 `run_info.json` 读取；其他机器的结果需要把整个结果目录（不只是 `summary.json`）复制到本机，缺少这两个文件时对应列留空，脚本结尾会提示。
- TP=1 时副本数等于 GPU 数，不单独输出“副本数”列；TP>1 时会自动加上该列。

## PyNvVideoCodec 启动 OOM：参数与调节

PyNvVideoCodec 在每个副本启动时会先从 GPU 显存中预留解码资源，剩余显存才用于 KV cache；OpenCV 不预留，所以同一组参数可能 OpenCV 能启动、PyNv 却失败。显存紧张（24 GB 卡、27B/35B 模型、TP=2）时必须调小下列参数，对比 OpenCV 与 PyNv 时两边使用同一组参数。

### 会导致 PyNv 启动失败的参数

| 参数 | 影响 | 调节方向 |
|---|---|---|
| `API_SERVER_COUNT` | 每个 API server 都有独立的 CUDA context 和解码器缓存，每多一个约多占 2 GiB（按已观测的 4.1 GiB 解码缓存、2 个 API server 推算） | **首选调小**，24 GB 卡上 27B/35B 用 `1` 或 `2` |
| `MM_IPC_GB` | 原始帧缓冲预留，按 1:1 占用显存 | 调小，例如 `2` → `1` 或 `0.25`（35B 实测 `0.25` 可启动；过小可能限制并发，需自行验证） |
| `HW_DECODERS` | 每个 API server 的解码器数，每个约 128 MiB | 调为 `1`；单项收益较小，但 27B TP=2 在 `2` 时会超限 |
| `GPU_MEM_UTIL` | 总显存预算，KV cache 空间随之增减 | 适当调大（如 `0.92` → `0.94`）；过大（如 `0.97`）会在 CUDA graph 捕获阶段 OOM |
| `MAX_MODEL_LEN` | 单请求所需的最小 KV cache | 调小（如 `16384` → `8192`） |
| `MAX_NUM_SEQS` | 并发序列数；Mamba 等混合模型受 cache 块数限制 | 调小（35B 在 `0.97` 时上限为 24，`0.94` 时用 `16`） |

预留总量约为 `API_SERVER_COUNT × (128 MiB × HW_DECODERS + CUDA context) + MM_IPC_GB`，必须小于 KV cache 可用显存；可用显存由 `GPU_MEM_UTIL`、模型权重、`TP_SIZE` 和 `QUANT` 决定。

### 常见报错与处理

报错在对应测试目录的 `startup.log` 中，可用 `grep -E "reserves|available KV cache|OutOfMemory" startup.log` 查找。

| 报错 | 原因 | 处理 |
|---|---|---|
| `frontend multimodal GPU decoding reserves 6.1 GiB (2.0 GiB raw-frame budget, 4.1 GiB decoder cache budget), but only 5.86 GiB is available for the KV cache` | PyNv 预留超过 KV cache 可用显存。`raw-frame budget` 对应 `MM_IPC_GB`，`decoder cache budget` 对应 `API_SERVER_COUNT` 与 `HW_DECODERS`。该例为 Qwen3.6-27B、TP=2、`API_SERVER_COUNT=2 HW_DECODERS=2 MM_IPC_GB=2 GPU_MEM_UTIL=0.96` | 降低 `API_SERVER_COUNT`、`MM_IPC_GB`、`HW_DECODERS`，或提高 `GPU_MEM_UTIL`，或改用 OpenCV |
| `... KV cache is needed, which is larger than the available KV cache memory (0.03 GiB)` | 扣除 PyNv 预留后几乎没有 KV cache，例如 Qwen3.8-27B、TP=2、`GPU_MEM_UTIL=0.92`、`HW_DECODERS=2` | 同上，并可降低 `MAX_MODEL_LEN` |
| CUDA graph 捕获阶段 OOM | `GPU_MEM_UTIL` 过高（35B 在 `0.97` 出现） | 调低 `GPU_MEM_UTIL`（如 `0.94`） |
| `Engine core initialization failed` | 通用启动失败，根因在其前面的日志 | 向上查看 `startup.log` 中第一个 `ERROR` |

### 调节顺序建议

1. 先把 `API_SERVER_COUNT` 降到 `1`（收益最大，但前端并发能力会下降）。
2. 再把 `MM_IPC_GB` 降到 `1` 或 `0.25`。
3. 再把 `HW_DECODERS` 降到 `1`。
4. 仍不够时降低 `MAX_MODEL_LEN` / `MAX_NUM_SEQS`，或小幅提高 `GPU_MEM_UTIL`（不要超过 `0.96`，并留意 CUDA graph 捕获）。
5. 仍不够就换显存更大的 GPU、增大 `TP_SIZE`，或使用 OpenCV。

已验证可启动的组合（24 GB RTX 4090 D，PyNv 与 OpenCV 共用）：

| 模型 | `TP_SIZE` | `API_SERVER_COUNT` | `HW_DECODERS` | `MM_IPC_GB` | `GPU_MEM_UTIL` |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-9B | 1 | 2 | 2 | 2 | 0.92 |
| Qwen3.8-27B | 2 | 2 | 1 | 1 | 0.92 |
| Qwen3.6-35B-A3B | 2 | 1 | 1 | 0.25 | 0.94 |

### 选择视频时长

`DURATIONS` 控制测试使用的视频时长，可选 `10`、`30`、`60`，默认只跑 `30`；多个值用空格或逗号分隔。视频文件为 `videos_captioning/bears_<分辨率>_<编码>_<时长>s_4M.mp4`，三种时长都已准备好。同时指定多个时长时，每个后端的 vLLM 只启动一次，比分开跑省时间。

```bash
# 仅 10 秒视频，完整矩阵
DURATIONS=10 bash performance_benchmark/video/run_blog_benchmark.sh --matrix

# 10 / 30 / 60 秒一起跑
DURATIONS="10 30 60" bash performance_benchmark/video/run_blog_benchmark.sh --matrix
```

与 30 秒结果对比时，其他参数必须保持一致。例如单卡 Qwen3.5-9B（参数见上文）跑 10 秒矩阵：

```bash
DURATIONS=10 \
MODEL_NAME=Qwen3.5-9B \
MODEL_SRC=/DISK0/Qwen3.5-9B \
TP_SIZE=1 QUANT=fp8 \
GPU_MEM_UTIL=0.92 MAX_MODEL_LEN=16384 MAX_NUM_SEQS=120 \
API_SERVER_COUNT=2 HW_DECODERS=2 MM_IPC_GB=2 \
CONCURRENCY=32 NUM_PROMPTS=100 FRAMES=16 OUTPUT_LEN=100 USE_MPS=1 \
bash performance_benchmark/video/run_blog_benchmark.sh --matrix
```

每次运行会生成独立的结果目录，不会覆盖其他时长的结果；`summary.json` 中的 `duration_seconds` 标明时长，测试子目录名也带时长，例如 `h265_1080p_10s/`。对比不同时长时分别打开各自目录的 `summary.json`，不要把不同时长的结果合并平均。


## 单配置测试

参数格式：

```text
run_blog_benchmark.sh [replicas] [cores|auto] [backend] [codec] [resolution]
```

示例：

```bash
# 2 GPU，容器当前全部 CPU，两个后端，H.265，720p
bash performance_benchmark/video/run_blog_benchmark.sh 2 auto both h265 720p

# 8 GPU，限制容器到逻辑 CPU 0-127，仅 OpenCV、H.264、全部分辨率
bash performance_benchmark/video/run_blog_benchmark.sh 8 128 opencv h264 all

# 指定非连续 CPU 集合并给结果加标签
CPUSET=0-15,26-41,104-119,130-145 CPU_PROFILE=custom \
  bash performance_benchmark/video/run_blog_benchmark.sh 1 auto both h265 1080p
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `replicas` | TP=1 时为 `8` | 模型副本数；每个副本占用 `TP_SIZE` 张 GPU，默认使用连续 GPU。 |
| `cores` | `auto` | `auto` 保留容器原 cpuset；正整数 `N` 使用逻辑 CPU `0..N-1`。 |
| `backend` | `both` | `opencv`、`pynvvideocodec` 或 `both`。 |
| `codec` | `both` | `h264`、`h265` 或 `both`。 |
| `resolution` | `all` | `720p`、`1080p`、`2k`/`1440p` 或 `all`。 |

常用环境变量：`DURATIONS`、`GPU_LIST`、`CPUSET`、`CPU_PROFILE`、`MATRIX_ROOT`、`MODEL_NAME`、`MODEL_SRC`、`CONCURRENCY`、`NUM_PROMPTS`、`FRAMES`、`OUTPUT_LEN`、`QUANT`、`MAX_MODEL_LEN`、`MAX_NUM_SEQS`、`GPU_MEM_UTIL`、`API_SERVER_COUNT`、`HW_DECODERS`、`MM_IPC_GB`、`USE_MPS`。

## 对已运行服务执行一次压测

`run_video_bench_serve.sh` 需要一个已启动、允许读取本地媒体的 OpenAI 兼容视频服务：

```bash
# 参数：模型名、端口、并发列表、每档请求数
bash performance_benchmark/video/run_video_bench_serve.sh "" 8012 "32" 64

# VIDEO_DIRS 可传一个或多个容器内的视频目录/视频文件路径
VIDEO_DIRS=/llm/performance_benchmark/video/videos_captioning \
  bash performance_benchmark/video/run_video_bench_serve.sh "" 8012 "32" 64
```

默认并发为 `32`，每档 64 个请求，输出长度 128 token。常用环境变量：`VIDEO_DIRS`、`PROMPT`、`OUTPUT_LEN`、`TOKENIZER`、`HOST`、`EXTRA_ARGS`、`RESULT_DIR`、`BENCH_LABEL`。脚本会生成 ShareGPT 视频数据集，调用官方 `vllm bench serve` 并保存基准 JSON 和日志。

## 注意事项

- PyNvVideoCodec/NVDEC 需要 NVIDIA GPU 和匹配的 NVIDIA 容器；H.265 还需要容器支持 HEVC 解码。
- 运行矩阵前确认权重路径、视频文件和 GPU 可用；矩阵入口会自动启动和停止每轮服务。
- 需要单独对比编码或分辨率时，选择对应的 `codec`/`resolution` 参数，避免把多个条件混在一组结果里。

## 可选：模拟 Gold 6530 CPU profile

默认只运行 `host_all`。设置 `RUN_GOLD6530=1` 后，矩阵会额外运行 `gold6530` profile，配置数和耗时约翻倍。

| Profile | 含义 |
|---|---|
| `host_all` | 使用容器当前 CPU 集合；通常是主机的全部逻辑 CPU。 |
| `gold6530` | 可选模拟双路 Gold 6530：每路选择 32 个物理核及 SMT 线程，共 64 核/128 逻辑 CPU。 |

模拟双路 Gold 6530：

```bash
RUN_GOLD6530=1 bash performance_benchmark/video/run_blog_benchmark.sh --matrix
```

模拟单路 Gold 6530（32 核/64 线程）：

```bash
RUN_GOLD6530=1 GOLD6530_SOCKETS=1 bash performance_benchmark/video/run_blog_benchmark.sh --matrix
```

Gold 6530 profile 只设置当前主机的 CPU affinity，不会模拟目标 CPU 的微架构、频率或内存带宽。
