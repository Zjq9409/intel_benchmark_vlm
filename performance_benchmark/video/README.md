# 视频推理性能测试

本目录提供两类测试入口：

- `run_blog_benchmark.sh`：主基准入口，支持单配置测试和完整 GPU/CPU 矩阵；负责启动/停止 vLLM 服务并汇总性能数据。
- `run_video_bench_serve.sh`：对已运行的 OpenAI 兼容视频服务执行一次 `vllm bench serve` 压测。

性能矩阵视频位于 `videos_captioning/`，容器内路径为 `/llm/performance_benchmark/video/videos_captioning/`。仓库根目录挂载为 `/llm`。

## 初始化容器

若尚无可用容器，从仓库根目录运行：

```bash
bash performance_benchmark/video/setup_container.sh
```

可指定容器名和权重目录：

```bash
bash performance_benchmark/video/setup_container.sh vllm-video-nv /DISK0
```

模型与运行参数集中在 `benchmark_config.sh`。默认模型为 `Qwen3.5-9B`、`TP_SIZE=1`，默认源路径为 `/DISK0/$MODEL_NAME`，宿主机目录为 `$HOME/weights/$MODEL_NAME`，容器内模型路径为 `/llm/models/$MODEL_NAME`。请确保宿主机目录与容器挂载对应；若宿主机目录缺少 `config.json`，底层脚本会从 `MODEL_SRC` 复制。

## 配置模型和 TP

修改 `benchmark_config.sh` 中的 `MODEL_NAME`、`MODEL_SRC`、`MODEL_HOST_DIR`、`TP_SIZE`、`QUANT` 等默认值；也可用环境变量覆盖。`BENCHMARK_CONFIG` 可指定另一份可信的 shell 配置文件。

`TP_SIZE` 是每个副本使用的 GPU 数；`replicas` 是副本数，所需总 GPU 数为 `replicas × TP_SIZE`。`GPU_LIST` 按顺序每 `TP_SIZE` 张卡分组，例如 `TP_SIZE=2 GPU_LIST=0,1,2,3` 对应两个副本：`0,1` 和 `2,3`。单配置模式中 GPU 列表不得重复且长度必须匹配；矩阵模式不要设置固定 `GPU_LIST`。

例如在仓库根目录执行 `MODEL_NAME=Qwen3.5-27B TP_SIZE=2 bash performance_benchmark/video/run_blog_benchmark.sh 1 auto both h265 1080p`，表示一个 TP=2 副本（共两张 GPU）。实际权重目录、模型兼容性及显存需自行确认。使用 `DRY_RUN=1 REPLICAS=2 TP_SIZE=2 bash performance_benchmark/video/repro_blog_pynvvideocodec.sh` 可预览每个副本的 GPU 和端口，不启动服务。

## 完整 GPU/CPU 矩阵

```bash
bash performance_benchmark/video/run_blog_benchmark.sh --matrix
```

### 一次性运行全部测试（OpenCV 和 PyNvVideoCodec）

以下命令使用 Qwen3.6-27B、TP=2，在 2/4/8 张卡上依次运行全部编码、分辨率、时长和两种解码后端。8 张卡对应 4 个 TP=2 副本；默认不运行模拟 Gold 6530。

```bash
cd performance_benchmark/video

MODEL_NAME=Qwen3.6-27B \
MODEL_SRC=/DISK0/Qwen3.6-27B \
MODEL_HOST_DIR=$HOME/weights/Qwen3.6-27B \
TP_SIZE=2 \
QUANT=fp8 \
MAX_MODEL_LEN=8192 \
MAX_NUM_SEQS=32 \
GPU_MEM_UTIL=0.97 \
API_SERVER_COUNT=2 \
HW_DECODERS=2 \
MM_IPC_GB=1 \
CONCURRENCY=32 \
NUM_PROMPTS=64,64,64 \
FRAMES=16 \
OUTPUT_LEN=100 \
USE_MPS=0 \
RUN_GOLD6530=0 \
BACKEND=both \
CODEC=both \
RESOLUTION=all \
bash run_blog_benchmark.sh --matrix
```

### RTX 5090（32 GB）参数

| 参数 | 值 |
|---|---|
| `VLLM_CONTAINER` | `vllm-video-5090` |
| `MODEL_SRC` / `MODEL_HOST_DIR` | `/home/sdf/weights/Qwen3.6-27B` |
| `TP_SIZE` | `2` | 每副本占用 2 张 GPU |
| `GPU_MEM_UTIL` | `0.92` | 24 GB 卡上实际可启动配置 |
| `MM_IPC_GB` | `2` |
| `HW_DECODERS` | `2` |
| `MAX_NUM_SEQS` | `32` |
| `MAX_MODEL_LEN` | `8192` |
| `USE_MPS` | `0` |

```bash
VLLM_CONTAINER=vllm-video-5090 \
MODEL_NAME=Qwen3.6-27B \
MODEL_SRC=/home/sdf/weights/Qwen3.6-27B \
MODEL_HOST_DIR=/home/sdf/weights/Qwen3.6-27B \
TP_SIZE=2 HW_DECODERS=2 MM_IPC_GB=2 GPU_MEM_UTIL=0.92 \
MAX_NUM_SEQS=32 MAX_MODEL_LEN=8192 USE_MPS=0 \
bash run_blog_benchmark.sh --matrix
```

### Qwen3.8-27B 参数（2×/4×/8×RTX 4090 D，TP=2）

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

```bash
MODEL_NAME=Qwen3.8-27B \
MODEL_SRC=/DISK0/Qwen3.8-27B \
MODEL_HOST_DIR=/DISK0/Qwen3.8-27B \
TP_SIZE=2 QUANT=fp8 \
GPU_MEM_UTIL=0.92 MAX_MODEL_LEN=16384 MAX_NUM_SEQS=120 \
API_SERVER_COUNT=2 HW_DECODERS=1 MM_IPC_GB=1 \
CONCURRENCY=32 NUM_PROMPTS=64 FRAMES=16 OUTPUT_LEN=100 USE_MPS=1 \
bash performance_benchmark/video/run_blog_benchmark.sh --matrix
```

使用 `HW_DECODERS=2` 时，PyNvVideoCodec 会额外预留约 5.1 GiB；Qwen3.8-27B 的 TP=2 启动中会使 KV cache 可用空间不足。实际使用 `HW_DECODERS=1` 后可启动并继续矩阵。

### 单卡 Qwen3.5-9B 参数（RTX 4090 D）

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

```bash
MODEL_NAME=Qwen3.5-9B \
MODEL_SRC=/DISK0/Qwen3.5-9B \
TP_SIZE=1 QUANT=fp8 \
GPU_MEM_UTIL=0.92 MAX_MODEL_LEN=16384 MAX_NUM_SEQS=120 \
API_SERVER_COUNT=2 HW_DECODERS=2 MM_IPC_GB=2 \
CONCURRENCY=32 NUM_PROMPTS=100 FRAMES=16 OUTPUT_LEN=100 USE_MPS=1 \
bash run_blog_benchmark.sh --matrix
```

### Qwen3.6-35B-A3B 参数（2×RTX 4090 D，TP=2）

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

```bash
VLLM_CONTAINER=vllm-video-disk0 \
MODEL_NAME=Qwen3.6-35B-A3B \
MODEL_SRC=/DISK0/Qwen3.6-35B-A3B \
MODEL_HOST_DIR=/DISK0/Qwen3.6-35B-A3B \
TP_SIZE=2 GPU_LIST=0,1 REPLICAS=1 \
API_SERVER_COUNT=1 HW_DECODERS=1 MM_IPC_GB=0.25 \
GPU_MEM_UTIL=0.94 MAX_NUM_SEQS=16 MAX_MODEL_LEN=8192 USE_MPS=0 \
CONCURRENCY=16 NUM_PROMPTS=32 \
bash run_blog_benchmark.sh 1 auto both h264 1080p
```

对比 OpenCV 与 PyNv 时两边使用同一组启动参数。

5090（32 GB）上运行 Qwen3.6-35B-A3B 的命令（未实测；权重需先放到 `/home/sdf/weights/Qwen3.6-35B-A3B`，参数沿用 5090 上 27B 的配置）：

```bash
VLLM_CONTAINER=vllm-video-5090 \
MODEL_NAME=Qwen3.6-35B-A3B \
MODEL_SRC=/home/sdf/weights/Qwen3.6-35B-A3B \
MODEL_HOST_DIR=/home/sdf/weights/Qwen3.6-35B-A3B \
TP_SIZE=2 API_SERVER_COUNT=2 HW_DECODERS=2 MM_IPC_GB=2 \
GPU_MEM_UTIL=0.92 MAX_NUM_SEQS=32 MAX_MODEL_LEN=8192 USE_MPS=0 \
bash run_blog_benchmark.sh --matrix
```

正式运行前可先预览计划：

```bash
cd performance_benchmark/video
MODEL_NAME=Qwen3.6-27B TP_SIZE=2 DRY_RUN=1 bash run_blog_benchmark.sh --matrix
```

结束时脚本会输出 `End-to-end runtime`；结果在 `performance_benchmark/video/blog_repro/` 下。

脚本自动检测 NVIDIA GPU 数量，并运行可用的 1、2、4、8 **总 GPU 数**档位，仅运行可被 `TP_SIZE` 整除的档位。例如 TP=2 时使用 2、4、8 张 GPU，分别运行 1、2、4 个副本。默认只使用 `host_all` CPU profile，以缩短矩阵耗时；设置 `RUN_GOLD6530=1` 后才额外运行模拟 Gold 6530 profile：

| Profile | 含义 |
|---|---|
| `host_all` | 使用容器当前 CPU 集合；通常是主机的全部逻辑 CPU。 |
| `gold6530` | 可选模拟双路 Gold 6530：每路选择 32 个物理核及 SMT 线程，共 64 核/128 逻辑 CPU。 |

默认只跑 `host_all`。需要额外跑模拟双路 Gold 6530：

```bash
RUN_GOLD6530=1 bash performance_benchmark/video/run_blog_benchmark.sh --matrix
```

模拟单路 Gold 6530（32 核/64 线程）：

```bash
RUN_GOLD6530=1 GOLD6530_SOCKETS=1 bash performance_benchmark/video/run_blog_benchmark.sh --matrix
```

只预览 GPU/CPU 测试组合而不启动服务：

```bash
DRY_RUN=1 bash performance_benchmark/video/run_blog_benchmark.sh --matrix
```

每个启用的 GPU/CPU 配置会逐个运行以下负载：

- 编码：H.264、H.265
- 分辨率：720p、1080p、1440p（2K）
- 时长：30 秒
- 解码后端：OpenCV、PyNvVideoCodec
- 默认每副本并发 32（不测并发 1）、每副本 100 个请求、抽取 16 帧、输出 100 token
- 默认 FP8、`Qwen3.5-9B`；每组视频单独运行，不把编码、分辨率或时长混在一起

每个 GPU/CPU 配置共 6 种视频条件 × 2 个后端。默认只跑 `host_all`；TP=2 且主机有 8 张 GPU 时是 3 个 GPU 档位（2/4/8 卡，即 1/2/4 个副本），共 18 条视频配置结果。设置 `RUN_GOLD6530=1` 后会额外跑 Gold 6530 profile，配置数和耗时约翻倍。

### 视频矩阵说明

| 编码 | 目标码率 | 文件覆盖 |
|---|---:|---|
| H.264 | 约 4 Mb/s | 720p、1080p、1440p；每种 30s |
| H.265 | 约 4 Mb/s | 720p、1080p、1440p；每种 30s |

H.264 和 H.265 现在都以约 4 Mb/s 为目标码率，实际码率会随内容和编码器略有偏差。1440p 视频由 1080p 源放大生成，只适合测处理负载，不代表原生 2K 画质。素材是性能测试视频，不用于评估驾驶标签准确率。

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

目录名格式为 `<时间戳>_<模型>_tp<TP>_<GPU型号>`，例如 `20261127_065324_Qwen3.6-27B_tp2_4090D`。根目录的 `summary.json` 是完整汇总，包含 CPU/GPU 配置、视频编码/分辨率/时长及后端性能指标。各测试子目录保留 `benchmark.log`、`startup.log`、`utilization.csv`，便于排障。

- OpenCV 主要查看 `host_cpu_util_pct`：测试期间的**整台主机** CPU 利用率。
- PyNvVideoCodec 主要查看 `nvdec_mean_util_pct` / `nvdec_max_util_pct`：NVDEC 解码器利用率。

CPU 利用率通过主机 `/proc/stat` 采样，不是容器独占统计。CPU 利用率与 NVDEC 利用率属于不同硬件单元，不应直接比较数值大小。Gold 6530 profile 只设置当前主机的 CPU affinity，不会模拟目标 CPU 的微架构、频率或内存带宽。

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

常用环境变量：`GPU_LIST`、`CPUSET`、`CPU_PROFILE`、`MATRIX_ROOT`、`MODEL_NAME`、`MODEL_SRC`、`CONCURRENCY`、`NUM_PROMPTS`、`FRAMES`、`OUTPUT_LEN`、`QUANT`、`MAX_MODEL_LEN`、`MAX_NUM_SEQS`、`GPU_MEM_UTIL`、`API_SERVER_COUNT`、`HW_DECODERS`、`MM_IPC_GB`、`USE_MPS`。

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
