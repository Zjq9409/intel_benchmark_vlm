# 视频推理性能测试

本目录提供两类测试入口：

- `run_blog_benchmark.sh`：主基准入口，支持单配置测试和完整 GPU/CPU 矩阵；每个 GPU 配置下按解码后端启动/停止 vLLM，并在服务存活期间逐个测试视频条件、汇总性能数据。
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

矩阵测试默认使用模型 `Qwen3.5-9B`，权重源路径 `/DISK0/weights/Qwen3.5-9B`。可通过 `MODEL_NAME`、`MODEL_SRC`、`VLLM_CONTAINER` 覆盖。

## 模型与 TP 配置

模型、权重路径、`TP_SIZE`、量化及并发等默认值集中在 `benchmark_config.sh`。修改该文件即可切换模型；环境变量的优先级高于配置文件。也可通过 `BENCHMARK_CONFIG` 指向另一份可信的 shell 配置文件。

`TP_SIZE` 是每个 vLLM 副本使用的 GPU 数；`replicas` 是副本数，总 GPU 数为 `replicas × TP_SIZE`。`GPU_LIST` 按顺序每 `TP_SIZE` 张卡分成一组，例如 TP=2、两个副本、`GPU_LIST=0,1,2,3` 会分别使用 `0,1` 和 `2,3`。单配置运行时 `GPU_LIST` 的长度必须与总 GPU 数一致，且不能重复。

示例：`MODEL_NAME=Qwen3.5-27B MODEL_SRC=/path/to/Qwen3.5-27B TP_SIZE=2 bash performance_benchmark/video/run_blog_benchmark.sh 1 auto both h265 1080p`。请按实际模型目录和显存情况配置；TP=2 不保证任意 27B 模型能在所有 GPU 上启动。

矩阵模式中的 1/2/4/8 表示**总 GPU 数**，只运行能被 `TP_SIZE` 整除的档位；例如 TP=2 会运行 2/4/8 卡，分别对应 1/2/4 个副本。矩阵模式不接受固定 `GPU_LIST`，单配置模式可以指定。汇总结果记录模型名、TP 大小、总 GPU 数和副本数。

例如 8 张 GPU、`TP_SIZE=2` 时，矩阵各档位的副本和 GPU 分配如下（档位依次运行，不是把三档同时启动）：

| 档位总 GPU 数 | 并行副本数 | 各副本使用的 GPU |
|---:|---:|---|
| 2 | 1 | 副本 0：GPU `0,1` |
| 4 | 2 | 副本 0：GPU `0,1`；副本 1：GPU `2,3` |
| 8 | 4 | 副本 0：GPU `0,1`；副本 1：GPU `2,3`；副本 2：GPU `4,5`；副本 3：GPU `6,7` |

## 完整 GPU/CPU 矩阵

```bash
bash performance_benchmark/video/run_blog_benchmark.sh --matrix
```

脚本自动检测 NVIDIA GPU 数量，并运行可用的 1、2、4、8 GPU 档位。默认只使用 `host_all` CPU profile，以缩短矩阵耗时。需要模拟 Gold 6530 时显式设置 `RUN_GOLD6530=1`，此时每个 GPU 档位会额外运行一次模拟 profile：

`--matrix` 会把所有可用档位依次跑完后再结束。每个 GPU 档位中的多个模型副本会**并行启动并同时压测**；每个副本使用 `TP_SIZE` 张 GPU、监听独立端口。例如 `TP_SIZE=2` 且机器有 8 张 GPU 时，依次测试 2 卡 / 1 个副本、4 卡 / 2 个并行副本、8 卡 / 4 个并行副本。`CONCURRENCY` 和 `NUM_PROMPTS` 按每个副本计，因此该档位的总并发数和总请求数分别是对应参数乘以副本数。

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

每个 GPU/CPU 配置会逐个运行以下负载：

- 编码：H.264、H.265
- 分辨率：720p、1080p、1440p（2K）
- 时长：30 秒
- 解码后端：OpenCV、PyNvVideoCodec
- 默认每副本并发 32 和 64、抽取 16 帧、输出 100 token（不再测试并发 1）
- 默认 FP8、`Qwen3.5-9B`；每个视频条件单独压测并记录，不把编码、分辨率或时长混在一起；同一 GPU 配置和解码后端下复用已启动服务

每个 GPU/CPU 配置共 6 种视频条件 × 2 个后端。默认只跑 `host_all`；TP=2 且主机有 8 张 GPU 时是 3 个 GPU 档位（2/4/8 卡，即 1/2/4 个副本），共 18 条视频配置结果。设置 `RUN_GOLD6530=1` 后会额外跑 Gold 6530 profile，配置数和耗时约翻倍。

### 视频矩阵说明

| 编码 | 目标码率 | 文件覆盖 |
|---|---:|---|
| H.264 | 约 4 Mb/s | 720p、1080p、1440p；每种 30s |
| H.265 | 约 4 Mb/s | 720p、1080p、1440p；每种 30s |

H.264 和 H.265 现在都以约 4 Mb/s 作为目标码率，实际码率会随内容和编码器略有偏差。1440p 视频由 1080p 源放大生成，只适合测处理负载，不代表原生 2K 画质。素材是性能测试视频，不用于评估驾驶标签准确率。

### 矩阵结果和监控

默认结果目录：

```text
performance_benchmark/video/blog_repro/<时间戳>_<模型>_tp<TP>_<GPU型号>/
├── summary.json
├── host_all_1gpu/
│   ├── h264_720p_30s/
│   └── ...
└── host_all_<模型>_8gpu_tp<TP>/
    └── ...
```

根目录的 `summary.json` 是完整汇总，包含 CPU/GPU 配置、视频编码/分辨率/时长及后端性能指标。各测试子目录保留 `benchmark.log`、`startup.log`、`utilization.csv`，便于排障。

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
| `replicas` | `8` | GPU 副本数；默认使用 GPU `0..replicas-1`。 |
| `cores` | `auto` | `auto` 保留容器原 cpuset；正整数 `N` 使用逻辑 CPU `0..N-1`。 |
| `backend` | `both` | `opencv`、`pynvvideocodec` 或 `both`。 |
| `codec` | `both` | `h264`、`h265` 或 `both`。 |
| `resolution` | `all` | `720p`、`1080p`、`2k`/`1440p` 或 `all`。 |

常用环境变量：`GPU_LIST`、`CPUSET`、`CPU_PROFILE`、`MATRIX_ROOT`、`MODEL_NAME`、`MODEL_SRC`、`CONCURRENCY`、`NUM_PROMPTS`、`FRAMES`、`OUTPUT_LEN`、`QUANT`、`MAX_MODEL_LEN`、`MAX_NUM_SEQS`、`GPU_MEM_UTIL`、`API_SERVER_COUNT`、`HW_DECODERS`、`MM_IPC_GB`、`USE_MPS`。

## 对已运行服务执行一次压测

`run_video_bench_serve.sh` 需要一个已启动、允许读取本地媒体的 OpenAI 兼容视频服务：

```bash
# 参数：模型名、端口、并发列表、每档请求数
bash performance_benchmark/video/run_video_bench_serve.sh "" 8012 "1 4 8" 16

# VIDEO_DIRS 可传一个或多个容器内的视频目录/视频文件路径
VIDEO_DIRS=/llm/performance_benchmark/video/videos_captioning \
  bash performance_benchmark/video/run_video_bench_serve.sh "" 8012 "1 4 8" 16
```

默认并发为 `1 4 8`，每档 16 个请求，输出长度 128 token。常用环境变量：`VIDEO_DIRS`、`PROMPT`、`OUTPUT_LEN`、`TOKENIZER`、`HOST`、`EXTRA_ARGS`、`RESULT_DIR`、`BENCH_LABEL`。脚本会生成 ShareGPT 视频数据集，调用官方 `vllm bench serve` 并保存基准 JSON 和日志。

## 注意事项

- PyNvVideoCodec/NVDEC 需要 NVIDIA GPU 和匹配的 NVIDIA 容器；H.265 还需要容器支持 HEVC 解码。
- 运行矩阵前确认权重路径、视频文件和 GPU 可用；矩阵入口在每个 GPU 配置和解码后端切换时启动/停止服务，同一后端下复用服务完成所有视频条件。
- 需要单独对比编码或分辨率时，选择对应的 `codec`/`resolution` 参数，避免把多个条件混在一组结果里。

### Qwen3.8-27B 参数（2×/4×/8×RTX 4090 D，TP=2）

后续所有 27B 对比测试统一使用历史 Qwen3.6-27B 数据的启动参数，避免模型版本之外再引入显存利用、序列数或 PyNv预留差异。权重放在 `/DISK0/Qwen3.8-27B`；矩阵运行 2、4、8 卡，分别对应 1、2、4 个副本。

| 参数 | 值 | 说明 |
|---|---|---|
| `MODEL_NAME` | `Qwen3.8-27B` | 本次待对比模型 |
| `MODEL_SRC` / `MODEL_HOST_DIR` | `/DISK0/Qwen3.8-27B` | 宿主机源目录和容器挂载目录 |
| `TP_SIZE` | `2` | 每副本占用 2 张 GPU |
| `QUANT` | `fp8` | FP8 权重和量化推理 |
| `GPU_MEM_UTIL` | `0.97` | 历史 27B 脚本参数 |
| `MAX_MODEL_LEN` | `8192` | 历史 27B 脚本参数 |
| `MAX_NUM_SEQS` | `32` | 历史 27B 脚本参数 |
| `API_SERVER_COUNT` | `2` | 历史 27B 脚本参数 |
| `HW_DECODERS` | `2` | 历史 27B 的 PyNvVideoCodec 参数 |
| `MM_IPC_GB` | `1` | 历史 27B 的 PyNvVideoCodec 显存预留 |
| `CONCURRENCY` | `32,64` | 不再测试并发 1 |
| `NUM_PROMPTS` | `64` | 每副本每档 64 个请求 |
| `FRAMES` / `OUTPUT_LEN` | `16` / `100` | 抽取帧数 / 最大输出长度 |
| `USE_MPS` | `0` | 历史 27B 脚本参数；关闭 MPS |

```bash
VLLM_CONTAINER=vllm-video-disk0 \
MODEL_NAME=Qwen3.8-27B \
MODEL_SRC=/DISK0/Qwen3.8-27B \
MODEL_HOST_DIR=/DISK0/Qwen3.8-27B \
TP_SIZE=2 QUANT=fp8 \
GPU_MEM_UTIL=0.97 MAX_MODEL_LEN=8192 MAX_NUM_SEQS=32 \
API_SERVER_COUNT=2 HW_DECODERS=2 MM_IPC_GB=1 \
CONCURRENCY=32,64 NUM_PROMPTS=64 FRAMES=16 OUTPUT_LEN=100 USE_MPS=0 \
bash performance_benchmark/video/run_blog_benchmark.sh --matrix
```

此参数组与历史 `Qwen3.6-27B` 数据一致。未通过实测确认启动兼容性的参数不应混入后续 27B 对比结果。