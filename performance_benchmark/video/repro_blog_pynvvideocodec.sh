#!/bin/bash
set -Eeuo pipefail

# ================================================================
# 复现 vLLM 博客 "Scaling Multi-GPU Video Captioning with PyNvVideoCodec and vLLM"
#   https://vllm.ai/blog/2026-09-18-pynvvideocodec
# 博客配置: Qwen3-VL-8B, 一卡一个 vLLM 副本, CUDA MPS, 16 帧, 输出 100~200 tokens,
#           api-server-count 4, renderer-num-workers 4, mm-ipc-gpu-memory-gb 2。
# 这里用 "每副本一个客户端并行压测" 代替博客的反向代理, 吞吐按副本求和。
#
# 用法:
#   bash repro_blog_pynvvideocodec.sh                 # 1 卡 (GPU0), opencv vs pynvvideocodec
#   REPLICAS=4 bash repro_blog_pynvvideocodec.sh      # 4 副本 (GPU0-3)
#   BACKENDS=pynvvideocodec USE_MPS=0 bash ...        # 单测某后端 / 关闭 MPS
# 可调: MAX_MODEL_LEN QUANT MAX_NUM_SEQS MAX_BATCHED_TOKENS GPU_MEM_UTIL REPLICAS GPU_LIST CONCURRENCY NUM_PROMPTS OUTPUT_LEN FRAMES MM_IPC_GB
#       API_SERVER_COUNT BASE_PORT VIDEO_FILES
# ================================================================

SCRIPT_DIR="$(cd "$(dirname "$(realpath "$0")")" && pwd)"
CONFIG_FILE="${BENCHMARK_CONFIG:-$SCRIPT_DIR/benchmark_config.sh}"
[[ -r "$CONFIG_FILE" ]] || { echo "Cannot read benchmark config: $CONFIG_FILE" >&2; exit 1; }
set -a
source "$CONFIG_FILE"
set +a
CONTAINER="${VLLM_CONTAINER:-vllm-video-nv}"
MODEL_NAME="${MODEL_NAME:-Qwen3.5-9B}"
MODEL_SRC="${MODEL_SRC:-/DISK0/weights/$MODEL_NAME}"
MODEL_HOST_DIR="${MODEL_HOST_DIR:-$HOME/weights/$MODEL_NAME}"   # 容器内 /llm/models/$MODEL_NAME

REPLICAS="${REPLICAS:-1}"
[[ "$REPLICAS" =~ ^[1-9][0-9]*$ ]] || { echo "REPLICAS must be positive" >&2; exit 1; }
[[ "$TP_SIZE" =~ ^[1-9][0-9]*$ ]] || { echo "TP_SIZE must be positive" >&2; exit 1; }
GPU_COUNT=$((REPLICAS * TP_SIZE))
GPU_LIST="${GPU_LIST:-$(seq -s, 0 $((GPU_COUNT - 1)))}"
BACKENDS="${BACKENDS:-pynvvideocodec opencv}"
# 博客用 80GB H100 (bf16, 1024 seqs); 24GB 的 4090D 放不下, 默认 fp8 + 更小的批规模
QUANT="${QUANT:-fp8}"                       # none 则为博客的 bf16
MAX_NUM_SEQS="${MAX_NUM_SEQS:-120}"
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-16384}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.95}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"      # 博客为 32768; 24GB 卡扣掉 NVDEC 预留后 KV 放不下
USE_MPS="${USE_MPS:-1}"
# 无 NVIDIA 工具（如 Intel XPU）时：不用 MPS，用 ZE_AFFINITY_MASK 选卡，跳过 nvidia-smi 采样。
if nvidia-smi -L >/dev/null 2>&1; then IS_NV=1; else IS_NV=0; USE_MPS=0; fi
FRAMES="${FRAMES:-16}"
OUTPUT_LEN="${OUTPUT_LEN:-150}"
CONCURRENCY="${CONCURRENCY:-32}"            # 每个副本的并发
NUM_PROMPTS="${NUM_PROMPTS:-256}"           # 每个副本的请求数
MM_IPC_GB="${MM_IPC_GB:-2}"
HW_DECODERS="${HW_DECODERS:-1}"            # 解码器缓存约 1GiB x hw_decoders x api-server-count, 24GB 卡用 1
API_SERVER_COUNT="${API_SERVER_COUNT:-2}"   # 每个 API server 的 NVDEC 预留约 2GiB, 24GB 卡用 2 (博客为 4)
BASE_PORT="${BASE_PORT:-8100}"
VIDEO_FILES="${VIDEO_FILES:-/llm/performance_benchmark/video/videos_captioning/bears_1080p_h264_30s_4M.mp4 /llm/performance_benchmark/video/videos_captioning/bears_1080p_h265_30s_4M.mp4}"
PROMPT="${PROMPT:-Analyze this front-facing dashcam video. Briefly describe the driving environment, relevant road users and traffic controls, and the ego vehicle actions. Report only clearly visible details and avoid speculation.}"

IFS=',' read -r -a GPUS <<< "$GPU_LIST"
[ "${#GPUS[@]}" -eq "$GPU_COUNT" ] || { echo "GPU_LIST must contain $GPU_COUNT GPU IDs" >&2; exit 1; }
declare -A SEEN_GPU=()
for gpu in "${GPUS[@]}"; do
    [[ "$gpu" =~ ^(0|[1-9][0-9]*)$ ]] || { echo "Invalid GPU index: $gpu" >&2; exit 1; }
    [[ -z "${SEEN_GPU[$gpu]:-}" ]] || { echo "Duplicate GPU index: $gpu" >&2; exit 1; }
    SEEN_GPU[$gpu]=1
done
gpu_group_for_replica() {
    local replica="$1" j group=""
    for ((j = 0; j < TP_SIZE; j++)); do
        group+="${group:+,}${GPUS[$((replica * TP_SIZE + j))]}"
    done
    printf '%s' "$group"
}
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    for ((i = 0; i < REPLICAS; i++)); do
        printf 'replica=%s port=%s TP=%s GPUs=%s\n' "$i" "$((BASE_PORT + i))" "$TP_SIZE" "$(gpu_group_for_replica "$i")"
    done
    exit 0
fi

RUN_TS="$(date +%Y%m%d_%H%M%S)"
RUN_LABEL="${RUN_LABEL:-}"
RUN_SUFFIX="${RUN_LABEL:+_${RUN_LABEL}}"
if [[ "${BATCH_MODE:-0}" == 1 && -n "${MATRIX_RUN_ROOT_HOST:-}" && -n "${MATRIX_RUN_ROOT_CTR:-}" ]]; then
    OUT_HOST="$MATRIX_RUN_ROOT_HOST"
    OUT_CTR="$MATRIX_RUN_ROOT_CTR"
elif [ -n "${MATRIX_RUN_ROOT_HOST:-}" ] && [ -n "${MATRIX_RUN_ROOT_CTR:-}" ] && [ -n "$RUN_LABEL" ]; then
    OUT_HOST="$MATRIX_RUN_ROOT_HOST/$RUN_LABEL"
    OUT_CTR="$MATRIX_RUN_ROOT_CTR/$RUN_LABEL"
else
    OUT_HOST="$SCRIPT_DIR/blog_repro/${RUN_TS}${RUN_SUFFIX}_${REPLICAS}gpu"
    OUT_CTR="/llm/performance_benchmark/video/blog_repro/${RUN_TS}${RUN_SUFFIX}_${REPLICAS}gpu"
fi
mkdir -p "$OUT_HOST"
python3 - "$OUT_HOST/run_info.json" "$RUN_LABEL" "$VIDEO_FILES" "$MODEL_NAME" "$TP_SIZE" "$REPLICAS" "$GPU_LIST" "${CPU_PROFILE:-unknown}" "${CPUSET_CPUS:-unknown}" "$FRAMES" "$CONCURRENCY" "$NUM_PROMPTS" "$OUTPUT_LEN" <<'PYINFO'
import json
import sys

path, label, video, model, tp, replicas, gpus, profile, cpuset, frames, concurrency, prompts, output = sys.argv[1:]
info = {
    "run_label": label, "video_files": video, "model_name": model,
    "tensor_parallel_size": int(tp), "replicas": int(replicas), "gpu_list": gpus,
    "cpu_profile": profile, "cpuset_cpus": cpuset, "frames": int(frames),
    "concurrency_per_replica": concurrency, "num_prompts_per_replica": prompts,
    "output_tokens": int(output),
}
with open(path, "w", encoding="utf-8") as destination:
    json.dump(info, destination, indent=2)
    destination.write("\n")
PYINFO
if [[ "${BATCH_MODE:-0}" == 1 ]]; then
    read -r -a VIDEO_ARRAY <<< "$VIDEO_FILES"
    read -r -a LABEL_ARRAY <<< "${RUN_LABELS:-}"
    if [[ ${#VIDEO_ARRAY[@]} -eq 0 || ${#VIDEO_ARRAY[@]} -ne ${#LABEL_ARRAY[@]} ]]; then
        echo "BATCH_MODE requires matching non-empty VIDEO_FILES and RUN_LABELS lists" >&2
        exit 1
    fi
else
    VIDEO_ARRAY=("$VIDEO_FILES")
    LABEL_ARRAY=("${RUN_LABEL:-benchmark}")
fi
: > "$OUT_HOST/startup.log"
: > "$OUT_HOST/benchmark.log"
printf '{"backends": {}}\n' > "$OUT_HOST/summary.json"

# 容器只挂载了 ~/weights -> /llm/models, 权重不在其中时先复制
if [ ! -f "$MODEL_HOST_DIR/config.json" ]; then
    echo "Copying $MODEL_SRC -> $MODEL_HOST_DIR"
    mkdir -p "$MODEL_HOST_DIR"; rsync -a "$MODEL_SRC/" "$MODEL_HOST_DIR/"
fi

read -r -a CONC_LIST <<< "${CONCURRENCY//,/ }"
read -r -a PROMPTS_LIST <<< "${NUM_PROMPTS//,/ }"
if [ "${#PROMPTS_LIST[@]}" -eq 1 ]; then
    for _ in "${CONC_LIST[@]:1}"; do PROMPTS_LIST+=("${PROMPTS_LIST[0]}"); done
fi
[ "${#CONC_LIST[@]}" -eq "${#PROMPTS_LIST[@]}" ] || { echo "CONCURRENCY ($CONCURRENCY) 与 NUM_PROMPTS ($NUM_PROMPTS) 数量不一致" >&2; exit 1; }
for v in "${CONC_LIST[@]}" "${PROMPTS_LIST[@]}"; do
    [[ "$v" =~ ^[1-9][0-9]*$ ]] || { echo "并发/请求数必须是正整数: $v" >&2; exit 1; }
done

cexec() { docker exec "$CONTAINER" bash -lc "$1"; }
for video in $VIDEO_FILES; do
    cexec "test -f '$video'" || { echo "ERROR: video file not found inside container: $video" >&2; exit 1; }
done
MPS_ENV='export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log'

start_mps() {
    [ "$USE_MPS" = 1 ] || return 0
    cexec "$MPS_ENV; mkdir -p \$CUDA_MPS_PIPE_DIRECTORY \$CUDA_MPS_LOG_DIRECTORY; pgrep -f nvidia-cuda-mps-control >/dev/null || nvidia-cuda-mps-control -d" \
        || { echo "MPS 启动失败, 可用 USE_MPS=0 跳过" >&2; exit 1; }
    echo "CUDA MPS started"
}
stop_mps() {
    [ "$USE_MPS" = 1 ] || return 0
    cexec "$MPS_ENV; echo quit | nvidia-cuda-mps-control" >/dev/null 2>&1 || true
}

stop_servers() {
    cexec 'for f in /tmp/blog_repro_*.pid; do [ -s "$f" ] || continue; p=$(cat "$f"); kill -TERM -- -"$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null || true; rm -f "$f"; done; true' || true

    # 后端切换前必须确认旧进程与监听端口都已释放。
    for _ in $(seq 1 60); do
        local_active=0
        for i in $(seq 0 $((REPLICAS - 1))); do
            port=$((BASE_PORT + i))
            if cexec "ss -ltn | grep -q ':$port '" 2>/dev/null; then local_active=1; fi
            if curl -sf -m1 "http://localhost:$port/v1/models" >/dev/null 2>&1; then local_active=1; fi
        done
        [ "$local_active" -eq 0 ] && break
        sleep 1
    done

    # 若宽限期后端口仍占用，强制清理进程组，并兜底终止容器内残留的 vLLM/MPS 进程。
    cexec 'for f in /tmp/blog_repro_*.pid; do [ -s "$f" ] || continue; p=$(cat "$f"); kill -KILL -- -"$p" 2>/dev/null || kill -KILL "$p" 2>/dev/null || true; rm -f "$f"; done; pkill -KILL -f "/usr/local/bin/vllm serve" 2>/dev/null || true; pkill -KILL -f "VLLM::" 2>/dev/null || true; true' || true

    for _ in $(seq 1 60); do
        local_active=0
        for i in $(seq 0 $((REPLICAS - 1))); do
            port=$((BASE_PORT + i))
            if cexec "ss -ltn | grep -q ':$port '" 2>/dev/null; then local_active=1; fi
        done
        [ "$local_active" -eq 0 ] && break
        sleep 1
    done

    # 等 GPU 显存释放再启动下一个后端。
    for _ in $(seq 1 60); do
        [ "$IS_NV" = 1 ] || return 0
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_LIST" | awk '{s+=$1} END{print s+0}')
        [ "$used" -lt $((200 * GPU_COUNT)) ] && return 0
        sleep 1
    done
    echo "WARNING: GPU memory did not fall below expected idle threshold after stopping replicas" >&2
}
NVDEC_MONITOR_PID=""
CPU_MONITOR_PID=""
CURRENT_BACKEND=""
CURRENT_TAG=""
CLEANUP_DONE=0
cleanup() {
    local rc=${1:-$?}
    [ "$CLEANUP_DONE" -eq 0 ] || return 0
    CLEANUP_DONE=1
    if [ -n "$NVDEC_MONITOR_PID" ]; then
        stop_nvdec_monitor "${CURRENT_TAG:-$CURRENT_BACKEND}" || true
    fi
    stop_servers || true
    if [ -n "$CURRENT_BACKEND" ]; then
        compact_backend_outputs "$CURRENT_BACKEND" || true
    fi
    stop_mps || true
    return "$rc"
}
trap 'cleanup $? >/dev/null 2>&1' EXIT
trap 'cleanup 130 >/dev/null 2>&1; exit 130' INT
trap 'cleanup 143 >/dev/null 2>&1; exit 143' TERM
trap 'cleanup 129 >/dev/null 2>&1; exit 129' HUP

start_servers() {
    local backend="$1" media_kwargs extra=""
    if [ "$backend" = pynvvideocodec ]; then
        media_kwargs="{\"video\":{\"backend\":\"pynvvideocodec\",\"min_frames\":$FRAMES,\"max_frames\":$FRAMES,\"hw_decoders\":$HW_DECODERS}}"
        extra="--mm-ipc-gpu-memory-gb $MM_IPC_GB"
    else
        media_kwargs="{\"video\":{\"backend\":\"opencv\",\"num_frames\":$FRAMES,\"min_frames\":$FRAMES,\"max_frames\":$FRAMES}}"
    fi
    local quant_arg=""; [ "$QUANT" != none ] && quant_arg="--quantization $QUANT"
    for i in $(seq 0 $((REPLICAS - 1))); do
        local port=$((BASE_PORT + i)) gpu="${GPUS[$((i * TP_SIZE))]}" gpu_group
        gpu_group="$(gpu_group_for_replica "$i")"
        local launcher="$OUT_HOST/${backend}_launch_gpu${gpu}.sh"
        {
            echo '#!/bin/bash'
            [ "$USE_MPS" = 1 ] && echo "$MPS_ENV"
            if [ "$IS_NV" = 1 ]; then
                echo "export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:\${LD_LIBRARY_PATH:-} CUDA_VISIBLE_DEVICES=$gpu_group"
            else
                echo "export ZE_AFFINITY_MASK=$gpu_group"
            fi
            echo "echo \$\$ > /tmp/blog_repro_$port.pid"
            echo "exec vllm serve /llm/models/$MODEL_NAME --served-model-name $MODEL_NAME --host 0.0.0.0 --port $port --tensor-parallel-size $TP_SIZE \\"
            echo "  --dtype bfloat16 --max-model-len $MAX_MODEL_LEN --max-num-seqs $MAX_NUM_SEQS --gpu-memory-utilization $GPU_MEM_UTIL $quant_arg \\"
            echo "  --api-server-count $API_SERVER_COUNT --renderer-num-workers $API_SERVER_COUNT --async-scheduling \\"
            echo "  --allowed-local-media-path /llm \\"
            echo "  --media-io-kwargs '$media_kwargs' \\"
            echo "  --mm-processor-kwargs '{\"size\":{\"shortest_edge\":65536,\"longest_edge\":9437184}}' $extra"
        } > "$launcher"
        docker exec -d "$CONTAINER" bash -c "setsid bash '$OUT_CTR/${backend}_launch_gpu${gpu}.sh' > '$OUT_CTR/${backend}_server_gpu${gpu}.log' 2>&1"
    done
    for i in $(seq 0 $((REPLICAS - 1))); do
        local port=$((BASE_PORT + i)) ok=0
        for _ in $(seq 1 180); do
            if curl -sf -m 2 "http://localhost:$port/v1/models" | grep -q "$MODEL_NAME"; then ok=1; break; fi
            grep -q "Engine core initialization failed" "$OUT_HOST/${backend}_server_gpu${GPUS[$((i * TP_SIZE))]}.log" 2>/dev/null && break
            sleep 5
        done
        [ "$ok" = 1 ] || { echo "replica on port $port failed to start; see $OUT_HOST/${backend}_server_gpu*.log" >&2; exit 2; }
    done
    echo "$backend: $REPLICAS replica(s) ready"
}

run_clients() {  # $1=label $2=concurrency $3=num_prompts $4=video $5=result_dir $6=host_log_dir
    local label="$1" conc="$2" n="$3" video="$4" result_dir="$5" host_log_dir="$6" pids=()
    for i in $(seq 0 $((REPLICAS - 1))); do
        VIDEO_DIRS="$video" PROMPT="$PROMPT" OUTPUT_LEN="$OUTPUT_LEN" RESULT_DIR="$result_dir" \
        BENCH_LABEL="${label}_r${i}" \
            bash "$SCRIPT_DIR/run_video_bench_serve.sh" "$MODEL_NAME" $((BASE_PORT + i)) "$conc" "$n" \
            > "$host_log_dir/${label}_r${i}.client.log" 2>&1 &
        pids+=($!)
    done
    local rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
    return $rc
}
NVDEC_MONITOR_PID=""
start_nvdec_monitor() {
    local backend="$1"
    local csv="$OUT_HOST/${backend}_nvdec.csv"
    printf 'timestamp,gpu,decoder_utilization_pct\n' > "$csv"
    if [ "$IS_NV" = 1 ]; then
        nvidia-smi --query-gpu=timestamp,index,utilization.decoder \
            --format=csv,noheader,nounits -i "$GPU_LIST" -l 1 >> "$csv" &
    else
        sleep infinity &  # 占位，保证 stop 流程同样回收 CPU 监控
    fi
    NVDEC_MONITOR_PID=$!

    local cpu_csv="$OUT_HOST/${backend}_cpu.csv"
    printf 'timestamp,cpu_util_pct,cpu_busy_cores\n' > "$cpu_csv"
    (
        prev=$(cpu_snapshot)
        while sleep 1; do
            cur=$(cpu_snapshot)
            echo "$(date '+%Y/%m/%d %H:%M:%S.%3N'),$(awk -v a="$prev" -v b="$cur" -v n="$(nproc)" 'BEGIN{split(a,x," "); split(b,y," "); d=y[2]-x[2]; u=(d>0)?100*(1-(y[1]-x[1])/d):0; printf "%.1f,%.1f", u, u/100*n}')" >> "$cpu_csv"
            prev=$cur
        done
    ) &
    CPU_MONITOR_PID=$!
}

stop_nvdec_monitor() {
    local backend="$1"
    local csv="$OUT_HOST/${backend}_nvdec.csv"
    [ -n "$NVDEC_MONITOR_PID" ] || return 0
    kill "$NVDEC_MONITOR_PID" 2>/dev/null || true
    wait "$NVDEC_MONITOR_PID" 2>/dev/null || true
    if [ -n "$CPU_MONITOR_PID" ]; then
        kill "$CPU_MONITOR_PID" 2>/dev/null || true
        wait "$CPU_MONITOR_PID" 2>/dev/null || true
        CPU_MONITOR_PID=""
    fi
    NVDEC_MONITOR_PID=""

    python3 - "$csv" "$OUT_HOST/${backend}_nvdec_summary.txt" <<'PY'
import csv
import statistics
import sys
from collections import defaultdict

csv_path, summary_path = sys.argv[1:]
values = defaultdict(list)
with open(csv_path, newline="", encoding="utf-8") as source:
    for row in csv.DictReader(source, skipinitialspace=True):
        try:
            values[row["gpu"].strip()].append(float(row["decoder_utilization_pct"]))
        except (KeyError, ValueError):
            continue
with open(summary_path, "w", encoding="utf-8") as destination:
    destination.write("NVDEC decoder utilization during measured benchmark (%)\n")
    for gpu, samples in sorted(values.items()):
        destination.write(
            f"GPU {gpu}: mean={statistics.mean(samples):.2f}% "
            f"max={max(samples):.2f}% min={min(samples):.2f}% samples={len(samples)}\n"
        )
print(open(summary_path, encoding="utf-8").read(), end="")
PY
}

cpu_snapshot() { awk '/^cpu /{idle=$5+$6; t=0; for(i=2;i<=NF;i++) t+=$i; print idle, t}' /proc/stat; }

summarize() {  # $1=backend $2=label $3=concurrency $4=before $5=after $6=result_dir $7=nvdec_tag
    python3 - "$OUT_HOST" "$1" "$2" "$3" "$REPLICAS" "$4" "$5" "$(nproc)" "$6" "$7" <<'PY_SUMMARY'
import json, os, re, sys
out, backend, label, conc, replicas, before, after, cores, result_dir, tag = sys.argv[1:]
paths = [f"{result_dir}/{label}_r{i}-concurrency{conc}.json" for i in range(int(replicas))]
missing = [path for path in paths if not os.path.isfile(path)]
if missing:
    sys.exit("ERROR: benchmark result missing: " + ", ".join(missing) + "; inspect benchmark.log for client errors")
rows = [json.load(open(path)) for path in paths]
i0, t0 = map(float, before.split()); i1, t1 = map(float, after.split())
cpu = 100 * (1 - (i1 - i0) / (t1 - t0)) if t1 > t0 else 0.0
s = {
    "backend": backend, "replicas": int(replicas), "concurrency_per_replica": int(conc),
    "num_prompts_per_replica": rows[0]["num_prompts"],
    "completed": sum(r["completed"] for r in rows), "failed": sum(r.get("failed", 0) for r in rows),
    "request_throughput": sum(r["request_throughput"] for r in rows),
    "output_throughput": sum(r["output_throughput"] for r in rows),
    "mean_ttft_ms": sum(r["mean_ttft_ms"] for r in rows) / len(rows),
    "total_input_tokens": sum(r["total_input_tokens"] for r in rows),
    "total_output_tokens": sum(r["total_output_tokens"] for r in rows),
    "input_tokens_per_request": round(sum(r["total_input_tokens"] for r in rows) / max(sum(r["completed"] for r in rows), 1), 1),
    "output_tokens_per_request": round(sum(r["total_output_tokens"] for r in rows) / max(sum(r["completed"] for r in rows), 1), 1),
    "host_cpu_util_pct": round(cpu, 1), "host_cpu_busy_cores": round(cpu / 100 * int(cores), 1),
}
nvdec_path = f"{out}/{tag}_nvdec_summary.txt"
if os.path.isfile(nvdec_path):
    per_gpu = {}
    with open(nvdec_path, encoding="utf-8") as source:
        for line in source:
            match = re.match(r"GPU (\d+): mean=([\d.]+)% max=([\d.]+)%", line)
            if match:
                per_gpu[match.group(1)] = {"mean_pct": float(match.group(2)), "max_pct": float(match.group(3))}
    if per_gpu:
        s["nvdec_mean_util_pct"] = round(sum(x["mean_pct"] for x in per_gpu.values()) / len(per_gpu), 2)
        s["nvdec_max_util_pct"] = max(x["max_pct"] for x in per_gpu.values())
        s["nvdec_util_per_gpu"] = per_gpu
combined_path = f"{result_dir}/summary.json"
combined = {"backends": {}}
if os.path.isfile(combined_path):
    with open(combined_path, encoding="utf-8") as source:
        combined = json.load(source)
combined.setdefault("backends", {}).setdefault(backend, {})[conc] = s
with open(combined_path, "w", encoding="utf-8") as destination:
    json.dump(combined, destination, indent=2)
    destination.write("\n")
print(f"[{backend} c={conc}] req/s={s['request_throughput']:.2f} out_tok/s={s['output_throughput']:.0f} "
      f"in_tok/req={s['input_tokens_per_request']:.0f} out_tok/req={s['output_tokens_per_request']:.0f} "
      f"TTFT={s['mean_ttft_ms']:.0f}ms completed={s['completed']} failed={s['failed']} CPU={s['host_cpu_util_pct']}%")
PY_SUMMARY
}


compact_backend_outputs() {
    local backend="$1" file tag
    local benchmark_log="$OUT_HOST/benchmark.log"
    local server_log="$OUT_HOST/startup.log"
    local benchmark_logs=("$OUT_CTR/${backend}"*_bench_serve.log "$OUT_CTR"/*/"${backend}"*_bench_serve.log "$OUT_HOST/${backend}"_r*.client.log "$OUT_HOST/${backend}"_warmup_r*.client.log "$OUT_HOST"/*/"${backend}"*.client.log)
    local launchers=("$OUT_HOST/${backend}"_launch_gpu*.sh)
    local server_logs=("$OUT_HOST/${backend}"_server_gpu*.log)

    printf '\n===== %s benchmark =====\n' "$backend" >> "$benchmark_log"
    for file in "${benchmark_logs[@]}"; do
        [ -f "$file" ] || continue
        printf '\n===== %s =====\n' "$(basename "$file")" >> "$benchmark_log"
        cat "$file" >> "$benchmark_log"
        rm -f "$file"
    done

    printf '\n===== %s server startup =====\n' "$backend" >> "$server_log"
    for file in "${launchers[@]}"; do
        [ -f "$file" ] || continue
        printf '\n===== %s (launch script) =====\n' "$(basename "$file")" >> "$server_log"
        cat "$file" >> "$server_log"
    done
    for file in "${server_logs[@]}"; do
        [ -f "$file" ] || continue
        printf '\n===== %s =====\n' "$(basename "$file")" >> "$server_log"
        cat "$file" >> "$server_log"
        rm -f "$file"
    done

    for file in "$OUT_HOST/${backend}"*_nvdec_summary.txt; do
        [ -f "$file" ] || continue
        tag="$(basename "$file" _nvdec_summary.txt)"
        printf '\n===== NVDEC utilization (%s) =====\n' "$tag" >> "$benchmark_log"
        cat "$file" >> "$benchmark_log"
    done

    for file in "$OUT_HOST/${backend}"*_c*_nvdec.csv; do
        [ -f "$file" ] || continue
        tag="$(basename "$file" _nvdec.csv)"
        python3 - "$backend" "${tag##*_c}" "$file" "$OUT_HOST/${tag}_cpu.csv" "$OUT_HOST/utilization.csv" <<'PYUTIL'
import csv
import os
import sys
from datetime import datetime

backend, conc, nvdec_path, cpu_path, out_path = sys.argv[1:]

def ts(text):
    return datetime.strptime(text.strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()

ticks = []
if os.path.exists(nvdec_path):
    with open(nvdec_path, newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source, skipinitialspace=True):
            try:
                t = ts(row["timestamp"])
                gpu = row["gpu"].strip()
                value = row["decoder_utilization_pct"].strip()
            except (KeyError, ValueError):
                continue
            if not ticks or t - ticks[-1][0] > 0.5:
                ticks.append([t, row["timestamp"].strip(), {}])
            ticks[-1][2][gpu] = value

cpu = []
if os.path.exists(cpu_path):
    with open(cpu_path, newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            try:
                cpu.append((ts(row["timestamp"]), row["timestamp"], row["cpu_util_pct"], row["cpu_busy_cores"]))
            except (KeyError, ValueError):
                continue

if not ticks:
    ticks = [[t, text, {}] for t, text, _, _ in cpu]

gpus = sorted({g for _, _, d in ticks for g in d}, key=int)
header = ["backend", "concurrency_per_replica", "timestamp", "cpu_util_pct", "cpu_busy_cores"] + [f"nvdec_gpu{g}_pct" for g in gpus]
write_header = not os.path.exists(out_path) or os.path.getsize(out_path) == 0
with open(out_path, "a", newline="", encoding="utf-8") as destination:
    writer = csv.writer(destination)
    if write_header:
        writer.writerow(header)
    for t, text, values in ticks:
        best = min(cpu, key=lambda c: abs(c[0] - t), default=None)
        match = best if best is not None and abs(best[0] - t) <= 0.6 else None
        writer.writerow([backend, conc, text, match[2] if match else "", match[3] if match else ""] + [values.get(g, "") for g in gpus])
PYUTIL
    done

    for file in "$OUT_HOST/${backend}"_c*_summary.json; do
        [ -f "$file" ] || continue
        tag="$(basename "$file" _summary.json)"
        python3 - "$OUT_HOST/summary.json" "$backend" "${tag##*_c}" "$file" "$OUT_HOST/${tag}_nvdec_summary.txt" <<'PYJSON'
import json
import os
import re
import sys

combined_path, backend, conc, source_path, nvdec_path = sys.argv[1:]
with open(combined_path, encoding="utf-8") as source:
    combined = json.load(source)
with open(source_path, encoding="utf-8") as source:
    entry = json.load(source)
if os.path.exists(nvdec_path):
    per_gpu = {}
    with open(nvdec_path, encoding="utf-8") as source:
        for line in source:
            m = re.match(r"GPU (\d+): mean=([\d.]+)% max=([\d.]+)%", line)
            if m:
                per_gpu[m.group(1)] = {"mean_pct": float(m.group(2)), "max_pct": float(m.group(3))}
    if per_gpu:
        entry["nvdec_mean_util_pct"] = round(sum(g["mean_pct"] for g in per_gpu.values()) / len(per_gpu), 2)
        entry["nvdec_max_util_pct"] = max(g["max_pct"] for g in per_gpu.values())
        entry["nvdec_util_per_gpu"] = per_gpu
combined["backends"].setdefault(backend, {})[conc] = entry
with open(combined_path, "w", encoding="utf-8") as destination:
    json.dump(combined, destination, indent=2)
    destination.write("\n")
PYJSON
    done

    # Remove all per-replica and intermediate files; leave the combined outputs.
    rm -f "$OUT_HOST/${backend}"*.json "$OUT_HOST/${backend}"*.log \
        "$OUT_HOST/${backend}"*.csv "$OUT_HOST/${backend}"*.txt \
        "$OUT_HOST/${backend}"_launch_gpu*.sh
}

echo "Replicas=$REPLICAS GPUs=$GPU_LIST frames=$FRAMES out=$OUTPUT_LEN conc/replica=$CONCURRENCY prompts/replica=$NUM_PROMPTS MPS=$USE_MPS"
echo "Results: $OUT_HOST"
start_mps
for backend in $BACKENDS; do
    CURRENT_BACKEND="$backend"
    start_servers "$backend"
    for index in "${!VIDEO_ARRAY[@]}"; do
        video="${VIDEO_ARRAY[$index]}"
        condition="${LABEL_ARRAY[$index]}"
        if [[ "${BATCH_MODE:-0}" == 1 ]]; then
            condition_host="$OUT_HOST/$condition"
            condition_ctr="$OUT_CTR/$condition"
        else
            condition_host="$OUT_HOST"
            condition_ctr="$OUT_CTR"
        fi
        mkdir -p "$condition_host"
        echo "===== backend=$backend condition=$condition video=$video ====="
        run_clients "${backend}_${condition}_warmup" 4 8 "$video" "$condition_ctr" "$condition_host" >/dev/null \
            || echo "warmup had failures for $condition (see logs)" >&2
        for idx in "${!CONC_LIST[@]}"; do
            conc="${CONC_LIST[$idx]}"
            n="${PROMPTS_LIST[$idx]}"
            tag="${backend}_${condition}_c${conc}"
            CURRENT_TAG="$tag"
            before=$(cpu_snapshot)
            start_nvdec_monitor "$tag"
            run_clients "${backend}_${condition}" "$conc" "$n" "$video" "$condition_ctr" "$condition_host" \
                || { echo "benchmark clients reported errors (condition=$condition concurrency=$conc)" >&2; exit 2; }
            stop_nvdec_monitor "$tag"
            after=$(cpu_snapshot)
            summarize "$backend" "${backend}_${condition}" "$conc" "$before" "$after" "$condition_host" "$tag"
            CURRENT_TAG=""
        done
    done
    stop_servers
    compact_backend_outputs "$backend"
    CURRENT_BACKEND=""
done
echo "Done: $OUT_HOST"
