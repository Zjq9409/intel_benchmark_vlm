#!/bin/bash
set -Eeuo pipefail

# Print suggested next parameters from a failed startup.log; never changes settings.
suggest_oom_fix() {
    local log="$1" next="" api="${API_SERVER_COUNT:-2}" mm="${MM_IPC_GB:-2}" dec="${HW_DECODERS:-2}"
    [[ -f "$log" ]] || return 0
    if grep -qE 'reserves .* available for the KV cache|larger than the available KV cache' "$log"; then
        if (( api > 1 )); then next="API_SERVER_COUNT=1"
        elif awk -v m="$mm" 'BEGIN{exit !(m>1)}'; then next="MM_IPC_GB=1"
        elif awk -v m="$mm" 'BEGIN{exit !(m>0.25)}'; then next="MM_IPC_GB=0.25"
        elif (( dec > 1 )); then next="HW_DECODERS=1"
        else next="MAX_MODEL_LEN=$(( ${MAX_MODEL_LEN:-16384} / 2 )) (or lower MAX_NUM_SEQS)"
        fi
        echo "HINT: PyNv reservation exceeds KV cache memory. Next try: $next" >&2
    elif grep -qiE 'out of memory|OutOfMemory' "$log"; then
        echo "HINT: OOM, possibly during CUDA graph capture. Try lowering GPU_MEM_UTIL (e.g. 0.94)." >&2
    else
        return 0
    fi
    echo "HINT: keep PyNv and OpenCV on the same parameters; see README." >&2
}

if [[ "${1:-}" == -h || "${1:-}" == --help || "${1:-}" == help ]]; then
    cat <<'HELP'
Video benchmark runner

Usage:
  bash run_blog_benchmark.sh [replicas] [cores|auto] [backend] [codec] [resolution]
  bash run_blog_benchmark.sh --matrix
  bash run_blog_benchmark.sh -h | --help

Single configuration (arguments are positional):
  replicas     Number of model replicas. Each replica uses TP_SIZE GPUs.
  cores        'auto' keeps the container CPU set; a number N selects CPUs 0..N-1.
  backend      both | opencv | pynvvideocodec
  codec        both | h264 | h265
  resolution   all | 720p | 1080p | 2k (1440p)

Matrix mode:
  Tests available total-GPU sizes from 1, 2, 4, 8, skipping sizes not
  divisible by TP_SIZE. Runs host_all by default.
  RUN_GOLD6530=1 additionally runs the simulated Gold 6530 CPU profile.
  DRY_RUN=1 previews combinations without starting vLLM.
  GOLD6530_SOCKETS=1 selects one socket for that optional profile (default: 2).

Configuration comes from benchmark_config.sh; environment variables override it:
  MODEL_NAME MODEL_SRC MODEL_HOST_DIR TP_SIZE QUANT MAX_MODEL_LEN MAX_NUM_SEQS
  GPU_MEM_UTIL API_SERVER_COUNT HW_DECODERS MM_IPC_GB CONCURRENCY NUM_PROMPTS
  FRAMES OUTPUT_LEN USE_MPS BASE_PORT VLLM_CONTAINER
  DURATIONS  video lengths in seconds, any of 10 30 60 (default: 30), e.g. DURATIONS="10 30"
  GPU_LIST (single-config only), CPUSET, CPU_PROFILE, MATRIX_ROOT, RUN_GOLD6530

Examples:
  # One TP=2 replica on GPUs 0,1; both backends, H.265, 1080p
  MODEL_NAME=Qwen3.6-27B TP_SIZE=2 GPU_LIST=0,1 \
    bash run_blog_benchmark.sh 1 auto both h265 1080p

  # Full GPU/CPU matrix, using settings from benchmark_config.sh
  bash run_blog_benchmark.sh --matrix

  # Preview matrix combinations only
  DRY_RUN=1 bash run_blog_benchmark.sh --matrix

Results and logs are under performance_benchmark/video/blog_repro/. Directory
names include model and TP size. On failure, the terminal shows the failing
configuration, log paths, and log tails.
HELP
    exit 0
fi

if [[ -z "${RUN_BENCHMARK_E2E_OWNER_PID:-}" ]]; then
    export RUN_BENCHMARK_E2E_OWNER_PID=$$
    SECONDS=0
fi
finish_with_elapsed_time() {
    local exit_code=$?
    trap - EXIT
    if declare -F restore_cpuset >/dev/null; then
        restore_cpuset
    fi
    if [[ "${RUN_BENCHMARK_E2E_OWNER_PID:-}" != "$$" ]]; then
        trap - EXIT
        return 0
    fi
    local elapsed=$SECONDS hours minutes seconds
    hours=$((elapsed / 3600))
    minutes=$(((elapsed % 3600) / 60))
    seconds=$((elapsed % 60))
    printf 'End-to-end runtime: %02d:%02d:%02d (%d seconds)\n' \
        "$hours" "$minutes" "$seconds" "$elapsed"
    exit "$exit_code"
}
if [[ "${RUN_BENCHMARK_E2E_OWNER_PID:-}" == "$$" ]]; then
    trap finish_with_elapsed_time EXIT
fi

# Run codec x resolution x duration independently; append all results to one JSON.
# Usage: run_blog_benchmark.sh [replicas] [cores|auto] [backend] [codec] [resolution]
# CPUSET can override affinity; CPU_PROFILE labels the result. CORES=auto preserves
# the container's existing cpuset (normally all host logical CPUs).

SCRIPT_DIR="$(cd "$(dirname "$(realpath "$0")")" && pwd)"
CONFIG_FILE="${BENCHMARK_CONFIG:-$SCRIPT_DIR/benchmark_config.sh}"
[[ -r "$CONFIG_FILE" ]] || { echo "Cannot read benchmark config: $CONFIG_FILE" >&2; exit 1; }
set -a
source "$CONFIG_FILE"
set +a
[[ "$TP_SIZE" =~ ^[1-9][0-9]*$ ]] || { echo "TP_SIZE must be a positive integer" >&2; exit 1; }


# Matrix mode replaces the former run_all_test.sh entrypoint.
if [[ "${1:-}" == --matrix || "${1:-}" == matrix ]]; then
if [[ -n "${GPU_LIST:-}" ]]; then
    echo "Unset GPU_LIST for matrix mode; GPU counts vary per run" >&2
    exit 1
fi
CONTAINER="${VLLM_CONTAINER:-vllm-video-nv}"
if nvidia-smi -L >/dev/null 2>&1; then
    GPU_TOTAL="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
    GPU_MODEL_TAG="$(nvidia-smi --query-gpu=name --format=csv,noheader | sort -u | sed -E 's/^NVIDIA GeForce RTX //; s/^NVIDIA //; s/[[:space:]]+//g; s/[^[:alnum:]_-]//g' | paste -sd- -)"
else
    # Intel XPU：GPU_TOTAL / GPU_MODEL_TAG 可用环境变量覆盖，否则取 xpu-smi。
    GPU_TOTAL="${GPU_TOTAL:-$(xpu-smi discovery 2>/dev/null | grep -c 'Device ID')}"
    GPU_MODEL_TAG="${GPU_MODEL_TAG:-XPU}"
fi
GPU_MODEL_TAG="${GPU_MODEL_TAG:-GPU}"
GPU_COUNTS=(1 2 4 8)
# 矩阵后端：BACKEND 优先；无 NVIDIA（XPU）时默认只跑 opencv。
if nvidia-smi -L >/dev/null 2>&1; then MATRIX_BACKEND="${BACKEND:-both}"; else MATRIX_BACKEND="${BACKEND:-opencv}"; fi
GOLD6530_SOCKETS="${GOLD6530_SOCKETS:-2}"
RUN_GOLD6530="${RUN_GOLD6530:-0}"
MODEL_TAG="${MODEL_NAME//\//_}"
MATRIX_ROOT="${MATRIX_ROOT:-$SCRIPT_DIR/blog_repro/$(date +%Y%m%d_%H%M%S)_${MODEL_TAG}_tp${TP_SIZE}_${GPU_MODEL_TAG}}"
mkdir -p "$MATRIX_ROOT"

if [[ "$RUN_GOLD6530" != 0 && "$RUN_GOLD6530" != 1 ]]; then
    echo "RUN_GOLD6530 must be 0 or 1" >&2
    exit 1
fi
if [[ "$RUN_GOLD6530" == 1 && "$GOLD6530_SOCKETS" != 1 && "$GOLD6530_SOCKETS" != 2 ]]; then
    echo "GOLD6530_SOCKETS must be 1 or 2" >&2
    exit 1
fi

# Select 32 physical cores per simulated socket, balanced by NUMA node, and include
# both SMT siblings for each core. This avoids treating 128 leading logical IDs as
# 64 physical cores, which would be false on this host's CPU numbering.
gold6530_cpuset() {
    python3 - "$1" <<'PYCPU'
import glob, os, sys
from collections import defaultdict
socket_count = int(sys.argv[1])
cores = defaultdict(lambda: defaultdict(dict))
for path in glob.glob("/sys/devices/system/cpu/cpu[0-9]*"):
    cpu = int(path.rsplit("cpu", 1)[1])
    topo = os.path.join(path, "topology")
    with open(os.path.join(topo, "physical_package_id"), encoding="utf-8") as f: socket = int(f.read())
    with open(os.path.join(topo, "core_id"), encoding="utf-8") as f: core = int(f.read())
    nodes = glob.glob(os.path.join(path, "node[0-9]*"))
    node = int(nodes[0].rsplit("node", 1)[1]) if nodes else 0
    text = open(os.path.join(topo, "thread_siblings_list"), encoding="utf-8").read().strip()
    siblings = []
    for part in text.split(","):
        bounds = [int(value) for value in part.split("-", 1)]
        siblings.extend(range(bounds[0], bounds[-1] + 1))
    cores[socket][node][core] = siblings
sockets = sorted(cores)
if len(sockets) < socket_count:
    raise SystemExit(f"Host has {len(sockets)} sockets; cannot simulate {socket_count}")
selected = []
for socket in sockets[:socket_count]:
    by_node = {node: sorted(items.values(), key=lambda ids: ids[0]) for node, items in cores[socket].items()}
    offsets = {node: 0 for node in by_node}
    chosen = 0
    while chosen < 32:
        progress = False
        for node in sorted(by_node):
            index = offsets[node]
            if index < len(by_node[node]) and chosen < 32:
                siblings = by_node[node][index]
                if len(siblings) != 2:
                    raise SystemExit(f"Expected SMT2; found {len(siblings)} threads for a core")
                selected.extend(siblings)
                offsets[node] += 1
                chosen += 1
                progress = True
        if not progress and chosen < 32:
            raise SystemExit(f"Socket {socket} has fewer than 32 physical cores")
def compact(values):
    values = sorted(set(values))
    ranges = []
    start = previous = values[0]
    for value in values[1:]:
        if value == previous + 1:
            previous = value
        else:
            ranges.append((start, previous))
            start = previous = value
    ranges.append((start, previous))
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in ranges)
print(compact(selected))
PYCPU
}

PROFILES=(host_all)
GOLD6530_CPUSET=""
if [[ "$RUN_GOLD6530" == 1 ]]; then
    GOLD6530_CPUSET="$(gold6530_cpuset "$GOLD6530_SOCKETS")"
    PROFILES+=(gold6530)
fi
ORIGINAL_CPUSET="$(docker inspect --format '{{.HostConfig.CpusetCpus}}' "$CONTAINER")"
echo "Detected GPUs: $GPU_TOTAL"
echo "All-host CPUSET: ${ORIGINAL_CPUSET:-unrestricted}"
echo "CPU profiles=${PROFILES[*]}${GOLD6530_CPUSET:+; Gold6530 sockets=$GOLD6530_SOCKETS CPUSET=$GOLD6530_CPUSET}"
echo "Combined JSON: $MATRIX_ROOT/summary.json"

for profile in "${PROFILES[@]}"; do
    if [[ "$profile" == host_all ]]; then profile_cpuset=auto; else profile_cpuset="$GOLD6530_CPUSET"; fi
    for gpu_count in "${GPU_COUNTS[@]}"; do
        if (( gpu_count > GPU_TOTAL || gpu_count < TP_SIZE || gpu_count % TP_SIZE != 0 )); then continue; fi
        replicas=$((gpu_count / TP_SIZE))
        echo "===== CPU profile=$profile GPUs=$gpu_count TP=$TP_SIZE replicas=$replicas ====="
        if [[ "${DRY_RUN:-0}" == 1 ]]; then
            echo "DRY_RUN: CPU_PROFILE=$profile CPUSET=$profile_cpuset GPUs=$gpu_count TP_SIZE=$TP_SIZE REPLICAS=$replicas CODEC=both RESOLUTION=all"
            continue
        fi
            if ! CPU_PROFILE="$profile" CPUSET="$profile_cpuset" MATRIX_ROOT="$MATRIX_ROOT" \
            bash "$SCRIPT_DIR/run_blog_benchmark.sh" "$replicas" auto "$MATRIX_BACKEND" both all; then
                echo "ERROR: matrix configuration failed (model=$MODEL_NAME TP=$TP_SIZE GPUs=$gpu_count CPU=$profile)." >&2
                echo "Logs and partial results: $MATRIX_ROOT/${profile}_${MODEL_TAG}_${gpu_count}gpu_tp${TP_SIZE}" >&2
                exit 2
            fi
    done
done
echo "Complete: $MATRIX_ROOT/summary.json"
    exit 0
fi
CONTAINER="${VLLM_CONTAINER:-vllm-video-nv}"
REPLICAS="${1:-${REPLICAS:-$((TP_SIZE <= 8 ? 8 / TP_SIZE : 1))}}"
CORES="${2:-${CORES:-auto}}"
BACKEND="${3:-${BACKEND:-both}}"
CODEC="${4:-${CODEC:-both}}"
RESOLUTION="${5:-${RESOLUTION:-all}}"
CPU_PROFILE="${CPU_PROFILE:-$CORES}"
DURATIONS="${DURATIONS:-30}"
CPUSET="${CPUSET:-auto}"
GPU_LIST="${GPU_LIST:-}"
MATRIX_ROOT="${MATRIX_ROOT:-}"

ORIG_CPUSET="$(docker inspect --format '{{.HostConfig.CpusetCpus}}' "$CONTAINER")"
restore_cpuset() {
    if [ -n "$ORIG_CPUSET" ]; then
        docker update --cpuset-cpus "$ORIG_CPUSET" "$CONTAINER" >/dev/null 2>&1 || true
    fi
}

VIDEO_DIR="/llm/performance_benchmark/video/videos_captioning"
case "$RESOLUTION" in
    all|both) RESOLUTION_LIST=(720p 1080p 1440p) ;;
    720p) RESOLUTION_LIST=(720p) ;;
    1080p) RESOLUTION_LIST=(1080p) ;;
    2k|2K|1440p|1440) RESOLUTION_LIST=(1440p) ;;
    *) echo "RESOLUTION must be 720p, 1080p, 2k, or all: $RESOLUTION" >&2; exit 1 ;;
esac
case "$CODEC" in
    h264|264) CODEC_LIST=(h264) ;;
    h265|265) CODEC_LIST=(h265) ;;
    both|mixed) CODEC_LIST=(h264 h265) ;;
    *) echo "CODEC must be h264, h265, or both: $CODEC" >&2; exit 1 ;;
esac
case "$BACKEND" in
    opencv) BACKENDS="opencv" ;;
    pynv|pynvvideocodec) BACKENDS="pynvvideocodec" ;;
    both) BACKENDS="pynvvideocodec opencv" ;;
    *) echo "BACKEND must be opencv, pynvvideocodec, or both: $BACKEND" >&2; exit 1 ;;
esac
[[ "$REPLICAS" =~ ^[1-9][0-9]*$ ]] || { echo "REPLICAS must be positive" >&2; exit 1; }
if [ "$CORES" != auto ] && [[ ! "$CORES" =~ ^[1-9][0-9]*$ ]]; then
    echo "CORES must be auto or a positive logical-CPU count" >&2
    exit 1
fi

if [ "$CPUSET" = auto ]; then
    if [ "$CORES" = auto ]; then EFFECTIVE_CPUSET="$ORIG_CPUSET"; else EFFECTIVE_CPUSET="0-$((CORES - 1))"; fi
else
    EFFECTIVE_CPUSET="$CPUSET"
fi
if [ -n "$EFFECTIVE_CPUSET" ] && [ "$EFFECTIVE_CPUSET" != "$ORIG_CPUSET" ]; then
    docker update --cpuset-cpus "$EFFECTIVE_CPUSET" "$CONTAINER" >/dev/null
fi
LOGICAL_CPUS="$(python3 - "$EFFECTIVE_CPUSET" <<'PYCPU'
import sys
spec = sys.argv[1]
count = 0
for part in spec.split(",") if spec else []:
    bounds = [int(value) for value in part.split("-", 1)]
    count += bounds[-1] - bounds[0] + 1
print(count)
PYCPU
)"
[ "$LOGICAL_CPUS" -gt 0 ] || LOGICAL_CPUS="$(nproc --all)"
GPU_COUNT=$((REPLICAS * TP_SIZE))
[ -n "$GPU_LIST" ] || GPU_LIST="$(seq -s, 0 $((GPU_COUNT - 1)))"
IFS=',' read -r -a GPU_ARRAY <<< "$GPU_LIST"
[ "${#GPU_ARRAY[@]}" -eq "$GPU_COUNT" ] || { echo "GPU_LIST must contain REPLICAS * TP_SIZE = $GPU_COUNT GPU IDs" >&2; exit 1; }
declare -A SEEN_GPU=()
for gpu in "${GPU_ARRAY[@]}"; do
    [[ "$gpu" =~ ^(0|[1-9][0-9]*)$ ]] || { echo "Invalid GPU index: $gpu" >&2; exit 1; }
    [[ -z "${SEEN_GPU[$gpu]:-}" ]] || { echo "Duplicate GPU index: $gpu" >&2; exit 1; }
    SEEN_GPU[$gpu]=1
done

RUN_TS="$(date +%Y%m%d_%H%M%S)"
MODEL_TAG="${MODEL_NAME//\//_}"
if nvidia-smi -L >/dev/null 2>&1; then
    GPU_MODEL_TAG="$(nvidia-smi --query-gpu=name --format=csv,noheader -i "${GPU_ARRAY[0]}" | head -n 1 | sed -E 's/^NVIDIA GeForce RTX //; s/^NVIDIA //; s/[[:space:]]+//g; s/[^[:alnum:]_-]//g')"
else
    GPU_MODEL_TAG="${GPU_MODEL_TAG:-XPU}"
fi
GPU_MODEL_TAG="${GPU_MODEL_TAG:-GPU}"
if [ -n "$MATRIX_ROOT" ]; then
    MATRIX_ROOT="$(realpath -m "$MATRIX_ROOT")"
else
    MATRIX_ROOT="$SCRIPT_DIR/blog_repro/${RUN_TS}_${MODEL_TAG}_tp${TP_SIZE}_${GPU_MODEL_TAG}_${CPU_PROFILE}_${GPU_COUNT}gpu"
fi
MATRIX_ROOT_CTR="/llm/performance_benchmark/video/blog_repro/$(basename "$MATRIX_ROOT")"
RUN_ROOT_HOST="$MATRIX_ROOT/${CPU_PROFILE}_${MODEL_TAG}_${GPU_COUNT}gpu_tp${TP_SIZE}"
RUN_ROOT_CTR="$MATRIX_ROOT_CTR/${CPU_PROFILE}_${MODEL_TAG}_${GPU_COUNT}gpu_tp${TP_SIZE}"
mkdir -p "$RUN_ROOT_HOST"
SUMMARY_JSON="$MATRIX_ROOT/summary.json"

# Create once for run_all_test; subsequent GPU/CPU configurations append to it.
python3 - "$SUMMARY_JSON" "$REPLICAS" "$BACKENDS" "$CPU_PROFILE" "${EFFECTIVE_CPUSET:-all}" "$LOGICAL_CPUS" "$GPU_LIST" "$MODEL_NAME" "$TP_SIZE" <<'PYINIT'
import json, os, sys
path, replicas, backends, profile, cpuset, logical_cpus, gpus, model, tp = sys.argv[1:]
summary = {"configurations": [], "results": []}
if os.path.isfile(path):
    with open(path, encoding="utf-8") as source:
        summary = json.load(source)
config = {
    "replicas": int(replicas), "gpu_list": [int(gpu) for gpu in gpus.split(",")],
    "model_name": model, "tensor_parallel_size": int(tp), "gpu_count": len(gpus.split(",")),
    "backends": backends.split(), "cpu_profile": profile,
    "cpuset_cpus": cpuset, "logical_cpus": int(logical_cpus),
    "cpu_metrics_scope": "host_global_proc_stat",
}
if config not in summary["configurations"]:
    summary["configurations"].append(config)
with open(path, "w", encoding="utf-8") as destination:
    json.dump(summary, destination, indent=2)
    destination.write("\n")
PYINIT

echo "GPU replicas=$REPLICAS ($GPU_LIST), CPU profile=$CPU_PROFILE, cpuset=${EFFECTIVE_CPUSET:-all} ($LOGICAL_CPUS logical CPUs)"
echo "Backend(s)=$BACKENDS Codec(s)=${CODEC_LIST[*]} Resolution(s)=${RESOLUTION_LIST[*]}"
echo "Aggregate JSON: $SUMMARY_JSON"

read -r -a DURATION_LIST <<< "${DURATIONS//,/ }"
for duration in "${DURATION_LIST[@]}"; do
    [[ "$duration" =~ ^(10|30|60)$ ]] || { echo "DURATIONS must be a list of 10, 30, 60: $DURATIONS" >&2; exit 1; }
done
VIDEO_BATCH=()
LABEL_BATCH=()
for codec in "${CODEC_LIST[@]}"; do
    for resolution in "${RESOLUTION_LIST[@]}"; do
        for duration in "${DURATION_LIST[@]}"; do
            VIDEO_FILE="$VIDEO_DIR/bears_${resolution}_${codec}_${duration}s_4M.mp4"
            VIDEO_BATCH+=("$VIDEO_FILE")
            LABEL_BATCH+=("${codec}_${resolution}_${duration}s")
        done
    done
done

echo "Starting ${#VIDEO_BATCH[@]} video conditions; vLLM stays loaded once per backend."
if ! MODEL_NAME="$MODEL_NAME" MODEL_SRC="${MODEL_SRC:-/DISK0/weights/$MODEL_NAME}" \
    REPLICAS="$REPLICAS" GPU_LIST="$GPU_LIST" TP_SIZE="$TP_SIZE" \
    MATRIX_RUN_ROOT_HOST="$RUN_ROOT_HOST" MATRIX_RUN_ROOT_CTR="$RUN_ROOT_CTR" \
    QUANT="${QUANT:-fp8}" MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}" \
    MAX_NUM_SEQS="${MAX_NUM_SEQS:-120}" GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.92}" \
    API_SERVER_COUNT="${API_SERVER_COUNT:-2}" HW_DECODERS="${HW_DECODERS:-2}" \
    MM_IPC_GB="${MM_IPC_GB:-2}" CONCURRENCY="${CONCURRENCY:-32}" NUM_PROMPTS="${NUM_PROMPTS:-100}" \
    VIDEO_FILES="${VIDEO_BATCH[*]}" RUN_LABELS="${LABEL_BATCH[*]}" BATCH_MODE=1 \
    BACKENDS="$BACKENDS" FRAMES="${FRAMES:-16}" OUTPUT_LEN="${OUTPUT_LEN:-100}" \
    USE_MPS="${USE_MPS:-1}" RUN_LABEL=batch CPU_PROFILE="$CPU_PROFILE" \
    CPUSET_CPUS="${EFFECTIVE_CPUSET:-all}" bash "$SCRIPT_DIR/repro_blog_pynvvideocodec.sh"; then
    echo "ERROR: benchmark batch failed (model=$MODEL_NAME TP=$TP_SIZE CPU=$CPU_PROFILE)." >&2
    echo "Detailed logs: $RUN_ROOT_HOST/startup.log and condition subdirectories under $RUN_ROOT_HOST" >&2
    suggest_oom_fix "$RUN_ROOT_HOST/startup.log"
    exit 2
fi

for index in "${!VIDEO_BATCH[@]}"; do
    RUN_LABEL="${LABEL_BATCH[$index]}"
    IFS='_' read -r codec resolution duration_label <<< "$RUN_LABEL"
    duration="${duration_label%s}"
    VIDEO_FILE="${VIDEO_BATCH[$index]}"
    python3 - "$SUMMARY_JSON" "$RUN_ROOT_HOST/$RUN_LABEL/summary.json" "$codec" "$resolution" "$duration" "$VIDEO_FILE" "$CPU_PROFILE" "$REPLICAS" "$GPU_LIST" "${EFFECTIVE_CPUSET:-all}" "$LOGICAL_CPUS" "$MODEL_NAME" "$TP_SIZE" <<'PYAPPEND'
import json, os, sys
summary_path, result_path, codec, resolution, duration, video, profile, replicas, gpus, cpuset, logical_cpus, model, tp = sys.argv[1:]
with open(summary_path, encoding="utf-8") as source:
    summary = json.load(source)
with open(result_path, encoding="utf-8") as source:
    result = json.load(source)
summary["results"].append({
    "codec": codec, "resolution": resolution, "duration_seconds": int(duration),
    "video_file": os.path.basename(video), "cpu_profile": profile,
    "replicas": int(replicas), "gpu_list": [int(gpu) for gpu in gpus.split(",")],
    "model_name": model, "tensor_parallel_size": int(tp), "gpu_count": len(gpus.split(",")),
    "cpuset_cpus": cpuset, "logical_cpus": int(logical_cpus),
    "cpu_metrics_scope": "host_global_proc_stat",
    "backends": result.get("backends", {}),
})
with open(summary_path, "w", encoding="utf-8") as destination:
    json.dump(summary, destination, indent=2)
    destination.write(chr(10))
PYAPPEND
    rm -f "$RUN_ROOT_HOST/$RUN_LABEL/summary.json" "$RUN_ROOT_HOST/$RUN_LABEL/run_info.json"
done
