#!/usr/bin/env bash
# Start / stop Qwen4-35B-A3B on the 4x RTX A4000, served with HTTPS on 0.0.0.0:8081 as
# lenovo-thinkstation.levelg.io.
#
#   ./freetoken-qwen4.sh start     start it (returns when it is really ready)
#   ./freetoken-qwen4.sh stop      stop it cleanly (add --force to escalate)
#   ./freetoken-qwen4.sh kill      SIGKILL a wedged rank, then reclaim /dev/shm
#   ./freetoken-qwen4.sh status    is it up, and what is it holding
#   ./freetoken-qwen4.sh logs      follow the log
#   ./freetoken-qwen4.sh test      send one request
#   ./freetoken-qwen4.sh bench-bw  measure PCIe and CPU bandwidth for --moe-strategy hybrid
#   ./freetoken-qwen4.sh print-cmd the ft serve command start would run, one argument per line
#
# The checkpoint is the in-house FP8-block quantization: routed and MTP experts in FP8 with one
# scale per 128x128 block, everything else bf16. Its 41 GB n-gram (PLE) table stays in the
# checkpoint files and is read per request (--ple-backend disk), so it costs no VRAM or RAM.
#
# TP 4 by default across the four A4000s: GDN and attention heads, the shared expert and every
# routed expert's intermediate dim (one 128-block of 512 per rank) are split per rank; the 2 KV
# heads are replicated across rank pairs. Each rank keeps a slice of every expert in its GPU cache
# and runs misses on its NUMA node's CPU executor (--moe-strategy hybrid splits them by the measured
# bandwidths, see bench-bw). The vision tower is head-sharded the same way at any TP; TEXT_ONLY=1
# serves the text model alone (--text-model-only). GPU pins the ranks to cards (comma-separated,
# entry i = rank i); empty uses every card. SPECULATIVE_MTP=1 drafts
# with the checkpoint's MTP head at any TP (every rank commits rank 0's drafts).

set -uo pipefail

FT_DIR="${FT_DIR:-$HOME/FreeToken-qwen4}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-FP8B}"
MODEL_LABEL="${MODEL_LABEL:-Qwen4-35B-A3B FP8B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen4-35B-A3B}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8081}"
SSL_CERTFILE="${SSL_CERTFILE:-/etc/ssl/levelg.io/fullchain.pem}"
SSL_KEYFILE="${SSL_KEYFILE:-/etc/ssl/levelg.io/privkey.pem}"
TLS_SERVER_NAME="${TLS_SERVER_NAME:-lenovo-thinkstation.levelg.io}"
TP_SIZE="${TP_SIZE:-4}"
TEXT_ONLY="${TEXT_ONLY:-0}"
GPU="${GPU:-}"
MEMORY_RATIO="${MEMORY_RATIO:-0.92}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-4}"
MAX_PREFILL_LENGTH="${MAX_PREFILL_LENGTH:-4096}"
EXPERT_LOAD="${EXPERT_LOAD:-parallel}"
MOE_STRATEGY="${MOE_STRATEGY:-hybrid}"
MOE_CACHE_SIZE="${MOE_CACHE_SIZE:-}"
NUM_PAGES="${NUM_PAGES:-}"
# Per rank, ~10.6 KB of bf16 KV per token (one KV head and the indexer keys over the 10 sparse-attention
# layers). Measured on the four A4000s (2026-12-06, one stream / four streams aggregate):
#   332K tokens (ratio 0.88)  86 / 176 tok/s;  600K (0.92)  86 / 152 tok/s;  1M (0.92)  69 / 90 tok/s
# 600K keeps single-stream decode and gives the expert cache what the KV does not take.
KV_RESERVE_TOKENS="${KV_RESERVE_TOKENS-614400}"  # empty: no reserve
# The context the server advertises (/v1/models max_model_len) and admits: what the KV holds, not
# the checkpoint's 1M rope table, so clients size prompts to what fits. Empty: the model's own.
MAX_CONTEXT="${MAX_CONTEXT-$KV_RESERVE_TOKENS}"
# Ampere has no FP8 tensor cores: the indexer keys and KV stay bf16.
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"
INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE:-bfloat16}"
MAMBA_SSM_CACHE_DTYPE="${MAMBA_SSM_CACHE_DTYPE:-float32}"
PLE_BACKEND="${PLE_BACKEND:-disk}"
# report cached prompt tokens in usage, so clients (and the card gates) can see prefix reuse
CACHE_REPORT="${CACHE_REPORT:-1}"
SPECULATIVE_MTP="${SPECULATIVE_MTP:-0}"
SPECULATIVE_NUM_STEPS="${SPECULATIVE_NUM_STEPS:-3}"
LOG="${LOG:-/tmp/freetoken-qwen4.log}"
LOG_TO_STDOUT="${FREETOKEN_LOG_TO_STDOUT:-0}"
RDZV_PORT="${RDZV_PORT:-8082}"
PIDFILE="${PIDFILE:-/tmp/freetoken-qwen4.pid}"
START_TIMEOUT="${START_TIMEOUT:-2400}"

# nvcc rejects gcc newer than 15, and this host runs gcc 16.
export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:--ccbin /usr/bin/g++-15}"
export CXX="${CXX:-/usr/bin/g++-15}"
export CC="${CC:-/usr/bin/gcc-15}"

FT="$FT_DIR/.venv/bin/ft"

die() { echo "error: $*" >&2; exit 1; }

running_pid() {
    [ -f "$PIDFILE" ] || return 1
    local pid; pid=$(cat "$PIDFILE" 2>/dev/null) || return 1
    [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null || return 1
    echo "$pid"
}

# The TP ranks are multiprocessing.spawn children with no model path in their cmdline, detached
# into their own process group: find them by this checkout's interpreter and by the ports.
service_pids() {
    {
        pgrep -u "$(id -u)" -f "ft serve --model $MODEL" 2>/dev/null
        pgrep -u "$(id -u)" -f "^$FT_DIR/.venv/bin/python(3(\.[0-9]+)?)? -c from multiprocessing.spawn" 2>/dev/null
        ss -ltnp 2>/dev/null \
            | grep -E ":($PORT|$RDZV_PORT) " \
            | grep -oE 'pid=[0-9]+' | cut -d= -f2
    } | sort -un
}

# The ft serve argv for the current settings, in SERVE_CMD. Refuses settings FreeToken cannot load.
build_serve_cmd() {
    case "$TP_SIZE" in 1|2|4) ;; *) die "TP_SIZE=$TP_SIZE: Qwen4's 16 GDN key heads and 512-wide experts split over 1, 2 or 4 ranks" ;; esac
    local spec=()
    [ "$SPECULATIVE_MTP" = "1" ] && spec=(--speculative-algorithm mtp --speculative-num-steps "$SPECULATIVE_NUM_STEPS")
    local cache_geometry=()
    [ -n "$MOE_CACHE_SIZE" ] && cache_geometry+=(--moe-cache-size "$MOE_CACHE_SIZE")
    [ -n "$NUM_PAGES" ] && cache_geometry+=(--num-pages "$NUM_PAGES")
    [ -n "$KV_RESERVE_TOKENS" ] && cache_geometry+=(--kv-reserve-tokens "$KV_RESERVE_TOKENS")
    [ -n "$MAX_CONTEXT" ] && cache_geometry+=(--max-seq-len-override "$MAX_CONTEXT")
    local placement=()
    [ -n "$GPU" ] && placement+=(--gpu "$GPU")
    [ "$TEXT_ONLY" = "1" ] && placement+=(--text-model-only)
    SERVE_CMD=(
        "$FT" serve
        --model "$MODEL"
        --served-model-name "$SERVED_MODEL_NAME"
        --host "$HOST" --port "$PORT"
        --ssl-certfile "$SSL_CERTFILE"
        --ssl-keyfile "$SSL_KEYFILE"
        --tensor-parallel-size "$TP_SIZE"
        ${placement[@]+"${placement[@]}"}
        --dtype bfloat16
        --memory-ratio "$MEMORY_RATIO"
        --max-running-requests "$MAX_RUNNING_REQUESTS"
        --max-prefill-length "$MAX_PREFILL_LENGTH"
        --expert-load "$EXPERT_LOAD"
        --moe-strategy "$MOE_STRATEGY"
        --kv-cache-dtype "$KV_CACHE_DTYPE"
        --indexer-kv-dtype "$INDEXER_KV_DTYPE"
        --mamba-ssm-cache-dtype "$MAMBA_SSM_CACHE_DTYPE"
        --ple-backend "$PLE_BACKEND"
        ${cache_geometry[@]+"${cache_geometry[@]}"}
        ${spec[@]+"${spec[@]}"}
    )
    [ "$CACHE_REPORT" = "1" ] && SERVE_CMD+=(--enable-cache-report)
}

cmd_print_cmd() {
    build_serve_cmd || exit 1
    printf '%s\n' "${SERVE_CMD[@]}"
}

cmd_start() {
    # settings FreeToken cannot load are refused before anything is touched
    build_serve_cmd || exit 1
    [ -x "$FT" ] || die "no ft binary at $FT (run: cd $FT_DIR && uv venv && uv pip install -e '.[accel]')"
    [ -f "$MODEL/config.json" ] || die "no checkpoint at $MODEL"
    [ -r "$SSL_CERTFILE" ] || die "TLS certificate is not readable: $SSL_CERTFILE"
    [ -r "$SSL_KEYFILE" ] || die "TLS private key is not readable: $SSL_KEYFILE"
    if running_pid >/dev/null; then
        echo "already running (pid $(running_pid)) on $HOST:$PORT"; return 0
    fi
    if ss -ltn 2>/dev/null | grep -q ":$PORT "; then
        die "port $PORT is already in use -- every inference service on this host shares it, so stop the other one first"
    fi
    # The previous run's ranks hold the rendezvous port while they tear down; starting into
    # that window fails every rank with EADDRINUSE after the load has begun.
    local waited=0
    while ss -ltn 2>/dev/null | grep -q ":$RDZV_PORT "; do
        [ "$waited" -eq 0 ] && echo -n "waiting for the TP rendezvous port $RDZV_PORT to be released"
        [ "$waited" -ge 60 ] && { echo; die "port $RDZV_PORT still held after 60s -- a previous rank is stuck; try '$0 kill'"; }
        sleep 2; waited=$((waited + 2)); printf '.'
    done
    [ "$waited" -gt 0 ] && echo " ok"

    echo "starting $MODEL_LABEL with HTTPS on $HOST:$PORT (TP $TP_SIZE${GPU:+ on GPU $GPU}, moe $MOE_STRATEGY, memory-ratio $MEMORY_RATIO$([ "$SPECULATIVE_MTP" = "1" ] && echo ", MTP x$SPECULATIVE_NUM_STEPS"))"
    : > "$LOG"
    cd "$FT_DIR" || die "cannot cd to $FT_DIR"
    if [ "$LOG_TO_STDOUT" = "1" ]; then
        setsid "${SERVE_CMD[@]}" > >(tee -a "$LOG") 2>&1 < /dev/null &
    else
        setsid "${SERVE_CMD[@]}" >> "$LOG" 2>&1 < /dev/null &
    fi
    echo $! > "$PIDFILE"

    # The HTTP frontend binds before the model loads, so /v1/models answers while generation
    # would still fail; the log line is the honest readiness signal.
    echo "loading -- follow it with: $0 logs"
    waited=0
    while [ "$waited" -lt "$START_TIMEOUT" ]; do
        if grep -aq "ready to serve" "$LOG"; then
            echo
            echo "ready with HTTPS on $HOST:$PORT after ${waited}s"
            return 0
        fi
        if grep -aqE "Traceback|OutOfMemoryError|cannot be restarted" "$LOG"; then
            echo; echo "startup FAILED -- last lines:" >&2
            grep -aE "Error|OutOfMemory|assert" "$LOG" | tail -3 >&2
            echo "hint: an OOM during CUDA-graph capture means MEMORY_RATIO is too high." >&2
            cmd_stop >/dev/null 2>&1
            return 1
        fi
        sleep 10; waited=$((waited + 10))
        printf '.'
    done
    echo; die "still not ready after ${START_TIMEOUT}s -- see $LOG"
}

cmd_stop() {
    # SIGTERM first: a SIGKILL'd rank leaves its cudaHostRegister'd host banks behind as ownerless Shmem.
    local pids; pids=$(service_pids)
    [ -n "$pids" ] && kill -TERM $pids 2>/dev/null
    echo -n "stopping"
    for _ in $(seq 1 30); do
        [ -z "$(service_pids)" ] && break
        sleep 2; printf '.'
    done
    echo
    rm -f "$PIDFILE"
    if [ -n "$(service_pids)" ]; then
        if [ "${1:-}" = "--force" ]; then
            echo "still running after 60s -- forcing" >&2
            cmd_kill
            return $?
        fi
        echo "warning: something is still running. Use '$0 kill' to force." >&2
        return 1
    fi
    for _ in $(seq 1 15); do
        ss -ltn 2>/dev/null | grep -q ":$RDZV_PORT " || break
        sleep 1
    done
    echo "stopped"
}

# SIGKILL, then reclaim the /dev/shm segments only this user's ranks leave behind, once none is alive.
cmd_kill() {
    echo "SIGKILL -- the pinned host banks will be reclaimed by hand below" >&2
    local pids; pids=$(service_pids)
    [ -n "$pids" ] && kill -KILL $pids 2>/dev/null
    for _ in $(seq 1 15); do
        [ -z "$(service_pids)" ] && break
        sleep 1
    done
    rm -f "$PIDFILE"
    if [ -n "$(service_pids)" ]; then
        echo "error: processes survived SIGKILL -- they are in uninterruptible sleep (D)." >&2
        return 1
    fi
    local before after
    before=$(awk '/^Shmem:/{print $2}' /proc/meminfo)
    find /dev/shm -maxdepth 1 \( -name 'freetoken*' -o -name 'ft_*' -o -name 'torch_*' \) \
        -user "$(id -un)" -delete 2>/dev/null
    ipcs -m | awk -v me="$(id -u)" '$3==me && $6==0 {print $2}' \
        | xargs -r -n1 ipcrm -m 2>/dev/null
    # The kernel returns the pages asynchronously: wait for the figure to stop falling.
    after=$before
    local tick=0 now
    while [ "$tick" -lt 10 ]; do
        sleep 1
        tick=$((tick + 1))
        now=$(awk '/^Shmem:/{print $2}' /proc/meminfo)
        if [ "$tick" -gt 2 ] && [ "$now" -ge "$after" ]; then
            after=$now
            break
        fi
        after=$now
    done
    echo "killed; Shmem $((before/1024/1024)) GiB -> $((after/1024/1024)) GiB"
}

cmd_status() {
    if grep -aq "ready to serve" "$LOG" 2>/dev/null \
        && curl -sf -m 5 --noproxy '*' \
            --resolve "$TLS_SERVER_NAME:$PORT:127.0.0.1" -o /dev/null \
            "https://$TLS_SERVER_NAME:$PORT/v1/models"; then
        echo "HTTPS UP on $HOST:$PORT"
    elif running_pid >/dev/null; then
        echo "LOADING (pid $(running_pid)) -- not ready yet"
        tail -c 300 "$LOG" 2>/dev/null | tr '\r' '\n' | grep -a . | tail -1
    else
        echo "DOWN"
    fi
    echo
    nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
               --format=csv,noheader 2>/dev/null | sed 's/^/  gpu /'
    free -g | sed -n '2p' | awk '{printf "  host ram: %s GiB used, %s GiB available of %s GiB\n", $3, $7, $2}'
}

cmd_logs() { tail -f "$LOG"; }

cmd_test() {
    curl -sf -m 300 --noproxy '*' \
        --resolve "$TLS_SERVER_NAME:$PORT:127.0.0.1" \
        "https://$TLS_SERVER_NAME:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -d '{"model":"'"$SERVED_MODEL_NAME"'",
             "messages":[{"role":"user","content":"Say hello in one short sentence."}],
             "max_tokens":64,
             "chat_template_kwargs":{"reasoning_effort":"off"}}' \
    && echo
}

cmd_bench_bw() {
    # one profile per GPU, benched as its rank serves: the TP-local expert slice, that rank's NUMA
    # node and CPU-executor thread count (BENCH_CPU_THREADS, the engine's worker count per rank)
    [ -x "$FT" ] || die "no ft binary at $FT"
    cd "$FT_DIR" || die "cannot cd to $FT_DIR"
    local gpus=() node
    if [ -n "$GPU" ]; then IFS=, read -r -a gpus <<< "$GPU"; else for ((i = 0; i < TP_SIZE; i++)); do gpus+=("$i"); done; fi
    for g in "${gpus[@]}"; do
        node=$(cat "/sys/bus/pci/devices/$(nvidia-smi -i "$g" --query-gpu=pci.bus_id --format=csv,noheader | tr 'A-F' 'a-f' | sed 's/^0000\(....\)/\1/')/numa_node" 2>/dev/null || echo -1)
        echo "== GPU $g (NUMA node $node)"
        if [ "$node" -ge 0 ] 2>/dev/null; then
            numactl --cpunodebind="$node" --membind="$node" "$FT" bench bw --model "$MODEL" --gpu "$g" --tensor-parallel-size "$TP_SIZE" --cpu-threads "${BENCH_CPU_THREADS:-9}"
        else
            "$FT" bench bw --model "$MODEL" --gpu "$g" --tensor-parallel-size "$TP_SIZE" --cpu-threads "${BENCH_CPU_THREADS:-9}"
        fi
    done
}

case "${1:-}" in
    start)    cmd_start ;;
    stop)     cmd_stop "${2:-}" ;;
    kill)     cmd_kill ;;
    restart)  cmd_stop; cmd_start ;;
    status)   cmd_status ;;
    logs)     cmd_logs ;;
    test)     cmd_test ;;
    bench-bw) cmd_bench_bw ;;
    print-cmd) cmd_print_cmd ;;
    *) echo "usage: $0 {start|stop [--force]|kill|restart|status|logs|test|bench-bw|print-cmd}"; exit 2 ;;
esac
