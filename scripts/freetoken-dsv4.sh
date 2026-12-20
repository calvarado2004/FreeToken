#!/usr/bin/env bash
# Start / stop DeepSeek-V4-Flash-0731 on the 4x RTX A4000, served with HTTPS on
# 0.0.0.0:8081 as lenovo-thinkstation.levelg.io.
#
#   ./freetoken-dsv4.sh start     start it (returns when it is really ready)
#   ./freetoken-dsv4.sh stop      stop it cleanly (add --force to escalate)
#   ./freetoken-dsv4.sh kill      SIGKILL a wedged rank, then reclaim /dev/shm
#   ./freetoken-dsv4.sh status    is it up, and what is it holding
#   ./freetoken-dsv4.sh logs      follow the log
#   ./freetoken-dsv4.sh test      send one request
#
# Override any setting from the environment, e.g.
#   MEMORY_RATIO=0.88 ./freetoken-dsv4.sh start

set -uo pipefail

FT_DIR="${FT_DIR:-$HOME/FreeToken}"
MODEL="${MODEL:-$HOME/models/DeepSeek-V4-Flash-0731}"
MODEL_LABEL="${MODEL_LABEL:-DeepSeek-V4-Flash}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-$(basename "$MODEL")}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8081}"
SSL_CERTFILE="${SSL_CERTFILE:-/etc/ssl/levelg.io/fullchain.pem}"
SSL_KEYFILE="${SSL_KEYFILE:-/etc/ssl/levelg.io/privkey.pem}"
TLS_SERVER_NAME="${TLS_SERVER_NAME:-lenovo-thinkstation.levelg.io}"
TP_SIZE="${TP_SIZE:-4}"
MEMORY_RATIO="${MEMORY_RATIO:-0.90}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-1}"
MAX_PREFILL_LENGTH="${MAX_PREFILL_LENGTH:-2048}"
EXPERT_LOAD="${EXPERT_LOAD:-serial}"
MOE_HYBRID_FETCH_FRACTION="${MOE_HYBRID_FETCH_FRACTION:-}"
# MoE strategy (offload|hybrid|cpu|gpu); empty lets the engine pick from the benchbw profile.
MOE_STRATEGY="${MOE_STRATEGY:-}"
# Experimental cache-geometry pins.  Leave both unset for the proven auto-sized
# production geometry.  During a cache sweep, set both so changing MoE residency
# does not silently change KV capacity and confound the decode comparison.
MOE_CACHE_SIZE="${MOE_CACHE_SIZE:-}"
NUM_PAGES="${NUM_PAGES:-}"
# KV-token floor held back before --moe-cache-auto fills the GPU with experts (engine default 8192).
KV_RESERVE_TOKENS="${KV_RESERVE_TOKENS:-}"
# Sampling defaults for requests that set none (a request's own values win).
DEFAULT_TEMPERATURE="${DEFAULT_TEMPERATURE:-}"
DEFAULT_TOP_P="${DEFAULT_TOP_P:-}"
DEFAULT_TOP_K="${DEFAULT_TOP_K:-}"
# SPECULATIVE_DSPARK=0 turns OFF the checkpoint's dSpark drafter (the mtp.* stack).
# On by default: the draft/verify loop is wired, and dSpark is what the checkpoint was
# trained to decode with. It costs 9.5 GiB of host expert banks and a slice of the GPU
# slot cache. Set 0 to measure a plain-decode baseline -- the drafter's 3 MoE layers then
# disappear from the log's `layers=` count, which is the quickest way to tell which
# mode a run was in.
SPECULATIVE_DSPARK="${SPECULATIVE_DSPARK:-1}"
# SPECULATIVE_MTP=1 serves a GLM-5.3-Flash checkpoint's MTP layer (--speculative-mtp).
SPECULATIVE_MTP="${SPECULATIVE_MTP:-0}"
SPECULATIVE_MTP_STEPS="${SPECULATIVE_MTP_STEPS:-3}"
SPECULATIVE_MTP_THINKING_STEPS="${SPECULATIVE_MTP_THINKING_STEPS:-0}"
# Request-local circuit breaker: persistently weak drafts fall back to target-only decode.
# 0.60/32/64 is the measured Lenovo A/B setting; DSPARK_FALLBACK_ACCEPTANCE=0 disables it.
DSPARK_FALLBACK_ACCEPTANCE="${DSPARK_FALLBACK_ACCEPTANCE:-0.60}"
DSPARK_FALLBACK_MIN_DRAFTED="${DSPARK_FALLBACK_MIN_DRAFTED:-32}"
DSPARK_FALLBACK_STEPS="${DSPARK_FALLBACK_STEPS:-64}"
# Which base dspark_target_layer_ids is read with (0 or 1). Exported so it reaches the
# rank subprocesses; unset means the model's own default. See the note in model.py --
# this is settled by measurement, not by the config.
[ -n "${FREETOKEN_DSPARK_LAYER_BASE:-}" ] && export FREETOKEN_DSPARK_LAYER_BASE
# FREETOKEN_DSPARK_MARKOV=0 drops the Markov bias from the draft logits.
[ -n "${FREETOKEN_DSPARK_MARKOV:-}" ] && export FREETOKEN_DSPARK_MARKOV
# FREETOKEN_SPEC_HYBRID_MOE=0 sends speculative verifies down the prefill expert path.
[ -n "${FREETOKEN_SPEC_HYBRID_MOE:-}" ] && export FREETOKEN_SPEC_HYBRID_MOE
# FREETOKEN_SPEC_DEBUG=1 dumps the first few blocks' token flow.
[ -n "${FREETOKEN_SPEC_DEBUG:-}" ] && export FREETOKEN_SPEC_DEBUG
[ -n "${FREETOKEN_SPEC_TIMING:-}" ] && export FREETOKEN_SPEC_TIMING
[ -n "${FREETOKEN_SPEC_PROFILE:-}" ] && export FREETOKEN_SPEC_PROFILE
[ -n "${FREETOKEN_SPEC_FORCE_REJECT:-}" ] && export FREETOKEN_SPEC_FORCE_REJECT
[ -n "${FREETOKEN_CMP_FIRST_ONLY:-}" ] && export FREETOKEN_CMP_FIRST_ONLY
[ -n "${FREETOKEN_SPEC_WINDOW_ONLY:-}" ] && export FREETOKEN_SPEC_WINDOW_ONLY
LOG="${LOG:-/tmp/freetoken-dsv4.log}"
# Keep the regular log for readiness checks and postmortems, while optionally
# mirroring every engine line to the caller's stdout. The systemd unit enables
# this so journalctl includes the banner, TP workers, loader, and runtime logs.
LOG_TO_STDOUT="${FREETOKEN_LOG_TO_STDOUT:-0}"
# The TP ranks' torch.distributed rendezvous. Held by every rank, not just the
# frontend, so it is the one that lingers after a stop.
RDZV_PORT="${RDZV_PORT:-8082}"
PIDFILE="${PIDFILE:-/tmp/freetoken-dsv4.pid}"
START_TIMEOUT="${START_TIMEOUT:-2400}"     # seconds; the expert banks take a while

# nvcc rejects gcc newer than 15, and this host runs gcc 16. Point the JIT host pass
# at gcc-15, which is installed alongside it. Without this every kernel build fails
# with "unsupported GNU version".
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


# Every process belonging to this service, as PIDs.
#
# The TP ranks are multiprocessing.spawn children: their cmdline is a generic
#   python3 -c from multiprocessing.spawn import spawn_main; spawn_main(...)
# with no "ft serve" and no model path in it, and launch.py detaches them into their own
# process group. So neither a pattern match on the serve command nor a process-group kill
# reaches them -- which is why a "stopped" service could still be holding its ports, and
# why the ranks had to be found by hand more than once.
#
# Two handles that do work: the venv interpreter they were spawned from (specific to this
# checkout), and whoever is listening on the service's ports.
service_pids() {
    # A shared virtualenv and shared listen ports no longer identify one card.
    # Restrict systemd teardown to this unit's own ft process and TP children.
    if [[ -n "${FREETOKEN_SYSTEMD_UNIT:-}" ]]; then
        local pid cmd group="/sys/fs/cgroup/system.slice/$FREETOKEN_SYSTEMD_UNIT"
        [[ "$FREETOKEN_SYSTEMD_UNIT" =~ ^freetoken-(glm53-mtp|qwen4|nemochonk-nano)\.service$ ]] || return 1
        [[ -r "$group/cgroup.procs" ]] || return 0
        while read -r pid; do
            [[ -r "/proc/$pid/cmdline" && -O "/proc/$pid" ]] || continue
            cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null) || continue
            case "$cmd" in
                "$FT_DIR"/.venv/bin/python*" $FT serve "*|"$FT serve "*|"$FT_DIR"/.venv/bin/python*" -c from multiprocessing."*) echo "$pid" ;;
            esac
        done < "$group/cgroup.procs"
        return 0
    fi
    {
        pgrep -u "$(id -u)" -f "ft serve --model $MODEL" 2>/dev/null
        # python or python3: a uv venv's entry points run .venv/bin/python, so their spawn children do too
        pgrep -u "$(id -u)" -f "^$FT_DIR/.venv/bin/python[0-9.]* -c from multiprocessing\.(spawn|resource_tracker)" 2>/dev/null
        ss -ltnp 2>/dev/null \
            | grep -E ":($PORT|$RDZV_PORT) " \
            | grep -oE 'pid=[0-9]+' | cut -d= -f2
    } | sort -un
}

cmd_start() {
    [ -x "$FT" ] || die "no ft binary at $FT (run: cd $FT_DIR && uv venv && uv pip install -e '.[accel]')"
    [ -d "$MODEL" ] || die "no model directory at $MODEL"
    [ -r "$SSL_CERTFILE" ] || die "TLS certificate is not readable: $SSL_CERTFILE"
    [ -r "$SSL_KEYFILE" ] || die "TLS private key is not readable: $SSL_KEYFILE"
    if running_pid >/dev/null; then
        echo "already running (pid $(running_pid)) on $HOST:$PORT"; return 0
    fi
    if ss -ltn 2>/dev/null | grep -q ":$PORT "; then
        die "port $PORT is already in use -- every inference service on this host shares it, so stop the other one first"
    fi

    # The TP ranks rendezvous over a second port, and it outlives the API port on a
    # restart: the previous run's ranks hold it while they tear down. Starting into that
    # window fails every rank at once with a message about the wrong thing --
    #   DistNetworkError: ... port: 8082 ... EADDRINUSE
    # -- after the model has already begun loading. So wait for it, and say what for.
    local waited=0
    while ss -ltn 2>/dev/null | grep -q ":$RDZV_PORT "; do
        if [ "$waited" -eq 0 ]; then
            echo -n "waiting for the TP rendezvous port $RDZV_PORT to be released"
        fi
        [ "$waited" -ge 60 ] && { echo; die "port $RDZV_PORT still held after 60s -- a previous rank is stuck; try '$0 kill'"; }
        sleep 2; waited=$((waited + 2)); printf '.'
    done
    [ "$waited" -gt 0 ] && echo " ok"

    local spec=()
    [ "$SPECULATIVE_DSPARK" = "1" ] && spec=(--speculative-dspark)
    [ "$SPECULATIVE_MTP" = "1" ] && spec+=(--speculative-mtp --speculative-mtp-steps "$SPECULATIVE_MTP_STEPS" --speculative-mtp-thinking-steps "$SPECULATIVE_MTP_THINKING_STEPS")
    local fallback=()
    if [ "$DSPARK_FALLBACK_ACCEPTANCE" != "0" ] && [ "$DSPARK_FALLBACK_ACCEPTANCE" != "0.0" ]; then
        fallback=(
            --dspark-fallback-acceptance "$DSPARK_FALLBACK_ACCEPTANCE"
            --dspark-fallback-min-drafted "$DSPARK_FALLBACK_MIN_DRAFTED"
            --dspark-fallback-steps "$DSPARK_FALLBACK_STEPS"
        )
    fi
    local hybrid_fraction=()
    [ -n "$MOE_HYBRID_FETCH_FRACTION" ] \
        && hybrid_fraction=(--moe-hybrid-fetch-fraction "$MOE_HYBRID_FETCH_FRACTION")
    local moe_strategy=()
    [ -n "$MOE_STRATEGY" ] && moe_strategy=(--moe-strategy "$MOE_STRATEGY")
    local cache_geometry=()
    [ -n "$MOE_CACHE_SIZE" ] && cache_geometry+=(--moe-cache-size "$MOE_CACHE_SIZE")
    [ -n "$NUM_PAGES" ] && cache_geometry+=(--num-pages "$NUM_PAGES")
    [ -n "$KV_RESERVE_TOKENS" ] && cache_geometry+=(--kv-reserve-tokens "$KV_RESERVE_TOKENS")
    local sampling=()
    [ -n "$DEFAULT_TEMPERATURE" ] && sampling+=(--default-temperature "$DEFAULT_TEMPERATURE")
    [ -n "$DEFAULT_TOP_P" ] && sampling+=(--default-top-p "$DEFAULT_TOP_P")
    [ -n "$DEFAULT_TOP_K" ] && sampling+=(--default-top-k "$DEFAULT_TOP_K")

    echo "starting $MODEL_LABEL with HTTPS on $HOST:$PORT (TP=$TP_SIZE, memory-ratio $MEMORY_RATIO${spec:+, dSpark drafter}${MOE_STRATEGY:+, MoE $MOE_STRATEGY}${MOE_CACHE_SIZE:+, MoE slots $MOE_CACHE_SIZE}${NUM_PAGES:+, KV pages $NUM_PAGES}${MOE_HYBRID_FETCH_FRACTION:+, hybrid fetch $MOE_HYBRID_FETCH_FRACTION})"
    : > "$LOG"
    cd "$FT_DIR" || die "cannot cd to $FT_DIR"
    local serve_cmd=(
        "$FT" serve
        --model "$MODEL"
        --host "$HOST" --port "$PORT"
        --ssl-certfile "$SSL_CERTFILE"
        --ssl-keyfile "$SSL_KEYFILE"
        --tensor-parallel-size "$TP_SIZE"
        --memory-ratio "$MEMORY_RATIO"
        --max-running-requests "$MAX_RUNNING_REQUESTS"
        --max-prefill-length "$MAX_PREFILL_LENGTH"
        --expert-load "$EXPERT_LOAD"
        "${cache_geometry[@]}"
        "${sampling[@]}"
        "${moe_strategy[@]}"
        "${hybrid_fraction[@]}"
        "${spec[@]}"
        "${fallback[@]}"
    )
    if [ "$LOG_TO_STDOUT" = "1" ]; then
        setsid "${serve_cmd[@]}" > >(tee -a "$LOG") 2>&1 < /dev/null &
    else
        setsid "${serve_cmd[@]}" >> "$LOG" 2>&1 < /dev/null &
    fi
    echo $! > "$PIDFILE"

    # The HTTP frontend binds BEFORE the model loads, so /v1/models answers 200 while
    # generation would still fail. The log line below is the only honest readiness signal.
    echo "loading the expert banks -- this is the slow part; follow it with: $0 logs"
    local waited=0
    while [ "$waited" -lt "$START_TIMEOUT" ]; do
        if grep -aq "ready to serve" "$LOG"; then
            echo
            echo "ready with HTTPS on $HOST:$PORT after ${waited}s"
            grep -a "moe_cache_size\|Allocating .* tokens\|Weights:" "$LOG" \
                | sed "s/.*INFO *//" | sed "s/\x1b\[[0-9;]*m//g" | cut -c1-120 | tail -3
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
    # SIGTERM, never SIGKILL. The host expert banks are cudaHostRegister'd shared
    # mappings; a SIGKILL'd rank leaves them behind (145 GB of ownerless Shmem, seen
    # in practice) and only a reboot gets it back.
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
        echo "warning: something is still running. Give it longer before forcing it --" >&2
        echo "a SIGKILL here leaks the pinned host banks. Use '$0 kill' to force." >&2
        return 1
    fi
    # "stopped" must mean "ready to start again". The ranks release the rendezvous port
    # slightly after the processes go, and a start inside that window fails every rank.
    for _ in $(seq 1 15); do
        ss -ltn 2>/dev/null | grep -q ":$RDZV_PORT " || break
        sleep 1
    done
    echo "stopped"
}

# SIGKILL, plus the cleanup that makes it survivable.
#
# A killed rank never runs its atexit, so the host expert banks stay cudaHostRegister'd:
# ownerless Shmem that no process owns and no reboot-free path reclaims -- 145 GB of it,
# seen here. The banks are backed by files under /dev/shm, so once every rank is gone
# those files ARE the leak, and deleting them is what a clean shutdown would have done.
#
# Use this when a rank is wedged (a stuck decode, a hung collective) and SIGTERM has not
# landed. Prefer 'stop': a graceful exit needs no cleanup at all.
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
        echo "error: processes survived SIGKILL -- they are in uninterruptible sleep (D)," >&2
        echo "usually a stuck GPU or NFS call. Check 'ps -o stat,pid,cmd -p \$(pgrep -f ft)'." >&2
        return 1
    fi

    # Reclaim only what this model's ranks left behind, and only with no rank alive to
    # be using it -- deleting a live rank's segment corrupts a running model.
    local before after
    before=$(awk '/^Shmem:/{print $2}' /proc/meminfo)
    find /dev/shm -maxdepth 1 \( -name 'freetoken*' -o -name 'ft_*' -o -name 'torch_*' \) \
        -user "$(id -un)" -delete 2>/dev/null
    ipcs -m | awk -v me="$(id -u)" '$3==me && $6==0 {print $2}' \
        | xargs -r -n1 ipcrm -m 2>/dev/null
    # The kernel returns the pages asynchronously, so a reading taken straight after the
    # kill still shows the whole model resident and the check below cries leak on a
    # perfectly clean shutdown. Wait for it to stop moving.
    # `$_` is a bash special variable (the previous command's last argument), not the
    # loop counter, so reading it here compared an empty string as an integer.
    after=$before
    local tick=0 now
    while [ "$tick" -lt 10 ]; do
        sleep 1
        tick=$((tick + 1))
        now=$(awk '/^Shmem:/{print $2}' /proc/meminfo)
        # Stop once the figure stops falling, after giving it a couple of ticks to start.
        if [ "$tick" -gt 2 ] && [ "$now" -ge "$after" ]; then
            after=$now
            break
        fi
        after=$now
    done
    echo "killed; Shmem $((before/1024/1024)) GiB -> $((after/1024/1024)) GiB"

    # Only a shortfall RELATIVE to what was released is evidence of a leak. An absolute
    # threshold flags every host that legitimately uses shared memory for something else.
    if [ "$after" -gt $((before / 2)) ] && [ "$before" -gt $((32*1024*1024)) ]; then
        echo "note: less than half the shared memory came back. If nothing else on this" >&2
        echo "host uses it, some pinned banks were not reclaimed." >&2
    fi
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
             "max_tokens":32}' \
    && echo
}

case "${1:-}" in
    start)  cmd_start ;;
    stop)   cmd_stop "${2:-}" ;;
    kill)   cmd_kill ;;
    restart) cmd_stop; cmd_start ;;
    status) cmd_status ;;
    logs)   cmd_logs ;;
    test)   cmd_test ;;
    *) echo "usage: $0 {start|stop [--force]|kill|restart|status|logs|test}"; exit 2 ;;
esac
