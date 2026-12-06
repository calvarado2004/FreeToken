#!/usr/bin/env bash
# The live card gates, in the order the Spark model-card rules (AGENTS.md "Verification Gates") list
# them, against one running FreeToken server. Run it ON THE HOST with the card up and no other
# traffic; it changes nothing on the service. Results: $GATES_RESULTS/<LABEL>-<UTC>/, one log per step.
#
#   tests/live/card_gates/suite.sh LABEL [steps...]
#
# Steps (default: all, in this order):
#   build     ft unit tests for the card (pytest PYTEST_TARGETS, not the slow multi-GPU ones), bash -n / py_compile of the launcher and gates
#   health    /health, /v1/models, /v1/stats, unit active, MemAvailable, web UI gauges (FT_PERF_URL)
#   accuracy  count100, script_probe (>=20K sampled tokens), guard1, batch_identity 2x3 and 4x2
#   needles   needle_ladder over NEEDLES (cold, cached=0)
#   vision    vision_smoke (1, 2, MAX_IMAGES images; broken image; follow-up; cache reuse), vision_set
#   speed     bench c1 9, distinct 16, copies 16, conc 1 2 4, history; prefill ladder PREFILL_WORDS
#   tools     toolcheck, agent_tools, toolcall_corruption 10 x4 at ~42K, turns
#   tasks     GSM8K first GSM_N + HumanEval 164 (thinking off), scored in a no-network sandbox
#   long      longreply 2 (16K replies, decode drift)
#
# Env: FT_URL (https://127.0.0.1:8081), FT_MODEL, FT_API_KEY, FT_UNIT, FT_PERF_URL,
#      NEEDLES ("81920 262144 524288 955000"), PREFILL_WORDS ("15000 75000 190000"), GSM_N (500),
#      MAX_IMAGES (8), GATES_DEADLINE_S (14400), GATES_RESULTS (./results), PY (python3 with Pillow),
#      PYTEST (the repo's pytest), PYTEST_TARGETS.
set -u
LABEL=${1:?label}; shift
STEPS=${*:-build health accuracy needles vision speed tools tasks long}
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../../.." && pwd)"
PY=${PY:-python3}
NEEDLES="${NEEDLES-81920 262144 524288 955000}"; PREFILL_WORDS="${PREFILL_WORDS-15000 75000 190000}"
GSM_N=${GSM_N:-500}; MAX_IMAGES=${MAX_IMAGES:-8}
R="${GATES_RESULTS:-$HERE/results}/$LABEL-$(date -u +%Y%m%dT%H%M%SZ)"; mkdir -p "$R"
START=$(date +%s); DEADLINE=$((START + ${GATES_DEADLINE_S:-14400}))
say(){ echo "[$(date +%H:%M:%S) +$(( ($(date +%s) - START) / 60 ))m] $*" | tee -a "$R/suite.log"; }
# run NAME EXPECT_S CMD...: skipped if it cannot finish before the deadline, killed at 3x EXPECT_S.
run(){ local name=$1 expect=$2; shift 2
  if [ $(( $(date +%s) + expect )) -gt "$DEADLINE" ]; then say "SKIP  $name (expects ${expect}s, deadline near)"; return; fi
  say "START $name"; local t0=$(date +%s)
  (cd "$HERE" && timeout $((expect * 3)) "$@") > "$R/$name.log" 2>&1; local rc=$?
  say "END   $name (exit $rc, $(( $(date +%s) - t0 ))s): $(grep -v '^\s*$' "$R/$name.log" | tail -1 | cut -c1-180)"; }

{ echo "label=$LABEL"; echo "start=$(date -u +%FT%TZ)"; echo "url=${FT_URL:-https://127.0.0.1:8081}"
  echo "commit=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)"
  [ -n "${FT_UNIT:-}" ] && systemctl show "$FT_UNIT" -p Environment --value 2>/dev/null | tr ' ' '\n' | grep -vE 'KEY|TOKEN|PASS'
  (cd "$HERE" && "$PY" -c 'from common import get; print(get("/v1/models")[1].decode())'); } > "$R/meta.txt" 2>&1
say "gates label=$LABEL steps=[$STEPS] results=$R"

for step in $STEPS; do
  say "== $step"
  case $step in
    build)
      # -m "not slow": the multi-GPU equivalence tests need the cards the live server holds; run them with the card down
      run pytest   900 ${PYTEST:-$REPO/.venv/bin/python -m pytest} -q -m "not slow" ${PYTEST_TARGETS:-$REPO/tests/models/qwen4_exp $REPO/tests/ops/test_qwen4_launcher.py $REPO/tests/spec}
      run syntax   30  bash -c "bash -n '$REPO/scripts/freetoken-qwen4.sh' && bash -n '$HERE/suite.sh' && $PY -m py_compile '$HERE'/*.py && echo syntax OK" ;;
    health)   run health 90 "$PY" health.py ;;
    accuracy)
      run count100 120 "$PY" count100.py
      run script_probe 1500 "$PY" script_probe.py 20000
      run guard1 900 "$PY" guard1.py
      run batch_identity_2x3 300 "$PY" batch_identity.py 2 3
      run batch_identity_4x2 300 "$PY" batch_identity.py 4 2 ;;
    needles)
      for n in $NEEDLES; do run "needle_$n" $(( 120 + n / 250 )) "$PY" needle_ladder.py "$n"; done ;;
    vision)
      run vision_smoke 300 "$PY" vision_smoke.py "$MAX_IMAGES"
      run vision_set 600 "$PY" vision_set.py "$R/vision.json" ;;
    speed)
      run bench_c1 600 "$PY" bench_suite.py c1 9
      run bench_distinct16 600 "$PY" bench_suite.py distinct 16
      run bench_copies16 600 "$PY" bench_suite.py copies 16
      run bench_conc 300 "$PY" bench_suite.py conc 1 2 4
      run bench_history 600 "$PY" bench_suite.py history
      run prefill_ladder 900 "$PY" prefill_ladder.py $PREFILL_WORDS ;;
    tools)
      run toolcheck 300 "$PY" toolcheck.py
      run agent_tools 600 "$PY" agent_tools.py
      run toolcall_corruption 900 "$PY" toolcall_corruption.py 10 4
      run turns 300 "$PY" turns.py ;;
    tasks)
      run tasks 3600 "$PY" tasks.py "$R/tasks" "$GSM_N"
      [ -d "$R/tasks/he" ] && run humaneval 300 "$PY" he_score.py "$R/tasks" ;;
    long)     run longreply 1800 "$PY" longreply.py 2 ;;
    *) say "unknown step $step" ;;
  esac
done
say "DONE in $(( ($(date +%s) - START) / 60 )) min -> $R"
