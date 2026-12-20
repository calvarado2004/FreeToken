# Live card gates

These are the verification gates a model card must pass before an upgrade counts as done. They are
ported from the DGX Spark card rules and their A/B suite to FreeToken's OpenAI-compatible server,
and need only the Python standard library and Pillow (for the vision smoke). They run against a live
server and never change it. pytest does not collect them: no file here is named `test_*`.

    # on the host, card up, no other traffic
    FT_UNIT=freetoken-qwen4.service FT_PERF_URL=http://127.0.0.1:8090/api/perf \
      tests/live/card_gates/suite.sh qwen4-tp4            # every step, about 3 h
    tests/live/card_gates/suite.sh qwen4-tp4 vision tools  # chosen steps only

Each step writes `results/<label>-<UTC>/<step>.log`; `suite.log` has one line per step with its exit code and
the last line of its log. Every script also runs on its own (`python3 needle_ladder.py 262144`).

| Gate | Script | Pass |
|---|---|---|
| Build | `suite.sh build` | the card's pytest targets pass; `bash -n` / `py_compile` clean |
| Health | `health.py` | `/health` 200, `/v1/models`, `/v1/stats`, unit `active`, MemAvailable; with `FT_PERF_URL`, the web UI gauges answer and move during a streamed request |
| Rig health | `count100.py` | 3 reps of 1..100 exact at T=0 (with MTP: acceptance from `/v1/stats`) |
| Sampled corruption | `script_probe.py 20000` | T=1.0, top_p=1.0, at least 20K tokens: **0** foreign-script runs |
| Guard 1 | `guard1.py` | logic puzzle at high effort, T=1.0: answers `dog`, stops by itself, no 12-gram repeated more than 3 times |
| Batch vs solo | `batch_identity.py 2 3`, `4 2` | greedy batched answers byte-identical to solo (only a gate on engines that promise it) |
| Needles | `needle_ladder.py` | cold haystacks (`cached=0`, a fresh seed per depth), needle found at every depth; records prefill and long-context decode tok/s |
| Vision smoke | `vision_smoke.py 8` | 1, 2 and 8 images described right; a broken image refused with a 4xx and the server still healthy; text follow-up; a repeated image prompt reuses the cached prefix |
| Vision set | `vision_set.py` | 44 frozen images with exact answers (`vision/`, made by `vision/make_vision_set.py`); 8 clips must be answered right or, on an image-only card, refused with a 4xx |
| Decode speed | `bench_suite.py c1 9`, `distinct 16`, `copies 16`, `conc 1 2 4`, `history` | recorded: medians, aggregates, per-user |
| Prefill speed | `prefill_ladder.py WORDS...` | recorded: cold engine prefill tok/s and wall tok/s |
| Tool delivery | `toolcheck.py` | a listed and a deferred tool both reach the client, stream and non-stream |
| Agent loop | `agent_tools.py` | multi-step tool use over a virtual repository ends with the right answers |
| Tool-call integrity | `toolcall_corruption.py 10 4` | 10 runs at ~42K tokens, 4 at a time: one well-formed call each, compiling code, no markup leaks |
| Multi-turn | `turns.py` | turn 2 reuses turn 1's prefix (`cached > 0`) and both answers are right |
| Tasks | `tasks.py` + `he_score.py` | GSM8K first 500 and HumanEval 164 at thinking off, per item; HumanEval runs under bubblewrap with no network |
| Long replies | `longreply.py 2` | two 16K-token replies: last-quarter decode at least 70% of first-quarter, no repetition, no foreign script |

The suite has no NLL step: the Spark suite measured NLL from `prompt_logprobs`, and FreeToken serves
no logprobs. It has no copy-draft step either, because FreeToken has no predicted-outputs API.

Env: `FT_URL` (default `https://127.0.0.1:8081`, TLS not verified unless `FT_VERIFY=1`), `FT_MODEL`,
`FT_API_KEY`, `FT_UNIT`, `FT_PERF_URL`, `NEEDLES`, `PREFILL_WORDS`, `GSM_N`, `MAX_IMAGES`,
`GATES_DEADLINE_S`, `FT_DATA` (GSM8K / HumanEval cache, fetched from OpenAI's GitHub releases on first use).
The server must run with `--enable-cache-report` (the Qwen4 launcher's default), or every cache
check reads 0.
