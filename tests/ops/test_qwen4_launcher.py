"""scripts/freetoken-qwen4.sh and deploy/systemd/freetoken-qwen4.service against FreeToken's own
server parser: every argument the launcher emits must parse, under every setting the unit and an
operator use, and the settings FreeToken cannot load must be refused before anything starts."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "freetoken-qwen4.sh"
UNIT = ROOT / "deploy" / "systemd" / "freetoken-qwen4.service"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


class _Captured(Exception):
    pass


@pytest.fixture(scope="module")
def server_parser() -> argparse.ArgumentParser:
    """The parser ``ft serve`` builds, captured at its parse_args call."""
    from freetoken.server.args import parse_args

    captured = {}
    original = argparse.ArgumentParser.parse_args

    def spy(self, args=None, namespace=None):
        captured["parser"] = self
        raise _Captured

    argparse.ArgumentParser.parse_args = spy
    try:
        with pytest.raises(_Captured):
            parse_args(["--model", "unused"])
    finally:
        argparse.ArgumentParser.parse_args = original
    return captured["parser"]


def _run(env: dict[str, str], command: str = "print-cmd") -> subprocess.CompletedProcess:
    # hermetic: no knob leaks in from the caller's environment
    base = {"PATH": "/usr/bin:/bin", "HOME": "/home/carlos"}
    return subprocess.run(["bash", str(SCRIPT), command], env={**base, **env}, capture_output=True, text=True, timeout=30)


def _argv(**env: str) -> list[str]:
    out = _run(env)
    assert out.returncode == 0, out.stderr
    argv = out.stdout.splitlines()
    assert argv[0].endswith("/.venv/bin/ft") and argv[1] == "serve", argv[:2]
    return argv[2:]


def _get(parser: argparse.ArgumentParser, ns: argparse.Namespace, flag: str):
    return getattr(ns, parser._option_string_actions[flag].dest)


def _parse(parser: argparse.ArgumentParser, argv: list[str]) -> argparse.Namespace:
    unknown = [a for a in argv if a.startswith("--") and a not in parser._option_string_actions]
    assert not unknown, f"flags ft serve does not have: {unknown}"
    return parser.parse_args(argv)


def test_default_command_is_tp4_hybrid_with_vision_and_the_table_on_disk(server_parser):
    argv = _argv()
    ns = _parse(server_parser, argv)
    assert _get(server_parser, ns, "--tensor-parallel-size") == 4
    assert "--gpu" not in argv, "TP 4 takes every card unless GPU pins them"
    assert not _get(server_parser, ns, "--text-model-only"), "the vision tower is head-sharded at TP 4"
    assert _get(server_parser, ns, "--moe-strategy") == "hybrid"
    assert _get(server_parser, ns, "--ple-backend") == "disk"
    assert _get(server_parser, ns, "--kv-reserve-tokens") == 614400
    assert _get(server_parser, ns, "--max-seq-len-override") == 614400, "advertise the context the KV holds"
    assert _get(server_parser, ns, "--enable-cache-report"), "the card gates read cached_tokens"
    assert _get(server_parser, ns, "--ssl-certfile") and _get(server_parser, ns, "--ssl-keyfile")
    assert _get(server_parser, ns, "--model").endswith("/models/Qwen4-35B-A3B-FP8B")


def test_tp4_mtp_drafting_command_parses(server_parser):
    ns = _parse(server_parser, _argv(SPECULATIVE_MTP="1", SPECULATIVE_NUM_STEPS="3"))
    assert _get(server_parser, ns, "--tensor-parallel-size") == 4
    assert _get(server_parser, ns, "--speculative-algorithm") == "mtp"
    assert _get(server_parser, ns, "--speculative-num-steps") == 3


def test_one_card_mtp_drafting_command_parses(server_parser):
    argv = _argv(TP_SIZE="1", GPU="0", SPECULATIVE_MTP="1", SPECULATIVE_NUM_STEPS="2")
    ns = _parse(server_parser, argv)
    assert "--text-model-only" not in argv
    assert _get(server_parser, ns, "--speculative-algorithm") == "mtp"
    assert _get(server_parser, ns, "--speculative-num-steps") == 2


def test_every_operator_override_still_parses(server_parser):
    argv = _argv(GPU="3,2,1,0", MOE_CACHE_SIZE="64", NUM_PAGES="512", KV_RESERVE_TOKENS="32768",
                 MOE_STRATEGY="offload", EXPERT_LOAD="serial", MEMORY_RATIO="0.8", MAX_RUNNING_REQUESTS="1")
    ns = _parse(server_parser, argv)
    assert _get(server_parser, ns, "--moe-cache-size") == 64
    assert _get(server_parser, ns, "--num-pages") == 512
    assert _get(server_parser, ns, "--moe-strategy") == "offload"


def test_unset_optional_knobs_emit_nothing():
    argv = _argv(KV_RESERVE_TOKENS="")
    for flag in ("--moe-cache-size", "--num-pages", "--kv-reserve-tokens", "--max-seq-len-override", "--speculative-algorithm"):
        assert flag not in argv


def test_text_only_knob_drops_the_vision_tower(server_parser):
    ns = _parse(server_parser, _argv(TEXT_ONLY="1"))
    assert _get(server_parser, ns, "--text-model-only")


@pytest.mark.parametrize("tp", ["1", "2", "4"])
def test_every_supported_tp_size_parses(server_parser, tp):
    ns = _parse(server_parser, _argv(TP_SIZE=tp))
    assert _get(server_parser, ns, "--tensor-parallel-size") == int(tp)


@pytest.mark.parametrize("env, message", [
    ({"TP_SIZE": "8"}, "split over 1, 2 or 4 ranks"),  # 512 / 8 is not a whole fp8 block
])
def test_settings_freetoken_cannot_serve_are_refused_before_anything_starts(env, message):
    for command in ("print-cmd", "start"):
        out = _run(env, command)
        assert out.returncode != 0
        assert message in out.stderr


def _unit() -> tuple[dict[str, str], dict[str, list[str]]]:
    env, keys = {}, {}
    for line in UNIT.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "[")) or "=" not in line:
            continue
        key, _, value = line.partition("=")
        if key == "Environment":
            name, _, val = value.strip('"').partition("=")
            env[name] = val
        else:
            keys.setdefault(key, []).append(value)
    return env, keys


def test_unit_runs_this_launcher_from_its_own_checkout():
    env, keys = _unit()
    ft_dir = env["FT_DIR"]
    assert ft_dir != "/home/carlos/FreeToken", "the Qwen4 test build must not run from the production checkout"
    assert keys["WorkingDirectory"] == [ft_dir]
    assert keys["ExecStart"] == [f"/usr/bin/bash {ft_dir}/scripts/freetoken-qwen4.sh start"]
    # teardown through the launcher's narrow kill (pinned-bank reclaim), never a broad pkill
    assert keys["ExecStop"] == [f"/usr/bin/bash {ft_dir}/scripts/freetoken-qwen4.sh kill"]
    conditions = keys["ConditionPathExists"]
    assert f"{ft_dir}/.venv/bin/ft" in conditions
    assert f"{env['MODEL']}/config.json" in conditions
    assert env["PIDFILE"] == keys["PIDFile"][0]


def test_unit_settings_produce_a_command_ft_serve_accepts(server_parser):
    env, _keys = _unit()
    ns = _parse(server_parser, _argv(**env))
    assert _get(server_parser, ns, "--tensor-parallel-size") == 4
    assert _get(server_parser, ns, "--model") == env["MODEL"]
