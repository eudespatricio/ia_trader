"""Independent TDD suite for Antigravity CLI arbiter, ChatGPTAssistant, ConsensusJudge, and Daemon wiring."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import antigravity_cli_arbiter as aca  # noqa: E402
import chatgpt_assistant as ca  # noqa: E402
import scripts.run_paper_simulation as rps  # noqa: E402
from consensus_judge import AgentSignal, ConsensusJudge  # noqa: E402
from smart_trade import PaperTradingEngine  # noqa: E402

SCHEMA = {"type": "object", "properties": {"direction": {"type": "string"}}}


def _run(coro):
    return asyncio.run(coro)


def _make_exec(path, executable: bool = True) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755 if executable else 0o644)
    return str(path)


@pytest.fixture
def clean_env(monkeypatch):
    for key in (
        "ANTIGRAVITY_CLI_BIN",
        "ANTIGRAVITY_ARBITER_MODEL",
        "ANTIGRAVITY_ARBITER_FALLBACK_MODELS",
        "LLM_ARBITER_PROVIDER",
        "GEMINI_ARBITER_MODEL",
        "GEMINI_ARBITER_FALLBACK_MODELS",
        "OLLAMA_ARBITER_MODEL",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "DEEPSEEK_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


# ---------------------------------------------------------------------------
# 1. antigravity_cli_arbiter unit & subprocess contracts
# ---------------------------------------------------------------------------

def test_exports_and_model_normalization():
    expected_aliases = {
        "gemini-4-hydrogen": "gemini-4-hydrogen-low",
        "gemini-4-carbon": "gemini-4-carbon-low",
        "gemini-4-neon": "gemini-4-neon-low",
        "gemini-3.8-flash": "gemini-4-carbon-low",
        "gemini-3.8-flash-medium": "gemini-4-carbon-low",
        "gemini-3.6-flash": "gemini-4-neon-low",
        "gemini-3.6-flash-medium": "gemini-4-neon-low",
        "gemini-3.5-flash-lite": "gemini-4-neon-low",
    }
    assert aca.DEFAULT_ANTIGRAVITY_MODEL == "gemini-4-hydrogen-low"
    assert aca.DEFAULT_ANTIGRAVITY_FALLBACK_MODELS == ("gemini-4-carbon-low", "gemini-4-neon-low")
    assert aca.ANTIGRAVITY_MODEL_ALIASES == expected_aliases
    assert issubclass(aca.AntigravityAuthError, RuntimeError)

    for raw, normalized in expected_aliases.items():
        assert aca.normalize_antigravity_model(raw) == normalized
    assert aca.normalize_antigravity_model("  custom-model  ") == "custom-model"
    assert aca.normalize_antigravity_model("") == ""


def test_resolve_agy_binary_priority_and_exec_checks(tmp_path, clean_env):
    home, path_dir = tmp_path / "home", tmp_path / "path_bin"
    clean_env.setenv("HOME", str(home))
    clean_env.setenv("PATH", str(path_dir))
    real_isfile = os.path.isfile
    clean_env.setattr(os.path, "isfile", lambda p: False if p == "/usr/local/bin/agy" else real_isfile(p))

    bad_dir = tmp_path / "dir_agy"
    bad_dir.mkdir()
    non_exec = _make_exec(tmp_path / "non_exec_agy", executable=False)
    assert aca.resolve_agy_binary(str(bad_dir)) is None
    assert aca.resolve_agy_binary(non_exec) is None

    b_gemini = _make_exec(home / ".gemini" / "antigravity" / "bin" / "agy")
    assert aca.resolve_agy_binary() == b_gemini
    b_anti = _make_exec(home / ".antigravity" / "bin" / "agy")
    assert aca.resolve_agy_binary() == b_anti
    b_local = _make_exec(home / ".local" / "bin" / "agy")
    assert aca.resolve_agy_binary() == b_local
    b_which = _make_exec(path_dir / "agy")
    assert aca.resolve_agy_binary() == b_which
    b_env = _make_exec(tmp_path / "env_agy")
    clean_env.setenv("ANTIGRAVITY_CLI_BIN", b_env)
    assert aca.resolve_agy_binary() == b_env
    b_explicit = _make_exec(tmp_path / "explicit_agy")
    assert aca.resolve_agy_binary(b_explicit) == b_explicit


def test_resolve_antigravity_model_chain_filters_and_deduplicates(clean_env):
    assert aca.resolve_antigravity_model_chain() == [
        "gemini-4-hydrogen-low", "gemini-4-carbon-low", "gemini-4-neon-low",
    ]
    clean_env.setenv("ANTIGRAVITY_ARBITER_MODEL", "gemini-3.8-flash")
    clean_env.setenv(
        "ANTIGRAVITY_ARBITER_FALLBACK_MODELS",
        " , gemini-decision-1, gemini-4-carbon-low, gemini-3.5-flash-lite, gemini-3.6-flash , ",
    )
    assert aca.resolve_antigravity_model_chain() == ["gemini-4-carbon-low", "gemini-4-neon-low"]

    clean_env.delenv("ANTIGRAVITY_ARBITER_MODEL", raising=False)
    chain = aca.resolve_antigravity_model_chain(
        primary="gemini-decision-1",
        fallback_models=["gemini-4-hydrogen", "gemini-decision-1", "", "gemini-3.8-flash"],
    )
    assert chain == ["gemini-4-hydrogen-low", "gemini-4-carbon-low"]

    clean_env.setenv("ANTIGRAVITY_ARBITER_FALLBACK_MODELS", "")
    assert aca.resolve_antigravity_model_chain() == ["gemini-4-hydrogen-low"]


def test_build_sanitized_agy_env_and_command():
    env = aca.build_sanitized_agy_env({
        "PATH": "/usr/bin", "HOME": "/tmp/user",
        "GEMINI_API_KEY": "secret-g", "GOOGLE_API_KEY": "secret-goog", "DEEPSEEK_API_KEY": "secret-ds",
    })
    assert env == {"PATH": "/usr/bin", "HOME": "/tmp/user"}

    cmd = aca.build_agy_command("/usr/bin/agy", "judge BTC", "gemini-4-hydrogen-low", SCHEMA, 11.2)
    assert cmd[0] == "/usr/bin/agy"
    assert cmd[cmd.index("-p") + 1] == "judge BTC"
    assert cmd[cmd.index("--model") + 1] == "gemini-4-hydrogen-low"
    assert cmd[cmd.index("--output-format") + 1] == "json"
    assert json.loads(cmd[cmd.index("--json-schema") + 1]) == SCHEMA
    assert cmd[cmd.index("--print-timeout") + 1] == "12s"
    assert "--disable-slash-commands" in cmd
    assert cmd[cmd.index("--settings") + 1] == '{"agentMode":""}'
    for forbidden in ("--dangerously-skip-permissions", "accept-edits", "auto"):
        assert forbidden not in " ".join(cmd)

    for bad_timeout in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            aca.build_agy_command("/usr/bin/agy", "judge", "m1", SCHEMA, bad_timeout)


def test_parse_agy_json_envelope_variants():
    out1 = json.dumps({"status": "SUCCESS", "structured_output": {"direction": "BUY", "confidence": 0.82}})
    assert aca.parse_agy_json_envelope(out1, "", 0, "m1") == {"direction": "BUY", "confidence": 0.82}

    fenced = 'Here is the decision:\n```json\n{\n  "direction": "SELL",\n  "confidence": 0.74,\n  "rationale": "ok"\n}\n```'
    out_fenced = json.dumps({"status": "SUCCESS", "response": fenced})
    parsed_fenced = aca.parse_agy_json_envelope(out_fenced, "", 0, "m1")
    assert parsed_fenced["direction"] == "SELL" and parsed_fenced["confidence"] == pytest.approx(0.74)

    out3 = json.dumps({"status": "SUCCESS", "response": {"direction": "HOLD", "confidence": 0.5}})
    assert aca.parse_agy_json_envelope(out3, "", 0, "m1")["direction"] == "HOLD"

    # SUCCESS rationale containing "unauthenticated" must NOT trigger AntigravityAuthError
    ok_mention = json.dumps({
        "status": "SUCCESS",
        "structured_output": {"direction": "HOLD", "confidence": 0.61, "rationale": "unauthenticated rumor"},
    })
    assert aca.parse_agy_json_envelope(ok_mention, "", 0, "m1")["rationale"] == "unauthenticated rumor"

    # Auth markers in non-success paths raise AntigravityAuthError
    for msg in ("Authentication required: please sign in", "Session is unauthenticated", "User signed out"):
        with pytest.raises(aca.AntigravityAuthError):
            aca.parse_agy_json_envelope("", msg, 1, "m1")
    with pytest.raises(aca.AntigravityAuthError):
        aca.parse_agy_json_envelope(json.dumps({"status": "ERROR", "error": "Please visit the URL to log in"}), "", 1, "m1")

    # rc=3 or finished_reason="print_timeout" -> TimeoutError; "interrupted" -> RuntimeError
    with pytest.raises(TimeoutError):
        aca.parse_agy_json_envelope(json.dumps({"status": "ERROR", "finished_reason": "print_timeout"}), "", 0, "m1")
    with pytest.raises(TimeoutError):
        aca.parse_agy_json_envelope(json.dumps({"status": "ERROR", "error": "timed out"}), "", 3, "m1")
    with pytest.raises(RuntimeError):
        aca.parse_agy_json_envelope(json.dumps({"status": "SUCCESS", "finished_reason": "interrupted"}), "", 0, "m1")
    with pytest.raises(RuntimeError):
        aca.parse_agy_json_envelope(json.dumps({"status": "ERROR", "error": "rate limit"}), "", 1, "m1")
    with pytest.raises(RuntimeError):
        aca.parse_agy_json_envelope(out1, "", 2, "m1")

    with pytest.raises(ValueError):
        aca.parse_agy_json_envelope("not-json", "", 0, "m1")
    with pytest.raises(ValueError):
        aca.parse_agy_json_envelope(json.dumps({"status": "SUCCESS", "structured_output": {"confidence": 0.9}}), "", 0, "m1")


def test_run_agy_arbiter_sync_sandbox_stdin_devnull_and_timeout(tmp_path, clean_env):
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "DEEPSEEK_API_KEY"):
        clean_env.setenv(k, "must-be-stripped")

    captured: Dict[str, Any] = {}
    sandbox = tmp_path / "sandbox"

    def ok_runner(cmd, **kw):
        captured["cmd"], captured["kw"] = cmd, kw
        payload = {"status": "SUCCESS", "structured_output": {"direction": "BUY", "confidence": 0.77}}
        return SimpleNamespace(stdout=json.dumps(payload), stderr="", returncode=0)

    clean_env.setattr(subprocess, "run", ok_runner)
    res = aca.run_agy_arbiter_sync(
        "/bin/agy", "gemini-4-hydrogen-low", "sys rule", "user prompt", SCHEMA, 5.0, cwd=str(sandbox)
    )
    assert res["direction"] == "BUY"
    assert not captured["kw"].get("shell", False)
    assert captured["kw"]["stdin"] == subprocess.DEVNULL
    assert captured["kw"]["capture_output"] is True and captured["kw"]["text"] is True
    assert captured["kw"]["check"] is False and captured["kw"]["cwd"] == str(sandbox)
    assert sandbox.is_dir()
    for secret in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "DEEPSEEK_API_KEY"):
        assert secret not in captured["kw"]["env"]

    def timeout_runner(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=5.0, output="", stderr="network stall")

    with pytest.raises(TimeoutError):
        aca.run_agy_arbiter_sync("/bin/agy", "m1", "sys", "p", SCHEMA, 5.0, runner=timeout_runner, cwd=str(sandbox))

    def auth_timeout_runner(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=5.0, output="Waiting for authentication", stderr="")

    with pytest.raises(aca.AntigravityAuthError):
        aca.run_agy_arbiter_sync("/bin/agy", "m1", "sys", "p", SCHEMA, 5.0, runner=auth_timeout_runner, cwd=str(sandbox))


def _write_pid_helper(path, pid_file, mode: str) -> str:
    body = (
        f"#!{sys.executable}\n"
        "import os, sys, time\n"
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
    )
    if mode == "auth":
        body += "sys.stderr.write('Please sign in: unauthenticated\\n'); sys.stderr.flush()\n"
    body += "time.sleep(30)\n"
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return str(path)


def test_run_agy_arbiter_async_kills_child_on_timeout_cancel_and_auth_timeout(tmp_path):
    sandbox = tmp_path / "async_sandbox"

    # 1. Timeout kills child process (no orphan)
    pid_to = tmp_path / "pid_timeout.txt"
    h_to = _write_pid_helper(tmp_path / "h_to.py", pid_to, "sleep")
    with pytest.raises(TimeoutError):
        _run(aca.run_agy_arbiter_async(h_to, "m1", "sys", "p", SCHEMA, 0.1, cwd=str(sandbox)))
    pid1 = int(pid_to.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid1, 0)

    # 2. CancelledError kills child process (no orphan)
    pid_ca = tmp_path / "pid_cancel.txt"
    h_ca = _write_pid_helper(tmp_path / "h_ca.py", pid_ca, "sleep")

    async def cancel_flow():
        task = asyncio.create_task(aca.run_agy_arbiter_async(h_ca, "m1", "sys", "p", SCHEMA, 10.0, cwd=str(sandbox)))
        for _ in range(100):
            if pid_ca.exists() and pid_ca.read_text().strip():
                break
            await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    _run(cancel_flow())
    pid2 = int(pid_ca.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid2, 0)

    # 3. Timed-out child writing auth marker raises AntigravityAuthError and kills child
    pid_au = tmp_path / "pid_auth.txt"
    h_au = _write_pid_helper(tmp_path / "h_au.py", pid_au, "auth")
    with pytest.raises(aca.AntigravityAuthError):
        _run(aca.run_agy_arbiter_async(h_au, "m1", "sys", "p", SCHEMA, 0.1, cwd=str(sandbox)))
    pid3 = int(pid_au.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid3, 0)


# ---------------------------------------------------------------------------
# 2. ChatGPTAssistant Antigravity integration
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("provider", ["antigravity", "agy", "antigravity-cli"])
def test_assistant_provider_aliases_and_missing_binary(tmp_path, clean_env, provider):
    clean_env.setattr(ca, "resolve_agy_binary", lambda cli_path=None: None)
    res = _run(ca.ChatGPTAssistant(enabled=True, provider=provider, cli_path=str(tmp_path / "missing")).analyze_async("p"))
    assert res["fallback"] is True and res["direction"] == "HOLD" and res["confidence"] == pytest.approx(0.50)

    calls: List[str] = []
    fake_bin = _make_exec(tmp_path / "agy")
    clean_env.setattr(ca, "resolve_agy_binary", lambda cli_path=None: fake_bin)
    clean_env.setattr(ca, "run_agy_arbiter_sync", lambda b, m, s, p, sc, t: (calls.append(m), {"direction": "BUY", "confidence": 0.84, "rationale": "ok"})[1])
    res_ok = _run(ca.ChatGPTAssistant(enabled=True, provider=provider, cli_path=fake_bin).analyze_async("check ok"))
    assert calls == ["gemini-4-hydrogen-low"]
    assert res_ok["fallback"] is False and res_ok["direction"] == "BUY" and res_ok["model"] == "gemini-4-hydrogen-low"


def test_assistant_auth_short_circuit_and_cooldown(tmp_path, clean_env):
    fake_bin = _make_exec(tmp_path / "agy")
    clean_env.setattr(ca, "resolve_agy_binary", lambda cli_path=None: fake_bin)
    now = [100.0]
    clean_env.setattr(ca.time, "monotonic", lambda: now[0])
    calls: List[str] = []

    def fake_sync(binary, model_name, sys_inst, prompt, schema, timeout_s):
        calls.append(model_name)
        if now[0] < 150.0:
            raise aca.AntigravityAuthError("not authenticated")
        return {"direction": "SELL", "confidence": 0.79, "rationale": "re-authed"}

    clean_env.setattr(ca, "run_agy_arbiter_sync", fake_sync)
    assistant = ca.ChatGPTAssistant(enabled=True, provider="antigravity", cli_path=fake_bin, auth_cooldown_s=60.0)

    r1 = _run(assistant.analyze_async("first"))
    assert r1["fallback"] is True and r1["direction"] == "HOLD" and calls == ["gemini-4-hydrogen-low"]
    now[0] = 120.0
    assert _run(assistant.analyze_async("cooldown"))["fallback"] is True and calls == ["gemini-4-hydrogen-low"]
    now[0] = 165.0
    r3 = _run(assistant.analyze_async("after"))
    assert r3["fallback"] is False and r3["direction"] == "SELL" and calls == ["gemini-4-hydrogen-low", "gemini-4-hydrogen-low"]


def test_assistant_timeouts_bool_rejection_forwarding_and_cascade(tmp_path, clean_env):
    a15 = ca.ChatGPTAssistant(enabled=True, provider="antigravity", timeout=15.0)
    assert a15._timeout_for_attempt(0, "gemini-4-hydrogen-low") == pytest.approx(15.0)
    assert a15._timeout_for_attempt(1, "gemini-4-carbon-low") == pytest.approx(14.0)
    assert a15._timeout_for_attempt(2, "gemini-4-neon-low") == pytest.approx(14.0)
    assert a15._timeout_for_attempt(1, "gemini-3.8-flash-medium") == pytest.approx(14.0)
    assert a15._timeout_for_attempt(1, "claude-opus-4") == pytest.approx(15.0)
    a18 = ca.ChatGPTAssistant(enabled=True, provider="antigravity", timeout=18.0)
    assert a18._timeout_for_attempt(0, "gemini-4-hydrogen-low") == pytest.approx(18.0)
    assert a18._timeout_for_attempt(1, "gemini-4-carbon-low") == pytest.approx(14.0)
    assert a18._timeout_for_attempt(1, "claude-opus-4") == pytest.approx(16.0)
    assert ca.ChatGPTAssistant(enabled=True, provider="antigravity", timeout=4.0)._timeout_for_attempt(1, "gemini-4-carbon-low") == pytest.approx(4.0)

    for b in (True, False):
        with pytest.raises(ValueError):
            ca.ChatGPTAssistant._validate_arbiter_payload("BUY", b, "bool conf", "m1")

    fake_bin = _make_exec(tmp_path / "agy")
    clean_env.setattr(ca, "resolve_agy_binary", lambda cli_path=None: fake_bin)
    trace: List[Dict[str, Any]] = []

    def stage_trace(binary, model_name, sys_inst, prompt, schema, timeout_s):
        trace.append({"model": model_name, "timeout_s": timeout_s, "sys": sys_inst, "schema": schema})
        if len(trace) == 1:
            return {"direction": "BUY", "confidence": True}  # bool confidence rejected -> falls through
        if len(trace) == 2:
            raise TimeoutError("2nd stage timeout")
        return {"direction": "buy", "confidence": 1.85, "rationale": "clamped"}

    clean_env.setattr(ca, "run_agy_arbiter_sync", stage_trace)
    res = _run(a15.analyze_async("cascade"))
    assert [t["model"] for t in trace] == ["gemini-4-hydrogen-low", "gemini-4-carbon-low", "gemini-4-neon-low"]
    assert [t["timeout_s"] for t in trace] == [pytest.approx(15.0), pytest.approx(14.0), pytest.approx(14.0)]
    assert all(t["sys"] == ca.GEMINI_ARBITER_SYSTEM_INSTRUCTION and t["schema"] == ca.ARBITER_RESPONSE_SCHEMA for t in trace)
    assert res["fallback"] is False and res["direction"] == "BUY" and res["confidence"] == pytest.approx(1.0)

    bad_calls: List[str] = []

    def all_bad(binary, model_name, sys_inst, prompt, schema, timeout_s):
        bad_calls.append(model_name)
        if len(bad_calls) == 1:
            return {"direction": "LONG_INVALID", "confidence": 0.9}
        if len(bad_calls) == 2:
            return {"direction": "BUY", "confidence": math.nan}
        return {"direction": "SELL", "confidence": False}

    clean_env.setattr(ca, "run_agy_arbiter_sync", all_bad)
    res_fail = _run(a15.analyze_async("all bad"))
    assert len(bad_calls) == 3 and res_fail["fallback"] is True and res_fail["direction"] == "HOLD" and res_fail["confidence"] == pytest.approx(0.50)


# ---------------------------------------------------------------------------
# 3. ConsensusJudge.judge_async integration
# ---------------------------------------------------------------------------

class _StubAssistant:
    def __init__(self, response: Dict[str, Any]):
        self.response, self.calls = response, 0

    async def analyze_async(self, prompt: str) -> Dict[str, Any]:
        self.calls += 1
        return dict(self.response)


def test_consensus_judge_arbiter_contract():
    judge = ConsensusJudge()
    disc_buy = [AgentSignal("TechnicalAgent", "BUY", 0.85, 1.0, "b"), AgentSignal("OrderFlowAgent", "BUY", 0.85, 1.0, "b"), AgentSignal("SentimentAgent", "SELL", 0.65, 1.0, "s")]
    disc_sell = [AgentSignal("TechnicalAgent", "SELL", 0.85, 1.0, "s"), AgentSignal("OrderFlowAgent", "SELL", 0.85, 1.0, "s"), AgentSignal("SentimentAgent", "BUY", 0.65, 1.0, "b")]
    base_hold = [AgentSignal("TechnicalAgent", "BUY", 0.85, 1.0, "b"), AgentSignal("OrderFlowAgent", "SELL", 0.85, 1.0, "s"), AgentSignal("SentimentAgent", "HOLD", 0.60, 1.0, "h")]

    d_ok = _run(judge.judge_async(disc_buy, llm_assistant=_StubAssistant({"direction": "BUY", "confidence": 0.88, "rationale": "ok", "fallback": False}), use_llm=True))
    assert d_ok.direction == "BUY" and d_ok.llm_arbitrated is True

    d_veto = _run(judge.judge_async(disc_buy, llm_assistant=_StubAssistant({"direction": "HOLD", "confidence": 0.70, "rationale": "veto", "fallback": False}), use_llm=True))
    assert d_veto.direction == "HOLD" and d_veto.llm_arbitrated is True

    d_rev1 = _run(judge.judge_async(disc_buy, llm_assistant=_StubAssistant({"direction": "SELL", "confidence": 0.95, "rationale": "flip", "fallback": False}), use_llm=True))
    assert d_rev1.direction == "BUY" and d_rev1.llm_arbitrated is False

    d_rev2 = _run(judge.judge_async(disc_sell, llm_assistant=_StubAssistant({"direction": "BUY", "confidence": 0.95, "rationale": "flip", "fallback": False}), use_llm=True))
    assert d_rev2.direction == "SELL" and d_rev2.llm_arbitrated is False

    d_fb = _run(judge.judge_async(disc_buy, llm_assistant=_StubAssistant({"direction": "HOLD", "confidence": 0.50, "rationale": "err", "fallback": True}), use_llm=True))
    assert d_fb.direction == "BUY" and d_fb.llm_arbitrated is False

    s_hold = _StubAssistant({"direction": "BUY", "confidence": 0.99, "rationale": "ignored"})
    d_hold = _run(judge.judge_async(base_hold, llm_assistant=s_hold, use_llm=True))
    assert d_hold.direction == "HOLD" and d_hold.llm_arbitrated is False and s_hold.calls == 0


# ---------------------------------------------------------------------------
# 4. PaperTradingDaemon wiring & E2E cascade budget
# ---------------------------------------------------------------------------

class FakeLoader:
    async def get_candles(self, symbol: str, timeframe: str, limit: int = 1000, exchange: str = "binance"):
        return None

    async def close(self):
        return None


def _make_daemon(tmp_path, monkeypatch, db_name: str):
    monkeypatch.setattr(rps.PaperTradingDaemon, "_scalp_ml15_paths", staticmethod(lambda: []))
    eng = PaperTradingEngine(initial_capital=50_000.0, db_path=str(tmp_path / db_name), restore=False, max_concurrent_positions=5)
    return rps.PaperTradingDaemon(poll_interval_seconds=0.05, engine=eng, loader=FakeLoader(), enforce_gp_btc_macro=False, enable_realtime_monitor=False)


def test_daemon_provider_wiring_bogus_ollama_and_gemini(tmp_path, clean_env, caplog):
    d_def = _make_daemon(tmp_path, clean_env, "default.db")
    llm_def = d_def.engine.core.llm_assistant
    chain_def = llm_def._resolve_antigravity_model_chain()
    assert llm_def.provider == "antigravity" and llm_def.enabled is True and llm_def.timeout >= 15.0
    assert chain_def == ["gemini-4-hydrogen-low", "gemini-4-carbon-low", "gemini-4-neon-low"]
    assert d_def.engine.core.consensus_judge.llm_timeout_seconds > sum(
        llm_def._timeout_for_attempt(i, m) + 2.0 for i, m in enumerate(chain_def)
    )

    clean_env.setenv("LLM_ARBITER_PROVIDER", "gemini")
    d_gem = _make_daemon(tmp_path, clean_env, "gemini.db")
    assert d_gem.engine.core.llm_assistant.provider == "gemini" and d_gem.engine.core.llm_assistant.timeout >= 8.0
    assert d_gem.engine.core.consensus_judge.llm_timeout_seconds >= 16.5

    clean_env.setenv("LLM_ARBITER_PROVIDER", "ollama")
    d_oll = _make_daemon(tmp_path, clean_env, "ollama.db")
    assert d_oll.engine.core.llm_assistant.provider == "ollama" and d_oll.engine.core.llm_assistant.enabled is True
    assert d_oll.engine.core.consensus_judge.llm_timeout_seconds >= 8.0

    clean_env.setenv("LLM_ARBITER_PROVIDER", "bogus")
    with caplog.at_level(logging.WARNING, logger="ia_trader.paper_simulation"):
        d_bog = _make_daemon(tmp_path, clean_env, "bogus.db")
    assert d_bog.engine.core.llm_assistant.provider == "antigravity"
    assert any("bogus" in rec.getMessage() for rec in caplog.records)


def test_daemon_e2e_judge_budget_allows_third_stage_after_two_timeouts(tmp_path, clean_env):
    daemon = _make_daemon(tmp_path, clean_env, "e2e_budget.db")
    assistant = daemon.engine.core.llm_assistant
    judge = daemon.engine.core.consensus_judge
    chain = assistant._resolve_antigravity_model_chain()
    assert assistant.timeout >= 15.0
    assert chain == ["gemini-4-hydrogen-low", "gemini-4-carbon-low", "gemini-4-neon-low"]
    total_budget = sum(assistant._timeout_for_attempt(i, m) + 2.0 for i, m in enumerate(chain))
    assert judge.llm_timeout_seconds > total_budget

    fake_bin = _make_exec(tmp_path / "agy")
    clean_env.setattr(ca, "resolve_agy_binary", lambda cli_path=None: fake_bin)
    called_models: List[str] = []

    def two_timeouts_then_veto(binary, model_name, sys_inst, prompt, schema, timeout_s):
        called_models.append(model_name)
        if len(called_models) <= 2:
            time.sleep(0.05)
            raise TimeoutError(f"stage {len(called_models)} timed out")
        return {"direction": "HOLD", "confidence": 0.78, "rationale": "3rd stage veto"}

    clean_env.setattr(ca, "run_agy_arbiter_sync", two_timeouts_then_veto)
    disc_buy = [
        AgentSignal("TechnicalAgent", "BUY", 0.85, 1.0, "b"),
        AgentSignal("OrderFlowAgent", "BUY", 0.85, 1.0, "b"),
        AgentSignal("SentimentAgent", "SELL", 0.65, 1.0, "s"),
    ]
    decision = _run(judge.judge_async(disc_buy, llm_assistant=assistant, use_llm=True))
    assert called_models == chain
    assert decision.direction == "HOLD" and decision.confidence == pytest.approx(0.78) and decision.llm_arbitrated is True
