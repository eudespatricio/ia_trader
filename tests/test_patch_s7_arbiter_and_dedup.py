"""Independent clean-room behavioral pytest suite for Patch S7 Evolutionary contracts.

Contracts covered:
  1. Gemini Arbiter Cascade (chatgpt_assistant.py):
     - Primary success (gemini-4-hydrogen) with thinking_level="low", fallback=False, model="gemini-4-hydrogen".
     - Automatic cascade on primary failure (TimeoutError/RuntimeError/invalid JSON/asyncio.TimeoutError)
       through fallback models (gemini-3.6-flash, gemini-3.5-flash-lite with thinking_level="minimal"),
       stopping on first valid response.
     - gemini-decision-1 stage via REST v1beta/decisions (mocked urllib.request.urlopen): parses
       answers.direction.{choice, confidence, probabilities}, clamps confidence to [0, 1],
       rejects invalid directions/NaN, and returns fallback=False + model="gemini-decision-1".
     - GEMINI_ARBITER_FALLBACK_MODELS env parsing, deduplication, legacy prefix upgrade
       (gemini-2.5-* -> gemini-4-hydrogen), and all-stage failure returning fallback=True,
       direction="HOLD", confidence=0.50.
     - Per-attempt timeout allocation: primary=self.timeout; fallbacks capped lower
       (flash <= 3.5s, flash-lite <= 2.5s, decision-1 <= 2.0s).
  2. HOLD No-Op Guard (consensus_judge.py):
     - base_decision.direction == "HOLD" (including borderline/conflicting signals) returns HOLD
       with llm_arbitrated=False and ZERO calls to llm_assistant.analyze_async.
     - base_decision.direction in ("BUY", "SELL") with discordant high-confidence opposite vote
       calls llm_assistant.analyze_async, honors confirmation & HOLD veto, and rejects BUY<->SELL reversal.
  3. Daemon Config & Per-Bar Dedup (scripts/run_paper_simulation.py):
     - PaperTradingDaemon wires quality-first Gemini arbiter (timeout >= 8.0, chain
       gemini-4-hydrogen -> gemini-3.6-flash -> gemini-3.5-flash-lite -> gemini-decision-1,
       consensus_judge.llm_timeout_seconds >= 16.0).
     - SCALP per-bar rejection dedup: same closed 15m bar blocked by ML 15m calls predictor once,
       logs "bloqueado por ML 15m" once, keeps signal_funnel DB count at 1, evaluates next bar,
       and prunes >500 stale entries.
     - GOLDEN_POT committee rejection dedup: same (sym, bar_id, direction) rejected by committee
       (committee_disagree / veto) calls _committee_gate once, evaluates opposite direction or next bar,
       and prunes >500 stale entries.
     - Transient rejections (_flow_gate returning False -> gate_blocked) are NOT cached as bar-done
       so a subsequent call on the same bar re-evaluates and executes when flow turns favorable.

Strictly isolated: uses tmp_path SQLite DBs, mocks, and FakeLoader.
Never touches datasets/*.db or models/*.joblib and never makes real network calls.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import sqlite3
import sys
import time
import urllib.request
import uuid
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SCRIPTS_DIR = os.path.join(ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import chatgpt_assistant as ca  # noqa: E402
import scripts.run_paper_simulation as rps  # noqa: E402
from consensus_judge import AgentSignal, ConsensusJudge  # noqa: E402
from signal_generator import TradeSignal  # noqa: E402
from smart_trade import PaperTradingEngine  # noqa: E402


GP_BAR_MS = rps.GP_BAR_MS
SCALP_BAR_MS = rps.SCALP_BAR_MS
HOUR_MS = 3_600_000


def _run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# Helpers for Contract 1: Gemini Arbiter Cascade
# ---------------------------------------------------------------------------

@pytest.fixture
def clean_gemini_env(monkeypatch):
    for key in (
        "LLM_ARBITER_PROVIDER",
        "ANTIGRAVITY_ARBITER_MODEL",
        "ANTIGRAVITY_ARBITER_FALLBACK_MODELS",
        "GEMINI_ARBITER_MODEL",
        "GEMINI_ARBITER_FALLBACK_MODELS",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


def _install_mock_genai(monkeypatch, handler):
    """Patch google.genai.Client so interactions.create delegates to `handler(kw)`."""
    import google.genai as genai

    calls: List[Dict[str, Any]] = []

    class _Interactions:
        def create(self, **kw):
            calls.append(kw)
            res = handler(kw)
            if isinstance(res, BaseException):
                raise res
            return SimpleNamespace(output_text=res)

    class _Models:
        def generate_content(self, *args, **kwargs):
            raise AssertionError("Legacy models.generate_content must not be used")

    class _Client:
        def __init__(self, api_key=None, **kw):
            self.interactions = _Interactions()
            self.models = _Models()

    monkeypatch.setattr(genai, "Client", _Client)
    return calls


class _FakeHTTPResponse:
    def __init__(self, payload: Any):
        raw = payload if isinstance(payload, (bytes, str)) else json.dumps(payload)
        self._buf = raw.encode("utf-8") if isinstance(raw, str) else raw

    def read(self) -> bytes:
        return self._buf

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def _install_mock_urlopen(monkeypatch, handler):
    """Patch urllib.request.urlopen so no real HTTP traffic occurs."""
    requests_log: List[Tuple[urllib.request.Request, Optional[float]]] = []

    def fake_urlopen(req, timeout=None):
        requests_log.append((req, timeout))
        res = handler(req, timeout)
        if isinstance(res, BaseException):
            raise res
        return _FakeHTTPResponse(res)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return requests_log


def _gemini_assistant(**kwargs) -> ca.ChatGPTAssistant:
    defaults: Dict[str, Any] = {
        "api_key": f"test-key-{uuid.uuid4().hex[:8]}",
        "provider": "gemini",
        "enabled": True,
        "timeout": 8.0,
    }
    defaults.update(kwargs)
    return ca.ChatGPTAssistant(**defaults)


# ---------------------------------------------------------------------------
# Contract 1 Tests: Gemini Arbiter Cascade
# ---------------------------------------------------------------------------

def test_gemini_cascade_primary_success_low_thinking(clean_gemini_env):
    calls = _install_mock_genai(
        clean_gemini_env,
        lambda kw: json.dumps({"direction": "BUY", "confidence": 0.84, "rationale": "primary ok"}),
    )
    assistant = _gemini_assistant(timeout=8.0)
    res = _run(assistant.analyze_async("audit signal"))

    assert res == {
        "direction": "BUY",
        "confidence": pytest.approx(0.84),
        "rationale": "primary ok",
        "model": "gemini-4-hydrogen",
        "fallback": False,
    }
    assert len(calls) == 1
    assert calls[0]["model"] == "gemini-4-hydrogen"
    assert calls[0]["store"] is False
    assert calls[0]["generation_config"]["thinking_level"] == "low"
    assert calls[0]["timeout"] == pytest.approx(8.0)


@pytest.mark.parametrize(
    "primary_failure",
    [
        TimeoutError("primary timed out"),
        RuntimeError("503 upstream"),
        "not-valid-json{{{",
        json.dumps({"direction": "UNKNOWN", "confidence": 0.7, "rationale": "bad dir"}),
        "",
    ],
)
def test_gemini_cascade_falls_back_to_flash_on_primary_failure_and_stops(clean_gemini_env, primary_failure):
    def handler(kw):
        if kw["model"] == "gemini-4-hydrogen":
            return primary_failure
        if kw["model"] == "gemini-3.6-flash":
            return json.dumps({"direction": "SELL", "confidence": 0.78, "rationale": "flash ok"})
        raise AssertionError(f"Should have stopped at gemini-3.6-flash, got {kw['model']}")

    calls = _install_mock_genai(clean_gemini_env, handler)
    assistant = _gemini_assistant(timeout=8.0)
    res = _run(assistant.analyze_async("audit conflict"))

    assert res["fallback"] is False
    assert res["model"] == "gemini-3.6-flash"
    assert res["direction"] == "SELL"
    assert res["confidence"] == pytest.approx(0.78)
    assert len(calls) == 2
    assert calls[0]["model"] == "gemini-4-hydrogen"
    assert calls[0]["generation_config"]["thinking_level"] == "low"
    assert calls[1]["model"] == "gemini-3.6-flash"
    assert calls[1]["generation_config"]["thinking_level"] == "minimal"


def test_gemini_cascade_falls_back_to_flash_lite_after_second_failure(clean_gemini_env):
    def handler(kw):
        if kw["model"] in ("gemini-4-hydrogen", "gemini-3.6-flash"):
            return RuntimeError(f"{kw['model']} failed")
        if kw["model"] == "gemini-3.5-flash-lite":
            return json.dumps({"direction": "HOLD", "confidence": 0.65, "rationale": "lite veto"})
        raise AssertionError(f"Unexpected model {kw['model']}")

    calls = _install_mock_genai(clean_gemini_env, handler)
    assistant = _gemini_assistant(timeout=8.0)
    res = _run(assistant.analyze_async("audit conflict"))

    assert [c["model"] for c in calls] == [
        "gemini-4-hydrogen",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
    ]
    assert calls[2]["generation_config"]["thinking_level"] == "minimal"
    assert res["fallback"] is False
    assert res["model"] == "gemini-3.5-flash-lite"
    assert res["direction"] == "HOLD"
    assert res["confidence"] == pytest.approx(0.65)


def test_gemini_cascade_handles_asyncio_timeout_on_primary(clean_gemini_env):
    def handler(kw):
        if kw["model"] == "gemini-4-hydrogen":
            time.sleep(0.7)
            return json.dumps({"direction": "BUY", "confidence": 0.9, "rationale": "late"})
        return json.dumps({"direction": "BUY", "confidence": 0.72, "rationale": "fast flash"})

    calls = _install_mock_genai(clean_gemini_env, handler)
    assistant = _gemini_assistant(timeout=0.5)
    res = _run(assistant.analyze_async("audit timeout"))

    assert res["fallback"] is False
    assert res["model"] == "gemini-3.6-flash"
    assert len(calls) == 2


def test_gemini_decision_1_stage_rest_contract_clamping_and_validation(clean_gemini_env):
    _install_mock_genai(clean_gemini_env, lambda kw: RuntimeError("interactions unavailable"))
    req_log = _install_mock_urlopen(
        clean_gemini_env,
        lambda req, to: {
            "answers": {
                "direction": {
                    "choice": "SELL",
                    "confidence": 1.42,
                    "probabilities": {"BUY": 0.05, "SELL": 0.88, "HOLD": 0.07},
                }
            }
        },
    )
    assistant = _gemini_assistant(
        api_key="dec-secret-key",
        timeout=8.0,
        fallback_models=("gemini-decision-1",),
    )
    res = _run(assistant.analyze_async("decide risk"))

    assert res["fallback"] is False
    assert res["model"] == "gemini-decision-1"
    assert res["direction"] == "SELL"
    assert res["confidence"] == pytest.approx(1.0)  # clamped from 1.42 -> 1.0
    assert "SELL=0.88" in res["rationale"]
    assert len(req_log) == 1
    req, timeout_used = req_log[0]
    assert req.full_url == "https://generativelanguage.googleapis.com/v1beta/decisions"
    assert req.get_header("X-goog-api-key") == "dec-secret-key"
    assert req.get_header("Content-type") == "application/json"
    body = json.loads(req.data.decode("utf-8"))
    assert body["model"] == "gemini-decision-1"
    assert body["input"] == "decide risk"
    assert "direction" in body["questions"]
    assert timeout_used == pytest.approx(2.0)

    # Negative confidence clamps to 0.0
    _install_mock_urlopen(
        clean_gemini_env,
        lambda req, to: {"answers": {"direction": {"choice": "BUY", "confidence": -0.3}}},
    )
    res_neg = _run(assistant.analyze_async("decide neg"))
    assert res_neg["fallback"] is False
    assert res_neg["model"] == "gemini-decision-1"
    assert res_neg["confidence"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "bad_decision_payload",
    [
        {"answers": {"direction": {"choice": "WAIT", "confidence": 0.8}}},
        {"answers": {"direction": {"choice": "BUY", "confidence": float("nan")}}},
        {"answers": {"direction": {"choice": "BUY", "confidence": "nan"}}},
        {"answers": {"direction": {"confidence": 0.8}}},
        {"answers": {}},
    ],
)
def test_gemini_decision_1_rejects_invalid_direction_or_nan(clean_gemini_env, bad_decision_payload):
    _install_mock_genai(clean_gemini_env, lambda kw: RuntimeError("primary down"))

    def fake_urlopen(req, timeout=None):
        # json.dumps allows NaN in Python by default if float("nan"), serialize cleanly
        return _FakeHTTPResponse(json.dumps(bad_decision_payload))

    clean_gemini_env.setattr(urllib.request, "urlopen", fake_urlopen)
    clean_gemini_env.setenv("GEMINI_ARBITER_FALLBACK_MODELS", "gemini-decision-1")

    assistant = _gemini_assistant(timeout=8.0)
    res = _run(assistant.analyze_async("bad decision response"))

    assert res["fallback"] is True
    assert res["direction"] == "HOLD"
    assert res["confidence"] == pytest.approx(0.50)


def test_gemini_env_fallback_parsing_dedup_legacy_upgrade_and_all_failure(clean_gemini_env):
    clean_gemini_env.setenv(
        "GEMINI_ARBITER_FALLBACK_MODELS",
        "gemini-3.6-flash, gemini-2.5-flash, gemini-3.6-flash, ollama-local, gemini-2.5-pro, gemini-decision-1",
    )
    assistant = _gemini_assistant(model="gemini-2.5-flash", timeout=8.0)
    chain = assistant._resolve_gemini_model_chain()
    assert chain == ["gemini-4-hydrogen", "gemini-3.6-flash", "gemini-decision-1"]

    calls = _install_mock_genai(clean_gemini_env, lambda kw: RuntimeError("all interactions down"))
    req_log = _install_mock_urlopen(clean_gemini_env, lambda req, to: RuntimeError("decisions down"))

    res = _run(assistant.analyze_async("all fail"))
    assert [c["model"] for c in calls] == ["gemini-4-hydrogen", "gemini-3.6-flash"]
    assert len(req_log) == 1
    assert res["fallback"] is True
    assert res["direction"] == "HOLD"
    assert res["confidence"] == pytest.approx(0.50)
    assert "cascata Gemini" in res["rationale"]


def test_gemini_per_attempt_timeout_allocation(clean_gemini_env):
    assistant = _gemini_assistant(
        timeout=8.0,
        fallback_models=("gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-decision-1"),
    )
    assert assistant._timeout_for_attempt(0, "gemini-4-hydrogen") == pytest.approx(8.0)
    assert assistant._timeout_for_attempt(1, "gemini-3.6-flash") <= 3.5
    assert assistant._timeout_for_attempt(2, "gemini-3.5-flash-lite") <= 2.5
    assert assistant._timeout_for_attempt(3, "gemini-decision-1") <= 2.0

    # End-to-end verification of timeout values forwarded to each transport
    calls = _install_mock_genai(clean_gemini_env, lambda kw: RuntimeError("fail"))
    req_log = _install_mock_urlopen(clean_gemini_env, lambda req, to: RuntimeError("fail"))
    res = _run(assistant.analyze_async("check timeouts"))
    assert res["fallback"] is True
    assert [c["timeout"] for c in calls] == [pytest.approx(8.0), pytest.approx(3.5), pytest.approx(2.5)]
    assert req_log[0][1] == pytest.approx(2.0)

    # Lower self.timeout propagates as min(base, cap)
    short = _gemini_assistant(timeout=1.5)
    assert short._timeout_for_attempt(0, "gemini-4-hydrogen") == pytest.approx(1.5)
    assert short._timeout_for_attempt(1, "gemini-3.6-flash") == pytest.approx(1.5)
    assert short._timeout_for_attempt(2, "gemini-3.5-flash-lite") == pytest.approx(1.5)
    assert short._timeout_for_attempt(3, "gemini-decision-1") == pytest.approx(1.5)


# ---------------------------------------------------------------------------
# Helpers & Tests for Contract 2: HOLD No-Op Guard (consensus_judge.py)
# ---------------------------------------------------------------------------

class _SpyLLMAssistant:
    def __init__(self, response: Dict[str, Any]):
        self.response = response
        self.calls: int = 0
        self.prompts: List[str] = []

    async def analyze_async(self, prompt: str) -> Dict[str, Any]:
        self.calls += 1
        self.prompts.append(prompt)
        return dict(self.response)


@pytest.mark.parametrize(
    "signals",
    [
        # Primary opposition: Technical=BUY vs OrderFlow=SELL -> deterministic HOLD despite discordant votes
        [
            AgentSignal("TechnicalAgent", "BUY", 0.85, 1.0, "tech buy"),
            AgentSignal("OrderFlowAgent", "SELL", 0.85, 1.0, "flow sell"),
            AgentSignal("SentimentAgent", "BUY", 0.70, 1.0, "sent buy"),
        ],
        # Borderline score between -0.30 and +0.30 with conflicting high-conviction votes
        [
            AgentSignal("TechnicalAgent", "BUY", 0.65, 1.0, "weak tech buy"),
            AgentSignal("OrderFlowAgent", "HOLD", 0.80, 1.0, "flow flat"),
            AgentSignal("SentimentAgent", "SELL", 0.65, 1.0, "sent sell"),
        ],
        # Insufficient directional quorum (only 1 BUY, OrderFlow HOLD, Sentiment SELL) -> HOLD
        [
            AgentSignal("TechnicalAgent", "BUY", 0.80, 1.0, "tech buy"),
            AgentSignal("OrderFlowAgent", "HOLD", 0.50, 1.0, "flow hold"),
            AgentSignal("SentimentAgent", "SELL", 0.62, 1.0, "sent sell"),
        ],
    ],
)
def test_hold_noop_guard_never_calls_llm_when_base_decision_is_hold(signals):
    judge = ConsensusJudge()
    spy = _SpyLLMAssistant({"direction": "BUY", "confidence": 0.95, "rationale": "would be ignored"})
    decision = _run(judge.judge_async(signals, llm_assistant=spy, use_llm=True))

    assert decision.direction == "HOLD"
    assert decision.llm_arbitrated is False
    assert spy.calls == 0


def test_directional_discordant_calls_llm_and_honors_confirm_veto_and_blocks_reversal():
    judge = ConsensusJudge()
    discordant_buy = [
        AgentSignal("TechnicalAgent", "BUY", 0.85, 1.0, "tech buy"),
        AgentSignal("OrderFlowAgent", "BUY", 0.85, 1.0, "flow buy"),
        AgentSignal("SentimentAgent", "SELL", 0.65, 1.0, "sent sell"),
    ]
    discordant_sell = [
        AgentSignal("TechnicalAgent", "SELL", 0.85, 1.0, "tech sell"),
        AgentSignal("OrderFlowAgent", "SELL", 0.85, 1.0, "flow sell"),
        AgentSignal("SentimentAgent", "BUY", 0.65, 1.0, "sent buy"),
    ]

    # 1. Confirmation: BUY -> BUY
    spy_confirm = _SpyLLMAssistant({"direction": "BUY", "confidence": 0.91, "rationale": "confirmed"})
    dec_confirm = _run(judge.judge_async(discordant_buy, llm_assistant=spy_confirm, use_llm=True))
    assert spy_confirm.calls == 1
    assert dec_confirm.direction == "BUY"
    assert dec_confirm.confidence == pytest.approx(0.91)
    assert dec_confirm.llm_arbitrated is True

    # 2. HOLD veto: BUY -> HOLD
    spy_veto = _SpyLLMAssistant({"direction": "HOLD", "confidence": 0.72, "rationale": "risk veto"})
    dec_veto = _run(judge.judge_async(discordant_buy, llm_assistant=spy_veto, use_llm=True))
    assert spy_veto.calls == 1
    assert dec_veto.direction == "HOLD"
    assert dec_veto.llm_arbitrated is True

    # 3. BUY -> SELL reversal rejected (keeps deterministic BUY)
    spy_rev_sell = _SpyLLMAssistant({"direction": "SELL", "confidence": 0.96, "rationale": "flip sell"})
    dec_rev_sell = _run(judge.judge_async(discordant_buy, llm_assistant=spy_rev_sell, use_llm=True))
    assert spy_rev_sell.calls == 1
    assert dec_rev_sell.direction == "BUY"
    assert dec_rev_sell.llm_arbitrated is False

    # 4. SELL -> BUY reversal rejected (keeps deterministic SELL)
    spy_rev_buy = _SpyLLMAssistant({"direction": "BUY", "confidence": 0.96, "rationale": "flip buy"})
    dec_rev_buy = _run(judge.judge_async(discordant_sell, llm_assistant=spy_rev_buy, use_llm=True))
    assert spy_rev_buy.calls == 1
    assert dec_rev_buy.direction == "SELL"
    assert dec_rev_buy.llm_arbitrated is False


# ---------------------------------------------------------------------------
# Helpers for Contract 3: Daemon Config & Bar Dedup
# ---------------------------------------------------------------------------

class FakeLoader:
    """Minimal loader named FakeLoader so daemon offline/test defaults activate cleanly."""

    def __init__(self, data_by_key: Optional[Dict[Tuple[str, str], pd.DataFrame]] = None):
        self.data_by_key = data_by_key or {}

    async def get_candles(self, symbol: str, timeframe: str, limit: int = 1000, exchange: str = "binance"):
        df = self.data_by_key.get((symbol, timeframe))
        if df is None:
            df = self.data_by_key.get((symbol, "*"))
        return df.copy() if df is not None else pd.DataFrame()

    async def close(self):
        return None


class _OneScanner:
    def __init__(self, symbol: str = "SOLUSDT"):
        self.symbol = symbol

    async def scan_market(self, force_refresh: bool = False):
        return {
            "top_swings": [{"symbol": self.symbol, "volume_24h_usd": 500e6}],
            "top_scalps": [],
        }

    async def close(self):
        return None


class _MatchTape:
    def __init__(self, db_path: str):
        self.db_path = db_path

    def evaluate(self, symbol, direction, now_ms=None, allow_live_fallback=True):
        return {
            "vote": direction,
            "status": "OK",
            "reason": "ok",
            "features": {
                "taker_imb_5m": 0.35 if direction == "BUY" else -0.35,
                "book_imb_10": 0.25 if direction == "BUY" else -0.25,
                "microprice_dev": 0.5,
                "spread_bps": 1.0,
            },
        }


def _make_engine(tmp_path, db_name: str) -> PaperTradingEngine:
    return PaperTradingEngine(
        initial_capital=50_000.0,
        db_path=str(tmp_path / db_name),
        restore=False,
        max_concurrent_positions=10,
    )


def _make_daemon(
    tmp_path,
    db_name: str,
    loader: Optional[FakeLoader] = None,
    symbol: str = "SOLUSDT",
    use_scalp_squeeze_ml15: Optional[bool] = None,
    monkeypatch: Optional[Any] = None,
) -> rps.PaperTradingDaemon:
    if monkeypatch is not None:
        monkeypatch.setattr(rps.PaperTradingDaemon, "_scalp_ml15_paths", staticmethod(lambda: []))
    eng = _make_engine(tmp_path, db_name)
    return rps.PaperTradingDaemon(
        poll_interval_seconds=0.005,
        engine=eng,
        loader=loader or FakeLoader(),
        golden_pot_agent=_OneScanner(symbol=symbol),
        tape_agent=_MatchTape(str(tmp_path / f"micro_{db_name}")),
        enforce_gp_btc_macro=False,
        enable_realtime_monitor=False,
        use_scalp_squeeze_ml15=use_scalp_squeeze_ml15,
    )


def _funnel_db_count(daemon: rps.PaperTradingDaemon, strategy: str, stage: str) -> int:
    daemon.engine.funnel_flush()
    with sqlite3.connect(daemon.engine.db_path) as con:
        row = con.execute(
            "SELECT COALESCE(SUM(count), 0) FROM signal_funnel WHERE strategy = ? AND stage = ?",
            (strategy, stage),
        ).fetchone()
    return int(row[0]) if row else 0


def _scalp_squeeze_df(ts_last: int, n_bars: int = 210) -> pd.DataFrame:
    """Build synthetic 15m DataFrame triggering SCALP Squeeze Keltner BUY on the last closed bar."""
    start = ts_last - (n_bars - 1) * SCALP_BAR_MS
    rows = []
    for i in range(n_bars):
        ts = start + i * SCALP_BAR_MS
        if i < n_bars - 1:
            # Tight BB inside Keltner (1.5 * ATR = 1.5 -> bb_hi/lo within ±0.8)
            rows.append({
                "timestamp": ts,
                "open": 100.0,
                "high": 100.5,
                "low": 99.5,
                "close": 100.0,
                "volume": 500.0,
                "atr_14": 1.0,
                "sma_200": 95.0,
                "bb_high": 100.8,
                "bb_low": 99.2,
                "volume_zscore_20": 0.1,
                "rsi_14": 50.0,
                "dist_vwap_pct": 0.0,
            })
        else:
            # Breakout candle: close > open, close > kc_hi (~100 + 1.5*1.0 = 101.5), natr_bps = 100 >= 35
            rows.append({
                "timestamp": ts,
                "open": 100.2,
                "high": 104.0,
                "low": 100.0,
                "close": 103.8,
                "volume": 2500.0,
                "atr_14": 1.0,
                "sma_200": 95.0,
                "bb_high": 104.0,
                "bb_low": 99.0,
                "volume_zscore_20": 2.0,
                "rsi_14": 60.0,
                "dist_vwap_pct": 0.5,
            })
    return pd.DataFrame(rows)


def _bull_1h_df(ts_last_15m: int, n_bars: int = 210) -> pd.DataFrame:
    end_1h = ((ts_last_15m // HOUR_MS) - 1) * HOUR_MS
    start = end_1h - (n_bars - 1) * HOUR_MS
    return pd.DataFrame(
        {
            "timestamp": [start + i * HOUR_MS for i in range(n_bars)],
            "open": [95.0] * (n_bars - 1) + [102.0],
            "high": [96.0] * (n_bars - 1) + [104.0],
            "low": [94.0] * (n_bars - 1) + [101.0],
            "close": [95.0] * (n_bars - 1) + [103.0],
            "volume": [1000.0] * n_bars,
        }
    )


def _gp_trigger_df(ts_last: int, *, side: str = "BUY", n_bars: int = 210) -> pd.DataFrame:
    """Build synthetic 5m DataFrame triggering gp_momentum_trigger WITHOUT climax exhaustion."""
    start = ts_last - (n_bars - 1) * GP_BAR_MS
    rows = []
    for i in range(n_bars):
        ts = start + i * GP_BAR_MS
        if i < n_bars - 1:
            rows.append({
                "timestamp": ts,
                "open": 100.0,
                "high": 100.5,
                "low": 99.5,
                "close": 100.0,
                "volume": 500.0,
                "atr_14": 1.0,
                "sma_200": 98.0,
                "volume_zscore_20": 0.1,
                "rsi_14": 52.0,
            })
        elif side == "BUY":
            # ATR=2.0 (>=1.3x med 1.0), range=3.0 (1.5x ATR >= 1.1), vol_z=2.0, close near high, rsi=58 (no climax)
            rows.append({
                "timestamp": ts,
                "open": 100.0,
                "high": 102.5,
                "low": 99.5,
                "close": 102.2,
                "volume": 2500.0,
                "atr_14": 2.0,
                "sma_200": 98.0,
                "volume_zscore_20": 2.0,
                "rsi_14": 58.0,
            })
        else:
            rows.append({
                "timestamp": ts,
                "open": 100.0,
                "high": 100.5,
                "low": 97.5,
                "close": 97.8,
                "volume": 2500.0,
                "atr_14": 2.0,
                "sma_200": 102.0,
                "volume_zscore_20": 2.0,
                "rsi_14": 42.0,
            })
    return pd.DataFrame(rows)


def _dummy_committee_signal(symbol: str, direction: str, price: float, atr: float, ts: int) -> TradeSignal:
    sgn = 1.0 if direction == "BUY" else -1.0
    return TradeSignal(
        signal_id=f"test_{symbol}_{ts}_{direction}_{uuid.uuid4().hex[:6]}",
        timestamp=ts,
        symbol=symbol,
        direction=direction,
        entry_price=price,
        stop_loss=price - sgn * 1.5 * atr,
        take_profit=price + sgn * 3.0 * atr,
        atr=atr,
        confidence=0.85,
        consensus_score=sgn * 0.80,
        position_size=1000.0,
        risk_dollars=50.0,
        rationale="test committee agree",
        metrics={"regime_alignment": True},
    )


# ---------------------------------------------------------------------------
# Contract 3 Tests: Daemon Config & Per-Bar Dedup
# ---------------------------------------------------------------------------

def test_daemon_wires_quality_first_gemini_arbiter_cascade(tmp_path, clean_gemini_env):
    # Padrão atual: árbitro direcionado ao Antigravity CLI oficial (`agy`)
    daemon = _make_daemon(tmp_path, "daemon_cfg_agy.db", monkeypatch=clean_gemini_env)
    llm = daemon.engine.core.llm_assistant
    judge = daemon.engine.core.consensus_judge

    assert llm.enabled is True
    assert llm.provider == "antigravity"
    assert llm.timeout >= 12.0
    assert llm._resolve_antigravity_model_chain() == [
        "gemini-4-hydrogen-low",
        "gemini-3.8-flash-medium",
        "gemini-3.6-flash-medium",
    ]
    assert judge.llm_timeout_seconds >= 24.0

    # Override explícito LLM_ARBITER_PROVIDER=gemini preserva cascata legada da API Gemini
    clean_gemini_env.setenv("LLM_ARBITER_PROVIDER", "gemini")
    daemon_gem = _make_daemon(tmp_path, "daemon_cfg.db", monkeypatch=clean_gemini_env)
    core_gem = daemon_gem.engine.core
    llm_gem = core_gem.llm_assistant
    judge_gem = core_gem.consensus_judge

    assert llm_gem.enabled is True
    assert llm_gem.provider == "gemini"
    assert llm_gem.timeout >= 8.0
    assert llm_gem._resolve_gemini_model_chain() == [
        "gemini-4-hydrogen",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "gemini-decision-1",
    ]
    assert judge_gem.llm_timeout_seconds >= 16.0


def test_scalp_per_bar_ml15_rejection_dedup_next_bar_and_pruning(tmp_path, monkeypatch, caplog):
    loader = FakeLoader()
    daemon = _make_daemon(
        tmp_path,
        "scalp_dedup.db",
        loader=loader,
        symbol="SOLUSDT",
        use_scalp_squeeze_ml15=True,
        monkeypatch=monkeypatch,
    )
    daemon.scalp_symbols = ["SOLUSDT"]
    daemon._compute_swing_features = lambda df: df.copy()

    ml_calls: List[int] = []

    def fake_ml15(latest, df_feat=None, sym=None, decision_ts_ms=None):
        ml_calls.append(int(latest["timestamp"]))
        return (0.20, 0.30)  # < SCALP_ML15_MIN_PROB (0.45)

    daemon._predict_scalp_ml15_probs = fake_ml15  # type: ignore[method-assign]

    now_ms = int(time.time() * 1000)
    ts_bar1 = ((now_ms // SCALP_BAR_MS) - 4) * SCALP_BAR_MS
    ts_bar2 = ts_bar1 + SCALP_BAR_MS
    ts_bar3 = ts_bar2 + SCALP_BAR_MS
    bar3_id = ts_bar3 // SCALP_BAR_MS

    def _ml15_log_count() -> int:
        return sum(1 for r in caplog.records if "bloqueado por ML 15m" in r.getMessage())

    with caplog.at_level(logging.INFO, logger="ia_trader.paper_simulation"):
        # 1st call on bar1 -> ML15 called once, logged once, funnel count == 1
        loader.data_by_key = {
            ("SOLUSDT", "15m"): _scalp_squeeze_df(ts_bar1),
            ("SOLUSDT", "1h"): _bull_1h_df(ts_bar1),
        }
        _run(daemon.evaluate_scalp_opportunities())
        assert len(ml_calls) == 1
        assert _ml15_log_count() == 1
        assert _funnel_db_count(daemon, "SCALP", "reject:low_confidence") == 1

        # Repeated call on SAME bar1 -> deduped: ML15 still 1, log still 1, funnel DB count still 1
        _run(daemon.evaluate_scalp_opportunities())
        assert len(ml_calls) == 1
        assert _ml15_log_count() == 1
        assert _funnel_db_count(daemon, "SCALP", "reject:low_confidence") == 1

        # Next closed 15m bar (bar2) -> evaluated again
        loader.data_by_key = {
            ("SOLUSDT", "15m"): _scalp_squeeze_df(ts_bar2),
            ("SOLUSDT", "1h"): _bull_1h_df(ts_bar2),
        }
        _run(daemon.evaluate_scalp_opportunities())
        assert len(ml_calls) == 2
        assert _ml15_log_count() == 2
        assert _funnel_db_count(daemon, "SCALP", "reject:low_confidence") == 2

        # Prune >500 stale entries when recording bar3 rejection
        daemon._scalp_rejected_bars = {
            ("STALEUSDT", bar3_id - 20 - idx): (ts_bar3 - 999_999, "low_confidence")
            for idx in range(510)
        }
        recent_key = ("RECENTUSDT", bar3_id - 5)
        daemon._scalp_rejected_bars[recent_key] = (ts_bar3 - 5 * SCALP_BAR_MS, "low_confidence")
        assert len(daemon._scalp_rejected_bars) == 511

        loader.data_by_key = {
            ("SOLUSDT", "15m"): _scalp_squeeze_df(ts_bar3),
            ("SOLUSDT", "1h"): _bull_1h_df(ts_bar3),
        }
        _run(daemon.evaluate_scalp_opportunities())
        assert len(ml_calls) == 3
        assert len(daemon._scalp_rejected_bars) == 2
        assert recent_key in daemon._scalp_rejected_bars
        assert ("SOLUSDT", bar3_id) in daemon._scalp_rejected_bars


@pytest.mark.parametrize("reject_reason", ["committee_disagree", "veto"])
def test_golden_pot_committee_rejection_dedup_flip_next_bar_and_pruning(tmp_path, monkeypatch, reject_reason):
    loader = FakeLoader()
    daemon = _make_daemon(tmp_path, f"gp_dedup_{reject_reason}.db", loader=loader, symbol="SOLUSDT", monkeypatch=monkeypatch)
    daemon._compute_swing_features = lambda df: df.copy()

    committee_calls: List[Tuple[str, int, str]] = []

    async def fake_committee(label, sym, direction, latest, close, atr, ts, min_conf, df_feat=None, bar_ms=0):
        committee_calls.append((sym, int(ts), direction))
        daemon._committee_reject = reject_reason
        return None

    daemon._committee_gate = fake_committee  # type: ignore[method-assign]

    now_ms = int(time.time() * 1000)
    ts_bar1 = ((now_ms // GP_BAR_MS) - 4) * GP_BAR_MS
    bar1_id = ts_bar1 // GP_BAR_MS
    ts_bar2 = ts_bar1 + GP_BAR_MS
    ts_bar3 = ts_bar2 + GP_BAR_MS
    bar3_id = ts_bar3 // GP_BAR_MS

    # 1. Repeated evaluation for SAME (SOLUSDT, bar1, BUY) -> _committee_gate called ONCE
    loader.data_by_key = {("SOLUSDT", "5m"): _gp_trigger_df(ts_bar1, side="BUY")}
    _run(daemon.evaluate_golden_pot_opportunities())
    assert len(committee_calls) == 1
    assert _funnel_db_count(daemon, "GOLDEN_POT", f"reject:{reject_reason}") == 1

    _run(daemon.evaluate_golden_pot_opportunities())
    assert len(committee_calls) == 1
    assert _funnel_db_count(daemon, "GOLDEN_POT", f"reject:{reject_reason}") == 1

    # 2. Opposite direction (SELL) on SAME bar1 -> IS evaluated
    loader.data_by_key = {("SOLUSDT", "5m"): _gp_trigger_df(ts_bar1, side="SELL")}
    _run(daemon.evaluate_golden_pot_opportunities())
    assert len(committee_calls) == 2
    assert committee_calls[-1] == ("SOLUSDT", ts_bar1, "SELL")
    assert ("SOLUSDT", bar1_id, "BUY") in daemon._gp_committee_rejected_bars
    assert ("SOLUSDT", bar1_id, "SELL") in daemon._gp_committee_rejected_bars

    # 3. Next bar (bar2, BUY) -> IS evaluated
    loader.data_by_key = {("SOLUSDT", "5m"): _gp_trigger_df(ts_bar2, side="BUY")}
    _run(daemon.evaluate_golden_pot_opportunities())
    assert len(committee_calls) == 3
    assert committee_calls[-1] == ("SOLUSDT", ts_bar2, "BUY")
    assert _funnel_db_count(daemon, "GOLDEN_POT", f"reject:{reject_reason}") == 2

    # 4. Prune >500 stale entries when bar3 is rejected
    daemon._gp_committee_rejected_bars = {
        ("STALEUSDT", bar3_id - 20 - idx, "BUY"): reject_reason for idx in range(510)
    }
    recent_key = ("RECENTUSDT", bar3_id - 5, "BUY")
    daemon._gp_committee_rejected_bars[recent_key] = reject_reason
    assert len(daemon._gp_committee_rejected_bars) == 511

    loader.data_by_key = {("SOLUSDT", "5m"): _gp_trigger_df(ts_bar3, side="BUY")}
    _run(daemon.evaluate_golden_pot_opportunities())
    assert len(committee_calls) == 4
    assert len(daemon._gp_committee_rejected_bars) == 2
    assert recent_key in daemon._gp_committee_rejected_bars
    assert ("SOLUSDT", bar3_id, "BUY") in daemon._gp_committee_rejected_bars


def test_transient_flow_gate_rejection_not_cached_as_bar_done_golden_pot_and_scalp(tmp_path, monkeypatch):
    now_ms = int(time.time() * 1000)

    # --- GOLDEN_POT transient _flow_gate rejection ---
    ts_gp = ((now_ms // GP_BAR_MS) - 4) * GP_BAR_MS
    gp_bar_id = ts_gp // GP_BAR_MS
    gp_loader = FakeLoader({("SOLUSDT", "5m"): _gp_trigger_df(ts_gp, side="BUY")})
    gp_daemon = _make_daemon(tmp_path, "gp_transient.db", loader=gp_loader, symbol="SOLUSDT", monkeypatch=monkeypatch)
    gp_daemon._compute_swing_features = lambda df: df.copy()

    async def gp_ok_committee(label, sym, direction, latest, close, atr, ts, min_conf, df_feat=None, bar_ms=0):
        return _dummy_committee_signal(sym, direction, close, atr, ts)

    gp_daemon._committee_gate = gp_ok_committee  # type: ignore[method-assign]
    gp_flow_outcomes = [False, True]
    gp_flow_calls = 0

    def gp_flow_gate(*args, **kwargs):
        nonlocal gp_flow_calls
        res = gp_flow_outcomes[gp_flow_calls]
        gp_flow_calls += 1
        return res

    gp_daemon._flow_gate = gp_flow_gate  # type: ignore[method-assign]

    _run(gp_daemon.evaluate_golden_pot_opportunities())
    assert gp_flow_calls == 1
    assert len(gp_daemon.engine.positions) == 0
    assert ("SOLUSDT", gp_bar_id, "BUY") not in gp_daemon._gp_committee_rejected_bars
    assert _funnel_db_count(gp_daemon, "GOLDEN_POT", "reject:gate_blocked") == 1

    # Second call on SAME bar with favorable flow -> re-evaluates and executes
    _run(gp_daemon.evaluate_golden_pot_opportunities())
    assert gp_flow_calls == 2
    assert len(gp_daemon.engine.positions) == 1
    assert next(iter(gp_daemon.engine.positions.values())).strategy_type == "GOLDEN_POT"

    # --- SCALP transient _flow_gate rejection ---
    ts_sc = ((now_ms // SCALP_BAR_MS) - 4) * SCALP_BAR_MS
    sc_bar_id = ts_sc // SCALP_BAR_MS
    sc_loader = FakeLoader(
        {
            ("SOLUSDT", "15m"): _scalp_squeeze_df(ts_sc),
            ("SOLUSDT", "1h"): _bull_1h_df(ts_sc),
        }
    )
    sc_daemon = _make_daemon(
        tmp_path,
        "scalp_transient.db",
        loader=sc_loader,
        symbol="SOLUSDT",
        use_scalp_squeeze_ml15=True,
        monkeypatch=monkeypatch,
    )
    sc_daemon.scalp_symbols = ["SOLUSDT"]
    sc_daemon._compute_swing_features = lambda df: df.copy()
    sc_daemon._predict_scalp_ml15_probs = lambda latest, **kw: (0.75, 0.15)  # type: ignore[method-assign]

    async def sc_ok_committee(label, sym, direction, latest, close, atr, ts, min_conf, df_feat=None, bar_ms=0):
        return _dummy_committee_signal(sym, direction, close, atr, ts)

    sc_daemon._committee_gate = sc_ok_committee  # type: ignore[method-assign]
    sc_flow_outcomes = [False, True]
    sc_flow_calls = 0

    def sc_flow_gate(*args, **kwargs):
        nonlocal sc_flow_calls
        res = sc_flow_outcomes[sc_flow_calls]
        sc_flow_calls += 1
        return res

    sc_daemon._flow_gate = sc_flow_gate  # type: ignore[method-assign]

    _run(sc_daemon.evaluate_scalp_opportunities())
    assert sc_flow_calls == 1
    assert len(sc_daemon.engine.positions) == 0
    assert ("SOLUSDT", sc_bar_id) not in sc_daemon._scalp_rejected_bars
    assert _funnel_db_count(sc_daemon, "SCALP", "reject:gate_blocked") == 1

    # Second call on SAME bar with favorable flow -> re-evaluates and executes
    _run(sc_daemon.evaluate_scalp_opportunities())
    assert sc_flow_calls == 2
    assert len(sc_daemon.engine.positions) == 1
    assert next(iter(sc_daemon.engine.positions.values())).strategy_type == "SCALP"
