"""Independent Red-phase tests for Patch S6 Onda 4 (written strictly from the frozen interface contract).

Areas: (1) regime persistence guard, (2) snapshot compression + idle heartbeat, (3) Gemini interactions arbiter,
(4) parallel strategies + per-strategy cooldown, (5) persisted ML retrain stamp + macro calendar.
All DB work uses tmp_path; datasets/market_cache.db is never opened for writing.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import os
import sqlite3
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import chatgpt_assistant as ca  # noqa: E402
import flask_interface  # noqa: E402
import scripts.fetch_phase4_aux_history as aux_hist  # noqa: E402
import scripts.pilot_report as pilot_report  # noqa: E402
import scripts.run_paper_simulation as rps  # noqa: E402
import smart_trade  # noqa: E402
import voice_commands  # noqa: E402
from agents.regime_classifier import MarketRegimeClassifier  # noqa: E402
from consensus_judge import AgentSignal, ConsensusJudge  # noqa: E402
from data.swing_4h_strategy import SWING_4H_BAR_MS  # noqa: E402
from signal_generator import TradeSignal  # noqa: E402
from smart_trade import PaperTradingEngine  # noqa: E402

REAL_DB = os.path.join(ROOT, "datasets", "market_cache.db")
T0 = 1_792_200_000_000
HOUR_MS = 3_600_000
_REAL_CONNECT = sqlite3.connect


def _run(coro_or_val):
    return asyncio.run(coro_or_val) if inspect.iscoroutine(coro_or_val) else coro_or_val


def _count(db, table):
    if not os.path.exists(db):
        return 0
    with sqlite3.connect(db) as c:
        if not c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
            return 0
        return c.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


# ===========================================================================
# 1. MarketRegimeClassifier persistence
# ===========================================================================

def _regime_df(kind="bull", shift_ms=0):
    if kind == "bull":
        prices = [50000.0 + i * 200.0 for i in range(100)]
        hi, lo, cl, vol = 50.0, 50.0, 20.0, 1000.0
        pad = 0.0
    else:  # abrupt crash with ATR explosion
        prices = [60000.0] * 50
        for _ in range(25):
            prices.append(prices[-1] - 800.0)
        hi, lo, cl, vol, pad = 200.0, 400.0, -100.0, 5000.0, 0.0
    n = len(prices)
    return pd.DataFrame({
        "timestamp": [1_700_000_000_000 + i * HOUR_MS + shift_ms for i in range(n)],
        "open": prices, "high": [p + hi for p in prices], "low": [p - lo for p in prices],
        "close": [p + cl for p in prices], "volume": [vol] * n,
    })


class _Clock:
    def __init__(self, mp):
        self.t0, self.m0, self.off = time.time(), time.monotonic(), 0.0
        mp.setattr(time, "time", lambda: self.t0 + self.off)
        mp.setattr(time, "monotonic", lambda: self.m0 + self.off)

    def advance(self, s):
        self.off += s


@pytest.mark.parametrize("empty", [None, ""])
def test_regime_db_none_or_empty_never_touches_sqlite(tmp_path, monkeypatch, empty):
    monkeypatch.chdir(tmp_path)
    connects = []
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: connects.append(a) or _REAL_CONNECT(*a, **k))
    before = (os.stat(REAL_DB).st_mtime_ns, os.stat(REAL_DB).st_size) if os.path.exists(REAL_DB) else None
    clf = MarketRegimeClassifier(db_path=empty)
    assert clf.db_path is None
    res = clf.classify_from_df(_regime_df("bull"), symbol="BTCUSDT")
    assert res.regime == "BULL_TREND" and res.bias == "BULLISH"
    assert connects == []
    assert os.listdir(tmp_path) == []
    after = (os.stat(REAL_DB).st_mtime_ns, os.stat(REAL_DB).st_size) if os.path.exists(REAL_DB) else None
    assert before == after


def test_regime_omitted_db_path_defaults_and_persists_only_through_redirect(tmp_path, monkeypatch):
    redirect = str(tmp_path / "redirect.db")
    requested = []

    def fake_connect(path, *a, **k):
        requested.append(str(path))
        return _REAL_CONNECT(redirect, *a, **k)

    monkeypatch.setattr(sqlite3, "connect", fake_connect)
    clf = MarketRegimeClassifier()
    assert isinstance(clf.db_path, str) and clf.db_path.endswith("market_cache.db")
    clf.classify_from_df(_regime_df("bull"), symbol="BTCUSDT")
    monkeypatch.setattr(sqlite3, "connect", _REAL_CONNECT)
    assert requested, "default db_path must be used for BTCUSDT persistence"
    assert _count(redirect, "market_regime") == 1


@pytest.mark.parametrize("sym", ["BTCUSDT", "btcusdt"])
def test_regime_btc_persists_exactly_one_row_matching_result(tmp_path, sym):
    db = str(tmp_path / "r.db")
    res = MarketRegimeClassifier(db_path=db).classify_from_df(_regime_df("bull"), symbol=sym)
    assert _count(db, "market_regime") == 1
    with sqlite3.connect(db) as c:
        row = c.execute("SELECT * FROM market_regime").fetchone()
    assert res.regime in row


@pytest.mark.parametrize("sym", ["ETHUSDT", "SOLUSDT"])
def test_regime_non_btc_returns_valid_classification_without_writing(tmp_path, sym):
    db = str(tmp_path / "r.db")
    clf = MarketRegimeClassifier(db_path=db)
    res = clf.classify_from_df(_regime_df("bull"), symbol=sym)
    assert res.regime == "BULL_TREND" and res.bias == "BULLISH" and res.confidence >= 0.70
    assert _count(db, "market_regime") == 0
    clf.classify_from_df(_regime_df("panic"), symbol=sym)
    assert _count(db, "market_regime") == 0


def test_regime_throttle_same_regime_and_time_boundary(tmp_path, monkeypatch):
    db = str(tmp_path / "r.db")
    clk = _Clock(monkeypatch)
    clf = MarketRegimeClassifier(db_path=db, min_persist_interval_s=300.0)

    def call(kind, at):
        clf.classify_from_df(_regime_df(kind, shift_ms=int(at * 1000)), symbol="BTCUSDT")
        return _count(db, "market_regime")

    assert call("bull", 0) == 1
    for dt in (0, 10, 299):
        clk.off = dt
        assert call("bull", dt) == 1, f"throttled within interval (dt={dt})"
    clk.off = 300.0
    assert call("bull", 300) == 2, "interval elapsed (>=) must write"
    clk.off = 301.0
    assert call("bull", 301) == 2
    clk.off = 302.0
    assert call("panic", 302) == 3, "regime change writes immediately"
    clk.off = 303.0
    assert call("bull", 303) == 4, "flip back is again a regime change"


def test_regime_throttle_respects_custom_interval(tmp_path, monkeypatch):
    db = str(tmp_path / "r.db")
    clk = _Clock(monkeypatch)
    clf = MarketRegimeClassifier(db_path=db, min_persist_interval_s=10.0)
    clf.classify_from_df(_regime_df("bull"), symbol="BTCUSDT")
    clk.off = 9.0
    clf.classify_from_df(_regime_df("bull", 9000), symbol="BTCUSDT")
    assert _count(db, "market_regime") == 1
    clk.off = 10.0
    clf.classify_from_df(_regime_df("bull", 10000), symbol="BTCUSDT")
    assert _count(db, "market_regime") == 2


def test_flask_api_regime_get_does_not_insert_rows(tmp_path, monkeypatch):
    db = tmp_path / "f.db"
    monkeypatch.setattr(flask_interface, "DB_PATH", str(db))
    flask_interface.app.config["TESTING"] = True
    with flask_interface.app.test_client() as c:
        for _ in range(3):
            c.get("/api/regime")
    assert _count(str(db), "market_regime") == 0
    # also when a row already exists: GET must not add more
    MarketRegimeClassifier(db_path=str(db)).classify_from_df(_regime_df("bull"), symbol="BTCUSDT")
    with flask_interface.app.test_client() as c:
        c.get("/api/regime")
    assert _count(str(db), "market_regime") == 1


def test_voice_regime_command_does_not_insert_rows(tmp_path):
    db = str(tmp_path / "v.db")
    cls = getattr(voice_commands, "VoiceCommandProcessor", None) or voice_commands.VoiceCommandDispatcher
    proc = cls(db_path=db)
    for _ in range(3):
        _run(proc.process_command("qual o regime de mercado"))
    assert _count(db, "market_regime") == 0


# ===========================================================================
# 2. Snapshot compression & idle heartbeat
# ===========================================================================

def _eng(tmp_path, name="e.db", cap=10_000.0, restore=False):
    return PaperTradingEngine(initial_capital=cap, db_path=str(tmp_path / name), restore=restore)


def _bump_equity(eng, delta):
    eng.balance += delta
    if not isinstance(getattr(type(eng), "equity", None), property):
        eng.equity += delta


def _pp(eng):
    return _count(eng.db_path, "paper_portfolio")


def _ps(eng):
    return _count(eng.db_path, "performance_snapshots")


def test_snapshot_first_call_and_force_always_write(tmp_path):
    eng = _eng(tmp_path)
    eng._record_portfolio_snapshot(T0)
    assert _pp(eng) == 1
    eng._record_portfolio_snapshot(T0 + 1000)
    assert _pp(eng) == 1
    eng._record_portfolio_snapshot(T0 + 2000, force=True)
    assert _pp(eng) == 2


def test_snapshot_small_equity_change_skipped_then_written_after_60s(tmp_path):
    eng = _eng(tmp_path)
    eng._record_portfolio_snapshot(T0)
    _bump_equity(eng, 0.50)
    for s in (1, 5, 30, 59):
        eng._record_portfolio_snapshot(T0 + s * 1000)
        assert _pp(eng) == 1, f"+{s}s small change must be skipped"
    eng._record_portfolio_snapshot(T0 + 61_000)
    assert _pp(eng) == 2
    with sqlite3.connect(eng.db_path) as c:
        ts, eq = c.execute("SELECT timestamp, equity FROM paper_portfolio ORDER BY rowid DESC LIMIT 1").fetchone()
    assert ts == T0 + 61_000 and eq == pytest.approx(10_000.50)


def test_snapshot_large_equity_jump_writes_immediately(tmp_path):
    eng = _eng(tmp_path)
    eng._record_portfolio_snapshot(T0)
    _bump_equity(eng, 0.50)
    eng._record_portfolio_snapshot(T0 + 61_000)
    assert _pp(eng) == 2
    _bump_equity(eng, 200.0)  # >= max(50, 0.5% balance)
    eng._record_portfolio_snapshot(T0 + 62_000)
    assert _pp(eng) == 3


def test_snapshot_threshold_scales_with_balance(tmp_path):
    eng = _eng(tmp_path, cap=100_000.0)  # 0.5% = $500 > $50
    eng._record_portfolio_snapshot(T0)
    _bump_equity(eng, 100.0)  # above $50 floor but below 0.5% of balance
    eng._record_portfolio_snapshot(T0 + 5000)
    assert _pp(eng) == 1
    _bump_equity(eng, 450.0)  # cumulative $550 >= $500
    eng._record_portfolio_snapshot(T0 + 6000)
    assert _pp(eng) == 2


def test_snapshot_open_position_count_change_is_never_lost(tmp_path):
    eng = _eng(tmp_path, cap=100_000.0)
    eng._record_portfolio_snapshot(T0)
    pos = eng.execute_directional_signal(_sig(ts=T0), current_price=100.0, timestamp=T0)
    assert pos is not None and len(eng.positions) == 1
    eng._record_portfolio_snapshot(T0 + 1000)
    with sqlite3.connect(eng.db_path) as c:
        assert c.execute("SELECT open_positions_count FROM paper_portfolio ORDER BY rowid DESC LIMIT 1").fetchone()[0] == 1
    eng.close_position(pos.position_id, 100.0, T0 + 2000, reason="MANUAL_CLOSE")
    eng._record_portfolio_snapshot(T0 + 3000)
    with sqlite3.connect(eng.db_path) as c:
        assert c.execute("SELECT open_positions_count FROM paper_portfolio ORDER BY rowid DESC LIMIT 1").fetchone()[0] == 0


def test_snapshot_idle_heartbeat_at_300s_writes_both_tables(tmp_path):
    eng = _eng(tmp_path)
    eng._record_portfolio_snapshot(T0)
    p1, s1 = _pp(eng), _ps(eng)
    eng._record_portfolio_snapshot(T0 + 30_000)
    eng._record_portfolio_snapshot(T0 + 299_000)
    assert (_pp(eng), _ps(eng)) == (p1, s1), "no heartbeat before 300s"
    eng._record_portfolio_snapshot(T0 + 300_000)
    assert _pp(eng) == p1 + 1
    assert _ps(eng) >= s1 + 1


class _Done:
    def __await__(self):
        return iter(())


class _EmptyLoader:
    def close(self):  # awaitable-or-plain: works whichever way the daemon shuts the loader down
        return _Done()

    async def get_candles(self, symbol, timeframe, limit=400, exchange="binance"):
        return pd.DataFrame()


class _EmptyScanner:
    def close(self):
        return _Done()

    async def scan_market(self, force_refresh=False):
        return {"top_swings": [], "top_scalps": []}


def _daemon(eng, tmp_path, loader=None, scanner=None, **kw):
    return rps.PaperTradingDaemon(
        engine=eng, loader=loader or _EmptyLoader(), golden_pot_agent=scanner or _EmptyScanner(),
        tape_agent=SimpleNamespace(db_path=str(tmp_path / "micro.db")), enable_realtime_monitor=False, **kw)


def test_daemon_run_loop_records_snapshot_unforced(tmp_path):
    eng = _eng(tmp_path)
    calls = []
    orig = eng._record_portfolio_snapshot

    def spy(*a, **k):
        calls.append(k.get("force", a[1] if len(a) > 1 else False))
        return orig(*a, **k)

    eng._record_portfolio_snapshot = spy
    assert len(eng.positions) == 0
    d = _daemon(eng, tmp_path, poll_interval_seconds=0)
    _run(d.run_loop(max_cycles=1))
    assert calls and all(f is False for f in calls)
    assert _pp(eng) >= 1


# ===========================================================================
# 3. Gemini API arbiter
# ===========================================================================

def _constant(name):
    for holder in (ca, ca.ChatGPTAssistant):
        if hasattr(holder, name):
            return getattr(holder, name)
    pytest.fail(f"{name} not exposed on chatgpt_assistant module or ChatGPTAssistant")


def _install_genai(monkeypatch, response):
    from google import genai
    st = SimpleNamespace(clients=[], calls=[], generate_calls=[])

    class _Interactions:
        def create(self, **kw):
            st.calls.append(kw)
            if isinstance(response, BaseException):
                raise response
            return SimpleNamespace(output_text=response)

    class _Models:
        def generate_content(self, *a, **k):
            st.generate_calls.append((a, k))
            raise AssertionError("models.generate_content must never be used")

    class _Client:
        def __init__(self, api_key=None, **kw):
            st.clients.append(api_key)
            self.interactions, self.models = _Interactions(), _Models()

    monkeypatch.setattr(genai, "Client", _Client)
    return st


@pytest.fixture
def gem_env(monkeypatch):
    for k in ("GEMINI_ARBITER_MODEL", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def _gem(key=None, model="llama3.1:latest", **kw):
    return ca.ChatGPTAssistant(api_key=key or f"k-{uuid.uuid4().hex}", model=model, provider="gemini",
                               enabled=True, timeout=3.0, **kw)


def _ok_json(direction="BUY", confidence=0.8, rationale="because"):
    return json.dumps({"direction": direction, "confidence": confidence, "rationale": rationale})


def _assert_fallback(res):
    assert res["direction"] == "HOLD" and res["confidence"] == pytest.approx(0.50)
    assert isinstance(res["rationale"], str) and res["rationale"].strip()
    assert res["fallback"] is True


def test_gemini_default_model_constant():
    assert _constant("DEFAULT_GEMINI_MODEL") == "gemini-4-hydrogen"


def test_gemini_interactions_create_contract(gem_env):
    st = _install_genai(gem_env, _ok_json("BUY", 0.77, "trend"))
    res = _run(_gem().analyze_async("PROMPT-XYZ"))
    assert res["direction"] == "BUY" and res["confidence"] == pytest.approx(0.77)
    assert res["rationale"] == "trend" and res["fallback"] is False
    assert st.generate_calls == [] and len(st.calls) == 1
    kw = st.calls[0]
    assert kw["model"] == "gemini-4-hydrogen"
    assert kw["store"] is False
    assert isinstance(kw["system_instruction"], str) and kw["system_instruction"].strip()
    assert "PROMPT-XYZ" in str(kw["input"])
    rf = kw["response_format"]
    rf = rf if isinstance(rf, dict) else vars(rf)
    assert rf["mime_type"] == "application/json"
    assert any("schema" in str(k) and rf[k] for k in rf)
    gc = kw["generation_config"]
    gc = gc if isinstance(gc, dict) else vars(gc)
    assert gc["max_output_tokens"] > 0
    for banned in ("temperature", "top_p", "top_k"):
        assert banned not in gc
    assert isinstance(kw["timeout"], (int, float)) and kw["timeout"] > 0


def test_gemini_env_model_override_for_default_and_non_gemini_models(gem_env):
    gem_env.setenv("GEMINI_ARBITER_MODEL", "gemini-4-custom-env")
    for m in ("llama3.1:latest", "gpt-4o"):
        st = _install_genai(gem_env, _ok_json())
        _run(_gem(model=m).analyze_async("p"))
        assert st.calls[0]["model"] == "gemini-4-custom-env"


@pytest.mark.parametrize("legacy", ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-pro", "gemini-2.0-flash-001"])
def test_gemini_legacy_models_upgraded(gem_env, legacy):
    st = _install_genai(gem_env, _ok_json())
    _run(_gem(model=legacy).analyze_async("p"))
    assert st.calls[0]["model"] == "gemini-4-hydrogen"


def test_gemini_client_cached_per_api_key(gem_env):
    st = _install_genai(gem_env, _ok_json())
    a = _gem(key="same-key-" + uuid.uuid4().hex)
    _run(a.analyze_async("p1"))
    _run(a.analyze_async("p2"))
    assert len(st.clients) == 1 and len(st.calls) == 2


def test_gemini_missing_key_falls_back_without_calling_api_and_rate_limits_warnings(gem_env, caplog):
    st = _install_genai(gem_env, _ok_json())
    a = ca.ChatGPTAssistant(api_key=None, provider="gemini", enabled=True, timeout=3.0)
    with caplog.at_level("WARNING"):
        for _ in range(5):
            _assert_fallback(_run(a.analyze_async("p")))
    assert st.calls == [] and st.generate_calls == []
    key_warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(key_warnings) <= 1, "repeated missing-key warnings must be rate-limited"


@pytest.mark.parametrize("failure", [TimeoutError("t/o"), RuntimeError("boom"), ConnectionError("net")])
def test_gemini_api_errors_fall_back(gem_env, failure):
    _install_genai(gem_env, failure)
    _assert_fallback(_run(_gem().analyze_async("p")))


@pytest.mark.parametrize("bad", ["not json {", "", "[1,2,3]"])
def test_gemini_invalid_json_falls_back(gem_env, bad):
    _install_genai(gem_env, bad)
    _assert_fallback(_run(_gem().analyze_async("p")))


@pytest.mark.parametrize("raw,expected", [(1.7, 1.0), (-0.3, 0.0), (0.42, 0.42)])
def test_gemini_confidence_clamped(gem_env, raw, expected):
    _install_genai(gem_env, _ok_json("SELL", raw, "r"))
    res = _run(_gem().analyze_async("p"))
    assert res["direction"] == "SELL" and res["fallback"] is False
    assert res["confidence"] == pytest.approx(expected)
    assert 0.0 <= res["confidence"] <= 1.0


@pytest.mark.parametrize("d", ["BUY", "SELL", "HOLD"])
def test_gemini_valid_directions_pass_through(gem_env, d):
    _install_genai(gem_env, _ok_json(d, 0.6, "why"))
    res = _run(_gem().analyze_async("p"))
    assert res["direction"] == d and res["rationale"] and res["fallback"] is False


class _StubLLM:
    def __init__(self, result):
        self.result, self.calls = result, 0

    async def analyze_async(self, prompt):
        self.calls += 1
        return self.result


def _sigs(direction, n=3):
    names = ["TechnicalAgent", "OrderFlowAgent", "SentimentAgent"][:n]
    return [AgentSignal(nm, direction, 0.8, 1.0, "r") for nm in names]


def _discordant_buy_sigs():
    # deterministic BUY, but a dissenting SELL makes the committee discordant -> the LLM arbiter is consulted
    return [AgentSignal("TechnicalAgent", "BUY", 0.85, 1.0, "r"), AgentSignal("OrderFlowAgent", "BUY", 0.85, 1.0, "r"),
            AgentSignal("SentimentAgent", "SELL", 0.65, 1.0, "r")]


def _judge_async(direction, llm, discordant=False):
    j = ConsensusJudge(min_consensus_threshold=0.30)
    mk = _discordant_buy_sigs if discordant else (lambda: _sigs(direction))
    base = j.judge_deterministic(mk())
    return base, asyncio.run(j.judge_async(mk(), llm_assistant=llm, use_llm=True))


def test_judge_default_timeout_is_4_5():
    assert ConsensusJudge().llm_timeout_seconds == 4.5


@pytest.mark.parametrize("result", [
    {"direction": "HOLD", "confidence": 0.5, "rationale": "fallback", "fallback": True},
    {"direction": "SELL", "confidence": 0.9, "rationale": "x", "fallback": True},
    None,
])
def test_judge_llm_fallback_never_vetoes_deterministic_buy(result):
    base, dec = _judge_async("BUY", _StubLLM(result))
    assert base.direction == "BUY"
    assert dec.direction == "BUY" and dec.llm_arbitrated is False


def test_judge_llm_confirms_buy():
    base, dec = _judge_async("BUY", _StubLLM({"direction": "BUY", "confidence": 0.9, "rationale": "ok", "fallback": False}), discordant=True)
    assert base.direction == "BUY"
    assert dec.direction == "BUY" and dec.llm_arbitrated is True


def test_judge_llm_real_hold_vetoes_buy():
    base, dec = _judge_async("BUY", _StubLLM({"direction": "HOLD", "confidence": 0.8, "rationale": "no", "fallback": False}), discordant=True)
    assert base.direction == "BUY"
    assert dec.direction == "HOLD" and dec.llm_arbitrated is True


@pytest.mark.parametrize("base_dir", ["HOLD", "SELL"])
def test_judge_llm_cannot_upgrade_to_buy_against_base(base_dir):
    base, dec = _judge_async(base_dir, _StubLLM({"direction": "BUY", "confidence": 0.99, "rationale": "x", "fallback": False}))
    assert base.direction == base_dir
    assert dec.direction == base_dir and dec.llm_arbitrated is False


def test_daemon_configures_gemini_arbiter_even_without_keys(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_ARBITER_PROVIDER", raising=False)
    monkeypatch.delenv("ANTIGRAVITY_ARBITER_MODEL", raising=False)
    monkeypatch.delenv("ANTIGRAVITY_ARBITER_FALLBACK_MODELS", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    d = _daemon(_eng(tmp_path), tmp_path)
    llm = d.engine.core.llm_assistant
    assert llm.provider == "antigravity" and llm.provider != "ollama"
    assert llm.enabled is True
    assert llm.timeout >= 12.0
    assert d.engine.core.consensus_judge.llm_timeout_seconds >= 24.0

    # Modo legado opcional via LLM_ARBITER_PROVIDER=gemini segue funcional mesmo sem chave
    monkeypatch.setenv("LLM_ARBITER_PROVIDER", "gemini")
    d_gem = _daemon(_eng(tmp_path), tmp_path)
    llm_gem = d_gem.engine.core.llm_assistant
    assert llm_gem.provider == "gemini"
    assert llm_gem.enabled is True
    assert llm_gem.timeout >= 4.0
    assert d_gem.engine.core.consensus_judge.llm_timeout_seconds >= 4.5


# ===========================================================================
# 4. Parallel strategies & per-strategy cooldown
# ===========================================================================

def _sig(symbol="BTCUSDT", direction="BUY", price=100.0, atr=2.0, ts=T0, tag=""):
    sgn = 1.0 if direction == "BUY" else -1.0
    return TradeSignal(
        signal_id=f"sig_{symbol}_{ts}_{direction}_{tag}_{uuid.uuid4().hex[:6]}", timestamp=ts, symbol=symbol,
        direction=direction, entry_price=price, stop_loss=price - sgn * 2.5 * atr, take_profit=0.0, atr=atr,
        confidence=0.75, consensus_score=sgn * 0.75, position_size=1000.0, risk_dollars=50.0,
        rationale="s6o4", metrics={"regime_alignment": True})


def _open(eng, strat, direction="BUY", symbol="BTCUSDT", ts=T0, price=100.0):
    fn = {"DIRECTIONAL": eng.execute_directional_signal, "SWING_4H": eng.execute_swing_4h_signal,
          "SCALP": eng.execute_scalp_signal, "GOLDEN_POT": eng.execute_golden_pot_signal}[strat]
    return fn(_sig(symbol, direction, price, ts=ts, tag=strat), current_price=price, timestamp=ts)


def _wide_eng(tmp_path, name="p.db", restore=False):
    eng = _eng(tmp_path, name=name, cap=100_000.0, restore=restore)
    eng.max_concurrent_positions = 10
    return eng


STRATS = ("DIRECTIONAL", "SWING_4H", "SCALP", "GOLDEN_POT")


def test_four_strategies_open_concurrently_on_same_symbol(tmp_path):
    eng = _wide_eng(tmp_path)
    for i, s in enumerate(STRATS):
        assert _open(eng, s, ts=T0 + i) is not None, f"{s} rejected: {eng.last_open_reject}"
    assert sorted(p.strategy_type for p in eng.positions.values()) == sorted(STRATS)
    assert {p.symbol for p in eng.positions.values()} == {"BTCUSDT"}


def test_opposite_sides_same_symbol_directional_long_swing_short(tmp_path):
    eng = _wide_eng(tmp_path)
    a = _open(eng, "DIRECTIONAL", "BUY")
    b = _open(eng, "SWING_4H", "SELL")
    assert a is not None and b is not None
    assert (a.side, a.strategy_type) == ("LONG", "DIRECTIONAL")
    assert (b.side, b.strategy_type) == ("SHORT", "SWING_4H")


@pytest.mark.parametrize("strat", STRATS)
def test_same_symbol_same_strategy_second_open_rejected(tmp_path, strat):
    eng = _wide_eng(tmp_path)
    assert _open(eng, strat) is not None
    assert _open(eng, strat, ts=T0 + 5) is None
    assert eng.last_open_reject == "margin"
    assert sum(1 for p in eng.positions.values() if p.strategy_type == strat) == 1
    # a different symbol with the same strategy is still allowed
    assert _open(eng, strat, symbol="ETHUSDT") is not None


def test_eight_thread_scalp_race_yields_single_position_even_with_directional_open(tmp_path):
    eng = _wide_eng(tmp_path)
    d = _open(eng, "DIRECTIONAL")
    assert d is not None
    barrier = threading.Barrier(8)

    def worker(i):
        barrier.wait()
        return eng.execute_scalp_signal(_sig(tag=f"t{i}"), current_price=100.0, timestamp=T0 + i)

    with ThreadPoolExecutor(8) as ex:
        results = list(ex.map(worker, range(8)))
    assert sum(r is not None for r in results) == 1
    opened = [p for p in eng.positions.values() if p.strategy_type == "SCALP"]
    assert len(opened) == 1 and len(eng.positions) == 2
    assert d.status == "OPEN" and eng.positions[d.position_id] is d


def test_close_and_mark_to_market_are_independent_per_position(tmp_path):
    eng = _wide_eng(tmp_path)
    long_d = _open(eng, "DIRECTIONAL", "BUY")
    short_s = _open(eng, "SWING_4H", "SELL")
    long_c = _open(eng, "SCALP", "BUY")
    assert None not in (long_d, short_s, long_c)
    eng.mark_to_market("BTCUSDT", 110.0)
    assert long_d.unrealized_pnl > 0 and long_c.unrealized_pnl > 0 and short_s.unrealized_pnl < 0
    assert short_s.unrealized_pnl == pytest.approx(-long_d.unrealized_pnl * short_s.quantity / long_d.quantity, rel=0.05)
    snap = {p.position_id: (p.quantity, p.entry_price, p.stop_loss, p.strategy_type, p.side) for p in (short_s, long_c)}
    qty_d, entry_d = long_d.quantity, long_d.entry_price
    trade = eng.close_position(long_d.position_id, 110.0, T0 + 10 * HOUR_MS, reason="MANUAL_CLOSE")
    assert trade is not None and trade.position_id == long_d.position_id
    exec_px = 110.0 * (1.0 - eng.slippage_market)
    fee = qty_d * exec_px * eng.taker_fee
    assert trade.pnl == pytest.approx((exec_px - entry_d) * qty_d - fee)
    assert long_d.status == "CLOSED" and long_d.position_id not in eng.positions
    for p in (short_s, long_c):
        assert p.status == "OPEN" and p.position_id in eng.positions
        assert (p.quantity, p.entry_price, p.stop_loss, p.strategy_type, p.side) == snap[p.position_id]
    t2 = eng.close_position(short_s.position_id, 110.0, T0 + 11 * HOUR_MS, reason="MANUAL_CLOSE")
    assert t2.pnl < 0 and long_c.status == "OPEN" and long_c.quantity == snap[long_c.position_id][0]


def test_tick_spike_stops_only_the_short_and_leaves_longs_open(tmp_path):
    eng = _wide_eng(tmp_path)
    long_d = _open(eng, "DIRECTIONAL", "BUY")
    short_s = _open(eng, "SWING_4H", "SELL")
    ts = max(long_d.entry_timestamp, short_s.entry_timestamp)
    trig = eng.update_market_tick("BTCUSDT", high=115.0, low=100.0, close=114.0, timestamp=ts, open_price=100.0)
    assert short_s.status == "CLOSED"
    assert long_d.status == "OPEN" and long_d.position_id in eng.positions and long_d.quantity > 0
    for t in trig:
        if t.position_id == long_d.position_id:
            assert t.pnl >= 0
    assert any(t.position_id == short_s.position_id and t.pnl < 0 for t in trig)
    # realtime path keeps independence as well
    eng.update_realtime_price("BTCUSDT", 114.0, ts + 1000, high=114.5, low=113.5)
    assert long_d.status == "OPEN"


def _close_losing(eng, strat, symbol="BTCUSDT", direction="BUY", ts=T0, close_ts=None, reason="MANUAL_CLOSE"):
    pos = _open(eng, strat, direction, symbol, ts=ts)
    assert pos is not None, eng.last_open_reject
    px = 95.0 if direction == "BUY" else 105.0
    trade = eng.close_position(pos.position_id, px, close_ts or ts + HOUR_MS, reason=reason)
    assert trade is not None
    return pos, trade


def _strategy_type_fn(eng):
    for holder in (eng, smart_trade, rps):
        fn = getattr(holder, "get_trade_strategy_type", None)
        if callable(fn):
            return fn
    pytest.fail("get_trade_strategy_type not found on engine, smart_trade or run_paper_simulation")


def _trade_for(eng, pid):
    found = [t for t in eng.trade_history if t.position_id == pid and not str(t.action).startswith("OPEN")]
    assert found, f"closing trade for {pid} missing in trade_history"
    return found[-1]


@pytest.mark.parametrize("strat", ["DIRECTIONAL", "SWING_4H", "SCALP", "GOLDEN_POT", "CARRY"])
def test_get_trade_strategy_type_exact_in_memory_and_after_restore(tmp_path, strat):
    eng = _wide_eng(tmp_path)
    opened_as = "DIRECTIONAL" if strat == "CARRY" else strat
    pos = _open(eng, opened_as)
    assert pos is not None
    if strat == "CARRY":  # no public carry opener in the contract: relabel before the (persisted) close
        pos.strategy_type = "CARRY"
    eng.close_position(pos.position_id, 95.0, T0 + HOUR_MS, reason="MANUAL_CLOSE")
    assert _strategy_type_fn(eng)(_trade_for(eng, pos.position_id)) == strat
    again = _wide_eng(tmp_path, restore=True)
    assert _strategy_type_fn(again)(_trade_for(again, pos.position_id)) == strat


@pytest.mark.parametrize("restore", [False, True])
def test_is_in_cooldown_is_independent_per_strategy(tmp_path, restore):
    eng = _wide_eng(tmp_path)
    close_ts = T0 + HOUR_MS
    _close_losing(eng, "DIRECTIONAL", ts=T0, close_ts=close_ts)
    if restore:
        eng = _wide_eng(tmp_path, restore=True)
    bar_id = close_ts // HOUR_MS
    cd = lambda sym, bid, st=None: eng.is_in_cooldown(sym, bid, 2, HOUR_MS, strategy_type=st)  # noqa: E731
    assert cd("BTCUSDT", bar_id) is True  # legacy: any closing trade
    assert cd("BTCUSDT", bar_id, "DIRECTIONAL") is True
    assert cd("BTCUSDT", bar_id + 1, "DIRECTIONAL") is True
    assert cd("BTCUSDT", bar_id + 2, "DIRECTIONAL") is False
    for other in ("SWING_4H", "SCALP", "GOLDEN_POT"):
        assert cd("BTCUSDT", bar_id, other) is False
    assert cd("ETHUSDT", bar_id, "DIRECTIONAL") is False
    assert cd("ETHUSDT", bar_id) is False


def test_is_in_cooldown_legacy_none_catches_scalp_and_specific_matches_scalp_only(tmp_path):
    eng = _wide_eng(tmp_path)
    close_ts = T0 + HOUR_MS
    _close_losing(eng, "SCALP", symbol="ETHUSDT", ts=T0, close_ts=close_ts, reason="STOP_LOSS")
    bar_id = close_ts // HOUR_MS
    assert eng.is_in_cooldown("ETHUSDT", bar_id, 2, HOUR_MS) is True
    assert eng.is_in_cooldown("ETHUSDT", bar_id, 2, HOUR_MS, strategy_type="SCALP") is True
    assert eng.is_in_cooldown("ETHUSDT", bar_id, 2, HOUR_MS, strategy_type="DIRECTIONAL") is False


# ---- daemon-level ----

def _1h_bucket(ts, o, h, l, c, v):
    mid = (o + c) / 2.0
    return [{"timestamp": ts + k * HOUR_MS, "open": o if k == 0 else mid, "high": max(h if k == 1 else max(o, c), o, c),
             "low": min(l if k == 2 else min(o, c), o, c), "close": c if k == 3 else mid, "volume": v / 4.0}
            for k in range(4)]


def _breakout_1h(end_bucket_ts, n_4h=210):
    rows = []
    start = end_bucket_ts - (n_4h - 1) * SWING_4H_BAR_MS
    for i in range(n_4h - 1):
        rows += _1h_bucket(start + i * SWING_4H_BAR_MS, 100.0, 101.0, 99.0, 100.0, 40.0)
    rows += _1h_bucket(end_bucket_ts, 100.5, 106.0, 100.0, 105.0, 80.0)
    return pd.DataFrame(rows)


class FakeLoader:
    def __init__(self, df):
        self.df = df

    async def get_candles(self, symbol, timeframe, limit=1000, exchange="binance"):
        return self.df.copy() if symbol == "BTCUSDT" else pd.DataFrame()


def _swing_bucket():
    return (int(time.time() * 1000) // SWING_4H_BAR_MS) * SWING_4H_BAR_MS - 10 * SWING_4H_BAR_MS


def _swing_daemon(tmp_path, eng, b0):
    d = _daemon(eng, tmp_path, loader=FakeLoader(_breakout_1h(b0)))
    d.core_symbols = ["BTCUSDT"]
    return d


@pytest.mark.parametrize("n_stops", [1, 2])
def test_directional_close_or_stop_streak_does_not_block_swing_4h(tmp_path, n_stops):
    b0 = _swing_bucket()
    eng = _wide_eng(tmp_path)
    close_ts = b0 + SWING_4H_BAR_MS
    for i in range(n_stops):
        _close_losing(eng, "DIRECTIONAL", ts=b0 - (i + 1) * HOUR_MS, close_ts=close_ts + i, reason="STOP_LOSS")
    assert len(eng.positions) == 0
    _run(_swing_daemon(tmp_path, eng, b0).evaluate_swing_4h_opportunities())
    assert [p.strategy_type for p in eng.positions.values()] == ["SWING_4H"]
    assert next(iter(eng.positions.values())).symbol == "BTCUSDT"


def test_swing_4h_opens_while_directional_is_open_on_same_symbol(tmp_path):
    b0 = _swing_bucket()
    eng = _wide_eng(tmp_path)
    d = _open(eng, "DIRECTIONAL", ts=b0)
    assert d is not None
    _run(_swing_daemon(tmp_path, eng, b0).evaluate_swing_4h_opportunities())
    assert sorted(p.strategy_type for p in eng.positions.values()) == ["DIRECTIONAL", "SWING_4H"]
    assert d.status == "OPEN"


def test_swing_open_does_not_advance_last_tick_bar_ts_past_pending_directional_bars(tmp_path):
    b0 = _swing_bucket()
    eng = _wide_eng(tmp_path)
    d = _open(eng, "DIRECTIONAL", ts=b0)
    assert d is not None
    daemon = _swing_daemon(tmp_path, eng, b0)
    before = d.entry_timestamp + 300_000
    daemon._last_tick_bar_ts["BTCUSDT"] = before
    _run(daemon.evaluate_swing_4h_opportunities())
    swing = [p for p in eng.positions.values() if p.strategy_type == "SWING_4H"]
    assert len(swing) == 1
    assert swing[0].entry_timestamp >= b0 + 4 * HOUR_MS - HOUR_MS
    assert daemon._last_tick_bar_ts["BTCUSDT"] <= before
    assert daemon._last_tick_bar_ts["BTCUSDT"] < swing[0].entry_timestamp - 1


def _scalp_df(n=230, bar=15 * 60 * 1000):
    end = int(time.time() * 1000) - bar - 20_000  # last bar closed 20s ago -> never "stale" regardless of wall-clock phase
    rows, start = [], end - (n - 1) * bar
    for i in range(n):
        c = 100.0 + 0.2 * math.sin(i * 0.5) if i < n - 12 else 100.0 - (i - (n - 12) + 1) * 0.45
        o = rows[-1]["close"] if rows else c
        rows.append({"timestamp": start + i * bar, "open": o, "high": max(o, c) + 0.1, "low": min(o, c) - 0.1,
                     "close": c, "volume": 500.0 if i < n - 1 else 3000.0})
    return pd.DataFrame(rows)


class _ScalpLoader:
    async def get_candles(self, symbol, timeframe, limit=400, exchange="binance"):
        return _scalp_df()


class _ScalpScanner:
    async def scan_market(self, force_refresh=False):
        return {"top_swings": [], "top_scalps": [{"symbol": "BTCUSDT", "volume_24h": 1e9}]}


def _funnel(eng):
    eng.funnel_flush()
    with sqlite3.connect(eng.db_path) as c:
        return {(s, st): n for s, st, n in c.execute("SELECT strategy, stage, SUM(count) FROM signal_funnel GROUP BY 1,2")}


@pytest.mark.parametrize("n_stops", [0, 1, 2])  # 0 = baseline proving the scalp gate is reachable
def test_directional_close_or_stop_streak_does_not_trigger_scalp_cooldown(tmp_path, n_stops):
    eng = _wide_eng(tmp_path)
    now_ms = int(time.time() * 1000)
    for i in range(n_stops):
        _close_losing(eng, "DIRECTIONAL", ts=now_ms - (i + 2) * HOUR_MS, close_ts=now_ms - i, reason="STOP_LOSS")
    d = _daemon(eng, tmp_path, loader=_ScalpLoader(), scanner=_ScalpScanner(), require_strict_tape_majors=False,
                use_scalp_squeeze_ml15=False, enforce_gp_btc_macro=False)
    d.enable_live_context_enrichment = False
    d.core_symbols = ["BTCUSDT"]
    _run(d.evaluate_scalp_opportunities())
    fc = _funnel(eng)
    assert fc.get(("SCALP", "evaluated"), 0) >= 1
    assert fc.get(("SCALP", "reject:cooldown"), 0) == 0, fc
    assert fc.get(("SCALP", "reject:margin"), 0) == 0, fc


# ===========================================================================
# 5. Persisted 24h ML retrain stamp & macro calendar
# ===========================================================================

def test_daemon_restores_last_ml_retrain_check_s_from_simulation_settings(tmp_path):
    eng = _eng(tmp_path, restore=False)
    sentinel = round(time.time() - 4321.0, 3)
    with sqlite3.connect(eng.db_path) as c:
        c.execute("INSERT OR REPLACE INTO simulation_settings(key, value, updated_at) VALUES(?,?,datetime('now'))",
                  ("last_ml_retrain_check_s", repr(sentinel)))
    d = _daemon(eng, tmp_path)
    vals = [v for v in vars(d).values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    assert any(abs(v - sentinel) < 1e-3 for v in vals), "restored retrain stamp must be held by the daemon"


def test_pilot_report_epoch_keys_ignore_ml_retrain_stamp(tmp_path):
    assert "last_ml_retrain_check_s" in pilot_report.EPOCH_KEYS
    eng = _eng(tmp_path)
    con = sqlite3.connect(eng.db_path)
    con.execute("UPDATE simulation_settings SET updated_at=datetime('now','-3 days')")
    start_ms = int(time.time() * 1000) - 86_400_000

    def keys_after_change(key):
        con.execute("INSERT OR REPLACE INTO simulation_settings(key,value,updated_at) VALUES(?,?,datetime('now'))", (key, "9"))
        con.commit()
        d = {"cb": pd.read_sql("SELECT * FROM circuit_breaker_events ORDER BY timestamp", con),
             "set": pd.read_sql("SELECT * FROM simulation_settings", con)}
        res = pilot_report.last_reset_and_setting_change(d, start_ms)
        frames = [x for x in (res if isinstance(res, tuple) else (res,)) if isinstance(x, pd.DataFrame) and "key" in x.columns]
        assert frames, "setting-change frame expected in result"
        return set(frames[0]["key"])

    assert "last_ml_retrain_check_s" not in keys_after_change("last_ml_retrain_check_s")
    assert "max_daily_scalps" in keys_after_change("max_daily_scalps")  # control: real setting changes still flagged
    con.close()


_CAL_DDL = ("CREATE TABLE macro_events_calendar (event_name TEXT, date_str TEXT, timestamp_ms INTEGER, "
            "PRIMARY KEY (event_name, date_str))")


def _cal_rows(con):
    return con.execute("SELECT event_name, date_str, timestamp_ms FROM macro_events_calendar").fetchall()


def test_macro_calendar_replaces_legacy_fomc_and_adds_new_dates(tmp_path):
    con = sqlite3.connect(str(tmp_path / "cal.db"))
    con.execute(_CAL_DDL)
    con.execute("INSERT INTO macro_events_calendar VALUES('FOMC_DECISION','2026-12-16',1797379200000)")
    con.commit()
    aux_hist.populate_cpi_fomc_calendar(con)
    con.commit()
    rows = _cal_rows(con)
    keys = [(n, d) for n, d, _ in rows]
    assert ("FOMC_DECISION", "2026-12-16") not in keys
    for want in [("FOMC_DECISION", "2026-12-09"), ("FOMC_DECISION", "2027-01-27"),
                 ("US_CPI_RELEASE", "2027-01-13"), ("US_CPI_RELEASE", "2027-02-11")]:
        assert keys.count(want) == 1, want
    day = 86_400_000
    for n, d, ts in rows:
        if (n, d) in {("FOMC_DECISION", "2026-12-09"), ("US_CPI_RELEASE", "2027-02-11")}:
            midnight = int(pd.Timestamp(d, tz="UTC").timestamp() * 1000)
            assert midnight - day <= ts < midnight + 2 * day
    # idempotent
    aux_hist.populate_cpi_fomc_calendar(con)
    con.commit()
    assert sorted((n, d) for n, d, _ in _cal_rows(con)) == sorted(keys)
    con.close()
