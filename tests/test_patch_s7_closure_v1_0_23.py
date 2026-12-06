"""Independent behavioral TDD test suite for Patch S7 Closure (v1.0.23)."""
from __future__ import annotations

import asyncio
import datetime
import logging
import os
import sqlite3
import sys
import uuid
from contextlib import closing
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import agents.regime_classifier as rc_mod  # noqa: E402
from agents.base_agent import AgentSignal  # noqa: E402
from agents.active_position_manager import FlowEarlyCutConfig  # noqa: E402
from agents.regime_classifier import MarketRegimeClassifier, should_hold_fast_regime  # noqa: E402
from agents.tape_reading_agent import TapeReadingAgent  # noqa: E402
from consensus_judge import ConsensusJudge  # noqa: E402
from performance_tracker import PerformanceTracker  # noqa: E402
from scripts import fetch_phase4_aux_history as aux_hist  # noqa: E402
from scripts import microstructure_collector as mc  # noqa: E402
from scripts import run_paper_simulation as rps  # noqa: E402
from scripts.run_paper_simulation import PaperTradingDaemon  # noqa: E402
from signal_generator import TradeSignal  # noqa: E402
from smart_trade import PaperTradingEngine  # noqa: E402

HOUR_MS = 3_600_000
MIN15_MS = 900_000
HIST_T0_MS = 1_714_521_600_000  # 2024-05-01T00:00:00Z
LIVE_NOM_MS = 1_760_000_100_000


def _run(coro):
    return asyncio.run(coro)


def _ohlcv_1h(kind: str, end_ts_ms: int, n: int = 210) -> pd.DataFrame:
    start = end_ts_ms - (n - 1) * HOUR_MS
    if kind == "sideways":
        closes = [60_000.0 + (40.0 if i % 2 == 0 else -40.0) for i in range(n)]
        spread = 60.0
    elif kind == "bull":
        closes = [50_000.0 + i * 120.0 for i in range(n)]
        spread = 80.0
    elif kind == "bear":
        closes = [75_000.0 - i * 120.0 for i in range(n)]
        spread = 80.0
    else:  # panic
        closes = [60_000.0] * (n - 25)
        for _ in range(25):
            closes.append(closes[-1] - 750.0)
        spread = 500.0
    return pd.DataFrame({
        "timestamp": [start + i * HOUR_MS for i in range(n)],
        "open": closes, "high": [c + spread for c in closes],
        "low": [c - spread for c in closes], "close": closes, "volume": [1500.0] * n,
    })


def _ohlcv_15m(kind: str, end_ts_ms: int, n: int = 40) -> pd.DataFrame:
    start = end_ts_ms - (n - 1) * MIN15_MS
    if kind == "bull_breakout":
        closes = [60_000.0] * (n - 12) + [60_000.0 + (k + 1) * 90.0 for k in range(12)]
    elif kind == "bear_breakdown":
        closes = [60_000.0] * (n - 12) + [60_000.0 - (k + 1) * 90.0 for k in range(12)]
    elif kind == "bull_mild":
        closes = [60_000.0] * (n - 14) + [60_000.0 + (k + 1) * 45.0 for k in range(10)] + [60_440.0, 60_420.0, 60_405.0, 60_395.0]
    elif kind == "bear_mild":
        closes = [60_000.0] * (n - 14) + [60_000.0 - (k + 1) * 45.0 for k in range(10)] + [59_560.0, 59_580.0, 59_595.0, 59_605.0]
    else:  # flat / weak
        closes = [60_000.0] * n
    return pd.DataFrame({
        "timestamp": [start + i * MIN15_MS for i in range(n)],
        "open": closes, "high": [c + 25.0 for c in closes],
        "low": [c - 25.0 for c in closes], "close": closes, "volume": [1000.0] * n,
    })


class _StubLoader:
    def __init__(self, data_by_key: Optional[Dict[Tuple[str, str], Any]] = None):
        self.data_by_key: Dict[Tuple[str, str], Any] = dict(data_by_key or {})
        self.calls: List[Tuple[str, str, str]] = []

    async def get_candles(self, symbol: str, timeframe: str, limit: int = 400, exchange: str = "binance") -> pd.DataFrame:
        self.calls.append((str(symbol), str(timeframe), str(exchange)))
        val = self.data_by_key.get((str(symbol), str(timeframe)))
        if isinstance(val, BaseException):
            raise val
        return val.copy() if isinstance(val, pd.DataFrame) else pd.DataFrame()


class FakeLoader(_StubLoader):
    """Named FakeLoader to verify FakeLoader-dependent constructor defaults."""


def _init_micro_db(path: str) -> str:
    with closing(sqlite3.connect(path)) as con:
        con.executescript(mc.SCHEMA)
        con.commit()
    return path


def _seed_flow_tick(micro_db: str, sym: str, now_ms: int, *, buy_usd: float, sell_usd: float, mid: float, bid_sz: float, ask_sz: float) -> None:
    m_floor = (int(now_ms) // 60_000) * 60_000
    with closing(sqlite3.connect(micro_db)) as con:
        for k in range(1, 5):
            con.execute(
                "INSERT OR REPLACE INTO tick_agg VALUES (?,?,?,?,?,?,?,?,0)",
                (m_floor - k * 60_000, sym, 10.0, 10.0, buy_usd / 4.0, sell_usd / 4.0, 50, mid),
            )
        con.execute(
            "INSERT OR REPLACE INTO book_features VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (now_ms - 2_000, sym, mid, 1.5, 0.0, bid_sz, ask_sz, bid_sz * mid, ask_sz * mid, *(50.0,) * 10),
        )
        con.execute("INSERT OR REPLACE INTO derivs VALUES (?,?,?,?,?,?,?,?)", (now_ms - 5_000, sym, 0.0, 1e6, mid, mid, mid, 1e8))
        con.commit()


def _swing_feat_df(ts_last: int, *, n_bars: int = 260, nearest_bsl: float = 0.0, dist_res: float = 5.0) -> pd.DataFrame:
    start = ts_last - (n_bars - 1) * HOUR_MS
    return pd.DataFrame([{
        "timestamp": start + i * HOUR_MS, "open": 99.8, "high": 100.5, "low": 99.2, "close": 100.0, "volume": 2000.0,
        "atr_14": 1.0, "sma_20": 99.0, "sma_50": 98.5, "sma_200": 96.0, "dist_sma_200": 0.04, "rsi_14": 58.0,
        "volume_zscore_20": 1.8, "nearest_bsl": nearest_bsl, "nearest_ssl": 95.0,
        "dist_resistance_pct": dist_res, "dist_support_pct": 5.0,
    } for i in range(n_bars)])


def _build_daemon(
    tmp_path, monkeypatch, *, loader: Any = None, micro_db: Optional[str] = None,
    enable_flow_early_cut: bool = False, enable_flow_early_cut_shadow_log: Optional[bool] = None, core: Any = None,
) -> PaperTradingDaemon:
    monkeypatch.setattr(PaperTradingDaemon, "_scalp_ml15_paths", staticmethod(lambda: []))
    eff_micro = micro_db or _init_micro_db(str(tmp_path / "micro.db"))
    eff_core = core or SimpleNamespace(llm_assistant=None, consensus_judge=None, evaluate_multi_strategy=lambda **k: {"directional_signal": {"direction": "HOLD"}})
    eng = PaperTradingEngine(db_path=str(tmp_path / f"paper_{uuid.uuid4().hex[:6]}.db"), restore=False, core=eff_core)
    d = PaperTradingDaemon(
        engine=eng, loader=loader if loader is not None else _StubLoader(),
        golden_pot_agent=SimpleNamespace(scan_market=lambda **k: asyncio.sleep(0, result={})),
        tape_agent=TapeReadingAgent(db_path=eff_micro), enable_realtime_monitor=False,
        use_scalp_squeeze_ml15=False, enforce_gp_btc_macro=False, require_strict_tape_majors=False,
        enable_flow_early_cut=enable_flow_early_cut, enable_flow_early_cut_shadow_log=enable_flow_early_cut_shadow_log,
    )
    d.enable_live_context_enrichment = False
    d._compute_swing_features = lambda df: df.copy()  # type: ignore[method-assign]
    return d


# ---------------------------------------------------------------------------
# 1. agents/regime_classifier.py — 15m Fast-Regime Hysteresis & Determinism
# ---------------------------------------------------------------------------

def test_fast_hysteresis_bull_hold_and_cvd_oscillation() -> None:
    t0 = HIST_T0_MS
    assert MarketRegimeClassifier.should_hold_fast_regime is should_hold_fast_regime
    # t0+60s (+8M -> +6M) and t0+120s (-4M > -5M, ret_1h_pct > -0.25) hold inside 900_000ms
    for dt_ms, cvd, ret_1h, spread in (
        (60_000, 8_000_000.0, 0.20, 0.12),
        (120_000, 6_000_000.0, 0.05, 0.05),
        (180_000, -4_000_000.0, -0.20, -0.02),
    ):
        fast_res = {"triggered": False, "regime": None, "transition_state": "NONE",
                    "ret_1h_pct": ret_1h, "ema_spread_pct": spread, "btc_cvd_60m_usd": cvd}
        assert should_hold_fast_regime("BULL_TREND", t0, t0 + dt_ms, fast_res) is True
    # Breaking -5M CVD or -0.25% ret_1h releases even within min_hold_ms
    assert should_hold_fast_regime("BULL_TREND", t0, t0 + 60_000, {"triggered": False, "transition_state": "NONE", "ret_1h_pct": -0.30, "ema_spread_pct": -0.1, "btc_cvd_60m_usd": 2e6}) is False
    assert should_hold_fast_regime("BULL_TREND", t0, t0 + 60_000, {"triggered": False, "transition_state": "NONE", "ret_1h_pct": -0.10, "ema_spread_pct": -0.1, "btc_cvd_60m_usd": -5_500_000.0}) is False

    # End-to-end MarketRegimeClassifier: +16M triggers, +8M/+6M holds with expected metadata
    clf = MarketRegimeClassifier(db_path=None, fast_regime_min_hold_ms=900_000)
    h1_side = _ohlcv_1h("sideways", t0)
    m15_bull = _ohlcv_15m("bull_breakout", t0)
    r0 = clf.classify_from_df(h1_side, df_15m=m15_bull, btc_cvd_60m_usd=16_000_000.0)
    assert r0.regime == "BULL_TREND" and r0.metrics.get("fast_transition") == 1.0

    m15_mild = _ohlcv_15m("bull_mild", t0 + 60_000)
    r1 = clf.classify_from_df(_ohlcv_1h("sideways", t0 + 60_000), df_15m=m15_mild, btc_cvd_60m_usd=6_000_000.0)
    assert r1.regime == "BULL_TREND" and r1.bias == "BULLISH"
    assert r1.confidence == pytest.approx(0.70)
    assert r1.metrics.get("fast_hysteresis_hold") == pytest.approx(1.0)
    assert r1.metrics.get("fast_transition") == pytest.approx(1.0)
    assert r1.rationale.startswith("[FAST_15M_HYSTERESIS_HOLD]")


def test_fast_hysteresis_bear_mirror_symmetry() -> None:
    t0 = HIST_T0_MS
    assert should_hold_fast_regime("BEAR_TREND", t0, t0 + 60_000, {"triggered": False, "transition_state": "NONE", "ret_1h_pct": 0.20, "ema_spread_pct": 0.02, "btc_cvd_60m_usd": 4_000_000.0}) is True
    assert should_hold_fast_regime("BEAR_TREND", t0, t0 + 60_000, {"triggered": False, "transition_state": "NONE", "ret_1h_pct": 0.25, "ema_spread_pct": 0.02, "btc_cvd_60m_usd": -2_000_000.0}) is False
    assert should_hold_fast_regime("BEAR_TREND", t0, t0 + 60_000, {"triggered": False, "transition_state": "NONE", "ret_1h_pct": -0.05, "ema_spread_pct": 0.02, "btc_cvd_60m_usd": 5_000_000.0}) is False

    clf = MarketRegimeClassifier(db_path=None, fast_regime_min_hold_ms=900_000)
    r0 = clf.classify_from_df(_ohlcv_1h("sideways", t0), df_15m=_ohlcv_15m("bear_breakdown", t0), btc_cvd_60m_usd=-18_000_000.0)
    assert r0.regime == "BEAR_TREND"
    r1 = clf.classify_from_df(_ohlcv_1h("sideways", t0 + 120_000), df_15m=_ohlcv_15m("bear_mild", t0 + 120_000), btc_cvd_60m_usd=-6_000_000.0)
    assert r1.regime == "BEAR_TREND" and r1.bias == "BEARISH"
    assert r1.confidence == pytest.approx(0.70)
    assert r1.metrics.get("fast_hysteresis_hold") == pytest.approx(1.0)
    assert "[FAST_15M_HYSTERESIS_HOLD]" in r1.rationale


def test_fast_hysteresis_releases_on_expiry_opposite_trigger_insufficient_and_1h_promotion() -> None:
    t0 = HIST_T0_MS
    # 1) Release after min_hold_ms when momentum/CVD weakens below exit threshold
    weak = {"triggered": False, "transition_state": "NONE", "ret_1h_pct": 0.05, "ema_spread_pct": 0.05, "btc_cvd_60m_usd": 1_000_000.0}
    assert should_hold_fast_regime("BULL_TREND", t0, t0 + 900_000, weak, min_hold_ms=900_000, exit_cvd_usd=2_000_000.0) is False
    # 2) Immediate release on opposite BEAR_TREND trigger even inside min_hold_ms
    opp_bear = {"triggered": True, "regime": "BEAR_TREND", "transition_state": "FAST_BEAR_BREAKDOWN", "ret_1h_pct": -0.9, "ema_spread_pct": -0.3, "btc_cvd_60m_usd": -20e6}
    assert should_hold_fast_regime("BULL_TREND", t0, t0 + 30_000, opp_bear, min_hold_ms=900_000) is False
    # 3) Immediate release on insufficient_data
    assert should_hold_fast_regime("BULL_TREND", t0, t0 + 30_000, {"triggered": False, "transition_state": "insufficient_data"}) is False

    # 4) 1h promotion resets fast hysteresis state so returning to sideways does not resurrect old hold
    for promo_kind, expected_reg in (("bull", "BULL_TREND"), ("bear", "BEAR_TREND"), ("panic", "HIGH_VOLATILITY_PANIC")):
        clf = MarketRegimeClassifier(db_path=None, fast_regime_min_hold_ms=900_000)
        assert clf.classify_from_df(_ohlcv_1h("sideways", t0), df_15m=_ohlcv_15m("bull_breakout", t0), btc_cvd_60m_usd=18e6).regime == "BULL_TREND"
        promoted = clf.classify_from_df(_ohlcv_1h(promo_kind, t0 + 60_000), df_15m=_ohlcv_15m("flat", t0 + 60_000), btc_cvd_60m_usd=6e6)
        assert promoted.regime == expected_reg and promoted.metrics.get("fast_hysteresis_hold") is None
        back_side = clf.classify_from_df(_ohlcv_1h("sideways", t0 + 120_000), df_15m=_ohlcv_15m("flat", t0 + 120_000), btc_cvd_60m_usd=6e6)
        assert back_side.regime == "SIDEWAYS_RANGE"


def test_fast_hysteresis_2024_determinism_without_wall_clock_and_no_cross_instance_leak(monkeypatch) -> None:
    t0 = HIST_T0_MS
    # Pure hysteresis function must never touch time.time()
    monkeypatch.setattr(rc_mod.time, "time", lambda: (_ for _ in ()).throw(AssertionError("time.time forbidden")))
    assert should_hold_fast_regime("BULL_TREND", t0, t0 + 60_000, {"triggered": False, "transition_state": "NONE", "ret_1h_pct": 0.1, "ema_spread_pct": 0.1, "btc_cvd_60m_usd": 6e6}) is True

    # Two instances must have isolated hysteresis state
    monkeypatch.setattr(rc_mod.time, "time", lambda: 1_796_571_296.0)  # frozen 2026 wall clock
    clf_a = MarketRegimeClassifier(db_path=None, fast_regime_min_hold_ms=900_000)
    clf_b = MarketRegimeClassifier(db_path=None, fast_regime_min_hold_ms=900_000)
    assert clf_a.classify_from_df(_ohlcv_1h("sideways", t0), df_15m=_ohlcv_15m("bull_breakout", t0), btc_cvd_60m_usd=18e6).regime == "BULL_TREND"
    assert clf_b.classify_from_df(_ohlcv_1h("sideways", t0 + 60_000), df_15m=_ohlcv_15m("flat", t0 + 60_000), btc_cvd_60m_usd=6e6).regime == "SIDEWAYS_RANGE"

    # Frozen 2026 wall-clock while 2024 candle timestamps advance past min_hold_ms (t0 -> t0 + 20m) MUST release
    rel = clf_a.classify_from_df(_ohlcv_1h("sideways", t0 + 1_200_000), df_15m=_ohlcv_15m("flat", t0 + 1_200_000), btc_cvd_60m_usd=-1_000_000.0)
    assert rel.regime == "SIDEWAYS_RANGE", f"Expected release after 20m candle advance under frozen wall clock, got {rel.regime}"


# ---------------------------------------------------------------------------
# 2. scripts/run_paper_simulation.py — Shadow Defaults, BTC Heartbeat, Dedup, Flow Cut
# ---------------------------------------------------------------------------

def test_daemon_flow_early_cut_defaults_and_conservative_config(tmp_path, monkeypatch) -> None:
    d_stub = _build_daemon(tmp_path, monkeypatch, loader=_StubLoader())
    assert d_stub.enable_flow_early_cut is False and d_stub.enable_flow_early_cut_shadow_log is True
    assert d_stub.flow_early_cut_mgr.config == FlowEarlyCutConfig.conservative()
    assert _build_daemon(tmp_path, monkeypatch, loader=FakeLoader()).enable_flow_early_cut_shadow_log is False
    assert _build_daemon(tmp_path, monkeypatch, loader=FakeLoader(), enable_flow_early_cut_shadow_log=True).enable_flow_early_cut_shadow_log is True
    assert _build_daemon(tmp_path, monkeypatch, loader=_StubLoader(), enable_flow_early_cut_shadow_log=False).enable_flow_early_cut_shadow_log is False


def test_btc_heartbeat_open_directional_runs_once_per_1h_bar_and_survives_errors(tmp_path, monkeypatch) -> None:
    bar0_open = ((LIVE_NOM_MS // HOUR_MS) - 1) * HOUR_MS
    clock_ms = LIVE_NOM_MS + 10_000
    monkeypatch.setattr(rps.time, "time", lambda: clock_ms / 1000.0)

    loader = _StubLoader({("BTCUSDT", "1h"): _swing_feat_df(bar0_open), ("ETHUSDT", "1h"): _swing_feat_df(bar0_open)})
    eval_syms: List[str] = []
    core = SimpleNamespace(llm_assistant=None, consensus_judge=None, evaluate_multi_strategy=lambda **kw: (eval_syms.append(kw["symbol"]), {"directional_signal": {"direction": "HOLD"}})[1])
    d = _build_daemon(tmp_path, monkeypatch, loader=loader, core=core)
    d.core_symbols = ["BTCUSDT", "ETHUSDT"]
    hb_calls: List[int] = []
    orig_upd = d._update_btc_regime
    d._update_btc_regime = lambda ts, **kw: (hb_calls.append(ts), orig_upd(ts, **kw))[1]  # type: ignore[method-assign]

    open_sig = TradeSignal(signal_id="btc_dir", timestamp=bar0_open, symbol="BTCUSDT", direction="BUY", entry_price=100.0, stop_loss=98.0, take_profit=105.0, atr=1.0, confidence=0.9, consensus_score=0.8, position_size=100.0, risk_dollars=5.0, rationale="open")
    pos = d.engine.execute_directional_signal(open_sig, 100.0, bar0_open, leverage=1.0, maker_entry=False)
    assert pos is not None and len(d.engine.positions) == 1

    # Two ticks inside same 1h bar -> heartbeat runs once, no duplicate position
    _run(d.evaluate_swing_opportunities())
    clock_ms += 15_000
    _run(d.evaluate_swing_opportunities())
    assert len(hb_calls) == 1 and sum(1 for s, tf, _ in loader.calls if s == "BTCUSDT" and tf == "1h") == 1 and sum(1 for p in d.engine.positions.values() if p.symbol == "BTCUSDT") == 1

    # Next 1h bar -> heartbeat runs once more even when BTC fetch fails, and ETH still evaluated
    clock_ms += HOUR_MS
    loader.data_by_key[("BTCUSDT", "1h")] = RuntimeError("exchange timeout")
    loader.data_by_key[("ETHUSDT", "1h")] = _swing_feat_df(bar0_open + HOUR_MS)
    eval_syms.clear()
    _run(d.evaluate_swing_opportunities())
    assert "ETHUSDT" in eval_syms and len(d.engine.positions) == 1


@pytest.mark.parametrize("reason,sig_patch", [
    ("committee_disagree", {"direction": "HOLD", "is_vetoed": False, "confidence": 0.90}),
    ("veto", {"direction": "BUY", "is_vetoed": True, "confidence": 0.90}),
    ("low_confidence", {"direction": "BUY", "is_vetoed": False, "confidence": 0.05}),
])
def test_directional_dedup_deterministic_rejects_and_prunes(tmp_path, monkeypatch, reason: str, sig_patch: Dict[str, Any]) -> None:
    bar0 = ((LIVE_NOM_MS // HOUR_MS) - 1) * HOUR_MS
    clock_ms = LIVE_NOM_MS + 10_000
    monkeypatch.setattr(rps.time, "time", lambda: clock_ms / 1000.0)

    df = _swing_feat_df(bar0)
    loader = _StubLoader({("ETHUSDT", "1h"): df})
    eval_calls = 0
    base = dict(symbol="ETHUSDT", direction="HOLD", confidence=0.90, is_vetoed=False, entry_price=100.0, stop_loss=98.0, take_profit=105.0, atr=1.0, consensus_score=0.5, signal_id="s1", timestamp=bar0, position_size=10.0, risk_dollars=1.0, rationale="r")

    def _eval(**kw):
        nonlocal eval_calls
        eval_calls += 1
        return {"directional_signal": {**base, **sig_patch}}

    d = _build_daemon(tmp_path, monkeypatch, loader=loader, core=SimpleNamespace(llm_assistant=None, consensus_judge=None, evaluate_multi_strategy=_eval))
    d.core_symbols = ["ETHUSDT"]

    # Seed >500 stale entries to verify pruning
    cur_bar_id = bar0 // HOUR_MS
    for old_b in range(cur_bar_id - 600, cur_bar_id - 40):
        d._directional_rejected_bars[("BTCUSDT", old_b)] = (old_b * HOUR_MS, "veto")

    _run(d.evaluate_swing_opportunities())
    _run(d.evaluate_swing_opportunities())
    assert eval_calls == 1
    assert len(d._directional_rejected_bars) <= 501
    assert ("ETHUSDT", cur_bar_id) in d._directional_rejected_bars
    assert d._directional_rejected_bars[("ETHUSDT", cur_bar_id)][1] == reason

    # Next bar re-evaluates
    loader.data_by_key[("ETHUSDT", "1h")] = _swing_feat_df(bar0 + HOUR_MS)
    clock_ms += HOUR_MS
    _run(d.evaluate_swing_opportunities())
    assert eval_calls == 2


def test_directional_near_sr_not_cached_and_intra_bar_breakout_proceeds(tmp_path, monkeypatch, caplog) -> None:
    bar0 = ((LIVE_NOM_MS // HOUR_MS) - 1) * HOUR_MS
    clock_ms = LIVE_NOM_MS + 10_000
    monkeypatch.setattr(rps.time, "time", lambda: clock_ms / 1000.0)
    micro_db = _init_micro_db(str(tmp_path / "micro_sr.db"))

    # Resistance at 100.0; tick 1 live_price=99.8 (0.20% < 0.50% block)
    _seed_flow_tick(micro_db, "ETHUSDT", clock_ms, buy_usd=500_000.0, sell_usd=100_000.0, mid=99.8, bid_sz=50.0, ask_sz=10.0)
    df = _swing_feat_df(bar0, nearest_bsl=100.0, dist_res=0.20)
    loader = _StubLoader({("ETHUSDT", "1h"): df})
    eval_calls = 0

    def _eval(**kw):
        nonlocal eval_calls
        eval_calls += 1
        return {"directional_signal": dict(
            symbol="ETHUSDT", direction="BUY", confidence=0.90, is_vetoed=False, entry_price=100.0,
            stop_loss=98.0, take_profit=105.0, atr=1.0, consensus_score=0.80, signal_id=f"s_{eval_calls}",
            timestamp=bar0, position_size=1.0, risk_dollars=1.0, rationale="sr_test",
        )}

    d = _build_daemon(tmp_path, monkeypatch, loader=loader, micro_db=micro_db, core=SimpleNamespace(llm_assistant=None, consensus_judge=None, evaluate_multi_strategy=_eval))
    d.core_symbols = ["ETHUSDT"]
    d._flow_gate = lambda *a, **k: True  # type: ignore[method-assign]

    with caplog.at_level(logging.INFO, logger="ia_trader.paper_simulation"):
        _run(d.evaluate_swing_opportunities())
        assert len(d.engine.positions) == 0
        # Tick 2 still blocked near S/R -> no duplicate log or CF row
        _seed_flow_tick(micro_db, "ETHUSDT", clock_ms + 5_000, buy_usd=500_000.0, sell_usd=100_000.0, mid=99.85, bid_sz=50.0, ask_sz=10.0)
        clock_ms += 10_000
        _run(d.evaluate_swing_opportunities())
        assert len(d.engine.positions) == 0
        assert eval_calls == 2  # NOT permanently cached!

        # Tick 3 in SAME bar: live_price breaks above resistance +0.20% (> 0.15%) -> MUST proceed & open!
        _seed_flow_tick(micro_db, "ETHUSDT", clock_ms + 5_000, buy_usd=500_000.0, sell_usd=100_000.0, mid=100.20, bid_sz=50.0, ask_sz=10.0)
        clock_ms += 10_000
        _run(d.evaluate_swing_opportunities())
        assert eval_calls == 3
        assert len(d.engine.positions) == 1
        sr_logs = [r for r in caplog.records if "bloqueado por proximidade de S/R" in r.getMessage()]
        assert len(sr_logs) == 1

    with closing(sqlite3.connect(d.engine.db_path)) as con:
        rows = con.execute("SELECT sub_rule FROM counterfactual_ledger").fetchall()
    assert rows == [("directional_near_sr",)]


def test_flow_early_cut_shadow_vs_real_conservative(tmp_path, monkeypatch, caplog) -> None:
    micro_db = _init_micro_db(str(tmp_path / "micro_cut.db"))
    sig = TradeSignal(signal_id="cut_sig", timestamp=LIVE_NOM_MS, symbol="ETHUSDT", direction="BUY", entry_price=100.0, stop_loss=98.0, take_profit=104.0, atr=1.0, confidence=0.9, consensus_score=0.85, position_size=1e9, risk_dollars=1.0, rationale="cut")

    # 1) Shadow-only: never closes, returns [], logs once per (pos_id, snapshot_ts_ms)
    d_sh = _build_daemon(tmp_path, monkeypatch, micro_db=micro_db, enable_flow_early_cut=False, enable_flow_early_cut_shadow_log=True)
    pos_sh = d_sh.engine.execute_scalp_signal(sig, 100.0, LIVE_NOM_MS, sl_atr_mult=2.0, tp1_atr_mult=1.5, tp2_atr_mult=2.5, tp3_atr_mult=3.5, trail_atr_mult=0.8)
    assert pos_sh is not None
    d_sh.engine.close_position = lambda *a, **k: (_ for _ in ()).throw(AssertionError("Shadow must never close position"))  # type: ignore[method-assign]

    adv_px = pos_sh.entry_price - 0.60 * abs(pos_sh.entry_price - pos_sh.stop_loss)
    t_base = int(pos_sh.entry_timestamp) + 360_000
    with caplog.at_level(logging.INFO, logger="ia_trader.paper_simulation"):
        for dt in (0, 65_000, 130_000):
            _seed_flow_tick(micro_db, "ETHUSDT", t_base + dt, buy_usd=4_000.0, sell_usd=26_000.0, mid=adv_px, bid_sz=5.0, ask_sz=25.0)
            assert d_sh.check_flow_early_cuts(now_ms=t_base + dt, prices={"ETHUSDT": adv_px}) == []
        # Repeat same snapshot timestamp -> deduped (still 1 shadow log)
        assert d_sh.check_flow_early_cuts(now_ms=t_base + 130_000, prices={"ETHUSDT": adv_px}) == []
        sh_logs = [r for r in caplog.records if "[SHADOW FLOW_EARLY_CUT]" in r.getMessage()]
        assert len(sh_logs) == 1 and pos_sh.status == "OPEN"
        # Newer snapshot_ts_ms logs again
        _seed_flow_tick(micro_db, "ETHUSDT", t_base + 195_000, buy_usd=4_000.0, sell_usd=26_000.0, mid=adv_px, bid_sz=5.0, ask_sz=25.0)
        assert d_sh.check_flow_early_cuts(now_ms=t_base + 195_000, prices={"ETHUSDT": adv_px}) == []
        assert len([r for r in caplog.records if "[SHADOW FLOW_EARLY_CUT]" in r.getMessage()]) == 2

    # 2) Real cut enabled: holds at 2 ticks, cuts at 3rd tick
    d_on = _build_daemon(tmp_path, monkeypatch, micro_db=micro_db, enable_flow_early_cut=True, enable_flow_early_cut_shadow_log=False)
    pos_on = d_on.engine.execute_scalp_signal(sig, 100.0, LIVE_NOM_MS, sl_atr_mult=2.0, tp1_atr_mult=1.5, tp2_atr_mult=2.5, tp3_atr_mult=3.5, trail_atr_mult=0.8)
    assert pos_on is not None
    t1 = int(pos_on.entry_timestamp) + 360_000
    for dt in (0, 65_000):
        _seed_flow_tick(micro_db, "ETHUSDT", t1 + dt, buy_usd=4_000.0, sell_usd=26_000.0, mid=adv_px, bid_sz=5.0, ask_sz=25.0)
        assert d_on.check_flow_early_cuts(now_ms=t1 + dt, prices={"ETHUSDT": adv_px}) == []
        assert pos_on.status == "OPEN"
    _seed_flow_tick(micro_db, "ETHUSDT", t1 + 130_000, buy_usd=4_000.0, sell_usd=26_000.0, mid=adv_px, bid_sz=5.0, ask_sz=25.0)
    cuts = d_on.check_flow_early_cuts(now_ms=t1 + 130_000, prices={"ETHUSDT": adv_px})
    assert len(cuts) == 1 and pos_on.status == "CLOSED"


# ---------------------------------------------------------------------------
# 3. consensus_judge.py — Audit Info Log on Non-Fallback Arbitration
# ---------------------------------------------------------------------------

def test_consensus_judge_audit_info_log_only_on_valid_arbitration(caplog) -> None:
    judge = ConsensusJudge(min_consensus_threshold=0.25, llm_timeout_seconds=1.0)
    discord_sigs = [
        AgentSignal("TechnicalAgent", "BUY", 0.90, 1.0, "bull_tech"),
        AgentSignal("OrderFlowAgent", "BUY", 0.85, 0.9, "bull_flow"),
        AgentSignal("SentimentAgent", "SELL", 0.70, 0.3, "bear_sent"),
    ]
    noop_hold_sigs = [
        AgentSignal("TechnicalAgent", "HOLD", 0.40, 1.0, "flat"),
        AgentSignal("SentimentAgent", "HOLD", 0.40, 0.8, "flat"),
    ]

    def _llm(payload_or_exc):
        async def _analyze(_prompt):
            if isinstance(payload_or_exc, BaseException):
                raise payload_or_exc
            return payload_or_exc
        return SimpleNamespace(analyze_async=_analyze)

    with caplog.at_level(logging.INFO, logger="ia_trader.consensus"):
        res_ok = _run(judge.judge_async(discord_sigs, llm_assistant=_llm({"direction": "HOLD", "confidence": 0.72, "rationale": "divergencia"}), use_llm=True))
        assert res_ok.llm_arbitrated is True and res_ok.direction == "HOLD"
        audit_logs = [r for r in caplog.records if r.levelno == logging.INFO and "Árbitro LLM auditou discórdia" in r.getMessage()]
        assert len(audit_logs) == 1

        caplog.clear()
        for bad in (
            {"direction": "HOLD", "confidence": 0.5, "rationale": "fb", "fallback": True},
            {"direction": "SELL", "confidence": 0.8, "rationale": "flip_blocked"},
            TimeoutError("llm_timeout"),
        ):
            r_bad = _run(judge.judge_async(discord_sigs, llm_assistant=_llm(bad), use_llm=True))
            assert r_bad.llm_arbitrated is False
        r_hold = _run(judge.judge_async(noop_hold_sigs, llm_assistant=_llm({"direction": "BUY", "confidence": 0.9}), use_llm=True))
        assert r_hold.llm_arbitrated is False
        assert not any("Árbitro LLM auditou discórdia" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# 4 & 5. fetch_phase4_aux_history.py & performance_tracker.py
# ---------------------------------------------------------------------------

def test_populate_cpi_fomc_calendar_temp_db_2027_q1_and_cleanup(tmp_path) -> None:
    db_path = tmp_path / "aux_test.db"
    with closing(sqlite3.connect(str(db_path))) as con:
        aux_hist.init_db(con)
        con.execute("INSERT INTO macro_events_calendar VALUES ('FOMC_DECISION', '2026-12-16', 1)")
        con.commit()
        aux_hist.populate_cpi_fomc_calendar(con)
        rows = set(con.execute("SELECT event_name, date_str FROM macro_events_calendar").fetchall())
    assert ("FOMC_DECISION", "2027-03-17") in rows
    assert ("US_CPI_RELEASE", "2027-03-10") in rows
    assert ("FOMC_DECISION", "2026-12-09") in rows
    assert ("FOMC_DECISION", "2026-12-16") not in rows


def test_performance_tracker_s7_closure_and_s8_milestones() -> None:
    s7 = next(m for m in PerformanceTracker.PATCH_MILESTONES if m["id"] == "S7_PATCH")
    s8 = next(m for m in PerformanceTracker.PATCH_MILESTONES if m["id"] == "S8_PATCH")
    assert s7["start_date"] == "2026-11-30"
    assert s7["end_date"] == "2026-12-06"
    assert s7["version"] == "v1.0.19–v1.0.23"
    assert s8["start_date"] == "2026-12-07"
    assert s8["end_date"] is None
    assert PerformanceTracker._resolve_patch_for_date(datetime.date(2026, 11, 30))["id"] == "S7_PATCH"
    assert PerformanceTracker._resolve_patch_for_date(datetime.date(2026, 12, 6))["id"] == "S7_PATCH"
    assert PerformanceTracker._resolve_patch_for_date(datetime.date(2026, 12, 7))["id"] == "S8_PATCH"
