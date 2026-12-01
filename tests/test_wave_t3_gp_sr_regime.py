"""Independent TDD RED-phase test suite for Wave T3 (T3a S/R Live Gate, T3b Fast Regime + CVD, T3c GP Timing Guards)."""
from __future__ import annotations

import asyncio
from contextlib import closing
import importlib
import math
import os
import sqlite3
import sys
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agents import golden_pot_agent as gpa_mod  # noqa: E402
from agents import regime_classifier as rc_mod  # noqa: E402
from agents.golden_pot_agent import GoldenPotAgent  # noqa: E402
from agents.regime_classifier import MarketRegimeClassifier  # noqa: E402
from agents.tape_reading_agent import TapeReadingAgent  # noqa: E402
from data.microstructure_reader import BOOK_MAX_AGE_S, MicrostructureReader  # noqa: E402
from scripts import microstructure_collector as mc  # noqa: E402
from scripts import run_paper_simulation as rps  # noqa: E402
from scripts.run_paper_simulation import PaperTradingDaemon, RealtimePriceTracker  # noqa: E402
from signal_generator import TradeSignal  # noqa: E402
from smart_trade import PaperTradingEngine  # noqa: E402

NOW_MS = 1_760_000_130_000  # 30s past an exact 5m boundary (1_760_000_100_000 % 300_000 == 0)


def _init_micro_db(path: str) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.executescript(mc.SCHEMA)
    con.commit()
    return con


def _ins_book(con: sqlite3.Connection, ts_ms: int, sym: str, mid: float) -> None:
    con.execute(
        "INSERT INTO book_features VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (ts_ms, sym, mid, 1.5, 0.0, 1.0, 1.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0),
    )


def _ins_tick(con: sqlite3.Connection, minute_ms: int, sym: str, buy_usd: float, sell_usd: float, sat: int = 0) -> None:
    con.execute(
        "INSERT INTO tick_agg VALUES (?,?,?,?,?,?,?,?,?)",
        (minute_ms, sym, 10.0, 10.0, buy_usd, sell_usd, 50, 100.0, sat),
    )


def _ins_deriv(con: sqlite3.Connection, ts_ms: int, sym: str, funding_rate: float, px: float = 100.0) -> None:
    con.execute("INSERT INTO derivs VALUES (?,?,?,?,?,?,?,?)", (ts_ms, sym, funding_rate, 1e6, px, px, px, 1e8))


class FakeLoader:
    """Isolated loader so PaperTradingDaemon never touches live market_cache.db."""

    def __init__(self, df: Optional[pd.DataFrame] = None):
        self._df = df if df is not None else pd.DataFrame()

    async def get_candles(self, symbol: str, timeframe: str, limit: int = 400, exchange: str = "binance") -> pd.DataFrame:
        return self._df.copy()


def _make_daemon(
    workdir, micro_db: str, df_5m: Optional[pd.DataFrame] = None, pots: Optional[List[Dict[str, Any]]] = None, **kwargs: Any
) -> PaperTradingDaemon:
    os.makedirs(workdir, exist_ok=True)
    core = SimpleNamespace(llm_assistant=None, consensus_judge=None)
    engine = PaperTradingEngine(db_path=str(workdir / "paper.db"), core=core)
    scanner = SimpleNamespace(
        scan_market=AsyncMock(return_value={"top_swings": pots or [], "top_scalps": [], "all_pots": pots or []})
    )
    return PaperTradingDaemon(
        engine=engine,
        loader=FakeLoader(df_5m),
        golden_pot_agent=scanner,
        tape_agent=TapeReadingAgent(db_path=micro_db),
        enable_realtime_monitor=False,
        use_scalp_squeeze_ml15=False,
        enforce_gp_btc_macro=False,
        require_strict_tape_majors=False,
        **kwargs,
    )


def _make_15m_trend(direction: str, n: int = 40) -> pd.DataFrame:
    ts = NOW_MS - np.arange(n, 0, -1, dtype=np.int64) * 900_000
    closes = np.full(n, 100.0, dtype=float)
    step = 1.0045 if direction == "BULL" else 0.9955
    for i in range(12, n):
        closes[i] = closes[i - 1] * step
    opens = np.concatenate(([closes[0]], closes[:-1]))
    return pd.DataFrame({
        "timestamp": ts, "open": opens, "high": np.maximum(opens, closes) * 1.0025,
        "low": np.minimum(opens, closes) * 0.9975, "close": closes, "volume": np.full(n, 1000.0),
    })


def _make_1h_sideways(n: int = 100) -> pd.DataFrame:
    ts = NOW_MS - np.arange(n, 0, -1, dtype=np.int64) * 3_600_000
    closes = 100.0 + 0.35 * np.sin(np.linspace(0.0, 12.0 * np.pi, n))
    opens = np.concatenate(([closes[0]], closes[:-1]))
    return pd.DataFrame({"timestamp": ts, "open": opens, "high": closes + 0.4, "low": closes - 0.4, "close": closes, "volume": np.full(n, 1000.0)})


def _make_1h_panic(n: int = 100) -> pd.DataFrame:
    ts = NOW_MS - np.arange(n, 0, -1, dtype=np.int64) * 3_600_000
    closes, highs, lows = np.full(n, 100.0), np.full(n, 100.3), np.full(n, 99.7)
    for i in range(n - 20, n):
        closes[i] = closes[i - 1] * 0.988
        highs[i], lows[i] = closes[i] * 1.035, closes[i] * 0.965
    opens = np.concatenate(([closes[0]], closes[:-1]))
    return pd.DataFrame({"timestamp": ts, "open": opens, "high": highs, "low": lows, "close": closes, "volume": np.full(n, 5000.0)})


def _make_gp_sell_5m_df(now_ms: int, n: int = 260) -> pd.DataFrame:
    """260 closed 5m candles whose final bar triggers gp_momentum_trigger('SELL') without climax exhaustion."""
    bar_ms = 300_000
    last_open = ((now_ms - 30_000) // bar_ms - 1) * bar_ms
    ts = last_open - np.arange(n - 1, -1, -1, dtype=np.int64) * bar_ms
    closes = np.full(n, 100.0, dtype=float)
    for i in range(1, n - 14):
        closes[i] = 100.0 + 0.20 * np.sin(i * 0.6)
    for i in range(n - 14, n - 1):
        closes[i] = closes[i - 1] + 0.30
    opens = np.concatenate(([closes[0]], closes[:-1]))
    highs, lows = np.maximum(opens, closes) + 0.18, np.minimum(opens, closes) - 0.18
    vols = np.full(n, 1000.0, dtype=float)
    prev12_low = float(lows[-13:-1].min())
    opens[-1], highs[-1] = closes[-2], closes[-2] + 0.10
    lows[-1], closes[-1], vols[-1] = prev12_low - 0.80, prev12_low - 0.55, 10_000.0
    return pd.DataFrame({"timestamp": ts, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols, "quote_volume": closes * vols})


def _load_gp_timing_guard():
    return importlib.import_module("agents.gp_timing_guard")


# ======================== T3a: LIVE PRICE S/R GATE ========================

def test_t3a_realtime_price_tracker_peek_non_destructive_and_stale() -> None:
    assert rps.DIRECTIONAL_SR_BREAKOUT_CLEAR_PCT == pytest.approx(0.15)
    tracker = RealtimePriceTracker()
    assert tracker.peek("BTCUSDT", max_age_s=60.0) is None
    for dt_ms, px in ((3000, 100.0), (2000, 105.0), (1000, 98.0), (0, 102.0)):
        tracker._on_trade("BTCUSDT", NOW_MS - dt_ms, px, 1.0, False)
    assert tracker.peek("BTCUSDT", max_age_s=60.0) == pytest.approx(102.0)
    assert tracker._ticks["BTCUSDT"]["has_unconsumed"] is True
    assert tracker.drain("BTCUSDT", max_age_s=60.0) == (pytest.approx(102.0), pytest.approx(105.0), pytest.approx(98.0), NOW_MS)
    tracker._ticks["BTCUSDT"]["mono_ts"] = time.monotonic() - 120.0
    assert tracker.peek("BTCUSDT", max_age_s=60.0) is None


def test_t3a_directional_sr_gate_live_price_breakout_and_compat() -> None:
    fn = PaperTradingDaemon._directional_near_sr_blocked
    # Backward compat when live_price is None
    assert fn("BUY", {"nearest_bsl": 100.0, "dist_resistance_pct": 0.20}) is not None
    assert fn("BUY", {"nearest_bsl": 100.0, "dist_resistance_pct": 0.80}) is None
    assert fn("SELL", {"nearest_ssl": 100.0, "dist_support_pct": 0.25}) is not None

    # BUY breakout release (> res + 0.15%) vs marginal taps (+0.05% and 0.17% below res)
    stale_buy = {"nearest_bsl": 100.0, "dist_resistance_pct": 0.10}
    assert fn("BUY", stale_buy, live_price=100.20, breakout_clear_pct=0.15) is None
    assert fn("BUY", stale_buy, live_price=100.05, breakout_clear_pct=0.15) == "dist_resistência=0.00% < 0.50%"
    assert fn("BUY", stale_buy, live_price=99.83, breakout_clear_pct=0.15) == "dist_resistência=0.17% < 0.50%"
    assert fn("BUY", stale_buy, live_price=99.00, breakout_clear_pct=0.15) is None

    # SELL breakdown release (< sup - 0.15%) vs marginal taps (-0.05% and 0.17% above sup)
    stale_sell = {"nearest_ssl": 100.0, "dist_support_pct": 0.05}
    assert fn("SELL", stale_sell, live_price=99.80, breakout_clear_pct=0.15) is None
    assert fn("SELL", stale_sell, live_price=99.95, breakout_clear_pct=0.15) == "dist_suporte=0.00% < 0.50%"
    assert fn("SELL", stale_sell, live_price=100.17, breakout_clear_pct=0.15) == "dist_suporte=0.17% < 0.50%"


def test_t3a_breakout_121_tick_loop_zero_post_breakout_blocks() -> None:
    fn = PaperTradingDaemon._directional_near_sr_blocked
    lvl, clear_px = 100.0, 100.15
    stale_latest = {"nearest_bsl": lvl, "dist_resistance_pct": 0.10}
    ticks = list(np.linspace(99.75, 100.14, 21)) + list(np.linspace(100.16, 102.14, 100))
    assert len(ticks) == 121
    pre_blocks = [fn("BUY", stale_latest, live_price=float(p)) for p in ticks if p <= clear_px]
    post_blocks = [fn("BUY", stale_latest, live_price=float(p)) for p in ticks if p > clear_px]
    assert len(pre_blocks) == 21 and all(b is not None for b in pre_blocks)
    assert len(post_blocks) == 100 and sum(1 for b in post_blocks if b is not None) == 0


def test_t3a_resolve_live_price_precedence_book_peek_none(tmp_path) -> None:
    micro_db = str(tmp_path / "micro_t3a.db")
    with closing(_init_micro_db(micro_db)) as con:
        _ins_book(con, NOW_MS - 5_000, "BTCUSDT", mid=50_123.5)
        _ins_book(con, NOW_MS - int((BOOK_MAX_AGE_S + 30) * 1000), "ETHUSDT", mid=3_000.0)
        con.commit()
    daemon = _make_daemon(tmp_path / "d_t3a", micro_db)
    daemon.rt_tracker._on_trade("BTCUSDT", NOW_MS, 50_100.0, 1.0, False)
    daemon.rt_tracker._on_trade("ETHUSDT", NOW_MS, 3_055.0, 1.0, False)
    assert daemon._resolve_live_price("BTCUSDT", NOW_MS) == pytest.approx(50_123.5)
    assert daemon._resolve_live_price("ETHUSDT", NOW_MS) == pytest.approx(3_055.0)
    assert daemon._resolve_live_price("SOLUSDT", NOW_MS) is None


# ==================== T3b: CVD WINDOW & FAST REGIME ====================

def test_t3b_microstructure_reader_get_cvd_window_causal_stale_empty(tmp_path) -> None:
    micro_db = str(tmp_path / "micro_cvd.db")
    with closing(_init_micro_db(micro_db)) as con:
        _ins_tick(con, NOW_MS - 300_000, "BTCUSDT", 9e6, 100.0)        # boundary -> excluded (>)
        _ins_tick(con, NOW_MS - 180_000, "BTCUSDT", 600_000.0, 200_000.0)
        _ins_tick(con, NOW_MS - 120_000, "BTCUSDT", 400_000.0, 300_000.0)
        _ins_tick(con, NOW_MS - 60_000, "BTCUSDT", 500_000.0, 100_000.0)
        _ins_tick(con, NOW_MS + 60_000, "BTCUSDT", 1.0, 1e9)          # future lookahead -> ignored
        _ins_tick(con, NOW_MS - 260_000, "ETHUSDT", 200_000.0, 100_000.0)  # stale (age 200s > 120s)
        con.commit()

    reader = MicrostructureReader(micro_db)
    res = reader.get_cvd_window("BTCUSDT", NOW_MS, window_ms=300_000, max_stale_s=BOOK_MAX_AGE_S)
    assert set(res.keys()) == {
        "fresh", "cvd_usd", "buy_notional", "sell_notional", "total_notional",
        "buy_ratio", "n_minutes", "latest_minute_ms", "age_s", "reason",
    }
    assert res["fresh"] is True and res["n_minutes"] == 3 and res["latest_minute_ms"] == NOW_MS - 60_000
    assert res["buy_notional"] == pytest.approx(1_500_000.0) and res["sell_notional"] == pytest.approx(600_000.0)
    assert res["total_notional"] == pytest.approx(2_100_000.0) and res["cvd_usd"] == pytest.approx(900_000.0)
    assert res["buy_ratio"] == pytest.approx(1_500_000.0 / 2_100_000.0) and res["age_s"] == pytest.approx(0.0)

    stale = reader.get_cvd_window("ETHUSDT", NOW_MS, window_ms=300_000, max_stale_s=BOOK_MAX_AGE_S)
    assert stale["fresh"] is False and stale["age_s"] == pytest.approx(200.0) and stale["reason"]
    empty = reader.get_cvd_window("SOLUSDT", NOW_MS, window_ms=300_000)
    assert empty["fresh"] is False and empty["buy_ratio"] is None and empty["n_minutes"] == 0 and empty["latest_minute_ms"] is None
    missing_path = str(tmp_path / "missing_micro.db")
    assert MicrostructureReader(missing_path).get_cvd_window("BTCUSDT", NOW_MS)["fresh"] is False and not os.path.exists(missing_path)


def test_t3b_detect_fast_regime_transition_bull_bear_flat_and_zero_lookahead() -> None:
    bull_df, bear_df = _make_15m_trend("BULL", 40), _make_15m_trend("BEAR", 40)
    r_mod = rc_mod.detect_fast_regime_transition(bull_df, btc_cvd_60m_usd=20e6, btc_cvd_60m_z=2.0)
    r_cls = MarketRegimeClassifier.detect_fast_regime_transition(bull_df, btc_cvd_60m_usd=20e6, btc_cvd_60m_z=2.0)
    assert r_mod == r_cls and set(r_mod.keys()) == {
        "triggered", "regime", "bias", "transition_state", "adx_14",
        "ema_spread_pct", "ema_slope_pct", "ret_1h_pct", "btc_cvd_60m_usd", "btc_cvd_60m_z",
    }
    assert r_mod["triggered"] is True and r_mod["regime"] == "BULL_TREND" and r_mod["bias"] == "BULLISH"
    assert r_mod["adx_14"] >= 20.0 and r_mod["ema_spread_pct"] >= 0.15 and r_mod["ema_slope_pct"] > 0.0
    assert rc_mod.detect_fast_regime_transition(bull_df, btc_cvd_60m_usd=18e6, btc_cvd_60m_z=None)["triggered"] is True
    assert rc_mod.detect_fast_regime_transition(bull_df, btc_cvd_60m_usd=2e6, btc_cvd_60m_z=0.3)["triggered"] is False
    assert rc_mod.detect_fast_regime_transition(bull_df, btc_cvd_60m_usd=None, btc_cvd_60m_z=None)["triggered"] is True

    r_bear = rc_mod.detect_fast_regime_transition(bear_df, btc_cvd_60m_usd=-20e6, btc_cvd_60m_z=-2.0)
    assert r_bear["triggered"] is True and r_bear["regime"] == "BEAR_TREND" and r_bear["bias"] == "BEARISH"
    assert r_bear["ema_spread_pct"] <= -0.15 and r_bear["ema_slope_pct"] < 0.0

    flat_df = pd.DataFrame({"high": [100.0] * 30, "low": [100.0] * 30, "close": [100.0] * 30})
    r_flat = rc_mod.detect_fast_regime_transition(flat_df, btc_cvd_60m_z=2.5)
    assert r_flat["triggered"] is False and r_flat["adx_14"] == 0.0 and math.isfinite(r_flat["ema_spread_pct"])
    assert rc_mod.detect_fast_regime_transition(bull_df.iloc[:20], btc_cvd_60m_z=2.5)["triggered"] is False

    perturbed = bull_df.copy()
    perturbed.loc[30:, ["open", "high", "low", "close"]] *= 0.4
    assert rc_mod.detect_fast_regime_transition(bull_df.iloc[:30].copy(), btc_cvd_60m_z=2.0) == (
        rc_mod.detect_fast_regime_transition(perturbed.iloc[:30].copy(), btc_cvd_60m_z=2.0)
    )


def test_t3b_classify_from_df_promotes_sideways_never_overrides_panic() -> None:
    clf = MarketRegimeClassifier(db_path=None)
    sideways_1h, panic_1h = _make_1h_sideways(100), _make_1h_panic(100)
    bull_15m, bear_15m = _make_15m_trend("BULL", 40), _make_15m_trend("BEAR", 40)
    assert clf.classify_from_df(sideways_1h).regime == "SIDEWAYS_RANGE"
    assert clf.classify_from_df(panic_1h).regime == "HIGH_VOLATILITY_PANIC"

    up = clf.classify_from_df(sideways_1h, df_15m=bull_15m, btc_cvd_60m_usd=20e6, btc_cvd_60m_z=2.0)
    assert up.regime == "BULL_TREND" and up.bias == "BULLISH" and up.confidence == pytest.approx(0.72)
    assert "[FAST_15M_TRANSITION]" in up.rationale and up.metrics["fast_transition"] == pytest.approx(1.0)
    assert up.metrics["fast_adx_15m"] >= 20.0 and up.metrics["fast_ema_spread_15m_pct"] >= 0.15

    dn = clf.classify_from_df(sideways_1h, df_15m=bear_15m, btc_cvd_60m_usd=-20e6, btc_cvd_60m_z=-2.0)
    assert dn.regime == "BEAR_TREND" and dn.bias == "BEARISH" and dn.confidence == pytest.approx(0.72)
    assert "[FAST_15M_TRANSITION]" in dn.rationale and dn.metrics["fast_transition"] == pytest.approx(1.0)

    panic = clf.classify_from_df(panic_1h, df_15m=bull_15m, btc_cvd_60m_usd=50e6, btc_cvd_60m_z=3.5)
    assert panic.regime == "HIGH_VOLATILITY_PANIC" and "[FAST_15M_TRANSITION]" not in panic.rationale


# ======================== T3c: GP HYGIENE & TIMING GUARDS ========================

def test_t3c_golden_pot_vwap_breakout_cap_no_reversion_fallthrough(tmp_path) -> None:
    assert gpa_mod.GP_SWING_BREAKOUT_MAX_VWAP_DIST_PCT == pytest.approx(10.0)
    agent = GoldenPotAgent(db_path=str(tmp_path / "gp_test.db"))
    # Overextended BUY (+25.6% VWAP) and SELL (-30.9% VWAP) -> None (NO SCALP_REVERSION fallthrough)
    assert agent.evaluate_ticker_opportunity({
        "symbol": "PUMPUSDT", "last_price": 125.6, "vwap_24h": 100.0,
        "high_24h": 126.0, "low_24h": 90.0, "volume_24h_usd": 100e6, "price_change_pct": 25.0,
    }) is None
    assert agent.evaluate_ticker_opportunity({
        "symbol": "DUMPUSDT", "last_price": 69.1, "vwap_24h": 100.0,
        "high_24h": 110.0, "low_24h": 68.5, "volume_24h_usd": 100e6, "price_change_pct": -30.0,
    }) is None
    # Healthy +4% breakout & valid SCALP_REVERSION preserved
    ok_bo = agent.evaluate_ticker_opportunity({
        "symbol": "CLEANUSDT", "last_price": 104.0, "vwap_24h": 100.0,
        "high_24h": 104.2, "low_24h": 95.0, "volume_24h_usd": 120e6, "price_change_pct": 6.0,
    })
    assert ok_bo is not None and ok_bo.setup_type == "SWING_BREAKOUT" and ok_bo.direction == "BUY"
    ok_rev = agent.evaluate_ticker_opportunity({
        "symbol": "REVUSDT", "last_price": 96.0, "vwap_24h": 100.0,
        "high_24h": 105.0, "low_24h": 91.0, "volume_24h_usd": 80e6, "price_change_pct": -1.5,
    })
    assert ok_rev is not None and ok_rev.setup_type == "SCALP_REVERSION" and ok_rev.direction == "BUY"


def test_t3c_gp_timing_guard_unit_checks() -> None:
    g = _load_gp_timing_guard()
    assert (g.GP_5M_RSI_MAX_AGE_S, g.GP_SHORT_MIN_FUNDING_RATE_BPS, g.GP_SHORT_MAX_BTC_CVD_15M_USD) == (300.0, -50.0, 5_000_000.0)
    assert (g.GP_SHORT_MAX_BTC_BUY_RATIO_15M, g.GP_FLOW_TURN_BUY_MIN_RATIO, g.GP_FLOW_TURN_SELL_MAX_RATIO, g.GP_BREAKOUT_MAX_VWAP_DIST_PCT) == (0.58, 0.52, 0.48, 10.0)

    # 1) 5m RSI freshness (fresh, stale >300s, future bar, non-finite RSI, >=3 frozen RSI + live_price >=1.5%)
    fresh_ts = [NOW_MS - 930_000, NOW_MS - 630_000, NOW_MS - 330_000]
    df_ok = pd.DataFrame({"timestamp": fresh_ts, "close": [100.0, 100.4, 100.9], "rsi_14": [48.0, 51.0, 55.0]})
    assert g.check_5m_rsi_freshness(df_ok, NOW_MS, live_price=101.0)[0] is True
    assert g.check_5m_rsi_freshness(df_ok.assign(timestamp=[NOW_MS - 1_500_000, NOW_MS - 1_200_000, NOW_MS - 700_000]), NOW_MS)[0] is False
    assert g.check_5m_rsi_freshness(df_ok.assign(timestamp=[NOW_MS - 300_000, NOW_MS, NOW_MS + 300_000]), NOW_MS)[0] is False
    assert g.check_5m_rsi_freshness(df_ok.assign(rsi_14=[48.0, 51.0, np.nan]), NOW_MS)[0] is False
    df_frozen = pd.DataFrame({"timestamp": fresh_ts, "close": [100.0, 100.0, 100.0], "rsi_14": [50.0, 50.0, 50.0]})
    assert g.check_5m_rsi_freshness(df_frozen, NOW_MS, live_price=102.0)[0] is False

    # 2) VWAP coherence
    assert g.check_vwap_direction_coherence("BUY", "SWING_BREAKOUT", 4.0)[0] is True
    assert g.check_vwap_direction_coherence("BUY", "SWING_BREAKOUT", 25.6)[0] is False
    assert g.check_vwap_direction_coherence("BUY", "SWING_BREAKOUT", -3.0)[0] is False
    assert g.check_vwap_direction_coherence("SELL", "SWING_BREAKOUT", -30.9)[0] is False
    assert g.check_vwap_direction_coherence("BUY", "SCALP_REVERSION", -4.0)[0] is True
    assert g.check_vwap_direction_coherence("BUY", "SCALP_REVERSION", 4.0)[0] is False

    # 3) Funding squeeze & 4) BTC 15m CVD short guard
    assert g.check_short_funding_squeeze_guard("SELL", -65.0)[0] is False
    assert g.check_short_funding_squeeze_guard("SELL", -20.0)[0] is True
    assert g.check_short_funding_squeeze_guard("BUY", -80.0)[0] is True
    btc_bull = {"fresh": True, "cvd_usd": 8e6, "buy_ratio": 0.64}
    btc_bear = {"fresh": True, "cvd_usd": -3e6, "buy_ratio": 0.42}
    assert g.check_btc_cvd_15m_short_guard("SELL", btc_bull)[0] is False
    assert g.check_btc_cvd_15m_short_guard("SELL", btc_bear)[0] is True
    assert g.check_btc_cvd_15m_short_guard("BUY", btc_bull)[0] is True

    # 5) 5m flow turn confirmation
    assert g.check_5m_flow_turn_confirmation("SELL", None)[0] is False
    assert g.check_5m_flow_turn_confirmation("BUY", {"fresh": False, "cvd_usd": 0.0, "buy_ratio": None})[0] is False
    assert g.check_5m_flow_turn_confirmation("BUY", {"fresh": True, "cvd_usd": 100_000.0, "buy_ratio": 0.58})[0] is True
    assert g.check_5m_flow_turn_confirmation("SELL", {"fresh": True, "cvd_usd": 50_000.0, "buy_ratio": 0.56})[0] is False
    prior_pos = {"fresh": True, "cvd_usd": 90_000.0, "buy_ratio": 0.62}
    curr_neg = {"fresh": True, "cvd_usd": -70_000.0, "buy_ratio": 0.41}
    assert g.check_5m_flow_turn_confirmation("SELL", curr_neg, prior_cvd_5m=prior_pos)[0] is True


def test_t3c_evaluate_gp_timing_guards_end_to_end_synthetic_db(tmp_path) -> None:
    g = _load_gp_timing_guard()
    fresh_ts = [NOW_MS - 930_000, NOW_MS - 630_000, NOW_MS - 330_000]
    df_5m = pd.DataFrame({"timestamp": fresh_ts, "close": [103.5, 103.0, 102.0], "rsi_14": [55.0, 49.0, 41.0]})
    pot = {"symbol": "ALTUSDT", "setup_type": "SWING_BREAKOUT", "direction": "SELL", "dist_vwap_pct": -4.0}

    toxic_db = str(tmp_path / "micro_toxic.db")
    with closing(_init_micro_db(toxic_db)) as con:
        _ins_deriv(con, NOW_MS - 10_000, "ALTUSDT", funding_rate=-0.0080, px=102.0)
        for m in (60_000, 120_000, 180_000, 240_000):
            _ins_tick(con, NOW_MS - m, "BTCUSDT", 3e6, 1e6)
            _ins_tick(con, NOW_MS - m, "ALTUSDT", 200_000.0, 600_000.0)
        con.commit()
    ok_bad, why_bad, _ = g.evaluate_gp_timing_guards("ALTUSDT", "SELL", df_5m, NOW_MS, pot=pot, micro_db_path=toxic_db, live_price=102.0)
    assert ok_bad is False and why_bad

    good_db = str(tmp_path / "micro_good.db")
    with closing(_init_micro_db(good_db)) as con:
        _ins_deriv(con, NOW_MS - 10_000, "ALTUSDT", funding_rate=-0.0005, px=102.0)
        for m in (60_000, 120_000, 180_000, 240_000):
            _ins_tick(con, NOW_MS - m, "BTCUSDT", 1e6, 2e6)
            _ins_tick(con, NOW_MS - m, "ALTUSDT", 250_000.0, 750_000.0)
        for m in (360_000, 420_000, 480_000):
            _ins_tick(con, NOW_MS - m, "ALTUSDT", 600_000.0, 300_000.0)
        con.commit()
    ok_good, _, meta_good = g.evaluate_gp_timing_guards("ALTUSDT", "SELL", df_5m, NOW_MS, pot=pot, micro_db_path=good_db, live_price=102.0)
    assert ok_good is True and isinstance(meta_good, dict)


def test_t3c_daemon_enforce_gp_timing_guards_blocks_toxic_allows_confirmed(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(rps.time, "time", lambda: NOW_MS / 1000.0)
    df_5m = _make_gp_sell_5m_df(NOW_MS)
    last_close = float(df_5m["close"].iloc[-1])
    pot = {"symbol": "ALTUSDT", "setup_type": "SWING_BREAKOUT", "direction": "SELL", "dist_vwap_pct": -4.0, "volume_24h_usd": 80e6}

    default_db = str(tmp_path / "micro_default.db")
    with closing(_init_micro_db(default_db)):
        pass
    assert _make_daemon(tmp_path / "d0", default_db, df_5m=df_5m, pots=[pot]).enforce_gp_timing_guards is False

    # Case 1: Toxic GP candidate blocked right after gp_momentum_trigger & logged in signal_funnel
    toxic_db = str(tmp_path / "micro_daemon_toxic.db")
    with closing(_init_micro_db(toxic_db)) as con:
        _ins_deriv(con, NOW_MS - 10_000, "ALTUSDT", funding_rate=-0.0080, px=last_close)
        for m in (60_000, 120_000, 180_000, 240_000):
            _ins_tick(con, NOW_MS - m, "BTCUSDT", 3e6, 1e6)
            _ins_tick(con, NOW_MS - m, "ALTUSDT", 700_000.0, 200_000.0)
        con.commit()
    d_bad = _make_daemon(tmp_path / "d_bad", toxic_db, df_5m=df_5m, pots=[pot], enforce_gp_timing_guards=True)
    d_bad._committee_gate = AsyncMock(side_effect=AssertionError("committee must not run after gp_timing_guard reject"))
    asyncio.run(d_bad.evaluate_golden_pot_opportunities())
    d_bad.engine.funnel_flush()
    assert len(d_bad.engine.positions) == 0
    with closing(sqlite3.connect(d_bad.engine.db_path)) as con:
        stages_bad = dict(con.execute("SELECT stage, SUM(count) FROM signal_funnel WHERE strategy='GOLDEN_POT' GROUP BY stage").fetchall())
    assert stages_bad.get("reject:gp_timing_guard", 0) >= 1

    # Case 2: Valid confirmed GP flow-turn candidate passes guard and opens position
    good_db = str(tmp_path / "micro_daemon_good.db")
    with closing(_init_micro_db(good_db)) as con:
        _ins_book(con, NOW_MS - 5_000, "ALTUSDT", mid=last_close)
        _ins_deriv(con, NOW_MS - 10_000, "ALTUSDT", funding_rate=-0.0005, px=last_close)
        for m in (60_000, 120_000, 180_000, 240_000):
            _ins_tick(con, NOW_MS - m, "BTCUSDT", 1e6, 2e6)
            _ins_tick(con, NOW_MS - m, "ALTUSDT", 250_000.0, 750_000.0)
        for m in (360_000, 420_000, 480_000):
            _ins_tick(con, NOW_MS - m, "ALTUSDT", 650_000.0, 250_000.0)
        con.commit()
    d_ok = _make_daemon(tmp_path / "d_ok", good_db, df_5m=df_5m, pots=[pot], enforce_gp_timing_guards=True)
    fake_sig = TradeSignal(
        symbol="ALTUSDT", direction="SELL", entry_price=last_close, stop_loss=last_close + 3.0,
        take_profit=last_close - 6.0, confidence=0.80, consensus_score=-0.70, atr=1.0,
        position_size=1000.0, risk_dollars=30.0, rationale="mock committee SELL", is_vetoed=False,
    )
    d_ok._committee_gate = AsyncMock(return_value=fake_sig)
    d_ok._flow_gate = lambda *a, **k: True
    d_ok.last_tape = {"status": "OK"}
    asyncio.run(d_ok.evaluate_golden_pot_opportunities())
    d_ok.engine.funnel_flush()
    assert d_ok._committee_gate.await_count == 1 and len(d_ok.engine.positions) == 1
    with closing(sqlite3.connect(d_ok.engine.db_path)) as con:
        stages_ok = dict(con.execute("SELECT stage, SUM(count) FROM signal_funnel WHERE strategy='GOLDEN_POT' GROUP BY stage").fetchall())
    assert stages_ok.get("reject:gp_timing_guard", 0) == 0
