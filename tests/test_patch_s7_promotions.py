"""Independent QA / TDD behavioral suite for Patch S7 (v1.0.18) promotions.

Contracts covered:
  - P1_SCALP_M3_SUBSET
  - P2_ML_1H_8_MAJORS
  - P3_SWING_4H_META_SIZER_ACTIVE_8M
  - P4_GOLDEN_POT_NO_MACRO_TRAIL12

Strictly uses isolated tmp_path SQLite DBs and synthetic DataFrames/mocks.
Never touches production datasets/market_cache.db, datasets/microstructure.db, or models/*.joblib.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import sqlite3
import sys
import time
from types import SimpleNamespace
import typing
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SCRIPTS_DIR = os.path.join(ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import data.swing_4h_meta_sizer as s4m  # noqa: E402
from data.swing_4h_strategy import SWING_4H_BAR_MS  # noqa: E402
import learning_tracker as lt  # noqa: E402
from model_trainer import CalibratedMulticlassModel, ModelTrainer  # noqa: E402
import scripts.microstructure_collector as mc  # noqa: E402
import scripts.run_paper_simulation as rps  # noqa: E402
from signal_generator import TradeSignal  # noqa: E402
from smart_trade import PaperTradingEngine, STRATEGY_PROFILES  # noqa: E402


HOUR_MS = 3_600_000
SCALP_BAR_MS = rps.SCALP_BAR_MS
GP_BAR_MS = rps.GP_BAR_MS

EXPECTED_8_MAJORS: Tuple[str, ...] = (
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "NEARUSDT",
    "DOGEUSDT",
    "LINKUSDT",
    "AAVEUSDT",
)
EXPECTED_SCALP_6: Tuple[str, ...] = (
    "ETHUSDT",
    "SOLUSDT",
    "BTCUSDT",
    "LINKUSDT",
    "NEARUSDT",
    "DOGEUSDT",
)


# ---------------------------------------------------------------------------
# Helpers & deterministic fixtures (100% isolated to tmp_path)
# ---------------------------------------------------------------------------

def _run(coro):
    return asyncio.run(coro)


def _make_engine(
    db_path: str,
    *,
    initial_capital: float = 20_000.0,
    risk_pct: float = 0.01,
    max_concurrent: int = 10,
    max_daily_scalps: int = 10,
    max_daily_gp: int = 10,
) -> PaperTradingEngine:
    eng = PaperTradingEngine(
        initial_capital=initial_capital,
        db_path=db_path,
        restore=False,
        max_concurrent_positions=max_concurrent,
    )
    eng.risk_per_trade_pct = risk_pct
    eng.max_daily_scalps = max_daily_scalps
    eng.max_daily_golden_pots = max_daily_gp
    return eng


def _sig(
    symbol: str = "BTCUSDT",
    direction: str = "BUY",
    price: float = 100.0,
    atr: float = 1.0,
    ts: int = 1_700_000_000_000,
    sl_mult: float = 1.5,
    tp_mult: float = 2.5,
) -> TradeSignal:
    sgn = 1.0 if direction == "BUY" else -1.0
    return TradeSignal(
        signal_id=f"sig-{symbol}-{direction}-{ts}",
        timestamp=ts,
        symbol=symbol,
        direction=direction,
        entry_price=price,
        stop_loss=price - sgn * sl_mult * atr,
        take_profit=price + sgn * tp_mult * atr,
        atr=atr,
        confidence=0.82,
        consensus_score=0.75 * sgn,
        position_size=500.0,
        risk_dollars=50.0,
        rationale="test-s7",
        metrics={"regime_alignment": True},
    )


def _funnel_counts(db_path: str) -> Dict[Tuple[str, str], int]:
    with sqlite3.connect(db_path) as con:
        rows = con.execute(
            "SELECT strategy, stage, SUM(count) FROM signal_funnel GROUP BY strategy, stage"
        ).fetchall()
    return {(str(s), str(st)): int(c) for s, st, c in rows}


class _MatchTape:
    def __init__(self, db_path: Optional[str] = None):
        if db_path is not None:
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


class FakeLoader:
    def __init__(self, data_by_sym: Optional[Dict[str, pd.DataFrame]] = None):
        self.data_by_sym = data_by_sym or {}

    async def get_candles(self, symbol: str, timeframe: str, limit: int = 1000, exchange: str = "binance"):
        return self.data_by_sym.get(symbol, pd.DataFrame()).copy()


class _RealLikeLoader:
    """Loader whose class name is NOT FakeLoader so production defaults apply."""

    def __init__(self, data_by_sym: Optional[Dict[str, pd.DataFrame]] = None):
        self.data_by_sym = data_by_sym or {}

    async def get_candles(self, symbol: str, timeframe: str, limit: int = 1000, exchange: str = "binance"):
        return self.data_by_sym.get(symbol, pd.DataFrame()).copy()


class _OneScanner:
    def __init__(self, symbol: str = "PEPEUSDT"):
        self.symbol = symbol

    async def scan_market(self, force_refresh: bool = False):
        return {"top_swings": [{"symbol": self.symbol, "volume_24h_usd": 500e6}], "top_scalps": []}

    async def close(self):
        pass


def _squeeze_df(ts_last: int, direction: str = "BUY", vol_z: float = 1.6, atr_val: float = 0.45) -> pd.DataFrame:
    n = 35
    ts = ts_last - SCALP_BAR_MS * np.arange(n)[::-1]
    close = np.full(n, 100.0, dtype=float)
    open_ = np.full(n, 100.0, dtype=float)
    high = np.full(n, 100.05, dtype=float)
    low = np.full(n, 99.95, dtype=float)
    if direction == "BUY":
        open_[-1] = 100.1
        close[-1] = 101.2
        high[-1] = 101.3
        low[-1] = 100.0
    else:
        open_[-1] = 99.9
        close[-1] = 98.8
        high[-1] = 100.0
        low[-1] = 98.7
    vz = np.full(n, 0.1, dtype=float)
    vz[-1] = vol_z
    sma_val = 99.0 if direction == "BUY" else 101.0
    return pd.DataFrame({
        "timestamp": ts,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": np.full(n, 100.0),
        "atr_14": np.full(n, atr_val),
        "sma_200": np.full(n, sma_val),
        "volume_zscore_20": vz,
    })


def _gp_momentum_df(ts_last: int, side: str = "BUY", close: float = 100.0, sma: float = 95.0, atr: float = 1.0) -> pd.DataFrame:
    n = 130
    sgn = 1.0 if side == "BUY" else -1.0
    ts = ts_last - GP_BAR_MS * np.arange(n)[::-1]
    base = close - sgn * 3.0
    df = pd.DataFrame({
        "timestamp": ts,
        "open": base,
        "high": base + 0.5,
        "low": base - 0.5,
        "close": base,
        "volume": 1.0,
        "sma_200": sma,
        "rsi_14": 55.0 if side == "BUY" else 45.0,
        "atr_14": atr / 3.0,
        "volume_zscore_20": 0.0,
        "dist_vwap_pct": 0.0,
        "liquidity_sweep_bull": 0,
        "liquidity_sweep_bear": 0,
        "at_bullish_poi": 0,
        "at_bearish_poi": 0,
    })
    i = df.index[-1]
    df.loc[i, ["open", "close"]] = [close - sgn * 2.4, close]
    df.loc[i, "high"] = close + 0.1 if side == "BUY" else close + 2.5
    df.loc[i, "low"] = close - 2.5 if side == "BUY" else close - 0.1
    df.loc[i, "atr_14"] = atr
    df.loc[i, "volume_zscore_20"] = 3.0
    return df


def _make_1h_bucket(
    bucket_ts: int,
    o: float,
    h: float,
    l: float,
    c: float,
    v: float = 40.0,
) -> List[Dict[str, float]]:
    mid = (o + c) / 2.0
    per_v = v / 4.0
    rows: List[Dict[str, float]] = []
    for k in range(4):
        bo = o if k == 0 else mid
        bc = c if k == 3 else mid
        bh = h if k == 1 else max(bo, bc)
        bl = l if k == 2 else min(bo, bc)
        rows.append({
            "timestamp": bucket_ts + k * HOUR_MS,
            "open": bo,
            "high": max(bh, bo, bc),
            "low": min(bl, bo, bc),
            "close": bc,
            "volume": per_v,
        })
    return rows


def _build_1h_breakout_df(
    end_bucket_ts: int,
    n_4h: int = 210,
    direction: str = "BUY",
) -> pd.DataFrame:
    start_ts = end_bucket_ts - (n_4h - 1) * SWING_4H_BAR_MS
    rows: List[Dict[str, float]] = []
    for i in range(n_4h - 1):
        ts = start_ts + i * SWING_4H_BAR_MS
        rows.extend(_make_1h_bucket(ts, 100.0, 101.0, 99.0, 100.0, 40.0))
    if direction == "BUY":
        rows.extend(_make_1h_bucket(end_bucket_ts, 100.5, 106.0, 100.0, 105.0, 80.0))
    else:
        rows.extend(_make_1h_bucket(end_bucket_ts, 99.5, 100.0, 94.0, 95.0, 80.0))
    return pd.DataFrame(rows)


def _create_candles_db(db_path: str) -> None:
    with sqlite3.connect(db_path) as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS candles (
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                timestamp INTEGER NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume REAL NOT NULL,
                exchange TEXT DEFAULT 'binance',
                PRIMARY KEY (symbol, timeframe, timestamp, exchange)
            )
            """
        )
        con.commit()


def _insert_synthetic_1h_for_ml(
    db_path: str,
    symbol: str,
    n_bars: int,
    start_ts: int,
    phase: float = 0.0,
) -> None:
    rows = []
    for i in range(n_bars):
        ts = start_ts + i * HOUR_MS
        base = 100.0 + 7.0 * math.sin(i * 0.19 + phase) + 3.0 * math.cos(i * 0.43 + phase)
        step = 1.1 * math.sin(i * 0.71 + phase)
        o = base
        c = max(10.0, base + step)
        h = max(o, c) * (1.0 + 0.008 + 0.003 * ((i % 3) == 0))
        l = min(o, c) * (1.0 - 0.008 - 0.003 * ((i % 4) == 0))
        v = 1000.0 + 200.0 * (i % 7)
        rows.append((symbol, "1h", ts, o, h, l, c, v, "binance"))
    with sqlite3.connect(db_path) as con:
        con.executemany(
            "INSERT OR REPLACE INTO candles (symbol, timeframe, timestamp, open, high, low, close, volume, exchange) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        con.commit()


def _insert_swing_4h_trade_history_1h(
    db_path: str,
    symbol: str,
    start_4h_ts: int,
    n_cycles: int = 10,
    phase_win_first: bool = True,
) -> int:
    """Insert synthetic 1h candles yielding deterministic winning & losing Donchian40 4h trades.

    Returns the timestamp right after the last inserted bar.
    """
    specs: List[Tuple[int, float, float, float, float, float]] = []
    cur_ts = start_4h_ts
    # 205 warmup bars oscillating tightly around 100.0 (sma_200 ~ 100.0, h40 ~ 100.6, l40 ~ 99.4)
    for i in range(205):
        off = 0.25 if (i % 2 == 0) else -0.25
        specs.append((cur_ts, 100.0, 100.6, 99.4, 100.0 + off, 50.0))
        cur_ts += SWING_4H_BAR_MS

    for cyc in range(n_cycles):
        is_win = (cyc % 2 == 0) if phase_win_first else (cyc % 2 == 1)
        # Breakout bar: close=102.2 > h40 (~100.6), dist_sma_200 ~ +2.2%
        specs.append((cur_ts, 100.2, 102.5, 99.9, 102.2, 120.0))
        cur_ts += SWING_4H_BAR_MS
        if is_win:
            # Rally then exit above entry via channel exit / trailing
            specs.append((cur_ts, 102.2, 107.5, 102.0, 107.0, 140.0))
            cur_ts += SWING_4H_BAR_MS
            specs.append((cur_ts, 107.0, 107.2, 104.0, 104.2, 110.0))
            cur_ts += SWING_4H_BAR_MS
            specs.append((cur_ts, 104.2, 104.3, 102.5, 102.8, 100.0))
            cur_ts += SWING_4H_BAR_MS
        else:
            # Immediate reversal hitting SL (~ 102.2 - 2.5*atr)
            specs.append((cur_ts, 102.2, 102.4, 96.0, 96.5, 160.0))
            cur_ts += SWING_4H_BAR_MS
            specs.append((cur_ts, 96.5, 100.2, 96.4, 100.0, 90.0))
            cur_ts += SWING_4H_BAR_MS
        # 44 flat bars so h40/l40 reset back to [99.4, 100.6] and sma_200 stays near 100.0
        for j in range(44):
            off = 0.25 if (j % 2 == 0) else -0.25
            specs.append((cur_ts, 100.0, 100.6, 99.4, 100.0 + off, 50.0))
            cur_ts += SWING_4H_BAR_MS

    rows = []
    for ts, o, h, l, c, v in specs:
        for r in _make_1h_bucket(ts, o, h, l, c, v):
            rows.append((symbol, "1h", int(r["timestamp"]), r["open"], r["high"], r["low"], r["close"], r["volume"], "binance"))

    with sqlite3.connect(db_path) as con:
        con.executemany(
            "INSERT OR REPLACE INTO candles (symbol, timeframe, timestamp, open, high, low, close, volume, exchange) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        con.commit()
    return cur_ts


# ===========================================================================
# P1: SCALP M3_SUBSET (6 symbols, excluding AAVE/XRP, ML15>=0.45, corr_cap=2)
# ===========================================================================

def test_p1_scalp_exports_daemon_default_and_microstructure_invariants(tmp_path):
    assert isinstance(rps.SCALP_SYMBOLS, tuple)
    assert rps.SCALP_SYMBOLS == EXPECTED_SCALP_6
    assert "AAVEUSDT" not in rps.SCALP_SYMBOLS
    assert "XRPUSDT" not in rps.SCALP_SYMBOLS
    assert rps.SCALP_ML15_MIN_PROB == pytest.approx(0.45)
    assert rps.MAX_SAME_DIR_MAJORS == 2

    eng = _make_engine(str(tmp_path / "p1_exp.db"))
    d = rps.PaperTradingDaemon(
        engine=eng,
        loader=FakeLoader(),
        golden_pot_agent=_OneScanner(),
        tape_agent=_MatchTape(str(tmp_path / "micro.db")),
    )
    assert d.scalp_symbols == list(EXPECTED_SCALP_6)

    assert set(mc.BASE_SYMBOLS) == set(EXPECTED_SCALP_6)
    assert len(mc.BASE_SYMBOLS) == 6
    assert "AAVEUSDT" not in mc.BASE_SYMBOLS
    assert "XRPUSDT" not in mc.BASE_SYMBOLS
    assert len(mc.BASE_SYMBOLS) + mc.DEFAULT_GP_TOP_N <= mc.MAX_ACTIVE_SYMBOLS


def test_p1_count_open_same_dir_majors_backward_compat_and_scalp(tmp_path):
    ts0 = 1_700_000_000_000
    eng = _make_engine(str(tmp_path / "p1_cnt.db"))
    d = rps.PaperTradingDaemon(
        engine=eng,
        loader=FakeLoader(),
        golden_pot_agent=_OneScanner(),
        tape_agent=_MatchTape(str(tmp_path / "micro.db")),
    )

    # Open 1 DIRECTIONAL BUY on BTCUSDT, 2 SCALP BUYs (ETHUSDT, LINKUSDT), 1 SCALP SELL (NEARUSDT)
    p_dir = eng.execute_directional_signal(_sig("BTCUSDT", "BUY", 100.0, 1.0, ts=ts0), 100.0, ts0)
    p_sc1 = eng.execute_scalp_signal(_sig("ETHUSDT", "BUY", 100.0, 1.0, ts=ts0), 100.0, ts0, leverage=2.0)
    p_sc2 = eng.execute_scalp_signal(_sig("LINKUSDT", "BUY", 100.0, 1.0, ts=ts0), 100.0, ts0, leverage=2.0)
    p_sc3 = eng.execute_scalp_signal(_sig("NEARUSDT", "SELL", 100.0, 1.0, ts=ts0), 100.0, ts0, leverage=2.0)
    assert p_dir and p_sc1 and p_sc2 and p_sc3

    # Backward-compatible default call counts ONLY OPEN DIRECTIONAL positions in core_symbols
    assert d._count_open_same_dir_majors("BUY") == 1
    assert d._count_open_same_dir_majors("SELL") == 0

    # SCALP scope counts OPEN SCALP positions in scalp_symbols
    assert d._count_open_same_dir_majors("BUY", strategy_type="SCALP", symbols=d.scalp_symbols) == 2
    assert d._count_open_same_dir_majors("SELL", strategy_type="SCALP", symbols=d.scalp_symbols) == 1

    # Closed position is no longer counted
    eng.close_position(p_sc1.position_id, 100.5, ts0 + 60_000, reason="MANUAL_CLOSE")
    assert d._count_open_same_dir_majors("BUY", strategy_type="SCALP", symbols=d.scalp_symbols) == 1


def test_p1_scalp_evaluates_link_near_doge_and_retains_ml15_threshold(tmp_path):
    ts_15 = ((int(time.time() * 1000) // SCALP_BAR_MS) - 1) * SCALP_BAR_MS
    sq_buy = _squeeze_df(ts_15, direction="BUY")

    def _run_for_target(target_sym: str, prob_pair: Tuple[float, float], db_name: str):
        eng = _make_engine(str(tmp_path / db_name))
        d = rps.PaperTradingDaemon(
            engine=eng,
            loader=FakeLoader(),
            golden_pot_agent=_OneScanner(),
            tape_agent=_MatchTape(str(tmp_path / "micro.db")),
            require_strict_tape_majors=True,
            use_scalp_squeeze_ml15=True,
        )
        evaluated: List[str] = []

        async def _fetch_15(sym, now_ts):
            evaluated.append(sym)
            return sq_buy if sym == target_sym else None

        async def _h1(sym, now_ts):
            return 0.01

        async def _comm(context, symbol="X", current_price=0.0, atr=0.0, timestamp=0, use_llm=False):
            return _sig(symbol, "BUY", current_price, atr, ts=timestamp)

        d._scalp_fetch_closed_candles = _fetch_15
        d._compute_swing_features = lambda df: df.copy()
        d._get_symbol_1h_dist_sma200 = _h1
        d._predict_scalp_ml15_probs = lambda latest: prob_pair
        d.engine.core.evaluate_market_async = _comm
        _run(d.evaluate_scalp_opportunities())
        opened = [t for t in d.engine.trade_history if t.action.startswith("OPEN_SCALP_")]
        return evaluated, opened

    # 1) ML15 < 0.45 blocks LINKUSDT
    ev_blk, open_blk = _run_for_target("LINKUSDT", (0.44, 0.20), "p1_ml_blk.db")
    assert set(ev_blk) == set(EXPECTED_SCALP_6)
    assert open_blk == []

    # 2) ML15 >= 0.45 allows LINKUSDT, NEARUSDT, DOGEUSDT
    for idx, sym in enumerate(("LINKUSDT", "NEARUSDT", "DOGEUSDT")):
        ev_ok, open_ok = _run_for_target(sym, (0.45, 0.20), f"p1_ok_{idx}.db")
        assert sym in ev_ok
        assert len(open_ok) == 1 and open_ok[0].symbol == sym


def test_p1_scalp_corr_cap_blocks_third_same_dir_and_allows_opposite_dir(tmp_path):
    ts_15 = ((int(time.time() * 1000) // SCALP_BAR_MS) - 1) * SCALP_BAR_MS
    pre_ts = ts_15 - 10 * SCALP_BAR_MS

    def _run_cap_case(cand_dir: str, db_name: str):
        db_file = str(tmp_path / db_name)
        eng = _make_engine(db_file, initial_capital=50_000.0, max_concurrent=10, max_daily_scalps=10)
        d = rps.PaperTradingDaemon(
            engine=eng,
            loader=FakeLoader(),
            golden_pot_agent=_OneScanner(),
            tape_agent=_MatchTape(str(tmp_path / "micro.db")),
            require_strict_tape_majors=True,
            use_scalp_squeeze_ml15=True,
        )
        # Pre-open 2 LONG SCALP positions in scalp_symbols at an earlier bar
        assert eng.execute_scalp_signal(_sig("ETHUSDT", "BUY", 100.0, 0.5, ts=pre_ts), 100.0, pre_ts, leverage=2.0)
        assert eng.execute_scalp_signal(_sig("LINKUSDT", "BUY", 100.0, 0.5, ts=pre_ts), 100.0, pre_ts, leverage=2.0)

        sq_df = _squeeze_df(ts_15, direction=cand_dir)

        async def _fetch_15(sym, now_ts):
            return sq_df if sym == "NEARUSDT" else None

        async def _h1(sym, now_ts):
            return 0.01 if cand_dir == "BUY" else -0.01

        async def _comm(context, symbol="X", current_price=0.0, atr=0.0, timestamp=0, use_llm=False):
            return _sig(symbol, cand_dir, current_price, atr, ts=timestamp)

        d._scalp_fetch_closed_candles = _fetch_15
        d._compute_swing_features = lambda df: df.copy()
        d._get_symbol_1h_dist_sma200 = _h1
        d._predict_scalp_ml15_probs = lambda latest: (0.60, 0.20) if cand_dir == "BUY" else (0.20, 0.60)
        d.engine.core.evaluate_market_async = _comm
        _run(d.evaluate_scalp_opportunities())
        eng.funnel_flush()
        open_pos = [(p.symbol, p.side) for p in eng.positions.values() if p.status == "OPEN" and p.strategy_type == "SCALP"]
        return open_pos, _funnel_counts(db_file)

    # 3rd same-dir (BUY on NEARUSDT) must be blocked with gate_blocked
    open_same, fc_same = _run_cap_case("BUY", "p1_cap_block.db")
    assert set(open_same) == {("ETHUSDT", "LONG"), ("LINKUSDT", "LONG")}
    assert fc_same.get(("SCALP", "reject:gate_blocked"), 0) >= 1

    # Opposite-dir (SELL on NEARUSDT) must be allowed
    open_opp, _ = _run_cap_case("SELL", "p1_cap_allow_opp.db")
    assert set(open_opp) == {("ETHUSDT", "LONG"), ("LINKUSDT", "LONG"), ("NEARUSDT", "SHORT")}


# ===========================================================================
# P2: ML 1H 8-MAJORS + Platt Calibration + Dual Daily Retrain
# ===========================================================================

def test_p2_ml_1h_8_majors_export_subset_explicit_single_and_platt_promotion(tmp_path):
    assert isinstance(lt.ML_1H_TRAINING_SYMBOLS, tuple)
    assert lt.ML_1H_TRAINING_SYMBOLS == EXPECTED_8_MAJORS

    db_path = str(tmp_path / "ml_cache.db")
    model_dir = str(tmp_path / "models")
    _create_candles_db(db_path)

    start_ts = 1_700_000_000_000
    subset_4 = ("BTCUSDT", "ETHUSDT", "NEARUSDT", "LINKUSDT")
    for idx, sym in enumerate(subset_4):
        _insert_synthetic_1h_for_ml(db_path, sym, n_bars=650, start_ts=start_ts, phase=idx * 0.7)
    # Insufficient bars (< 500) should be skipped gracefully
    _insert_synthetic_1h_for_ml(db_path, "AAVEUSDT", n_bars=120, start_ts=start_ts, phase=2.5)

    mgr = lt.ModelEvolutionManager(db_path=db_path, model_dir=model_dir)

    # 1. Default 8-major selection gracefully uses the 4 available symbols >= 500 bars + Platt + metadata
    rep1 = mgr.run_retraining_cycle(
        symbol="BTCUSDT",
        timeframe="1h",
        model_type="rf",
        force_promote=True,
        calibration_method="platt",
    )
    assert set(rep1["symbols_used"]) == set(subset_4)
    assert "AAVEUSDT" not in rep1["symbols_used"]
    model_path = os.path.join(model_dir, "rf_model_v1.joblib")
    payload1 = ModelTrainer.load_model(model_path)
    assert isinstance(payload1["model"], CalibratedMulticlassModel)
    assert payload1["model"].method == "platt"
    assert payload1["calibration_method"] == "platt"
    assert set(payload1["symbols_used"]) == set(subset_4)

    # 2. Second promotion archives previous champion to model_dir/archive/
    rep2 = mgr.run_retraining_cycle(
        symbol="BTCUSDT",
        timeframe="1h",
        model_type="rf",
        force_promote=True,
        calibration_method="platt",
    )
    assert set(rep2["symbols_used"]) == set(subset_4)
    archive_files = os.listdir(os.path.join(model_dir, "archive"))
    assert len(archive_files) >= 1
    archived_payload = ModelTrainer.load_model(os.path.join(model_dir, "archive", archive_files[0]))
    assert isinstance(archived_payload["model"], CalibratedMulticlassModel)

    # 3. Explicit symbols override
    rep_exp = mgr.run_retraining_cycle(
        symbol="BTCUSDT",
        timeframe="1h",
        model_type="rf",
        force_promote=False,
        symbols=("BTCUSDT", "ETHUSDT"),
        calibration_method="platt",
    )
    assert rep_exp["symbols_used"] == ["BTCUSDT", "ETHUSDT"]

    # 4. Non-BTCUSDT single-symbol mode when symbols=None
    rep_eth = mgr.run_retraining_cycle(
        symbol="ETHUSDT",
        timeframe="1h",
        model_type="rf",
        force_promote=False,
        symbols=None,
        calibration_method="platt",
    )
    assert rep_eth["symbols_used"] == ["ETHUSDT"]


def test_p2_daemon_daily_ml_retrain_models_runs_lgbm_and_rf_without_silent_failure(tmp_path, monkeypatch, caplog):
    eng = _make_engine(str(tmp_path / "p2_daemon.db"))
    d = rps.PaperTradingDaemon(
        engine=eng,
        loader=FakeLoader(),
        golden_pot_agent=_OneScanner(),
        tape_agent=_MatchTape(str(tmp_path / "micro.db")),
    )
    assert hasattr(d, "_run_daily_ml_retrain_models")

    calls: List[Dict[str, Any]] = []

    def _fake_retrain_ok(self, **kwargs):
        calls.append({"db_path": self.db_path, **kwargs})
        return {"model_type": kwargs.get("model_type"), "promoted": False, "calibration_method": kwargs.get("calibration_method")}

    monkeypatch.setattr(lt.ModelEvolutionManager, "run_retraining_cycle", _fake_retrain_ok)
    res_ok = d._run_daily_ml_retrain_models(db_path=str(tmp_path / "synthetic.db"))
    called_types = [c.get("model_type") for c in calls]
    assert set(called_types) == {"lgbm", "rf"}
    assert all(c.get("calibration_method") == "platt" for c in calls)
    assert isinstance(res_ok, (list, dict))
    assert len(res_ok) == 2

    # Failure in one model_type must log a warning and still execute the other
    calls.clear()

    def _fake_retrain_partial_fail(self, **kwargs):
        calls.append({"db_path": self.db_path, **kwargs})
        if kwargs.get("model_type") == "lgbm":
            raise RuntimeError("simulated lgbm failure")
        return {"model_type": kwargs.get("model_type"), "promoted": True}

    monkeypatch.setattr(lt.ModelEvolutionManager, "run_retraining_cycle", _fake_retrain_partial_fail)
    with caplog.at_level(logging.WARNING, logger="ia_trader.paper_simulation"):
        res_partial = d._run_daily_ml_retrain_models(db_path=str(tmp_path / "synthetic.db"))

    assert set(c.get("model_type") for c in calls) == {"lgbm", "rf"}
    assert len(res_partial) >= 1
    assert any(r.levelno >= logging.WARNING for r in caplog.records)


# ===========================================================================
# P3: SWING_4H Meta-Sizer Active + 8-Major Training + Core-Only Live Execution
# ===========================================================================

def test_p3_swing_4h_meta_sizer_exports_8m_fit_and_zero_lookahead(tmp_path):
    assert tuple(s4m.CORE_SYMBOLS) == ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    assert tuple(s4m.TRAINING_SYMBOLS) == EXPECTED_8_MAJORS

    db_clean = str(tmp_path / "s4h_clean.db")
    db_future = str(tmp_path / "s4h_future.db")
    _create_candles_db(db_clean)
    _create_candles_db(db_future)

    start_4h = ((1_700_000_000_000 // SWING_4H_BAR_MS) * SWING_4H_BAR_MS)
    syms_5 = ("BTCUSDT", "ETHUSDT", "XRPUSDT", "NEARUSDT", "DOGEUSDT")
    cutoff_ts = start_4h
    for idx, sym in enumerate(syms_5):
        end_ts = _insert_swing_4h_trade_history_1h(
            db_clean, sym, start_4h, n_cycles=10, phase_win_first=(idx % 2 == 0)
        )
        _insert_swing_4h_trade_history_1h(
            db_future, sym, start_4h, n_cycles=10, phase_win_first=(idx % 2 == 0)
        )
        cutoff_ts = max(cutoff_ts, end_ts)

    # Add wildly different post-cutoff candles to db_future strictly AFTER cutoff_ts
    future_rows = []
    for sym in syms_5:
        for k in range(1, 25):
            ts_f = cutoff_ts + k * HOUR_MS
            px = 500.0 + k * 20.0
            future_rows.append((sym, "1h", ts_f, px, px + 30.0, px - 30.0, px + 10.0, 9999.0, "binance"))
    with sqlite3.connect(db_future) as con:
        con.executemany(
            "INSERT OR REPLACE INTO candles (symbol, timeframe, timestamp, open, high, low, close, volume, exchange) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            future_rows,
        )
        con.commit()

    sizer_clean = s4m.Swing4HMetaSizer(cache_db_path=db_clean, mode="active", min_train_samples=40)
    sizer_future = s4m.Swing4HMetaSizer(cache_db_path=db_future, mode="shadow", min_train_samples=40)
    assert tuple(sizer_clean.train_symbols) == EXPECTED_8_MAJORS

    assert sizer_clean.fit_expanding_from_db(cutoff_ts) is True
    assert sizer_future.fit_expanding_from_db(cutoff_ts) is True
    assert sizer_clean._train_symbols_count == 5
    assert sizer_clean._train_symbols_count > 3
    assert sizer_clean._train_n >= 40
    assert sizer_clean._train_n == sizer_future._train_n
    assert sizer_clean._base_rate == pytest.approx(sizer_future._base_rate)

    # Build 4h map for score_entry
    df_4h_btc = _build_1h_breakout_df(cutoff_ts - SWING_4H_BAR_MS, n_4h=210, direction="BUY")
    from data.swing_4h_strategy import compute_swing_4h_indicators, resample_1h_to_closed_4h
    c4_btc = compute_swing_4h_indicators(resample_1h_to_closed_4h(df_4h_btc, now_ms=cutoff_ts))
    df_4h_map = {"BTCUSDT": c4_btc}

    res_active = sizer_clean.score_entry("BTCUSDT", "BUY", df_4h_map, {}, cutoff_ts)
    res_future = sizer_future.score_entry("BTCUSDT", "BUY", df_4h_map, {}, cutoff_ts)

    assert isinstance(res_active["train_symbols_count"], int)
    assert res_active["train_symbols_count"] == 5
    assert res_active["meta_prob"] is not None
    assert res_active["meta_prob"] == pytest.approx(res_future["meta_prob"])

    # Active mode clamps applied_mult == combined_shadow_mult in [0.4, 2.0]; shadow mode fixes applied_mult == 1.0
    assert res_active["mode"] == "active"
    assert res_active["applied_mult"] == pytest.approx(res_active["combined_shadow_mult"])
    assert 0.4 <= res_active["applied_mult"] <= 2.0
    assert res_future["mode"] == "shadow"
    assert res_future["applied_mult"] == pytest.approx(1.0)


def test_p3_daemon_swing_4h_meta_mode_defaults_rollback_core_restriction_and_corr_cap(tmp_path, monkeypatch):
    # 1. Default mode: "active" for real-like loader, "shadow" for FakeLoader, explicit override respected
    d_real = rps.PaperTradingDaemon(
        engine=_make_engine(str(tmp_path / "p3_real.db")),
        loader=_RealLikeLoader(),
        golden_pot_agent=_OneScanner(),
        tape_agent=_MatchTape(str(tmp_path / "micro.db")),
    )
    d_fake = rps.PaperTradingDaemon(
        engine=_make_engine(str(tmp_path / "p3_fake.db")),
        loader=FakeLoader(),
        golden_pot_agent=_OneScanner(),
        tape_agent=_MatchTape(str(tmp_path / "micro.db")),
    )
    d_override = rps.PaperTradingDaemon(
        engine=_make_engine(str(tmp_path / "p3_ovr.db")),
        loader=_RealLikeLoader(),
        golden_pot_agent=_OneScanner(),
        tape_agent=_MatchTape(str(tmp_path / "micro.db")),
        swing_4h_meta_mode="shadow",
    )
    assert d_real.swing_4h_meta_sizer.mode == "active"
    assert d_fake.swing_4h_meta_sizer.mode == "shadow"
    assert d_override.swing_4h_meta_sizer.mode == "shadow"

    # Freeze clock just after closed 4h bucket so _RealLikeLoader never hits stale_bar
    b0 = ((1_700_000_000_000) // SWING_4H_BAR_MS) * SWING_4H_BAR_MS
    now_ms = b0 + SWING_4H_BAR_MS + 10_000
    monkeypatch.setattr(rps.time, "time", lambda: now_ms / 1000.0)

    df_buy = _build_1h_breakout_df(b0, n_4h=210, direction="BUY")
    df_sell = _build_1h_breakout_df(b0, n_4h=210, direction="SELL")

    # 2. Core-only live execution + sim_settings fallback vs "shadow" rollback override
    all_8_data = {sym: df_buy for sym in EXPECTED_8_MAJORS}
    eng_sim = _make_engine(str(tmp_path / "p3_sim.db"), initial_capital=50_000.0, max_concurrent=10)
    d_sim = rps.PaperTradingDaemon(
        engine=eng_sim,
        loader=_RealLikeLoader(all_8_data),
        golden_pot_agent=_OneScanner(),
        tape_agent=_MatchTape(str(tmp_path / "micro.db")),
    )
    d_sim.enable_live_context_enrichment = False

    observed_modes: List[Optional[str]] = []

    def _spy_score(symbol, side, df_4h_map, context, bar_ts_ms, mode_override=None):
        observed_modes.append(mode_override)
        applied = 1.35 if mode_override == "active" else 1.0
        return {
            "mode": mode_override,
            "meta_prob": 0.62,
            "meta_size_mult": 1.2,
            "vol_target_mult": 1.125,
            "atr_risk_parity_mult": 1.0,
            "rs_14d_mult": 1.0,
            "combined_shadow_mult": 1.35,
            "applied_mult": applied,
            "train_n": 60,
            "train_symbols_count": 8,
            "features": {},
        }

    d_sim.swing_4h_meta_sizer.score_entry = _spy_score
    d_sim.core_symbols = ["BTCUSDT"]
    _run(d_sim.evaluate_swing_4h_opportunities())
    assert observed_modes[-1] == "active"
    open_syms = {p.symbol for p in eng_sim.positions.values() if p.status == "OPEN"}
    assert open_syms == {"BTCUSDT"}
    for alt in ("XRPUSDT", "NEARUSDT", "DOGEUSDT", "LINKUSDT", "AAVEUSDT"):
        assert alt not in open_syms

    # Now set simulation_settings["swing_4h_meta_sizing_mode"] = "shadow" -> immediate rollback
    eng_sim.update_simulation_settings({"swing_4h_meta_sizing_mode": "shadow"})
    d_sim.core_symbols = ["ETHUSDT"]
    _run(d_sim.evaluate_swing_4h_opportunities())
    assert observed_modes[-1] == "shadow"

    # 3. SWING_4H directional correlation cap=2 blocks 3rd same-dir & allows opposite-dir
    db_cap = str(tmp_path / "p3_cap.db")
    eng_cap = _make_engine(db_cap, initial_capital=50_000.0, max_concurrent=10)
    d_cap = rps.PaperTradingDaemon(
        engine=eng_cap,
        loader=_RealLikeLoader({"BTCUSDT": df_buy, "ETHUSDT": df_buy, "SOLUSDT": df_buy}),
        golden_pot_agent=_OneScanner(),
        tape_agent=_MatchTape(str(tmp_path / "micro.db")),
    )
    d_cap.enable_live_context_enrichment = False
    pre_ts = b0 - 5 * SWING_4H_BAR_MS
    assert eng_cap.execute_swing_4h_signal(_sig("BTCUSDT", "BUY", 105.0, 1.0, ts=pre_ts), 105.0, pre_ts, leverage=2.0)
    assert eng_cap.execute_swing_4h_signal(_sig("ETHUSDT", "BUY", 105.0, 1.0, ts=pre_ts), 105.0, pre_ts, leverage=2.0)

    # 3rd same-dir (BUY on SOLUSDT) blocked -> gate_blocked
    _run(d_cap.evaluate_swing_4h_opportunities())
    eng_cap.funnel_flush()
    assert {(p.symbol, p.side) for p in eng_cap.positions.values() if p.status == "OPEN"} == {
        ("BTCUSDT", "LONG"),
        ("ETHUSDT", "LONG"),
    }
    assert _funnel_counts(db_cap).get(("SWING_4H", "reject:gate_blocked"), 0) >= 1

    # Opposite-dir (SELL on SOLUSDT) allowed
    d_cap.loader.data_by_sym["SOLUSDT"] = df_sell
    _run(d_cap.evaluate_swing_4h_opportunities())
    assert {(p.symbol, p.side) for p in eng_cap.positions.values() if p.status == "OPEN"} == {
        ("BTCUSDT", "LONG"),
        ("ETHUSDT", "LONG"),
        ("SOLUSDT", "SHORT"),
    }


def test_p3_swing_4h_active_sizing_scales_margin_and_type_hints(tmp_path, monkeypatch):
    # 1. Type hints on _count_open_same_dir_majors must resolve cleanly without NameError
    hints = typing.get_type_hints(rps.PaperTradingDaemon._count_open_same_dir_majors)
    assert "symbols" in hints
    assert hints["return"] is int

    # 2. Direct engine execute_swing_4h_signal(..., risk_scale_mult=0.5) halves margin vs 1.0
    ts0 = ((1_700_000_000_000) // SWING_4H_BAR_MS) * SWING_4H_BAR_MS
    eng_1 = _make_engine(str(tmp_path / "sw_direct_1.db"), initial_capital=100_000.0, risk_pct=0.01)
    eng_half = _make_engine(str(tmp_path / "sw_direct_half.db"), initial_capital=100_000.0, risk_pct=0.01)
    p_1 = eng_1.execute_swing_4h_signal(_sig("BTCUSDT", "BUY", 100.0, 2.0, ts=ts0, sl_mult=2.5), 100.0, ts0, leverage=2.0, risk_scale_mult=1.0)
    p_half = eng_half.execute_swing_4h_signal(_sig("BTCUSDT", "BUY", 100.0, 2.0, ts=ts0, sl_mult=2.5), 100.0, ts0, leverage=2.0, risk_scale_mult=0.5)
    assert p_1 is not None and p_half is not None
    assert p_half.margin == pytest.approx(0.5 * p_1.margin, rel=1e-4)
    assert p_half.notional == pytest.approx(0.5 * p_1.notional, rel=1e-4)

    # 3. End-to-end daemon evaluate_swing_4h_opportunities with risk_per_trade_pct=0.01:
    #    active (applied_mult=1.5) vs shadow (applied_mult=1.0) genuinely scales pos.margin & pos.notional (~1.5x)
    b0 = ((1_700_000_000_000) // SWING_4H_BAR_MS) * SWING_4H_BAR_MS
    now_ms = b0 + SWING_4H_BAR_MS + 10_000
    monkeypatch.setattr(rps.time, "time", lambda: now_ms / 1000.0)
    df_buy = _build_1h_breakout_df(b0, n_4h=210, direction="BUY")

    def _run_mode(meta_mode: str, mult: float, db_name: str):
        eng = _make_engine(str(tmp_path / db_name), initial_capital=100_000.0, risk_pct=0.01, max_concurrent=10)
        d = rps.PaperTradingDaemon(
            engine=eng,
            loader=_RealLikeLoader({"BTCUSDT": df_buy}),
            golden_pot_agent=_OneScanner(),
            tape_agent=_MatchTape(str(tmp_path / "micro.db")),
            swing_4h_meta_mode=meta_mode,
        )
        d.enable_live_context_enrichment = False
        d.core_symbols = ["BTCUSDT"]

        def _fake_score(symbol, side, df_4h_map, context, bar_ts_ms, mode_override=None):
            eff_mult = mult if mode_override == "active" else 1.0
            return {
                "mode": mode_override,
                "meta_prob": 0.65,
                "meta_size_mult": 1.25,
                "vol_target_mult": 1.2,
                "atr_risk_parity_mult": 1.0,
                "rs_14d_mult": 1.0,
                "combined_shadow_mult": mult,
                "applied_mult": eff_mult,
                "train_n": 60,
                "train_symbols_count": 8,
                "features": {},
            }

        d.swing_4h_meta_sizer.score_entry = _fake_score
        _run(d.evaluate_swing_4h_opportunities())
        assert len(eng.positions) == 1
        return next(iter(eng.positions.values()))

    pos_shadow = _run_mode("shadow", 1.5, "sw_e2e_shadow.db")
    pos_active = _run_mode("active", 1.5, "sw_e2e_active.db")
    margin_ratio = pos_active.margin / pos_shadow.margin
    notional_ratio = pos_active.notional / pos_shadow.notional
    assert margin_ratio > 1.35 and margin_ratio != pytest.approx(1.0)
    assert notional_ratio > 1.35 and notional_ratio != pytest.approx(1.0)
    assert margin_ratio == pytest.approx(1.5, rel=0.05)
    assert notional_ratio == pytest.approx(1.5, rel=0.05)


# ===========================================================================
# P4: GOLDEN_POT No Macro BTC Gate + Trail 1.2x
# ===========================================================================

def test_p4_golden_pot_profile_and_gp_trail_atr_mult_constant():
    gp = STRATEGY_PROFILES["GOLDEN_POT"]
    assert gp.trail_atr_mult == pytest.approx(1.2)
    assert gp.sl_atr_mult == pytest.approx(1.5)
    assert gp.tp1_atr_mult == pytest.approx(1.5)
    assert gp.tp2_atr_mult == pytest.approx(2.5)
    assert gp.tp3_atr_mult == pytest.approx(0.0)
    assert gp.tp1_fraction == pytest.approx(0.40)
    assert gp.tp2_fraction == pytest.approx(0.30)
    assert gp.max_holding_bars == 36

    dir_prof = STRATEGY_PROFILES["DIRECTIONAL"]
    assert dir_prof.trail_atr_mult == pytest.approx(1.2)
    assert dir_prof.tp1_fraction == pytest.approx(0.40)
    assert dir_prof.tp2_fraction == pytest.approx(0.30)
    assert dir_prof.tp3_atr_mult == pytest.approx(0.0)

    assert rps.GP_TRAIL_ATR_MULT == pytest.approx(1.2)


def test_p4_daemon_enforce_gp_btc_macro_default_false_and_rollback_switch(tmp_path, monkeypatch):
    ts_gp = ((1_700_000_000_000) // GP_BAR_MS) * GP_BAR_MS
    now_ms = ts_gp + GP_BAR_MS + 10_000
    monkeypatch.setattr(rps.time, "time", lambda: now_ms / 1000.0)
    gp_df = _gp_momentum_df(ts_gp, side="BUY")

    def _run_gp(enforce_arg: Optional[bool], db_name: str):
        eng = _make_engine(str(tmp_path / db_name), initial_capital=20_000.0, max_concurrent=10, max_daily_gp=10)
        d = rps.PaperTradingDaemon(
            engine=eng,
            loader=_RealLikeLoader(),
            golden_pot_agent=_OneScanner("PEPEUSDT"),
            tape_agent=_MatchTape(str(tmp_path / "micro.db")),
            enforce_gp_btc_macro=enforce_arg,
        )
        d.enable_live_context_enrichment = False

        async def _fetch_gp(sym, now_ts):
            return gp_df

        async def _btc_dist(sym, now_ts):
            return -0.03  # BTC -3% below SMA200

        async def _comm(context, symbol="X", current_price=0.0, atr=0.0, timestamp=0, use_llm=False):
            return _sig(symbol, "BUY", current_price, atr, ts=timestamp)

        d._gp_fetch_closed_candles = _fetch_gp
        d._compute_swing_features = lambda df: df.copy()
        d._get_symbol_1h_dist_sma200 = _btc_dist
        d.engine.core.evaluate_market_async = _comm
        _run(d.evaluate_golden_pot_opportunities())
        opened = [t for t in d.engine.trade_history if t.action.startswith("OPEN_GOLDEN_POT_")]
        return d, opened

    # Default enforce_gp_btc_macro=None on non-FakeLoader must default to False and allow counter-trend GP BUY
    d_default, opened_default = _run_gp(None, "p4_default.db")
    assert d_default.enforce_gp_btc_macro is False
    assert len(opened_default) == 1
    assert opened_default[0].symbol == "PEPEUSDT"

    # Explicit rollback switch enforce_gp_btc_macro=True still blocks counter-trend GP BUY
    d_rollback, opened_rollback = _run_gp(True, "p4_rollback.db")
    assert d_rollback.enforce_gp_btc_macro is True
    assert opened_rollback == []


# ===========================================================================
# P2-1: Training Majors 1h Cache Refresh (8-major & 4h non-scalp cadence)
# ===========================================================================

def _sample_1h_rows(n_rows: int = 5) -> pd.DataFrame:
    ts = 1_700_000_000_000 + HOUR_MS * np.arange(n_rows)
    return pd.DataFrame({
        "timestamp": ts,
        "open": np.full(n_rows, 100.0),
        "high": np.full(n_rows, 101.0),
        "low": np.full(n_rows, 99.0),
        "close": np.full(n_rows, 100.5),
        "volume": np.full(n_rows, 500.0),
    })


class _RecordingCandlesLoader:
    """Isolated loader recording (symbol, timeframe, limit, exchange) calls."""

    def __init__(self, handler):
        self.handler = handler
        self.calls: List[Tuple[str, str, int, str]] = []

    async def get_candles(
        self,
        symbol: str,
        timeframe: str = "1h",
        limit: int = 100,
        exchange: str = "bitget",
        **kwargs,
    ):
        self.calls.append((symbol, timeframe, limit, exchange))
        return self.handler(symbol, timeframe, limit, exchange)

    async def close(self):
        pass


def test_p2_1_refresh_training_majors_1h_defaults_fallback_and_partial_error(tmp_path, caplog):
    interval = getattr(
        rps,
        "TRAINING_MAJORS_REFRESH_INTERVAL_S",
        getattr(rps.PaperTradingDaemon, "TRAINING_MAJORS_REFRESH_INTERVAL_S", None),
    )
    assert interval == pytest.approx(14400.0)

    def _handler(sym: str, tf: str, limit: int, exchange: str):
        if sym == "XRPUSDT":
            # Empty DataFrame on binance -> must fall back to bitget
            return pd.DataFrame() if exchange == "binance" else _sample_1h_rows(12)
        if sym == "AAVEUSDT":
            # None on binance -> must fall back to bitget
            return None if exchange == "binance" else _sample_1h_rows(7)
        if sym == "LINKUSDT":
            # Both binance (None) and bitget (empty) return no candles -> 0
            return None if exchange == "binance" else pd.DataFrame()
        if sym == "SOLUSDT":
            # Exception on one symbol must NOT abort remaining symbols
            raise RuntimeError("simulated SOLUSDT fetch failure")
        return _sample_1h_rows(5) if exchange == "binance" else pd.DataFrame()

    loader = _RecordingCandlesLoader(_handler)
    eng = _make_engine(str(tmp_path / "p2_1_refresh.db"))
    d = rps.PaperTradingDaemon(
        engine=eng,
        loader=loader,
        golden_pot_agent=_OneScanner(),
        tape_agent=_MatchTape(str(tmp_path / "micro.db")),
    )

    with caplog.at_level(logging.WARNING, logger="ia_trader.paper_simulation"):
        res = _run(d._refresh_training_majors_1h(limit=123))

    assert set(res.keys()) == set(EXPECTED_8_MAJORS)
    assert res["BTCUSDT"] == 5
    assert res["ETHUSDT"] == 5
    assert res["NEARUSDT"] == 5
    assert res["DOGEUSDT"] == 5
    assert res["XRPUSDT"] == 12
    assert res["AAVEUSDT"] == 7
    assert res["LINKUSDT"] == 0
    assert res["SOLUSDT"] == 0

    # Every symbol was attempted on binance with timeframe="1h" and limit=123
    binance_syms = [c[0] for c in loader.calls if c[3] == "binance"]
    assert set(binance_syms) == set(EXPECTED_8_MAJORS)
    assert all(c[1] == "1h" and c[2] == 123 for c in loader.calls)

    # Bitget fallback was invoked ONLY for symbols where binance returned empty/None
    bitget_syms = [c[0] for c in loader.calls if c[3] == "bitget"]
    assert set(bitget_syms) == {"XRPUSDT", "AAVEUSDT", "LINKUSDT"}

    # Warning logged for failing symbol without hiding remaining symbols
    assert any(r.levelno >= logging.WARNING for r in caplog.records)


def test_p2_1_maybe_refresh_non_scalp_training_majors_1h_4h_throttle(tmp_path):
    def _handler(sym: str, tf: str, limit: int, exchange: str):
        return _sample_1h_rows(9)

    loader = _RecordingCandlesLoader(_handler)
    eng = _make_engine(str(tmp_path / "p2_1_throttle.db"))
    d = rps.PaperTradingDaemon(
        engine=eng,
        loader=loader,
        golden_pot_agent=_OneScanner(),
        tape_agent=_MatchTape(str(tmp_path / "micro.db")),
    )
    assert d._last_training_majors_refresh_s == pytest.approx(0.0)

    t0 = 1_700_000_000.0
    # 1. Initial call triggers immediately and refreshes ONLY non-scalp majors (XRPUSDT, AAVEUSDT)
    res1 = _run(d._maybe_refresh_non_scalp_training_majors_1h(now_s=t0, limit=150))
    assert set(res1.keys()) == {"XRPUSDT", "AAVEUSDT"}
    assert res1 == {"XRPUSDT": 9, "AAVEUSDT": 9}
    assert {c[0] for c in loader.calls} == {"XRPUSDT", "AAVEUSDT"}
    assert all(c[1] == "1h" and c[2] == 150 and c[3] == "binance" for c in loader.calls)

    # 2. Calling again within < 14400s returns {} and makes zero loader.get_candles calls
    loader.calls.clear()
    res2 = _run(d._maybe_refresh_non_scalp_training_majors_1h(now_s=t0 + 14399.0, limit=150))
    assert res2 == {}
    assert loader.calls == []

    # 3. Calling again after >= 14400s refreshes XRPUSDT and AAVEUSDT again
    res3 = _run(d._maybe_refresh_non_scalp_training_majors_1h(now_s=t0 + 14400.0, limit=150))
    assert set(res3.keys()) == {"XRPUSDT", "AAVEUSDT"}
    assert res3 == {"XRPUSDT": 9, "AAVEUSDT": 9}
    assert {c[0] for c in loader.calls} == {"XRPUSDT", "AAVEUSDT"}


def test_p2_1_run_loop_refreshes_training_majors_before_daily_ml_retrain(tmp_path, monkeypatch):
    assert hasattr(rps.PaperTradingDaemon, "_refresh_training_majors_1h")
    loader = _RecordingCandlesLoader(lambda sym, tf, limit, ex: _sample_1h_rows(5))
    eng = _make_engine(str(tmp_path / "p2_1_loop.db"))
    d = rps.PaperTradingDaemon(
        poll_interval_seconds=0,
        engine=eng,
        loader=loader,
        golden_pot_agent=_OneScanner(),
        tape_agent=_MatchTape(str(tmp_path / "micro.db")),
        enable_realtime_monitor=False,
    )
    d.enable_live_context_enrichment = False
    d._last_ml_retrain_check_s = 1_700_000_000.0
    d._save_last_ml_retrain_check_s = lambda ts: None

    mono_now = {"v": 100.0}
    cycles = {"n": 0}

    async def _noop_async(*args, **kwargs):
        return None

    async def _count_cycle(*args, **kwargs):
        cycles["n"] += 1
        if cycles["n"] >= 3:
            d.is_running = False

    async def _advance_mono(*args, **kwargs):
        mono_now["v"] = 200.0

    d.update_active_positions = _count_cycle
    d.evaluate_golden_pot_opportunities = _noop_async
    d.evaluate_scalp_opportunities = _noop_async
    d.evaluate_swing_opportunities = _noop_async
    d.evaluate_swing_4h_opportunities = _advance_mono

    events: List[Tuple[str, Any]] = []

    async def _spy_refresh(symbols=None, limit=200):
        events.append(("refresh", None if symbols is None else tuple(symbols)))
        return {s: 5 for s in (symbols or EXPECTED_8_MAJORS)}

    def _spy_retrain(db_path=None):
        events.append(("retrain", db_path))
        d.is_running = False
        return {}

    d._refresh_training_majors_1h = _spy_refresh
    d._run_daily_ml_retrain_models = _spy_retrain
    d._run_daily_ml_retrain_15m = lambda *a, **k: {}

    monkeypatch.setattr(rps.time, "time", lambda: 1_700_100_000.0)
    monkeypatch.setattr(rps.time, "monotonic", lambda: mono_now["v"])

    _run(d.run_loop(max_cycles=0))

    assert ("retrain", None) in events
    retrain_idx = events.index(("retrain", None))
    refresh_indices = [
        idx for idx, (kind, syms) in enumerate(events[:retrain_idx])
        if kind == "refresh" and (syms is None or set(syms) == set(EXPECTED_8_MAJORS))
    ]
    assert refresh_indices, f"Expected full 8-major refresh before retrain, got events={events}"
