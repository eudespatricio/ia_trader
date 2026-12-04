"""Independent behavioral QA tests for Patch S8:
- F1: GOLDEN_POT 5m clock-sync cache refresh in PaperTradingDaemon
- F3: SWING_4H CH1_LIVE_ATR closed-bar ratchet, live tick monitor parity,
      daemon closed-4h ratchet, restart persistence, and offline reference parity.
"""

from __future__ import annotations

import asyncio
import math
import os
import sqlite3
import sys
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SCRIPTS_DIR = os.path.join(ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from agents.golden_pot_agent import GoldenPotAgent  # noqa: E402
from data.swing_4h_strategy import (  # noqa: E402
    SWING_4H_BAR_MS,
    compute_swing_4h_indicators,
)
import scripts.eval_swing_4h_reference as eval_ref  # noqa: E402
import scripts.run_paper_simulation as rps  # noqa: E402
from signal_generator import TradeSignal  # noqa: E402
from smart_trade import PaperTradingEngine  # noqa: E402

HOUR_MS = 3_600_000
GP_BAR_MS = 300_000
BASE_4H_TS = (1_700_000_000_000 // SWING_4H_BAR_MS) * SWING_4H_BAR_MS
BASE_5M_TS = (1_700_000_100_000 // GP_BAR_MS) * GP_BAR_MS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_engine(tmp_path, name: str = "s8_test.db", restore: bool = False) -> PaperTradingEngine:
    return PaperTradingEngine(initial_capital=10_000.0, db_path=str(tmp_path / name), restore=restore)


def _make_signal(
    symbol: str = "BTCUSDT",
    direction: str = "BUY",
    price: float = 100.0,
    atr: float = 2.0,
    ts: int = BASE_4H_TS,
    confidence: float = 0.75,
) -> TradeSignal:
    sgn = 1.0 if direction == "BUY" else -1.0
    return TradeSignal(
        signal_id=f"sig_{symbol}_{ts}_{direction}",
        timestamp=ts,
        symbol=symbol,
        direction=direction,
        entry_price=price,
        stop_loss=price - sgn * 2.5 * atr,
        take_profit=0.0,
        atr=atr,
        confidence=confidence,
        consensus_score=sgn * confidence,
        position_size=1000.0,
        risk_dollars=50.0,
        rationale="Patch S8 test signal",
        metrics={"regime_alignment": True},
    )


def _make_1h_bucket(
    bucket_ts: int,
    o: float,
    h: float,
    l: float,
    c: float,
    v: float = 10.0,
) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    mid = (o + c) / 2.0
    per_v = v / 4.0
    for k in range(4):
        bo = o if k == 0 else mid
        bc = c if k == 3 else mid
        bh = max(h if k == 1 else max(bo, bc), bo, bc)
        bl = min(l if k == 2 else min(bo, bc), bo, bc)
        rows.append(
            {
                "timestamp": bucket_ts + k * HOUR_MS,
                "open": bo,
                "high": bh,
                "low": bl,
                "close": bc,
                "volume": per_v,
            }
        )
    return rows


def _build_1h_breakout_df(
    end_bucket_ts: int,
    n_4h: int = 210,
    breakout_close: float = 105.0,
    breakout_high: float = 106.0,
    breakout_low: float = 100.0,
    extra_4h_bars: Optional[List[Tuple[float, float, float, float]]] = None,
) -> pd.DataFrame:
    start_ts = end_bucket_ts - (n_4h - 1) * SWING_4H_BAR_MS
    rows: List[Dict[str, float]] = []
    for i in range(n_4h - 1):
        ts = start_ts + i * SWING_4H_BAR_MS
        rows.extend(_make_1h_bucket(ts, 100.0, 101.0, 99.0, 100.0, 40.0))
    rows.extend(_make_1h_bucket(end_bucket_ts, 100.5, breakout_high, breakout_low, breakout_close, 80.0))
    if extra_4h_bars:
        for idx, (o, h, l, c) in enumerate(extra_4h_bars, start=1):
            rows.extend(_make_1h_bucket(end_bucket_ts + idx * SWING_4H_BAR_MS, o, h, l, c, 80.0))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1. F1: GOLDEN_POT 5m Clock Sync
# ---------------------------------------------------------------------------

def test_golden_pot_cache_ttl_standalone_vs_daemon(tmp_path, monkeypatch):
    standalone = GoldenPotAgent(db_path=str(tmp_path / "gp_standalone.db"))
    assert standalone.cache_ttl_seconds == 180

    # Prevent default GoldenPotAgent inside PaperTradingDaemon from touching live datasets/market_cache.db
    monkeypatch.setattr(GoldenPotAgent, "_init_database_table", lambda self: None)

    class _ClockTestLoader:
        pass

    engine = _make_engine(tmp_path, name="gp_ttl_daemon.db")
    daemon = rps.PaperTradingDaemon(
        engine=engine,
        loader=_ClockTestLoader(),
        tape_agent=SimpleNamespace(db_path=str(tmp_path / "micro.db")),
        require_strict_tape_majors=False,
        use_scalp_squeeze_ml15=False,
        enforce_gp_btc_macro=False,
    )
    assert isinstance(daemon.scanner, GoldenPotAgent)
    assert daemon.scanner.cache_ttl_seconds == 300
    assert daemon.stale_bar_max_age_ms == 120_000


def test_golden_pot_clock_sync_force_refresh_timing(tmp_path, monkeypatch):
    class _LiveLikeLoader:
        pass

    force_refresh_calls: List[bool] = []

    class _SpyScanner:
        async def scan_market(self, force_refresh: bool = False):
            force_refresh_calls.append(bool(force_refresh))
            return {"top_swings": [], "top_scalps": []}

    engine = _make_engine(tmp_path, name="gp_clock_sync.db")
    daemon = rps.PaperTradingDaemon(
        engine=engine,
        loader=_LiveLikeLoader(),
        golden_pot_agent=_SpyScanner(),
        tape_agent=SimpleNamespace(db_path=str(tmp_path / "micro.db")),
        require_strict_tape_majors=False,
        use_scalp_squeeze_ml15=False,
        enforce_gp_btc_macro=False,
    )
    assert daemon.stale_bar_max_age_ms == 120_000

    clock_ms = [BASE_5M_TS]
    monkeypatch.setattr(rps.time, "time", lambda: clock_ms[0] / 1000.0)

    # 1) Too early in bar (< 5_000 ms) -> force_refresh=False, bar NOT marked synced yet
    clock_ms[0] = BASE_5M_TS + 4_999
    asyncio.run(daemon.evaluate_golden_pot_opportunities())
    assert force_refresh_calls[-1] is False

    # 2) Inside sync window [5_000, 120_000] on same bar -> force_refresh=True
    clock_ms[0] = BASE_5M_TS + 5_000
    asyncio.run(daemon.evaluate_golden_pot_opportunities())
    assert force_refresh_calls[-1] is True

    # 3) Second call in the SAME 5m bar -> force_refresh=False
    clock_ms[0] = BASE_5M_TS + 45_000
    asyncio.run(daemon.evaluate_golden_pot_opportunities())
    assert force_refresh_calls[-1] is False

    # 4) Advance into NEXT 5m bar (+300_000 ms) inside [5s, 120s] -> force_refresh=True
    clock_ms[0] = BASE_5M_TS + GP_BAR_MS + 10_000
    asyncio.run(daemon.evaluate_golden_pot_opportunities())
    assert force_refresh_calls[-1] is True

    # 5) Fresh bar but past stale_bar_max_age_ms (> 120_000 ms) -> force_refresh=False
    clock_ms[0] = BASE_5M_TS + 2 * GP_BAR_MS + 120_001
    asyncio.run(daemon.evaluate_golden_pot_opportunities())
    assert force_refresh_calls[-1] is False

    # 6) Exact upper boundary (120_000 ms) on another fresh bar -> force_refresh=True
    clock_ms[0] = BASE_5M_TS + 3 * GP_BAR_MS + 120_000
    asyncio.run(daemon.evaluate_golden_pot_opportunities())
    assert force_refresh_calls[-1] is True

    assert force_refresh_calls == [False, True, False, True, False, True]


def test_golden_pot_clock_sync_disabled_for_fakeloader(tmp_path, monkeypatch):
    class FakeLoader:
        pass

    force_refresh_calls: List[bool] = []

    class _SpyScanner:
        async def scan_market(self, force_refresh: bool = False):
            force_refresh_calls.append(bool(force_refresh))
            return {"top_swings": [], "top_scalps": []}

    engine = _make_engine(tmp_path, name="gp_fakeloader.db")
    daemon = rps.PaperTradingDaemon(
        engine=engine,
        loader=FakeLoader(),
        golden_pot_agent=_SpyScanner(),
        tape_agent=SimpleNamespace(db_path=str(tmp_path / "micro.db")),
        require_strict_tape_majors=False,
        use_scalp_squeeze_ml15=False,
        enforce_gp_btc_macro=False,
    )
    assert daemon.stale_bar_max_age_ms == 0

    monkeypatch.setattr(rps.time, "time", lambda: (BASE_5M_TS + 15_000) / 1000.0)
    asyncio.run(daemon.evaluate_golden_pot_opportunities())
    assert force_refresh_calls == [False]


# ---------------------------------------------------------------------------
# 2. F3: SWING_4H CH1_LIVE_ATR & Live Closed-4h Parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("direction,side", [("BUY", "LONG"), ("SELL", "SHORT")])
def test_ratchet_swing_4h_closed_bar_contraction_and_expansion(tmp_path, direction, side):
    engine = _make_engine(tmp_path, name=f"ratchet_{side.lower()}.db")
    entry_atr = 4.0
    pos = engine.execute_swing_4h_signal(
        _make_signal(direction=direction, price=100.0, atr=entry_atr, ts=BASE_4H_TS),
        current_price=100.0,
        timestamp=BASE_4H_TS,
        leverage=2.0,
    )
    assert pos is not None
    assert pos.trailing_atr_mult == pytest.approx(3.5)

    # Bar 1: first closed 4h bar AFTER entry_timestamp (entry_timestamp = BASE_4H_TS + SWING_4H_BAR_MS)
    b1_close = pos.entry_timestamp + SWING_4H_BAR_MS
    if side == "LONG":
        bh1, bl1 = 112.0, 101.0
        frozen_sl = bh1 - 3.5 * entry_atr  # 98.0
        expected_sl = bh1 - 3.5 * 2.0      # 105.0 > 98.0
    else:
        bh1, bl1 = 99.0, 88.0
        frozen_sl = bl1 + 3.5 * entry_atr  # 102.0
        expected_sl = bl1 + 3.5 * 2.0      # 95.0 < 102.0

    moved = engine.ratchet_swing_4h_closed_bar(pos.position_id, bh1, bl1, live_atr_4h=2.0, bar_close_ts=b1_close)
    assert moved is True
    assert pos.trailing_stop_price == pytest.approx(expected_sl)
    assert pos.stop_loss == pytest.approx(expected_sl)
    if side == "LONG":
        assert pos.stop_loss > frozen_sl
    else:
        assert pos.stop_loss < frozen_sl

    # Bar 2: ATR expansion (live_atr_4h = 8.0 > entry_atr = 4.0) -> stop MUST NEVER loosen
    b2_close = pos.entry_timestamp + 2 * SWING_4H_BAR_MS
    if side == "LONG":
        bh2, bl2 = 113.0, 106.0  # 113 - 3.5*8 = 85.0 < 105.0
    else:
        bh2, bl2 = 94.0, 87.0    # 87 + 3.5*8 = 115.0 > 95.0

    moved2 = engine.ratchet_swing_4h_closed_bar(pos.position_id, bh2, bl2, live_atr_4h=8.0, bar_close_ts=b2_close)
    assert moved2 is False
    assert pos.stop_loss == pytest.approx(expected_sl)
    assert pos.trailing_stop_price == pytest.approx(expected_sl)


def test_ratchet_swing_4h_closed_bar_idempotency_and_guards(tmp_path):
    engine = _make_engine(tmp_path, name="ratchet_guards.db")
    swing_pos = engine.execute_swing_4h_signal(
        _make_signal(symbol="BTCUSDT", direction="BUY", price=100.0, atr=2.0, ts=BASE_4H_TS),
        current_price=100.0,
        timestamp=BASE_4H_TS,
        leverage=2.0,
    )
    assert swing_pos is not None

    # Unknown position_id
    assert engine.ratchet_swing_4h_closed_bar("nonexistent", 110.0, 100.0, 2.0, swing_pos.entry_timestamp + SWING_4H_BAR_MS) is False

    # Non-SWING_4H position (even with trailing_active=True)
    dir_pos = engine.execute_directional_signal(
        _make_signal(symbol="ETHUSDT", direction="BUY", price=100.0, atr=2.0, ts=BASE_4H_TS),
        current_price=100.0,
        timestamp=BASE_4H_TS,
        leverage=2.0,
    )
    assert dir_pos is not None
    dir_pos.trailing_active = True
    assert engine.ratchet_swing_4h_closed_bar(dir_pos.position_id, 110.0, 100.0, 2.0, swing_pos.entry_timestamp + SWING_4H_BAR_MS) is False

    # bar_close_ts <= entry_timestamp -> False, untouched
    sl_before = swing_pos.stop_loss
    assert engine.ratchet_swing_4h_closed_bar(swing_pos.position_id, 120.0, 101.0, 1.0, swing_pos.entry_timestamp) is False
    assert engine.ratchet_swing_4h_closed_bar(swing_pos.position_id, 120.0, 101.0, 1.0, swing_pos.entry_timestamp - 1000) is False
    assert swing_pos.stop_loss == pytest.approx(sl_before)

    # First call on closed 4h bucket -> True; second call on same bucket -> False & untouched
    b1_close = swing_pos.entry_timestamp + SWING_4H_BAR_MS
    assert engine.ratchet_swing_4h_closed_bar(swing_pos.position_id, 110.0, 101.0, 1.5, b1_close) is True
    sl_after_1 = swing_pos.stop_loss
    ts_after_1 = swing_pos.trailing_stop_price
    hi_after_1 = swing_pos.highest_price

    # Same timestamp & earlier timestamp inside same 4h bucket must both return False
    assert engine.ratchet_swing_4h_closed_bar(swing_pos.position_id, 130.0, 109.0, 1.0, b1_close) is False
    assert engine.ratchet_swing_4h_closed_bar(swing_pos.position_id, 130.0, 109.0, 1.0, b1_close - 60_000) is False
    assert swing_pos.stop_loss == pytest.approx(sl_after_1)
    assert swing_pos.trailing_stop_price == pytest.approx(ts_after_1)
    assert swing_pos.highest_price == pytest.approx(hi_after_1)

    # Closed SWING_4H position -> False
    engine.close_position(swing_pos.position_id, 108.0, b1_close + 1000, reason="MANUAL_CLOSE")
    assert engine.ratchet_swing_4h_closed_bar(swing_pos.position_id, 130.0, 109.0, 1.0, b1_close + SWING_4H_BAR_MS) is False


def test_update_realtime_price_swing_4h_no_intrabar_ratchet_but_stops_and_directional_ratchets(tmp_path):
    engine = _make_engine(tmp_path, name="rt_monitor.db")

    # 1) SWING_4H pre-trailing: favorable tick updates MTM/extremes, adverse tick closes with STOP_LOSS
    p_pre = engine.execute_swing_4h_signal(
        _make_signal(symbol="SOLUSDT", direction="BUY", price=100.0, atr=2.0, ts=BASE_4H_TS),
        current_price=100.0,
        timestamp=BASE_4H_TS,
        leverage=2.0,
    )
    assert p_pre is not None
    init_sl = p_pre.stop_loss  # ~95.02
    assert p_pre.trailing_stop_price == 0.0

    t_pre = p_pre.entry_timestamp
    trades = engine.update_realtime_price("SOLUSDT", price=115.0, timestamp=t_pre + 60_000, high=116.0, low=114.0)
    assert trades == []
    assert p_pre.current_price == pytest.approx(115.0)
    assert p_pre.highest_price == pytest.approx(116.0)
    assert p_pre.unrealized_pnl == pytest.approx((115.0 - p_pre.entry_price) * p_pre.quantity)
    assert p_pre.stop_loss == pytest.approx(init_sl)
    assert p_pre.trailing_stop_price == 0.0

    closed_pre = engine.update_realtime_price("SOLUSDT", price=94.5, timestamp=t_pre + 120_000, high=96.0, low=94.0)
    assert len(closed_pre) == 1
    assert closed_pre[0].action == "STOP_LOSS"
    assert p_pre.status == "CLOSED"

    # 2) SWING_4H post-ratchet: favorable tick does NOT move stop intrabar; adverse tick triggers TRAILING_STOP
    p_post = engine.execute_swing_4h_signal(
        _make_signal(symbol="BTCUSDT", direction="BUY", price=100.0, atr=2.0, ts=BASE_4H_TS),
        current_price=100.0,
        timestamp=BASE_4H_TS,
        leverage=2.0,
    )
    assert p_post is not None
    b1_close = p_post.entry_timestamp + SWING_4H_BAR_MS
    assert engine.ratchet_swing_4h_closed_bar(p_post.position_id, 110.0, 101.0, 2.0, b1_close) is True
    ratcheted_sl = p_post.stop_loss  # 110 - 7 = 103.0
    assert ratcheted_sl == pytest.approx(103.0)

    trades_fav = engine.update_realtime_price("BTCUSDT", price=125.0, timestamp=b1_close + 60_000, high=126.0, low=124.0)
    assert trades_fav == []
    assert p_post.current_price == pytest.approx(125.0)
    assert p_post.highest_price == pytest.approx(126.0)
    assert p_post.unrealized_pnl == pytest.approx((125.0 - p_post.entry_price) * p_post.quantity)
    assert p_post.stop_loss == pytest.approx(ratcheted_sl)
    assert p_post.trailing_stop_price == pytest.approx(ratcheted_sl)

    closed_post = engine.update_realtime_price("BTCUSDT", price=102.5, timestamp=b1_close + 120_000, high=104.0, low=102.0)
    assert len(closed_post) == 1
    assert closed_post[0].action == "TRAILING_STOP"
    assert p_post.status == "CLOSED"

    # 3) Non-SWING_4H trailing (post-TP2 DIRECTIONAL) STILL ratchets in update_realtime_price
    p_dir = engine.execute_directional_signal(
        _make_signal(symbol="ETHUSDT", direction="BUY", price=100.0, atr=2.0, ts=BASE_4H_TS),
        current_price=100.0,
        timestamp=BASE_4H_TS,
        leverage=2.0,
        maker_entry=False,
    )
    assert p_dir is not None
    t_dir = p_dir.entry_timestamp
    # Hit TP1 (1.5*2 -> ~103.02) then TP2 (2.5*2 -> ~105.02)
    engine.update_realtime_price("ETHUSDT", price=p_dir.tp1_price + 0.1, timestamp=t_dir + 10_000)
    assert p_dir.tp1_hit is True
    engine.update_realtime_price("ETHUSDT", price=p_dir.tp2_price + 0.1, timestamp=t_dir + 20_000)
    assert p_dir.tp2_hit is True
    assert p_dir.trailing_active is True
    sl_at_tp2 = p_dir.stop_loss

    engine.update_realtime_price("ETHUSDT", price=115.0, timestamp=t_dir + 30_000, high=115.0, low=114.0)
    assert p_dir.trailing_stop_price > sl_at_tp2
    assert p_dir.stop_loss == pytest.approx(115.0 - p_dir.trailing_atr_mult * p_dir.entry_atr)


def test_daemon_evaluate_swing_4h_closed_bar_ratchets_without_channel_exit(tmp_path):
    class FakeLoader:
        def __init__(self, data_by_sym: Dict[str, pd.DataFrame]):
            self.data_by_sym = data_by_sym

        async def get_candles(self, symbol: str, timeframe: str, limit: int = 1000, exchange: str = "binance"):
            return self.data_by_sym.get(symbol, pd.DataFrame()).copy()

    now_bucket = (int(rps.time.time() * 1000) // SWING_4H_BAR_MS) * SWING_4H_BAR_MS
    b0 = now_bucket - 8 * SWING_4H_BAR_MS
    df_entry = _build_1h_breakout_df(end_bucket_ts=b0, n_4h=210, breakout_close=105.0, breakout_high=106.0)

    loader = FakeLoader({"BTCUSDT": df_entry})
    engine = _make_engine(tmp_path, name="daemon_ch1.db")
    daemon = rps.PaperTradingDaemon(
        engine=engine,
        loader=loader,
        tape_agent=SimpleNamespace(db_path=str(tmp_path / "micro.db")),
    )
    daemon.core_symbols = ["BTCUSDT"]

    asyncio.run(daemon.evaluate_swing_4h_opportunities())
    assert len(engine.positions) == 1
    pos = next(iter(engine.positions.values()))
    sl_initial = pos.stop_loss
    assert pos.trailing_stop_price == 0.0

    # Append a new closed 4h bar b1 moving strongly up (no CHANNEL_EXIT_10)
    df_b1 = _build_1h_breakout_df(
        end_bucket_ts=b0,
        n_4h=210,
        breakout_close=105.0,
        breakout_high=106.0,
        extra_4h_bars=[(105.0, 118.0, 104.5, 117.0)],
    )
    loader.data_by_sym["BTCUSDT"] = df_b1

    # Compute expected live atr_14 from the same shared indicator function
    df_4h_expected = compute_swing_4h_indicators(
        pd.DataFrame(
            [
                {"timestamp": ts, "open": g["open"].iloc[0], "high": g["high"].max(), "low": g["low"].min(), "close": g["close"].iloc[-1], "volume": g["volume"].sum()}
                for ts, g in df_b1.assign(b=(df_b1["timestamp"] // SWING_4H_BAR_MS) * SWING_4H_BAR_MS).groupby("b", sort=True)
            ]
        )
    )
    b1_row = df_4h_expected.iloc[-1]
    expected_stop = 118.0 - 3.5 * float(b1_row["atr_14"])

    asyncio.run(daemon.evaluate_swing_4h_opportunities())

    assert pos.status == "OPEN"
    assert pos.stop_loss > sl_initial
    assert pos.stop_loss == pytest.approx(expected_stop)
    assert pos.trailing_stop_price == pytest.approx(expected_stop)

    # Re-running on the same closed bar must be idempotent
    asyncio.run(daemon.evaluate_swing_4h_opportunities())
    assert pos.stop_loss == pytest.approx(expected_stop)


def test_swing_4h_restore_state_ch1_contraction_and_legacy_fallback(tmp_path):
    # Part A: CH1 contraction roundtrip preserves stop & restores trail_ref_extreme from highest/lowest
    for direction, side, bh, bl, live_atr, next_bh, next_bl in [
        ("BUY", "LONG", 112.0, 101.0, 1.0, 113.0, 109.0),
        ("SELL", "SHORT", 99.0, 88.0, 1.0, 91.0, 87.0),
    ]:
        db_path = tmp_path / f"ch1_restore_{side.lower()}.db"
        eng = PaperTradingEngine(initial_capital=10_000.0, db_path=str(db_path), restore=False)
        entry_atr = 4.0
        pos = eng.execute_swing_4h_signal(
            _make_signal(direction=direction, price=100.0, atr=entry_atr, ts=BASE_4H_TS),
            current_price=100.0,
            timestamp=BASE_4H_TS,
            leverage=2.0,
        )
        assert pos is not None
        b1_close = pos.entry_timestamp + SWING_4H_BAR_MS
        assert eng.ratchet_swing_4h_closed_bar(pos.position_id, bh, bl, live_atr, b1_close) is True

        expected_stop = (bh - 3.5 * live_atr) if side == "LONG" else (bl + 3.5 * live_atr)
        expected_extreme = bh if side == "LONG" else bl
        assert pos.stop_loss == pytest.approx(expected_stop)

        reloaded = PaperTradingEngine(initial_capital=10_000.0, db_path=str(db_path), restore=True)
        r = reloaded.positions[pos.position_id]
        assert r.stop_loss == pytest.approx(expected_stop)
        assert r.trailing_stop_price == pytest.approx(expected_stop)
        assert r.trail_ref_extreme == pytest.approx(expected_extreme)

        # Next bar ratchet must advance from persisted extreme, NOT entry_atr-inverted stop
        b2_close = pos.entry_timestamp + 2 * SWING_4H_BAR_MS
        assert reloaded.ratchet_swing_4h_closed_bar(r.position_id, next_bh, next_bl, live_atr, b2_close) is True
        expected_next_stop = (next_bh - 3.5 * live_atr) if side == "LONG" else (next_bl + 3.5 * live_atr)
        assert r.stop_loss == pytest.approx(expected_next_stop)

    # Part B: Legacy DB rows (highest_price=0.0, lowest_price=0.0) fallback to trailing_stop_price +/- d_trail
    for direction, side, sgn, bh, bl in [
        ("BUY", "LONG", 1.0, 114.0, 101.0),
        ("SELL", "SHORT", -1.0, 99.0, 86.0),
    ]:
        db_leg = tmp_path / f"legacy_{side.lower()}.db"
        eng_leg = PaperTradingEngine(initial_capital=10_000.0, db_path=str(db_leg), restore=False)
        pos_leg = eng_leg.execute_swing_4h_signal(
            _make_signal(direction=direction, price=100.0, atr=2.0, ts=BASE_4H_TS),
            current_price=100.0,
            timestamp=BASE_4H_TS,
            leverage=2.0,
        )
        assert pos_leg is not None
        assert eng_leg.ratchet_swing_4h_closed_bar(
            pos_leg.position_id, bh, bl, 2.0, pos_leg.entry_timestamp + SWING_4H_BAR_MS
        ) is True
        with sqlite3.connect(str(db_leg)) as con:
            con.execute(
                "UPDATE paper_positions SET highest_price = 0.0, lowest_price = 0.0, "
                "trail_ref_extreme = 0.0, trail_bar_bucket = -1 WHERE position_id = ?",
                (pos_leg.position_id,),
            )
            con.commit()

        reloaded_leg = PaperTradingEngine(initial_capital=10_000.0, db_path=str(db_leg), restore=True)
        rl = reloaded_leg.positions[pos_leg.position_id]
        d_trail = 3.5 * rl.entry_atr
        assert rl.trail_ref_extreme == pytest.approx(rl.trailing_stop_price + sgn * d_trail)


def test_eval_swing_4h_reference_dynamic_atr_trail_vs_frozen():
    rows: List[Dict[str, float]] = []
    n_warmup = 210
    # 1) High-volatility warmup (atr_14 ~ 6.0, sma_200 ~ 100.0)
    for i in range(n_warmup):
        ts = BASE_4H_TS + i * SWING_4H_BAR_MS
        rows.append(
            {
                "timestamp": ts,
                "open": 100.0,
                "high": 103.0,
                "low": 97.0,
                "close": 100.0,
                "volume": 100.0,
            }
        )
    # 2) Breakout bar at index 210: close 105 > h40 (103), dist_sma200 = +5% <= 20%
    idx_bo = n_warmup
    rows.append(
        {
            "timestamp": BASE_4H_TS + idx_bo * SWING_4H_BAR_MS,
            "open": 100.5,
            "high": 106.0,
            "low": 100.0,
            "close": 105.0,
            "volume": 200.0,
        }
    )
    # 3) Entry at idx 211 (open=105.0) + strong climb to 120.0, then low-volatility consolidation so ATR contracts
    px = 105.0
    for k in range(1, 11):
        ts = BASE_4H_TS + (idx_bo + k) * SWING_4H_BAR_MS
        nxt = px + 1.5
        rows.append(
            {
                "timestamp": ts,
                "open": px,
                "high": nxt + 0.05,
                "low": px - 0.05,
                "close": nxt,
                "volume": 150.0,
            }
        )
        px = nxt
    # Bar idx_bo+11 sets l10 support floor at 115.5 while closing at 120.0
    rows.append(
        {
            "timestamp": BASE_4H_TS + (idx_bo + 11) * SWING_4H_BAR_MS,
            "open": 120.0,
            "high": 120.05,
            "low": 115.5,
            "close": 120.0,
            "volume": 150.0,
        }
    )
    # 9 tight flat bars so atr_14 contracts sharply (~1.2 -> CH1 trail ~115.8 < 120.05 - 3.5*atr)
    for k in range(12, 21):
        ts = BASE_4H_TS + (idx_bo + k) * SWING_4H_BAR_MS
        rows.append(
            {
                "timestamp": ts,
                "open": 120.0,
                "high": 120.05,
                "low": 119.95,
                "close": 120.0,
                "volume": 150.0,
            }
        )
    # 4) Pullback bar: low=115.6 breaches dynamic stop (~116+) before Ch10 (l10=115.5) or frozen stop (~99)
    rows.append(
        {
            "timestamp": BASE_4H_TS + (idx_bo + 21) * SWING_4H_BAR_MS,
            "open": 119.5,
            "high": 119.6,
            "low": 115.6,
            "close": 116.0,
            "volume": 150.0,
        }
    )
    # 5) Deeper selloff afterwards so frozen-ATR trade exits much lower
    for m in range(1, 6):
        ts = BASE_4H_TS + (idx_bo + 21 + m) * SWING_4H_BAR_MS
        c_px = 110.0 - m * 4.5
        rows.append(
            {
                "timestamp": ts,
                "open": c_px + 2.0,
                "high": c_px + 2.5,
                "low": c_px - 1.0,
                "close": c_px,
                "volume": 150.0,
            }
        )

    df_btc = compute_swing_4h_indicators(pd.DataFrame(rows))
    candles_4h = {
        "BTCUSDT": df_btc,
        "ETHUSDT": pd.DataFrame(),
        "SOLUSDT": pd.DataFrame(),
    }
    empty_f = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64))
    funding_map = {"BTCUSDT": empty_f, "ETHUSDT": empty_f, "SOLUSDT": empty_f}

    res_dyn = eval_ref.simulate_portfolio(candles_4h, funding_map, dynamic_atr_trail=True)
    res_frozen = eval_ref.simulate_portfolio(candles_4h, funding_map, dynamic_atr_trail=False)

    assert res_dyn["trades_count"] >= 1
    assert res_frozen["trades_count"] >= 1
    # Contracted dynamic ATR stops out earlier near the peak, locking in strictly higher net PnL
    assert res_dyn["net_pnl_usd"] > res_frozen["net_pnl_usd"]


def test_swing_4h_restart_mid_forming_bar_no_leakage(tmp_path):
    """P1 regression: forming-bar live ticks must NOT leak into trail_ref_extreme or re-run b_k after restart."""
    db_path = tmp_path / "mid_bar_restart.db"
    eng = PaperTradingEngine(initial_capital=10_000.0, db_path=str(db_path), restore=False)
    pos = eng.execute_swing_4h_signal(
        _make_signal(direction="BUY", price=100.0, atr=4.0, ts=BASE_4H_TS),
        current_price=100.0,
        timestamp=BASE_4H_TS,
        leverage=2.0,
    )
    assert pos is not None

    # Closed bar b1 with contracted ATR=1.0 -> SL = 112.0 - 3.5*1.0 = 108.5
    b1_close = pos.entry_timestamp + SWING_4H_BAR_MS
    assert eng.ratchet_swing_4h_closed_bar(pos.position_id, 112.0, 101.0, 1.0, b1_close) is True
    assert pos.stop_loss == pytest.approx(108.5)
    assert pos.trail_ref_extreme == pytest.approx(112.0)

    # Forming bar b2 live 1s ticks spike to 120.0 (updates & persists highest_price=120.0, NOT SL)
    eng.update_realtime_price("BTCUSDT", 120.0, b1_close + 30_000, high=120.0, low=118.0)
    eng._save_position(pos)
    assert pos.highest_price == pytest.approx(120.0)
    assert pos.stop_loss == pytest.approx(108.5)

    # Restart mid-b2: trail_ref_extreme must stay 112.0 (closed b1) and trail_bar_bucket persisted
    reloaded = PaperTradingEngine(initial_capital=10_000.0, db_path=str(db_path), restore=True)
    r = reloaded.positions[pos.position_id]
    assert r.highest_price == pytest.approx(120.0)
    assert r.trail_ref_extreme == pytest.approx(112.0)
    assert r.trail_bar_bucket == pos.trail_bar_bucket
    assert r.stop_loss == pytest.approx(108.5)

    # Re-evaluating b1 after restart must be a no-op (no b2 forming-extreme + b1 ATR=1.0 collision!)
    assert reloaded.ratchet_swing_4h_closed_bar(r.position_id, 112.0, 101.0, 1.0, b1_close) is False
    assert r.stop_loss == pytest.approx(108.5)

    # When b2 actually closes with expanded ATR=4.0: 120.0 - 3.5*4.0 = 106.0 < 108.5 -> SL stays 108.5
    b2_close = pos.entry_timestamp + 2 * SWING_4H_BAR_MS
    assert reloaded.ratchet_swing_4h_closed_bar(r.position_id, 120.0, 110.0, 4.0, b2_close) is False
    assert r.stop_loss == pytest.approx(108.5)
    assert r.trail_ref_extreme == pytest.approx(120.0)


def test_daemon_update_active_positions_5m_does_not_ratchet_swing_4h(tmp_path):
    """P1 regression: 5m catch-up across 4h boundary must NOT ratchet SWING_4H using frozen entry_atr."""
    now_ms = int(rps.time.time() * 1000)
    now_bucket = (now_ms // SWING_4H_BAR_MS) * SWING_4H_BAR_MS
    b0 = now_bucket - 2 * SWING_4H_BAR_MS
    b1 = now_bucket - SWING_4H_BAR_MS

    df_entry = _build_1h_breakout_df(end_bucket_ts=b0, n_4h=210, breakout_close=105.0, breakout_high=106.0)
    # Closed 5m bars crossing b1 -> now_bucket with a 118.0 high (well before now_ms? only if now_ms >= now_bucket + 600_000)
    base_5m = b1 - 4 * GP_BAR_MS
    bars_5m = []
    for i in range(8):
        ts = base_5m + i * GP_BAR_MS
        if ts + GP_BAR_MS <= now_ms - 5_000:
            hi = 118.0 if ts >= b1 - GP_BAR_MS else 106.0
            bars_5m.append({"timestamp": ts, "open": 105.0, "high": hi, "low": 104.5, "close": hi - 0.5, "volume": 50.0})
    # Ensure at least one bar before now_bucket and one at/after now_bucket even if near 4h open
    if len([x for x in bars_5m if x["timestamp"] >= now_bucket]) == 0:
        b0 = now_bucket - 3 * SWING_4H_BAR_MS
        b1 = now_bucket - 2 * SWING_4H_BAR_MS
        b2 = now_bucket - SWING_4H_BAR_MS
        df_entry = _build_1h_breakout_df(end_bucket_ts=b0, n_4h=210, breakout_close=105.0, breakout_high=106.0)
        bars_5m = [
            {
                "timestamp": b1 + (i - 4) * GP_BAR_MS,
                "open": 105.0,
                "high": 118.0,
                "low": 104.5,
                "close": 117.5,
                "volume": 50.0,
            }
            for i in range(8)
        ]
        target_close_bucket = b1
    else:
        target_close_bucket = b1

    class FakeLoader:
        def __init__(self, d1, d5):
            self.d1 = d1
            self.d5 = d5

        async def get_candles(self, symbol: str, timeframe: str, limit: int = 1000, exchange: str = "binance"):
            if symbol != "BTCUSDT":
                return pd.DataFrame()
            if timeframe == "5m":
                return self.d5.copy()
            return self.d1.copy()

    loader = FakeLoader(df_entry, pd.DataFrame(bars_5m))
    engine = _make_engine(tmp_path, name="p1_5m_no_ratchet.db")
    daemon = rps.PaperTradingDaemon(
        engine=engine,
        loader=loader,
        tape_agent=SimpleNamespace(db_path=str(tmp_path / "micro.db")),
    )
    daemon.core_symbols = ["BTCUSDT"]

    asyncio.run(daemon.evaluate_swing_4h_opportunities())
    pos = next(iter(engine.positions.values()))
    sl_initial = pos.stop_loss

    asyncio.run(daemon.update_active_positions())
    assert pos.stop_loss == pytest.approx(sl_initial)
    assert pos.trailing_stop_price == 0.0
    assert pos.trail_bar_ts == 0.0

    # Now advance 1h loader so target_close_bucket closes with CH1 live atr_14
    loader.d1 = _build_1h_breakout_df(
        end_bucket_ts=b0,
        n_4h=210,
        breakout_close=105.0,
        breakout_high=106.0,
        extra_4h_bars=[(105.0, 118.0, 104.5, 117.0)],
    )
    asyncio.run(daemon.evaluate_swing_4h_opportunities())
    assert pos.stop_loss > sl_initial
    assert pos.trailing_stop_price == pytest.approx(pos.stop_loss)
    assert pos.trail_bar_bucket == target_close_bucket // SWING_4H_BAR_MS


def test_ratchet_swing_4h_closed_bar_rejects_invalid_bar_extremes(tmp_path):
    """P2 regression: non-finite or non-positive bar_high/bar_low must be rejected cleanly."""
    eng = _make_engine(tmp_path, name="invalid_hl.db")
    pos = eng.execute_swing_4h_signal(
        _make_signal(direction="SELL", price=100.0, atr=2.0, ts=BASE_4H_TS),
        current_price=100.0,
        timestamp=BASE_4H_TS,
        leverage=2.0,
    )
    assert pos is not None
    sl0 = pos.stop_loss
    ref0 = pos.trail_ref_extreme
    close_ts = pos.entry_timestamp + SWING_4H_BAR_MS

    for bh, bl in [(0.0, 90.0), (105.0, 0.0), (105.0, -5.0), (float("nan"), 90.0), (105.0, float("inf"))]:
        assert eng.ratchet_swing_4h_closed_bar(pos.position_id, bh, bl, 1.5, close_ts) is False
        assert pos.stop_loss == pytest.approx(sl0)
        assert pos.trail_ref_extreme == pytest.approx(ref0)
        assert pos.trail_bar_bucket == -1
