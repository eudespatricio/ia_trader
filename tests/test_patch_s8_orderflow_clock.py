"""tests/test_patch_s8_orderflow_clock.py
Independent Behavioral Test Suite for Patch S8: Strategy-Aligned OrderFlow Clock & Funding Isolation.

Verifies against isolated SQLite temp DBs and real classes:
1. LiveContextEnricher.enrich: zero-lookahead tick_agg filtering, window minimums, timeframe routing,
   funding isolation flags, and causal binance_series fallback.
2. OrderFlowAgent.evaluate: clock-aligned taker key selection, no 1h->5m silent fallback,
   30d funding isolation (advisory only, never shadows Priority 4/5), backward compatibility,
   and ConsensusJudge end-to-end unblocking.
3. PaperTradingDaemon._build_committee_context propagation and edge cases.
"""

from __future__ import annotations

import os
import sqlite3
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.base_agent import AgentSignal
from agents.orderflow_agent import OrderFlowAgent
from agents.tape_reading_agent import TapeReadingAgent
from consensus_judge import ConsensusJudge
from data.live_context_enricher import LiveContextEnricher
import scripts.run_paper_simulation as rps
from smart_trade import PaperTradingEngine


# ============================================================================
# Shared Helpers & Temp DB Builders
# ============================================================================

BASE_TS_MS = 1_760_000_000_000  # aligned to minute boundary (multiple of 60_000)


def _init_temp_dbs(tmp_path) -> Tuple[str, str]:
    cache_db = str(tmp_path / "cache.db")
    micro_db = str(tmp_path / "micro.db")
    with sqlite3.connect(cache_db) as con:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS macro_daily_history (
                series_name TEXT,
                date_str TEXT,
                timestamp_ms INTEGER,
                value REAL,
                extra_info TEXT,
                PRIMARY KEY (series_name, date_str)
            );
            CREATE TABLE IF NOT EXISTS macro_events_calendar (
                event_name TEXT,
                date_str TEXT,
                timestamp_ms INTEGER,
                PRIMARY KEY (event_name, date_str)
            );
            CREATE TABLE IF NOT EXISTS funding_rates (
                exchange TEXT NOT NULL DEFAULT 'binance',
                symbol TEXT NOT NULL,
                timestamp INTEGER NOT NULL,
                funding_rate REAL NOT NULL,
                mark_price REAL,
                PRIMARY KEY (exchange, symbol, timestamp)
            );
            """
        )
    with sqlite3.connect(micro_db) as con:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS book_features (
                ts_ms INTEGER,
                symbol TEXT,
                mid REAL,
                spread_bps REAL,
                microprice_dev_bps REAL,
                bid_sz1 REAL,
                ask_sz1 REAL,
                bid_n2 REAL,
                ask_n2 REAL,
                bid_n5 REAL,
                ask_n5 REAL,
                bid_n10 REAL,
                ask_n10 REAL,
                PRIMARY KEY (ts_ms, symbol)
            );
            CREATE TABLE IF NOT EXISTS tick_agg (
                minute_ms INTEGER,
                symbol TEXT,
                buy_qty REAL,
                sell_qty REAL,
                buy_notional REAL,
                sell_notional REAL,
                n_trades INTEGER,
                vwap REAL,
                saturated INTEGER,
                PRIMARY KEY (minute_ms, symbol)
            );
            CREATE TABLE IF NOT EXISTS derivs (
                ts_ms INTEGER,
                symbol TEXT,
                funding_rate REAL,
                open_interest REAL,
                mark_price REAL,
                index_price REAL,
                last_price REAL,
                quote_volume_24h REAL,
                PRIMARY KEY (ts_ms, symbol)
            );
            CREATE TABLE IF NOT EXISTS binance_series (
                ts_ms INTEGER,
                symbol TEXT,
                kind TEXT,
                v1 REAL,
                v2 REAL,
                v3 REAL,
                PRIMARY KEY (ts_ms, symbol, kind)
            );
            """
        )
    return cache_db, micro_db


def _insert_tick_minutes(
    micro_db: str,
    symbol: str,
    end_closed_ts_ms: int,
    n_minutes: int,
    buy_notional: float,
    sell_notional: float,
    saturated: int = 0,
    start_offset_minutes: int = 0,
) -> None:
    """Inserts `n_minutes` 1m tick_agg bars ending at `end_closed_ts_ms` (where last bar closes at end_closed_ts_ms)."""
    rows = []
    for i in range(n_minutes):
        minute_ms = end_closed_ts_ms - (start_offset_minutes + i + 1) * 60_000
        rows.append((minute_ms, symbol, 1.0, 1.0, buy_notional, sell_notional, 10, 100.0, saturated))
    with sqlite3.connect(micro_db) as con:
        con.executemany(
            "INSERT OR REPLACE INTO tick_agg VALUES (?,?,?,?,?,?,?,?,?)",
            rows,
        )


def _insert_book(micro_db: str, symbol: str, ts_ms: int, bid_n10: float = 70.0, ask_n10: float = 30.0) -> None:
    with sqlite3.connect(micro_db) as con:
        con.execute(
            "INSERT OR REPLACE INTO book_features VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (ts_ms, symbol, 100.0, 2.0, 0.5, 10.0, 10.0, 20.0, 10.0, 40.0, 20.0, bid_n10, ask_n10),
        )


def _insert_extreme_negative_funding(cache_db: str, symbol: str, ts_ms: int) -> None:
    rows = [("binance", symbol, ts_ms - 3_600_000, -0.0020, 100.0)]
    for i in range(15):
        t = ts_ms - 3_600_000 - (i + 1) * 8 * 3_600_000
        rows.append(("binance", symbol, t, 0.0001 + (i % 3 - 1) * 1e-5, 100.0))
    with sqlite3.connect(cache_db) as con:
        con.executemany("INSERT OR REPLACE INTO funding_rates VALUES (?,?,?,?,?)", rows)


def _candle_ctx(**overrides: Any) -> Dict[str, Any]:
    ctx: Dict[str, Any] = {
        "open": 100.0,
        "high": 102.0,
        "low": 98.0,
        "close": 100.0,  # close_position = 0.0 (neutral)
        "volume": 100.0,
        "volume_sma": 100.0,  # vol_ratio = 1.0
        "funding_rate": 0.0,
    }
    ctx.update(overrides)
    return ctx


def _sig(name: str, direction: str, confidence: float = 0.80, weight: float = 1.0) -> AgentSignal:
    return AgentSignal(
        agent_name=name,
        direction=direction,
        confidence=confidence,
        weight=weight,
        rationale=f"{name} {direction}",
    )


class _StubLoader:
    """Non-FakeLoader stub so PaperTradingDaemon enables live context enrichment."""

    def __init__(self, frames: Optional[Dict[Tuple[str, str], pd.DataFrame]] = None):
        self.frames = frames or {}


# ============================================================================
# 1. LiveContextEnricher: Zero Lookahead, Window Mins, Routing & Fallback
# ============================================================================


class TestLiveContextEnricherOrderFlowClock:
    def test_zero_lookahead_excludes_unclosed_minutes_and_saturated_rows(self, tmp_path):
        cache_db, micro_db = _init_temp_dbs(tmp_path)
        ts_ms = BASE_TS_MS

        # 4 closed bullish minutes inside 5m window (buy=800, sell=200 => imb=+0.60),
        # starting at offset 1 so ts_ms - 60_000 is free for the saturated row test.
        _insert_tick_minutes(
            micro_db, "BTCUSDT", ts_ms, 4, buy_notional=800.0, sell_notional=200.0, start_offset_minutes=1
        )
        # 1 unclosed minute whose close is ts_ms + 30_000 > ts_ms (massive sell that would flip sign)
        with sqlite3.connect(micro_db) as con:
            con.execute(
                "INSERT INTO tick_agg VALUES (?,?,?,?,?,?,?,?,?)",
                (ts_ms - 30_000, "BTCUSDT", 1.0, 1.0, 10.0, 500_000.0, 50, 100.0, 0),
            )
            # 1 future minute starting at ts_ms
            con.execute(
                "INSERT INTO tick_agg VALUES (?,?,?,?,?,?,?,?,?)",
                (ts_ms, "BTCUSDT", 1.0, 1.0, 10.0, 500_000.0, 50, 100.0, 0),
            )
            # 1 saturated closed minute inside window (must be excluded)
            con.execute(
                "INSERT INTO tick_agg VALUES (?,?,?,?,?,?,?,?,?)",
                (ts_ms - 60_000, "BTCUSDT", 1.0, 1.0, 10.0, 900_000.0, 50, 100.0, 1),
            )

        ctx = LiveContextEnricher(cache_db, micro_db).enrich("BTCUSDT", {}, None, ts_ms, timeframe="5m")
        # 4 clean closed rows remain: (4*800 - 4*200) / (4*1000) = +0.60
        assert ctx["micro_taker_imb_5m"] == pytest.approx(0.60, abs=1e-9)

    def test_saturated_rows_below_min_minutes_yields_none(self, tmp_path):
        cache_db, micro_db = _init_temp_dbs(tmp_path)
        ts_ms = BASE_TS_MS
        # 2 clean + 2 saturated => only 2 clean < 3 minimum for 5m
        _insert_tick_minutes(micro_db, "BTCUSDT", ts_ms, 2, buy_notional=800.0, sell_notional=200.0, saturated=0)
        _insert_tick_minutes(
            micro_db, "BTCUSDT", ts_ms, 2, buy_notional=800.0, sell_notional=200.0, saturated=1, start_offset_minutes=2
        )
        ctx = LiveContextEnricher(cache_db, micro_db).enrich("BTCUSDT", {}, None, ts_ms, timeframe="5m")
        assert "micro_taker_imb_5m" not in ctx

    def test_stale_tail_boundary_180s(self, tmp_path):
        cache_db, micro_db = _init_temp_dbs(tmp_path)
        ts_ms = BASE_TS_MS

        # Exact 180_000ms tail age: max_min closes at ts_ms - 180_000 => allowed for 15m (10 mins)
        _insert_tick_minutes(
            micro_db, "BTCUSDT", ts_ms - 180_000, 10, buy_notional=750.0, sell_notional=250.0
        )
        ctx_ok = LiveContextEnricher(cache_db, micro_db).enrich("BTCUSDT", {}, None, ts_ms, timeframe="15m")
        assert ctx_ok["micro_taker_imb_15m"] == pytest.approx(0.50, abs=1e-9)

        # Shift 1ms older => tail age = 180_001ms > 180_000 => stale rejected
        stale_dir = tmp_path / "stale"
        stale_dir.mkdir(parents=True, exist_ok=True)
        cache_db2, micro_db2 = _init_temp_dbs(stale_dir)
        _insert_tick_minutes(
            micro_db2, "BTCUSDT", ts_ms - 180_001, 10, buy_notional=750.0, sell_notional=250.0
        )
        ctx_stale = LiveContextEnricher(cache_db2, micro_db2).enrich("BTCUSDT", {}, None, ts_ms, timeframe="15m")
        assert "micro_taker_imb_15m" not in ctx_stale
        assert "micro_taker_imb_5m" not in ctx_stale

    @pytest.mark.parametrize(
        "tf,n_mins,key,should_exist",
        [
            ("5m", 2, "micro_taker_imb_5m", False),
            ("5m", 3, "micro_taker_imb_5m", True),
            ("15m", 5, "micro_taker_imb_15m", False),
            ("15m", 6, "micro_taker_imb_15m", True),
            ("1h", 19, "micro_taker_imb_60m", False),
            ("1h", 20, "micro_taker_imb_60m", True),
            ("4h", 19, "micro_taker_imb_60m", False),
            ("4h", 20, "micro_taker_imb_60m", True),
        ],
    )
    def test_window_minimum_minutes(self, tmp_path, tf: str, n_mins: int, key: str, should_exist: bool):
        cache_db, micro_db = _init_temp_dbs(tmp_path)
        ts_ms = BASE_TS_MS
        _insert_tick_minutes(micro_db, "ETHUSDT", ts_ms, n_mins, buy_notional=700.0, sell_notional=300.0)
        ctx = LiveContextEnricher(cache_db, micro_db).enrich("ETHUSDT", {}, None, ts_ms, timeframe=tf)
        if should_exist:
            assert ctx[key] == pytest.approx(0.40, abs=1e-9)
        else:
            assert key not in ctx

    def test_timeframe_routing_and_funding_isolation_flags(self, tmp_path):
        cache_db, micro_db = _init_temp_dbs(tmp_path)
        ts_ms = BASE_TS_MS
        # 60 closed mins: last 5 mins bullish (+0.6), earlier 55 mins bearish (-0.6)
        _insert_tick_minutes(micro_db, "BTCUSDT", ts_ms, 5, buy_notional=800.0, sell_notional=200.0)
        _insert_tick_minutes(
            micro_db, "BTCUSDT", ts_ms, 55, buy_notional=200.0, sell_notional=800.0, start_offset_minutes=5
        )
        enricher = LiveContextEnricher(cache_db, micro_db)

        ctx_none = enricher.enrich("BTCUSDT", {}, None, ts_ms, timeframe=None)
        assert ctx_none["micro_taker_imb_5m"] == pytest.approx(0.60, abs=1e-9)
        assert "micro_taker_imb_15m" not in ctx_none
        assert "micro_taker_imb_60m" not in ctx_none
        assert "isolate_funding_30d" not in ctx_none
        assert "orderflow_timeframe" not in ctx_none

        ctx_5m = enricher.enrich("BTCUSDT", {}, None, ts_ms, timeframe="5m")
        assert ctx_5m["micro_taker_imb_5m"] == pytest.approx(0.60, abs=1e-9)
        assert "micro_taker_imb_15m" not in ctx_5m
        assert "micro_taker_imb_60m" not in ctx_5m
        assert "isolate_funding_30d" not in ctx_5m
        assert ctx_5m["orderflow_timeframe"] == "5m"

        ctx_15m = enricher.enrich("BTCUSDT", {}, None, ts_ms, timeframe="15m")
        assert ctx_15m["micro_taker_imb_5m"] == pytest.approx(0.60, abs=1e-9)
        # 15m = 5*(+0.6) + 10*(-0.6) => (5*800+10*200 - (5*200+10*800))/15000 = -3000/15000 = -0.20
        assert ctx_15m["micro_taker_imb_15m"] == pytest.approx(-0.20, abs=1e-9)
        assert "micro_taker_imb_60m" not in ctx_15m
        assert ctx_15m["isolate_funding_30d"] is True
        assert ctx_15m["orderflow_timeframe"] == "15m"

        for tf in ("1h", "4h"):
            ctx_h = enricher.enrich("BTCUSDT", {}, None, ts_ms, timeframe=tf)
            assert ctx_h["micro_taker_imb_5m"] == pytest.approx(0.60, abs=1e-9)
            # 60m = 5*(+0.6) + 55*(-0.6) => -0.50
            assert ctx_h["micro_taker_imb_60m"] == pytest.approx(-0.50, abs=1e-9)
            assert "micro_taker_imb_15m" not in ctx_h
            assert ctx_h["isolate_funding_30d"] is True
            assert ctx_h["orderflow_timeframe"] == tf

    def test_binance_series_causal_fallback_5m_15m_60m_and_staleness(self, tmp_path):
        cache_db, micro_db = _init_temp_dbs(tmp_path)
        ts_ms = BASE_TS_MS
        # Insert 5m-spaced binance_series rows (period_ms = 300_000):
        # Closed bars: ts_ms - 300k (latest closed, bullish), ts_ms - 600k, ts_ms - 900k (both bearish),
        # and ts_ms - 3_900k (outside 60m window since +300k = ts_ms - 3_600k == win_start_ms, not > win_start_ms).
        # Unclosed bar at ts_ms - 120k (close = ts_ms + 180k > ts_ms) must be excluded!
        rows = [
            (ts_ms - 120_000, "BTCUSDT", "taker", 0.0, 1.0, 999_999.0),     # unclosed -> ignored
            (ts_ms - 300_000, "BTCUSDT", "taker", 0.0, 800.0, 200.0),       # closed, imb=+0.60
            (ts_ms - 600_000, "BTCUSDT", "taker", 0.0, 200.0, 800.0),       # closed, imb=-0.60
            (ts_ms - 900_000, "BTCUSDT", "taker", 0.0, 200.0, 800.0),       # closed, imb=-0.60
            (ts_ms - 1_200_000, "BTCUSDT", "taker", 0.0, 900.0, 100.0),     # in 60m, outside 15m
            (ts_ms - 3_900_000, "BTCUSDT", "taker", 0.0, 10_000.0, 0.0),    # outside 60m window
        ]
        # Note: deltas between consecutive DESC rows: 180k, 300k, 300k, 300k, 2.7M => median = 300_000ms
        with sqlite3.connect(micro_db) as con:
            con.executemany("INSERT INTO binance_series VALUES (?,?,?,?,?,?)", rows)

        enricher = LiveContextEnricher(cache_db, micro_db)
        ctx_15m = enricher.enrich("BTCUSDT", {}, None, ts_ms, timeframe="15m")
        # 5m uses single latest closed row: (800 - 200) / 1000 = +0.60
        assert ctx_15m["micro_taker_imb_5m"] == pytest.approx(0.60, abs=1e-9)
        # 15m sums closed rows with ts_ms + 300k > ts_ms - 900k => rows at -300k, -600k, -900k:
        # sum_buy = 800+200+200 = 1200, sum_sell = 200+800+800 = 1800 => -600/3000 = -0.20
        assert ctx_15m["micro_taker_imb_15m"] == pytest.approx(-0.20, abs=1e-9)

        ctx_1h = enricher.enrich("BTCUSDT", {}, None, ts_ms, timeframe="1h")
        # 60m sums -300k, -600k, -900k, -1200k => sum_buy=2100, sum_sell=1900 => +200/4000 = +0.05
        assert ctx_1h["micro_taker_imb_60m"] == pytest.approx(0.05, abs=1e-9)

        # Staleness > 720s rejected: remove the unclosed row so latest closed closes at ts_ms,
        # then query at ts_ms + 720_001ms (age = 720_001ms > 720_000ms).
        with sqlite3.connect(micro_db) as con:
            con.execute("DELETE FROM binance_series WHERE ts_ms=?", (ts_ms - 120_000,))
        ctx_stale = enricher.enrich("BTCUSDT", {}, None, ts_ms + 720_001, timeframe="1h")
        assert "micro_taker_imb_5m" not in ctx_stale
        assert "micro_taker_imb_60m" not in ctx_stale


# ============================================================================
# 2. OrderFlowAgent & ConsensusJudge Behavioral Contracts
# ============================================================================


class TestOrderFlowAgentClockAndFundingIsolation:
    def test_selects_clock_aligned_taker_key(self):
        agent = OrderFlowAgent()
        base = _candle_ctx(
            micro_book_imb_10=0.0,
            micro_taker_imb_5m=0.80,    # BUY if selected
            micro_taker_imb_15m=-0.70,  # SELL if selected
            micro_taker_imb_60m=-0.80,  # SELL if selected
        )

        for tf in ("1h", "4h"):
            sig = agent.evaluate({**base, "orderflow_timeframe": tf})
            assert sig.direction == "SELL"
            assert sig.metrics["micro_taker_key"] == "micro_taker_imb_60m"
            assert sig.metrics["micro_taker_imb_60m"] == pytest.approx(-0.80)

        sig_15m = agent.evaluate({**base, "orderflow_timeframe": "15m"})
        assert sig_15m.direction == "SELL"
        assert sig_15m.metrics["micro_taker_key"] == "micro_taker_imb_15m"
        assert sig_15m.metrics["micro_taker_imb_15m"] == pytest.approx(-0.70)

        for ctx_5m in ({**base, "orderflow_timeframe": "5m"}, dict(base)):
            sig_5m = agent.evaluate(ctx_5m)
            assert sig_5m.direction == "BUY"
            assert sig_5m.metrics["micro_taker_key"] == "micro_taker_imb_5m"

    def test_1h_missing_or_nan_60m_must_not_fallback_to_5m(self):
        agent = OrderFlowAgent()
        # Neutral candle -> HOLD (not BUY from micro_taker_imb_5m=0.85)
        for bad_60m in (None, float("nan"), float("inf"), float("-inf")):
            ctx = _candle_ctx(
                orderflow_timeframe="1h",
                micro_book_imb_10=0.60,
                micro_taker_imb_5m=0.85,
            )
            if bad_60m is not None:
                ctx["micro_taker_imb_60m"] = bad_60m
            sig = agent.evaluate(ctx)
            assert sig.direction == "HOLD"
            assert sig.metrics["micro_taker_key"] == "micro_taker_imb_60m"
            assert sig.metrics["flow_source"] == "hold"

        # Bearish 1h candle proxy -> falls back to candle proxy SELL, not 5m micro BUY
        ctx_proxy = _candle_ctx(
            orderflow_timeframe="1h",
            micro_book_imb_10=0.60,
            micro_taker_imb_5m=0.85,
            open=102.0,
            high=102.0,
            low=98.0,
            close=98.4,   # close_position = -0.80
            volume=160.0,
            volume_sma=100.0,  # vol_ratio = 1.60
        )
        sig_proxy = agent.evaluate(ctx_proxy)
        assert sig_proxy.direction == "SELL"
        assert sig_proxy.metrics["flow_source"] == "vol_ratio"

    @pytest.mark.parametrize(
        "extra_ctx,expected_adv",
        [
            ({"funding_zscore": 2.5}, "SELL"),
            ({"funding_zscore": -2.5}, "BUY"),
            ({"funding_rate": 0.0005, "funding_zscore": 0.0}, "SELL"),
            ({"funding_rate": -0.0005, "funding_zscore": 0.0}, "BUY"),
        ],
    )
    def test_funding_30d_isolation_emits_advisory_only(self, extra_ctx: Dict[str, Any], expected_adv: str):
        agent = OrderFlowAgent()
        # Test both explicit isolate_funding_30d=True and implicit via orderflow_timeframe
        for isolation_ctx in (
            {"isolate_funding_30d": True},
            {"orderflow_timeframe": "1h"},
            {"orderflow_timeframe": "15m"},
            {"orderflow_timeframe": "4h"},
        ):
            sig = agent.evaluate(_candle_ctx(**isolation_ctx, **extra_ctx))
            assert sig.direction == "HOLD"
            assert sig.metrics["flow_source"] == "hold"
            assert sig.metrics["funding_30d_advisory"] == expected_adv

    def test_funding_isolation_does_not_shadow_priority4_or_priority5(self):
        agent = OrderFlowAgent()

        # Priority 4: vol_ratio >= 1.2 & close_position <= -0.50 with extreme negative funding
        ctx_p4 = _candle_ctx(
            orderflow_timeframe="1h",
            isolate_funding_30d=True,
            funding_zscore=-3.0,
            funding_rate=-0.0006,
            high=102.0,
            low=98.0,
            close=98.8,  # close_position = -0.60
            volume=150.0,
            volume_sma=100.0,  # vol_ratio = 1.50
        )
        sig_p4 = agent.evaluate(ctx_p4)
        assert sig_p4.direction == "SELL"
        assert sig_p4.metrics["flow_source"] == "vol_ratio"
        assert sig_p4.metrics["funding_30d_advisory"] == "BUY"

        # Priority 5 (neuron, when no micro): close_position <= -0.55 & vol_ratio < 1.2
        ctx_p5 = _candle_ctx(
            orderflow_timeframe="1h",
            isolate_funding_30d=True,
            funding_zscore=-3.0,
            high=102.0,
            low=98.0,
            close=98.6,  # close_position = -0.70
            volume=100.0,
            volume_sma=100.0,  # vol_ratio = 1.00
        )
        sig_p5 = agent.evaluate(ctx_p5)
        assert sig_p5.direction == "SELL"
        assert sig_p5.metrics["flow_source"] == "neuron"
        assert sig_p5.metrics["funding_30d_advisory"] == "BUY"

    def test_backward_compatibility_legacy_without_timeframe_or_isolation(self):
        agent = OrderFlowAgent()

        sig_z_pos = agent.evaluate(_candle_ctx(funding_zscore=2.5))
        assert sig_z_pos.direction == "SELL"
        assert sig_z_pos.metrics["flow_source"] == "funding_30d"
        assert "funding_30d_advisory" not in sig_z_pos.metrics

        sig_z_neg = agent.evaluate(_candle_ctx(funding_zscore=-2.5))
        assert sig_z_neg.direction == "BUY"
        assert sig_z_neg.metrics["flow_source"] == "funding_30d"

        sig_rate = agent.evaluate(_candle_ctx(funding_rate=0.0005))
        assert sig_rate.direction == "SELL"
        assert sig_rate.metrics["flow_source"] == "funding_30d"

        sig_micro = agent.evaluate(_candle_ctx(micro_taker_imb_5m=0.60, micro_book_imb_10=0.50))
        assert sig_micro.direction == "BUY"
        assert sig_micro.metrics["flow_source"] == "micro"
        assert sig_micro.metrics["micro_taker_key"] == "micro_taker_imb_5m"

    def test_consensus_judge_1h_sell_unblocked_vs_legacy_blocked(self, tmp_path):
        cache_db, micro_db = _init_temp_dbs(tmp_path)
        ts_ms = BASE_TS_MS
        _insert_extreme_negative_funding(cache_db, "BTCUSDT", ts_ms)

        enricher = LiveContextEnricher(cache_db, micro_db)
        base_candle = _candle_ctx()
        ctx_1h = enricher.enrich("BTCUSDT", base_candle, None, ts_ms, timeframe="1h")
        ctx_legacy = enricher.enrich("BTCUSDT", base_candle, None, ts_ms, timeframe=None)

        assert ctx_1h["funding_zscore"] < -2.0
        assert ctx_legacy["funding_zscore"] < -2.0

        of_agent = OrderFlowAgent()
        flow_1h = of_agent.evaluate(ctx_1h)
        flow_legacy = of_agent.evaluate(ctx_legacy)

        assert flow_1h.direction == "HOLD"
        assert flow_1h.metrics["funding_30d_advisory"] == "BUY"
        assert flow_legacy.direction == "BUY"

        judge = ConsensusJudge(block_primary_opposition=True, min_directional_agents=2)
        tech_sell = _sig("TechnicalAgent", "SELL", confidence=0.95)
        macro_sell = _sig("MacroAgent", "SELL", confidence=0.80)
        sentinel_ok = _sig("RiskSentinelAgent", "HOLD", confidence=1.0)

        dec_1h = judge.judge_deterministic([tech_sell, flow_1h, macro_sell, sentinel_ok])
        assert dec_1h.direction == "SELL"

        dec_legacy = judge.judge_deterministic([tech_sell, flow_legacy, macro_sell, sentinel_ok])
        assert dec_legacy.direction == "HOLD"
        assert "Conflito entre agentes primários" in dec_legacy.consensus_summary


# ============================================================================
# 3. PaperTradingDaemon._build_committee_context & Edge Cases
# ============================================================================


class TestDaemonWiringAndEdgeCases:
    def test_daemon_build_committee_context_propagates_timeframe(self, tmp_path, monkeypatch):
        cache_db, micro_db = _init_temp_dbs(tmp_path)
        ts_ms = BASE_TS_MS
        _insert_tick_minutes(micro_db, "BTCUSDT", ts_ms, 22, buy_notional=750.0, sell_notional=250.0)
        _insert_book(micro_db, "BTCUSDT", ts_ms - 1_000, bid_n10=70.0, ask_n10=30.0)
        _insert_extreme_negative_funding(cache_db, "BTCUSDT", ts_ms)

        monkeypatch.setattr(rps.PaperTradingDaemon, "_scalp_ml15_paths", staticmethod(lambda: []))
        eng = PaperTradingEngine(initial_capital=50_000.0, db_path=cache_db, restore=False)
        daemon = rps.PaperTradingDaemon(
            poll_interval_seconds=1,
            engine=eng,
            loader=_StubLoader(),
            tape_agent=TapeReadingAgent(db_path=micro_db),
            enable_realtime_monitor=False,
        )
        assert daemon.enable_live_context_enrichment is True

        latest = pd.Series({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 100.0})
        ctx_1h = daemon._build_committee_context("BTCUSDT", latest, None, ts_ms, timeframe="1h")
        assert ctx_1h["orderflow_timeframe"] == "1h"
        assert ctx_1h["isolate_funding_30d"] is True
        assert ctx_1h["micro_taker_imb_60m"] == pytest.approx(0.50, abs=1e-9)
        assert ctx_1h["micro_taker_imb_5m"] == pytest.approx(0.50, abs=1e-9)

        ctx_15m = daemon._build_committee_context("BTCUSDT", latest, None, ts_ms, timeframe="15m")
        assert ctx_15m["orderflow_timeframe"] == "15m"
        assert ctx_15m["isolate_funding_30d"] is True
        assert ctx_15m["micro_taker_imb_15m"] == pytest.approx(0.50, abs=1e-9)

        ctx_5m = daemon._build_committee_context("BTCUSDT", latest, None, ts_ms, timeframe="5m")
        assert ctx_5m["orderflow_timeframe"] == "5m"
        assert "isolate_funding_30d" not in ctx_5m
        assert ctx_5m["micro_taker_imb_5m"] == pytest.approx(0.50, abs=1e-9)

    def test_nan_inf_inputs_safe(self, tmp_path):
        agent = OrderFlowAgent()
        sig = agent.evaluate(
            _candle_ctx(
                orderflow_timeframe="1h",
                micro_taker_imb_60m=float("nan"),
                micro_book_imb_10=float("inf"),
                funding_zscore=float("nan"),
                funding_rate=float("-inf"),
                volume_zscore_20=float("nan"),
                dist_vwap_pct=float("inf"),
            )
        )
        assert sig.direction == "HOLD"
        assert np.isfinite(sig.confidence)

        # LiveContextEnricher ignores NaN/inf in tick_agg / binance_series without crashing
        cache_db, micro_db = _init_temp_dbs(tmp_path)
        ts_ms = BASE_TS_MS
        with sqlite3.connect(micro_db) as con:
            for i in range(4):
                con.execute(
                    "INSERT INTO tick_agg VALUES (?,?,?,?,?,?,?,?,?)",
                    (ts_ms - (i + 1) * 60_000, "BTCUSDT", 1.0, 1.0, float("nan"), 100.0, 5, 100.0, 0),
                )
        ctx = LiveContextEnricher(cache_db, micro_db).enrich("BTCUSDT", {}, None, ts_ms, timeframe="5m")
        assert "micro_taker_imb_5m" not in ctx or np.isfinite(ctx["micro_taker_imb_5m"])

    @pytest.mark.parametrize("bad_fz", ["", "   ", "invalid_float", "none"])
    def test_invalid_or_empty_funding_zscore_strings(self, bad_fz: str):
        agent = OrderFlowAgent()
        sig = agent.evaluate(_candle_ctx(orderflow_timeframe="1h", funding_zscore=bad_fz))
        assert sig.direction == "HOLD"

    def test_timeframe_uppercase_and_whitespace_normalization(self, tmp_path):
        cache_db, micro_db = _init_temp_dbs(tmp_path)
        ts_ms = BASE_TS_MS
        _insert_tick_minutes(micro_db, "BTCUSDT", ts_ms, 22, buy_notional=800.0, sell_notional=200.0)
        enricher = LiveContextEnricher(cache_db, micro_db)

        ctx_1h = enricher.enrich("BTCUSDT", {}, None, ts_ms, timeframe="1H")
        assert ctx_1h["orderflow_timeframe"] == "1h"
        assert ctx_1h["isolate_funding_30d"] is True
        assert ctx_1h["micro_taker_imb_60m"] == pytest.approx(0.60, abs=1e-9)

        ctx_4h = enricher.enrich("BTCUSDT", {}, None, ts_ms, timeframe=" 4H ")
        assert ctx_4h["orderflow_timeframe"] == "4h"
        assert ctx_4h["isolate_funding_30d"] is True
        assert ctx_4h["micro_taker_imb_60m"] == pytest.approx(0.60, abs=1e-9)

        sig = OrderFlowAgent().evaluate(
            _candle_ctx(
                orderflow_timeframe="1H",
                micro_taker_imb_60m=-0.75,
                micro_taker_imb_5m=0.80,
                micro_book_imb_10=0.0,
                funding_zscore=-3.0,
            )
        )
        assert sig.direction == "SELL"
        assert sig.metrics["micro_taker_key"] == "micro_taker_imb_60m"
        assert sig.metrics["funding_30d_advisory"] == "BUY"

    def test_missing_micro_db_path_isolated(self, tmp_path):
        cache_db, _ = _init_temp_dbs(tmp_path)
        missing_path = str(tmp_path / "does_not_exist_micro.db")
        ts_ms = BASE_TS_MS

        ctx_missing = LiveContextEnricher(cache_db, missing_path).enrich("BTCUSDT", {}, None, ts_ms, timeframe="1h")
        assert ctx_missing["enrich_errors"] == 0
        assert ctx_missing["orderflow_timeframe"] == "1h"
        assert ctx_missing["isolate_funding_30d"] is True
        assert "micro_taker_imb_5m" not in ctx_missing
        assert "micro_taker_imb_60m" not in ctx_missing
        assert ctx_missing["micro_basis_valid"] is False

        # Empty string micro_db_path at current live timestamp must NOT leak default datasets/microstructure.db
        now_ms = int(time.time() * 1000)
        ctx_empty = LiveContextEnricher(cache_db, "").enrich("BTCUSDT", {}, None, now_ms, timeframe="1h")
        assert ctx_empty["micro_basis_valid"] is False
        assert "micro_basis_bps" not in ctx_empty
