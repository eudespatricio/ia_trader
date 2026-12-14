"""Independent behavioral tests for Patch S7:
1. GoldenPotAgent snapshot persistence (top swings + top scalps, deduplication, <= 2*top_n)
2. microstructure_collector.should_log_symbol_coverage_change
3. agents.gp_timing_guard REST 1m klines CVD fallback + PaperTradingDaemon wiring
4. Swing4HMetaSizer CH1 live-ATR trailing labels, NaN/<=0 fallback, and strict causality
5. docs/pilot_backtest_reference.json contract validation
"""

from __future__ import annotations

import asyncio
import json
import math
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.golden_pot_agent import GoldenPotAgent
import agents.gp_timing_guard as gpg
from agents.gp_timing_guard import (
    GP_REST_CVD_CACHE_TTL_MS,
    GP_REST_CVD_ERR_COOLDOWN_MS,
    aggregate_klines_1m_cvd_window,
    clear_rest_cvd_cache,
    evaluate_gp_timing_guards,
    fetch_binance_1m_klines_cvd_pair,
)
from agents.tape_reading_agent import TapeReadingAgent
from data.data_loader import DataLoader
import data.swing_4h_meta_sizer as sm
from data.swing_4h_meta_sizer import Swing4HMetaSizer
from data.swing_4h_strategy import SWING_4H_BAR_MS
from scripts.microstructure_collector import should_log_symbol_coverage_change
import scripts.run_paper_simulation as rps
from scripts.run_paper_simulation import PaperTradingDaemon
from smart_trade import PaperTradingEngine

MINUTE_MS = 60_000
HOUR_MS = 3_600_000
GP_BAR_MS = 300_000
BASE_NOW_MS = 1_760_000_400_000  # aligned to 5m and 1m boundaries


@pytest.fixture(autouse=True)
def _reset_rest_cvd_cache():
    clear_rest_cvd_cache()
    yield
    clear_rest_cvd_cache()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _FakeHttp:
    def __init__(self, routes: Dict[str, Any]):
        self._routes = routes

    async def get_json(self, url: str) -> Any:
        for substr, payload in self._routes.items():
            if substr in url:
                return payload
        return []

    async def close(self) -> None:
        return None


class _FakeConnector:
    FUTURES_URL = "https://mock.binance.local"
    BASE_URL = "https://mock.bitget.local"

    def __init__(self, routes: Dict[str, Any]):
        self.http = _FakeHttp(routes)


def _ticker_24hr(sym: str, last: float, vwap: float, hi: float, lo: float, vol: float, chg: float) -> Dict[str, str]:
    return {
        "symbol": sym, "lastPrice": str(last), "weightedAvgPrice": str(vwap),
        "highPrice": str(hi), "lowPrice": str(lo), "quoteVolume": str(vol), "priceChangePercent": str(chg),
    }


def _kline_1m(open_ms: int, qvol: float, buy_qvol: float, close_ms: Optional[int] = None) -> List[Any]:
    return [
        open_ms, "100.0", "101.0", "99.0", "100.5", "10.0",
        open_ms + 59_999 if close_ms is None else int(close_ms),
        f"{qvol}", 42, "5.0", f"{buy_qvol}", "0",
    ]


def _init_empty_micro_db(path: Path) -> str:
    with sqlite3.connect(str(path)) as con:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS book_features (
                ts_ms INTEGER, symbol TEXT, mid REAL, spread_bps REAL, microprice_dev_bps REAL,
                bid_sz1 REAL, ask_sz1 REAL, bid_n2 REAL, ask_n2 REAL, bid_n5 REAL, ask_n5 REAL,
                bid_n10 REAL, ask_n10 REAL, PRIMARY KEY (ts_ms, symbol)
            );
            CREATE TABLE IF NOT EXISTS tick_agg (
                minute_ms INTEGER, symbol TEXT, buy_qty REAL, sell_qty REAL, buy_notional REAL,
                sell_notional REAL, n_trades INTEGER, vwap REAL, saturated INTEGER,
                PRIMARY KEY (minute_ms, symbol)
            );
            CREATE TABLE IF NOT EXISTS derivs (
                ts_ms INTEGER, symbol TEXT, funding_rate REAL, open_interest REAL, mark_price REAL,
                index_price REAL, last_price REAL, quote_volume_24h REAL, PRIMARY KEY (ts_ms, symbol)
            );
            """
        )
    return str(path)


def _fresh_df_5m(now_ms: int, close_px: float = 102.0) -> pd.DataFrame:
    last_open = ((now_ms // GP_BAR_MS) - 1) * GP_BAR_MS
    return pd.DataFrame([
        {
            "timestamp": last_open - (4 - k) * GP_BAR_MS,
            "open": close_px - 0.5 + 0.1 * k, "high": close_px + 0.5 + 0.1 * k,
            "low": close_px - 1.0 + 0.1 * k,
            "close": close_px - 0.4 + 0.1 * k if k < 4 else close_px,
            "volume": 1000.0 + k * 50.0, "rsi_14": 52.0 + k * 1.5,
        }
        for k in range(5)
    ])


def _make_gp_trigger_5m_df(last_closed_ts: int, n_bars: int = 260) -> pd.DataFrame:
    start_ts = last_closed_ts - (n_bars - 1) * GP_BAR_MS
    rows = [
        {
            "timestamp": start_ts + i * GP_BAR_MS,
            "open": 100.0, "high": 100.5, "low": 99.5,
            "close": 100.0 + 0.1 * ((i % 3) - 1), "volume": 100.0 + (i % 5) * 4.0,
        }
        for i in range(n_bars - 1)
    ]
    rows.append({"timestamp": last_closed_ts, "open": 100.2, "high": 115.0, "low": 100.0, "close": 114.5, "volume": 5000.0})
    return pd.DataFrame(rows)


class _StubScanner:
    def __init__(self, symbol: str = "SUIUSDT", dist_vwap_pct: float = 1.5):
        self._pot = {
            "symbol": symbol, "setup_type": "SWING_BREAKOUT", "direction": "BUY",
            "score": 85.0, "last_price": 114.5, "dist_vwap_pct": dist_vwap_pct, "volume_24h_usd": 100_000_000.0,
        }

    async def scan_market(self, force_refresh: bool = False, top_n: int = 5) -> Dict[str, Any]:
        return {
            "timestamp": BASE_NOW_MS, "total_scanned": 1, "liquid_symbols_count": 1,
            "top_swings": [dict(self._pot)], "top_scalps": [], "all_pots": [dict(self._pot)],
        }


# ---------------------------------------------------------------------------
# 1. GoldenPotAgent Persistence Contract
# ---------------------------------------------------------------------------

def test_golden_pot_persists_swings_and_scalps_when_scalps_outscore_all_swings(tmp_path):
    top_n = 3
    tickers = [
        _ticker_24hr(f"SCP{i}USDT", 108.0 + i * 0.2, 101.0, 116.0, 100.0, 180e6 - i * 10e6, 1.0)
        for i in range(6)
    ] + [
        _ticker_24hr(f"SWG{i}USDT", 109.2, 108.0, 110.0, 100.0, 25e6 + i * 2e6, 4.0 + i * 0.2)
        for i in range(4)
    ]
    db_path = str(tmp_path / "gp_cache.db")
    agent = GoldenPotAgent(
        min_volume_usd=20e6, db_path=db_path,
        binance_connector=_FakeConnector({"/fapi/v1/exchangeInfo": {"symbols": []}, "/fapi/v1/ticker/24hr": tickers}),
        bitget_connector=_FakeConnector({}),
    )

    res = asyncio.run(agent.scan_market(force_refresh=True, top_n=top_n))

    assert {"top_swings", "top_scalps", "all_pots"}.issubset(res.keys())
    assert len(res["top_swings"]) == top_n and len(res["top_scalps"]) == top_n and len(res["all_pots"]) == 2 * top_n
    assert all(p["setup_type"] == "SWING_BREAKOUT" for p in res["top_swings"])
    assert all(p["setup_type"] == "SCALP_REVERSION" for p in res["top_scalps"])
    assert min(p["score"] for p in res["top_scalps"]) > max(p["score"] for p in res["top_swings"])

    with sqlite3.connect(db_path) as con:
        persisted_syms = [r[0] for r in con.execute("SELECT symbol FROM golden_pots ORDER BY id ASC").fetchall()]

    assert len(persisted_syms) == 2 * top_n
    assert len(set(persisted_syms)) == len(persisted_syms)
    assert {p["symbol"] for p in res["top_swings"]}.issubset(persisted_syms)
    assert {p["symbol"] for p in res["top_scalps"]}.issubset(persisted_syms)


def test_golden_pot_deduplicates_snapshot_and_caps_at_2x_top_n(tmp_path):
    top_n = 3
    dup_scalp = _ticker_24hr("DUPUSDT", 109.0, 101.0, 116.0, 100.0, 190e6, 1.0)
    tickers = [
        dup_scalp, dict(dup_scalp),
        _ticker_24hr("SCP1USDT", 108.0, 101.0, 116.0, 100.0, 150e6, 1.0),
        _ticker_24hr("SCP2USDT", 107.5, 101.0, 115.0, 100.0, 140e6, 1.0),
        _ticker_24hr("SCP3USDT", 107.0, 101.0, 114.0, 100.0, 130e6, 1.0),
        _ticker_24hr("SWG0USDT", 109.2, 108.0, 110.0, 100.0, 25e6, 4.0),
    ]
    db_path = str(tmp_path / "gp_dedup.db")
    agent = GoldenPotAgent(
        min_volume_usd=20e6, db_path=db_path,
        binance_connector=_FakeConnector({"/fapi/v1/exchangeInfo": {"symbols": []}, "/fapi/v1/ticker/24hr": tickers}),
        bitget_connector=_FakeConnector({}),
    )

    asyncio.run(agent.scan_market(force_refresh=True, top_n=top_n))

    with sqlite3.connect(db_path) as con:
        persisted_syms = [r[0] for r in con.execute("SELECT symbol FROM golden_pots").fetchall()]

    assert len(persisted_syms) <= 2 * top_n
    assert len(set(persisted_syms)) == len(persisted_syms)
    assert {"DUPUSDT", "SWG0USDT"}.issubset(persisted_syms)


# ---------------------------------------------------------------------------
# 2. Collector Coverage Log Deduplication
# ---------------------------------------------------------------------------

def test_should_log_symbol_coverage_change():
    assert should_log_symbol_coverage_change(["BTCUSDT", "ETHUSDT"], ["ETHUSDT", "BTCUSDT"]) is False
    assert should_log_symbol_coverage_change([" btcUSDT ", "ETHUSDT"], ["BTCUSDT", "ethusdt "]) is False
    assert should_log_symbol_coverage_change(["BTCUSDT", "BTCUSDT"], ["BTCUSDT"]) is False
    assert should_log_symbol_coverage_change(["BTCUSDT", "ETHUSDT"], ["BTCUSDT", "ETHUSDT", "SOLUSDT"]) is True
    assert should_log_symbol_coverage_change(["BTCUSDT", "ETHUSDT"], ["BTCUSDT"]) is True
    assert should_log_symbol_coverage_change([], []) is False
    assert should_log_symbol_coverage_change(["  "], []) is False
    assert should_log_symbol_coverage_change([], ["BTCUSDT"]) is True
    assert should_log_symbol_coverage_change(["BTCUSDT"], []) is True


# ---------------------------------------------------------------------------
# 3. GP Timing Guard: REST 1m Klines Aggregator, Fetcher Cache & Guard E2E
# ---------------------------------------------------------------------------

def test_aggregate_klines_1m_cvd_window_math_boundaries_dedup_and_clamp():
    m = BASE_NOW_MS
    now_ms = m + 15_000
    klines = [
        _kline_1m(now_ms - 300_000, 999.0, 999.0, close_ms=now_ms - 240_001),  # open_ms == now_ms - window_ms -> excluded
        _kline_1m(m - 240_000, 1000.0, 700.0),   # sell=300
        _kline_1m(m - 180_000, 2000.0, 1200.0),  # sell=800
        _kline_1m(m - 180_000, 2000.0, 1200.0),  # duplicate open_ms -> deduplicated
        _kline_1m(m - 120_000, 500.0, 900.0),    # taker_buy_quote > quote_vol -> clamped to 500
        _kline_1m(m - 60_000, 500.0, 100.0, close_ms=now_ms),          # close_ms >= now_ms -> excluded
        _kline_1m(now_ms - 59_000, 888.0, 888.0, close_ms=now_ms - 1), # open_ms > now_ms - 60_000 -> excluded
        _kline_1m(m, 777.0, 777.0, close_ms=m + 59_999),               # future/forming bar -> excluded
    ]

    res = aggregate_klines_1m_cvd_window(klines, now_ms, window_ms=300_000, max_stale_s=120.0)

    assert res["fresh"] is True and res["reason"] == "ok" and res["source"] == "binance_klines_1m_rest"
    assert res["n_minutes"] == 3 and res["latest_minute_ms"] == m - 120_000
    assert res["total_notional"] == pytest.approx(3500.0)
    assert res["buy_notional"] == pytest.approx(2400.0)
    assert res["sell_notional"] == pytest.approx(1100.0) and res["sell_notional"] >= 0.0
    assert res["cvd_usd"] == pytest.approx(1300.0)
    assert res["buy_ratio"] == pytest.approx(2400.0 / 3500.0) and res["buy_ratio"] <= 1.0
    assert res["age_s"] == pytest.approx((now_ms - ((m - 120_000) + MINUTE_MS)) / 1000.0)


def test_aggregate_klines_1m_cvd_window_fail_closed_cases():
    now_ms = BASE_NOW_MS

    stale = aggregate_klines_1m_cvd_window([_kline_1m(now_ms - 240_000, 1000.0, 600.0)], now_ms, 300_000, 120.0)
    assert stale["fresh"] is False and stale["reason"] == "cvd_stale" and stale["age_s"] > 120.0

    zero_n = aggregate_klines_1m_cvd_window([_kline_1m(now_ms - 60_000, 0.0, 0.0)], now_ms, 300_000)
    assert zero_n["fresh"] is False and zero_n["reason"] == "zero_notional"

    assert aggregate_klines_1m_cvd_window([], now_ms)["reason"] == "no_klines"
    bad_rows = aggregate_klines_1m_cvd_window(
        [["bad"], [now_ms - 60_000, "1", "1", "1", "1", "1", now_ms - 1, "nan", 1, "1", "0"]], now_ms
    )
    assert bad_rows["fresh"] is False and bad_rows["reason"] == "no_klines"
    assert aggregate_klines_1m_cvd_window([_kline_1m(now_ms - 60_000, 100.0, 60.0)], now_ms, window_ms=0)["reason"] == "invalid_args"


def test_fetch_binance_1m_klines_cvd_pair_cache_boundary_and_errors():
    m = BASE_NOW_MS
    now_t0 = m + 55_000
    payload = [
        _kline_1m(m - 360_000, 1000.0, 200.0),  # prior window: cvd=-600
        _kline_1m(m - 120_000, 1000.0, 800.0),  # curr window: cvd=+600
        _kline_1m(m - 60_000, 1000.0, 750.0),   # curr window: cvd=+500
    ]
    calls: List[str] = []

    def fake_get(url: str, timeout_s: float) -> Any:
        calls.append(url)
        return payload

    curr1, prior1 = fetch_binance_1m_klines_cvd_pair("SUIUSDT", now_t0, http_get_json=fake_get, use_cache=True)
    assert len(calls) == 1
    assert curr1["fresh"] is True and curr1["cvd_usd"] == pytest.approx(1100.0)
    assert prior1["fresh"] is True and prior1["cvd_usd"] == pytest.approx(-600.0)

    # Same minute & < TTL -> cache hit
    curr2, _ = fetch_binance_1m_klines_cvd_pair("SUIUSDT", now_t0 + 2_000, http_get_json=fake_get, use_cache=True)
    assert len(calls) == 1 and curr2["fresh"] is True

    # Same minute & >= TTL -> refetches
    clear_rest_cvd_cache()
    calls.clear()
    same_min = m + 1_000
    fetch_binance_1m_klines_cvd_pair("SUIUSDT", same_min, http_get_json=fake_get, use_cache=True)
    fetch_binance_1m_klines_cvd_pair("SUIUSDT", same_min + GP_REST_CVD_CACHE_TTL_MS, http_get_json=fake_get, use_cache=True)
    assert len(calls) == 2

    # Crossing 1m boundary even when elapsed < TTL -> invalidates cache and refetches
    clear_rest_cvd_cache()
    calls.clear()
    fetch_binance_1m_klines_cvd_pair("SUIUSDT", now_t0, http_get_json=fake_get, use_cache=True)
    assert (now_t0 + 6_000) // MINUTE_MS > now_t0 // MINUTE_MS and 6_000 < GP_REST_CVD_CACHE_TTL_MS
    fetch_binance_1m_klines_cvd_pair("SUIUSDT", now_t0 + 6_000, http_get_json=fake_get, use_cache=True)
    assert len(calls) == 2

    # HTTP exception & non-list payload -> error cooldown & fail-closed pair
    for bad_fn in (
        lambda u, t: (_ for _ in ()).throw(RuntimeError("network down")),
        lambda u, t: {"code": -1121, "msg": "Invalid symbol."},
    ):
        clear_rest_cvd_cache()
        n = 0

        def _wrapped(u: str, t: float, _fn=bad_fn):
            nonlocal n
            n += 1
            return _fn(u, t)

        c1, p1 = fetch_binance_1m_klines_cvd_pair("SUIUSDT", now_t0, http_get_json=_wrapped, use_cache=True)
        c2, p2 = fetch_binance_1m_klines_cvd_pair("SUIUSDT", now_t0 + 5_000, http_get_json=_wrapped, use_cache=True)
        assert GP_REST_CVD_ERR_COOLDOWN_MS > 5_000 and n == 1
        assert not c1["fresh"] and not p1["fresh"] and not c2["fresh"] and not p2["fresh"]


def test_evaluate_gp_timing_guards_rest_fallback_behaviors(tmp_path, monkeypatch):
    m = BASE_NOW_MS
    now_ms = m + 10_000
    micro_db = _init_empty_micro_db(tmp_path / "micro_empty.db")
    df_5m = _fresh_df_5m(now_ms, close_px=102.0)
    pot_buy = {"setup_type": "SWING_BREAKOUT", "dist_vwap_pct": 1.2}
    pot_sell = {"setup_type": "SWING_BREAKOUT", "dist_vwap_pct": -1.2}

    # 1. Default allow_live_fallback=False -> 0 fallback calls & sym_5m_flow_unavailable
    fallback_spy_calls = 0

    def _spy_pair(*args, **kwargs):
        nonlocal fallback_spy_calls
        fallback_spy_calls += 1
        raise AssertionError("REST fallback must not run when allow_live_fallback=False")

    monkeypatch.setattr(gpg, "fetch_binance_1m_klines_cvd_pair", _spy_pair)
    ok0, why0, meta0 = evaluate_gp_timing_guards("SUIUSDT", "BUY", df_5m, now_ms, pot=pot_buy, micro_db_path=micro_db, live_price=102.0)
    assert fallback_spy_calls == 0 and not ok0 and why0 == "sym_5m_flow_unavailable" and meta0["sym_5m_flow_source"] == "tick_agg"

    # 2. allow_live_fallback=True rescues BUY with fresh klines & populates prior_cvd_5m
    klines_buy = [_kline_1m(m - 360_000, 1000.0, 200.0), _kline_1m(m - 60_000, 1000.0, 800.0)]

    def buy_fetcher(sym: str, t_ms: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        return (
            aggregate_klines_1m_cvd_window(klines_buy, t_ms, window_ms=300_000),
            aggregate_klines_1m_cvd_window(klines_buy, t_ms - 300_000, window_ms=300_000, max_stale_s=360.0),
        )

    ok1, why1, meta1 = evaluate_gp_timing_guards(
        "SUIUSDT", "BUY", df_5m, now_ms, pot=pot_buy, micro_db_path=micro_db,
        live_price=102.0, allow_live_fallback=True, rest_cvd_fetcher=buy_fetcher,
    )
    assert ok1 and why1 == "ok" and meta1["sym_5m_flow_source"] == "binance_klines_1m_rest"
    assert meta1["prior_cvd_5m"]["fresh"] and meta1["prior_cvd_5m"]["cvd_usd"] < 0.0
    assert meta1["flow_tag"] == "buy_flow_turn_confirmed"

    # 3. Still blocks counter-directional or weak flow
    ok_sb, why_sb, _ = evaluate_gp_timing_guards(
        "SUIUSDT", "SELL", df_5m, now_ms, pot=pot_sell, micro_db_path=micro_db,
        live_price=102.0, allow_live_fallback=True, rest_cvd_fetcher=buy_fetcher,
    )
    assert not ok_sb and why_sb.startswith("sell_flow_unconfirmed")

    weak_buy = [_kline_1m(m - 60_000, 1000.0, 505.0)]
    ok_wb, why_wb, _ = evaluate_gp_timing_guards(
        "SUIUSDT", "BUY", df_5m, now_ms, pot=pot_buy, micro_db_path=micro_db,
        live_price=102.0, allow_live_fallback=True,
        rest_cvd_fetcher=lambda s, t: (aggregate_klines_1m_cvd_window(weak_buy, t), aggregate_klines_1m_cvd_window([], t - 300_000)),
    )
    assert not ok_wb and why_wb.startswith("buy_flow_unconfirmed")

    # 4. Fetcher error & stale data -> fail closed & record rest_fallback_reason
    ok_e, why_e, meta_e = evaluate_gp_timing_guards(
        "SUIUSDT", "BUY", df_5m, now_ms, pot=pot_buy, micro_db_path=micro_db,
        live_price=102.0, allow_live_fallback=True,
        rest_cvd_fetcher=lambda s, t: (_ for _ in ()).throw(ConnectionError("timeout")),
    )
    assert not ok_e and why_e == "sym_5m_flow_unavailable" and meta_e.get("rest_fallback_reason")

    stale_klines = [_kline_1m(m - 240_000, 1000.0, 800.0)]
    ok_s, why_s, meta_s = evaluate_gp_timing_guards(
        "SUIUSDT", "BUY", df_5m, now_ms, pot=pot_buy, micro_db_path=micro_db,
        live_price=102.0, allow_live_fallback=True,
        rest_cvd_fetcher=lambda s, t: (aggregate_klines_1m_cvd_window(stale_klines, t, 300_000, 120.0), aggregate_klines_1m_cvd_window([], t - 300_000)),
    )
    assert not ok_s and why_s == "sym_5m_flow_unavailable" and meta_s.get("rest_fallback_reason") == "cvd_stale"

    # 5. Fresh local tick_agg -> does NOT invoke REST fallback even with allow_live_fallback=True
    with sqlite3.connect(micro_db) as con:
        con.execute(
            "INSERT INTO tick_agg VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (m - 60_000, "SUIUSDT", 8.0, 2.0, 800.0, 200.0, 50, 102.0, 0),
        )
        con.commit()

    invoked = 0
    ok_loc, why_loc, meta_loc = evaluate_gp_timing_guards(
        "SUIUSDT", "BUY", df_5m, now_ms, pot=pot_buy, micro_db_path=micro_db,
        live_price=102.0, allow_live_fallback=True,
        rest_cvd_fetcher=lambda s, t: (invoked := invoked + 1, buy_fetcher(s, t))[1],
    )
    assert invoked == 0 and ok_loc and why_loc == "ok" and meta_loc["sym_5m_flow_source"] == "tick_agg"


def test_evaluate_gp_timing_guards_stale_tick_agg_rescued_via_default_urlopen(tmp_path, monkeypatch):
    m = BASE_NOW_MS
    now_ms = m + 10_000
    micro_db = _init_empty_micro_db(tmp_path / "micro_stale.db")
    with sqlite3.connect(micro_db) as con:
        con.execute(
            "INSERT INTO tick_agg VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (m - 240_000, "SUIUSDT", 1.0, 9.0, 100.0, 900.0, 10, 100.0, 0),
        )
        con.commit()

    klines_buy = [_kline_1m(m - 360_000, 1000.0, 200.0), _kline_1m(m - 60_000, 1000.0, 800.0)]
    urls: List[str] = []

    class _Resp:
        def __init__(self, raw: bytes):
            self._raw = raw
        def read(self) -> bytes:
            return self._raw
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    monkeypatch.setattr(
        gpg.urllib.request, "urlopen",
        lambda req, timeout=2.5: (urls.append(getattr(req, "full_url", str(req))), _Resp(json.dumps(klines_buy).encode()))[1],
    )
    ok, why, meta = evaluate_gp_timing_guards(
        "SUIUSDT", "BUY", _fresh_df_5m(now_ms, 102.0), now_ms,
        pot={"setup_type": "SWING_BREAKOUT", "dist_vwap_pct": 1.2},
        micro_db_path=micro_db, live_price=102.0, allow_live_fallback=True,
    )
    assert len(urls) == 1 and ok and why == "ok"
    assert meta["sym_5m_flow_source"] == "binance_klines_1m_rest"
    assert meta["flow_tag"] == "buy_flow_turn_confirmed"


def test_paper_trading_daemon_gp_cvd_rest_fallback_wiring(tmp_path, monkeypatch):
    fixed_now_ms = BASE_NOW_MS + 10_000
    df_5m = _make_gp_trigger_5m_df(BASE_NOW_MS - GP_BAR_MS)
    monkeypatch.setattr(rps.time, "time", lambda: fixed_now_ms / 1000.0)

    class FakeLoader:
        async def get_candles(self, sym: str, tf: str, limit: int = 400, exchange: str = "binance"):
            return df_5m.copy()

    class MockExchangeLoader:
        async def get_candles(self, sym: str, tf: str, limit: int = 400, exchange: str = "binance"):
            return df_5m.copy()

    class RealDataLoaderStub(DataLoader):
        async def get_candles(self, sym: str, tf: str, limit: int = 400, exchange: str = "binance"):
            return df_5m.copy()

    recorded_allow: List[bool] = []
    rest_calls = 0

    def spy_fetch_pair(*args, **kwargs):
        nonlocal rest_calls
        rest_calls += 1
        return (gpg._unavailable_cvd("rest_error"), gpg._unavailable_cvd("rest_error"))

    def spy_eval_guards(*args, **kwargs):
        recorded_allow.append(bool(kwargs.get("allow_live_fallback")))
        return evaluate_gp_timing_guards(*args, **kwargs)

    monkeypatch.setattr(gpg, "fetch_binance_1m_klines_cvd_pair", spy_fetch_pair)
    monkeypatch.setattr(rps, "evaluate_gp_timing_guards", spy_eval_guards)

    def _make_daemon(tag: str, loader: Any, **kw: Any) -> PaperTradingDaemon:
        micro_db = _init_empty_micro_db(tmp_path / f"micro_{tag}.db")
        eng = PaperTradingEngine(initial_capital=10_000.0, db_path=str(tmp_path / f"cache_{tag}.db"), restore=False)
        return PaperTradingDaemon(
            engine=eng, loader=loader, golden_pot_agent=_StubScanner(),
            tape_agent=TapeReadingAgent(db_path=micro_db), enable_realtime_monitor=False, **kw,
        )

    assert _make_daemon("def", FakeLoader()).enable_gp_cvd_rest_fallback is True

    d_fake = _make_daemon("fake", FakeLoader(), enforce_gp_timing_guards=True, enable_gp_cvd_rest_fallback=True)
    asyncio.run(d_fake.evaluate_golden_pot_opportunities())
    assert recorded_allow == [False] and rest_calls == 0

    recorded_allow.clear()
    d_real_on = _make_daemon("real_on", RealDataLoaderStub(db_path=str(tmp_path / "dl1.db")), enable_gp_cvd_rest_fallback=True)
    asyncio.run(d_real_on.evaluate_golden_pot_opportunities())
    assert recorded_allow == [True] and rest_calls == 1

    recorded_allow.clear()
    d_mock_on = _make_daemon("mock_on", MockExchangeLoader(), enforce_gp_timing_guards=True, enable_gp_cvd_rest_fallback=True)
    asyncio.run(d_mock_on.evaluate_golden_pot_opportunities())
    assert recorded_allow == [True] and rest_calls == 2

    recorded_allow.clear()
    d_real_off = _make_daemon("real_off", RealDataLoaderStub(db_path=str(tmp_path / "dl2.db")), enable_gp_cvd_rest_fallback=False)
    asyncio.run(d_real_off.evaluate_golden_pot_opportunities())
    assert recorded_allow == [False] and rest_calls == 2


# ---------------------------------------------------------------------------
# 4. Swing4HMetaSizer CH1 Live-ATR Trailing Labels & Strict Causality
# ---------------------------------------------------------------------------

def _build_ch1_synthetic_db(db_path: Path) -> Dict[str, int]:
    bars: List[Tuple[float, float, float, float]] = [(100.0, 100.1, 99.9, 100.0)] * 205
    bars.extend([(100.0, 100.4, 99.9, 100.4), (100.4, 104.0, 100.4, 103.5), (103.5, 103.6, 99.5, 99.5)])  # Trade 1 WIN
    bars.extend([(100.0, 100.1, 99.9, 100.0)] * 48)
    bars.extend([(100.0, 100.4, 99.9, 100.4), (100.4, 100.4, 98.0, 98.5)])  # Trade 2 LOSS
    bars.extend([(100.0, 100.1, 99.9, 100.0)] * 48)
    # Trade 3 (CH1 Discriminator): bar 307 expands vol (live_atr widens SL -> holds 308 -> loses 309; frozen exits 308 WIN)
    bars.extend([
        (100.0, 100.4, 99.9, 100.4),   # 306 signal
        (100.4, 110.0, 100.0, 109.0),  # 307 vol expansion
        (109.5, 109.5, 108.0, 108.5),  # 308 pullback
        (99.0, 99.2, 98.5, 98.8),      # 309 gap down
    ])
    bars.extend([(100.0, 100.1, 99.9, 100.0)] * 3)

    base_4h_ts = (1_700_000_000_000 // SWING_4H_BAR_MS) * SWING_4H_BAR_MS
    candle_rows = []
    for idx, (o, h, l, c) in enumerate(bars):
        b_ts, mid = base_4h_ts + idx * SWING_4H_BAR_MS, (o + c) / 2.0
        for k in range(4):
            bo, bc = (o if k == 0 else mid), (c if k == 3 else mid)
            bh, bl = max(h if k == 1 else max(bo, bc), bo, bc), min(l if k == 2 else min(bo, bc), bo, bc)
            candle_rows.append(("BTCUSDT", "1h", "binance", b_ts + k * HOUR_MS, bo, bh, bl, bc, 10.0))

    funding_rows = [("binance", "BTCUSDT", base_4h_ts + k * 8 * HOUR_MS, 0.0001 * ((k % 3) - 1), 100.0) for k in range(180)]
    day_ms = 86_400_000
    day0 = (base_4h_ts // day_ms) * day_ms - 40 * day_ms
    macro_rows = [
        item for d in range(120)
        for item in (("FEAR_AND_GREED", f"d_{d}", day0 + d * day_ms, 50.0 + (d % 5)), ("VIX", f"d_{d}", day0 + d * day_ms, 18.0 + (d % 3)))
    ]

    with sqlite3.connect(str(db_path)) as con:
        con.executescript(
            """
            CREATE TABLE candles (symbol TEXT, timeframe TEXT, exchange TEXT, timestamp INTEGER,
                                  open REAL, high REAL, low REAL, close REAL, volume REAL);
            CREATE TABLE funding_rates (exchange TEXT, symbol TEXT, timestamp INTEGER, funding_rate REAL, mark_price REAL);
            CREATE TABLE macro_daily_history (series_name TEXT, date_str TEXT, timestamp_ms INTEGER, value REAL);
            """
        )
        con.executemany("INSERT INTO candles VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", candle_rows)
        con.executemany("INSERT INTO funding_rates VALUES (?, ?, ?, ?, ?)", funding_rows)
        con.executemany("INSERT INTO macro_daily_history VALUES (?, ?, ?, ?)", macro_rows)
        con.commit()

    return {
        "trade3_bar307_ts": base_4h_ts + 307 * SWING_4H_BAR_MS,
        "trade3_exit_close_ts": base_4h_ts + 309 * SWING_4H_BAR_MS + SWING_4H_BAR_MS,
        "after_trade3_ts": base_4h_ts + 310 * SWING_4H_BAR_MS + SWING_4H_BAR_MS,
    }


def test_swing_4h_meta_sizer_ch1_live_atr_labels_fallback_and_causality(tmp_path, monkeypatch):
    db_path = tmp_path / "ch1_meta.db"
    marks = _build_ch1_synthetic_db(db_path)

    # 1. Strict causality at boundary (ts + 4h == as_of_ms) excludes Trade 3
    s_pre = Swing4HMetaSizer(cache_db_path=str(db_path), min_train_samples=2, train_symbols=("BTCUSDT",))
    assert s_pre.fit_expanding_from_db(marks["trade3_exit_close_ts"]) is True
    assert s_pre._train_n == 2 and s_pre._base_rate == pytest.approx(0.5)

    # 2. CH1 live-ATR trailing labels Trade 3 as LOSS -> base_rate == 1/3 (frozen would yield 2/3)
    s_ch1 = Swing4HMetaSizer(cache_db_path=str(db_path), min_train_samples=2, train_symbols=("BTCUSDT",))
    assert s_ch1.fit_expanding_from_db(marks["after_trade3_ts"]) is True
    assert s_ch1._train_n == 3 and s_ch1._base_rate == pytest.approx(1.0 / 3.0)

    # 3. Future candles & funding >= as_of_ms are ignored
    with sqlite3.connect(str(db_path)) as con:
        con.execute("UPDATE candles SET high=9999.0, low=1.0, close=5000.0 WHERE timestamp >= ?", (marks["after_trade3_ts"],))
        con.execute("INSERT INTO funding_rates VALUES ('binance', 'BTCUSDT', ?, 99.0, 5000.0)", (marks["after_trade3_ts"],))
        con.commit()

    s_fut = Swing4HMetaSizer(cache_db_path=str(db_path), min_train_samples=2, train_symbols=("BTCUSDT",))
    assert s_fut.fit_expanding_from_db(marks["after_trade3_ts"]) is True
    assert s_fut._train_n == 3 and s_fut._base_rate == pytest.approx(1.0 / 3.0)

    # 4. Safe fallback to entry_atr when atr_a[j] is NaN or <= 0
    orig_compute = sm.compute_swing_4h_indicators
    for bad_val in (float("nan"), 0.0, -1.0):
        def _inject_bad(df_4h: Optional[pd.DataFrame], _v: float = bad_val) -> pd.DataFrame:
            out = orig_compute(df_4h)
            if not out.empty and "timestamp" in out.columns:
                out.loc[out["timestamp"] == marks["trade3_bar307_ts"], "atr_14"] = _v
            return out

        monkeypatch.setattr(sm, "compute_swing_4h_indicators", _inject_bad)
        s_fb = Swing4HMetaSizer(cache_db_path=str(db_path), min_train_samples=2, train_symbols=("BTCUSDT",))
        assert s_fb.fit_expanding_from_db(marks["after_trade3_ts"]) is True
        assert s_fb._train_n == 3 and s_fb._base_rate == pytest.approx(2.0 / 3.0)


# ---------------------------------------------------------------------------
# 5. Reference JSON Contract
# ---------------------------------------------------------------------------

def test_pilot_backtest_reference_json_contract():
    ref_path = ROOT / "docs" / "pilot_backtest_reference.json"
    assert ref_path.is_file()

    data = json.loads(ref_path.read_text(encoding="utf-8"))
    assert data["strategy"] == "PORTFOLIO_4_STRATEGIES" and data["source_window"] == "OOS"
    windows = data["windows"]
    assert {"IS", "OOS", "FULL"}.issubset(windows.keys())

    win_fields = (
        "trades_count", "days", "trades_per_day", "win_rate_pct", "profit_factor",
        "expectancy_net_pct", "sharpe_net", "max_dd_pct", "net_pnl_usd", "net_pnl_pct",
    )
    for w_name in ("IS", "OOS", "FULL"):
        for f in win_fields:
            v = windows[w_name][f]
            assert isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))

    for f in ("expectancy_net_pct", "sharpe_net", "trades_per_day", "max_dd_pct"):
        v = data[f]
        assert isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))

    swing_oos = data["per_strategy"]["SWING_4H"]["OOS"]
    assert swing_oos["profit_factor"] >= 1.40
    assert swing_oos["sharpe_net"] >= 0.90
