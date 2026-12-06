"""Independent TDD RED-phase test suite for Wave T6 (P2 Microstructure & Active Position Management)."""
from __future__ import annotations

import importlib, io, json, math, os, sqlite3, sys, urllib.request
from contextlib import closing
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agents.tape_reading_agent import TapeReadingAgent  # noqa: E402
from data.microstructure_reader import BOOK_MAX_AGE_S, MicrostructureReader  # noqa: E402
from scripts import microstructure_collector as mc  # noqa: E402
from scripts.run_paper_simulation import PaperTradingDaemon  # noqa: E402
from signal_generator import TradeSignal  # noqa: E402
from smart_trade import PaperTradingEngine  # noqa: E402

BASE_TS = 1_760_000_400_000  # Exact 1h & 15m boundary
BOOK_BAND_COLS = ("bid_n2", "ask_n2", "bid_n5", "ask_n5", "bid_n10", "ask_n10",
                  "bid_n25", "ask_n25", "bid_n50", "ask_n50", "bid_n100", "ask_n100")


def _bi(): return importlib.import_module("data.book_imbalance")
def _apm(): return importlib.import_module("agents.active_position_manager")
def _v3(): return importlib.import_module("data.ml_features_v3")


def _insert_book_row(con: sqlite3.Connection, ts_ms: int, sym: str, **vals: float) -> None:
    head = (int(ts_ms), sym, vals.get("mid", 100.0), vals.get("spread_bps", 2.0),
            vals.get("microprice_dev_bps", 0.1), vals.get("bid_sz1", 10.0), vals.get("ask_sz1", 10.0))
    tail = tuple(vals.get(c, 0.0) for c in BOOK_BAND_COLS)
    con.execute("INSERT OR REPLACE INTO book_features VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", head + tail)


def _seed_flow_db(path: str, sym: str, now_ms: int, buy_n: float, sell_n: float, **book_vals: float) -> None:
    m_floor = (int(now_ms) // 60_000) * 60_000
    with closing(sqlite3.connect(path)) as con:
        con.executescript(mc.SCHEMA)
        rows = [(m_floor - k * 60_000, sym, buy_n / 100.0, sell_n / 100.0, buy_n, sell_n, 60, 100.0, 0) for k in range(1, 16)]
        con.executemany("INSERT OR REPLACE INTO tick_agg VALUES (?,?,?,?,?,?,?,?,?)", rows)
        _insert_book_row(con, int(now_ms) - 5_000, sym, **book_vals)
        con.commit()


def _make_ohlcv(n: int = 120, tf_ms: int = 900_000, seed: int = 7, base_px: float = 100.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = BASE_TS + np.arange(n, dtype=np.int64) * tf_ms
    close = base_px * np.exp(np.cumsum(rng.normal(0.0, 0.005, n)))
    open_ = np.concatenate(([base_px], close[:-1]))
    return pd.DataFrame({"timestamp": ts, "open": open_, "high": np.maximum(open_, close) * 1.003,
                         "low": np.minimum(open_, close) * 0.997, "close": close, "volume": rng.uniform(500.0, 3000.0, n)})


def test_t6_book_imbalance_step_and_cascaded_depth_notionals() -> None:
    bi = _bi()
    assert bi.DEFAULT_BPS_BANDS == (2.0, 5.0, 10.0, 25.0, 50.0, 100.0) and bi.DEFAULT_DECAY_BPS == 20.0
    assert bi.estimate_level_step_bps([], 100.0) is None
    assert bi.estimate_level_step_bps([(99.95, 10.0)], 100.0) is None
    assert bi.estimate_level_step_bps([(99.95, 10.0), (99.90, 10.0)], 0.0) is None
    assert bi.estimate_level_step_bps([(99.95, 10.0), (99.90, 10.0)], -50.0) is None
    assert bi.estimate_level_step_bps([["99.95", "10"], ["99.90", "10"], ["99.85", "10"], ["99.75", "10"]], 100.0) == pytest.approx(5.0, abs=1e-6)

    scale0 = [(99.97, 10.0), (99.93, 20.0), (99.88, 30.0)]                  # 3, 7, 12 bps
    scale1 = [(99.91, 30.0), (99.82, 40.0), (99.73, 40.0), (99.55, 50.0)]   # step=9 bps (<= 25*0.5, > 10*0.5)
    scale2 = [(99.80, 70.0), (99.60, 80.0), (99.40, 80.0), (98.60, 100.0)]  # step=20 bps (<= 50*0.5 & 100*0.5)
    casc = bi.compute_cascaded_depth_notionals([scale0, scale1, scale2], 100.0, (2.0, 5.0, 10.0, 25.0, 50.0, 100.0))
    assert casc[2.0] == pytest.approx(0.0, abs=1e-6)
    assert casc[5.0] == pytest.approx(99.97 * 10.0, abs=1e-6)
    assert casc[10.0] == pytest.approx(99.97 * 10.0 + 99.93 * 20.0, abs=1e-6)
    assert casc[25.0] == pytest.approx(99.91 * 30.0 + 99.82 * 40.0, abs=1e-6)
    assert casc[100.0] == pytest.approx(99.80 * 70.0 + 99.60 * 80.0 + 99.40 * 80.0, abs=1e-6)

    # Shallow scale0 (far=4 bps < 10) + coarse scale1 (step=9 bps > 10*0.5=5) -> rejects w=10 as None
    casc_sh = bi.compute_cascaded_depth_notionals([[(99.98, 10.0), (99.96, 15.0)], scale1, scale2], 100.0, (2.0, 10.0, 25.0))
    assert casc_sh[2.0] == pytest.approx(99.98 * 10.0, abs=1e-6) and casc_sh[10.0] is None
    assert casc_sh[25.0] == pytest.approx(99.91 * 30.0 + 99.82 * 40.0, abs=1e-6)


def test_t6_bps_band_from_levels_and_row_vol_weighted_imbalance() -> None:
    bi = _bi()
    bids = [(99.95, 30.0), (99.80, 20.0), (99.20, 999.0)]   # 5, 20, 80 bps (80 > max_bps=50)
    asks = [(100.05, 10.0), (100.20, 10.0), (100.80, 999.0)]
    imb, meta = bi.compute_bps_band_imbalance_from_levels(bids, asks, 100.0, max_bps=50.0, decay_bps=20.0)
    wb = 99.95 * 30.0 * math.exp(-5.0 / 20.0) + 99.80 * 20.0 * math.exp(-20.0 / 20.0)
    wa = 100.05 * 10.0 * math.exp(-5.0 / 20.0) + 100.20 * 10.0 * math.exp(-20.0 / 20.0)
    assert imb == pytest.approx((wb - wa) / (wb + wa), abs=1e-6)
    assert meta["saturated"] is False and meta["levels_used"] == 4
    assert meta["bid_weighted"] == pytest.approx(wb, rel=1e-5) and meta["ask_weighted"] == pytest.approx(wa, rel=1e-5)

    # Wide spread > max_bps still includes L1 bids[0]/asks[0]
    imb_w, meta_w = bi.compute_bps_band_imbalance_from_levels([(99.80, 30.0)], [(100.20, 10.0)], 100.0, max_bps=5.0)
    assert meta_w["saturated"] is False and meta_w["levels_used"] == 2
    assert imb_w == pytest.approx((99.80 * 30.0 - 100.20 * 10.0) / (99.80 * 30.0 + 100.20 * 10.0), abs=1e-6)
    assert bi.compute_bps_band_imbalance_from_levels([], [], 100.0)[0] == 0.0
    assert bi.compute_bps_band_imbalance_from_levels([], [], 100.0)[1]["saturated"] is True
    assert bi.compute_bps_band_imbalance_from_levels([(99.95, 10.0)], [], 100.0)[0] == 1.0
    assert bi.compute_bps_band_imbalance_from_levels([(99.95, 10.0)], [], 100.0)[1]["saturated"] is True

    # Uniform two-sided row -> exact 0.80, saturated=False
    uni_row = {"mid": 10.0, "spread_bps": 1.0, "bid_sz1": 9.0, "ask_sz1": 1.0,
               **{f"bid_n{b}": 90.0 for b in (2, 5, 10, 25, 50, 100)}, **{f"ask_n{b}": 10.0 for b in (2, 5, 10, 25, 50, 100)}}
    imb_u, meta_u = bi.compute_row_vol_weighted_imbalance(uni_row)
    assert imb_u == pytest.approx(0.80, abs=1e-9) and meta_u["saturated"] is False

    # Wide-tick DOGE/LINK-like row (corrupted one-sided n5/n10, two-sided L1 + n25..n100) -> desaturated
    wide_row = {"mid": 1.0, "spread_bps": 6.8, "bid_sz1": 453.0, "ask_sz1": 13790.0,
                "bid_n2": 0.0, "ask_n2": 0.0, "bid_n5": 0.0, "ask_n5": 200150.0, "bid_n10": 0.0, "ask_n10": 200150.0,
                "bid_n25": 150000.0, "ask_n25": 210000.0, "bid_n50": 320000.0, "ask_n50": 390000.0,
                "bid_n100": 600000.0, "ask_n100": 680000.0}
    imb_wt, meta_wt = bi.compute_row_vol_weighted_imbalance(wide_row)
    assert -0.999 < imb_wt < 0.0 and meta_wt["saturated"] is False

    # FIGHT-like row: all bands one-sided/zero, ONLY L1 two-sided
    fight_row = {"mid": 1.0, "spread_bps": 12.0, "bid_sz1": 453.0, "ask_sz1": 13790.0,
                 "bid_n2": 0.0, "ask_n2": 0.0, "bid_n5": 0.0, "ask_n5": 200150.0, "bid_n10": 0.0, "ask_n10": 200150.0,
                 "bid_n25": 0.0, "ask_n25": 200150.0, "bid_n50": 0.0, "ask_n50": 200150.0, "bid_n100": 0.0, "ask_n100": 0.0}
    imb_f, meta_f = bi.compute_row_vol_weighted_imbalance(fight_row, l1_fallback=True)
    assert abs(imb_f) < 0.999 and meta_f["saturated"] is False
    imb_fn, meta_fn = bi.compute_row_vol_weighted_imbalance(fight_row, l1_fallback=False)
    assert imb_fn == -1.0 and meta_fn["saturated"] is True

    # Genuine empty & one-sided books -> saturated=True
    imb_emp, meta_emp = bi.compute_row_vol_weighted_imbalance({"mid": 100.0, "bid_sz1": 0.0, "ask_sz1": 0.0})
    imb_bo, meta_bo = bi.compute_row_vol_weighted_imbalance({"mid": 100.0, "bid_sz1": 25.0, "ask_sz1": 0.0, "bid_n10": 2500.0, "ask_n10": 0.0})
    imb_ao, meta_ao = bi.compute_row_vol_weighted_imbalance({"mid": 100.0, "bid_sz1": 0.0, "ask_sz1": 25.0, "bid_n10": 0.0, "ask_n10": 2500.0})
    assert imb_emp == 0.0 and meta_emp["saturated"] is True
    assert imb_bo == 1.0 and meta_bo["saturated"] is True and imb_ao == -1.0 and meta_ao["saturated"] is True


def test_t6_collector_bitget_scale0_cascade_and_micro_reader(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(mc, "_BITGET_BACKOFF_UNTIL", {})
    monkeypatch.setattr(mc, "BINANCE_ONLY_SYMBOLS", set())
    calls: List[Dict[str, Any]] = []
    # mid = 9.999: scale1 (0.01 grid) puts bid 9.99 at 9.0 bps (>5 bps -> false zero!) and ask 10.00 at 1.0 bp;
    # scale0 (0.001 grid) with limit="max" has two-sided depth inside 5 bps and 10 bps.
    payloads = {
        "scale0": {"ts": "1760000400000", "bids": [["9.996", "100"], ["9.995", "120"], ["9.991", "150"], ["9.985", "200"]],
                   "asks": [["10.002", "90"], ["10.003", "110"], ["10.007", "140"], ["10.015", "200"]]},
        "scale1": {"ts": "1760000400000", "bids": [["9.99", "220"], ["9.98", "200"], ["9.97", "200"], ["9.93", "500"]],
                   "asks": [["10.00", "200"], ["10.01", "200"], ["10.02", "200"], ["10.07", "500"]]},
        "scale2": {"ts": "1760000400000", "bids": [["9.98", "400"], ["9.96", "400"], ["9.94", "400"], ["9.84", "800"]],
                   "asks": [["10.02", "400"], ["10.04", "400"], ["10.06", "400"], ["10.16", "800"]]},
    }

    def _fake_get_json(url: str, params: Dict[str, Any], timeout: int = 8, retries: int = 2) -> Dict[str, Any]:
        calls.append({"url": url, **dict(params)})
        assert "bitget" in url, f"Unexpected fallback URL: {url}"
        return {"data": payloads[params["precision"]]}

    monkeypatch.setattr(mc, "get_json", _fake_get_json)
    snap = mc.book_snapshot("DOGEUSDT")
    s0_calls = [c for c in calls if c.get("precision") == "scale0"]
    assert s0_calls and s0_calls[0].get("limit") == "max"
    assert snap[9] is not None and snap[9] > 0.0 and snap[10] is not None and snap[10] > 0.0
    assert snap[11] is not None and snap[11] > 0.0 and snap[12] is not None and snap[12] > 0.0
    assert snap[17] is not None and snap[17] > 0.0 and snap[18] is not None and snap[18] > 0.0

    db_path = str(tmp_path / "reader_micro.db")
    with closing(sqlite3.connect(db_path)) as con:
        con.executescript(mc.SCHEMA)
        _insert_book_row(con, BASE_TS - 4_000, "DOGEUSDT", mid=1.0, spread_bps=6.8, bid_sz1=453.0, ask_sz1=13790.0,
                         bid_n5=0.0, ask_n5=200150.0, bid_n10=0.0, ask_n10=200150.0, bid_n100=400000.0, ask_n100=500000.0)
        _insert_book_row(con, BASE_TS - 3_000, "EMPTYASK", mid=10.0, spread_bps=2.0, bid_sz1=0.0, ask_sz1=50.0,
                         bid_n5=0.0, ask_n5=500.0, bid_n10=0.0, ask_n10=500.0)
        con.commit()

    reader = MicrostructureReader(db_path)
    b_doge = reader.get_fresh_book("DOGEUSDT", now_ms=BASE_TS)
    b_one = reader.get_fresh_book("EMPTYASK", now_ms=BASE_TS)
    assert b_doge is not None and b_doge["book_imb_saturated"] is False and -0.999 < b_doge["book_imb_vw"] < 0.0
    assert b_one is not None and b_one["book_imb_saturated"] is True and b_one["book_imb_vw"] == -1.0


def test_t6_tape_reading_agent_desaturation_and_backward_compat(tmp_path, monkeypatch) -> None:
    db_path, now_ms = str(tmp_path / "tape_micro.db"), BASE_TS + 300_000
    with closing(sqlite3.connect(db_path)) as con:
        con.executescript(mc.SCHEMA)
        for sym in ("BTCUSDT", "ETHUSDT", "DOGEUSDT"):
            con.executemany("INSERT INTO tick_agg VALUES (?,?,?,?,?,?,?,?,0)",
                            [(now_ms - m * 60_000, sym, 12.0, 8.0, 12_000.0, 8_000.0, 40, 100.0) for m in range(1, 6)])
        _insert_book_row(con, now_ms - 5_000, "BTCUSDT", mid=60000.0, spread_bps=1.0, bid_sz1=1.0, ask_sz1=1.0,
                         bid_n10=900.0, ask_n10=100.0, bid_n50=500.0, ask_n50=500.0, bid_n100=1000.0, ask_n100=1000.0)
        _insert_book_row(con, now_ms - 5_000, "ETHUSDT", mid=3000.0, spread_bps=1.0, bid_sz1=1.0, ask_sz1=1.0,
                         bid_n10=600.0, ask_n10=400.0, bid_n50=500.0, ask_n50=500.0, bid_n100=1000.0, ask_n100=1000.0)
        _insert_book_row(con, now_ms - 5_000, "DOGEUSDT", mid=1.0, spread_bps=3.5, bid_sz1=453.0, ask_sz1=13790.0,
                         bid_n5=0.0, ask_n5=200150.0, bid_n10=0.0, ask_n10=200150.0,
                         bid_n50=220000.0, ask_n50=280000.0, bid_n100=450000.0, ask_n100=520000.0)
        con.commit()

    agent = TapeReadingAgent(db_path=db_path, covered_symbols={"BTCUSDT", "ETHUSDT", "DOGEUSDT"})
    r_btc, r_eth, r_doge = agent.evaluate("BTCUSDT", now_ms=now_ms), agent.evaluate("ETHUSDT", now_ms=now_ms), agent.evaluate("DOGEUSDT", now_ms=now_ms)
    assert r_btc["status"] == "OK" and r_btc["features"]["book_imb_10"] == pytest.approx(0.80, abs=1e-6)
    assert "book_imb_vw" in r_btc["features"] and not r_btc["features"].get("book_imb_desaturated", False)
    assert r_eth["status"] == "OK" and r_eth["features"]["book_imb_10"] == pytest.approx(0.20, abs=1e-6)
    f_doge = r_doge["features"]
    assert r_doge["status"] == "OK" and f_doge.get("book_imb_desaturated") is True
    assert "book_imb_vw" in f_doge and -0.999 < f_doge["book_imb_vw"] < 0.0
    assert f_doge["book_imb_10"] == pytest.approx(f_doge["book_imb_vw"], abs=1e-6)

    def _fake_urlopen(req, timeout=4.0):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        body = ({"bids": [["99.95", "30"], ["99.85", "20"]], "asks": [["100.05", "10"], ["100.15", "15"]]}
                if "/depth" in url else [{"p": "100.0", "q": "5.0", "T": now_ms - i * 1_000, "m": (i % 3 == 0)} for i in range(60)])
        resp = io.BytesIO(json.dumps(body).encode("utf-8"))
        resp.__enter__, resp.__exit__ = (lambda s=resp: s), (lambda *a: False)
        return resp

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    r_fb = agent._evaluate_live_binance_fallback("LINKUSDT", now_ms, "symbol_not_covered")
    assert r_fb["status"] == "OK" and "book_imb_vw" in r_fb["features"] and 0.0 < r_fb["features"]["book_imb_vw"] < 1.0


def test_t6_ml_features_v3_vw_imbalance_causality_and_parity(tmp_path) -> None:
    v3 = _v3()
    v3.clear_v3_cache()
    cache_db, micro_db = str(tmp_path / "c_v3.db"), str(tmp_path / "m_v3.db")
    df_eth, df_btc = _make_ohlcv(n=100, seed=21, base_px=200.0), _make_ohlcv(n=100, seed=22, base_px=60000.0)
    with closing(sqlite3.connect(cache_db)) as con:
        con.executescript("CREATE TABLE candles (symbol TEXT, timeframe TEXT, exchange TEXT, timestamp INTEGER,"
                          " open REAL, high REAL, low REAL, close REAL, volume REAL);"
                          "CREATE TABLE funding_rates (symbol TEXT, exchange TEXT, timestamp INTEGER, funding_rate REAL);"
                          "CREATE TABLE macro_daily_history (series_name TEXT, date_str TEXT, value REAL);")
        for sym, df in (("ETHUSDT", df_eth), ("BTCUSDT", df_btc)):
            con.executemany("INSERT INTO candles VALUES (?,?,?,?,?,?,?,?,?)",
                            [(sym, "15m", "binance", int(r.timestamp), float(r.open), float(r.high), float(r.low), float(r.close), float(r.volume))
                             for r in df.itertuples(index=False)])
        con.commit()

    k, k_stale = 70, 75
    close_k, close_stale = int(df_eth["timestamp"].iloc[k]) + 900_000, int(df_eth["timestamp"].iloc[k_stale]) + 900_000
    wide_kw = dict(mid=1.0, spread_bps=6.8, bid_sz1=453.0, ask_sz1=13790.0, bid_n5=0.0, ask_n5=200150.0, bid_n10=0.0, ask_n10=200150.0,
                   bid_n25=140000.0, ask_n25=210000.0, bid_n50=300000.0, ask_n50=380000.0, bid_n100=550000.0, ask_n100=650000.0)
    with closing(sqlite3.connect(micro_db)) as con:
        con.executescript(mc.SCHEMA)
        _insert_book_row(con, close_k - 5_000, "ETHUSDT", **wide_kw)
        _insert_book_row(con, close_k + 1_000, "ETHUSDT", mid=1.0, spread_bps=1.0, bid_sz1=9e6, ask_sz1=1.0,
                         bid_n5=9e6, ask_n5=1.0, bid_n10=9e6, ask_n10=1.0, bid_n100=9e6, ask_n100=1.0)
        _insert_book_row(con, close_stale - int((BOOK_MAX_AGE_S + 60.0) * 1000), "ETHUSDT", **wide_kw)
        con.commit()

    batch = v3.build_v3_features_batch(df_eth, "ETHUSDT", timeframe="15m", cache_db_path=cache_db, micro_db_path=micro_db)
    val_k = float(batch["imb_top5_vol_weighted"].iloc[k])
    assert float(batch["imb_top5_vol_weighted"].iloc[k_stale]) == 0.0
    assert -0.999 < val_k < 0.0
    exp_imb, _ = _bi().compute_row_vol_weighted_imbalance(wide_kw)
    assert val_k == pytest.approx(exp_imb, abs=1e-6)
    v3.clear_v3_cache()
    live = v3.enrich_v3_features_live("ETHUSDT", df_eth.iloc[: k + 1], "15m", cache_db, close_k, micro_db_path=micro_db)
    assert abs(val_k - float(live["imb_top5_vol_weighted"])) <= 1e-6


def test_t6_flow_manager_snapshot_ro_causality_and_fail_closed(tmp_path, monkeypatch) -> None:
    apm = _apm()
    assert apm.FLOW_INVERSION_REASON == "FLOW_THESIS_INVERSION"
    cfg = apm.FlowEarlyCutConfig()
    assert (cfg.confirm_ticks, cfg.min_hold_ms, cfg.min_tick_spacing_ms) == (2, 300_000, 60_000)
    assert (cfg.trigger_loss_r, cfg.allow_giveback_cut, cfg.giveback_mfe_r, cfg.giveback_max_r) == (-0.25, True, 0.50, 0.05)
    assert (cfg.skip_after_tp1, cfg.min_adverse_taker_5m, cfg.min_adverse_book_imb) == (True, 0.25, 0.10)
    assert (cfg.min_adverse_flow_score, cfg.min_adverse_taker_15m, cfg.min_5m_notional_usd, cfg.max_micro_age_s) == (0.25, 0.05, 25_000.0, 120.0)
    assert apm.FlowThesisInversionManager(micro_db_path=str(tmp_path / "missing.db")).read_flow_snapshot("ETHUSDT", BASE_TS).fresh is False

    db_path, now_ms = str(tmp_path / "flow_micro.db"), BASE_TS + 900_000
    _seed_flow_db(db_path, "ETHUSDT", now_ms, buy_n=10_000.0, sell_n=4_000.0, mid=1.0, spread_bps=6.8,
                  bid_sz1=453.0, ask_sz1=13790.0, bid_n5=0.0, ask_n5=200150.0, bid_n10=0.0, ask_n10=200150.0,
                  bid_n100=450000.0, ask_n100=520000.0)
    with closing(sqlite3.connect(db_path)) as con:
        con.execute("INSERT OR REPLACE INTO tick_agg VALUES (?,?,?,?,?,?,?,?,0)", (now_ms - 20_000, "ETHUSDT", 1.0, 9e4, 1.0, 9_000_000.0, 500, 100.0))
        con.execute("INSERT OR REPLACE INTO tick_agg VALUES (?,?,?,?,?,?,?,?,0)", (now_ms + 60_000, "ETHUSDT", 1.0, 9e4, 1.0, 9_000_000.0, 500, 100.0))
        _insert_book_row(con, now_ms + 5_000, "ETHUSDT", mid=1.0, spread_bps=1.0, bid_sz1=9e6, ask_sz1=1.0, bid_n5=9e6, ask_n5=1.0, bid_n100=9e6, ask_n100=1.0)
        con.commit()

    seen_conns: List[Tuple[str, bool, sqlite3.Connection]] = []
    real_sqlite_connect = sqlite3.connect

    def _spy_connect(database, *args, **kwargs):
        c = real_sqlite_connect(database, *args, **kwargs)
        seen_conns.append((str(database), bool(kwargs.get("uri", False)), c))
        return c

    monkeypatch.setattr(sqlite3, "connect", _spy_connect)
    mgr = apm.FlowThesisInversionManager(micro_db_path=db_path)
    snap = mgr.read_flow_snapshot("ETHUSDT", now_ms)
    monkeypatch.setattr(sqlite3, "connect", real_sqlite_connect)
    assert seen_conns and all("mode=ro" in u and uri for u, uri, _ in seen_conns)
    for _, _, conn_ro in seen_conns:
        with pytest.raises(sqlite3.ProgrammingError):
            conn_ro.execute("SELECT 1")

    assert snap.fresh is True and 56_000.0 <= snap.notional_5m_usd <= 70_000.0
    assert snap.taker_imb_5m == pytest.approx(6.0 / 14.0, abs=1e-6) and snap.taker_imb_15m == pytest.approx(6.0 / 14.0, abs=1e-6)
    assert -0.999 < snap.book_imb_vw < 0.0
    assert mgr.read_flow_snapshot("ETHUSDT", now_ms + 200_000).fresh is False

    unclosed_db = str(tmp_path / "unclosed_only.db")
    with closing(sqlite3.connect(unclosed_db)) as con:
        con.executescript(mc.SCHEMA)
        con.execute("INSERT INTO tick_agg VALUES (?,?,?,?,?,?,?,?,0)", (now_ms - 15_000, "SOLUSDT", 10.0, 50.0, 10_000.0, 50_000.0, 80, 100.0))
        _insert_book_row(con, now_ms - 2_000, "SOLUSDT", bid_n10=5000.0, ask_n10=5000.0)
        con.commit()
    assert apm.FlowThesisInversionManager(micro_db_path=unclosed_db).read_flow_snapshot("SOLUSDT", now_ms).fresh is False


def test_t6_flow_manager_state_machine_cuts_guards_and_pruning() -> None:
    apm = _apm()
    mgr, t0 = apm.FlowThesisInversionManager(), BASE_TS
    adv_sell = apm.FlowSnapshot(t0, -0.60, -0.30, -0.40, 80_000.0, 4.0, True)
    adv_buy = apm.FlowSnapshot(t0, 0.60, 0.30, 0.40, 80_000.0, 4.0, True)
    calm_snap = apm.FlowSnapshot(t0, 0.10, 0.05, 0.15, 80_000.0, 4.0, True)
    low_notional = apm.FlowSnapshot(t0, -0.70, -0.40, -0.50, 15_000.0, 4.0, True)
    stale_snap = apm.FlowSnapshot(t0, -0.70, -0.40, -0.50, 90_000.0, 180.0, False, "stale")

    assert mgr.evaluate_position("p1", "ETHUSDT", "LONG", 100.0, 98.0, 99.3, t0, t0 + 120_000, snapshot=adv_sell).consecutive_ticks == 0
    assert mgr.evaluate_position("p1", "ETHUSDT", "LONG", 100.0, 98.0, 99.3, t0, t0 + 360_000, tp1_hit=True, snapshot=adv_sell).consecutive_ticks == 0
    assert mgr.evaluate_position("p1", "ETHUSDT", "LONG", 100.0, 98.0, 97.8, t0, t0 + 360_000, snapshot=adv_sell).consecutive_ticks == 0
    assert mgr.evaluate_position("p1", "ETHUSDT", "LONG", 100.0, 98.0, 99.3, t0, t0 + 360_000, snapshot=stale_snap).consecutive_ticks == 0
    assert mgr.evaluate_position("p1", "ETHUSDT", "LONG", 100.0, 98.0, 99.3, t0, t0 + 360_000, snapshot=low_notional).consecutive_ticks == 0

    t1 = t0 + 360_000
    d1 = mgr.evaluate_position("p1", "ETHUSDT", "LONG", 100.0, 98.0, 99.4, t0, t1, snapshot=adv_sell)
    d_fast = mgr.evaluate_position("p1", "ETHUSDT", "LONG", 100.0, 98.0, 99.4, t0, t1 + 25_000, snapshot=adv_sell)
    d_rst = mgr.evaluate_position("p1", "ETHUSDT", "LONG", 100.0, 98.0, 99.4, t0, t1 + 65_000, snapshot=calm_snap)
    assert d1.should_cut is False and d1.consecutive_ticks == 1
    assert d_fast.should_cut is False and d_fast.consecutive_ticks == 1
    assert d_rst.should_cut is False and d_rst.consecutive_ticks == 0

    t2 = t1 + 130_000
    mgr.evaluate_position("p_win", "ETHUSDT", "LONG", 100.0, 98.0, 100.8, t0, t2, mfe_r=0.70, snapshot=adv_sell)
    d_win = mgr.evaluate_position("p_win", "ETHUSDT", "LONG", 100.0, 98.0, 100.8, t0, t2 + 60_000, mfe_r=0.70, snapshot=adv_sell)
    assert d_win.consecutive_ticks >= 2 and d_win.should_cut is False

    mgr.evaluate_position("p_cut", "ETHUSDT", "LONG", 100.0, 98.0, 99.4, t0, t2, snapshot=adv_sell)
    d_cut = mgr.evaluate_position("p_cut", "ETHUSDT", "LONG", 100.0, 98.0, 99.4, t0, t2 + 60_000, snapshot=adv_sell)
    assert d_cut.should_cut is True and d_cut.reason == "FLOW_THESIS_INVERSION" and d_cut.r_cur == pytest.approx(-0.30)

    mgr.evaluate_position("p_sh", "ETHUSDT", "SHORT", 100.0, 102.0, 100.6, t0, t2, snapshot=adv_buy)
    d_sh = mgr.evaluate_position("p_sh", "ETHUSDT", "SHORT", 100.0, 102.0, 100.6, t0, t2 + 60_000, snapshot=adv_buy)
    assert d_sh.should_cut is True and d_sh.reason == "FLOW_THESIS_INVERSION"

    mgr.evaluate_position("p_gb", "ETHUSDT", "LONG", 100.0, 98.0, 100.06, t0, t2, mfe_r=0.55, snapshot=adv_sell)
    d_gb = mgr.evaluate_position("p_gb", "ETHUSDT", "LONG", 100.0, 98.0, 100.06, t0, t2 + 60_000, mfe_r=0.55, snapshot=adv_sell)
    assert d_gb.should_cut is True and d_gb.reason == "FLOW_THESIS_INVERSION"

    mgr.evaluate_position("p_nogb", "ETHUSDT", "LONG", 100.0, 98.0, 100.06, t0, t2, mfe_r=0.30, snapshot=adv_sell)
    assert mgr.evaluate_position("p_nogb", "ETHUSDT", "LONG", 100.0, 98.0, 100.06, t0, t2 + 60_000, mfe_r=0.30, snapshot=adv_sell).should_cut is False

    mgr.evaluate_position("keep_id", "ETHUSDT", "LONG", 100.0, 98.0, 99.4, t0, t2, snapshot=adv_sell)
    mgr.evaluate_position("drop_id", "ETHUSDT", "LONG", 100.0, 98.0, 99.4, t0, t2, snapshot=adv_sell)
    mgr.prune_closed({"keep_id"})
    assert mgr.evaluate_position("drop_id", "ETHUSDT", "LONG", 100.0, 98.0, 99.4, t0, t2 + 60_000, snapshot=adv_sell).consecutive_ticks == 1
    mgr.clear_position("keep_id")
    assert mgr.evaluate_position("keep_id", "ETHUSDT", "LONG", 100.0, 98.0, 99.4, t0, t2 + 60_000, snapshot=adv_sell).consecutive_ticks == 1


def test_t6_paper_daemon_check_flow_early_cuts_disabled_vs_enabled(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(PaperTradingDaemon, "_scalp_ml15_paths", staticmethod(lambda: []))
    micro_db = str(tmp_path / "daemon_micro.db")
    loader = SimpleNamespace(get_candles=lambda *a, **k: pd.DataFrame())
    sig = TradeSignal(signal_id="s6", timestamp=BASE_TS, symbol="ETHUSDT", direction="BUY", entry_price=100.0,
                      stop_loss=98.0, take_profit=104.0, atr=1.0, confidence=0.90, consensus_score=0.85,
                      position_size=1e9, risk_dollars=1.0, rationale="wave_t6")

    def _build_daemon(enabled: bool, db_name: str) -> Tuple[PaperTradingDaemon, Any]:
        eng = PaperTradingEngine(db_path=str(tmp_path / db_name), restore=False,
                                 core=SimpleNamespace(llm_assistant=None, consensus_judge=None))
        d = PaperTradingDaemon(engine=eng, loader=loader, tape_agent=TapeReadingAgent(db_path=micro_db),
                               enable_realtime_monitor=False, use_scalp_squeeze_ml15=False,
                               enforce_gp_btc_macro=False, require_strict_tape_majors=False, enable_flow_early_cut=enabled)
        pos = eng.execute_scalp_signal(sig, 100.0, BASE_TS, sl_atr_mult=2.0, tp1_atr_mult=1.5, tp2_atr_mult=2.5, tp3_atr_mult=3.5, trail_atr_mult=0.8)
        assert pos is not None and pos.status == "OPEN"
        return d, pos

    d_off, pos_off = _build_daemon(False, "paper_off.db")
    assert d_off.flow_early_cut_mgr is not None
    t_entry = int(pos_off.entry_timestamp)
    adv_px = pos_off.entry_price - 0.60 * abs(pos_off.entry_price - pos_off.stop_loss)
    adv_bk = dict(mid=adv_px, spread_bps=2.0, bid_sz1=5.0, ask_sz1=25.0, bid_n10=2000.0, ask_n10=10000.0, bid_n50=4000.0, ask_n50=20000.0)
    for t_now in (t_entry + 360_000, t_entry + 430_000):
        _seed_flow_db(micro_db, "ETHUSDT", t_now, buy_n=3_000.0, sell_n=15_000.0, **adv_bk)
        assert d_off.check_flow_early_cuts(now_ms=t_now, prices={"ETHUSDT": adv_px}) == []
    assert d_off.engine.positions[pos_off.position_id].status == "OPEN"

    d_on, pos_on = _build_daemon(True, "paper_on.db")
    assert d_on.flow_early_cut_mgr.config == _apm().FlowEarlyCutConfig.conservative()
    t1 = int(pos_on.entry_timestamp) + 360_000
    _seed_flow_db(micro_db, "ETHUSDT", t1, buy_n=3_000.0, sell_n=15_000.0, **adv_bk)
    assert d_on.check_flow_early_cuts(now_ms=t1, prices={"ETHUSDT": adv_px}) == []
    assert d_on.check_flow_early_cuts(now_ms=t1 + 20_000, prices={"ETHUSDT": adv_px}) == []
    assert d_on.engine.positions[pos_on.position_id].status == "OPEN"

    t2 = t1 + 65_000
    _seed_flow_db(micro_db, "ETHUSDT", t2, buy_n=3_000.0, sell_n=15_000.0, **adv_bk)
    assert d_on.check_flow_early_cuts(now_ms=t2, prices={"ETHUSDT": adv_px}) == []
    assert d_on.engine.positions[pos_on.position_id].status == "OPEN"

    t3 = t2 + 65_000
    _seed_flow_db(micro_db, "ETHUSDT", t3, buy_n=3_000.0, sell_n=15_000.0, **adv_bk)
    cuts = d_on.check_flow_early_cuts(now_ms=t3, prices={"ETHUSDT": adv_px})
    assert len(cuts) == 1
    assert pos_on.status == "CLOSED" and pos_on.position_id not in d_on.engine.positions and any(p.position_id == pos_on.position_id for p in d_on.engine.closed_positions)
    assert d_on.engine.trade_history[-1].action == "FLOW_THESIS_INVERSION"
