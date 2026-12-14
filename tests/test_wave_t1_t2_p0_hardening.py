"""Independent Red-Phase test suite for Wave T1 + T2 P0 Hardening."""
from __future__ import annotations
import asyncio, datetime as _dt, math, os, sqlite3, sys, time
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence
from unittest.mock import AsyncMock
import numpy as np
import pandas as pd
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from agents import tape_reading_agent as tra  # noqa: E402
from agents.technical_agent import _DefaultMLEnsemble  # noqa: E402
from data import data_loader as dl_mod  # noqa: E402
from data.data_integrations import CandleData  # noqa: E402
from data.data_loader import DataLoader  # noqa: E402
from data.feature_engineering import FeatureEngineer  # noqa: E402
from data.live_context_enricher import LiveContextEnricher  # noqa: E402
import funding_carry as fc_mod  # noqa: E402
from funding_carry import FundingCarrySimulator  # noqa: E402
from scripts import microstructure_collector as mc  # noqa: E402
from scripts import run_paper_simulation as rps  # noqa: E402
from scripts.run_paper_simulation import PaperTradingDaemon  # noqa: E402
from signal_generator import TradeSignal  # noqa: E402
from smart_trade import PaperTradingEngine  # noqa: E402

def _fd_count() -> int:
    return len(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else 0

def _make_ohlcv(closes: Sequence[float], start_ts: int = 1_700_000_000_000, step_ms: int = 300_000, flat: bool = False) -> pd.DataFrame:
    c = np.asarray(closes, dtype=float)
    n = len(c)
    ts = start_ts + np.arange(n, dtype=np.int64) * step_ms
    if flat:
        o, h, l = c.copy(), c.copy(), c.copy()
    else:
        o = np.concatenate(([c[0]], c[:-1]))
        h = np.maximum(o, c) + np.maximum(0.05, np.abs(c) * 0.002)
        l = np.minimum(o, c) - np.maximum(0.05, np.abs(c) * 0.002)
    return pd.DataFrame({"timestamp": ts, "open": o, "high": h, "low": l, "close": c, "volume": np.full(n, 1000.0), "quote_volume": c * 1000.0})

def _seed_candles(loader: DataLoader, sym: str, tf: str, df: pd.DataFrame, ex: str = "binance") -> None:
    rows = [(ex.lower(), sym.upper(), tf.lower(), int(r.timestamp), float(r.open), float(r.high),
             float(r.low), float(r.close), float(r.volume), float(r.quote_volume)) for r in df.itertuples(index=False)]
    with loader._get_connection() as con:
        con.executemany(
            "INSERT OR REPLACE INTO candles (exchange, symbol, timeframe, timestamp, open, high, low, close, volume, quote_volume) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows,
        )
        con.commit()

def _init_micro_db(path: str) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.executescript(mc.SCHEMA)
    con.commit()
    return con

def _ins_book(con: sqlite3.Connection, ts: int, sym: str, mid: float = 1000.0, spread: float = 2.0, mdev: float = 0.0, bid: float = 50.0, ask: float = 50.0) -> None:
    con.execute("INSERT INTO book_features VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ts, sym, mid, spread, mdev, 1, 1, bid, ask, bid, ask, bid, ask, bid, ask, bid, ask, bid, ask))

def _ins_deriv(con: sqlite3.Connection, ts: int, sym: str, mk: float, ix: float, fr: float = 0.0001) -> None:
    con.execute("INSERT INTO derivs VALUES (?,?,?,?,?,?,?,?)", (ts, sym, fr, 1e6, mk, ix, mk, 1e8))

def _patch_clock(monkeypatch: pytest.MonkeyPatch, get_ms) -> None:
    class _SimDT(_dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return _dt.datetime.fromtimestamp(get_ms() / 1000.0, tz=tz or _dt.timezone.utc)
    monkeypatch.setattr(rps.time, "time", lambda: get_ms() / 1000.0)
    monkeypatch.setattr(dl_mod, "datetime", _SimDT)

def _dummy_core() -> Any:
    return SimpleNamespace(llm_assistant=None, consensus_judge=None)

def _make_lgbm_and_rf_mocks():
    class _Rec:
        def __init__(self):
            self.seen: List[pd.DataFrame] = []
        def predict_proba(self, X):
            self.seen.append(X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X))
            return np.array([[0.2, 0.6, 0.2]])
    return type("FakeLGBM", (_Rec,), {"__module__": "lightgbm.sklearn"})(), type("FakeRF", (_Rec,), {"__module__": "sklearn.ensemble._forest"})()

# --- T1: FeatureEngineer + LightGBM Native-NaN Parity ---

def test_t1_optional_structure_columns_and_flat_bb_pband() -> None:
    assert FeatureEngineer.OPTIONAL_STRUCTURE_COLUMNS == ("nearest_bsl", "nearest_ssl", "dist_resistance_pct", "dist_support_pct")
    out = FeatureEngineer.add_volatility_indicators(_make_ohlcv([100.0] * 60, flat=True))
    tail = out["bb_pband"].iloc[25:].to_numpy(dtype=float)
    assert np.all(np.isfinite(tail)) and np.allclose(tail, 0.5)

def test_t1_clean_features_no_drop_no_bleed_no_bfill() -> None:
    df = pd.DataFrame({
        "timestamp": np.arange(210, dtype=np.int64) * 300_000,
        "sma_200": [np.nan] * 199 + [100.0] * 11,
        "rsi_14": [50.0] * 205 + [np.inf, -np.inf, 55.0, 56.0, 57.0],
        "nearest_bsl": [105.0] * 202 + [np.nan] * 8,
        "nearest_ssl": [np.nan] * 205 + [95.0] * 5,
        "dist_resistance_pct": [0.05] * 202 + [np.nan] * 8,
        "dist_support_pct": [np.nan] * 205 + [0.04] * 5,
    })
    cleaned = FeatureEngineer.clean_features(df, drop_na=True)
    assert len(cleaned) == 11 and list(cleaned.index) == list(range(11))
    assert not cleaned.isna().any().any() and np.isfinite(cleaned.select_dtypes(include=[np.number]).to_numpy()).all()
    assert cleaned["nearest_bsl"].iloc[3] == 0.0 and cleaned["dist_resistance_pct"].iloc[3] == 0.0  # no ffill bleed
    assert cleaned["nearest_ssl"].iloc[0] == 0.0 and cleaned["dist_support_pct"].iloc[0] == 0.0     # no bfill leak
    short = pd.DataFrame({
        "timestamp": [1, 2, 3, 4], "sma_50": [10.0, np.nan, 12.0, np.nan],
        "nearest_bsl": [105.0, np.nan, np.nan, 110.0], "nearest_ssl": [np.nan, 95.0, np.nan, np.nan],
        "dist_resistance_pct": [0.05, np.nan, np.nan, 0.02], "dist_support_pct": [np.nan, 0.03, np.nan, np.nan],
    })
    sc = FeatureEngineer.clean_features(short, drop_na=True)
    assert len(sc) == 4 and sc["sma_50"].iloc[1] == 10.0 and sc["sma_50"].iloc[3] == 12.0
    assert sc["nearest_bsl"].iloc[1] == 0.0 and sc["nearest_ssl"].iloc[0] == 0.0
    assert sc["dist_resistance_pct"].iloc[1] == 0.0 and sc["dist_support_pct"].iloc[2] == 0.0
    kept = FeatureEngineer.clean_features(short, drop_na=False)
    assert len(kept) == 4 and not kept.isna().any().any() and kept["sma_50"].iloc[1] == 0.0 and kept["nearest_bsl"].iloc[1] == 0.0

def test_t1_compute_all_features_300bar_invariants_causality_and_sr_fail_open() -> None:
    osc = 100.0 + 4.0 * np.sin(np.linspace(0, 20 * np.pi, 285))
    cases = {
        "breakout": _make_ohlcv(np.concatenate([osc, np.linspace(106.0, 140.0, 15)])),
        "breakdown": _make_ohlcv(np.concatenate([osc, np.linspace(94.0, 60.0, 15)])),
        "mono_up": _make_ohlcv(np.linspace(100.0, 250.0, 300)),
        "mono_down": _make_ohlcv(np.linspace(250.0, 100.0, 300)),
        "flat": _make_ohlcv(np.full(300, 100.0), flat=True),
    }
    results: Dict[str, pd.DataFrame] = {}
    for name, df in cases.items():
        fdf = FeatureEngineer.compute_all_features(df, drop_na=True)
        results[name] = fdf
        assert len(fdf) == 101 and int(fdf["timestamp"].iloc[-1]) == int(df["timestamp"].iloc[-1]), name
        num = fdf.select_dtypes(include=[np.number]).to_numpy(dtype=float)
        assert not np.isnan(num).any() and np.isfinite(num).all(), name
    df_orig = cases["breakout"].copy()
    t_ts = int(df_orig["timestamp"].iloc[260])
    df_pert = df_orig.copy()
    df_pert.loc[261:, ["open", "high", "low", "close"]] *= 1.35
    f_pert = FeatureEngineer.compute_all_features(df_pert, drop_na=True)
    pd.testing.assert_frame_equal(
        results["breakout"][results["breakout"]["timestamp"] <= t_ts].reset_index(drop=True),
        f_pert[f_pert["timestamp"] <= t_ts].reset_index(drop=True),
    )
    last_bo = results["breakout"].iloc[-1]
    assert float(last_bo["nearest_bsl"]) == 0.0 and float(last_bo["dist_resistance_pct"]) == 0.0
    assert PaperTradingDaemon._directional_near_sr_blocked("BUY", last_bo) is None

def test_t1_lgbm_native_nan_parity_technical_and_scalp_ml15() -> None:
    fnames = ["rsi_14", "dist_resistance_pct", "dist_support_pct"]
    lgbm, rf = _make_lgbm_and_rf_mocks()
    ens = _DefaultMLEnsemble(models_with_features=[(lgbm, fnames), (rf, fnames)])
    ens.predict_proba({"rsi_14": 55.0, "nearest_bsl": 0.0, "nearest_ssl": -1.0, "dist_resistance_pct": 0.0, "dist_support_pct": 0.0})
    assert math.isnan(float(lgbm.seen[-1]["dist_resistance_pct"].iloc[0])) and math.isnan(float(lgbm.seen[-1]["dist_support_pct"].iloc[0]))
    assert float(rf.seen[-1]["dist_resistance_pct"].iloc[0]) == 0.0 and float(rf.seen[-1]["dist_support_pct"].iloc[0]) == 0.0
    ens.predict_proba({"rsi_14": 55.0, "nearest_bsl": 105.0, "nearest_ssl": float("nan"), "dist_resistance_pct": 0.05, "dist_support_pct": 0.0})
    assert float(lgbm.seen[-1]["dist_resistance_pct"].iloc[0]) == pytest.approx(0.05) and math.isnan(float(lgbm.seen[-1]["dist_support_pct"].iloc[0]))
    assert float(rf.seen[-1]["dist_resistance_pct"].iloc[0]) == pytest.approx(0.05) and float(rf.seen[-1]["dist_support_pct"].iloc[0]) == 0.0
    ens.predict_proba({"rsi_14": 55.0, "dist_resistance_pct": 0.03, "dist_support_pct": np.nan})
    assert float(lgbm.seen[-1]["dist_resistance_pct"].iloc[0]) == pytest.approx(0.03) and math.isnan(float(lgbm.seen[-1]["dist_support_pct"].iloc[0]))
    assert float(rf.seen[-1]["dist_resistance_pct"].iloc[0]) == pytest.approx(0.03) and float(rf.seen[-1]["dist_support_pct"].iloc[0]) == 0.0
    lgbm2, rf2 = _make_lgbm_and_rf_mocks()
    stub = PaperTradingDaemon.__new__(PaperTradingDaemon)
    stub.enable_live_context_enrichment = False
    stub._scalp_ml15_signature = PaperTradingDaemon._current_scalp_ml15_signature()
    stub._scalp_ml15_models = [{"model": lgbm2, "feature_names": fnames}, {"model": rf2, "feature_names": fnames}]
    assert stub._predict_scalp_ml15_probs({"rsi_14": 60.0, "nearest_bsl": 0.0, "nearest_ssl": 100.0, "dist_resistance_pct": 0.0, "dist_support_pct": 0.02}) is not None
    assert math.isnan(float(lgbm2.seen[-1]["dist_resistance_pct"].iloc[0])) and float(lgbm2.seen[-1]["dist_support_pct"].iloc[0]) == pytest.approx(0.02)
    assert float(rf2.seen[-1]["dist_resistance_pct"].iloc[0]) == 0.0 and float(rf2.seen[-1]["dist_support_pct"].iloc[0]) == pytest.approx(0.02)
    assert stub._predict_scalp_ml15_probs({"rsi_14": 60.0, "dist_resistance_pct": 0.04, "dist_support_pct": np.nan}) is not None
    assert float(lgbm2.seen[-1]["dist_resistance_pct"].iloc[0]) == pytest.approx(0.04) and math.isnan(float(lgbm2.seen[-1]["dist_support_pct"].iloc[0]))
    assert float(rf2.seen[-1]["dist_support_pct"].iloc[0]) == 0.0

# --- T2a: Active 4H Sync + Swing 4H Telemetry ---

def test_t2a_persist_resampled_4h_and_sync_4h_from_1h(tmp_path) -> None:
    loader = DataLoader(db_path=str(tmp_path / "cache.db"))
    base_4h, step_4h = 1_700_006_400_000, 14_400_000
    now_ms = base_4h + 4 * step_4h + 60_000
    df_4h = _make_ohlcv([100.0, 101.0, 102.0, 103.0, 104.0], start_ts=base_4h, step_ms=step_4h)
    assert loader.persist_resampled_4h("BTCUSDT", df_4h, exchange="binance", now_ms=now_ms) == 4
    assert loader.persist_resampled_4h("BTCUSDT", df_4h, exchange="binance", now_ms=now_ms + step_4h) == 1
    assert loader.persist_resampled_4h("BTCUSDT", df_4h, exchange="binance", now_ms=now_ms + step_4h) == 0
    df_1h = _make_ohlcv(np.linspace(50.0, 60.0, 20), start_ts=base_4h, step_ms=3_600_000)
    _seed_candles(loader, "SOLUSDT", "1h", df_1h, ex="binance")
    _seed_candles(loader, "ETHUSDT", "1h", df_1h, ex="bitget")
    sync_now = base_4h + 20 * 3_600_000 + 60_000
    res = loader.sync_4h_from_1h(["SOLUSDT", "ETHUSDT"], exchange="binance", now_ms=sync_now)
    assert res["SOLUSDT"] == 5 and res["ETHUSDT"] == 5
    res2 = loader.sync_4h_from_1h(["SOLUSDT", "ETHUSDT"], exchange="binance", now_ms=sync_now)
    assert res2["SOLUSDT"] == 0 and res2["ETHUSDT"] == 0

def test_t2a_get_candles_4h_self_heals_from_1h(tmp_path, monkeypatch) -> None:
    loader = DataLoader(db_path=str(tmp_path / "cache.db"))
    base_4h, step_4h = 1_700_006_400_000, 14_400_000
    now_ms = base_4h + 6 * step_4h + 30_000
    _patch_clock(monkeypatch, lambda: now_ms)
    _seed_candles(loader, "BTCUSDT", "1h", _make_ohlcv(np.linspace(100.0, 112.0, 24), start_ts=base_4h, step_ms=3_600_000))
    monkeypatch.setattr(loader.manager.binance, "get_klines", AsyncMock(side_effect=RuntimeError("offline")))
    df_4h = asyncio.run(loader.get_candles("BTCUSDT", timeframe="4h", limit=5, exchange="binance", force_refresh=False))
    assert len(df_4h) == 5 and int(df_4h["timestamp"].iloc[-1]) == base_4h + 5 * step_4h

def test_t2a_evaluate_swing_4h_persists_4h_and_records_meta_telemetry(tmp_path, monkeypatch) -> None:
    db_path = str(tmp_path / "swing4h.db")
    loader = DataLoader(db_path=db_path)
    base_4h, step_4h, n_4h = 1_700_006_400_000, 14_400_000, 210
    now_ms = base_4h + n_4h * step_4h + 60_000
    _patch_clock(monkeypatch, lambda: now_ms)
    closes_1h = np.array([100.0 + 0.8 * math.sin(i * 0.25) for i in range(n_4h * 4 - 4)] + [101.2, 102.0, 103.0, 104.5])
    _seed_candles(loader, "BTCUSDT", "1h", _make_ohlcv(closes_1h, start_ts=base_4h, step_ms=3_600_000))
    monkeypatch.setattr(loader.manager.binance, "get_klines", AsyncMock(return_value=[]))
    monkeypatch.setattr(loader.manager.bitget, "get_candles", AsyncMock(return_value=[]))
    persist_calls: List[int] = []
    orig_persist = loader.persist_resampled_4h
    monkeypatch.setattr(loader, "persist_resampled_4h", lambda *a, **kw: (persist_calls.append(1), orig_persist(*a, **kw))[1])
    eng = PaperTradingEngine(db_path=db_path, restore=False, core=_dummy_core())
    daemon = PaperTradingDaemon(engine=eng, loader=loader, enable_realtime_monitor=False, swing_4h_meta_mode="shadow")
    daemon.core_symbols, daemon.swing_4h_meta_sizer.train_symbols, daemon.enable_live_context_enrichment = ["BTCUSDT"], ("BTCUSDT",), False
    asyncio.run(daemon.evaluate_swing_4h_opportunities())
    calls_1 = len(persist_calls)
    asyncio.run(daemon.evaluate_swing_4h_opportunities())
    with loader._get_connection() as con:
        c4h = con.execute("SELECT COUNT(*) FROM candles WHERE symbol='BTCUSDT' AND timeframe='4h'").fetchone()[0]
        tel = con.execute("SELECT COUNT(*) FROM swing_4h_meta_telemetry WHERE symbol='BTCUSDT'").fetchone()[0]
    assert c4h >= 205 and tel > 0 and calls_1 >= 1 and len(persist_calls) == calls_1
    assert ("BTCUSDT", base_4h + (n_4h - 1) * step_4h) in daemon._synced_4h_bars

# --- T2b: Incremental Cache, Stale Guard Zero-False-Reject, Decoupled Sync ---

def test_t2b_data_loader_incremental_fetch_skip_delta_cold(tmp_path, monkeypatch) -> None:
    loader = DataLoader(db_path=str(tmp_path / "inc.db"))
    base, step = 1_700_000_100_000, 300_000
    now_ms = base + 60 * step + 30_000
    _patch_clock(monkeypatch, lambda: now_ms)
    calls: List[int] = []
    async def _fake_klines(symbol, timeframe, limit, market_type="futures"):
        calls.append(int(limit))
        return [CandleData(symbol=symbol, timeframe=timeframe, timestamp=base + 59 * step,
                           open=100.0, high=101.0, low=99.0, close=100.5, volume=10.0, quote_volume=1005.0)]
    monkeypatch.setattr(loader.manager.binance, "get_klines", _fake_klines)
    _seed_candles(loader, "BTCUSDT", "5m", _make_ohlcv([100.0] * 50, start_ts=base + 10 * step, step_ms=step))
    asyncio.run(loader.get_candles("BTCUSDT", "5m", limit=50, exchange="binance", force_refresh=False))
    assert calls == []
    _seed_candles(loader, "ETHUSDT", "5m", _make_ohlcv([200.0] * 50, start_ts=base + 6 * step, step_ms=step))
    asyncio.run(loader.get_candles("ETHUSDT", "5m", limit=50, exchange="binance", force_refresh=False))
    assert calls == [9]
    calls.clear()
    _seed_candles(loader, "SOLUSDT", "5m", _make_ohlcv([50.0] * 10, start_ts=base + 50 * step, step_ms=step))
    asyncio.run(loader.get_candles("SOLUSDT", "5m", limit=50, exchange="binance", force_refresh=False))
    asyncio.run(loader.get_candles("BTCUSDT", "5m", limit=50, exchange="binance", force_refresh=True))
    assert calls == [51, 51]

def test_t2b_stale_constants_and_multi_poll_zero_false_stale_vs_genuinely_stale(tmp_path, monkeypatch) -> None:
    assert (rps.GP_STALE_BAR_MAX_AGE_MS, rps.SCALP_STALE_BAR_MAX_AGE_MS, rps.SWING_4H_STALE_BAR_MAX_AGE_MS) == (120_000, 180_000, 900_000)
    db_path = str(tmp_path / "stale.db")
    loader = DataLoader(db_path=db_path)
    monkeypatch.setattr(loader.manager.binance, "get_klines", AsyncMock(return_value=[]))
    monkeypatch.setattr(loader.manager.bitget, "get_candles", AsyncMock(return_value=[]))
    t0 = 1_700_006_400_000
    _seed_candles(loader, "SOLUSDT", "5m", _make_ohlcv([100.0] * 230, start_ts=t0 - 220 * 300_000, step_ms=300_000))
    _seed_candles(loader, "SOLUSDT", "15m", _make_ohlcv([100.0] * 230, start_ts=t0 - 220 * 900_000, step_ms=900_000))
    _seed_candles(loader, "SOLUSDT", "1h", _make_ohlcv([100.0] * 840, start_ts=t0 - 840 * 3_600_000, step_ms=3_600_000))
    sim_ms = [t0 + 10_000]
    _patch_clock(monkeypatch, lambda: sim_ms[0])
    scanner = SimpleNamespace(scan_market=AsyncMock(return_value={"top_swings": [{"symbol": "SOLUSDT"}], "top_scalps": []}))
    eng = PaperTradingEngine(db_path=db_path, restore=False, core=_dummy_core())
    daemon = PaperTradingDaemon(engine=eng, loader=loader, golden_pot_agent=scanner, enable_realtime_monitor=False)
    daemon.core_symbols, daemon.scalp_symbols, daemon.enable_live_context_enrichment = ["SOLUSDT"], ["SOLUSDT"], False
    assert daemon.stale_bar_max_age_ms == 120_000
    for k in range(45):
        sim_ms[0] = t0 + 10_000 + k * 15_000
        asyncio.run(daemon.evaluate_golden_pot_opportunities())
        asyncio.run(daemon.evaluate_scalp_opportunities())
        if k in (0, 20, 44):
            asyncio.run(daemon.evaluate_swing_4h_opportunities())
    sim_ms[0] = t0 + 1_200_000
    asyncio.run(daemon.evaluate_swing_4h_opportunities())
    eng.funnel_flush()
    q_stale = "SELECT COALESCE(SUM(count), 0) FROM signal_funnel WHERE stage IN ('reject:stale_bar', 'reject:stale_candle')"
    with loader._get_connection() as con:
        assert con.execute(q_stale).fetchone()[0] == 0
    late_5m = t0 + 10 * 300_000
    _seed_candles(loader, "SOLUSDT", "5m", _make_ohlcv([100.0], start_ts=late_5m, step_ms=300_000))
    sim_ms[0] = late_5m + 300_000 + 250_000
    asyncio.run(daemon.evaluate_golden_pot_opportunities())
    eng.funnel_flush()
    with loader._get_connection() as con:
        assert con.execute(q_stale).fetchone()[0] >= 1

def test_t2b_sync_due_candles_once_returns_four_timeframes(tmp_path, monkeypatch) -> None:
    db_path = str(tmp_path / "sync.db")
    loader = DataLoader(db_path=db_path)
    monkeypatch.setattr(loader.manager.binance, "get_klines", AsyncMock(return_value=[]))
    monkeypatch.setattr(loader.manager.bitget, "get_candles", AsyncMock(return_value=[]))
    daemon = PaperTradingDaemon(engine=PaperTradingEngine(db_path=db_path, restore=False, core=_dummy_core()), loader=loader, enable_realtime_monitor=False)
    daemon.core_symbols, daemon.scalp_symbols = ["BTCUSDT"], ["BTCUSDT"]
    res = asyncio.run(daemon.sync_due_candles_once(now_ms=1_700_006_460_000))
    assert set(res.keys()) == {"5m", "15m", "1h", "4h", "1d"} and all(isinstance(v, int) and v >= 0 for v in res.values())

# --- T2c: Microstructure TTL, Pinning, Frozen Index Guard & Fail-Closed ---

def test_t2c_microstructure_reader_index_guard_and_fd_cleanup(tmp_path) -> None:
    from data import microstructure_reader as mr
    assert (mr.BOOK_MAX_AGE_S, mr.DERIVS_MAX_AGE_S, mr.INDEX_PRICE_STALE_TICKS) == (120.0, 180.0, 3)
    guard = mr.IndexPriceStaleGuard(stale_ticks_threshold=3)
    for _ in range(5):
        assert guard.observe("FLATUSDT", 100.0, 100.0) == (False, 0)
    for mk in (50000.0, 50010.0, 50020.0):
        assert guard.observe("BTCUSDT", mk, 50000.0)[0] is False
    is_s, n_t = guard.observe("BTCUSDT", 50030.0, 50000.0)
    assert is_s is True and n_t >= 3
    assert guard.observe("BTCUSDT", 50035.0, 50025.0) == (False, 0)
    assert guard.observe("BTCUSDT", 50035.0, None) == (True, 3) and guard.observe("BTCUSDT", 50035.0, 0.0) == (True, 3)
    guard.reset("BTCUSDT")
    assert mr.is_index_series_stale([(1, 100.0, 100.0), (2, 101.0, 100.0), (3, 102.0, 100.0), (4, 103.0, 100.0)], 3)[0] is True
    assert mr.is_index_series_stale([(1, 100.0, 100.0), (2, 101.0, 101.0), (3, 102.0, 102.0)], 3)[0] is False
    missing = mr.MicrostructureReader(str(tmp_path / "missing.db"))
    assert missing.get_fresh_book("BTCUSDT", 1_700_000_000_000) is None
    assert missing.get_fresh_derivs_and_basis("BTCUSDT", 1_700_000_000_000)["fresh"] is False
    db_path = str(tmp_path / "micro.db")
    con = _init_micro_db(db_path)
    now_ms = 1_700_000_500_000
    _ins_book(con, now_ms - 30_000, "BTCUSDT", mid=50000.0)
    _ins_book(con, now_ms + 60_000, "BTCUSDT", mid=99999.0)
    _ins_book(con, now_ms - 200_000, "OLDUSDT", mid=10.0)
    for i, mk in enumerate([50000.0, 50010.0, 50020.0, 50030.0]):
        _ins_deriv(con, now_ms - (40 - i * 10) * 1000, "BTCUSDT", mk, 50000.0)
    _ins_deriv(con, now_ms + 60_000, "BTCUSDT", 51000.0, 51000.0)
    for i, (mk, ix) in enumerate([(3000.0, 2999.0), (3005.0, 3004.0)]):
        _ins_deriv(con, now_ms - (20 - i * 10) * 1000, "ETHUSDT", mk, ix, fr=0.0002)
    con.commit()
    con.close()
    reader = mr.MicrostructureReader(db_path)
    bk = reader.get_fresh_book("BTCUSDT", now_ms)
    assert bk is not None and float(bk["mid"]) == 50000.0 and reader.get_fresh_book("OLDUSDT", now_ms) is None
    req = {"fresh", "basis_valid", "basis_bps", "funding_rate", "mark_price", "index_price", "index_stale_ticks", "age_s", "reason"}
    d_btc = reader.get_fresh_derivs_and_basis("BTCUSDT", now_ms)
    assert req.issubset(d_btc.keys()) and d_btc["fresh"] is True and d_btc["basis_valid"] is False
    assert d_btc["basis_bps"] is None and d_btc["reason"] == "stale_index_price"
    d_eth = reader.get_fresh_derivs_and_basis("ETHUSDT", now_ms)
    assert d_eth["fresh"] is True and d_eth["basis_valid"] is True and math.isfinite(d_eth["basis_bps"])
    fd0 = _fd_count()
    for _ in range(30):
        reader.get_fresh_book("BTCUSDT", now_ms)
        reader.get_fresh_derivs_and_basis("ETHUSDT", now_ms)
    assert _fd_count() - fd0 == 0

def test_t2c_collector_pinning_active_symbols_and_deriv_fallback(tmp_path) -> None:
    from data.microstructure_reader import IndexPriceStaleGuard
    assert (mc.DEFAULT_GP_TOP_N, mc.MAX_ACTIVE_SYMBOLS) == (6, 16)
    cache_db = str(tmp_path / "cache_pos.db")
    con = sqlite3.connect(cache_db)
    con.execute("CREATE TABLE paper_positions (position_id TEXT PRIMARY KEY, symbol TEXT, status TEXT)")
    con.executemany("INSERT INTO paper_positions VALUES (?,?,?)", [("p1", "OPEN1USDT", "OPEN"), ("p2", "open2usdt", "OPEN"), ("p3", "CLOSEDUSDT", "CLOSED")])
    con.commit()
    con.close()
    fd0 = _fd_count()
    assert set(mc.get_open_position_symbols(cache_db=cache_db)) == {"OPEN1USDT", "OPEN2USDT"} and _fd_count() - fd0 == 0
    opens = [f"OPEN{i}USDT" for i in range(6)]
    resolved = mc.resolve_active_symbols(
        base_symbols=[f"BASE{i}USDT" for i in range(10)], open_symbols=opens + ["base0usdt"],
        gp_symbols=[f"GP{i}USDT" for i in range(8)], max_active=16,
    )
    assert resolved[:6] == opens and len(resolved) == 16 and len(set(resolved)) == 16
    mcon = _init_micro_db(str(tmp_path / "m.db"))
    mc.sync_active_symbols_table(mcon, ["BTCUSDT", "OLDUSDT"], 1000)
    mc.sync_active_symbols_table(mcon, ["BTCUSDT", "NEWUSDT"], 2000)
    assert dict(mcon.execute("SELECT symbol, updated_at FROM active_symbols").fetchall()) == {"BTCUSDT": 2000, "NEWUSDT": 2000}
    mcon.close()
    bn_calls: List[str] = []
    def _bn_ok(s):
        bn_calls.append(s)
        return (1000, s, 0.0001, 100.0, 103.0, 102.5, 103.0, 1e6)
    g1, m1 = IndexPriceStaleGuard(3), iter([100.0, 101.0, 102.0, 103.0])
    r1 = [mc.collect_deriv_row("XRPUSDT", g1, bitget_fn=lambda s: (1000, s, 0.0001, 100.0, next(m1), 100.0, 101.0, 1e6), binance_fn=_bn_ok) for _ in range(4)]
    assert len(bn_calls) >= 1 and any(r[5] == pytest.approx(102.5) for r in r1)
    g2, m2 = IndexPriceStaleGuard(3), iter([100.0, 101.0, 102.0, 103.0])
    r2 = [mc.collect_deriv_row("ADAUSDT", g2, bitget_fn=lambda s: (1000, s, 0.0001, 100.0, next(m2), 100.0, 101.0, 1e6),
                               binance_fn=lambda s: (1000, s, 0.0001, 100.0, 103.0, 100.0, 103.0, 1e6)) for _ in range(4)]
    assert r2[-1][5] is None

def test_t2c_tape_agent_book_window_filter_and_covered_prune(tmp_path) -> None:
    db_path = str(tmp_path / "tape.db")
    con = _init_micro_db(db_path)
    now_ms = 1_700_000_500_000
    for i in range(5):
        con.execute("INSERT INTO tick_agg VALUES (?,?,?,?,?,?,?,?,?)", (now_ms - (i + 1) * 60_000, "BTCUSDT", 50.0, 10.0, 50000.0, 10000.0, 50, 1000.0, 0))
    _ins_book(con, now_ms - 10_000, "BTCUSDT", mdev=2.0, bid=90.0, ask=10.0)
    _ins_book(con, now_ms - 200_000, "BTCUSDT", mdev=-10.0, bid=10.0, ask=90.0)
    _ins_book(con, now_ms - 200_000, "ETHUSDT")
    con.executemany("INSERT INTO active_symbols VALUES (?,?)", [("FRESHUSDT", now_ms - 60_000), ("OLDUSDT", now_ms - 400_000)])
    con.commit()
    con.close()
    agent = tra.TapeReadingAgent(db_path=db_path)
    res = agent.evaluate("BTCUSDT", "BUY", now_ms=now_ms)
    assert res["status"] == "OK" and res["features"]["book_imb_10"] == pytest.approx(0.8) and res["features"]["microprice_dev"] == pytest.approx(2.0)
    stale_res = agent.evaluate("ETHUSDT", "BUY", now_ms=now_ms)
    assert stale_res["status"] == "UNAVAILABLE" and stale_res["reason"] == "book_stale"
    agent.add_covered_symbol("MANUALUSDT")
    agent.refresh_covered_symbols_from_db(now_ms=now_ms)
    assert {"BTCUSDT", "ETHUSDT", "SOLUSDT", "MANUALUSDT", "FRESHUSDT"}.issubset(agent.covered_symbols) and "OLDUSDT" not in agent.covered_symbols
    con2 = sqlite3.connect(db_path)
    con2.execute("DELETE FROM active_symbols WHERE symbol='FRESHUSDT'")
    con2.commit()
    con2.close()
    agent.refresh_covered_symbols_from_db(now_ms=now_ms + 1000)
    assert "FRESHUSDT" not in agent.covered_symbols and {"MANUALUSDT", "BTCUSDT"}.issubset(agent.covered_symbols)

def test_t2c_funding_carry_validation_enricher_basis_and_flask_ages(tmp_path, monkeypatch) -> None:
    import flask_interface as fi
    now_ms = int(time.time() * 1000)
    fresh_bk = {"ts_ms": now_ms - 20_000, "age_s": 20.0, "mid": 50000.0, "spread_bps": 2.0}
    stale_bk = {"ts_ms": now_ms - 180_000, "age_s": 180.0, "mid": 50000.0, "spread_bps": 2.0}
    fresh_dv = {"ts_ms": now_ms - 20_000, "age_s": 20.0, "fresh": True, "basis_valid": True, "basis_bps": 5.0,
                "funding_rate": 0.0002, "mark_price": 50025.0, "index_price": 50000.0, "index_stale_ticks": 0, "reason": "ok"}
    frozen_dv = {**fresh_dv, "basis_valid": False, "basis_bps": None, "index_stale_ticks": 3, "reason": "stale_index_price"}
    stale_dv = {**fresh_dv, "ts_ms": now_ms - 250_000, "age_s": 250.0, "fresh": False}
    for fn in (fc_mod.validate_live_carry_snapshot, FundingCarrySimulator.validate_live_carry_snapshot):
        assert fn(fresh_dv, fresh_bk, now_ms=now_ms)[0] is True
        for dv, bk in ((fresh_dv, None), (fresh_dv, stale_bk), (None, fresh_bk), (stale_dv, fresh_bk), (frozen_dv, fresh_bk)):
            assert fn(dv, bk, now_ms=now_ms)[0] is False
    micro_db, cache_db = str(tmp_path / "micro_e.db"), str(tmp_path / "cache_e.db")
    sqlite3.connect(cache_db).close()
    con = _init_micro_db(micro_db)
    for i, mk in enumerate([50000.0, 50010.0, 50020.0, 50030.0]):
        _ins_deriv(con, now_ms - (40 - i * 10) * 1000, "BTCUSDT", mk, 50000.0)
    for i, (mk, ix) in enumerate([(3000.0, 2998.0), (3010.0, 3005.0)]):
        _ins_deriv(con, now_ms - (20 - i * 10) * 1000, "ETHUSDT", mk, ix)
    _ins_book(con, now_ms - 20_000, "ETHUSDT", mid=3010.0)
    _ins_book(con, now_ms - 200_000, "OLDUSDT", mid=10.0)
    con.commit()
    con.close()
    enricher = LiveContextEnricher(cache_db_path=cache_db, micro_db_path=micro_db)
    ctx_frozen = enricher.enrich("BTCUSDT", {}, None, now_ms)
    assert ctx_frozen.get("micro_basis_valid") is False and ctx_frozen.get("micro_basis_bps") is None
    ctx_ok = enricher.enrich("ETHUSDT", {}, None, now_ms)
    assert ctx_ok.get("micro_basis_valid") is True and math.isfinite(float(ctx_ok["micro_basis_bps"]))
    monkeypatch.setattr(fi, "MICRO_DB_PATH", micro_db)
    assert fi.get_tape_data_ages("NOPEUSDT")["book_stale"] is True
    ages_ok, ages_old = fi.get_tape_data_ages("ETHUSDT"), fi.get_tape_data_ages("OLDUSDT")
    assert ages_ok["book_age_s"] is not None and ages_ok["book_age_s"] <= 120.0 and ages_ok["book_stale"] is False
    assert ages_old["book_age_s"] is not None and ages_old["book_age_s"] > 120.0 and ages_old["book_stale"] is True

def test_t2c_flow_gate_gp_and_carry_fail_closed_default(tmp_path) -> None:
    db_path = str(tmp_path / "fg.db")
    loader = DataLoader(db_path=db_path)
    unavail = SimpleNamespace(db_path=str(tmp_path / "no.db"), evaluate=lambda s, d, now_ms=None: {"vote": "HOLD", "status": "UNAVAILABLE", "reason": "book_stale", "features": {}})
    eng = PaperTradingEngine(db_path=db_path, restore=False, core=_dummy_core())
    d_real = PaperTradingDaemon(engine=eng, loader=loader, tape_agent=unavail, enable_realtime_monitor=False)
    assert d_real.allow_gp_unavailable_fallback is False
    assert PaperTradingDaemon(engine=eng, loader=SimpleNamespace(), tape_agent=unavail, enable_realtime_monitor=False).allow_gp_unavailable_fallback is True
    assert PaperTradingDaemon(engine=eng, loader=SimpleNamespace(), tape_agent=unavail, enable_realtime_monitor=False, allow_gp_unavailable_fallback=False).allow_gp_unavailable_fallback is False
    sig = TradeSignal(signal_id="s1", timestamp=1_700_000_000_000, symbol="SOLUSDT", direction="BUY", entry_price=100.0,
                      stop_loss=98.0, take_profit=106.0, atr=1.0, confidence=0.8, consensus_score=0.8, position_size=1000.0, risk_dollars=20.0, rationale="test")
    assert d_real._flow_gate("GOLDEN_POT", "SOLUSDT", "BUY", sig, 3.0, 100.0, 1.0, bar_ts=1000) is False
    assert d_real._flow_gate("FUNDING_CARRY", "SOLUSDT", "BUY", sig, 1.0, 100.0, 1.0, bar_ts=2000) is False
    counts = eng.flow_gate_counts()
    assert counts["BLOCKED"] == 2 and counts["UNAVAILABLE_PASSED"] == 0
