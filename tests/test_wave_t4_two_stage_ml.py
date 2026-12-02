"""Independent TDD RED-phase test suite for Wave T4 (T4a v3 Features, T4b 2-Stage ML, T4c 15m Retrain & Integration)."""
from __future__ import annotations

import asyncio, importlib, inspect, os, sqlite3, sys
from contextlib import closing
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import model_trainer as mt  # noqa: E402
from agents.tape_reading_agent import TapeReadingAgent  # noqa: E402
from agents.technical_agent import _DefaultMLEnsemble, _disable_estimator_parallelism  # noqa: E402
from learning_tracker import ModelEvolutionManager  # noqa: E402
from scripts import microstructure_collector as mc  # noqa: E402
from scripts import train_15m_scalp_models as t15  # noqa: E402
from scripts.run_paper_simulation import PaperTradingDaemon  # noqa: E402
from smart_trade import PaperTradingEngine  # noqa: E402

RAW_KEYS = ("y_true", "y_pred", "y_proba", "test_indices")
DEAD_FEATS = frozenset({"ob_spread", "ob_imbalance", "macro_cpi", "macro_fedfunds", "macro_sp500"})
V3_MICRO_CROSS = {
    "has_overhead_bsl", "has_underlying_ssl", "ret_rel_btc_15m", "ret_rel_btc_1h", "ret_rel_btc_4h",
    "btc_beta_rolling_24h", "rs_rank_universe", "cvd_5m_z", "cvd_15m_z", "cvd_60m_z", "btc_cvd_15m_z",
    "taker_buy_ratio_5m", "taker_buy_ratio_15m", "oi_delta_1h", "basis_bps_fresh", "imb_top5_vol_weighted",
    "liq_imbalance_15m",
}
WF_KEYS = {
    "coverage_pct", "emitted_signals_count", "samples_evaluated", "brier_score", "brier_climatology",
    "brier_skill_score", "net_expectancy_r", "profit_factor_oos", "win_rate_oos", "max_drawdown_r",
    "ece", "log_loss", "roc_auc", "meta_threshold", "fold_details", "gate_passed",
}
BASE_TS = 1_760_000_400_000  # Exact 1h & 15m boundary


def _v3(): return importlib.import_module("data.ml_features_v3")
def _ts_mod(): return importlib.import_module("ml_two_stage")


def _make_ohlcv(n: int = 600, tf_ms: int = 900_000, seed: int = 7, base_px: float = 100.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = BASE_TS + np.arange(n, dtype=np.int64) * tf_ms
    close = base_px * np.exp(np.cumsum(rng.normal(0.0, 0.006, n) + 0.004 * np.sin(np.linspace(0.0, 24.0 * np.pi, n))))
    open_ = np.concatenate(([base_px], close[:-1]))
    span = np.abs(rng.normal(0.004, 0.002, n)) + 0.002
    return pd.DataFrame({"timestamp": ts, "open": open_, "high": np.maximum(open_, close) * (1.0 + span),
                         "low": np.minimum(open_, close) * (1.0 - span), "close": close, "volume": rng.uniform(500.0, 5000.0, n)})


def _make_cache_db(path: str, symbols: Tuple[str, ...], tf: str = "15m", n: int = 580) -> Dict[str, pd.DataFrame]:
    tf_ms = 900_000 if tf == "15m" else 3_600_000
    dfs: Dict[str, pd.DataFrame] = {}
    with closing(sqlite3.connect(path)) as con:
        con.executescript(
            "CREATE TABLE IF NOT EXISTS candles (symbol TEXT, timeframe TEXT, exchange TEXT, timestamp INTEGER,"
            " open REAL, high REAL, low REAL, close REAL, volume REAL);"
            "CREATE TABLE IF NOT EXISTS funding_rates (symbol TEXT, exchange TEXT, timestamp INTEGER, funding_rate REAL);"
            "CREATE TABLE IF NOT EXISTS macro_daily_history (series_name TEXT, date_str TEXT, value REAL);"
        )
        for idx, sym in enumerate(symbols):
            df = _make_ohlcv(n=n, tf_ms=tf_ms, seed=11 + idx, base_px=100.0 * (idx + 1))
            dfs[sym] = df
            con.executemany("INSERT INTO candles VALUES (?,?,?,?,?,?,?,?,?)",
                            [(sym, tf, "binance", int(r.timestamp), float(r.open), float(r.high), float(r.low), float(r.close), float(r.volume)) for r in df.itertuples(index=False)])
            if tf == "15m":
                df1h = _make_ohlcv(n=max(80, n // 4 + 24), tf_ms=3_600_000, seed=51 + idx, base_px=100.0 * (idx + 1))
                df1h["timestamp"] = BASE_TS - 24 * 3_600_000 + np.arange(len(df1h), dtype=np.int64) * 3_600_000
                con.executemany("INSERT INTO candles VALUES (?,?,?,?,?,?,?,?,?)",
                                [(sym, "1h", "binance", int(r.timestamp), float(r.open), float(r.high), float(r.low), float(r.close), float(r.volume)) for r in df1h.itertuples(index=False)])
            f_ts = np.arange(BASE_TS - 20 * 28_800_000, BASE_TS + n * tf_ms, 28_800_000, dtype=np.int64)
            con.executemany("INSERT INTO funding_rates VALUES (?,?,?,?)", [(sym, "binance", int(t), 0.0001) for t in f_ts])
        dates = pd.date_range("2025-09-01", periods=60, freq="D").strftime("%Y-%m-%d")
        for sname, val in (("DXY", 103.0), ("VIX", 18.0), ("SP500", 5200.0), ("FEAR_AND_GREED", 55.0), ("STABLECOIN_MCAP", 1.6e11)):
            con.executemany("INSERT INTO macro_daily_history VALUES (?,?,?)", [(sname, d, val + i * 0.1) for i, d in enumerate(dates)])
        con.commit()
    return dfs


def _populate_micro_db(path: str, ts_15m: np.ndarray, frozen_from_idx: Optional[int] = None) -> None:
    with closing(sqlite3.connect(path)) as con:
        con.executescript(mc.SCHEMA)
        for i, open_ts in enumerate(ts_15m):
            close_ts = int(open_ts) + 900_000
            for sym, sc in (("ETHUSDT", 1.0), ("BTCUSDT", 2.0)):
                con.executemany("INSERT OR REPLACE INTO tick_agg VALUES (?,?,?,?,?,?,?,?,0)",
                                [(int(open_ts) + m * 60_000, sym, 10.0, 9.0, (1200.0 + 40.0 * ((i + m) % 7)) * sc,
                                  (1000.0 + 25.0 * ((i + m) % 5)) * sc, 40, 100.0) for m in range(15)])
                con.execute("INSERT OR REPLACE INTO book_features VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (close_ts - 5_000, sym, 200.0, 1.2, 0.1, 20.0, 10.0, 40.0, 20.0, 90.0 + i, 50.0, 120.0, 80.0, 150.0, 120.0, 200.0, 180.0, 250.0, 240.0))
                for step in range(4):
                    frz = frozen_from_idx is not None and i >= frozen_from_idx
                    idx_px = 200.0 if frz else (200.0 + i * 0.5 + step * 0.05)
                    mk_px = idx_px * 1.005 + (step * 0.1 if frz else 0.0)
                    con.execute("INSERT OR REPLACE INTO derivs VALUES (?,?,?,?,?,?,?,?)",
                                (close_ts - (4 - step) * 15_000, sym, 0.0001, 1e6 + (i * 4 + step) * 5e3, mk_px, idx_px, mk_px, 1e8))
                con.execute("INSERT OR REPLACE INTO liquidations VALUES (?,?,?,?,?,?)", (close_ts - 30_000, sym, "SELL", 200.0, 2.0, 400.0 + 10.0 * i))
                con.execute("INSERT OR REPLACE INTO liquidations VALUES (?,?,?,?,?,?)", (close_ts - 20_000, sym, "BUY", 200.0, 1.0, 200.0 + 5.0 * i))
        con.commit()


def _make_two_stage_data(n: int = 620, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    ts = BASE_TS + np.arange(n, dtype=np.int64) * 3_600_000
    sig, qual, f3 = rng.normal(0.0, 1.0, n), rng.normal(0.0, 1.0, n), rng.normal(0.0, 1.0, n)
    step_ret = 0.004 * np.tanh(sig) + 0.003 * np.tanh(qual) * np.sign(sig) + rng.normal(0.0, 0.005, n)
    close = 100.0 * np.exp(np.cumsum(step_ret))
    open_ = np.concatenate(([100.0], close[:-1]))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.004, 0.002, n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.004, 0.002, n)))
    atr = pd.Series(high - low).rolling(14, min_periods=1).mean().clip(lower=0.25).to_numpy()
    dist_res = np.where(np.arange(n) % 5 == 0, np.nan, np.abs(rng.normal(0.015, 0.005, n)))
    X = pd.DataFrame({"sig": sig, "qual": qual, "f3": f3, "dist_resistance_pct": dist_res, "dist_support_pct": np.abs(f3) * 0.01})
    df_ohlcv = pd.DataFrame({"timestamp": ts, "open": open_, "high": high, "low": low, "close": close, "atr_14": atr})
    return X, df_ohlcv, ts, np.where(np.arange(n) % 2 == 0, "BTCUSDT", "ETHUSDT")


def test_t4a_dead_features_regularization_and_slim_joblib(tmp_path) -> None:
    assert hasattr(mt, "DEAD_ML_FEATURES") and mt.DEAD_ML_FEATURES == DEAD_FEATS
    df = _make_ohlcv(n=420, tf_ms=3_600_000, seed=19)
    df["atr_14"] = (df["high"] - df["low"]).rolling(14, min_periods=1).mean().clip(lower=0.1)
    df["rsi_14"] = 50.0 + np.sin(np.arange(len(df))) * 20.0
    df["log_returns"] = np.log(df["close"] / df["close"].shift(1)).fillna(0.0)
    for dead in DEAD_FEATS:
        df[dead] = 0.0

    lgb_tr = mt.ModelTrainer(model_type="lgbm", horizon=5, models_dir=str(tmp_path), n_jobs=2)
    rf_tr = mt.ModelTrainer(model_type="rf", horizon=5, models_dir=str(tmp_path), n_jobs=2)
    X_prep, y_prep = lgb_tr.prepare_dataset(df, feature_columns=None)
    assert DEAD_FEATS.isdisjoint(X_prep.columns) and "timestamp" not in X_prep.columns and "target" not in X_prep.columns
    assert {"rsi_14", "log_returns"}.issubset(X_prep.columns) and len(X_prep) == len(y_prep)

    lp = lgb_tr._build_estimator(random_state=42).get_params()
    for k, exp in (("max_depth", 4), ("num_leaves", 15), ("min_child_samples", 100), ("colsample_bytree", 0.6),
                   ("subsample", 0.7), ("subsample_freq", 1), ("reg_alpha", 1.0), ("reg_lambda", 5.0), ("learning_rate", 0.03)):
        assert lp[k] == pytest.approx(exp), f"lgbm {k}={lp[k]} != {exp}"
    rp = rf_tr._build_estimator(random_state=42).get_params()
    assert rp["n_estimators"] == 300 and rp["max_depth"] == 8 and rp["min_samples_leaf"] == 50 and rp["max_features"] == "sqrt"

    ts = df.loc[X_prep.index, "timestamp"].to_numpy(dtype=np.int64)
    wf = lgb_tr.train_walk_forward(X_prep, y_prep, n_splits=3, timestamps=ts)
    for k in RAW_KEYS:
        assert k in wf
    lgb_tr.train_full_model(X_prep, y_prep, save_name="slim_lgbm.joblib", timestamps=ts, precomputed_eval_metrics=wf)
    loaded = mt.ModelTrainer.load_model(str(tmp_path / "slim_lgbm.joblib"))
    for k in RAW_KEYS:
        assert k not in loaded["metrics"]
    assert loaded["metrics"]["samples_evaluated"] == wf["samples_evaluated"]


def test_t4a_v3_schema_bundle_native_nan_and_frozen_index(tmp_path) -> None:
    v3 = _v3()
    getattr(v3, "clear_v3_cache", lambda: None)()
    assert V3_MICRO_CROSS.issubset(set(v3.V3_MICRO_CROSS_COLUMNS))
    assert V3_MICRO_CROSS.issubset(set(v3.V3_FEATURE_COLUMNS)) and DEAD_FEATS.isdisjoint(set(v3.V3_FEATURE_COLUMNS))
    assert v3.is_v3_feature_bundle({"feature_pipeline": "ml_features_v3"}) is True
    assert v3.is_v3_feature_bundle({"schema_version": "3.0"}) is True
    assert v3.is_v3_feature_bundle({"feature_names": list(v3.V3_FEATURE_COLUMNS)}) is True
    assert v3.is_v3_feature_bundle(SimpleNamespace(feature_names_in_=np.array(v3.V3_FEATURE_COLUMNS))) is True
    assert v3.is_v3_feature_bundle(None) is False
    assert v3.is_v3_feature_bundle({"feature_pipeline": "ml_features_v2", "feature_names": ["rsi_14", "btc_ret_6h"]}) is False

    df_up = _make_ohlcv(n=260, tf_ms=900_000, seed=3)
    df_up.loc[220:, "close"] = float(df_up["high"].max()) * np.linspace(1.0, 2.5, 40)
    df_up.loc[220:, "open"] = df_up.loc[220:, "close"] * 0.999
    df_up.loc[220:, "high"] = df_up.loc[220:, "close"] * 1.002
    df_up.loc[220:, "low"] = df_up.loc[220:, "close"] * 0.998
    f_up = v3.build_v3_features_batch(df_up, "ETHUSDT", timeframe="15m", cache_db_path=None, micro_db_path=None)
    assert f_up["has_overhead_bsl"].iloc[-1] == 0.0 and np.isnan(f_up["dist_resistance_pct"].iloc[-1])

    df_dn = _make_ohlcv(n=260, tf_ms=900_000, seed=4)
    df_dn.loc[220:, "close"] = float(df_dn["low"].min()) * np.linspace(1.0, 0.35, 40)
    df_dn.loc[220:, "open"] = df_dn.loc[220:, "close"] * 1.001
    df_dn.loc[220:, "high"] = df_dn.loc[220:, "close"] * 1.002
    df_dn.loc[220:, "low"] = df_dn.loc[220:, "close"] * 0.998
    f_dn = v3.build_v3_features_batch(df_dn, "ETHUSDT", timeframe="15m", cache_db_path=None, micro_db_path=None)
    assert f_dn["has_underlying_ssl"].iloc[-1] == 0.0 and np.isnan(f_dn["dist_support_pct"].iloc[-1])

    non_sr = [c for c in v3.V3_FEATURE_COLUMNS if c not in ("dist_resistance_pct", "dist_support_pct")]
    assert np.all(np.isfinite(f_up[non_sr].to_numpy(dtype=np.float64)))
    assert np.all(np.isfinite(f_dn[non_sr].to_numpy(dtype=np.float64)))

    cache_db, micro_db = str(tmp_path / "c_frz.db"), str(tmp_path / "m_frz.db")
    dfs = _make_cache_db(cache_db, ("BTCUSDT", "ETHUSDT"), tf="15m", n=120)
    _populate_micro_db(micro_db, dfs["ETHUSDT"]["timestamp"].to_numpy(dtype=np.int64), frozen_from_idx=90)
    f_frz = v3.build_v3_features_batch(dfs["ETHUSDT"], "ETHUSDT", timeframe="15m", cache_db_path=cache_db, micro_db_path=micro_db)
    assert abs(float(f_frz["basis_bps_fresh"].iloc[70])) > 10.0
    assert float(f_frz["basis_bps_fresh"].iloc[100]) == 0.0


def test_t4a_v3_zero_lookahead_and_live_batch_parity(tmp_path) -> None:
    v3 = _v3()
    getattr(v3, "clear_v3_cache", lambda: None)()
    c1, m1, c2, m2 = str(tmp_path / "c1.db"), str(tmp_path / "m1.db"), str(tmp_path / "c2.db"), str(tmp_path / "m2.db")
    dfs1 = _make_cache_db(c1, ("BTCUSDT", "ETHUSDT", "SOLUSDT"), tf="15m", n=120)
    _populate_micro_db(m1, dfs1["ETHUSDT"]["timestamp"].to_numpy(dtype=np.int64))
    dfs2 = _make_cache_db(c2, ("BTCUSDT", "ETHUSDT", "SOLUSDT"), tf="15m", n=120)
    _populate_micro_db(m2, dfs2["ETHUSDT"]["timestamp"].to_numpy(dtype=np.int64))

    k, eth1 = 80, dfs1["ETHUSDT"].copy()
    cutoff_close_ts = int(eth1["timestamp"].iloc[k]) + 900_000
    eth2 = eth1.copy()
    eth2.loc[k + 1:, ["open", "high", "low", "close"]] *= 3.0
    eth2.loc[k + 1:, "volume"] *= 10.0

    with closing(sqlite3.connect(c2)) as con:
        con.execute("UPDATE candles SET open=open*3, high=high*3.5, low=low*0.5, close=close*3, volume=volume*10 WHERE timestamp > ?", (int(eth1["timestamp"].iloc[k]),))
        con.commit()
    with closing(sqlite3.connect(m2)) as con:
        con.execute("UPDATE book_features SET bid_n5=9e6, ask_n5=1.0 WHERE ts_ms > ?", (cutoff_close_ts,))
        con.execute("UPDATE derivs SET open_interest=open_interest*9, mark_price=mark_price*2 WHERE ts_ms > ?", (cutoff_close_ts,))
        con.execute("UPDATE liquidations SET notional_usd=9e8 WHERE ts_ms > ?", (cutoff_close_ts,))
        con.execute("UPDATE tick_agg SET buy_notional=9e8, sell_notional=1.0 WHERE minute_ms + 60000 > ?", (cutoff_close_ts,))
        con.execute("INSERT OR REPLACE INTO tick_agg VALUES (?,?,?,?,?,?,?,?,0)", (cutoff_close_ts - 30_000, "ETHUSDT", 9e5, 1.0, 9e8, 1.0, 999, 300.0))
        con.commit()

    b1 = v3.build_v3_features_batch(eth1, "ETHUSDT", timeframe="15m", cache_db_path=c1, micro_db_path=m1)
    b2 = v3.build_v3_features_batch(eth2, "ETHUSDT", timeframe="15m", cache_db_path=c2, micro_db_path=m2)
    for col in v3.V3_FEATURE_COLUMNS:
        assert np.array_equal(b1.iloc[:k + 1][col].to_numpy(float), b2.iloc[:k + 1][col].to_numpy(float), equal_nan=True), f"Leakage in {col}"

    getattr(v3, "clear_v3_cache", lambda: None)()
    live = v3.enrich_v3_features_live("ETHUSDT", eth1, "15m", c1, cutoff_close_ts, micro_db_path=m1)
    row_k = b1.iloc[k]
    for col in v3.V3_FEATURE_COLUMNS:
        bv, lv = float(row_k[col]), float(live[col])
        if np.isnan(bv):
            assert col in ("dist_resistance_pct", "dist_support_pct") and np.isnan(lv)
        else:
            assert np.isfinite(lv) and abs(bv - lv) <= 1e-6, f"Parity mismatch {col}: {bv} vs {lv}"


def test_t4b_stage1_and_asymmetric_triple_barrier_labels() -> None:
    m = _ts_mod()
    n, idx = 28, pd.Index([1000 + i for i in range(28)])
    df = pd.DataFrame({"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0, "atr_14": 2.0}, index=idx)
    df.iloc[2, df.columns.get_loc("high")] = 104.5   # Bar 0 UP TP (+2*ATR), Bar 1 SELL SL (+1*ATR)
    df.iloc[5, df.columns.get_loc("low")] = 95.5     # Bar 3 SELL TP (-2*ATR), Bar 4 BUY SL (-1*ATR)
    df.iloc[7, df.columns.get_loc("high")] = 105.0   # Bar 6 dual hit -> SL (SELL) & tie -> NaN (Stage-1)
    df.iloc[7, df.columns.get_loc("low")] = 95.0
    df.iloc[9, df.columns.get_loc("high")] = 105.0   # Bar 8 dual hit -> SL (BUY)
    df.iloc[9, df.columns.get_loc("low")] = 95.0
    df.iloc[15, df.columns.get_loc("close")] = 100.05  # Bar 11 vertical eaten by fee_r=0.05 -> net -0.025R
    df.iloc[20, df.columns.get_loc("close")] = 101.0   # Bar 16 vertical positive net_r=+0.45R

    y_dir = m.create_stage1_direction_labels(df, horizon=4, move_atr=1.0, atr_col="atr_14")
    assert y_dir.index.equals(idx) and y_dir.iloc[0] == 1.0 and y_dir.iloc[3] == 0.0
    assert np.isnan(y_dir.iloc[6]) and np.isnan(y_dir.iloc[11]) and y_dir.iloc[-4:].isna().all()
    assert set(y_dir.dropna().unique()).issubset({0.0, 1.0})

    sides = pd.Series(1, index=idx)
    sides.iloc[1] = -1; sides.iloc[3] = -1; sides.iloc[6] = -1
    y_meta, net_r, offs = m.create_asymmetric_meta_labels(df, sides, horizon=4, tp_mult=2.0, sl_mult=1.0, round_trip_cost_pct=0.0010, atr_col="atr_14")
    assert y_meta.index.equals(idx) and net_r.index.equals(idx) and offs.index.equals(idx)
    assert y_meta.iloc[0] == 1.0 and net_r.iloc[0] == pytest.approx(1.95) and offs.iloc[0] == 2
    assert y_meta.iloc[1] == 0.0 and net_r.iloc[1] == pytest.approx(-1.05) and offs.iloc[1] == 1
    assert y_meta.iloc[3] == 1.0 and net_r.iloc[3] == pytest.approx(1.95) and offs.iloc[3] == 2
    assert y_meta.iloc[4] == 0.0 and net_r.iloc[4] == pytest.approx(-1.05) and offs.iloc[4] == 1
    assert y_meta.iloc[6] == 0.0 and net_r.iloc[6] == pytest.approx(-1.05) and offs.iloc[6] == 1
    assert y_meta.iloc[8] == 0.0 and net_r.iloc[8] == pytest.approx(-1.05) and offs.iloc[8] == 1
    assert y_meta.iloc[11] == 0.0 and net_r.iloc[11] == pytest.approx((100.05 - 100.0) / 2.0 - 0.05) and offs.iloc[11] == 4
    assert y_meta.iloc[16] == 1.0 and net_r.iloc[16] == pytest.approx((101.0 - 100.0) / 2.0 - 0.05) and offs.iloc[16] == 4
    assert y_meta.iloc[-4:].isna().all() and net_r.iloc[-4:].isna().all()


def test_t4b_uniqueness_weights_bss_and_fractional_kelly() -> None:
    m = _ts_mod()
    assert np.allclose(m.compute_sample_uniqueness_weights(np.array([1, 1, 1, 1, 1])), 1.0)
    w = m.compute_sample_uniqueness_weights(np.array([6, 6, 6, 6, 6, 6, 1, 1, 1, 1, 1, 1]))
    assert np.all(w > 0.0) and float(np.mean(w)) == pytest.approx(1.0, abs=1e-6) and float(np.mean(w[:6])) < float(np.mean(w[-3:]))
    wg = m.compute_sample_uniqueness_weights(np.array([10, 10, 10, 1, 1, 1]), group_ids=np.array(["BTC", "BTC", "BTC", "ETH", "ETH", "ETH"]))
    assert np.allclose(wg[3:], wg[3]) and float(wg[3]) > float(wg[0])

    y = np.array([0.0, 0.0, 1.0, 1.0])
    assert m.compute_brier_skill_score(y, y) == pytest.approx(1.0)
    assert m.compute_brier_skill_score(y, np.full(4, 0.5)) == pytest.approx(0.0)
    assert m.compute_brier_skill_score(y, 1.0 - y) < 0.0
    assert m.compute_brier_skill_score(np.zeros(4), np.full(4, 0.3)) == 0.0
    assert m.compute_brier_skill_score(y, np.array([0.1, 0.2, 0.8, 0.9]), ref_rate=0.5) > 0.8

    assert m.fractional_kelly_size(0.20, rr_ratio=2.0) == 0.0
    assert m.fractional_kelly_size(1.0 / 3.0, rr_ratio=2.0) == pytest.approx(0.0, abs=1e-9)
    k50 = m.fractional_kelly_size(0.50, rr_ratio=2.0, kelly_fraction=0.25, max_scale=1.0)
    k70 = m.fractional_kelly_size(0.70, rr_ratio=2.0, kelly_fraction=0.25, max_scale=1.0)
    assert k50 == pytest.approx(0.25 * ((0.5 * 2.0 - 0.5) / 2.0)) and k70 > k50
    assert m.fractional_kelly_size(0.99, rr_ratio=5.0, kelly_fraction=2.0, max_scale=0.6) == pytest.approx(0.6)


def test_t4b_two_stage_model_and_walk_forward(tmp_path, monkeypatch) -> None:
    m = _ts_mod()
    X, df_ohlcv, ts, sym_ids = _make_two_stage_data(n=620, seed=42)
    mdl = m.TwoStageMetaModel(model_type="lgbm", calibration_method="isotonic", tp_mult=2.0, sl_mult=1.0, meta_threshold=0.50, kelly_fraction=0.25, n_jobs=2, random_state=42)
    mdl.fit(X, df_ohlcv, timestamps=ts, symbol_ids=sym_ids, horizon=6, move_atr=1.0, round_trip_cost_pct=0.0010)
    assert np.array_equal(mdl.classes_, np.array([0, 1, 2])) and list(mdl.feature_names_in_) == list(X.columns)
    for sub in (getattr(mdl, "stage1_model", None), getattr(mdl, "stage2_model", None)):
        assert sub is not None
        assert getattr(getattr(sub, "base_estimator", getattr(sub, "estimator", sub)), "class_weight", None) != "balanced"

    X_ev = X.iloc[-40:].copy()
    meta = mdl.predict_meta(X_ev)
    assert {"p_up", "side", "dir_conf", "p_meta", "emit", "kelly_size"}.issubset(meta.keys())
    assert len(meta["p_meta"]) == 40 and set(np.unique(meta["side"])).issubset({-1, 1})
    assert np.all((meta["p_meta"] >= 0.0) & (meta["p_meta"] <= 1.0))

    proba = mdl.predict_proba(X_ev)
    assert proba.shape == (40, 3) and np.all(np.isfinite(proba)) and np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    bm = np.asarray(meta["side"]) == 1
    assert np.allclose(proba[bm, 1], np.asarray(meta["p_meta"])[bm], atol=1e-6) and np.allclose(proba[bm, 2], 0.0, atol=1e-9)
    assert np.allclose(proba[~bm, 2], np.asarray(meta["p_meta"])[~bm], atol=1e-6) and np.allclose(proba[~bm, 1], 0.0, atol=1e-9)
    assert np.array_equal(mdl.predict(X_ev), np.where(np.asarray(meta["p_meta"]) >= 0.50, np.where(bm, 1, 2), 0))

    p_path = tmp_path / "two_stage.joblib"
    joblib.dump(mdl, p_path)
    assert np.allclose(joblib.load(p_path).predict_proba(X_ev), proba, atol=1e-9)

    rf_mdl = m.TwoStageMetaModel(model_type="rf", calibration_method="isotonic", n_jobs=2, random_state=42)
    rf_mdl.fit(X, df_ohlcv, timestamps=ts, symbol_ids=sym_ids, horizon=6, move_atr=1.0)
    rf_p = rf_mdl.predict_proba(X_ev)
    assert rf_p.shape == (40, 3) and np.all(np.isfinite(rf_p)) and np.allclose(rf_p.sum(axis=1), 1.0, atol=1e-6)

    seen_gaps: List[Tuple[int, float]] = []
    orig_split = mt.PurgedTimeSeriesSplit.split
    def _spy_split(self, Xs, ys=None, timestamps=None, embargo_ms=None):
        splits = orig_split(self, Xs, ys, timestamps=timestamps, embargo_ms=embargo_ms)
        ts_a = np.asarray(timestamps) if timestamps is not None else None
        for tr, te in splits:
            seen_gaps.append((int(np.min(te) - np.max(tr)), float(np.min(ts_a[te]) - np.max(ts_a[tr])) if ts_a is not None else 0.0))
        return splits
    monkeypatch.setattr(mt.PurgedTimeSeriesSplit, "split", _spy_split)

    embargo_ms = 6 * 3_600_000
    wf = m.evaluate_two_stage_walk_forward(
        X, df_ohlcv, model_type="lgbm", n_splits=3, timestamps=ts, symbol_ids=sym_ids,
        horizon=6, move_atr=1.0, tp_mult=2.0, sl_mult=1.0, calibration_method="isotonic", embargo_ms=embargo_ms,
    )
    assert WF_KEYS.issubset(wf.keys()) and isinstance(wf["gate_passed"], bool)
    assert wf["samples_evaluated"] > 0 and len(wf["fold_details"]) >= 1 and 0.0 <= float(wf["coverage_pct"]) <= 1.0
    assert len(seen_gaps) >= 1 and all(ig >= 6 and tg >= embargo_ms for ig, tg in seen_gaps)


def test_t4c_technical_agent_lgbm_detection_and_parallelism() -> None:
    m = _ts_mod()
    X, df_ohlcv, ts, sym_ids = _make_two_stage_data(n=480, seed=99)
    lgb_ts = m.TwoStageMetaModel(model_type="lgbm", n_jobs=4, random_state=42)
    rf_ts = m.TwoStageMetaModel(model_type="rf", n_jobs=4, random_state=42)
    assert _DefaultMLEnsemble._is_lightgbm_estimator(lgb_ts) is True and _DefaultMLEnsemble._is_lightgbm_estimator(rf_ts) is False
    lgb_ts.fit(X, df_ohlcv, timestamps=ts, symbol_ids=sym_ids, horizon=6)
    _disable_estimator_parallelism(lgb_ts)
    assert lgb_ts.n_jobs == 1
    for attr in ("stage1_model", "stage2_model"):
        sub = getattr(lgb_ts, attr)
        if hasattr(sub, "n_jobs"):
            assert sub.n_jobs == 1
        base = getattr(sub, "base_estimator", getattr(sub, "estimator", None))
        if base is not None and hasattr(base, "n_jobs"):
            assert base.n_jobs == 1


def test_t4c_train_15m_scalp_models_defaults_dead_filter_and_two_stage(tmp_path) -> None:
    df_f = pd.DataFrame({"rsi_14": np.full(50, 50.0), "log_returns": np.zeros(50), **{c: np.zeros(50) for c in DEAD_FEATS}})
    sel = t15.select_stationary_features(df_f)
    assert DEAD_FEATS.isdisjoint(sel) and "rsi_14" in sel
    sig = inspect.signature(t15.train_and_save_all)
    assert "models_dir" in sig.parameters and "use_two_stage" in sig.parameters

    db = str(tmp_path / "cache_15m.db")
    _make_cache_db(db, ("BTCUSDT", "ETHUSDT", "SOLUSDT"), tf="15m", n=560)
    out_v1, out_ts = tmp_path / "m_15m_v1", tmp_path / "m_15m_ts"
    t15.train_and_save_all(db_path=db, models_dir=str(out_v1), use_two_stage=False, enforce_anti_collapse=False)
    for mtype in ("lgbm", "rf"):
        p = joblib.load(out_v1 / f"{mtype}_15m_v1.joblib")
        assert p["horizon"] == 8 and p["multiple_tp"] == pytest.approx(1.4) and p["multiple_sl"] == pytest.approx(1.4)
        assert p["calibration_method"] == "platt"
        assert DEAD_FEATS.isdisjoint(p["feature_names"]) and all(k not in p["metrics"] for k in RAW_KEYS)

    t15.train_and_save_all(db_path=db, models_dir=str(out_ts), use_two_stage=True)
    p_ts = joblib.load(out_ts / "lgbm_15m_v1.joblib")
    assert isinstance(p_ts["model"], _ts_mod().TwoStageMetaModel) and all(k not in p_ts["metrics"] for k in RAW_KEYS)


def test_t4c_model_evolution_manager_1h_and_15m_cycles(tmp_path) -> None:
    small_db = str(tmp_path / "small.db")
    _make_cache_db(small_db, ("BTCUSDT",), tf="15m", n=120)
    assert ModelEvolutionManager(db_path=small_db, model_dir=str(tmp_path / "ms")).run_15m_retraining_cycle(symbols=("BTCUSDT",), model_type="lgbm")["status"] == "SKIPPED"

    full_db, mdir = str(tmp_path / "full.db"), tmp_path / "mf"
    _make_cache_db(full_db, ("BTCUSDT", "ETHUSDT"), tf="15m", n=560)
    _make_cache_db(full_db, ("BTCUSDT",), tf="1h", n=560)
    mgr = ModelEvolutionManager(db_path=full_db, model_dir=str(mdir))

    assert mgr.run_retraining_cycle(symbol="BTCUSDT", symbols=("BTCUSDT",), timeframe="1h", model_type="lgbm", force_promote=True)["status"] == "PROMOTED"
    p_1h = joblib.load(mdir / "lgbm_model_v1.joblib")
    assert DEAD_FEATS.isdisjoint(p_1h["feature_names"]) and all(k not in p_1h["metrics"] for k in RAW_KEYS)

    champ_15m = mdir / "lgbm_15m_v1.joblib"
    joblib.dump({"model": None, "metrics": {"log_loss": 9.9, "roc_auc_ovr": 0.4}}, champ_15m)
    res_15m = mgr.run_15m_retraining_cycle(
        symbols=("BTCUSDT", "ETHUSDT"), max_candles=25_000, model_type="lgbm",
        horizon=8, multiple_tp=1.8, multiple_sl=1.0, use_two_stage=False, force_promote=True, calibration_method="isotonic",
    )
    assert res_15m["status"] == "PROMOTED"
    assert any("15m" in f and f.endswith(".joblib") for f in os.listdir(mdir / "archive"))
    p_15m = joblib.load(champ_15m)
    assert DEAD_FEATS.isdisjoint(p_15m["feature_names"]) and all(k not in p_15m["metrics"] for k in RAW_KEYS)


def test_t4c_paper_daemon_daily_retrain_15m_order_shutdown_and_cache(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(PaperTradingDaemon, "_scalp_ml15_paths", staticmethod(lambda: []))
    engine = PaperTradingEngine(db_path=str(tmp_path / "paper.db"), core=SimpleNamespace(llm_assistant=None, consensus_judge=None))
    daemon = PaperTradingDaemon(
        engine=engine, loader=SimpleNamespace(get_candles=lambda *a, **k: pd.DataFrame()),
        tape_agent=TapeReadingAgent(db_path=str(tmp_path / "no_micro.db")),
        enable_realtime_monitor=False, use_scalp_squeeze_ml15=False, enforce_gp_btc_macro=False, require_strict_tape_majors=False,
    )

    monkeypatch.setattr(ModelEvolutionManager, "run_retraining_cycle", lambda self, **kw: {"status": "RETAINED", "model_type": kw["model_type"]})
    assert set(daemon._run_daily_ml_retrain_models(db_path=str(tmp_path / "e.db")).keys()) == {"lgbm", "rf"}
    inv_calls: List[int] = []
    monkeypatch.setattr(daemon, "invalidate_scalp_ml15_cache", lambda: inv_calls.append(1))
    monkeypatch.setattr(ModelEvolutionManager, "run_15m_retraining_cycle", lambda self, **kw: {"status": "RETAINED", "model_type": kw["model_type"]})
    daemon._run_daily_ml_retrain_15m(db_path=str(tmp_path / "e.db"), model_dir=str(tmp_path / "m"))
    assert len(inv_calls) == 0
    monkeypatch.setattr(ModelEvolutionManager, "run_15m_retraining_cycle", lambda self, **kw: {"status": "PROMOTED", "model_type": kw["model_type"]})
    daemon._run_daily_ml_retrain_15m(db_path=str(tmp_path / "e.db"), model_dir=str(tmp_path / "m"))
    assert len(inv_calls) >= 1
    called_shut: List[str] = []
    monkeypatch.setattr(ModelEvolutionManager, "run_15m_retraining_cycle", lambda self, **kw: called_shut.append(kw["model_type"]) or {"status": "PROMOTED"})
    daemon._shutdown_requested = True
    assert daemon._run_daily_ml_retrain_15m(db_path=str(tmp_path / "e.db"), model_dir=str(tmp_path / "m")) == {} and called_shut == []
    daemon._shutdown_requested = False
    order: List[str] = []
    async def _fake_refresh(*a, **k): order.append("refresh"); return {}
    monkeypatch.setattr(daemon, "_refresh_training_majors_1h", _fake_refresh)
    monkeypatch.setattr(daemon, "_run_daily_ml_retrain_models", lambda *a, **k: order.append("1h") or {})
    monkeypatch.setattr(daemon, "_run_daily_ml_retrain_15m", lambda *a, **k: order.append("15m") or {})
    asyncio.run(daemon._run_daily_ml_retrain_background())
    assert order == ["refresh", "1h", "15m"]
    order.clear()
    monkeypatch.setattr(daemon, "_run_daily_ml_retrain_models", lambda *a, **k: (order.append("1h"), setattr(daemon, "_shutdown_requested", True), {})[2])
    asyncio.run(daemon._run_daily_ml_retrain_background())
    assert order == ["refresh", "1h"]
