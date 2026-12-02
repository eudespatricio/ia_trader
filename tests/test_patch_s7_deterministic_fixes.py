"""Independent QA behavioral tests for Patch S7 Wave A (SCALP 15m anti-collapse) and Wave B (GOLDEN_POT 5m hygiene)."""
from __future__ import annotations

import asyncio, inspect, os, sqlite3, sys
from contextlib import closing
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple
from unittest.mock import AsyncMock

import joblib, numpy as np, pandas as pd, pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agents import gp_timing_guard as gtg  # noqa: E402
from agents.tape_reading_agent import TapeReadingAgent  # noqa: E402
from learning_tracker import ModelEvolutionManager  # noqa: E402
from model_trainer import (  # noqa: E402
    RAW_EVAL_METRIC_KEYS,
    ModelTrainer,
    _slim_eval_metrics,
    check_multiclass_anti_collapse_gate,
)
from scripts import microstructure_collector as mc  # noqa: E402
from scripts import run_paper_simulation as rps  # noqa: E402
from scripts import train_15m_scalp_models as t15  # noqa: E402
from scripts.run_paper_simulation import PaperTradingDaemon  # noqa: E402
from smart_trade import PaperTradingEngine  # noqa: E402

NOW_MS = 1_760_000_130_000  # 30s past an exact 5m boundary (1_760_000_100_000 % 300_000 == 0)
BASE_15M_TS = 1_760_000_400_000


def _make_ohlcv(n: int = 580, tf_ms: int = 900_000, seed: int = 7, base_px: float = 100.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = BASE_15M_TS + np.arange(n, dtype=np.int64) * tf_ms
    close = base_px * np.exp(np.cumsum(rng.normal(0.0, 0.006, n) + 0.004 * np.sin(np.linspace(0.0, 20.0 * np.pi, n))))
    open_ = np.concatenate(([base_px], close[:-1]))
    span = np.abs(rng.normal(0.004, 0.002, n)) + 0.002
    return pd.DataFrame({
        "timestamp": ts, "open": open_, "high": np.maximum(open_, close) * (1.0 + span),
        "low": np.minimum(open_, close) * (1.0 - span), "close": close, "volume": rng.uniform(500.0, 5000.0, n),
    })


def _write_15m_db(path: str, symbol: str = "BTCUSDT", n: int = 580) -> None:
    df = _make_ohlcv(n=n, tf_ms=900_000, seed=19)
    with closing(sqlite3.connect(path)) as con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS candles (symbol TEXT, timeframe TEXT, exchange TEXT, "
            "timestamp INTEGER, open REAL, high REAL, low REAL, close REAL, volume REAL)"
        )
        con.executemany(
            "INSERT INTO candles VALUES (?,?,?,?,?,?,?,?,?)",
            [(symbol, "15m", "binance", int(r.timestamp), float(r.open), float(r.high), float(r.low), float(r.close), float(r.volume))
             for r in df.itertuples(index=False)],
        )
        con.commit()


def _healthy_wf_metrics(**overrides: Any) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "model_type": "lgbm", "calibration_method": "platt", "samples_evaluated": 400,
        "global_accuracy": 0.48, "f1_macro": 0.44, "log_loss": 0.96, "roc_auc_ovr": 0.57, "ece": 0.03,
        "emitted_signals_accuracy": 0.51, "emitted_signals_count": 120,
        "class_precisions": {"class_0_precision": 0.50, "class_1_precision": 0.45, "class_2_precision": 0.43},
        "predicted_class_shares": {"class_0_share": 0.40, "class_1_share": 0.31, "class_2_share": 0.29},
    }
    base.update(overrides)
    return base


def _collapsed_wf_metrics() -> Dict[str, Any]:
    return {
        "model_type": "lgbm", "calibration_method": "platt", "samples_evaluated": 400,
        "global_accuracy": 0.35, "f1_macro": 0.21, "log_loss": 0.50, "roc_auc_ovr": 0.50, "ece": 0.02,
        "emitted_signals_accuracy": 0.0, "emitted_signals_count": 0,
        "class_precisions": {"class_0_precision": 0.35, "class_1_precision": 0.0, "class_2_precision": 0.40},
        "predicted_class_shares": {"class_0_share": 0.92, "class_1_share": 0.0, "class_2_share": 0.08},
    }


def _make_gp_breakout_5m_df(last_open_ts: int, n: int = 260) -> pd.DataFrame:
    ts = last_open_ts - np.arange(n - 1, -1, -1, dtype=np.int64) * 300_000
    i = np.arange(n, dtype=float)
    base = 100.0 - np.maximum(0.0, i - (n - 40)) * 0.05
    opens, closes = base.copy(), base - 0.03
    highs, lows = base + 0.08, base - 0.08
    vols = 1000.0 + (np.arange(n) % 5) * 40.0
    opens[-1], lows[-1], highs[-1], closes[-1], vols[-1] = 98.2, 98.15, 99.3, 99.2, 45000.0
    return pd.DataFrame({"timestamp": ts, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols})


def _init_micro_db(path: str, sym: str, now_ms: int, mid_px: float = 103.3) -> None:
    with closing(sqlite3.connect(path)) as con:
        con.executescript(mc.SCHEMA)
        con.execute("INSERT INTO book_features VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (now_ms - 3_000, sym, mid_px, 1.5, 0.0, 1.0, 1.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0))
        con.execute("INSERT INTO derivs VALUES (?,?,?,?,?,?,?,?)", (now_ms - 5_000, sym, 0.0001, 1e6, mid_px, mid_px, mid_px, 1e8))
        con.executemany("INSERT INTO tick_agg VALUES (?,?,?,?,?,?,?,?,?)", [(now_ms - (m + 1) * 60_000, sym, 20.0, 10.0, 5000.0, 2000.0, 40, mid_px, 0) for m in range(5)])
        con.commit()


def _make_daemon(tmp_path, micro_db: str, loader: Any, scanner: Any = None, **kwargs: Any) -> PaperTradingDaemon:
    engine = PaperTradingEngine(db_path=str(tmp_path / "paper.db"), core=SimpleNamespace(llm_assistant=None, consensus_judge=None))
    return PaperTradingDaemon(
        engine=engine, loader=loader, golden_pot_agent=scanner or SimpleNamespace(),
        tape_agent=TapeReadingAgent(db_path=micro_db), enable_realtime_monitor=False, use_scalp_squeeze_ml15=False, **kwargs,
    )


def test_anti_collapse_gate_rejects_degenerate_and_accepts_balanced():
    assert check_multiclass_anti_collapse_gate(None)[0] is False
    assert check_multiclass_anti_collapse_gate({})[0] is False
    assert check_multiclass_anti_collapse_gate({"f1_macro": float("nan")})[0] is False
    assert check_multiclass_anti_collapse_gate(_healthy_wf_metrics(f1_macro=0.3199))[0] is False
    assert check_multiclass_anti_collapse_gate({"f1_macro": 0.45})[0] is False
    assert check_multiclass_anti_collapse_gate(
        _healthy_wf_metrics(class_precisions={"class_0_precision": 0.5, "class_1_precision": 0.0, "class_2_precision": 0.4})
    )[0] is False
    assert check_multiclass_anti_collapse_gate(
        _healthy_wf_metrics(class_precisions={"class_0_precision": 0.5, "class_1_precision": 0.4, "class_2_precision": -0.1})
    )[0] is False
    assert check_multiclass_anti_collapse_gate(
        _healthy_wf_metrics(predicted_class_shares={"class_0_share": 0.75, "class_1_share": 0.15, "class_2_share": 0.10})
    )[0] is False

    m_ypred = _healthy_wf_metrics()
    m_ypred.pop("predicted_class_shares")
    m_ypred["y_pred"] = np.array([0] * 75 + [1] * 15 + [2] * 10)
    assert check_multiclass_anti_collapse_gate(m_ypred)[0] is False

    m_yproba = _healthy_wf_metrics()
    m_yproba.pop("predicted_class_shares")
    p_rows = np.zeros((20, 3), dtype=float)
    p_rows[:16, 2], p_rows[16:18, 1], p_rows[18:, 0] = 0.9, 0.9, 0.9
    m_yproba["y_proba"] = p_rows
    assert check_multiclass_anti_collapse_gate(m_yproba)[0] is False

    ok, reason = check_multiclass_anti_collapse_gate(_healthy_wf_metrics(f1_macro=0.32))
    assert ok is True and reason == "ok"


def test_train_walk_forward_emits_predicted_class_shares_and_slim_preserves(tmp_path):
    rng = np.random.default_rng(123)
    n = 360
    s1 = rng.normal(0.0, 1.0, n)
    X = pd.DataFrame({"f1": s1, "f2": rng.normal(0.0, 1.0, n), "f3": rng.normal(0.0, 1.0, n)})
    y = pd.Series(np.where(s1 > 0.45, 1, np.where(s1 < -0.45, 2, 0)), dtype=int)
    ts = BASE_15M_TS + np.arange(n, dtype=np.int64) * 900_000

    res = ModelTrainer(model_type="rf", horizon=4, n_jobs=1, models_dir=str(tmp_path), calibration_method="none").train_walk_forward(
        X, y, n_splits=3, timestamps=ts
    )
    shares = res.get("predicted_class_shares")
    assert isinstance(shares, dict) and set(shares.keys()) == {"class_0_share", "class_1_share", "class_2_share"}
    assert sum(shares.values()) == pytest.approx(1.0, abs=1e-6)

    slim = _slim_eval_metrics(res)
    assert slim["predicted_class_shares"] == shares
    for raw_k in RAW_EVAL_METRIC_KEYS:
        assert raw_k not in slim


def test_train_15m_scalp_defaults_and_anti_collapse_preserves_existing_joblib(tmp_path, monkeypatch):
    assert t15.DEFAULT_MULTIPLE_TP == pytest.approx(1.4)
    assert t15.DEFAULT_MULTIPLE_SL == pytest.approx(1.4)
    sig = inspect.signature(t15.train_and_save_all)
    assert sig.parameters["calibration_method"].default == "platt"
    assert sig.parameters["enforce_anti_collapse"].default is True

    db_path = str(tmp_path / "cache.db")
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    _write_15m_db(db_path, symbol="BTCUSDT", n=580)
    target_joblib = models_dir / "lgbm_15m_v1.joblib"
    sentinel_bytes = b"HEALTHY_CHAMPION_SENTINEL_V1"
    target_joblib.write_bytes(sentinel_bytes)

    monkeypatch.setattr(ModelTrainer, "train_walk_forward", lambda self, *a, **kw: _collapsed_wf_metrics())
    with pytest.raises(RuntimeError, match="anti-colapso|Gate"):
        t15.train_and_save_all(db_path=db_path, models_dir=str(models_dir), symbols=["BTCUSDT"], max_candles=580, enforce_anti_collapse=True)
    assert target_joblib.read_bytes() == sentinel_bytes


def test_load_symbol_candles_canonical_dedup_and_no_exchange_schema(tmp_path):
    db_ex = str(tmp_path / "dedup.db")
    with closing(sqlite3.connect(db_ex)) as con:
        con.execute(
            "CREATE TABLE candles (symbol TEXT, timeframe TEXT, exchange TEXT, "
            "timestamp INTEGER, open REAL, high REAL, low REAL, close REAL, volume REAL, quote_volume REAL)"
        )
        rows = (
            [("BTCUSDT", "15m", "bitget", BASE_15M_TS + i * 900_000, 100.0 + i, 101.0 + i, 99.0 + i, 100.5 + i, 10.0, 1000.0) for i in range(650)]
            + [("BTCUSDT", "15m", None, BASE_15M_TS + i * 900_000, 200.0 + i, 201.0 + i, 199.0 + i, 200.5 + i, 20.0, 2000.0) for i in range(630, 640)]
            + [("BTCUSDT", "15m", "binance", BASE_15M_TS + i * 900_000, 300.0 + i, 301.0 + i, 299.0 + i, 300.5 + i, 30.0, 3000.0) for i in range(635, 1185)]
        )
        con.executemany("INSERT INTO candles VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
        con.commit()

        df_all = ModelEvolutionManager._load_symbol_candles_from_conn(con, "BTCUSDT", "15m", max_candles=2000)
        assert len(df_all) == 1185 and df_all["timestamp"].is_monotonic_increasing and df_all["timestamp"].is_unique
        assert float(df_all.loc[df_all["timestamp"] == BASE_15M_TS + 629 * 900_000, "open"].iloc[0]) == pytest.approx(729.0)
        assert float(df_all.loc[df_all["timestamp"] == BASE_15M_TS + 630 * 900_000, "open"].iloc[0]) == pytest.approx(830.0)
        assert float(df_all.loc[df_all["timestamp"] == BASE_15M_TS + 635 * 900_000, "open"].iloc[0]) == pytest.approx(935.0)

        df_cap = ModelEvolutionManager._load_symbol_candles_from_conn(con, "BTCUSDT", "15m", max_candles=700)
        assert len(df_cap) == 700
        assert int(df_cap["timestamp"].iloc[0]) == BASE_15M_TS + (1185 - 700) * 900_000
        assert int(df_cap["timestamp"].iloc[-1]) == BASE_15M_TS + 1184 * 900_000

    db_min = str(tmp_path / "minimal.db")
    with closing(sqlite3.connect(db_min)) as con:
        con.execute("CREATE TABLE candles (symbol TEXT, timeframe TEXT, timestamp INTEGER, open REAL, high REAL, low REAL, close REAL, volume REAL)")
        con.executemany("INSERT INTO candles VALUES (?,?,?,?,?,?,?,?)", [("ETHUSDT", "15m", BASE_15M_TS + i * 900_000, 50.0, 51.0, 49.0, 50.5, 100.0) for i in range(10)])
        con.commit()
        df_min = ModelEvolutionManager._load_symbol_candles_from_conn(con, "ETHUSDT", "15m", max_candles=50)
        assert len(df_min) == 10 and list(df_min.columns) == ["timestamp", "open", "high", "low", "close", "volume"]


def test_run_15m_retraining_cycle_anti_collapse_retain_and_recovery(tmp_path, monkeypatch):
    sig = inspect.signature(ModelEvolutionManager.run_15m_retraining_cycle)
    assert sig.parameters["multiple_tp"].default == pytest.approx(1.4)
    assert sig.parameters["multiple_sl"].default == pytest.approx(1.4)
    assert sig.parameters["calibration_method"].default == "platt"

    db_path = str(tmp_path / "cache.db")
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    _write_15m_db(db_path, symbol="BTCUSDT", n=560)
    mgr = ModelEvolutionManager(db_path=db_path, model_dir=str(models_dir))

    champ_path = models_dir / "rf_15m_v1.joblib"
    joblib.dump({"model": "dummy_healthy_champ", "metrics": _healthy_wf_metrics()}, champ_path)
    orig_bytes = champ_path.read_bytes()

    monkeypatch.setattr(ModelTrainer, "train_walk_forward", lambda self, *a, **kw: _collapsed_wf_metrics())
    res_ret = mgr.run_15m_retraining_cycle(symbols=("BTCUSDT",), model_type="rf", force_promote=False)
    assert res_ret["status"] == "RETAINED" and res_ret["anti_collapse_passed"] is False
    assert champ_path.read_bytes() == orig_bytes

    collapsed_champ = _collapsed_wf_metrics()
    collapsed_champ["log_loss"], collapsed_champ["roc_auc_ovr"] = 0.45, 0.70
    joblib.dump({"model": "dummy_collapsed_champ", "metrics": collapsed_champ}, champ_path)

    healthy_challenger = _healthy_wf_metrics(log_loss=0.98, roc_auc_ovr=0.56)
    monkeypatch.setattr(ModelTrainer, "train_walk_forward", lambda self, *a, **kw: healthy_challenger)
    res_rec = mgr.run_15m_retraining_cycle(symbols=("BTCUSDT",), model_type="rf", force_promote=False)
    assert res_rec["status"] == "PROMOTED" and res_rec["anti_collapse_passed"] is True
    assert "RECOVERY ANTI-COLLAPSE" in res_rec["rationale"] and res_rec["calibration_method"] == "platt"
    assert len(list((models_dir / "archive").glob("rf_15m_v1_*.joblib"))) == 1
    assert joblib.load(champ_path)["calibration_method"] == "platt"


def test_daemon_daily_ml_retrain_15m_uses_platt_and_invalidates_cache(tmp_path, monkeypatch):
    micro_db = str(tmp_path / "micro.db")
    _init_micro_db(micro_db, "BTCUSDT", NOW_MS)
    daemon = _make_daemon(tmp_path, micro_db, loader=SimpleNamespace())
    seen_calls: List[Dict[str, Any]] = []
    invalidated = {"count": 0}

    def _fake_retrain(self, **kwargs):
        seen_calls.append(kwargs)
        return {"status": "PROMOTED", "rationale": "ok"}

    monkeypatch.setattr(ModelEvolutionManager, "run_15m_retraining_cycle", _fake_retrain)
    monkeypatch.setattr(daemon, "invalidate_scalp_ml15_cache", lambda: invalidated.__setitem__("count", invalidated["count"] + 1))

    reports = daemon._run_daily_ml_retrain_15m(db_path=str(tmp_path / "c.db"), model_dir=str(tmp_path / "m"))
    assert set(reports.keys()) == {"lgbm", "rf"} and len(seen_calls) == 2
    assert all(c["calibration_method"] == "platt" for c in seen_calls)
    assert invalidated["count"] == 1


def test_gp_invariant_constants_untouched():
    assert rps.GP_CLIMAX_RSI_OVERBOUGHT == pytest.approx(75.0)
    assert rps.GP_CLIMAX_RSI_OVERSOLD == pytest.approx(25.0)
    assert gtg.GP_BREAKOUT_MAX_VWAP_DIST_PCT == pytest.approx(10.0)


@pytest.mark.parametrize("dist_vwap,expect_tg_reject", [(4.0, False), (12.0, True), (-4.0, True)])
def test_gp_vwap_coherence_alignment_without_mutating_pot(tmp_path, monkeypatch, dist_vwap, expect_tg_reject):
    monkeypatch.setattr(rps.time, "time", lambda: NOW_MS / 1000.0)
    last_open_ts = (NOW_MS // 300_000) * 300_000 - 300_000
    df_5m = _make_gp_breakout_5m_df(last_open_ts=last_open_ts)
    micro_db = str(tmp_path / "micro.db")
    _init_micro_db(micro_db, "AAAUSDT", NOW_MS, mid_px=float(df_5m["close"].iloc[-1]))

    pot = {"symbol": "AAAUSDT", "setup_type": "SCALP_REVERSION", "dist_vwap_pct": dist_vwap, "volume_24h_usd": 50_000_000.0}

    class _Loader:
        async def get_candles(self, symbol: str, timeframe: str, limit: int = 400, exchange: str = "binance"):
            return df_5m.copy()

    scanner = SimpleNamespace(scan_market=AsyncMock(return_value={"top_swings": [pot], "top_scalps": [], "all_pots": [pot]}))
    daemon = _make_daemon(tmp_path, micro_db, _Loader(), scanner, enforce_gp_btc_macro=False, enforce_gp_timing_guards=True)
    assert daemon.stale_bar_max_age_ms == 120_000

    cf_calls: List[Tuple[str, str]] = []
    monkeypatch.setattr(
        daemon, "_record_counterfactual_reject",
        lambda ts_ms, strat, sym, direction, px, reason, **kw: cf_calls.append((reason, str(kw.get("sub_rule", "")))),
    )
    monkeypatch.setattr(daemon, "_committee_gate", AsyncMock(return_value=None))
    daemon._committee_reject = "committee_disagree"

    asyncio.run(daemon.evaluate_golden_pot_opportunities())
    assert pot["setup_type"] == "SCALP_REVERSION"
    if expect_tg_reject:
        assert any(r == "gp_timing_guard" and "vwap_breakout_incoherent" in sub for r, sub in cf_calls)
    else:
        assert not any(r == "gp_timing_guard" for r, _ in cf_calls)
        assert daemon._committee_gate.await_count == 1


def test_gp_stale_and_no_warmup_do_not_consume_max_candidates_slots(tmp_path, monkeypatch):
    monkeypatch.setattr(rps.time, "time", lambda: NOW_MS / 1000.0)
    last_open_ts = (NOW_MS // 300_000) * 300_000 - 300_000
    fresh_df = _make_gp_breakout_5m_df(last_open_ts=last_open_ts)
    stale_df = _make_gp_breakout_5m_df(last_open_ts=last_open_ts - 600_000)
    short_df = fresh_df.iloc[-40:].reset_index(drop=True)

    stale_syms, nowarm_sym = ["STALE1USDT", "STALE2USDT"], "NEWLISTUSDT"
    fresh_syms = [f"FRESH{i}USDT" for i in range(1, 8)]  # 7th verifies GP_MAX_CANDIDATES=6 cap across cycles
    all_pots = [{"symbol": s, "setup_type": "SWING_BREAKOUT", "volume_24h_usd": 20e6} for s in (stale_syms + [nowarm_sym] + fresh_syms)]
    df_by_sym = {**{s: stale_df for s in stale_syms}, nowarm_sym: short_df, **{s: fresh_df for s in fresh_syms}}

    micro_db = str(tmp_path / "micro.db")
    _init_micro_db(micro_db, "FRESH1USDT", NOW_MS)

    class _Loader:
        async def get_candles(self, symbol: str, timeframe: str, limit: int = 400, exchange: str = "binance"):
            return df_by_sym.get(symbol, pd.DataFrame()).copy()

    scanner = SimpleNamespace(scan_market=AsyncMock(return_value={"top_swings": all_pots, "top_scalps": [], "all_pots": all_pots}))
    daemon = _make_daemon(tmp_path, micro_db, _Loader(), scanner, enforce_gp_btc_macro=False, enforce_gp_timing_guards=False)
    daemon._recent_gp_symbols = ["STALE1USDT", "OLDKEEPUSDT"]

    evaluated_triggers: List[int] = []
    monkeypatch.setattr(daemon, "gp_momentum_trigger", lambda df_feat: evaluated_triggers.append(int(df_feat["timestamp"].iloc[-1])) and None)

    asyncio.run(daemon.evaluate_golden_pot_opportunities())
    assert len(evaluated_triggers) == 6
    assert set(fresh_syms[:6]).issubset(set(daemon._recent_gp_symbols))
    assert "STALE1USDT" not in daemon._recent_gp_symbols and "STALE2USDT" not in daemon._recent_gp_symbols
    assert "FRESH7USDT" not in daemon._recent_gp_symbols

    evaluated_triggers.clear()
    asyncio.run(daemon.evaluate_golden_pot_opportunities())
    assert len(evaluated_triggers) == 0 and "FRESH7USDT" not in daemon._recent_gp_symbols


def test_gp_fetch_closed_candles_falls_back_to_fresher_bitget(tmp_path):
    last_open_ts = (NOW_MS // 300_000) * 300_000 - 300_000
    stale_bn = _make_gp_breakout_5m_df(last_open_ts=last_open_ts - 600_000)
    fresh_bg = _make_gp_breakout_5m_df(last_open_ts=last_open_ts)

    class _SplitLoader:
        async def get_candles(self, symbol: str, timeframe: str, limit: int = 400, exchange: str = "binance"):
            return (stale_bn if exchange == "binance" else fresh_bg).copy()

    micro_db = str(tmp_path / "micro.db")
    _init_micro_db(micro_db, "AAAUSDT", NOW_MS)
    daemon = _make_daemon(tmp_path, micro_db, _SplitLoader())
    out = asyncio.run(daemon._gp_fetch_closed_candles("AAAUSDT", NOW_MS))
    assert out is not None and int(out["timestamp"].iloc[-1]) == last_open_ts


def test_microstructure_collector_budget_and_active_gp_symbols(tmp_path, monkeypatch):
    assert mc.DEFAULT_GP_TOP_N == 6 and mc.MAX_ACTIVE_SYMBOLS == 16 and mc.get_gp_subscription_budget() == 10
    cache_db = str(tmp_path / "market_cache.db")
    monkeypatch.setattr(mc, "CACHE_DB", cache_db)
    fresh_open_ts = (NOW_MS // 300_000) * 300_000 - 300_000
    stale_open_ts = fresh_open_ts - 900_000

    with closing(sqlite3.connect(cache_db)) as con:
        con.execute("CREATE TABLE golden_pots (id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT, setup_type TEXT, score REAL, timestamp INTEGER)")
        con.execute("CREATE TABLE candles (symbol TEXT, timeframe TEXT, timestamp INTEGER, open REAL, high REAL, low REAL, close REAL, volume REAL)")
        con.executemany(
            "INSERT INTO golden_pots (symbol, setup_type, score, timestamp) VALUES (?,?,?,?)",
            [
                ("STALEUSDT", "SWING_BREAKOUT", 99.0, NOW_MS - 10_000),
                ("STALEUSDT", "SWING_BREAKOUT", 99.0, NOW_MS - 20_000),
                ("SCALP_HI_CNT", "SCALP_REVERSION", 95.0, NOW_MS - 10_000),
                ("SCALP_HI_CNT", "SCALP_REVERSION", 95.0, NOW_MS - 20_000),
                ("SCALP_HI_CNT", "SCALP_REVERSION", 95.0, NOW_MS - 30_000),
                ("SWING_LOW", "SWING_BREAKOUT", 70.0, NOW_MS - 10_000),
                ("SWING_HIGH", "SWING_BREAKOUT", 90.0, NOW_MS - 10_000),
                ("NEWLIST", "SCALP_REVERSION", 60.0, NOW_MS - 10_000),
                ("OLDERUSDT", "SWING_BREAKOUT", 99.0, NOW_MS - 50_000),
            ],
        )
        con.executemany(
            "INSERT INTO candles VALUES (?,?,?,?,?,?,?,?)",
            [
                ("STALEUSDT", "5m", stale_open_ts, 1.0, 1.1, 0.9, 1.0, 100.0),
                ("SCALP_HI_CNT", "5m", fresh_open_ts, 1.0, 1.1, 0.9, 1.0, 100.0),
                ("SWING_LOW", "5m", fresh_open_ts, 1.0, 1.1, 0.9, 1.0, 100.0),
                ("SWING_HIGH", "5m", fresh_open_ts, 1.0, 1.1, 0.9, 1.0, 100.0),
                ("OLDERUSDT", "5m", fresh_open_ts, 1.0, 1.1, 0.9, 1.0, 100.0),
            ],
        )
        con.commit()

    active = mc.get_active_golden_pot_symbols(top_n=10, exclude_stale_5m=True, now_ms=NOW_MS)
    assert active == ["SWING_HIGH", "SWING_LOW", "SCALP_HI_CNT", "NEWLIST", "OLDERUSDT"]
    legacy = mc.get_active_golden_pot_symbols(top_n=10, exclude_stale_5m=False, now_ms=NOW_MS)
    assert legacy[:2] == ["SCALP_HI_CNT", "STALEUSDT"]


def test_p1_legacy_champion_incompatible_spec_or_missing_shares_promoted(tmp_path, monkeypatch):
    db_path = str(tmp_path / "cache.db")
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    _write_15m_db(db_path, symbol="BTCUSDT", n=560)
    mgr = ModelEvolutionManager(db_path=db_path, model_dir=str(models_dir))

    champ_path = models_dir / "rf_15m_v1.joblib"
    legacy_metrics = {
        "f1_macro": 0.34, "log_loss": 0.85, "roc_auc_ovr": 0.62,
        "class_precisions": {"class_0_precision": 0.50, "class_1_precision": 0.31, "class_2_precision": 0.32},
    }
    joblib.dump({"model": "legacy", "horizon": 8, "multiple_tp": 1.8, "multiple_sl": 1.0, "metrics": legacy_metrics}, champ_path)

    healthy_ch = _healthy_wf_metrics(log_loss=0.98, roc_auc_ovr=0.56)
    monkeypatch.setattr(ModelTrainer, "train_walk_forward", lambda self, *a, **kw: healthy_ch)
    res = mgr.run_15m_retraining_cycle(symbols=("BTCUSDT",), model_type="rf", multiple_tp=1.4, multiple_sl=1.4, force_promote=False)
    assert res["status"] == "PROMOTED" and "RECOVERY ANTI-COLLAPSE" in res["rationale"] and res["anti_collapse_passed"] is True

    # Same (1.4, 1.4) barrier spec but still missing predicted_class_shares -> also recovered, never compared by log_loss
    joblib.dump({"model": "legacy_noshares", "horizon": 8, "multiple_tp": 1.4, "multiple_sl": 1.4, "metrics": legacy_metrics}, champ_path)
    res2 = mgr.run_15m_retraining_cycle(symbols=("BTCUSDT",), model_type="rf", multiple_tp=1.4, multiple_sl=1.4, force_promote=False)
    assert res2["status"] == "PROMOTED" and "RECOVERY ANTI-COLLAPSE" in res2["rationale"] and "missing_predicted_class_shares" in res2["rationale"]


def test_p2_train_and_save_all_atomic_ensemble_gate_preserves_lgbm_when_rf_fails(tmp_path, monkeypatch):
    db_path = str(tmp_path / "cache.db")
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    _write_15m_db(db_path, symbol="BTCUSDT", n=580)

    lgbm_path, rf_path = models_dir / "lgbm_15m_v1.joblib", models_dir / "rf_15m_v1.joblib"
    lgbm_bytes, rf_bytes = b"LGBM_HEALTHY_CHAMP_SENTINEL", b"RF_HEALTHY_CHAMP_SENTINEL"
    lgbm_path.write_bytes(lgbm_bytes)
    rf_path.write_bytes(rf_bytes)

    monkeypatch.setattr(
        ModelTrainer, "train_walk_forward",
        lambda self, *a, **kw: _healthy_wf_metrics() if self.model_type == "lgbm" else _collapsed_wf_metrics(),
    )
    with pytest.raises(RuntimeError, match="rf_15m_v1.joblib"):
        t15.train_and_save_all(db_path=db_path, models_dir=str(models_dir), symbols=["BTCUSDT"], max_candles=580, enforce_anti_collapse=True)
    assert lgbm_path.read_bytes() == lgbm_bytes and rf_path.read_bytes() == rf_bytes


def test_p2_p3_active_gp_uses_latest_snapshot_and_exchange_candles_schema(tmp_path, monkeypatch):
    cache_db = str(tmp_path / "market_cache.db")
    monkeypatch.setattr(mc, "CACHE_DB", cache_db)
    fresh_open_ts = (NOW_MS // 300_000) * 300_000 - 300_000
    stale_open_ts = fresh_open_ts - 900_000

    with closing(sqlite3.connect(cache_db)) as con:
        con.execute("CREATE TABLE golden_pots (id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT, setup_type TEXT, score REAL, timestamp INTEGER)")
        con.execute("CREATE TABLE candles (symbol TEXT, timeframe TEXT, exchange TEXT, timestamp INTEGER, open REAL, high REAL, low REAL, close REAL, volume REAL)")
        con.executemany(
            "INSERT INTO golden_pots (symbol, setup_type, score, timestamp) VALUES (?,?,?,?)",
            [
                ("SWITCHEDUSDT", "SWING_BREAKOUT", 98.0, NOW_MS - 20_000),
                ("SWITCHEDUSDT", "SCALP_REVERSION", 80.0, NOW_MS - 10_000),
                ("CURRENT_SWING", "SWING_BREAKOUT", 75.0, NOW_MS - 10_000),
                ("STALE_BN_BG", "SWING_BREAKOUT", 99.0, NOW_MS - 5_000),
                ("FRESH_BG", "SCALP_REVERSION", 70.0, NOW_MS - 10_000),
            ],
        )
        con.executemany(
            "INSERT INTO candles VALUES (?,?,?,?,?,?,?,?,?)",
            [
                ("SWITCHEDUSDT", "5m", "binance", fresh_open_ts, 1.0, 1.1, 0.9, 1.0, 100.0),
                ("CURRENT_SWING", "5m", "binance", fresh_open_ts, 1.0, 1.1, 0.9, 1.0, 100.0),
                ("STALE_BN_BG", "5m", "binance", stale_open_ts, 1.0, 1.1, 0.9, 1.0, 100.0),
                ("STALE_BN_BG", "5m", "bitget", stale_open_ts, 1.0, 1.1, 0.9, 1.0, 100.0),
                ("FRESH_BG", "5m", "binance", stale_open_ts, 1.0, 1.1, 0.9, 1.0, 100.0),
                ("FRESH_BG", "5m", "bitget", fresh_open_ts, 1.0, 1.1, 0.9, 1.0, 100.0),
            ],
        )
        con.commit()

    active = mc.get_active_golden_pot_symbols(top_n=10, exclude_stale_5m=True, now_ms=NOW_MS)
    assert "STALE_BN_BG" not in active and "FRESH_BG" in active
    assert active.index("CURRENT_SWING") < active.index("SWITCHEDUSDT")
    assert active == ["CURRENT_SWING", "SWITCHEDUSDT", "FRESH_BG"]


def test_p3_gp_fetch_closed_candles_skips_bitget_when_binance_has_expected_closed_bar(tmp_path):
    expected_closed_ts = ((NOW_MS // rps.GP_BAR_MS) - 1) * rps.GP_BAR_MS
    late_now_ts = expected_closed_ts + rps.GP_BAR_MS + 180_000  # 180s > 120s stale_bar_max_age_ms, still same closed bar
    bn_df = _make_gp_breakout_5m_df(last_open_ts=expected_closed_ts)
    exchanges_called: List[str] = []

    class _RecordingLoader:
        async def get_candles(self, symbol: str, timeframe: str, limit: int = 400, exchange: str = "binance"):
            exchanges_called.append(exchange)
            return bn_df.copy()

    micro_db = str(tmp_path / "micro.db")
    _init_micro_db(micro_db, "AAAUSDT", late_now_ts)
    daemon = _make_daemon(tmp_path, micro_db, _RecordingLoader())
    out = asyncio.run(daemon._gp_fetch_closed_candles("AAAUSDT", late_now_ts))
    assert out is not None and int(out["timestamp"].iloc[-1]) == expected_closed_ts
    assert exchanges_called == ["binance"]
