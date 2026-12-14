"""Independent clean-window behavioral TDD test suite for Wave S8-2 ML contracts."""
from __future__ import annotations

import inspect, json, os, sqlite3, subprocess, sys
from contextlib import closing
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import joblib, numpy as np, pandas as pd, pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import model_trainer as mt  # noqa: E402
from agents.tape_reading_agent import TapeReadingAgent  # noqa: E402
from data.feature_engineering import FeatureEngineer  # noqa: E402
from learning_tracker import ModelEvolutionManager  # noqa: E402
from scripts import microstructure_collector as mc  # noqa: E402
from scripts.run_paper_simulation import PaperTradingDaemon  # noqa: E402
from smart_trade import PaperTradingEngine  # noqa: E402

MIN15_MS = 900_000
BASE_TS = 1_760_000_400_000

EXPECTED_DEAD_ML_FEATURES = frozenset({
    "ob_spread", "ob_imbalance", "macro_cpi", "macro_fedfunds", "macro_sp500",
})

EXPECTED_F0_NON_STATIONARY_EXTRA = frozenset({
    "dist_sma_200", "dist_sma_50", "macro_vix", "macro_dxy",
    "macro_regime_risk_off", "funding_rate", "funding_zscore",
})

EXPECTED_STATIONARY_F0_33 = frozenset({
    "macd_line", "macd_signal", "macd_hist", "macd_diff", "dist_sma_20", "dist_ema_9",
    "dist_ema_21", "rsi_14", "stoch_k", "stoch_d", "rsi_overbought", "rsi_oversold",
    "atr_pct", "natr_14", "bb_width", "bb_pband", "vol_sma_ratio", "volume_zscore_20",
    "dist_vwap_pct", "returns", "log_returns", "volatility_20", "hl_spread",
    "liquidity_sweep_bull", "liquidity_sweep_bear", "dist_resistance_pct", "dist_support_pct",
    "inside_bullish_fvg", "inside_bearish_fvg", "inside_bullish_ob", "inside_bearish_ob",
    "at_bullish_poi", "at_bearish_poi",
})


class _SymmetricSkillEstimator:
    """Picklable deterministic multiclass estimator with exact BUY/SELL mirror symmetry."""

    def __init__(self, gain: float = 2.0):
        self.gain = float(gain)
        self.classes_ = np.array([0, 1, 2], dtype=int)

    def predict_proba(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        z = arr[:, 0] if arr.ndim == 2 else arr
        logits = np.column_stack([np.zeros_like(z), self.gain * z, -self.gain * z])
        logits -= np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(logits)
        return exp_l / np.sum(exp_l, axis=1, keepdims=True)


class FakeLoader:
    """Named FakeLoader so PaperTradingDaemon skips live DB context enrichment."""

    async def get_candles(
        self, symbol: str, timeframe: str, limit: int = 400, exchange: str = "binance"
    ) -> pd.DataFrame:
        return pd.DataFrame()


def _make_regime_ohlcv(
    n: int = 1200, seed: int = 17, base_px: float = 100.0, tf_ms: int = MIN15_MS
) -> pd.DataFrame:
    """Build synthetic candles cycling through up-trend, consolidation, and down-trend regimes."""
    rng = np.random.default_rng(seed)
    ts = BASE_TS + np.arange(n, dtype=np.int64) * tf_ms
    close = np.empty(n, dtype=np.float64)
    open_ = np.empty(n, dtype=np.float64)
    high = np.empty(n, dtype=np.float64)
    low = np.empty(n, dtype=np.float64)
    vol = np.empty(n, dtype=np.float64)

    px = float(base_px)
    cycle_len = 72
    for i in range(n):
        phase = i % cycle_len
        o = px
        if phase < 24:
            # Upward impulse regime -> BUY triple-barrier outcomes
            ret = 0.0038 + float(rng.normal(0.0, 0.0005))
            c = o * np.exp(ret)
            wick = 0.0010
            v = 2600.0 + float(rng.uniform(0.0, 500.0))
        elif phase < 48:
            # Tight mean-reverting range -> HOLD outcomes (bounded below 1.4*ATR)
            alt = 0.0007 if (phase % 2 == 0) else -0.0007
            c = o * (1.0 + alt + float(rng.normal(0.0, 0.00015)))
            wick = 0.0018
            v = 900.0 + float(rng.uniform(0.0, 200.0))
        else:
            # Downward impulse regime -> SELL triple-barrier outcomes
            ret = -0.0038 + float(rng.normal(0.0, 0.0005))
            c = o * np.exp(ret)
            wick = 0.0010
            v = 2600.0 + float(rng.uniform(0.0, 500.0))

        open_[i] = o
        close[i] = c
        high[i] = max(o, c) * (1.0 + wick)
        low[i] = min(o, c) * (1.0 - wick)
        vol[i] = v
        px = c

    return pd.DataFrame({
        "timestamp": ts,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": vol,
    })


def _seed_cache_db(
    db_path: str, symbols: Tuple[str, ...], n: int = 1200, timeframe: str = "15m"
) -> Dict[str, pd.DataFrame]:
    """Create a synthetic SQLite candle cache for the requested symbols and timeframe."""
    tf_ms = 3_600_000 if timeframe == "1h" else MIN15_MS
    dfs: Dict[str, pd.DataFrame] = {}
    with closing(sqlite3.connect(db_path)) as con:
        con.executescript(
            "CREATE TABLE IF NOT EXISTS candles ("
            "  symbol TEXT, timeframe TEXT, exchange TEXT, timestamp INTEGER,"
            "  open REAL, high REAL, low REAL, close REAL, volume REAL"
            ");"
            "CREATE TABLE IF NOT EXISTS funding_rates ("
            "  symbol TEXT, exchange TEXT, timestamp INTEGER, funding_rate REAL"
            ");"
            "CREATE TABLE IF NOT EXISTS macro_daily_history ("
            "  series_name TEXT, date_str TEXT, value REAL"
            ");"
        )
        for idx, sym in enumerate(symbols):
            df = _make_regime_ohlcv(n=n, seed=17 + idx * 13, base_px=100.0 * (idx + 1), tf_ms=tf_ms)
            dfs[sym] = df
            con.executemany(
                "INSERT INTO candles VALUES (?,?,?,?,?,?,?,?,?)",
                [
                    (sym, timeframe, "binance", int(r.timestamp), float(r.open), float(r.high),
                     float(r.low), float(r.close), float(r.volume))
                    for r in df.itertuples(index=False)
                ],
            )
        con.commit()
    return dfs


def _make_daemon(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    model_paths: List[str],
    name: str,
) -> PaperTradingDaemon:
    """Instantiate PaperTradingDaemon isolated in tmp_path with monkeypatched 15m model paths."""
    monkeypatch.setattr(PaperTradingDaemon, "_scalp_ml15_paths", staticmethod(lambda: list(model_paths)))
    micro_db = str(tmp_path / f"micro_{name}.db")
    with closing(sqlite3.connect(micro_db)) as con:
        con.executescript(mc.SCHEMA)
        con.commit()
    core = SimpleNamespace(
        llm_assistant=None,
        consensus_judge=None,
        evaluate_multi_strategy=lambda **kw: {"directional_signal": {"direction": "HOLD"}},
    )
    engine = PaperTradingEngine(db_path=str(tmp_path / f"paper_{name}.db"), restore=False, core=core)
    return PaperTradingDaemon(
        engine=engine,
        loader=FakeLoader(),
        tape_agent=TapeReadingAgent(db_path=micro_db),
        enable_realtime_monitor=False,
        use_scalp_squeeze_ml15=False,
        enforce_gp_btc_macro=False,
        require_strict_tape_majors=False,
    )


def _assert_valid_probs(proba: np.ndarray) -> None:
    assert proba.ndim == 2 and proba.shape[1] == 3
    assert np.all(np.isfinite(proba))
    assert np.all((proba >= 0.0) & (proba <= 1.0))
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)


# --- Contract 1: Platt Directional Prior Equalization ---


def test_c1_platt_directional_prior_equalization_balances_imbalanced_holdout(tmp_path) -> None:
    assert mt.CalibratedMulticlassModel.VALID_METHODS == ("platt", "isotonic")
    sig = inspect.signature(mt.CalibratedMulticlassModel.__init__)
    assert sig.parameters["method"].default == "platt"
    assert sig.parameters["balance_directional_priors"].default is True

    with pytest.raises(ValueError):
        mt.CalibratedMulticlassModel(_SymmetricSkillEstimator(), method="invalid")

    rng = np.random.default_rng(101)
    # Realistic moderate symmetric skill (AUC ~0.65), with 3:1 SELL vs BUY holdout counts (180 vs 60)
    x_hold = rng.normal(0.0, 1.0, 180)
    x_buy = rng.normal(0.45, 1.0, 60)
    x_sell = rng.normal(-0.45, 1.0, 180)
    X_cal = np.concatenate([x_hold, x_buy, x_sell]).reshape(-1, 1)
    y_cal = np.concatenate([
        np.zeros(len(x_hold), dtype=int),
        np.ones(len(x_buy), dtype=int),
        np.full(len(x_sell), 2, dtype=int),
    ])

    # Exact symmetric evaluation grid centered around zero
    X_eval = np.linspace(-1.2, 1.2, 241).reshape(-1, 1)

    base_est = _SymmetricSkillEstimator(gain=0.8)
    cal_bal = mt.CalibratedMulticlassModel(base_est, method="platt")
    assert cal_bal.method == "platt"
    assert cal_bal.balance_directional_priors is True
    cal_bal.fit(X_cal, y_cal)

    cal_unw = mt.CalibratedMulticlassModel(base_est, method="platt", balance_directional_priors=False)
    cal_unw.fit(X_cal, y_cal)

    p_bal = cal_bal.predict_proba(X_eval)
    p_unw = cal_unw.predict_proba(X_eval)
    _assert_valid_probs(p_bal)
    _assert_valid_probs(p_unw)

    mean_buy_bal = float(np.mean(p_bal[:, 1]))
    mean_sell_bal = float(np.mean(p_bal[:, 2]))
    skew_bal = max(mean_buy_bal, mean_sell_bal) / max(min(mean_buy_bal, mean_sell_bal), 1e-12)
    assert skew_bal <= 1.8, f"Balanced Platt skew ratio {skew_bal:.3f} > 1.8"

    # Explicit opt-out preserves unweighted behavior where 3:1 SELL tail inflates P(SELL) over P(BUY)
    mean_buy_unw = float(np.mean(p_unw[:, 1]))
    mean_sell_unw = float(np.mean(p_unw[:, 2]))
    skew_unw = mean_sell_unw / max(mean_buy_unw, 1e-12)
    assert skew_unw > 1.8 and skew_unw > skew_bal

    preds = cal_bal.predict(X_eval)
    assert set(np.unique(preds)).issubset({0, 1, 2})

    # Isotonic method remains intact and picklable
    cal_iso = mt.CalibratedMulticlassModel(base_est, method="isotonic").fit(X_cal, y_cal)
    p_iso = cal_iso.predict_proba(X_eval)
    _assert_valid_probs(p_iso)

    pkl_path = tmp_path / "cal_platt.joblib"
    joblib.dump(cal_bal, pkl_path)
    cal_reloaded = joblib.load(pkl_path)
    assert np.allclose(cal_reloaded.predict_proba(X_eval), p_bal, atol=1e-12)


def test_c1_platt_handles_small_or_missing_class_gracefully() -> None:
    base_est = _SymmetricSkillEstimator()
    X_small = np.array([[0.1], [0.2], [-0.3], [0.4]])
    y_small = np.array([0, 1, 2, 1])
    cal = mt.CalibratedMulticlassModel(base_est, method="platt", balance_directional_priors=True).fit(X_small, y_small)
    _assert_valid_probs(cal.predict_proba(np.linspace(-1.0, 1.0, 11).reshape(-1, 1)))


# --- Contract 2: Stationary F0 Exclusion & End-to-End 15m Retrain ---


def test_c2_feature_exclusion_constants_and_disjoint_contract() -> None:
    assert hasattr(mt, "DEAD_ML_FEATURES")
    assert mt.DEAD_ML_FEATURES == EXPECTED_DEAD_ML_FEATURES
    assert hasattr(mt, "F0_TECH_NON_STATIONARY_EXTRA")
    assert EXPECTED_F0_NON_STATIONARY_EXTRA.issubset(mt.F0_TECH_NON_STATIONARY_EXTRA)
    assert mt.DEAD_ML_FEATURES.isdisjoint(mt.F0_TECH_NON_STATIONARY_EXTRA)
    assert EXPECTED_STATIONARY_F0_33.isdisjoint(mt.DEAD_ML_FEATURES)
    assert EXPECTED_STATIONARY_F0_33.isdisjoint(mt.F0_TECH_NON_STATIONARY_EXTRA)


@pytest.mark.parametrize("model_type", ["lgbm", "rf"])
def test_c2_run_15m_retraining_cycle_end_to_end_bundle_and_daemon_load(
    tmp_path, monkeypatch: pytest.MonkeyPatch, model_type: str
) -> None:
    db_path = str(tmp_path / f"cache_15m_{model_type}.db")
    model_dir = tmp_path / f"models_{model_type}"
    _seed_cache_db(db_path, ("BTCUSDT", "ETHUSDT"), n=1200, timeframe="15m")

    mgr = ModelEvolutionManager(db_path=db_path, model_dir=str(model_dir))
    res = mgr.run_15m_retraining_cycle(
        symbols=("BTCUSDT", "ETHUSDT"),
        max_candles=25_000,
        model_type=model_type,
        calibration_method="platt",
    )
    assert res["status"] == "PROMOTED", f"15m retrain failed to promote: {res}"
    assert res["timeframe"] == "15m"
    assert res["calibration_method"] == "platt"
    assert res["features_count"] == 33
    assert res["anti_collapse_passed"] is True

    bundle_path = model_dir / f"{model_type}_15m_v1.joblib"
    assert bundle_path.exists()
    bundle = mt.ModelTrainer.load_model(str(bundle_path))

    fnames = list(bundle["feature_names"])
    assert len(fnames) == 33
    assert set(fnames) == EXPECTED_STATIONARY_F0_33
    assert mt.DEAD_ML_FEATURES.isdisjoint(fnames)
    assert mt.F0_TECH_NON_STATIONARY_EXTRA.isdisjoint(fnames)
    assert bundle.get("calibration_schema") == "dir_eq_platt_v1"
    assert bundle.get("calibration_method") == "platt"
    assert bundle.get("horizon") == 8
    assert bundle.get("multiple_tp") == pytest.approx(1.4)
    assert bundle.get("multiple_sl") == pytest.approx(1.4)
    assert isinstance(bundle["model"], mt.CalibratedMulticlassModel)

    daemon = _make_daemon(tmp_path, monkeypatch, [str(bundle_path)], name=f"load_{model_type}")
    loaded = daemon._load_scalp_ml15_models()
    assert len(loaded) == 1
    assert list(loaded[0]["feature_names"]) == fnames

    df_feat = FeatureEngineer().compute_all_features(
        _make_regime_ohlcv(n=300, seed=77), drop_na=False
    )
    probs = daemon._predict_scalp_ml15_probs(df_feat.iloc[-1], df_feat=df_feat, sym="BTCUSDT")
    assert probs is not None and len(probs) == 2
    p_buy, p_sell = probs
    assert np.isfinite(p_buy) and np.isfinite(p_sell)
    assert 0.0 <= p_buy <= 1.0 and 0.0 <= p_sell <= 1.0
    assert (p_buy + p_sell) <= 1.0 + 1e-9


# --- Contract 3: Subprocess ml_retrain_worker.py --mode 15m ---


def test_c3_ml_retrain_worker_subprocess_15m_produces_clean_json_and_dir_eq_bundle(tmp_path) -> None:
    db_path = str(tmp_path / "worker_15m.db")
    model_dir = tmp_path / "worker_models"
    model_dir.mkdir(parents=True, exist_ok=True)
    _seed_cache_db(db_path, ("BTCUSDT", "ETHUSDT", "SOLUSDT"), n=1200, timeframe="15m")

    clean_env = {
        k: v for k, v in os.environ.items()
        if k not in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "MALLOC_ARENA_MAX")
    }
    proc = subprocess.run(
        [
            sys.executable,
            os.path.join(ROOT, "scripts", "ml_retrain_worker.py"),
            "--mode", "15m",
            "--db-path", db_path,
            "--model-dir", str(model_dir),
            "--calibration", "platt",
            "--models", "lgbm,rf",
        ],
        cwd=ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1, f"Expected single-line JSON on stdout, got: {proc.stdout!r}"
    payload = json.loads(lines[0])

    assert payload["ok"] is True
    assert payload["mode"] == "15m"
    assert payload["reports_1h"] == {}
    assert payload["promoted_15m"] is True
    assert set(payload["reports_15m"]) == {"lgbm", "rf"}

    for mtype in ("lgbm", "rf"):
        rep = payload["reports_15m"][mtype]
        assert rep["status"] == "PROMOTED", rep
        assert rep["features_count"] == 33
        bpath = model_dir / f"{mtype}_15m_v1.joblib"
        assert bpath.exists()
        bundle = mt.ModelTrainer.load_model(str(bpath))
        assert bundle.get("calibration_schema") == "dir_eq_platt_v1"
        assert set(bundle["feature_names"]) == EXPECTED_STATIONARY_F0_33
        assert mt.DEAD_ML_FEATURES.isdisjoint(bundle["feature_names"])
        assert mt.F0_TECH_NON_STATIONARY_EXTRA.isdisjoint(bundle["feature_names"])


# --- Contract 4: Candidate 15m Bundle Smoke & Symmetry (Read-Only) ---


def test_c4_candidate_15m_bundles_readonly_schema_and_daemon_predict_smoke(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cand_dir = os.path.join(ROOT, "models_s82_candidate") if os.path.isdir(os.path.join(ROOT, "models_s82_candidate")) else os.path.join(ROOT, "models")
    cand_paths = [
        os.path.join(cand_dir, "lgbm_15m_v1.joblib"),
        os.path.join(cand_dir, "rf_15m_v1.joblib"),
    ]
    for path in cand_paths:
        assert os.path.isfile(path), f"Candidate artifact missing: {path}"
        bundle = joblib.load(path)
        fnames = list(bundle["feature_names"])
        assert len(fnames) == 33
        assert set(fnames) == EXPECTED_STATIONARY_F0_33
        assert mt.DEAD_ML_FEATURES.isdisjoint(fnames)
        assert mt.F0_TECH_NON_STATIONARY_EXTRA.isdisjoint(fnames)
        assert bundle.get("calibration_schema") == "dir_eq_platt_v1"
        assert bundle.get("calibration_method") == "platt"
        assert bundle.get("horizon") == 8
        assert bundle.get("multiple_tp") == pytest.approx(1.4)
        assert bundle.get("multiple_sl") == pytest.approx(1.4)
        assert isinstance(bundle["model"], mt.CalibratedMulticlassModel)

    daemon = _make_daemon(tmp_path, monkeypatch, cand_paths, name="cand_smoke")
    assert len(daemon._scalp_ml15_models) == 2

    df_synth = _make_regime_ohlcv(n=350, seed=42)
    df_feat = FeatureEngineer().compute_all_features(df_synth, drop_na=False).iloc[210:].reset_index(drop=True)

    # Exercise directional/sideways bars plus explicit invalid S/R NaN branch
    sample_rows: List[Dict[str, Any]] = [
        df_feat.iloc[10].to_dict(),
        df_feat.iloc[35].to_dict(),
        df_feat.iloc[60].to_dict(),
        {**{k: 0.0 for k in EXPECTED_STATIONARY_F0_33}, "nearest_bsl": -1.0, "nearest_ssl": np.nan},
    ]
    seen_buy: List[float] = []
    seen_sell: List[float] = []
    for row in sample_rows:
        probs = daemon._predict_scalp_ml15_probs(row, df_feat=df_feat, sym="BTCUSDT")
        assert probs is not None and len(probs) == 2
        p_buy, p_sell = probs
        assert np.isfinite(p_buy) and np.isfinite(p_sell)
        assert 0.0 <= p_buy <= 1.0 and 0.0 <= p_sell <= 1.0
        assert (p_buy + p_sell) <= 1.0 + 1e-9
        seen_buy.append(float(p_buy))
        seen_sell.append(float(p_sell))

    assert any(p > 0.0 for p in seen_buy)
    assert any(p > 0.0 for p in seen_sell)


# --- Contract 5: 1H Retrain Defaults & Mandatory Joint Gate (No Auto-Bypass) ---


def test_c5_1h_retraining_defaults_and_no_joint_gate_bypass(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    sig = inspect.signature(ModelEvolutionManager.run_retraining_cycle)
    assert sig.parameters["horizon"].default == 5
    assert sig.parameters["multiple_tp"].default == pytest.approx(1.2)
    assert sig.parameters["multiple_sl"].default == pytest.approx(1.2)
    assert sig.parameters["class_weight"].default == "balanced"

    db_path, model_dir = str(tmp_path / "cache_1h.db"), tmp_path / "models_1h"
    model_dir.mkdir(parents=True, exist_ok=True)
    _seed_cache_db(db_path, ("BTCUSDT",), n=900, timeframe="1h")

    compat_champ_metrics = {
        "log_loss": 0.05,
        "roc_auc_ovr": 0.999,
        "emitted_signals_accuracy": 0.999,
        "f1_macro": 0.95,
        "class_precisions": {"class_0_precision": 0.95, "class_1_precision": 0.95, "class_2_precision": 0.95},
        "predicted_class_shares": {"class_0_share": 0.40, "class_1_share": 0.30, "class_2_share": 0.30},
    }
    champ_path = model_dir / "lgbm_model_v1.joblib"
    mgr = ModelEvolutionManager(db_path=db_path, model_dir=str(model_dir))
    df_tmp_fe = FeatureEngineer().compute_all_features(_make_regime_ohlcv(n=300, seed=17, tf_ms=3_600_000), drop_na=False)
    expected_ordered_33 = [
        c for c in df_tmp_fe.select_dtypes(include=["number"]).columns
        if c in EXPECTED_STATIONARY_F0_33
    ]
    joblib.dump({
        "model": _SymmetricSkillEstimator(),
        "feature_names": expected_ordered_33,
        "horizon": 5, "multiple_tp": 1.2, "multiple_sl": 1.2, "calibration_schema": "dir_eq_platt_v1",
        "metrics": compat_champ_metrics,
    }, champ_path)

    joint_calls: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    orig_joint = mgr.evaluate_challenger_joint

    def _spy_joint(champion_metrics: Dict[str, Any], challenger_metrics: Dict[str, Any]) -> Tuple[bool, str]:
        joint_calls.append((champion_metrics, challenger_metrics))
        return orig_joint(champion_metrics, challenger_metrics)

    monkeypatch.setattr(mgr, "evaluate_challenger_joint", _spy_joint)

    # Compatible healthy 33-feat dir_eq_platt_v1 champion MUST still go through evaluate_challenger_joint
    res_def = mgr.run_retraining_cycle(symbol="BTCUSDT", symbols=("BTCUSDT",), timeframe="1h", model_type="lgbm")
    assert len(joint_calls) == 1 and res_def["status"] == "RETAINED"
    assert joblib.load(champ_path)["feature_names"] == expected_ordered_33

    # Legacy incompatible champion (feature + calibration schema + target spec mismatch) recovers via S9-B
    joblib.dump({
        "model": _SymmetricSkillEstimator(),
        "feature_names": ["legacy_feat_a", "legacy_feat_b"],
        "horizon": 5, "multiple_tp": 1.2, "multiple_sl": 1.2, "calibration_schema": None,
        "metrics": compat_champ_metrics,
    }, champ_path)
    res_mis = mgr.run_retraining_cycle(
        symbol="BTCUSDT", symbols=("BTCUSDT",), timeframe="1h", model_type="lgbm",
        horizon=16, multiple_tp=1.5, multiple_sl=1.5, class_weight=None,
    )
    assert len(joint_calls) == 1 and res_mis["status"] == "PROMOTED"
    assert res_mis["anti_collapse_passed"] is True
    assert res_mis["recovery_reason"] is not None
    assert joblib.load(champ_path)["feature_names"] == expected_ordered_33
