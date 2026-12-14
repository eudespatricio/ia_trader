#!/usr/bin/env python3
"""scripts/eval_s10b_directional_1h_redesign.py - Wave S10-B Causal Redesign & 11-Point Gate OOS."""
from __future__ import annotations

import argparse, glob, hashlib, json, multiprocessing as mp, os, shutil, sys, tempfile, time, warnings
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Sequence, Tuple

for _k, _v in (("OMP_NUM_THREADS", "12"), ("OPENBLAS_NUM_THREADS", "2"), ("MKL_NUM_THREADS", "2"), ("MALLOC_ARENA_MAX", "2")):
    os.environ.setdefault(_k, _v)

import numpy as np, pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import log_loss, roc_auc_score  # noqa: E402

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover
    lgb = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

from agents.macro_agent import MacroAgent  # noqa: E402
from agents.onchain_agent import OnChainAgent  # noqa: E402
from agents.orderflow_agent import OrderFlowAgent  # noqa: E402
from agents.risk_sentinel_agent import RiskSentinelAgent  # noqa: E402
from agents.sentiment_agent import SentimentAgent  # noqa: E402
from agents.technical_agent import TechnicalAgent, _DefaultMLEnsemble, _disable_estimator_parallelism  # noqa: E402
from consensus_judge import ConsensusJudge  # noqa: E402
from core import TradingCore  # noqa: E402
from learning_tracker import DEFAULT_ML_1H_MAX_CANDLES, ML_1H_TRAINING_SYMBOLS, ModelEvolutionManager  # noqa: E402
from leverage_policy import decide_leverage  # noqa: E402
from ml_two_stage import _BinaryMetaCalibrator, _compute_binary_ece, compute_brier_skill_score, create_asymmetric_meta_labels  # noqa: E402
from model_trainer import DEAD_ML_FEATURES, F0_TECH_NON_STATIONARY_EXTRA, PurgedTimeSeriesSplit  # noqa: E402
from scripts.eval_s8_wave1_oos import CONF_MIN, DIR_SYMS, SCALP_SYMS, _build_sd_task, compute_btc_1h_regimes, load_binance_candles, prior_sharpe_variance_floor  # noqa: E402
from scripts.eval_s9b_ml1h_oos import NON_STAT, OPT_NAN, _fit_single_task, _prepare_cutoff_features  # noqa: E402
from scripts.eval_s9b_portfolio_reference import DIR_P, _fit_causal_ens  # noqa: E402
from scripts.majors_s6_sim import B1H, FastCachedEnricher, SD, _PrecomputedEnsemble, load_funding_map, ro_connect, sanitize_json  # noqa: E402
from scripts.run_paper_simulation import PaperTradingDaemon  # noqa: E402
from scripts.s10b_directional_1h_autopsy import (  # noqa: E402
    COST_SIDE, F0_COLS_COUNT, OOS_REF_MS, PILOT_MS, Y2024, Y2025, Y2026,
    align_4h_to_1h_causal, classify_technical_trigger_source, collect_other_3_strats, compute_calendar_uniqueness_weights,
    run_forensic_autopsy, side_align_f0_features, simulate_ladder_with_anatomy, simulate_unified_ledger_ext,
)
from statistical_rigor import TRIAL_LOG_PATH, bootstrap_performance_metrics, deflated_sharpe_ratio, get_prior_trials_count, log_trial, probability_of_backtest_overfitting  # noqa: E402

CACHE_DB, MICRO_DB = os.path.join(ROOT, "datasets", "market_cache.db"), os.path.join(ROOT, "datasets", "microstructure.db")
OUT_JSON = os.path.join(ROOT, "datasets", "reports", "s10b_directional_1h_oos_20261214.json")
GW: Dict[str, Any] = {}


def _log(msg: str) -> None: print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


def _snapshot_protected() -> Dict[str, str]:
    return {".env": _sha256_file(os.path.join(ROOT, ".env")), **{f"models/{os.path.basename(p)}": _sha256_file(p) for p in sorted(glob.glob(os.path.join(ROOT, "models", "*.joblib")))}}


class BinaryMetaEnsemble:
    """Calibrated LGBM+RF binary meta-classifier over side-aligned 33 F0 features."""

    def __init__(self, lgbm_est: Any, lgbm_cal: _BinaryMetaCalibrator, rf_est: Any, rf_cal: _BinaryMetaCalibrator, fcols: Sequence[str]):
        self.lgbm_est, self.lgbm_cal, self.rf_est, self.rf_cal, self.fcols = lgbm_est, lgbm_cal, rf_est, rf_cal, list(fcols)

    @staticmethod
    def _prep_frame(df_aligned: pd.DataFrame, keep_opt_nan: bool) -> pd.DataFrame:
        out = df_aligned.replace([np.inf, -np.inf], np.nan).copy()
        fill_cols = [c for c in out.columns if not (keep_opt_nan and c in OPT_NAN)]
        if fill_cols:
            out[fill_cols] = out[fill_cols].fillna(0.0)
        return out

    @staticmethod
    def _pos_p(est: Any, X: pd.DataFrame) -> np.ndarray:
        raw = np.asarray(est.predict_proba(X), dtype=np.float64)
        if raw.ndim == 1:
            return np.clip(raw, 1e-6, 1.0 - 1e-6)
        cls = np.asarray(getattr(est, "classes_", [0, 1]))
        pos = np.where(cls == 1)[0]
        return np.clip(np.nan_to_num(raw[:, int(pos[0])] if len(pos) > 0 else raw[:, -1], nan=0.5), 1e-6, 1.0 - 1e-6)

    def predict_meta(self, df_f0: pd.DataFrame, sides: np.ndarray) -> np.ndarray:
        df_slice = df_f0[self.fcols].copy()
        for lvl_c, dst_c in (("nearest_bsl", "dist_resistance_pct"), ("nearest_ssl", "dist_support_pct")):
            if lvl_c in df_f0.columns and dst_c in df_slice.columns:
                lv = pd.to_numeric(df_f0[lvl_c], errors="coerce").to_numpy(dtype=np.float64)
                if np.any(bad := ~np.isfinite(lv) | (lv <= 0.0)):
                    df_slice[dst_c] = np.where(bad, np.nan, pd.to_numeric(df_slice[dst_c], errors="coerce").to_numpy(dtype=np.float64))
        aligned = side_align_f0_features(df_slice, sides, self.fcols)
        pl = self.lgbm_cal.transform(self._pos_p(self.lgbm_est, self._prep_frame(aligned, True)))
        pr = self.rf_cal.transform(self._pos_p(self.rf_est, self._prep_frame(aligned, False)))
        return np.clip(0.5 * (pl + pr), 0.0, 1.0)


def _bin_metrics(y_true: np.ndarray, p_pred: np.ndarray) -> Dict[str, Any]:
    if len(y_true) < 5:
        return {"n": int(len(y_true)), "roc_auc": 0.5, "brier": 0.25, "bss": 0.0, "ece": 0.0, "log_loss": 0.693}
    p_c, yi = np.clip(np.asarray(p_pred, dtype=np.float64), 1e-6, 1.0 - 1e-6), np.asarray(y_true, dtype=np.int64)
    auc = float(roc_auc_score(yi, p_c)) if 0 < int((yi == 1).sum()) < len(yi) else 0.5
    return {"n": int(len(yi)), "base_rate": round(float(yi.mean()), 4), "roc_auc": round(auc, 4), "brier": round(float(np.mean((p_c - yi) ** 2)), 4), "bss": round(compute_brier_skill_score(yi, p_c), 4), "ece": round(_compute_binary_ece(yi, p_c, n_bins=10), 4), "log_loss": round(float(log_loss(yi, np.column_stack([1.0 - p_c, p_c]), labels=[0, 1])), 4)}


def _fit_bin_with_purged_platt(X_raw: pd.DataFrame, y_arr: np.ndarray, w_arr: np.ndarray, ts_arr: np.ndarray, keep_opt_nan: bool, est_fn: Callable[[], Any], horizon: int) -> Tuple[Any, _BinaryMetaCalibrator, np.ndarray]:
    Xp = BinaryMetaEnsemble._prep_frame(X_raw, keep_opt_nan)
    splitter = PurgedTimeSeriesSplit(n_splits=(4 if len(Xp) >= 240 else 3), horizon_embargo=horizon, min_train_ratio=0.35)
    eff_emb = splitter.resolve_embargo_ms(ts_arr, embargo_ms=float(horizon) * float(B1H))
    oof_raw, oof_cal = np.full(len(Xp), np.nan, dtype=np.float64), np.full(len(Xp), np.nan, dtype=np.float64)
    for tr_i, te_i in splitter.split(Xp, timestamps=ts_arr, embargo_ms=eff_emb):
        assert int(ts_arr[te_i].min()) - int(ts_arr[tr_i].max()) >= int(eff_emb), "Purged Platt embargo violated"
        if len(np.unique(y_arr[tr_i])) < 2: continue
        m_fold = est_fn(); m_fold.fit(Xp.iloc[tr_i], y_arr[tr_i], sample_weight=w_arr[tr_i])
        fold_raw = BinaryMetaEnsemble._pos_p(m_fold, Xp.iloc[te_i])
        mask_prev = np.isfinite(oof_raw) & (ts_arr <= int(ts_arr[tr_i].max()))
        if int(mask_prev.sum()) >= 20 and len(np.unique(y_arr[mask_prev])) >= 2:
            oof_cal[te_i] = _BinaryMetaCalibrator("platt").fit(oof_raw[mask_prev], y_arr[mask_prev], sample_weight=w_arr[mask_prev]).transform(fold_raw)
        oof_raw[te_i] = fold_raw
    valid, cal = np.isfinite(oof_raw), _BinaryMetaCalibrator("platt")
    if int(valid.sum()) >= 20 and len(np.unique(y_arr[valid])) >= 2: cal.fit(oof_raw[valid], y_arr[valid], sample_weight=w_arr[valid])
    else: cal = _BinaryMetaCalibrator("none")
    final_est = est_fn(); final_est.fit(Xp, y_arr, sample_weight=w_arr)
    return _disable_estimator_parallelism(final_est), cal, oof_cal


def fit_causal_binary_meta_ensemble(
    per_sym_feats: Dict[str, pd.DataFrame], primary_sides_by_sym: Dict[str, np.ndarray], fcols: Sequence[str],
    cutoff_ms: int, horizon: int = 48, tp_mult: float = 2.5, sl_mult: float = 2.0, cost_rt: float = 0.0016,
) -> Tuple[Any, Dict[str, Any]]:
    """Train causal binary meta-classifier ONLY on primary-trigger bars with purged Platt calibration."""
    cols = list(fcols)
    if len(cols) != F0_COLS_COUNT or not DEAD_ML_FEATURES.isdisjoint(cols) or not F0_TECH_NON_STATIONARY_EXTRA.isdisjoint(cols):
        raise RuntimeError(f"Feature contract violation: n={len(cols)}")
    if "funding_rate" in cols or "funding_zscore" in cols or not NON_STAT.isdisjoint(cols):
        raise RuntimeError("Non-stationary or funding column leaked into F0 set")
    if lgb is None:
        raise RuntimeError("lightgbm is required for fit_causal_binary_meta_ensemble")

    max_entry_ts, xp, yp, tp, sp, op = int(cutoff_ms) - int(horizon) * B1H, [], [], [], [], []
    for sym, df_s in per_sym_feats.items():
        sides, ts_s = np.asarray(primary_sides_by_sym[sym], dtype=np.float64), df_s["timestamp"].to_numpy(np.int64)
        ym, _, offs = create_asymmetric_meta_labels(df_s, sides, horizon=horizon, tp_mult=tp_mult, sl_mult=sl_mult, round_trip_cost_pct=cost_rt)
        ym_a, of_a = ym.to_numpy(np.float64), offs.to_numpy(np.int64)
        keep = (sides != 0.0) & np.isfinite(ym_a) & (ts_s < max_entry_ts)
        if not np.any(keep):
            continue
        xp.append(side_align_f0_features(df_s.loc[keep, cols], sides[keep], cols).reset_index(drop=True))
        yp.append(ym_a[keep].astype(np.int64)); tp.append(ts_s[keep]); op.append(of_a[keep]); sp.append(np.full(int(keep.sum()), sym, dtype=object))
    if not xp:
        raise ValueError(f"Zero primary-trigger samples available before cutoff {cutoff_ms}")

    X_cat, y_cat, t_cat, o_cat, s_cat = pd.concat(xp, ignore_index=True), np.concatenate(yp), np.concatenate(tp), np.concatenate(op), np.concatenate(sp)
    ord_i = np.argsort(t_cat, kind="mergesort")
    X_s, y_s, t_s, o_s, s_s = X_cat.iloc[ord_i].reset_index(drop=True), y_cat[ord_i], t_cat[ord_i], o_cat[ord_i], s_cat[ord_i]
    max_train_ts = int(t_s[-1])
    assert max_train_ts + int(horizon) * B1H < int(cutoff_ms), f"Lookahead violation: {max_train_ts} vs {cutoff_ms}"
    w_s = compute_calendar_uniqueness_weights(t_s, o_s, group_ids=s_s, bar_ms=B1H)

    lgb_est, lgb_cal, oof_l = _fit_bin_with_purged_platt(X_s, y_s, w_s, t_s, True, lambda: lgb.LGBMClassifier(objective="binary", max_depth=3, num_leaves=7, min_child_samples=40, n_estimators=150, learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight="balanced", n_jobs=6, random_state=42, verbosity=-1), horizon)
    rf_est, rf_cal, oof_r = _fit_bin_with_purged_platt(X_s, y_s, w_s, t_s, False, lambda: RandomForestClassifier(max_depth=5, min_samples_leaf=30, n_estimators=200, class_weight="balanced", n_jobs=6, random_state=42), horizon)
    v_ens = np.isfinite(oof_l) & np.isfinite(oof_r)
    manifest = {
        "n_samples": int(len(X_s)), "n_features": len(cols), "cutoff_ts_ms": int(cutoff_ms), "max_train_ts": max_train_ts,
        "max_label_end_ts": max_train_ts + int(horizon) * B1H, "zero_lookahead_asserted": bool(max_train_ts + int(horizon) * B1H < int(cutoff_ms)),
        "base_rate": round(float(y_s.mean()), 4), "oof_lgbm": _bin_metrics(y_s[np.isfinite(oof_l)], oof_l[np.isfinite(oof_l)]),
        "oof_rf": _bin_metrics(y_s[np.isfinite(oof_r)], oof_r[np.isfinite(oof_r)]),
        "oof_ensemble": _bin_metrics(y_s[v_ens], 0.5 * (oof_l[v_ens] + oof_r[v_ens])) if np.any(v_ens) else _bin_metrics(np.empty(0), np.empty(0)),
    }
    return BinaryMetaEnsemble(lgb_est, lgb_cal, rf_est, rf_cal, cols), manifest


def _vec_risk_sentinel_ok(df: pd.DataFrame) -> np.ndarray:
    c, atr, vol = df["close"].to_numpy(float), pd.to_numeric(df["atr_14"], errors="coerce").to_numpy(float), df["volume"].to_numpy(float)
    natr, vz = pd.to_numeric(df["natr_14"], errors="coerce").to_numpy(float), pd.to_numeric(df["volume_zscore_20"], errors="coerce").to_numpy(float)
    atr_med = pd.to_numeric(df["atr_14"], errors="coerce").shift(1).rolling(48, min_periods=5).median().to_numpy(float)
    vol_sma = pd.to_numeric(df["vol_sma_20"], errors="coerce").to_numpy(float)
    ok = np.isfinite(c) & (c > 0.0) & np.isfinite(atr) & (atr > 0.0) & np.isfinite(natr) & (natr <= 12.0) & np.isfinite(vz)
    ok &= ~((np.isfinite(atr_med) & (atr_med > 0.0)) & ((atr / np.where(atr_med > 0.0, atr_med, 1.0)) > 2.5))
    ok &= ~((np.isfinite(vol_sma) & (vol_sma > 0.0)) & ((vol / np.where(vol_sma > 0.0, vol_sma, 1.0)) < 0.15))
    return ok


def _apply_row_sr_filter(df: pd.DataFrame, buy_m: np.ndarray, sell_m: np.ndarray, row_sr_fn: Callable[[str, Dict[str, Any]], Any]) -> np.ndarray:
    out = np.zeros(len(df), dtype=np.int64)
    for i in np.nonzero(buy_m | sell_m)[0]:
        dr = "BUY" if buy_m[i] else "SELL"
        if not bool(row_sr_fn(dr, df.iloc[i].to_dict())):
            out[i] = 1 if dr == "BUY" else -1
    return out


def generate_d1_primary_signals(sd: SD, row_sr_fn: Callable[[str, Dict[str, Any]], Any]) -> np.ndarray:
    """D1 primary 1h structural breakout (+1 BUY, -1 SELL, 0 HOLD)."""
    df = sd.df
    h20, l20 = df["high"].astype(float).shift(1).rolling(20, min_periods=20).max().to_numpy(float), df["low"].astype(float).shift(1).rolling(20, min_periods=20).min().to_numpy(float)
    c, sma200 = df["close"].astype(float).to_numpy(float), pd.to_numeric(df["sma_200"], errors="coerce").to_numpy(float)
    e21, s50 = pd.to_numeric(df["ema_21"], errors="coerce").to_numpy(float), pd.to_numeric(df["sma_50"], errors="coerce").to_numpy(float)
    d200, vz, natr = pd.to_numeric(df["dist_sma_200"], errors="coerce").to_numpy(float), pd.to_numeric(df["volume_zscore_20"], errors="coerce").to_numpy(float), pd.to_numeric(df["natr_14"], errors="coerce").to_numpy(float)
    base_ok = _vec_risk_sentinel_ok(df) & np.isfinite(sma200) & (sma200 > 0.0) & np.isfinite(e21) & np.isfinite(s50) & np.isfinite(d200) & (vz >= 0.5) & (natr >= 0.40)
    b_m = base_ok & np.isfinite(h20) & (c > h20) & (c > sma200) & (e21 > s50) & (d200 >= 0.0) & (d200 <= 0.15)
    s_m = base_ok & np.isfinite(l20) & (c < l20) & (c < sma200) & (e21 < s50) & (d200 >= -0.15) & (d200 <= 0.0)
    return _apply_row_sr_filter(df, b_m, s_m, row_sr_fn)


def generate_d2_signals(sd: SD, htf4h: pd.DataFrame, btc_reg: np.ndarray, row_sr_fn: Callable[[str, Dict[str, Any]], Any]) -> np.ndarray:
    """D2 causal 4h+1h trend-following & ADX chop-rejected symmetric signal (+1/-1/0)."""
    df, reg = sd.df, np.asarray(btc_reg, dtype=object)
    c4, e21_4, s50_4, s200_4, adx4 = (htf4h[k].to_numpy(float) for k in ("c_4h", "ema_21_4h", "sma_50_4h", "sma_200_4h", "adx_14_4h"))
    chop_ok = np.isfinite(adx4) & np.isfinite(c4) & np.isfinite(e21_4) & np.isfinite(s50_4) & np.isfinite(s200_4) & (adx4 >= 20.0) & ~((reg == "SIDEWAYS_RANGE") & (adx4 < 25.0))
    o1, h1, l1, c1 = (df[k].astype(float).to_numpy(float) for k in ("open", "high", "low", "close"))
    h24, l24 = df["high"].astype(float).shift(1).rolling(24, min_periods=24).max().to_numpy(float), df["low"].astype(float).shift(1).rolling(24, min_periods=24).min().to_numpy(float)
    e21_1, s50_1 = pd.to_numeric(df["ema_21"], errors="coerce").to_numpy(float), pd.to_numeric(df["sma_50"], errors="coerce").to_numpy(float)
    d200_1, rsi = pd.to_numeric(df["dist_sma_200"], errors="coerce").to_numpy(float), pd.to_numeric(df["rsi_14"], errors="coerce").to_numpy(float)
    vz, natr = pd.to_numeric(df["volume_zscore_20"], errors="coerce").to_numpy(float), pd.to_numeric(df["natr_14"], errors="coerce").to_numpy(float)
    base_ok = _vec_risk_sentinel_ok(df) & chop_ok & np.isfinite(e21_1) & np.isfinite(s50_1) & np.isfinite(d200_1) & np.isfinite(rsi) & (natr >= 0.45) & (vz >= 0.0)
    b_trig = (np.isfinite(h24) & (c1 > h24)) | ((l1 <= e21_1 * 1.003) & (c1 > o1) & (rsi >= 45.0) & (rsi <= 68.0))
    s_trig = (np.isfinite(l24) & (c1 < l24)) | ((h1 >= e21_1 * 0.997) & (c1 < o1) & (rsi >= 32.0) & (rsi <= 55.0))
    b_m = base_ok & (c4 > e21_4) & (e21_4 > s50_4) & (c4 > s200_4) & (c1 > e21_1) & (e21_1 > s50_1) & b_trig & (d200_1 >= 0.0) & (d200_1 <= 0.12)
    s_m = base_ok & (c4 < e21_4) & (e21_4 < s50_4) & (c4 < s200_4) & (c1 < e21_1) & (e21_1 < s50_1) & s_trig & (d200_1 >= -0.12) & (d200_1 <= 0.0)
    return _apply_row_sr_filter(df, b_m, s_m, row_sr_fn)


def evaluate_s10b_go_gate(cand_metrics: Dict[str, Any], portfolio_4strat_oos: Dict[str, Any], p0_3strat_oos: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate strict 11-point S10-B GO/NO-GO gate on OOS >= 2025-11-20."""
    oos, wf24, wf25, wf26 = cand_metrics.get("OOS_REF", cand_metrics), cand_metrics.get("WF_2024", {}), cand_metrics.get("WF_2025", {}), cand_metrics.get("WF_2026", {})
    pf, exp_pct, pnl = float(oos.get("profit_factor", oos.get("pf_stress", 0.0))), float(oos.get("expectancy_net_pct", 0.0)), float(oos.get("net_pnl_usd", 0.0))
    sh, mdd, n_tr = float(oos.get("sharpe_net", 0.0)), float(oos.get("max_dd_pct", 100.0)), int(oos.get("trades_count", 0))
    skew, dsr = float(oos.get("trade_skew", oos.get("skew", 999.0))), float(oos.get("dsr", cand_metrics.get("dsr", 0.0)))
    pbo_fam, pbo_d0 = float(cand_metrics.get("pbo_family", oos.get("pbo_family", 1.0))), float(cand_metrics.get("pbo_vs_d0", oos.get("pbo_vs_d0", 1.0)))
    pos_yrs = sum(1 for w in (wf24, wf25, wf26) if float(w.get("net_pnl_usd", 0.0)) > 0.0 and float(w.get("profit_factor", 0.0)) > 1.0)
    p4_pnl, p4_pf, p4_sh = float(portfolio_4strat_oos.get("net_pnl_usd", 0.0)), float(portfolio_4strat_oos.get("profit_factor", 0.0)), float(portfolio_4strat_oos.get("sharpe_net", 0.0))
    p0_pnl, p0_sh = float(p0_3strat_oos.get("net_pnl_usd", 0.0)), float(p0_3strat_oos.get("sharpe_net", 0.0))
    checks = {
        "pf_ge_1_15": pf >= 1.15, "expectancy_and_pnl_gt_0": (exp_pct > 0.0) and (pnl > 0.0),
        "sharpe_ge_0_50": sh >= 0.50, "max_dd_le_20": mdd <= 20.0, "n_ge_100": n_tr >= 100, "wf_positive_ge_2of3": pos_yrs >= 2,
        "wf_2026_no_collapse": float(wf26.get("profit_factor", 0.0)) >= 0.90 and float(wf26.get("max_dd_pct", 100.0)) <= 25.0,
        "pbo_lt_0_50": (pbo_fam < 0.50) and (pbo_d0 < 0.50), "dsr_ge_0_90": dsr >= 0.90,
        "skew_le_2_5x": (0.0 < skew <= 2.5) and (int(oos.get("n_long", 1)) > 0 and int(oos.get("n_short", 1)) > 0),
        "portfolio_4strat_beats_p0_positive": (p4_pnl > 0.0) and (p4_pf > 1.0) and (p4_sh > 0.0) and (p4_sh >= p0_sh) and (p4_pnl >= p0_pnl),
    }
    return {"verdict": "GO" if all(checks.values()) else "NO-GO", "checks": checks, "failed_checks": [k for k, ok in checks.items() if not ok]}


def run_monte_carlo_dd(r_vals: np.ndarray, n_iters: int = 1000, risk_pct: float = 0.01, seed: int = 42) -> Dict[str, float]:
    """Bootstrap trade-order Monte Carlo MaxDD distribution."""
    arr = np.asarray(r_vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0 or n_iters <= 0:
        return {"median_max_dd_pct": 0.0, "p95_max_dd_pct": 0.0, "prob_dd_gt_20pct": 0.0}
    samp = np.random.default_rng(int(seed)).choice(arr, size=(int(n_iters), len(arr)), replace=True)
    eq_full = np.concatenate([np.ones((int(n_iters), 1)), np.cumprod(np.maximum(0.0, 1.0 + float(risk_pct) * samp), axis=1)], axis=1)
    dds = np.max((np.maximum.accumulate(eq_full, axis=1) - eq_full) / np.maximum(1e-12, np.maximum.accumulate(eq_full, axis=1)), axis=1) * 100.0
    return {"median_max_dd_pct": round(float(np.median(dds)), 2), "p95_max_dd_pct": round(float(np.percentile(dds, 95)), 2), "prob_dd_gt_20pct": round(float(np.mean(dds > 20.0)), 4)}


def _bar_audit_init() -> None:
    GW["enr"] = FastCachedEnricher(GW["cache_db"], GW["micro_db"])
    GW["sentinel"], GW["of"] = RiskSentinelAgent(), OrderFlowAgent()
    GW["sent"], GW["macro"], GW["onch"] = SentimentAgent(), MacroAgent(), OnChainAgent()
    GW["judge"] = ConsensusJudge(min_consensus_threshold=0.30)
    GW["core_is"] = TradingCore(min_consensus_threshold=0.30, technical_agent=TechnicalAgent(model=GW["pe_is"], confidence_threshold=0.55))
    GW["core_oos"] = TradingCore(min_consensus_threshold=0.30, technical_agent=TechnicalAgent(model=GW["pe_oos"], confidence_threshold=0.55))
    GW["core_is"].learning_tracker = GW["core_oos"].learning_tracker = None


def _bar_audit_worker(task: Tuple[str, int]) -> Dict[str, Any]:
    sym, i = task
    sd = GW["sd1h"][sym]; ts, reg = int(sd.ts[i]), str(GW["reg1h"][sym][i])
    row = {**sd.df.iloc[i].to_dict(), "symbol": sym, "regime": reg}
    ctx = GW["enr"].enrich(sym, row, sd.df.iloc[max(0, i - 199) : i + 1], ts + B1H, timeframe="1h")
    pe, core = (GW["pe_is"], GW["core_is"]) if ts < OOS_REF_MS else (GW["pe_oos"], GW["core_oos"])
    pe.set_active_symbol(sym)
    sig = core.evaluate_market_deterministic(ctx, sym, float(sd.c[i]), float(sd.atr[i]), ts)
    s_p1, of_sig = GW["sentinel"].evaluate(ctx), GW["of"].evaluate(ctx)
    vp2_b = True if s_p1.is_veto else bool(GW["sentinel"].evaluate({**ctx, "intended_direction": "BUY"}).is_veto)
    vp2_s = True if s_p1.is_veto else bool(GW["sentinel"].evaluate({**ctx, "intended_direction": "SELL"}).is_veto)
    ag_map = {a["agent_name"]: a for a in (sig.contributing_agents or []) if isinstance(a, dict)}
    ml_pr = pe.predict_proba(row)[0]
    ta_sig = ag_map.get("TechnicalAgent")
    sr_blk = False if sig.direction not in ("BUY", "SELL") else (PaperTradingDaemon._directional_near_sr_blocked(sig.direction, row) is not None)
    d0_pass = (not sig.is_vetoed) and (sig.direction in ("BUY", "SELL")) and (float(sig.confidence) >= CONF_MIN) and (not sr_blk)
    lev = decide_leverage(float(sig.confidence), atr_pct=float(sd.atr[i]) / float(sd.c[i]), regime_alignment=True, timeframe="1h", max_leverage=3.0) if d0_pass else 2.0
    return {
        "sym": sym, "i": i, "ts": ts, "open_t": ts + B1H, "reg": reg, "d": (1 if sig.direction == "BUY" else (-1 if sig.direction == "SELL" else 0)),
        "d0_pass": d0_pass, "lev": float(lev), "trigger_source": classify_technical_trigger_source(ta_sig) if ta_sig else "HOLD_VETO",
        "ml_pb": float(ml_pr[1]), "ml_ps": float(ml_pr[2]), "dec_dir": sig.direction, "dec_conf": float(sig.confidence),
        "veto_p1": bool(s_p1.is_veto), "veto_p2": bool(sig.is_vetoed and not s_p1.is_veto), "sr_blocked": sr_blk, "vp2_b": vp2_b, "vp2_s": vp2_s,
        "of_dir": of_sig.direction, "of_flow_source": str(of_sig.metrics.get("flow_source", "none")),
        "onch_dir": ag_map["OnChainAgent"]["direction"] if "OnChainAgent" in ag_map else "VETO",
        "macro_dir": ag_map["MacroAgent"]["direction"] if "MacroAgent" in ag_map else "VETO",
        "sent_dir": ag_map["SentimentAgent"]["direction"] if "SentimentAgent" in ag_map else "VETO",
    }


def _build_cand_events(
    dirs_by_sym: Dict[str, np.ndarray], confs_by_sym: Dict[str, np.ndarray], sd1h: Dict[str, SD], reg1h: Dict[str, np.ndarray],
    funding_map: Dict[str, Any], ladder: Tuple[float, float, float, float, float, float, int], cd_h: int,
    audit_map: Dict[Tuple[str, int], Dict[str, Any]], use_of_veto: bool,
) -> List[Dict[str, Any]]:
    sl_m, tp1_m, tp2_m, f1, f2, trail_m, max_hold = ladder
    evs: List[Dict[str, Any]] = []
    for sym in DIR_SYMS:
        sd, ds, cfs = sd1h[sym], dirs_by_sym[sym], confs_by_sym[sym]
        for i in np.nonzero((ds != 0) & (sd.ts >= Y2024))[0]:
            d_int, au = int(ds[i]), audit_map.get((sym, int(i)))
            if au is not None:
                if au["veto_p1"] or (au["vp2_b"] if d_int > 0 else au["vp2_s"]):
                    continue
                if use_of_veto and au["of_dir"] in ("BUY", "SELL") and ((au["of_dir"] == "BUY") != (d_int > 0)):
                    continue
            out = simulate_ladder_with_anatomy(sd.ts, sd.h, sd.l, sd.c, sd.atr, int(i), d_int, sl_m, tp1_m, tp2_m, f1, f2, trail_m, max_hold, funding_map.get(sym))
            if out is not None:
                cf = float(cfs[i])
                lev = float(decide_leverage(cf, atr_pct=float(sd.atr[i]) / float(sd.c[i]), regime_alignment=True, timeframe="1h", max_leverage=3.0))
                evs.append({"strategy": "DIRECTIONAL", "sym": sym, "i": int(i), "ts": int(sd.ts[i]), "reg": str(reg1h[sym][i]), "d": d_int, "conf": cf, "lev": lev, "risk_scale": 1.0, "cap_pct": 0.25, "cd1_ms": cd_h * B1H, "cd2_ms": 2 * cd_h * B1H, **out})
    return evs


def _splice_meta_probs(models: Dict[str, BinaryMetaEnsemble], df_f0: pd.DataFrame, sides: np.ndarray, ts_arr: np.ndarray) -> np.ndarray:
    out, idx_nz = np.zeros(len(df_f0), dtype=np.float64), np.nonzero(sides != 0)[0]
    if len(idx_nz) == 0:
        return out
    t_nz, s_nz, d_nz, p_nz = ts_arr[idx_nz], sides[idx_nz], df_f0.iloc[idx_nz], np.zeros(len(idx_nz), dtype=np.float64)
    for ck, m in (("pre2024", t_nz < Y2025), ("pre2025", (t_nz >= Y2025) & (t_nz < OOS_REF_MS)), ("pre2025_1120", (t_nz >= OOS_REF_MS) & (t_nz < Y2026)), ("pre2026", t_nz >= Y2026)):
        if np.any(m):
            p_nz[m] = models[ck].predict_meta(d_nz.iloc[m], s_nz[m])
    out[idx_nz] = p_nz
    return out


def main() -> int:
    try:
        os.nice(10)
    except OSError as exc:
        _log(f"os.nice unavailable: {exc}")
    ap = argparse.ArgumentParser(description="Wave S10-B DIRECTIONAL 1h Forensic Autopsy & Redesign OOS")
    ap.add_argument("--out", default=OUT_JSON); ap.add_argument("--log-trials", action="store_true")
    args, t0_wall, sha_before = ap.parse_args(), time.time(), _snapshot_protected()

    cutoffs = {"pre2024": Y2024, "pre2025": Y2025, "pre2025_1120": OOS_REF_MS, "pre2026": Y2026}
    sr_blk_fn, tmp_dir, con = PaperTradingDaemon._directional_near_sr_blocked, tempfile.mkdtemp(prefix="s10b_"), ro_connect(CACHE_DB)
    try:
        funding_map = load_funding_map(con, SCALP_SYMS)
        raw1h = {s: load_binance_candles(con, s, "1h") for s in SCALP_SYMS}
        raw_train = {s: ModelEvolutionManager._load_symbol_candles_from_conn(con, s, "1h", DEFAULT_ML_1H_MAX_CANDLES) for s in ML_1H_TRAINING_SYMBOLS}
        _log("Fitting causal 1h ensembles & collecting SWING_4H/SCALP/GOLDEN_POT events...")
        ens_is = _fit_causal_ens(con, DIR_SYMS, "1h", DEFAULT_ML_1H_MAX_CANDLES, int(datetime(2023, 1, 1, tzinfo=timezone.utc).timestamp() * 1000), 12, 1.5, 1.0, None, tmp_dir)
        ens_oos_ref = _fit_causal_ens(con, ML_1H_TRAINING_SYMBOLS, "1h", DEFAULT_ML_1H_MAX_CANDLES, OOS_REF_MS, 12, 1.5, 1.0, None, tmp_dir)
        btc_cts, btc_reg = compute_btc_1h_regimes(raw1h["BTCUSDT"])
        gp_min_ts = int(con.execute("SELECT MIN(timestamp) FROM candles WHERE timeframe='5m'").fetchone()[0])
        ev_other3 = collect_other_3_strats(con, raw1h, funding_map, btc_cts, btc_reg, ens_oos_ref, CACHE_DB, MICRO_DB, tmp_dir)
    finally:
        con.close()

    with mp.get_context("fork").Pool(3) as pool:
        sd1h = dict(pool.map(_build_sd_task, [(s, raw1h[s]) for s in DIR_SYMS]))
    reg1h = {s: np.where((ib := np.searchsorted(btc_cts, sd1h[s].ts + B1H, side="right") - 1) >= 0, btc_reg[np.maximum(ib, 0)], "SIDEWAYS_RANGE") for s in DIR_SYMS}
    common_end = min(int(sd1h[s].ts[-1]) for s in DIR_SYMS) + B1H
    feat_by_cut = {cn: _prepare_cutoff_features(raw_train, cms) for cn, cms in cutoffs.items()}
    fcols = feat_by_cut["pre2025"][1]
    d3_fitted, d3_manifests = {}, {}
    try:
        for cn, cms in cutoffs.items():
            ml, man_l = _fit_single_task("M_H16_S82", cn, "lgbm", tmp_dir, cms, *feat_by_cut[cn])
            mr, man_r = _fit_single_task("M_H16_S82", cn, "rf", tmp_dir, cms, *feat_by_cut[cn])
            d3_fitted[cn] = (_DefaultMLEnsemble(models_with_features=[(ml, fcols), (mr, fcols)]), fcols)
            d3_manifests[cn] = {"lgbm": man_l, "rf": man_r}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    _log("Running D0_PROD & bar-level committee/sentinel/OrderFlow audit...")
    GW.update(cache_db=CACHE_DB, micro_db=MICRO_DB, sd1h=sd1h, reg1h=reg1h, pe_is=_PrecomputedEnsemble.from_ensemble(ens_is, {s: sd1h[s].df for s in DIR_SYMS}), pe_oos=_PrecomputedEnsemble.from_ensemble(ens_oos_ref, {s: sd1h[s].df for s in DIR_SYMS}))
    bar_tasks = [(s, int(i)) for s in DIR_SYMS for i in np.nonzero((sd1h[s].ts >= Y2024) & np.isfinite(sd1h[s].atr) & (sd1h[s].atr > 0.0))[0]]
    bar_records: List[Dict[str, Any]] = []
    with mp.get_context("fork").Pool(6, initializer=_bar_audit_init) as pool:
        for rec in pool.imap_unordered(_bar_audit_worker, bar_tasks, chunksize=128):
            bar_records.append(rec)
    bar_records.sort(key=lambda r: (r["ts"], r["sym"]))
    audit_map = {(r["sym"], r["i"]): r for r in bar_records}
    ev_d0 = [
        {"strategy": "DIRECTIONAL", "sym": r["sym"], "i": r["i"], "ts": r["ts"], "reg": r["reg"], "d": r["d"], "lev": r["lev"], "risk_scale": 1.0, "cap_pct": 0.25, "trigger_source": r["trigger_source"], "dec_conf": r["dec_conf"], "natr_14": float(sd1h[r["sym"]].df["natr_14"].iloc[r["i"]]), **out}
        for r in bar_records if r["d0_pass"] and r["d"] in (-1, 1)
        and (out := simulate_ladder_with_anatomy(sd1h[r["sym"]].ts, sd1h[r["sym"]].h, sd1h[r["sym"]].l, sd1h[r["sym"]].c, sd1h[r["sym"]].atr, r["i"], r["d"], DIR_P.sl_atr_mult, DIR_P.tp1_atr_mult, DIR_P.tp2_atr_mult, DIR_P.tp1_fraction, DIR_P.tp2_fraction, DIR_P.trail_atr_mult, DIR_P.max_holding_bars, funding_map.get(r["sym"]))) is not None
    ]

    _log("Training D1 & D4 causal binary meta-labelers across 4 cutoffs...")
    d1_models, d4_models, d1_mans, d4_mans = {}, {}, {}, {}
    for cn, cms in cutoffs.items():
        per_s, fc_c = feat_by_cut[cn]
        d1_sides_tr, d4_sides_tr = {}, {}
        for sym, df_s in per_s.items():
            sd_tr = SD(); sd_tr.sym, sd_tr.df, sd_tr.ts, sd_tr.n = sym, df_s, df_s["timestamp"].to_numpy(np.int64), len(df_s)
            d1_sides_tr[sym] = generate_d1_primary_signals(sd_tr, sr_blk_fn)
            htf_tr = align_4h_to_1h_causal(raw_train[sym][raw_train[sym]["timestamp"] < int(cms)].reset_index(drop=True), sd_tr)
            breg_tr = np.where((ib := np.searchsorted(btc_cts, sd_tr.ts + B1H, side="right") - 1) >= 0, btc_reg[np.maximum(ib, 0)], "SIDEWAYS_RANGE")
            d4_sides_tr[sym] = generate_d2_signals(sd_tr, htf_tr, breg_tr, sr_blk_fn)
        d1_models[cn], d1_mans[cn] = fit_causal_binary_meta_ensemble(per_s, d1_sides_tr, fc_c, cms, 48, 2.5, 2.0, 0.0016)
        d4_models[cn], d4_mans[cn] = fit_causal_binary_meta_ensemble(per_s, d4_sides_tr, fc_c, cms, 48, 2.5, 2.0, 0.0016)
    del feat_by_cut

    _log("Generating D1..D4 signals & evaluating OOS benchmarks + 11-point gate...")
    d1_prim = {s: generate_d1_primary_signals(sd1h[s], sr_blk_fn) for s in DIR_SYMS}
    d2_sigs = {s: generate_d2_signals(sd1h[s], align_4h_to_1h_causal(raw1h[s], sd1h[s]), reg1h[s], sr_blk_fn) for s in DIR_SYMS}
    d1_pm = {s: _splice_meta_probs(d1_models, sd1h[s].df, d1_prim[s], sd1h[s].ts) for s in DIR_SYMS}
    d4_pm = {s: _splice_meta_probs(d4_models, sd1h[s].df, d2_sigs[s], sd1h[s].ts) for s in DIR_SYMS}
    d1_meta, d4_sigs = {s: np.where(d1_pm[s] >= 0.52, d1_prim[s], 0) for s in DIR_SYMS}, {s: np.where(d4_pm[s] >= 0.50, d2_sigs[s], 0) for s in DIR_SYMS}
    d3_sigs, d3_confs = {}, {}
    for s in DIR_SYMS:
        df, ts = sd1h[s].df, sd1h[s].ts
        pr = np.where((ts < Y2025)[:, None], d3_fitted["pre2024"][0].predict_proba(df), np.where((ts < OOS_REF_MS)[:, None], d3_fitted["pre2025"][0].predict_proba(df), np.where((ts < Y2026)[:, None], d3_fitted["pre2025_1120"][0].predict_proba(df), d3_fitted["pre2026"][0].predict_proba(df))))
        ph, pb, ps, c1, e21 = pr[:, 0], pr[:, 1], pr[:, 2], df["close"].astype(float).to_numpy(float), pd.to_numeric(df["ema_21"], errors="coerce").to_numpy(float)
        raw_d = _apply_row_sr_filter(df, (pb >= 0.50) & ((pb - ps) >= 0.12) & (pb > ph) & ((pb >= 0.53) | (c1 > e21)), (ps >= 0.50) & ((ps - pb) >= 0.12) & (ps > ph) & ((ps >= 0.53) | (c1 < e21)), sr_blk_fn)
        d3_sigs[s], d3_confs[s] = raw_d, np.minimum(0.92, 0.72 + (np.where(raw_d > 0, pb, np.where(raw_d < 0, ps, 0.5)) - 0.50) * 0.80)

    ev_by_cand = {
        "D0_PROD": ev_d0,
        "D1_PRIMARY_ONLY": _build_cand_events(d1_prim, {s: np.full(sd1h[s].n, 0.75) for s in DIR_SYMS}, sd1h, reg1h, funding_map, (2.0, 2.5, 4.0, 0.35, 0.35, 2.0, 72), 4, audit_map, False),
        "D1_META_LABEL": _build_cand_events(d1_meta, {s: np.minimum(0.92, 0.72 + (d1_pm[s] - 0.50) * 0.80) for s in DIR_SYMS}, sd1h, reg1h, funding_map, (2.0, 2.5, 4.0, 0.35, 0.35, 2.0, 72), 4, audit_map, False),
        "D2_TREND_REGIME_CLEAN": _build_cand_events(d2_sigs, {s: np.full(sd1h[s].n, 0.75) for s in DIR_SYMS}, sd1h, reg1h, funding_map, (2.0, 2.5, 4.5, 0.35, 0.35, 2.2, 72), 4, audit_map, False),
        "D3_DECOUPLED_ML_COMMITTEE": _build_cand_events(d3_sigs, d3_confs, sd1h, reg1h, funding_map, (1.5, 2.0, 3.5, 0.40, 0.30, 1.5, 48), 2, audit_map, True),
        "D4_HYBRID_WINNER": _build_cand_events(d4_sigs, {s: np.minimum(0.92, 0.72 + (d4_pm[s] - 0.50) * 0.80) for s in DIR_SYMS}, sd1h, reg1h, funding_map, (2.0, 2.5, 4.5, 0.35, 0.35, 2.2, 72), 4, audit_map, True),
    }

    windows = {"WF_2024": (Y2024, Y2025), "WF_2025": (Y2025, Y2026), "WF_2026": (Y2026, common_end), "OOS_2025_2026": (Y2025, common_end), "OOS_REF": (OOS_REF_MS, common_end), "Pilot_Recent": (PILOT_MS, common_end)}
    prior_n, (floor_var, _) = max(222, int(get_prior_trials_count())), prior_sharpe_variance_floor()
    tl_df = pd.read_csv(TRIAL_LOG_PATH) if os.path.exists(TRIAL_LOG_PATH) else pd.DataFrame()
    existing_s10b = [str(x) for x in tl_df.loc[tl_df["experiment"].astype(str).str.startswith("E_S10B_"), "trial_id"].tolist()] if not tl_df.empty else []
    n_trials_tot = prior_n if (existing_s10b and not args.log_trials) else (prior_n + 6)
    cand_sims = {ck: {wn: simulate_unified_ledger_ext(evs, w0, w1, {"DIRECTIONAL"}) for wn, (w0, w1) in windows.items()} for ck, evs in ev_by_cand.items()}
    main_cands = ("D1_META_LABEL", "D2_TREND_REGIME_CLEAN", "D3_DECOUPLED_ML_COMMITTEE", "D4_HYBRID_WINNER")
    vt = max(float(np.var([cand_sims[k]["OOS_REF"]["metrics"]["sharpe_net"] for k in ("D0_PROD", *main_cands)], ddof=1)), floor_var)
    pbo_fam = float(probability_of_backtest_overfitting(np.column_stack([cand_sims[k]["OOS_REF"]["daily_returns"] for k in main_cands]), n_splits=10, periods_per_year=365.0)["pbo"])
    port_wins = {"OOS_REF": (OOS_REF_MS, common_end), "OOS_5M_OVERLAP_60D": (gp_min_ts, common_end), "PILOT_WINDOW": (PILOT_MS, common_end)}
    p0_windows = {wn: simulate_unified_ledger_ext(ev_other3, w0, w1, {"SWING_4H", "SCALP", "GOLDEN_POT"})["metrics"] for wn, (w0, w1) in port_wins.items()}
    p0_oos = p0_windows["OOS_REF"]

    results, port4_oos, cons_port, gates, dr_d0 = {}, {}, {"P0_3STRAT": p0_windows}, {}, cand_sims["D0_PROD"]["OOS_REF"]["daily_returns"]
    for ck in ev_by_cand:
        w_m = {wn: dict(cand_sims[ck][wn]["metrics"]) for wn in windows}
        dr_c, tr_c = cand_sims[ck]["OOS_REF"]["daily_returns"], cand_sims[ck]["OOS_REF"]["closed_trades"]
        dsr_v = float(deflated_sharpe_ratio(w_m["OOS_REF"]["sharpe_net"], dr_c, n_trials_tot, vt, 365.0)["dsr"])
        pbo_d0 = float(probability_of_backtest_overfitting(np.column_stack([dr_d0, dr_c]), n_splits=10, periods_per_year=365.0)["pbo"]) if ck != "D0_PROD" else 0.5
        boot_ci = bootstrap_performance_metrics(dr_c, n_iterations=1000, periods_per_year=365.0, seed=42, block_size=5)
        w_m["OOS_REF"].update(dsr=round(dsr_v, 4), pbo_family=round(pbo_fam, 4), pbo_vs_d0=round(pbo_d0, 4), monte_carlo_dd=run_monte_carlo_dd(np.array([float(t.get("r_net", 0.0)) for t in tr_c], float)), bootstrap_95ci=boot_ci)
        results[ck] = {**w_m, "pbo_family": round(pbo_fam, 4), "pbo_vs_d0": round(pbo_d0, 4), "dsr": round(dsr_v, 4)}
        cons_port[ck] = {wn: simulate_unified_ledger_ext(ev_other3 + ev_by_cand[ck], w0, w1, None)["metrics"] for wn, (w0, w1) in port_wins.items()}
        port4_oos[ck] = cons_port[ck]["OOS_REF"]
        if ck in main_cands:
            gates[ck] = evaluate_s10b_go_gate(results[ck], port4_oos[ck], p0_oos)

    with open(os.path.join(ROOT, "docs", "pilot_backtest_reference.json"), "r", encoding="utf-8") as fh:
        ref_d0 = json.load(fh)["per_strategy"]["DIRECTIONAL"]["OOS"]
    d0_m = results["D0_PROD"]["OOS_REF"]
    d0_ref_parity = {"ref": {k: ref_d0[k] for k in ("trades_count", "profit_factor", "net_pnl_usd", "max_dd_pct")}, "d0_prod": {k: d0_m[k] for k in ("trades_count", "profit_factor", "net_pnl_usd", "max_dd_pct")}, "delta_trades": int(d0_m["trades_count"] - ref_d0["trades_count"]), "delta_pf": round(float(d0_m["profit_factor"] - ref_d0["profit_factor"]), 4), "delta_pnl_usd": round(float(d0_m["net_pnl_usd"] - ref_d0["net_pnl_usd"]), 2), "within_tolerance": bool(abs(d0_m["trades_count"] - ref_d0["trades_count"]) <= 2 and abs(d0_m["profit_factor"] - ref_d0["profit_factor"]) <= 0.005 and abs(d0_m["net_pnl_usd"] - ref_d0["net_pnl_usd"]) <= 100.0)}

    autopsy = run_forensic_autopsy(bar_records, simulate_unified_ledger_ext(ev_d0, Y2024, common_end, {"DIRECTIONAL"})["closed_trades"], cand_sims["D0_PROD"]["OOS_REF"]["closed_trades"], sd1h, funding_map, t0=OOS_REF_MS, t1=common_end)
    logged_ids: List[str] = list(existing_s10b) if (existing_s10b and not args.log_trials) else []
    if args.log_trials:
        for ck in ("D0_PROD", "P0_3STRAT", *main_cands):
            m = p0_oos if ck == "P0_3STRAT" else results[ck]["OOS_REF"]
            st_lbl = "S10B_CONTROL" if ck in ("D0_PROD", "P0_3STRAT") else f"S10B_{gates[ck]['verdict']}"
            logged_ids.append(log_trial("S10B", f"E_S10B_{ck}", "PORTFOLIO_3STRAT" if ck == "P0_3STRAT" else "DIRECTIONAL_1H", "MULTI" if ck == "P0_3STRAT" else "BTC_ETH_SOL", "1h", {"cand": ck, "cost_side": COST_SIDE}, "2025-11-20..2026-12-14", True, m["trades_count"], m["net_pnl_usd"], m["net_pnl_pct"], m["sharpe_net"], m["max_dd_pct"], m["win_rate_pct"], st_lbl, f"PF={m['profit_factor']};exp={m['expectancy_net_pct']}%"))

    sha_after = _snapshot_protected()
    if sha_before != sha_after:
        raise RuntimeError("Protected .env or models/*.joblib SHA-256 changed!")
    report = sanitize_json({
        "metadata": {"generated_utc": datetime.now(timezone.utc).isoformat(), "runtime_s": round(time.time() - t0_wall, 2), "read_only_db": True, "live_models_unchanged_sha256": sha_before == sha_after, "sha256_snapshot": sha_after, "n_features": len(fcols), "features_33": fcols, "n_trials_total": n_trials_tot, "var_trials_used": round(vt, 4), "family_pbo_oos_ref": round(pbo_fam, 4), "d0_reference_parity": d0_ref_parity, "logged_trial_ids": logged_ids},
        "causal_manifests": {"D1_META_LABEL": d1_mans, "D3_M_H16_S82": d3_manifests, "D4_HYBRID_WINNER": d4_mans},
        "forensic_autopsy": autopsy, "forensic_autopsy_d0": autopsy, "controls": {"D0_PROD": results["D0_PROD"], "P0_3STRAT": p0_windows, "P0_3STRAT_OOS_REF": p0_oos},
        "candidates": results, "portfolio_4strat_oos_ref": port4_oos, "consolidated_portfolio_comparison": cons_port, "gates": gates,
    })
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, allow_nan=False)
    os.replace(args.out + ".tmp", args.out)
    _log(f"Saved {args.out} ({report['metadata']['runtime_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
