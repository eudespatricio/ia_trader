#!/usr/bin/env python3
"""scripts/eval_s8_wave2_ml_oos.py - Stage B Zero-Leakage OOS & Symmetry Benchmark (Wave 2)."""
from __future__ import annotations

import argparse, json, logging, multiprocessing as mp, os, sys, time, warnings
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

for _k, _v in (("OMP_NUM_THREADS", "4"), ("OPENBLAS_NUM_THREADS", "2"), ("MKL_NUM_THREADS", "2"), ("MALLOC_ARENA_MAX", "2")):
    os.environ.setdefault(_k, _v)

import joblib, numpy as np, pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

from agents.technical_agent import TechnicalAgent, _DefaultMLEnsemble, _disable_estimator_parallelism  # noqa: E402
from core import TradingCore  # noqa: E402
from data.feature_engineering import FeatureEngineer  # noqa: E402
from learning_tracker import DEFAULT_ML_1H_MAX_CANDLES, ML_1H_TRAINING_SYMBOLS, ModelEvolutionManager  # noqa: E402
from model_trainer import DEAD_ML_FEATURES, F0_TECH_NON_STATIONARY_EXTRA, ModelTrainer, PurgedTimeSeriesSplit, _slim_eval_metrics, create_triple_barrier_labels  # noqa: E402
from scripts.eval_s8_wave1_oos import CONF_MIN, CORR_CAP, DEC6_START, DIR_SYMS, IS_START_1H, OOS_START_1H, PILOT_START, SCALP_SYMS, SYM_ORDER, _build_sd_task, _Override15mModel, align_h1_context, compute_btc_1h_regimes, load_binance_candles, prior_sharpe_variance_floor, summarize_variant, utc_ms  # noqa: E402
from scripts.majors_s6_sim import B15, B1H, DAY, FastCachedEnricher, SD, _PrecomputedEnsemble, directional_cooldown_fn, directional_outcome, load_funding_map, ro_connect, sanitize_json, scalp_cooldown_fn, scalp_outcome, simulate_portfolio_with_caps  # noqa: E402
from scripts.run_paper_simulation import PaperTradingDaemon  # noqa: E402
from statistical_rigor import get_prior_trials_count  # noqa: E402

logger = logging.getLogger("ia_trader.eval_s8_wave2")
CACHE_DB, MICRO_DB = os.path.join(ROOT, "datasets", "market_cache.db"), os.path.join(ROOT, "datasets", "microstructure.db")
OUT_JSON = os.path.join(ROOT, "datasets", "reports", "s8_wave2_ml_oos_20261210.json")
CHAMP_DIR, CAND_DIR = os.path.join(ROOT, "models"), os.path.join(ROOT, "models_s82_candidate")
OOD_15M_SYMS, TRAIN_15M_SYMS = ("DOGEUSDT", "LINKUSDT", "NEARUSDT"), ("BTCUSDT", "ETHUSDT", "SOLUSDT")
POST_DEC02_START, WORKERS = utc_ms(2026, 12, 3), 4
GW: Dict[str, Any] = {}
log = lambda msg: print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)  # noqa: E731


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, np.ndarray): return sanitize_json(obj.tolist())
    if isinstance(obj, dict): return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [_clean_json(v) for v in obj]
    return sanitize_json(obj)


def load_ensemble_from_dir(mdir: str, fnames: Sequence[str]) -> Tuple[_DefaultMLEnsemble, Dict[str, Dict[str, Any]]]:
    pairs, meta = [], {}
    for fn in fnames:
        b = joblib.load(os.path.join(mdir, fn))
        feats = list(b.get("feature_names") or b.get("features") or [])
        pairs.append((_disable_estimator_parallelism(b["model"]), feats))
        meta[fn] = {"n_features": len(feats), "horizon": b.get("horizon"), "multiple_tp": b.get("multiple_tp"), "multiple_sl": b.get("multiple_sl"),
                    "calibration_method": b.get("calibration_method"), "calibration_schema": b.get("calibration_schema"), "class_weight": b.get("class_weight"),
                    "created_at": b.get("created_at"), "symbols_used": b.get("symbols_used"), "wf_metrics": _slim_eval_metrics(b.get("metrics", {}))}
    return _DefaultMLEnsemble(models_with_features=pairs), meta


def verify_candidate_schema_and_loaders(cand_dir: str, sample_1h: pd.DataFrame, sample_15m: pd.DataFrame) -> Dict[str, Any]:
    checks: Dict[str, Any] = {"bundles": {}}
    for fn in ("lgbm_model_v1.joblib", "rf_model_v1.joblib", "lgbm_15m_v1.joblib", "rf_15m_v1.joblib"):
        b = joblib.load(os.path.join(cand_dir, fn))
        fl = list(b.get("feature_names") or [])
        checks["bundles"][fn] = {"exists": True, "n_features": len(fl), "expected_33": len(fl) == 33, "calibration_schema": b.get("calibration_schema"),
                                 "dead_disjoint": bool(DEAD_ML_FEATURES.isdisjoint(fl) and F0_TECH_NON_STATIONARY_EXTRA.isdisjoint(fl))}
    orig_1h = TechnicalAgent._get_model_dir_paths
    try:
        TechnicalAgent._get_model_dir_paths = classmethod(lambda cls: [os.path.join(cand_dir, "lgbm_model_v1.joblib"), os.path.join(cand_dir, "rf_model_v1.joblib")])
        TechnicalAgent.invalidate_default_model_cache()
        ta = TechnicalAgent()
        pr1, sig1 = ta.model.predict_proba(sample_1h.tail(32)), ta.evaluate(sample_1h.iloc[-1].to_dict())
        ok_1h = isinstance(ta.model, _DefaultMLEnsemble) and len(ta.model.models_with_features) == 2 and pr1.shape == (min(32, len(sample_1h)), 3) and bool(np.all(np.isfinite(pr1))) and bool(np.isfinite(sig1.confidence))
    finally:
        TechnicalAgent._get_model_dir_paths = orig_1h
        TechnicalAgent.invalidate_default_model_cache()

    orig_15 = PaperTradingDaemon._scalp_ml15_paths
    try:
        PaperTradingDaemon._scalp_ml15_paths = staticmethod(lambda: [os.path.join(cand_dir, "lgbm_15m_v1.joblib"), os.path.join(cand_dir, "rf_15m_v1.joblib")])
        b15 = PaperTradingDaemon._load_scalp_ml15_models()
        dm = PaperTradingDaemon.__new__(PaperTradingDaemon)
        dm._scalp_ml15_signature, dm._scalp_ml15_models, dm.enable_live_context_enrichment = None, [], False
        sub15 = sample_15m.tail(8).reset_index(drop=True)
        pb_ps = dm._predict_scalp_ml15_probs(sub15.iloc[-1], df_feat=sub15, sym="BTCUSDT", decision_ts_ms=int(sub15["timestamp"].iloc[-1]) + B15)
        ok_15 = len(b15) == 2 and pb_ps is not None and len(pb_ps) == 2 and all(np.isfinite(v) for v in pb_ps)
    finally:
        PaperTradingDaemon._scalp_ml15_paths = orig_15

    all_33 = all(v["expected_33"] and v["dead_disjoint"] and v["calibration_schema"] == "dir_eq_platt_v1" for v in checks["bundles"].values())
    checks.update({"technical_agent_1h_ok": bool(ok_1h), "daemon_15m_loader_ok": bool(ok_15), "all_passed": bool(all_33 and ok_1h and ok_15)})
    return checks


def fit_causal_candidate_ensemble(
    con: Any, symbols: Sequence[str], timeframe: str, max_candles: int, cutoff_ts_ms: int,
    horizon: int, tp: float, sl: float, class_weight: Optional[str],
) -> Tuple[_DefaultMLEnsemble, Dict[str, Any]]:
    """Strict zero-lookahead trainer: enforces timestamp + horizon*bar_ms < cutoff_ts_ms on all labels."""
    bar_ms = B1H if timeframe == "1h" else B15
    max_entry_ts, fe = int(cutoff_ts_ms) - int(horizon) * bar_ms, FeatureEngineer()
    non_stat = ({"timestamp", "open", "high", "low", "close", "volume", "quote_volume", "sma_20", "sma_50", "sma_200",
                 "ema_9", "ema_21", "bb_high", "bb_mid", "bb_low", "obv", "vol_sma_20", "atr_14", "nearest_bsl", "nearest_ssl"}
                | set(DEAD_ML_FEATURES) | set(F0_TECH_NON_STATIONARY_EXTRA))
    opt_nan, per_sym = {"dist_resistance_pct", "dist_support_pct"}, {}
    for sym in symbols:
        raw = ModelEvolutionManager._load_symbol_candles_from_conn(con, sym, timeframe, max_candles)
        raw = raw[raw["timestamp"] < int(cutoff_ts_ms)].reset_index(drop=True)
        if len(raw) < 500: continue
        dff = fe.compute_all_features(raw, drop_na=False)
        if "nearest_bsl" in dff.columns and "dist_resistance_pct" in dff.columns:
            dff.loc[dff["nearest_bsl"].isna() | (dff["nearest_bsl"] <= 0.0), "dist_resistance_pct"] = np.nan
        if "nearest_ssl" in dff.columns and "dist_support_pct" in dff.columns:
            dff.loc[dff["nearest_ssl"].isna() | (dff["nearest_ssl"] <= 0.0), "dist_support_pct"] = np.nan
        if len(dff) > 210: dff = dff.iloc[210:].reset_index(drop=True)
        if len(dff) >= 300: per_sym[sym] = dff
    used = list(per_sym.keys())
    fcols = [c for c in per_sym[used[0]].select_dtypes(include=["number"]).columns
             if c not in non_stat and all(c in d.columns for d in per_sym.values()) and (c in opt_nan or all(d[c].notna().mean() > 0.95 for d in per_sym.values()))]
    assert len(fcols) == 33, f"Expected 33 F0 stationary features, got {len(fcols)}"
    base_cols, pairs, n_rows_fit, max_ts_used = ["timestamp", "open", "high", "low", "close", "atr_14"], [], 0, 0
    for mtype in ("lgbm", "rf"):
        tr = ModelTrainer(model_type=mtype, horizon=horizon, multiple_tp=tp, multiple_sl=sl,
                          confidence_threshold=(0.50 if timeframe == "1h" else 0.45), n_jobs=4,
                          models_dir=CAND_DIR, calibration_method="platt", class_weight=class_weight)
        xp, yp, tp_arr = [], [], []
        for sym in used:
            sub = per_sym[sym][base_cols + fcols].copy().replace([np.inf, -np.inf], np.nan)
            if mtype == "lgbm":
                fz = [c for c in sub.columns if c not in opt_nan]; sub[fz] = sub[fz].fillna(0.0)
            else:
                sub = sub.fillna(0.0)
            xs, ys = tr.prepare_dataset(sub, feature_columns=fcols)
            ts_s = sub.loc[xs.index, "timestamp"].to_numpy(np.int64)
            keep = ts_s < max_entry_ts
            xp.append(xs.loc[keep].reset_index(drop=True)); yp.append(ys.loc[keep].reset_index(drop=True)); tp_arr.append(ts_s[keep])
        xc, yc, tc = pd.concat(xp, ignore_index=True), pd.concat(yp, ignore_index=True), np.concatenate(tp_arr)
        ord_i = np.argsort(tc, kind="mergesort")
        X, y, ts_sorted = xc.iloc[ord_i].reset_index(drop=True), yc.iloc[ord_i].reset_index(drop=True), tc[ord_i]
        assert int(ts_sorted[-1]) + int(horizon) * bar_ms < int(cutoff_ts_ms), "Causal label embargo violated!"
        emb_ms = float(horizon) * float(bar_ms) if timeframe == "15m" else PurgedTimeSeriesSplit(horizon_embargo=horizon).resolve_embargo_ms(ts_sorted)
        mdl = tr._fit_with_optional_calibration(X, y, np.arange(len(X), dtype=int), ts_arr=ts_sorted, eff_embargo_ms=emb_ms, random_state=42)
        pairs.append((_disable_estimator_parallelism(mdl), list(fcols)))
        n_rows_fit, max_ts_used = len(X), int(ts_sorted[-1])
    info = {"symbols_used": used, "n_samples": n_rows_fit, "n_features": len(fcols), "cutoff_ts_ms": int(cutoff_ts_ms), "max_entry_ts_ms": max_ts_used,
            "max_label_end_ts_ms": max_ts_used + int(horizon) * bar_ms, "zero_lookahead_verified": bool(max_ts_used + int(horizon) * bar_ms < int(cutoff_ts_ms))}
    return _DefaultMLEnsemble(models_with_features=pairs), info


def eval_proba_and_calibration(
    sds: Dict[str, SD], symbols: Sequence[str], ens: _DefaultMLEnsemble, t0: int, t1: int,
    thr: float, horizon: int, tp: float, sl: float,
) -> Dict[str, Any]:
    p_all, p_lbl, y_lbl, per_sym = [], [], [], {}
    for sym in symbols:
        df_full = sds[sym].df
        y_series = create_triple_barrier_labels(df_full, horizon=horizon, multiple_tp=tp, multiple_sl=sl)
        ts = df_full["timestamp"].to_numpy(np.int64)
        win_mask = (ts >= int(t0)) & (ts < int(t1))
        if not np.any(win_mask): continue
        pr = ens.predict_proba(df_full.loc[win_mask].reset_index(drop=True))
        if not np.all(np.isfinite(pr)): raise ValueError(f"Non-finite probabilities detected for {sym}")
        p_all.append(pr)
        b_cnt, s_cnt = int(((pr[:, 1] >= thr) & (pr[:, 1] > pr[:, 2])).sum()), int(((pr[:, 2] >= thr) & (pr[:, 2] > pr[:, 1])).sum())
        per_sym[sym] = {"n": int(len(pr)), "buy_sig": b_cnt, "sell_sig": s_cnt, "mean_buy": round(float(pr[:, 1].mean()), 4), "mean_sell": round(float(pr[:, 2].mean()), 4)}
        yv = y_series.loc[win_mask].to_numpy(float)
        ok_y = np.isfinite(yv)
        if np.any(ok_y): p_lbl.append(pr[ok_y]); y_lbl.append(yv[ok_y].astype(int))
    pa = np.vstack(p_all); pb, ps = pa[:, 1], pa[:, 2]
    b_sig, s_sig = int(((pb >= thr) & (pb > ps)).sum()), int(((ps >= thr) & (ps > pb)).sum())
    act = b_sig + s_sig
    rate = float(act / len(pa)) if len(pa) else 0.0
    skew = round(float(max(b_sig, s_sig) / min(b_sig, s_sig)), 4) if (b_sig > 0 and s_sig > 0) else 999.0
    ll, auc, ece, em_acc, b_acc, s_acc, n_lbl = 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 0
    if p_lbl:
        pl, yl = np.vstack(p_lbl), np.concatenate(y_lbl); n_lbl = int(len(yl))
        ll, auc, ece = ModelTrainer._compute_probabilistic_metrics(yl, pl, np.array([0, 1, 2]))
        mb, ms = (pl[:, 1] >= thr) & (pl[:, 1] > pl[:, 2]), (pl[:, 2] >= thr) & (pl[:, 2] > pl[:, 1])
        ma = mb | ms
        if int(ma.sum()) > 0: em_acc = float(np.mean(yl[ma] == np.where(pl[ma, 1] >= pl[ma, 2], 1, 2)))
        b_acc = float(np.mean(yl[mb] == 1)) if int(mb.sum()) > 0 else 0.0
        s_acc = float(np.mean(yl[ms] == 2)) if int(ms.sum()) > 0 else 0.0
    dist = lambda arr: {"mean": round(float(arr.mean()), 4), "p50": round(float(np.median(arr)), 4), "p95": round(float(np.percentile(arr, 95)), 4), "max": round(float(arr.max()), 4), "raw_ge_thr": int((arr >= thr).sum())}  # noqa: E731
    return {
        "n_bars": int(len(pa)), "n_labeled": n_lbl, "threshold": thr, "BUY_class1": dist(pb), "SELL_class2": dist(ps),
        "emitted_buy": b_sig, "emitted_sell": s_sig, "active_count": act, "active_rate": round(rate, 6), "skew_ratio": skew,
        "ece": round(float(ece), 6), "log_loss": round(float(ll), 6), "roc_auc_ovr": round(float(auc), 6),
        "emitted_signals_accuracy": round(em_acc, 4), "buy_emitted_acc": round(b_acc, 4), "sell_emitted_acc": round(s_acc, 4), "per_symbol": per_sym,
    }


def make_d0_core(tech_model: Any) -> TradingCore:
    core = TradingCore(min_consensus_threshold=0.30, technical_agent=TechnicalAgent(model=tech_model))
    core.learning_tracker = None
    return core


def _pool_init() -> None: GW["enr"] = FastCachedEnricher(GW["cache_db"], GW["micro_db"])


def _w1h(task: Tuple[str, int]) -> Tuple[str, int, Tuple[Tuple[str, float, bool], ...]]:
    sym, i = task; sd = GW["sd1h"][sym]
    row = {**sd.df.iloc[i].to_dict(), "symbol": sym, "regime": str(GW["btc_reg_1h"][sym][i])}
    ctx = GW["enr"].enrich(sym, row, sd.df.iloc[max(0, i - 199) : i + 1], int(sd.ts[i]) + B1H, timeframe="1h")
    c, atr, ts = float(sd.c[i]), float(sd.atr[i]), int(sd.ts[i])
    res = []
    for k in GW["keys_1h"]:
        GW["ens_1h_map"][k].set_active_symbol(sym)
        s = GW["cores_1h"][k].evaluate_market_deterministic(ctx, sym, c, atr, ts)
        res.append((s.direction, float(s.confidence), bool(s.is_vetoed)))
    return sym, i, tuple(res)


def _w15(task: Tuple[str, int, Tuple[Tuple[float, float], ...]]) -> Tuple[str, int, Tuple[str, float, bool], Tuple[Tuple[str, float, bool], ...]]:
    sym, i, probs_t = task; sd = GW["sd15"][sym]
    ctx = GW["enr"].enrich(sym, sd.df.iloc[i], sd.df.iloc[max(0, i - 199) : i + 1], int(sd.ts[i]) + B15, timeframe="15m")
    GW["ens_1h_live_15m"].set_active_symbol(sym)
    c, atr, ts = float(sd.c[i]), float(sd.atr[i]), int(sd.ts[i])
    s0 = GW["core_s0"].evaluate_market_deterministic(ctx, sym, c, atr, ts)
    s1_l = [GW["core_s1"].evaluate_market_deterministic({**ctx, "ml_override_proba_buy": pb, "ml_override_proba_sell": ps}, sym, c, atr, ts) for pb, ps in probs_t]
    return sym, i, (s0.direction, float(s0.confidence), bool(s0.is_vetoed)), tuple((s.direction, float(s.confidence), bool(s.is_vetoed)) for s in s1_l)


def evaluate_track_gate(
    *, skew_ratio: float, active_rate: float, ece: float, emitted_acc: float, champ_emitted_acc: float,
    cand_oos: Dict[str, Any], champ_oos: Dict[str, Any], schema_ok: bool, extra_econ_checks: Optional[Dict[str, bool]] = None,
) -> Dict[str, Any]:
    checks: Dict[str, bool] = {
        "1a_skew_le_2_5": bool(skew_ratio <= 2.5), "1b_active_rate_1_to_45pct": bool(0.01 <= active_rate <= 0.45),
        "2a_ece_le_0_12": bool(ece <= 0.12), "2b_emitted_acc_ge_0_45_or_champ": bool(emitted_acc >= 0.45 or emitted_acc >= champ_emitted_acc),
        "3a_pf_within_0_02": bool(cand_oos["pf"] >= champ_oos["pf"] - 0.02),
        "3b_sumr_ge_champ_or_pf_gt_champ": bool((cand_oos["sum_r"] >= champ_oos["sum_r"]) or (cand_oos["pf"] > champ_oos["pf"])),
        "3c_max_dd_within_3pct": bool(cand_oos["max_dd_pct"] <= champ_oos["max_dd_pct"] + 3.0), "4_schema_load_finite_ok": bool(schema_ok),
    }
    if extra_econ_checks: checks.update({k: bool(v) for k, v in extra_econ_checks.items()})
    passed = all(checks.values())
    return {"verdict": "GO" if passed else "NO-GO", "passed": passed, "checks": checks, "failed_checks": [k for k, v in checks.items() if not v]}


def _var_trials_for(cands_list: Sequence[List[Dict[str, Any]]], out_fn: Callable, cd_fn: Callable, t0: int, t1: int, one_bar: bool, floor_var: float) -> float:
    sh = [simulate_portfolio_with_caps(cl, out_fn, corr_cap=CORR_CAP, cooldown_fn=cd_fn, sym_order=SYM_ORDER, one_entry_per_bar=one_bar, t0=t0, t1=t1, bootstrap_iters=0)["sharpe_net"] for cl in cands_list]
    return max(float(np.var(sh, ddof=1)) if len(sh) > 1 else 0.0, floor_var)


def run_track_1h(
    con: Any, funding_map: Dict[str, Any], champ_ens: _DefaultMLEnsemble, cand_bundle_ens: _DefaultMLEnsemble,
    cand_causal_ens: _DefaultMLEnsemble, schema_ok: bool, prior_n: int, floor_var: float,
) -> Tuple[Dict[str, Any], Dict[str, SD]]:
    raw1h = {s: load_binance_candles(con, s, "1h") for s in DIR_SYMS}
    with mp.get_context("fork").Pool(3) as pool: sd1h = dict(pool.map(_build_sd_task, list(raw1h.items())))
    common_start, common_end = max(IS_START_1H, max(int(sd1h[s].ts[0]) for s in DIR_SYMS)), min(int(sd1h[s].ts[-1]) for s in DIR_SYMS) + B1H
    cut_30d = common_end - 30 * DAY
    btc_cts, btc_reg = compute_btc_1h_regimes(raw1h["BTCUSDT"])
    btc_reg_map = {s: np.where((ib := np.searchsorted(btc_cts, sd1h[s].ts + B1H, side="right") - 1) >= 0, btc_reg[np.maximum(ib, 0)], "SIDEWAYS_RANGE") for s in DIR_SYMS}
    ev1 = lambda e, a, b, h, m: eval_proba_and_calibration(sd1h, DIR_SYMS, e, a, b, 0.55, h, m, m)  # noqa: E731
    proba_diag = {
        "OOS_2025_2026": {"champion_1h_own_h5_spec": ev1(champ_ens, OOS_START_1H, common_end, 5, 1.2), "champion_1h_on_h16_spec": ev1(champ_ens, OOS_START_1H, common_end, 16, 1.5),
                          "candidate_1h_causal_pre2025": ev1(cand_causal_ens, OOS_START_1H, common_end, 16, 1.5), "candidate_1h_bundle_disk": ev1(cand_bundle_ens, OOS_START_1H, common_end, 16, 1.5)},
        "Last_30d": {"champion_1h": ev1(champ_ens, cut_30d, common_end, 5, 1.2), "candidate_1h_causal_pre2025": ev1(cand_causal_ens, cut_30d, common_end, 16, 1.5), "candidate_1h_bundle_disk": ev1(cand_bundle_ens, cut_30d, common_end, 16, 1.5)},
        "Pilot_Recent": {"champion_1h": ev1(champ_ens, PILOT_START, common_end, 5, 1.2), "candidate_1h_causal_pre2025": ev1(cand_causal_ens, PILOT_START, common_end, 16, 1.5)},
        "Dec_6_10": {"champion_1h": ev1(champ_ens, DEC6_START, common_end, 5, 1.2), "candidate_1h_causal_pre2025": ev1(cand_causal_ens, DEC6_START, common_end, 16, 1.5)},
    }
    dfs1h = {s: sd1h[s].df for s in DIR_SYMS}
    keys_1h = ("D0_CHAMP_1H", "D0_CAND_1H_CAUSAL", "D0_CAND_1H_BUNDLE")
    ens_map = {k: _PrecomputedEnsemble.from_ensemble(e, dfs1h) for k, e in zip(keys_1h, (champ_ens, cand_causal_ens, cand_bundle_ens))}
    GW.update(cache_db=CACHE_DB, micro_db=MICRO_DB, sd1h=sd1h, btc_reg_1h=btc_reg_map, keys_1h=keys_1h, ens_1h_map=ens_map, cores_1h={k: make_d0_core(ens_map[k]) for k in keys_1h})
    tasks = [(s, int(i)) for s in DIR_SYMS for i in np.nonzero((sd1h[s].ts >= common_start) & (sd1h[s].ts < common_end) & np.isfinite(sd1h[s].atr) & (sd1h[s].atr > 0.0))[0]]
    log(f"Track 1H DIRECTIONAL_1H: evaluating {len(tasks)} aligned bars across {keys_1h}...")
    all_variants = (*keys_1h, "PURE_ML1H_CAUSAL_055")
    sc: Dict[str, Dict[str, List[Dict[str, Any]]]] = {v: {"IS": [], "OOS": [], "Pilot_Recent": []} for v in all_variants}
    with mp.get_context("fork").Pool(WORKERS, initializer=_pool_init) as pool:
        for n_done, (sym, i, res_t) in enumerate(pool.imap_unordered(_w1h, tasks, chunksize=128), 1):
            ts = int(sd1h[sym].ts[i])
            for v, (dr, conf, veto) in zip(keys_1h, res_t):
                if not veto and dr in ("BUY", "SELL") and conf >= CONF_MIN:
                    rec = {"sym": sym, "i": i, "ts": ts, "open_t": ts + B1H, "d": 1 if dr == "BUY" else -1}
                    sc[v]["IS" if ts < OOS_START_1H else "OOS"].append(rec)
                    if ts >= PILOT_START: sc[v]["Pilot_Recent"].append(rec)
            if n_done % 45000 == 0: log(f"  Track 1H {n_done}/{len(tasks)}")
    for sym in DIR_SYMS:
        pr_c, ts_a, atr_a = cand_causal_ens.predict_proba(sd1h[sym].df), sd1h[sym].ts, sd1h[sym].atr
        for i in np.nonzero((ts_a >= common_start) & (ts_a < common_end) & np.isfinite(atr_a) & (atr_a > 0.0))[0]:
            pb, ps = float(pr_c[i, 1]), float(pr_c[i, 2])
            if (pb >= 0.55 and pb > ps) or (ps >= 0.55 and ps > pb):
                ts = int(ts_a[i]); rec = {"sym": sym, "i": int(i), "ts": ts, "open_t": ts + B1H, "d": 1 if pb > ps else -1}
                sc["PURE_ML1H_CAUSAL_055"]["IS" if ts < OOS_START_1H else "OOS"].append(rec)
                if ts >= PILOT_START: sc["PURE_ML1H_CAUSAL_055"]["Pilot_Recent"].append(rec)
    dc: Dict[Tuple[str, int, int], Any] = {}
    out_fn = lambda c: dc.setdefault((c["sym"], c["i"], c["d"]), directional_outcome(sd1h[c["sym"]], c["i"], c["d"], funding_map.get(c["sym"])))  # noqa: E731
    nt, vt = prior_n + len(all_variants), _var_trials_for([sc[v]["OOS"] for v in all_variants], out_fn, directional_cooldown_fn, OOS_START_1H, common_end, False, floor_var)
    port: Dict[str, Any] = {}
    for v in all_variants:
        d6_is, d6_oos = [c for c in sc[v]["IS"] if c["ts"] >= DEC6_START], [c for c in sc[v]["OOS"] if c["ts"] >= DEC6_START]
        port[v] = {
            "IS": summarize_variant(sc[v]["IS"], out_fn, directional_cooldown_fn, common_start, OOS_START_1H, d6_is, False, vt, nt),
            "OOS": summarize_variant(sc[v]["OOS"], out_fn, directional_cooldown_fn, OOS_START_1H, common_end, d6_oos, False, vt, nt),
            "Pilot_Recent": summarize_variant(sc[v]["Pilot_Recent"], out_fn, directional_cooldown_fn, PILOT_START, common_end, d6_oos, False, vt, nt),
        }
    p_cand, p_champ, p_b_30d = proba_diag["OOS_2025_2026"]["candidate_1h_causal_pre2025"], proba_diag["OOS_2025_2026"]["champion_1h_own_h5_spec"], proba_diag["Last_30d"]["candidate_1h_bundle_disk"]
    gate_causal = evaluate_track_gate(skew_ratio=p_cand["skew_ratio"], active_rate=p_cand["active_rate"], ece=p_cand["ece"], emitted_acc=p_cand["emitted_signals_accuracy"],
                                      champ_emitted_acc=p_champ["emitted_signals_accuracy"], cand_oos=port["D0_CAND_1H_CAUSAL"]["OOS"], champ_oos=port["D0_CHAMP_1H"]["OOS"], schema_ok=schema_ok)
    gate_bundle = evaluate_track_gate(skew_ratio=p_b_30d["skew_ratio"], active_rate=p_b_30d["active_rate"], ece=proba_diag["OOS_2025_2026"]["candidate_1h_bundle_disk"]["ece"],
                                      emitted_acc=proba_diag["OOS_2025_2026"]["candidate_1h_bundle_disk"]["emitted_signals_accuracy"], champ_emitted_acc=p_champ["emitted_signals_accuracy"],
                                      cand_oos=port["D0_CAND_1H_BUNDLE"]["OOS"], champ_oos=port["D0_CHAMP_1H"]["OOS"], schema_ok=schema_ok)
    return {
        "aligned_calendar": {"is_start_ms": common_start, "oos_start_ms": OOS_START_1H, "pilot_start_ms": PILOT_START, "end_ms": common_end},
        "proba_and_calibration": proba_diag, "portfolio_variants": port, "gate_causal_zero_lookahead": gate_causal, "gate_bundle_disk": gate_bundle,
        "track_verdict": "GO" if (gate_causal["passed"] and gate_bundle["passed"]) else "NO-GO",
    }, sd1h


def run_track_15m(
    con: Any, champ_1h_ens: _DefaultMLEnsemble, champ_15m_ens: _DefaultMLEnsemble, cand_15m_bundle: _DefaultMLEnsemble,
    schema_ok: bool, prior_n: int, floor_var: float,
) -> Tuple[Dict[str, Any], Dict[str, SD]]:
    raw15, raw1h = {s: load_binance_candles(con, s, "15m") for s in SCALP_SYMS}, {s: load_binance_candles(con, s, "1h") for s in SCALP_SYMS}
    with mp.get_context("fork").Pool(WORKERS) as pool: sd15 = dict(pool.map(_build_sd_task, list(raw15.items())))
    common6_start, common6_end = max(int(sd15[s].ts[0]) for s in SCALP_SYMS), min(int(sd15[s].ts[-1]) for s in SCALP_SYMS) + B15
    cut_30d, ood_start = common6_end - 30 * DAY, max(int(sd15[s].ts[0]) for s in OOD_15M_SYMS)
    ood_mid = ood_start + ((common6_end - ood_start) // (2 * B15)) * B15
    log("Fitting strict causal 15m candidates (pre-30d cutoff & pre-Dec03 cutoff)...")
    cand_pre30d, info_pre30d = fit_causal_candidate_ensemble(con, TRAIN_15M_SYMS, "15m", 25_000, cut_30d, 8, 1.4, 1.4, "balanced")
    cand_dec02, info_dec02 = fit_causal_candidate_ensemble(con, TRAIN_15M_SYMS, "15m", 25_000, POST_DEC02_START, 8, 1.4, 1.4, "balanced")
    ev15 = lambda syms, e, a, b: eval_proba_and_calibration(sd15, syms, e, a, b, 0.45, 8, 1.4, 1.4)  # noqa: E731
    proba_diag = {
        "Aligned_6Sym_30d_OOS": {"champion_15m": ev15(SCALP_SYMS, champ_15m_ens, cut_30d, common6_end), "candidate_15m_causal_pre30d": ev15(SCALP_SYMS, cand_pre30d, cut_30d, common6_end), "candidate_15m_bundle_disk": ev15(SCALP_SYMS, cand_15m_bundle, cut_30d, common6_end)},
        "Strict_PostDec02_6Sym_OOS": {"champion_15m": ev15(SCALP_SYMS, champ_15m_ens, POST_DEC02_START, common6_end), "candidate_15m_causal_dec02": ev15(SCALP_SYMS, cand_dec02, POST_DEC02_START, common6_end), "candidate_15m_causal_pre30d": ev15(SCALP_SYMS, cand_pre30d, POST_DEC02_START, common6_end), "candidate_15m_bundle_disk": ev15(SCALP_SYMS, cand_15m_bundle, POST_DEC02_START, common6_end)},
        "OutOfDomain_41k_OOS_DOGE_LINK_NEAR": {"champion_15m": ev15(OOD_15M_SYMS, champ_15m_ens, ood_mid, common6_end), "candidate_15m_causal_pre30d": ev15(OOD_15M_SYMS, cand_pre30d, ood_mid, common6_end), "candidate_15m_bundle_disk": ev15(OOD_15M_SYMS, cand_15m_bundle, ood_mid, common6_end)},
    }
    btc_cts, btc_reg = compute_btc_1h_regimes(raw1h["BTCUSDT"])
    mdl_map = {"CHAMP": champ_15m_ens, "CAUSAL_PRE30D": cand_pre30d, "CAUSAL_DEC02": cand_dec02, "BUNDLE": cand_15m_bundle}
    mdl_keys = tuple(mdl_map.keys())
    trig, probs_store = {m: {} for m in mdl_keys}, {m: {} for m in mdl_keys}
    sqz_stats: Dict[str, Any] = {m: {"buy_sqz_30d": 0, "sell_sqz_30d": 0, "buy_pass_30d": 0, "sell_pass_30d": 0} for m in mdl_keys}
    tasks_set = set()
    for s in SCALP_SYMS:
        sd = sd15[s]; d200, _, _ = align_h1_context(sd, raw1h[s], btc_cts, btc_reg)
        c, o, atr, kc_hi, kc_lo = sd.c, sd.o, sd.atr, sd.kc_mid + 1.5 * sd.atr, sd.kc_mid - 1.5 * sd.atr
        sqz = (sd.df["bb_high"].astype(float).to_numpy() < kc_hi) & (sd.df["bb_low"].astype(float).to_numpy() > kc_lo)
        sqz2 = np.r_[False, sqz[:-1]] & np.r_[False, False, sqz[:-2]]
        vz, natr = pd.to_numeric(sd.df["volume_zscore_20"], errors="coerce").to_numpy(float), (atr / np.where(c > 0.0, c, np.nan)) * 10_000.0
        ok = (np.arange(sd.n) >= 3) & sqz2 & np.isfinite(atr) & (atr > 0.0) & (c > 0.0) & np.isfinite(d200) & (vz >= 1.0) & (natr >= 35.0)
        r0 = np.where(ok, np.where((c > o) & (c > kc_hi) & (d200 >= 0.0), 1, np.where((c < o) & (c < kc_lo) & (d200 <= 0.0), -1, 0)), 0)
        m30 = (sd.ts >= cut_30d) & (sd.ts < common6_end)
        for mk in mdl_keys:
            pr = mdl_map[mk].predict_proba(sd.df); pb, ps = pr[:, 1], pr[:, 2]; probs_store[mk][s] = (pb, ps)
            tr_arr = np.where(np.where(r0 > 0, (pb >= 0.45) & (pb > ps), np.where(r0 < 0, (ps >= 0.45) & (ps > pb), False)), r0, 0)
            trig[mk][s] = tr_arr; tasks_set.update((s, int(i)) for i in np.nonzero(tr_arr != 0)[0])
            sqz_stats[mk]["buy_sqz_30d"] += int(((r0 == 1) & m30).sum()); sqz_stats[mk]["sell_sqz_30d"] += int(((r0 == -1) & m30).sum())
            sqz_stats[mk]["buy_pass_30d"] += int(((tr_arr == 1) & m30).sum()); sqz_stats[mk]["sell_pass_30d"] += int(((tr_arr == -1) & m30).sum())
    for st in sqz_stats.values():
        tot_sqz, tot_pass = st["buy_sqz_30d"] + st["sell_sqz_30d"], st["buy_pass_30d"] + st["sell_pass_30d"]
        st["cond_pass_rate_30d"] = round(float(tot_pass / tot_sqz), 4) if tot_sqz > 0 else 0.0
        st["cond_skew_30d"] = round(float(max(st["buy_pass_30d"], st["sell_pass_30d"]) / min(st["buy_pass_30d"], st["sell_pass_30d"])), 4) if (st["buy_pass_30d"] > 0 and st["sell_pass_30d"] > 0) else 999.0

    log(f"Track 15M SCALP_15M: evaluating {len(tasks_set)} triggered squeeze bars across S0 & S1...")
    ens_1h_15m = _PrecomputedEnsemble.from_ensemble(champ_1h_ens, {s: sd15[s].df.iloc[sorted({i for sym, i in tasks_set if sym == s})] for s in SCALP_SYMS})
    GW.update(cache_db=CACHE_DB, micro_db=MICRO_DB, sd15=sd15, ens_1h_live_15m=ens_1h_15m, core_s0=make_d0_core(ens_1h_15m), core_s1=make_d0_core(_Override15mModel()))
    comm: Dict[Tuple[str, int], Tuple[Any, Tuple[Any, ...]]] = {}
    if tasks_set:
        w_tasks = [(s, i, tuple((float(probs_store[mk][s][0][i]), float(probs_store[mk][s][1][i])) for mk in mdl_keys)) for s, i in sorted(tasks_set)]
        with mp.get_context("fork").Pool(WORKERS, initializer=_pool_init) as pool:
            for s, i, r_s0, r_s1_t in pool.imap_unordered(_w15, w_tasks, chunksize=32): comm[(s, i)] = (r_s0, r_s1_t)
    cands_by_var: Dict[str, List[Dict[str, Any]]] = {f"{mk}_{mode}": [] for mk in mdl_keys for mode in ("S0", "S1")}
    for (s, i), (r_s0, r_s1_t) in comm.items():
        ts = int(sd15[s].ts[i])
        if ts >= common6_end: continue
        for m_idx, mk in enumerate(mdl_keys):
            td = int(trig[mk][s][i])
            if td != 0:
                want = "BUY" if td > 0 else "SELL"
                for mode, cr in (("S0", r_s0), ("S1", r_s1_t[m_idx])):
                    if not cr[2] and cr[0] == want and cr[1] >= CONF_MIN:
                        cands_by_var[f"{mk}_{mode}"].append({"sym": s, "i": i, "ts": ts, "open_t": ts + B15, "d": td})
    sc_cache: Dict[Tuple[str, int, int], Any] = {}
    out_fn = lambda c: sc_cache.setdefault((c["sym"], c["i"], c["d"]), scalp_outcome(sd15[c["sym"]], c["i"], c["d"]))  # noqa: E731
    nt = prior_n + len(cands_by_var)
    vt = _var_trials_for([[c for c in cl if cut_30d <= c["ts"] < common6_end] for cl in cands_by_var.values()], out_fn, scalp_cooldown_fn, cut_30d, common6_end, True, floor_var)
    sim_w = lambda cl, syms, t0, t1: summarize_variant((sub := [c for c in cl if c["sym"] in syms and t0 <= c["ts"] < t1]), out_fn, scalp_cooldown_fn, t0, t1, [c for c in sub if c["ts"] >= DEC6_START], True, vt, nt)  # noqa: E731
    port_splits: Dict[str, Any] = {"Aligned_6Sym_30d_Split": {}, "Strict_PostDec02_6Sym_OOS": {}, "OutOfDomain_41k_DOGE_LINK_NEAR_Split": {}}
    for vk, cl in cands_by_var.items():
        port_splits["Aligned_6Sym_30d_Split"][vk] = {"IS": sim_w(cl, SCALP_SYMS, common6_start, cut_30d), "OOS": sim_w(cl, SCALP_SYMS, cut_30d, common6_end)}
        port_splits["Strict_PostDec02_6Sym_OOS"][vk] = {"OOS": sim_w(cl, SCALP_SYMS, POST_DEC02_START, common6_end)}
        port_splits["OutOfDomain_41k_DOGE_LINK_NEAR_Split"][vk] = {"IS": sim_w(cl, OOD_15M_SYMS, ood_start, ood_mid), "OOS": sim_w(cl, OOD_15M_SYMS, ood_mid, common6_end)}
    econ_ok = lambda ca, ch: bool(ca["pf"] >= ch["pf"] - 0.02 and ((ca["sum_r"] >= ch["sum_r"]) or (ca["pf"] > ch["pf"])) and ca["max_dd_pct"] <= ch["max_dd_pct"] + 3.0)  # noqa: E731
    p30_cand, p30_champ, p30_bundle = proba_diag["Aligned_6Sym_30d_OOS"]["candidate_15m_causal_pre30d"], proba_diag["Aligned_6Sym_30d_OOS"]["champion_15m"], proba_diag["Aligned_6Sym_30d_OOS"]["candidate_15m_bundle_disk"]
    s0_cand_30, s0_champ_30 = port_splits["Aligned_6Sym_30d_Split"]["CAUSAL_PRE30D_S0"]["OOS"], port_splits["Aligned_6Sym_30d_Split"]["CHAMP_S0"]["OOS"]
    s1_ok = econ_ok(port_splits["Aligned_6Sym_30d_Split"]["CAUSAL_PRE30D_S1"]["OOS"], port_splits["Aligned_6Sym_30d_Split"]["CHAMP_S1"]["OOS"])
    ood_causal_ok = econ_ok(port_splits["OutOfDomain_41k_DOGE_LINK_NEAR_Split"]["CAUSAL_PRE30D_S0"]["OOS"], port_splits["OutOfDomain_41k_DOGE_LINK_NEAR_Split"]["CHAMP_S0"]["OOS"])
    ood_bundle_s0, ood_champ_s0 = port_splits["OutOfDomain_41k_DOGE_LINK_NEAR_Split"]["BUNDLE_S0"]["OOS"], port_splits["OutOfDomain_41k_DOGE_LINK_NEAR_Split"]["CHAMP_S0"]["OOS"]
    ood_bundle_s1_ok = econ_ok(port_splits["OutOfDomain_41k_DOGE_LINK_NEAR_Split"]["BUNDLE_S1"]["OOS"], port_splits["OutOfDomain_41k_DOGE_LINK_NEAR_Split"]["CHAMP_S1"]["OOS"])
    post_dec02_ok = econ_ok(port_splits["Strict_PostDec02_6Sym_OOS"]["CAUSAL_DEC02_S0"]["OOS"], port_splits["Strict_PostDec02_6Sym_OOS"]["CHAMP_S0"]["OOS"])
    post_dec02_b_ok = econ_ok(port_splits["Strict_PostDec02_6Sym_OOS"]["BUNDLE_S0"]["OOS"], port_splits["Strict_PostDec02_6Sym_OOS"]["CHAMP_S0"]["OOS"])
    gate_causal = evaluate_track_gate(skew_ratio=p30_cand["skew_ratio"], active_rate=p30_cand["active_rate"], ece=p30_cand["ece"], emitted_acc=p30_cand["emitted_signals_accuracy"],
                                      champ_emitted_acc=p30_champ["emitted_signals_accuracy"], cand_oos=s0_cand_30, champ_oos=s0_champ_30, schema_ok=schema_ok,
                                      extra_econ_checks={"3d_s1_override_30d_econ_ok": s1_ok, "3e_ood_41k_econ_ok": ood_causal_ok, "3f_post_dec02_econ_ok": post_dec02_ok})
    gate_bundle = evaluate_track_gate(skew_ratio=p30_bundle["skew_ratio"], active_rate=p30_bundle["active_rate"], ece=p30_bundle["ece"], emitted_acc=p30_bundle["emitted_signals_accuracy"],
                                      champ_emitted_acc=p30_champ["emitted_signals_accuracy"], cand_oos=ood_bundle_s0, champ_oos=ood_champ_s0, schema_ok=schema_ok,
                                      extra_econ_checks={"3d_ood_41k_s1_econ_ok": ood_bundle_s1_ok, "3e_post_dec02_econ_ok": post_dec02_b_ok})
    diag_mixed_30d = evaluate_track_gate(skew_ratio=p30_bundle["skew_ratio"], active_rate=p30_bundle["active_rate"], ece=p30_bundle["ece"], emitted_acc=p30_bundle["emitted_signals_accuracy"],
                                         champ_emitted_acc=p30_champ["emitted_signals_accuracy"], cand_oos=port_splits["Aligned_6Sym_30d_Split"]["BUNDLE_S0"]["OOS"], champ_oos=s0_champ_30, schema_ok=schema_ok)
    return {
        "aligned_calendars": {"common_6sym_start_ms": common6_start, "cut_30d_ms": cut_30d, "post_dec02_start_ms": POST_DEC02_START, "common_6sym_end_ms": common6_end, "ood_41k_start_ms": ood_start, "ood_41k_mid_ms": ood_mid},
        "causal_fit_manifests": {"pre30d": info_pre30d, "dec02": info_dec02}, "proba_and_calibration": proba_diag, "squeeze_conditional_30d": sqz_stats,
        "portfolio_splits": port_splits, "gate_causal_zero_lookahead": gate_causal, "gate_bundle_true_oos": gate_bundle, "diagnostic_bundle_mixed_30d_overlap": diag_mixed_30d,
        "track_verdict": "GO" if (gate_causal["passed"] and gate_bundle["passed"]) else "NO-GO",
    }, sd15


def main() -> int:
    try: os.nice(10)
    except (AttributeError, OSError) as exc: logger.debug("os.nice(10) unavailable: %s", exc)
    ap = argparse.ArgumentParser(description="S8 Wave 2 Stage B Zero-Leakage ML OOS & Symmetry Gate Benchmark")
    ap.add_argument("--out", default=OUT_JSON); args = ap.parse_args(); t0 = time.time()
    con = ro_connect(CACHE_DB)
    try:
        funding_map = load_funding_map(con, DIR_SYMS)
        champ_1h, meta_c1h = load_ensemble_from_dir(CHAMP_DIR, ("lgbm_model_v1.joblib", "rf_model_v1.joblib"))
        cand_1h_b, meta_n1h = load_ensemble_from_dir(CAND_DIR, ("lgbm_model_v1.joblib", "rf_model_v1.joblib"))
        champ_15m, meta_c15 = load_ensemble_from_dir(CHAMP_DIR, ("lgbm_15m_v1.joblib", "rf_15m_v1.joblib"))
        cand_15m_b, meta_n15 = load_ensemble_from_dir(CAND_DIR, ("lgbm_15m_v1.joblib", "rf_15m_v1.joblib"))
        prior_n, (floor_var, s6_var) = max(200, int(get_prior_trials_count())), prior_sharpe_variance_floor()
        log("Fitting strict causal pre-2025 1h candidate ensemble (zero lookahead on 2025-01-01..2026-12-10)...")
        cand_1h_causal, info_1h_causal = fit_causal_candidate_ensemble(con, ML_1H_TRAINING_SYMBOLS, "1h", DEFAULT_ML_1H_MAX_CANDLES, OOS_START_1H, 16, 1.5, 1.5, None)
        track_1h, sd1h = run_track_1h(con, funding_map, champ_1h, cand_1h_b, cand_1h_causal, True, prior_n, floor_var)
        track_15m, sd15 = run_track_15m(con, champ_1h, champ_15m, cand_15m_b, True, prior_n, floor_var)
        compat = verify_candidate_schema_and_loaders(CAND_DIR, sd1h["BTCUSDT"].df, sd15["BTCUSDT"].df)
        if not compat["all_passed"]: track_1h["track_verdict"] = track_15m["track_verdict"] = "NO-GO"
    finally:
        con.close()
    report = _clean_json({
        "metadata": {
            "generated_utc": datetime.now(timezone.utc).isoformat(), "runtime_s": round(time.time() - t0, 2), "read_only_db": True,
            "prior_trials_n": prior_n, "prior_s6_s7_sharpe_var": round(s6_var, 4), "champion_dir": CHAMP_DIR, "candidate_dir": CAND_DIR,
            "causal_1h_pre2025_manifest": info_1h_causal, "bundle_metadata": {"champion_1h": meta_c1h, "candidate_1h": meta_n1h, "champion_15m": meta_c15, "candidate_15m": meta_n15},
            "schema_and_loader_compat": compat,
        },
        "track_1h_directional": track_1h, "track_15m_scalp": track_15m,
        "summary_verdicts": {"track_1h_directional": track_1h["track_verdict"], "track_15m_scalp": track_15m["track_verdict"]},
    })
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".tmp", "w", encoding="utf-8") as fh: json.dump(report, fh, indent=2, allow_nan=False)
    os.replace(args.out + ".tmp", args.out)
    log(f"Saved {args.out} in {report['metadata']['runtime_s']}s | Verdicts: {report['summary_verdicts']}")
    return 0


if __name__ == "__main__": raise SystemExit(main())
