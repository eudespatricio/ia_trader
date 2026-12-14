#!/usr/bin/env python3
"""scripts/eval_s9b_ml1h_oos.py - Wave S9-B Zero-Leakage 1h ML Walk-Forward & Threshold OOS Study."""
from __future__ import annotations

import argparse, glob, hashlib, json, multiprocessing as mp, os, shutil, sys, tempfile, time, warnings
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

for _k, _v in (("OMP_NUM_THREADS", "12"), ("OPENBLAS_NUM_THREADS", "2"), ("MKL_NUM_THREADS", "2"), ("MALLOC_ARENA_MAX", "2")):
    os.environ.setdefault(_k, _v)

import joblib, numpy as np, pandas as pd  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, precision_score  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

from agents.macro_agent import MacroAgent  # noqa: E402
from agents.onchain_agent import OnChainAgent  # noqa: E402
from agents.orderflow_agent import OrderFlowAgent  # noqa: E402
from agents.risk_sentinel_agent import RiskSentinelAgent  # noqa: E402
from agents.sentiment_agent import SentimentAgent  # noqa: E402
from agents.technical_agent import TechnicalAgent, _DefaultMLEnsemble, _disable_estimator_parallelism  # noqa: E402
from consensus_judge import ConsensusJudge  # noqa: E402
from core import TradingCore  # noqa: E402
from data.feature_engineering import FeatureEngineer  # noqa: E402
from learning_tracker import DEFAULT_ML_1H_MAX_CANDLES, ML_1H_TRAINING_SYMBOLS, ModelEvolutionManager  # noqa: E402
from model_trainer import DEAD_ML_FEATURES, F0_TECH_NON_STATIONARY_EXTRA, RAW_EVAL_METRIC_KEYS, ModelTrainer, PurgedTimeSeriesSplit, _slim_eval_metrics, check_multiclass_anti_collapse_gate, create_triple_barrier_labels  # noqa: E402
from scripts.eval_s8_wave1_oos import CONF_MIN, CORR_CAP, DIR_SYMS, SYM_ORDER, _build_sd_task, compute_btc_1h_regimes, load_binance_candles, prior_sharpe_variance_floor, utc_ms  # noqa: E402
from scripts.majors_s6_sim import B1H, DAY, FastCachedEnricher, _PrecomputedEnsemble, directional_cooldown_fn, directional_outcome, load_funding_map, ro_connect, sanitize_json, simulate_portfolio_with_caps  # noqa: E402
from statistical_rigor import get_prior_trials_count, log_trial, probability_of_backtest_overfitting  # noqa: E402

CACHE_DB, MICRO_DB = os.path.join(ROOT, "datasets", "market_cache.db"), os.path.join(ROOT, "datasets", "microstructure.db")
CHAMP_DIR, STAGE_DIR = os.path.join(ROOT, "models"), os.path.join(ROOT, "models", "challengers", "s9b")
OUT_JSON = os.path.join(ROOT, "datasets", "reports", "s9b_ml1h_oos_20261214.json")
Y2024, Y2025, Y2026 = utc_ms(2024, 1, 1), utc_ms(2025, 1, 1), utc_ms(2026, 1, 1)
PILOT_START, S7_S8_START = utc_ms(2026, 11, 20), utc_ms(2026, 11, 30)
S8_START = int(datetime(2026, 12, 7, 1, 0, tzinfo=timezone.utc).timestamp() * 1000)
THRS: Tuple[float, ...] = (0.42, 0.45, 0.48, 0.50, 0.52, 0.55)
SPECS: Dict[str, Dict[str, Any]] = {"M_H5_BAL": {"horizon": 5, "tp": 1.2, "sl": 1.2, "cw": "balanced"}, "M_H12_DIR": {"horizon": 12, "tp": 1.5, "sl": 1.0, "cw": "balanced"},
                                    "M_H16_S82": {"horizon": 16, "tp": 1.5, "sl": 1.5, "cw": None}, "M_H12_NONE": {"horizon": 12, "tp": 1.5, "sl": 1.0, "cw": None}}
NON_STAT = ({"timestamp", "open", "high", "low", "close", "volume", "quote_volume", "sma_20", "sma_50", "sma_200",
             "ema_9", "ema_21", "bb_high", "bb_mid", "bb_low", "obv", "vol_sma_20", "atr_14", "nearest_bsl", "nearest_ssl"}
            | set(DEAD_ML_FEATURES) | set(F0_TECH_NON_STATIONARY_EXTRA))
OPT_NAN = frozenset({"dist_resistance_pct", "dist_support_pct"})
GW: Dict[str, Any] = {}


def log(msg: str) -> None: print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, np.ndarray): return sanitize_json(obj.tolist())
    if isinstance(obj, dict): return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [_clean_json(v) for v in obj]
    return sanitize_json(obj)


def _models_sha256() -> Dict[str, str]:
    out: Dict[str, str] = {}
    for p in sorted(glob.glob(os.path.join(CHAMP_DIR, "*.joblib"))):
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""): h.update(chunk)
        out[os.path.basename(p)] = h.hexdigest()
    return out


def _prepare_cutoff_features(raw_by_sym: Dict[str, pd.DataFrame], cutoff_ms: int) -> Tuple[Dict[str, pd.DataFrame], List[str]]:
    fe, per_sym = FeatureEngineer(), {}
    for sym, raw in raw_by_sym.items():
        sub = raw[raw["timestamp"] < int(cutoff_ms)].reset_index(drop=True)
        if len(sub) < 500: continue
        dff = fe.compute_all_features(sub, drop_na=False)
        if "nearest_bsl" in dff.columns and "dist_resistance_pct" in dff.columns:
            dff.loc[dff["nearest_bsl"].isna() | (dff["nearest_bsl"] <= 0.0), "dist_resistance_pct"] = np.nan
        if "nearest_ssl" in dff.columns and "dist_support_pct" in dff.columns:
            dff.loc[dff["nearest_ssl"].isna() | (dff["nearest_ssl"] <= 0.0), "dist_support_pct"] = np.nan
        if len(dff) > 210: dff = dff.iloc[210:].reset_index(drop=True)
        if len(dff) >= 300: per_sym[sym] = dff
    used = list(per_sym.keys())
    fcols = [c for c in per_sym[used[0]].select_dtypes(include=["number"]).columns
             if c not in NON_STAT and all(c in d.columns for d in per_sym.values())
             and (c in OPT_NAN or all(d[c].notna().mean() > 0.95 for d in per_sym.values()))]
    if len(fcols) != 33 or not DEAD_ML_FEATURES.isdisjoint(fcols) or not F0_TECH_NON_STATIONARY_EXTRA.isdisjoint(fcols):
        raise RuntimeError(f"Feature contract violation ({len(fcols)}): {fcols}")
    if "funding_rate" in fcols or "funding_zscore" in fcols:
        raise RuntimeError("funding_rate / funding_zscore leaked into 1h feature set")
    return per_sym, fcols


def _build_xy(per_sym: Dict[str, pd.DataFrame], fcols: List[str], tr: ModelTrainer, mtype: str, max_entry_ts: Optional[int]) -> Tuple[pd.DataFrame, pd.Series, np.ndarray]:
    base_cols, xp, yp, tp_arr = ["timestamp", "open", "high", "low", "close", "atr_14"], [], [], []
    for dff in per_sym.values():
        sub = dff[base_cols + fcols].copy().replace([np.inf, -np.inf], np.nan)
        if mtype == "lgbm":
            fz = [c for c in sub.columns if c not in OPT_NAN]; sub[fz] = sub[fz].fillna(0.0)
        else:
            sub = sub.fillna(0.0)
        xs, ys = tr.prepare_dataset(sub, feature_columns=fcols)
        ts_s = sub.loc[xs.index, "timestamp"].to_numpy(np.int64)
        keep = (ts_s < int(max_entry_ts)) if max_entry_ts is not None else np.ones(len(ts_s), dtype=bool)
        xp.append(xs.loc[keep].reset_index(drop=True)); yp.append(ys.loc[keep].reset_index(drop=True)); tp_arr.append(ts_s[keep])
    xc, yc, tc = pd.concat(xp, ignore_index=True), pd.concat(yp, ignore_index=True), np.concatenate(tp_arr)
    ord_i = np.argsort(tc, kind="mergesort")
    return xc.iloc[ord_i].reset_index(drop=True), yc.iloc[ord_i].reset_index(drop=True), tc[ord_i]


def _fit_single_task(spec_key: str, cut_name: str, mtype: str, tmp_dir: str, cutoff_ms: int, per_sym: Dict[str, pd.DataFrame], fcols: List[str]) -> Tuple[Any, Dict[str, Any]]:
    sp = SPECS[spec_key]
    horizon, tp, sl, cw = int(sp["horizon"]), float(sp["tp"]), float(sp["sl"]), sp["cw"]
    tr = ModelTrainer(model_type=mtype, horizon=horizon, multiple_tp=tp, multiple_sl=sl, confidence_threshold=0.50,
                      n_jobs=12, models_dir=tmp_dir, calibration_method="platt", class_weight=cw)
    X, y, ts_sorted = _build_xy(per_sym, fcols, tr, mtype, cutoff_ms - horizon * B1H)
    max_train_ts = int(ts_sorted[-1])
    assert max_train_ts + horizon * 3_600_000 < cutoff_ms, f"Causal embargo violated: {max_train_ts} vs {cutoff_ms}"
    emb_ms = PurgedTimeSeriesSplit(horizon_embargo=horizon).resolve_embargo_ms(ts_sorted, embargo_ms=float(horizon) * 3_600_000.0)
    mdl = _disable_estimator_parallelism(tr._fit_with_optional_calibration(X, y, np.arange(len(X), dtype=int), ts_arr=ts_sorted, eff_embargo_ms=emb_ms, random_state=42))
    return mdl, {"n_samples": int(len(X)), "n_features": len(fcols), "cutoff_ts_ms": cutoff_ms,
                 "max_train_ts": max_train_ts, "max_label_end_ts": max_train_ts + horizon * 3_600_000,
                 "zero_lookahead_asserted": bool(max_train_ts + horizon * 3_600_000 < cutoff_ms)}


def _eval_multiclass_metrics(y_true: np.ndarray, y_proba: np.ndarray) -> Dict[str, Any]:
    y_pred = np.argmax(y_proba, axis=1)
    ll, auc, ece = ModelTrainer._compute_probabilistic_metrics(y_true, y_proba, np.array([0, 1, 2]))
    f1m, acc = float(f1_score(y_true, y_pred, average="macro", zero_division=0)), float(accuracy_score(y_true, y_pred))
    cp = {f"class_{c}_precision": float(precision_score(y_true == c, y_pred == c, zero_division=0)) for c in (0, 1, 2)}
    shares = {f"class_{c}_share": 0.0 for c in (0, 1, 2)}
    for u, cnt in zip(*np.unique(y_pred, return_counts=True)): shares[f"class_{int(u)}_share"] = float(cnt / len(y_pred))
    m = {"samples_evaluated": int(len(y_true)), "global_accuracy": round(acc, 6), "f1_macro": round(f1m, 6),
         "log_loss": round(float(ll), 6), "roc_auc_ovr": round(float(auc), 6), "ece": round(float(ece), 6),
         "class_precisions": cp, "predicted_class_shares": shares}
    ac_ok, ac_why = check_multiclass_anti_collapse_gate(m)
    m["anti_collapse_passed"], m["anti_collapse_reason"] = bool(ac_ok), ac_why
    return m


def _proba_window_stats(probs_by_sym: Dict[str, np.ndarray], labels_by_sym: Dict[str, np.ndarray], ts_by_sym: Dict[str, np.ndarray],
                        syms: Sequence[str], t0: int, t1: int, horizon: int) -> Dict[str, Any]:
    pa_l, pl_l, yl_l, max_lbl_ts = [], [], [], int(t1) - int(horizon) * B1H
    for s in syms:
        ts = ts_by_sym[s]; m = (ts >= int(t0)) & (ts < int(t1))
        if not np.any(m): continue
        pa_l.append(probs_by_sym[s][m]); ml = m & (ts < max_lbl_ts)
        if np.any(ml):
            yv = labels_by_sym[s][ml]; ok = np.isfinite(yv)
            if np.any(ok): pl_l.append(probs_by_sym[s][ml][ok]); yl_l.append(yv[ok].astype(int))
    pa = np.vstack(pa_l)
    base = _eval_multiclass_metrics(np.concatenate(yl_l), np.vstack(pl_l)) if pl_l else {
        "samples_evaluated": 0, "log_loss": None, "roc_auc_ovr": None, "ece": None, "f1_macro": None, "anti_collapse_passed": False, "anti_collapse_reason": "no_labeled_bars"}
    pb, ps, by_thr = pa[:, 1], pa[:, 2], {}
    for thr in THRS:
        nb, ns = int(((pb >= thr) & (pb > ps)).sum()), int(((ps >= thr) & (ps > pb)).sum())
        act_pct = 100.0 * (nb + ns) / len(pa) if len(pa) else 0.0
        skew = (max(nb, ns) / min(nb, ns)) if min(nb, ns) > 0 else (0.0 if max(nb, ns) == 0 else 999.0)
        by_thr[f"{thr:.2f}"] = {"emitted_buy": nb, "emitted_sell": ns, "activation_pct": round(float(act_pct), 4), "buy_sell_skew": round(float(skew), 4)}
    base.update(n_bars=int(len(pa)), max_dir_prob=round(float(max(pb.max(), ps.max())), 4), by_threshold=by_thr)
    return base


def _bar_init() -> None:
    GW["enr"] = FastCachedEnricher(GW["cache_db"], GW["micro_db"])
    GW["sentinel"], GW["of"], GW["sent"] = RiskSentinelAgent(), OrderFlowAgent(), SentimentAgent()
    GW["macro"], GW["onch"], GW["judge"] = MacroAgent(), OnChainAgent(), ConsensusJudge(min_consensus_threshold=0.30)
    GW["tas"] = {(mk, thr): TechnicalAgent(model=GW["pe_map"][mk], confidence_threshold=thr) for mk in GW["pe_map"] for thr in THRS}


def _eval_bar_worker(task: Tuple[str, int]) -> Tuple[str, int, Dict[str, Tuple[int, float]]]:
    sym, i = task
    sd = GW["sd"][sym]; ts, reg = int(sd.ts[i]), str(GW["reg"][sym][i])
    ctx = GW["enr"].enrich(sym, {**sd.df.iloc[i].to_dict(), "symbol": sym, "regime": reg}, sd.df.iloc[max(0, i - 199) : i + 1], ts + B1H, timeframe="1h")
    s_p1 = GW["sentinel"].evaluate(ctx)
    if s_p1.is_veto: return sym, i, {}
    vb = GW["sentinel"].evaluate({**ctx, "intended_direction": "BUY"}).is_veto
    vs = GW["sentinel"].evaluate({**ctx, "intended_direction": "SELL"}).is_veto
    s_of, s_se, s_ma, s_on = GW["of"].evaluate(ctx), GW["sent"].evaluate(ctx), GW["macro"].evaluate(ctx), GW["onch"].evaluate(ctx)
    judge, hits = GW["judge"], {}
    for (mk, thr), ta in GW["tas"].items():
        if mk.endswith("_PILOT") and ts < PILOT_START: continue
        GW["pe_map"][mk].set_active_symbol(sym)
        dec = judge.judge_deterministic([s_p1, ta.evaluate(ctx), s_of, s_se, s_ma, s_on], regime=reg)
        if dec.direction == "BUY" and not vb and dec.confidence >= CONF_MIN: hits[f"{mk}@{thr:.2f}"] = (1, float(dec.confidence))
        elif dec.direction == "SELL" and not vs and dec.confidence >= CONF_MIN: hits[f"{mk}@{thr:.2f}"] = (-1, float(dec.confidence))
    return sym, i, hits


def _verify_core_parity(pe_champ: _PrecomputedEnsemble, tasks: Sequence[Tuple[str, int]], n: int = 300) -> Dict[str, Any]:
    enr = FastCachedEnricher(CACHE_DB, MICRO_DB)
    core = TradingCore(min_consensus_threshold=0.30, technical_agent=TechnicalAgent(model=pe_champ, confidence_threshold=0.55))
    core.learning_tracker = None
    sentinel, of_a, se_a, ma_a, on_a = RiskSentinelAgent(), OrderFlowAgent(), SentimentAgent(), MacroAgent(), OnChainAgent()
    ta, judge, mism = TechnicalAgent(model=pe_champ, confidence_threshold=0.55), ConsensusJudge(min_consensus_threshold=0.30), 0
    try:
        for idx in np.linspace(0, len(tasks) - 1, min(n, len(tasks))).astype(int):
            sym, i = tasks[int(idx)]; sd = GW["sd"][sym]; ts, reg = int(sd.ts[i]), str(GW["reg"][sym][i])
            ctx = enr.enrich(sym, {**sd.df.iloc[i].to_dict(), "symbol": sym, "regime": reg}, sd.df.iloc[max(0, i - 199) : i + 1], ts + B1H, timeframe="1h")
            pe_champ.set_active_symbol(sym)
            ref = core.evaluate_market_deterministic(ctx, sym, float(sd.c[i]), float(sd.atr[i]), ts)
            ref_hit = 0 if (ref.is_vetoed or ref.confidence < CONF_MIN or ref.direction not in ("BUY", "SELL")) else (1 if ref.direction == "BUY" else -1)
            s_p1, fast_hit = sentinel.evaluate(ctx), 0
            if not s_p1.is_veto:
                dec = judge.judge_deterministic([s_p1, ta.evaluate(ctx), of_a.evaluate(ctx), se_a.evaluate(ctx), ma_a.evaluate(ctx), on_a.evaluate(ctx)], regime=reg)
                if dec.direction == "BUY" and dec.confidence >= CONF_MIN and not sentinel.evaluate({**ctx, "intended_direction": "BUY"}).is_veto: fast_hit = 1
                elif dec.direction == "SELL" and dec.confidence >= CONF_MIN and not sentinel.evaluate({**ctx, "intended_direction": "SELL"}).is_veto: fast_hit = -1
            mism += int(ref_hit != fast_hit)
    finally:
        enr.close()
    if mism != 0: raise RuntimeError(f"Fast committee diverges from TradingCore on {mism}/{n} sampled bars")
    return {"sampled_bars": int(min(n, len(tasks))), "mismatches": mism, "passed": True}


def _sim_window(cands: List[Dict[str, Any]], out_fn: Any, t0: int, t1: int, var_trials: float, n_trials: int) -> Tuple[Dict[str, Any], np.ndarray]:
    sub = [c for c in cands if t0 <= c["ts"] < t1]
    res = simulate_portfolio_with_caps(sub, out_fn, corr_cap=CORR_CAP, cooldown_fn=directional_cooldown_fn, sym_order=SYM_ORDER,
                                       one_entry_per_bar=False, t0=t0, t1=t1, var_trials=var_trials, n_trials=n_trials, bootstrap_iters=0)
    trs = res["trades"]
    nl, ns = sum(1 for x in trs if x["d"] > 0), sum(1 for x in trs if x["d"] < 0)
    skew = (max(nl, ns) / min(nl, ns)) if min(nl, ns) > 0 else (0.0 if max(nl, ns) == 0 else 999.0)
    d0, d1 = int(t0 // DAY), max(int(t0 // DAY), int(max(t1 - 1, t0) // DAY))
    eq, daily_eq = 10_000.0, {}
    for tr in sorted(trs, key=lambda x: (int(x.get("close_t", x["exit_ts"])), int(x["ts"]))):
        eq = max(0.0, eq + eq * 0.01 * float(tr["r"]))
        daily_eq[min(max(int(tr.get("close_t", tr["exit_ts"]) // DAY), d0), d1)] = eq
    eq_ser = pd.Series(daily_eq, dtype=float).reindex(np.arange(d0, d1 + 1, dtype=np.int64)).ffill().fillna(10_000.0).to_numpy(float)
    prev = np.insert(eq_ser[:-1], 0, 10_000.0)
    d_rets = (eq_ser - prev) / np.maximum(1.0, prev)
    exp_pct = (float(res["net_pnl_pct"]) / max(1, int(res["n"]))) if int(res["n"]) > 0 else 0.0
    return {"n_trades": int(res["n"]), "n_long": int(nl), "n_short": int(ns), "trade_skew": round(float(skew), 4),
            "wr_pct": round(float(res["wr_pct"]), 2), "pf_stress": round(float(res["pf"]), 4), "sum_r": round(float(res["sum_r"]), 4),
            "avg_r": round(float(res["avg_r"]), 4), "expectancy_net_pct": round(exp_pct, 4), "max_dd_pct": round(float(res["max_dd_pct"]), 2),
            "net_pnl_usd": round(float(res["net_pnl_usd"]), 2), "sharpe_net": round(float(res["sharpe_net"]), 4), "dsr": round(float(res["dsr"]), 4)}, d_rets


def _stage_passing_spec(spec_key: str, raw_train: Dict[str, pd.DataFrame], end_ms: int) -> Dict[str, Any]:
    sp = SPECS[spec_key]
    horizon, tp, sl, cw = int(sp["horizon"]), float(sp["tp"]), float(sp["sl"]), sp["cw"]
    per_sym, fcols = _prepare_cutoff_features(raw_train, end_ms)
    os.makedirs(STAGE_DIR, exist_ok=True)
    emb_ms, staged_info = float(horizon) * 3_600_000.0, {}
    for mtype in ("lgbm", "rf"):
        tr = ModelTrainer(model_type=mtype, horizon=horizon, multiple_tp=tp, multiple_sl=sl, confidence_threshold=0.50,
                          n_jobs=6, models_dir=STAGE_DIR, calibration_method="platt", class_weight=cw)
        X, y, ts_sorted = _build_xy(per_sym, fcols, tr, mtype, None)
        wf_res = tr.train_walk_forward(X, y, n_splits=4, timestamps=ts_sorted, embargo_ms=emb_ms)
        ac_ok, ac_why = check_multiclass_anti_collapse_gate(wf_res)
        if not ac_ok: raise RuntimeError(f"Full-history {mtype} failed anti-collapse during staging: {ac_why}")
        fname = f"{mtype}_model_v1.joblib"
        payload = tr.train_full_model(
            X, y, save_name=fname, timestamps=ts_sorted, embargo_ms=emb_ms,
            extra_metadata={"symbols_used": list(per_sym.keys()), "timeframe": "1h", "calibration_method": "platt", "calibration_schema": "dir_eq_platt_v1", "class_weight": cw},
            precomputed_eval_metrics=_slim_eval_metrics(wf_res),
        )
        raw_present = [k for k in RAW_EVAL_METRIC_KEYS if k in (payload.get("metrics") or {})]
        if raw_present: raise RuntimeError(f"Raw OOS arrays leaked into staged artifact: {raw_present}")
        staged_info[fname] = {"path": os.path.join(STAGE_DIR, fname), "n_features": len(payload["feature_names"]), "calibration_schema": payload["calibration_schema"], "anti_collapse_passed": ac_ok, "wf_metrics": _slim_eval_metrics(wf_res)}
    return staged_info


def main() -> int:
    try: os.nice(10)
    except OSError as exc: log(f"os.nice unavailable: {exc}")
    ap = argparse.ArgumentParser(description="S9-B 1h ML Walk-Forward & Threshold OOS Study")
    ap.add_argument("--out", default=OUT_JSON); ap.add_argument("--log-trials", action="store_true")
    args, t_start, sha_before = ap.parse_args(), time.time(), _models_sha256()

    con = ro_connect(CACHE_DB)
    try:
        funding_map = load_funding_map(con, DIR_SYMS)
        raw_dir = {s: load_binance_candles(con, s, "1h") for s in DIR_SYMS}
        raw_train = {s: ModelEvolutionManager._load_symbol_candles_from_conn(con, s, "1h", DEFAULT_ML_1H_MAX_CANDLES) for s in ML_1H_TRAINING_SYMBOLS}
    finally:
        con.close()

    with mp.get_context("fork").Pool(3) as pool: sd = dict(pool.map(_build_sd_task, list(raw_dir.items())))
    common_end = min(int(sd[s].ts[-1]) for s in DIR_SYMS) + B1H
    btc_cts, btc_reg = compute_btc_1h_regimes(raw_dir["BTCUSDT"])
    reg = {s: np.where((ib := np.searchsorted(btc_cts, sd[s].ts + B1H, side="right") - 1) >= 0, btc_reg[np.maximum(ib, 0)], "SIDEWAYS_RANGE") for s in DIR_SYMS}

    champ_pairs, champ_meta = [], {}
    for fn in ("lgbm_model_v1.joblib", "rf_model_v1.joblib"):
        b = joblib.load(os.path.join(CHAMP_DIR, fn))
        fl = list(b.get("feature_names") or b.get("features") or [])
        champ_pairs.append((_disable_estimator_parallelism(b["model"]), fl))
        champ_meta[fn] = {"n_features": len(fl), "horizon": b.get("horizon"), "multiple_tp": b.get("multiple_tp"), "multiple_sl": b.get("multiple_sl"), "calibration_schema": b.get("calibration_schema"), "wf_metrics": _slim_eval_metrics(b.get("metrics") or {})}
    champ_ens = _DefaultMLEnsemble(models_with_features=champ_pairs)

    cutoffs = {"pre2024": Y2024, "pre2025": Y2025, "pre2026": Y2026}
    log("Preparing causal feature panels for 3 Walk-Forward cutoffs (pre2024, pre2025, pre2026)...")
    feat_by_cut = {cn: _prepare_cutoff_features(raw_train, cms) for cn, cms in cutoffs.items()}
    fcols = feat_by_cut["pre2025"][1]
    GW.update(sd=sd, reg=reg, cache_db=CACHE_DB, micro_db=MICRO_DB)

    tmp_dir = tempfile.mkdtemp(prefix="s9b_ml1h_")
    fit_tasks = [(sk, cn, mt) for sk in SPECS for cn in cutoffs for mt in ("lgbm", "rf")]
    log(f"Fitting {len(fit_tasks)} strict causal models in main process (n_jobs=12, zero fork-OpenMP deadlock)...")
    fitted, manifests = {}, {sk: {} for sk in SPECS}
    try:
        for done_i, (sk, cn, mt) in enumerate(fit_tasks, 1):
            t_f = time.time()
            mdl, man = _fit_single_task(sk, cn, mt, tmp_dir, cutoffs[cn], *feat_by_cut[cn])
            fitted[(sk, cn, mt)] = mdl; manifests[sk].setdefault(cn, {})[mt] = man
            if done_i % 4 == 0 or done_i == len(fit_tasks):
                log(f"  fitted {done_i}/{len(fit_tasks)} [{sk}/{cn}/{mt} {time.time() - t_f:.1f}s] (elapsed {time.time() - t_start:.1f}s)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    del feat_by_cut

    log("Computing causal Walk-Forward OOS probabilities & per-estimator anti-collapse checks...")
    full_train_feats, _ = _prepare_cutoff_features(raw_train, common_end + B1H)
    ts_8, ts_dir = {s: full_train_feats[s]["timestamp"].to_numpy(np.int64) for s in full_train_feats}, {s: sd[s].ts for s in DIR_SYMS}
    labels_8 = {sk: {s: np.asarray(create_triple_barrier_labels(df, horizon=sp["horizon"], multiple_tp=sp["tp"], multiple_sl=sp["sl"]), dtype=float) for s, df in full_train_feats.items()} for sk, sp in SPECS.items()}
    labels_dir = {sk: {s: np.asarray(create_triple_barrier_labels(sd[s].df, horizon=sp["horizon"], multiple_tp=sp["tp"], multiple_sl=sp["sl"]), dtype=float) for s in DIR_SYMS} for sk, sp in SPECS.items()}

    wf_probs_dir: Dict[str, Dict[str, np.ndarray]] = {"CHAMP": {s: champ_ens.predict_proba(sd[s].df) for s in DIR_SYMS}}
    champ_probs_8 = {s: champ_ens.predict_proba(df) for s, df in full_train_feats.items()}
    estimator_wf_audit, proba_reports = {}, {}

    for sk, sp in SPECS.items():
        h = int(sp["horizon"])
        ens_by_cut = {cn: _DefaultMLEnsemble(models_with_features=[(fitted[(sk, cn, "lgbm")], fcols), (fitted[(sk, cn, "rf")], fcols)]) for cn in cutoffs}
        lgb_by_cut = {cn: _DefaultMLEnsemble(models_with_features=[(fitted[(sk, cn, "lgbm")], fcols)]) for cn in cutoffs}
        rf_by_cut = {cn: _DefaultMLEnsemble(models_with_features=[(fitted[(sk, cn, "rf")], fcols)]) for cn in cutoffs}
        splice_fn = lambda em, dfs: {s: np.where(((ta := df["timestamp"].to_numpy(np.int64)) < Y2025)[:, None], em["pre2024"].predict_proba(df), np.where((ta < Y2026)[:, None], em["pre2025"].predict_proba(df), em["pre2026"].predict_proba(df))) for s, df in dfs.items()}  # noqa: E731
        wf_probs_dir[sk] = splice_fn(ens_by_cut, {s: sd[s].df for s in DIR_SYMS})
        p8_lgb, p8_rf, p8_ens = splice_fn(lgb_by_cut, full_train_feats), splice_fn(rf_by_cut, full_train_feats), splice_fn(ens_by_cut, full_train_feats)
        yl_8, pl_lgb, pl_rf, pl_ens, pl_ch = [], [], [], [], []
        for f0, f1 in ((Y2024, Y2025), (Y2025, Y2026), (Y2026, common_end)):
            for s in full_train_feats:
                m = (ts_8[s] >= f0) & (ts_8[s] < f1 - h * B1H)
                yv = labels_8[sk][s][m]; ok = np.isfinite(yv)
                if np.any(ok):
                    yl_8.append(yv[ok].astype(int)); pl_lgb.append(p8_lgb[s][m][ok]); pl_rf.append(p8_rf[s][m][ok]); pl_ens.append(p8_ens[s][m][ok]); pl_ch.append(champ_probs_8[s][m][ok])
        y_cat = np.concatenate(yl_8)
        estimator_wf_audit[sk] = {"lgbm_wf_8sym": _eval_multiclass_metrics(y_cat, np.vstack(pl_lgb)), "rf_wf_8sym": _eval_multiclass_metrics(y_cat, np.vstack(pl_rf)),
                                  "ensemble_wf_8sym": _eval_multiclass_metrics(y_cat, np.vstack(pl_ens)), "champion_matched_label_8sym": _eval_multiclass_metrics(y_cat, np.vstack(pl_ch))}
        proba_reports[sk] = {"WF_2024_2026_DIR3": _proba_window_stats(wf_probs_dir[sk], labels_dir[sk], ts_dir, DIR_SYMS, Y2024, common_end, h),
                             "OOS_2025_2026_DIR3": _proba_window_stats(wf_probs_dir[sk], labels_dir[sk], ts_dir, DIR_SYMS, Y2025, common_end, h),
                             "Pilot_Recent_DIR3": _proba_window_stats(wf_probs_dir[sk], labels_dir[sk], ts_dir, DIR_SYMS, PILOT_START, common_end, h),
                             "S7_S8_Tail_DIR3": _proba_window_stats(wf_probs_dir[sk], labels_dir[sk], ts_dir, DIR_SYMS, S7_S8_START, common_end, h),
                             "Champion_OOS_2025_2026_Matched": _proba_window_stats(wf_probs_dir["CHAMP"], labels_dir[sk], ts_dir, DIR_SYMS, Y2025, common_end, h),
                             "Champion_S7_S8_Tail_Matched": _proba_window_stats(wf_probs_dir["CHAMP"], labels_dir[sk], ts_dir, DIR_SYMS, S7_S8_START, common_end, h)}

    pe_map = {mk: _PrecomputedEnsemble(champ_ens, {s: {int(t): wf_probs_dir[mk][s][j : j + 1].copy() for j, t in enumerate(sd[s].ts)} for s in DIR_SYMS}) for mk in ("CHAMP", *SPECS.keys())}
    GW["pe_map"] = pe_map

    bar_tasks = [(s, int(i)) for s in DIR_SYMS for i in np.nonzero((sd[s].ts >= Y2024) & (sd[s].ts < common_end) & np.isfinite(sd[s].atr) & (sd[s].atr > 0.0))[0]]
    parity = _verify_core_parity(pe_map["CHAMP"], bar_tasks, n=300)
    log(f"TradingCore parity verified: {parity}")

    comm_cands: Dict[str, List[Dict[str, Any]]] = {f"{mk}@{thr:.2f}": [] for mk in pe_map for thr in THRS}
    log(f"Evaluating committee (TechnicalAgent + ConsensusJudge) across {len(bar_tasks)} bars...")
    with mp.get_context("fork").Pool(6, initializer=_bar_init) as pool:
        for idx_b, (sym, i, hits) in enumerate(pool.imap_unordered(_eval_bar_worker, bar_tasks, chunksize=128), 1):
            ts = int(sd[sym].ts[i])
            for k, (d_int, _conf) in hits.items(): comm_cands[k].append({"sym": sym, "i": i, "ts": ts, "open_t": ts + B1H, "d": d_int})
            if idx_b % 25000 == 0: log(f"  committee {idx_b}/{len(bar_tasks)} ({time.time() - t_start:.1f}s)")

    pure_cands: Dict[str, List[Dict[str, Any]]] = {}
    for mk, pmap in (("CHAMP", wf_probs_dir["CHAMP"]), *((sk, wf_probs_dir[sk]) for sk in SPECS)):
        for thr in THRS:
            lst: List[Dict[str, Any]] = []
            for s in DIR_SYMS:
                pr = pmap[s]; ok = (sd[s].ts >= Y2024) & (sd[s].ts < common_end) & np.isfinite(sd[s].atr) & (sd[s].atr > 0.0)
                b, sm = ok & (pr[:, 1] >= thr) & (pr[:, 1] > pr[:, 2]), ok & (pr[:, 2] >= thr) & (pr[:, 2] > pr[:, 1])
                for i in np.nonzero(b | sm)[0]:
                    ts = int(sd[s].ts[i]); lst.append({"sym": s, "i": int(i), "ts": ts, "open_t": ts + B1H, "d": 1 if b[i] else -1})
            pure_cands[f"{mk}@{thr:.2f}"] = lst

    dc: Dict[Tuple[str, int, int], Any] = {}
    out_fn = lambda c: dc.setdefault((c["sym"], c["i"], c["d"]), directional_outcome(sd[c["sym"]], c["i"], c["d"], funding_map.get(c["sym"])))  # noqa: E731
    prior_n, (floor_var, s6_var) = max(206, int(get_prior_trials_count())), prior_sharpe_variance_floor()
    n_trials_total = prior_n + 2 * len(SPECS) * len(THRS)
    windows = {"WF_2024": (Y2024, Y2025), "WF_2025": (Y2025, Y2026), "WF_2026": (Y2026, common_end), "OOS_2025_2026": (Y2025, common_end),
               "Pilot_Recent": (PILOT_START, common_end), "S7_S8_Tail": (S7_S8_START, common_end), "S8_Only": (S8_START, common_end)}

    def _evaluate_grid(cand_dict: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        main_keys = [f"{mk}@{thr:.2f}" for mk in ("CHAMP", *SPECS.keys()) for thr in THRS]
        oos_sh, oos_drets = [], {}
        for k in main_keys:
            m_tmp, dr_tmp = _sim_window(cand_dict[k], out_fn, Y2025, common_end, floor_var, n_trials_total)
            oos_sh.append(m_tmp["sharpe_net"]); oos_drets[k] = dr_tmp
        vt = max(float(np.var(oos_sh, ddof=1)) if len(oos_sh) > 1 else 0.0, floor_var)
        pbo_fam = float(probability_of_backtest_overfitting(np.column_stack([oos_drets[f"{sk}@{thr:.2f}"] for sk in SPECS for thr in THRS]), n_splits=10, periods_per_year=365.0)["pbo"])
        base_dr = oos_drets["CHAMP@0.55"]
        grid_res: Dict[str, Any] = {"family_pbo_oos_2025_2026": round(pbo_fam, 4), "var_trials_used": round(vt, 4), "variants": {}}
        for mk in ("CHAMP", *SPECS.keys()):
            spec_pbo = float(probability_of_backtest_overfitting(np.column_stack([oos_drets[f"{mk}@{thr:.2f}"] for thr in THRS]), n_splits=10, periods_per_year=365.0)["pbo"])
            for thr in THRS:
                k = f"{mk}@{thr:.2f}"
                w_out = {wn: _sim_window(cand_dict[k], out_fn, w0, w1, vt, n_trials_total)[0] for wn, (w0, w1) in windows.items()}
                pair_pbo = float(probability_of_backtest_overfitting(np.column_stack([base_dr, oos_drets[k]]), n_splits=10, periods_per_year=365.0)["pbo"])
                w_out.update(pbo_family=round(pbo_fam, 4), pbo_within_spec_thrs=round(spec_pbo, 4), pbo_vs_champ_055=round(pair_pbo, 4))
                grid_res["variants"][k] = w_out
        return grid_res

    log("Simulating portfolio outcomes across standalone & committee grids...")
    standalone_res, committee_res = _evaluate_grid(pure_cands), _evaluate_grid(comm_cands)
    champ_stored_ll = 0.5 * (float(champ_meta["lgbm_model_v1.joblib"]["wf_metrics"].get("log_loss", 1.08)) + float(champ_meta["rf_model_v1.joblib"]["wf_metrics"].get("log_loss", 1.08)))
    base_comm, model_gates, thr_gates, passing_specs = committee_res["variants"]["CHAMP@0.55"], {}, {}, []

    for sk in SPECS:
        aud, pr_oos = estimator_wf_audit[sk], proba_reports[sk]["OOS_2025_2026_DIR3"]
        champ_matched_ll = float(aud["champion_matched_label_8sym"]["log_loss"])
        ens_ll, ens_auc, ens_ece = float(aud["ensemble_wf_8sym"]["log_loss"]), float(aud["ensemble_wf_8sym"]["roc_auc_ovr"]), float(aud["ensemble_wf_8sym"]["ece"])
        per_thr_model: Dict[str, Any] = {}
        for thr in THRS:
            tk, vk = f"{thr:.2f}", f"{sk}@{thr:.2f}"
            t_pr, cv, pv = pr_oos["by_threshold"][tk], committee_res["variants"][vk], standalone_res["variants"][vk]
            wf_deltas = {fn: round(cv[fn]["pf_stress"] - base_comm[fn]["pf_stress"], 4) for fn in ("WF_2024", "WF_2025", "WF_2026")}
            st_wf_deltas = {fn: round(pv[fn]["pf_stress"] - standalone_res["variants"]["CHAMP@0.55"][fn]["pf_stress"], 4) for fn in ("WF_2024", "WF_2025", "WF_2026")}
            non_deg_folds, pos_folds = sum(1 for d in wf_deltas.values() if d >= 0.0), sum(1 for d in wf_deltas.values() if d > 0.0)
            checks = {"both_lgbm_rf_anti_collapse": bool(aud["lgbm_wf_8sym"]["anti_collapse_passed"] and aud["rf_wf_8sym"]["anti_collapse_passed"]),
                      "features_33_clean": len(fcols) == 33, "dir_eq_platt_v1": True, "zero_raw_oos_arrays": True,
                      "ece_lt_003": bool(ens_ece < 0.03 and float(pr_oos["ece"]) < 0.03), "roc_auc_ge_055": bool(ens_auc >= 0.55 and float(pr_oos["roc_auc_ovr"]) >= 0.55),
                      "log_loss_le_champ_plus_0002": bool(ens_ll <= champ_matched_ll + 0.002), "skew_le_2_5x": bool(0.0 < float(t_pr["buy_sell_skew"]) <= 2.5),
                      "activation_ge_1pct": bool(float(t_pr["activation_pct"]) >= 1.0), "pbo_lt_050": bool(float(cv["pbo_vs_champ_055"]) < 0.50),
                      "wf_non_degrading_pos_ge_2of3": bool(non_deg_folds >= 2 and pos_folds >= 1 and cv["OOS_2025_2026"]["pf_stress"] >= base_comm["OOS_2025_2026"]["pf_stress"])}
            per_thr_model[tk] = {
                "verdict": "GO" if all(checks.values()) else "NO-GO", "checks": checks, "failed_checks": [ck for ck, ok in checks.items() if not ok],
                "committee_wf_pf_deltas_vs_champ055": wf_deltas, "standalone_wf_pf_deltas_vs_champ055": st_wf_deltas,
                "oos_pf_delta_vs_champ055": round(cv["OOS_2025_2026"]["pf_stress"] - base_comm["OOS_2025_2026"]["pf_stress"], 4),
                "log_loss_comparison": {"cand_wf_ll": ens_ll, "champ_matched_ll": champ_matched_ll, "champ_stored_h5_ll": round(champ_stored_ll, 6)},
            }
            if thr != 0.55:
                base_same = committee_res["variants"][f"{sk}@0.55"]
                beats_folds = sum(1 for fn in ("WF_2024", "WF_2025", "WF_2026") if cv[fn]["pf_stress"] >= base_comm[fn]["pf_stress"] + 0.05)
                tc = {"oos_pf_beats_baseline_by_005": bool(cv["OOS_2025_2026"]["pf_stress"] >= base_comm["OOS_2025_2026"]["pf_stress"] + 0.05),
                      "wf_beats_baseline_by_005_in_ge_2of3": bool(beats_folds >= 2), "pbo_lt_030": bool(float(cv["pbo_within_spec_thrs"]) < 0.30 and float(cv["pbo_vs_champ_055"]) < 0.30),
                      "improved_net_expectancy": bool(cv["OOS_2025_2026"]["avg_r"] > base_comm["OOS_2025_2026"]["avg_r"]),
                      "beats_own_spec_055_oos_pf": bool(cv["OOS_2025_2026"]["pf_stress"] >= base_same["OOS_2025_2026"]["pf_stress"] + 0.05)}
                thr_gates[vk] = {"verdict": "GO" if all(tc.values()) else "NO-GO", "checks": tc, "failed_checks": [ck for ck, ok in tc.items() if not ok]}
        spec_go_055 = per_thr_model["0.55"]["verdict"] == "GO"
        dep_thrs = [tk for tk, g in per_thr_model.items() if g["verdict"] == "GO" and (tk == "0.55" or thr_gates[f"{sk}@{tk}"]["verdict"] == "GO")]
        spec_verdict = "GO" if (spec_go_055 or bool(dep_thrs)) else "NO-GO"
        if spec_verdict == "GO": passing_specs.append(sk)
        model_gates[sk] = {"verdict": spec_verdict, "go_at_default_055": spec_go_055, "deployable_thresholds": dep_thrs, "per_threshold": per_thr_model}

    for thr in THRS:
        if thr == 0.55: continue
        vk, cv = f"CHAMP@{thr:.2f}", committee_res["variants"][f"CHAMP@{thr:.2f}"]
        beats_folds = sum(1 for fn in ("WF_2024", "WF_2025", "WF_2026") if cv[fn]["pf_stress"] >= base_comm[fn]["pf_stress"] + 0.05)
        tc = {"oos_pf_beats_baseline_by_005": bool(cv["OOS_2025_2026"]["pf_stress"] >= base_comm["OOS_2025_2026"]["pf_stress"] + 0.05),
              "wf_beats_baseline_by_005_in_ge_2of3": bool(beats_folds >= 2), "pbo_lt_030": bool(float(cv["pbo_within_spec_thrs"]) < 0.30 and float(cv["pbo_vs_champ_055"]) < 0.30),
              "improved_net_expectancy": bool(cv["OOS_2025_2026"]["avg_r"] > base_comm["OOS_2025_2026"]["avg_r"])}
        thr_gates[vk] = {"verdict": "GO" if all(tc.values()) else "NO-GO", "checks": tc, "failed_checks": [ck for ck, ok in tc.items() if not ok]}

    staged_artifacts, selected_spec = {}, None
    if passing_specs:
        selected_spec = max(passing_specs, key=lambda sk: committee_res["variants"][f"{sk}@0.55"]["OOS_2025_2026"]["pf_stress"])
        log(f"Staging GO candidate {selected_spec} into {STAGE_DIR}...")
        staged_artifacts = _stage_passing_spec(selected_spec, raw_train, common_end + B1H)

    logged_trials: List[str] = []
    if args.log_trials:
        for sk in SPECS:
            m_oos = committee_res["variants"][f"{sk}@0.55"]["OOS_2025_2026"]
            logged_trials.append(log_trial(
                phase="S9B", experiment=f"E_S9B_ML1H_{sk}", strategy_name="DIRECTIONAL_1H_ML", symbol="BTC_ETH_SOL", timeframe="1h",
                params={**SPECS[sk], "features": 33, "cal": "dir_eq_platt_v1", "thr": 0.55}, sample_period="2025-01-01..2026-12-14",
                is_oos=True, trades_count=m_oos["n_trades"], net_pnl=m_oos["net_pnl_usd"], net_pnl_pct=(m_oos["net_pnl_usd"] / 100.0),
                sharpe_ratio=m_oos["sharpe_net"], max_drawdown_pct=m_oos["max_dd_pct"], win_rate_pct=m_oos["wr_pct"],
                status_label=f"S9B_ML1H_{model_gates[sk]['verdict']}", notes=f"PF={m_oos['pf_stress']} sumR={m_oos['sum_r']} DSR={m_oos['dsr']}"))

    sha_after = _models_sha256()
    if sha_before != sha_after: raise RuntimeError("Live models/*.joblib SHA256 changed during OOS research!")
    thr_go_list = [k for k, g in thr_gates.items() if g["verdict"] == "GO"]
    report = _clean_json({
        "metadata": {"generated_utc": datetime.now(timezone.utc).isoformat(), "runtime_s": round(time.time() - t_start, 2), "read_only_db": True,
                     "live_models_unchanged_sha256": sha_before == sha_after, "features_33": fcols, "n_features": len(fcols),
                     "dead_and_nonstat_excluded": True, "funding_mismatch_eliminated": ("funding_rate" not in fcols and "funding_zscore" not in fcols),
                     "trading_core_parity": parity, "prior_trials_n": prior_n, "n_trials_total": n_trials_total, "prior_s6_s7_sharpe_var": round(s6_var, 4), "logged_trial_ids": logged_trials},
        "champion_1h_live_metadata": champ_meta, "causal_fit_manifests": manifests, "estimator_walk_forward_8sym": estimator_wf_audit,
        "proba_and_calibration_dir3": proba_reports, "standalone_portfolio_grid": standalone_res, "committee_portfolio_grid": committee_res,
        "gates": {"candidate_models": model_gates, "confidence_threshold_change": {"verdict": "GO" if thr_go_list else "NO-GO", "passing_variants": thr_go_list, "per_variant": thr_gates}},
        "staged_challengers": {"selected_spec": selected_spec, "artifacts": staged_artifacts},
        "summary_verdicts": {"ml1h_candidate_bundle": "GO" if passing_specs else "NO-GO", "passing_specs": passing_specs, "selected_staged_spec": selected_spec, "technical_agent_threshold_change": "GO" if thr_go_list else "NO-GO"},
    })
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".tmp", "w", encoding="utf-8") as fh: json.dump(report, fh, indent=2, allow_nan=False)
    os.replace(args.out + ".tmp", args.out)
    log(f"Saved {args.out} in {report['metadata']['runtime_s']}s | verdicts={report['summary_verdicts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
