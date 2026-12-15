#!/usr/bin/env python3
"""scripts/eval_s12_ml1h_lab.py - Wave S12 Stage 2 Zero-Lookahead ML 1h Laboratory."""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from typing import Any, Dict, List, Sequence, Tuple

for _k, _v in (("OMP_NUM_THREADS", "8"), ("OPENBLAS_NUM_THREADS", "2"), ("MKL_NUM_THREADS", "2"), ("MALLOC_ARENA_MAX", "2")):
    os.environ.setdefault(_k, _v)

import joblib  # noqa: E402
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore", category=UserWarning)

from agents.technical_agent import _disable_estimator_parallelism  # noqa: E402
from learning_tracker import DEFAULT_ML_1H_MAX_CANDLES, ML_1H_TRAINING_SYMBOLS, ModelEvolutionManager  # noqa: E402
from model_trainer import ModelTrainer, PurgedTimeSeriesSplit, check_multiclass_anti_collapse_gate  # noqa: E402
from scripts.majors_s6_sim import B1H, load_funding_map, ro_connect, sanitize_json  # noqa: E402
from scripts.s10b_directional_1h_autopsy import OOS_REF_MS, Y2024, Y2025, Y2026, compute_calendar_uniqueness_weights  # noqa: E402
from scripts.s12_ml1h_features import (  # noqa: E402
    CALIBRATOR_METHODS, OPT_NAN, TARGET_SPECS, OOFProbabilityCalibrator, S12CalibratedModel,
    _norm_proba, build_f1_mtf_cross_features, create_symmetric_cost_aware_labels,
    get_f1_feature_columns, select_threshold_oof, verify_zero_lookahead_f1,
)
from statistical_rigor import TRIAL_LOG_PATH, log_trial  # noqa: E402

CACHE_DB = os.path.join(ROOT, "datasets", "market_cache.db")
OUT_JSON = os.path.join(ROOT, "datasets", "reports", "s12_ml1h_lab_20261214.json")
CAND_DIR = os.path.join(ROOT, "models", "candidates", "s12_dir1h")
FAMILIES: Tuple[str, ...] = ("LightGBM", "RandomForest", "HistGradientBoosting", "LogisticRegression_L2")
TARGETS: Tuple[str, ...] = ("T0_CTRL", "T1_ASYM_12H", "T2_SWING_24H", "T3_NET_EDGE")
CUTOFFS: Dict[str, int] = {"pre2024": Y2024, "pre2025": Y2025, "pre2025_1120": OOS_REF_MS, "pre2026": Y2026}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _snapshot_protected() -> Dict[str, str]:
    return {".env": _sha256_file(os.path.join(ROOT, ".env")), **{f"models/{os.path.basename(p)}": _sha256_file(p) for p in sorted(glob.glob(os.path.join(ROOT, "models", "*.joblib")))}}


def _build_estimator(family: str, seed: int = 42) -> Any:
    if family == "LightGBM":
        return lgb.LGBMClassifier(n_estimators=180, learning_rate=0.035, max_depth=4, num_leaves=15, min_child_samples=100, reg_alpha=1.0, reg_lambda=5.0, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, n_jobs=8, random_state=seed, verbosity=-1)
    if family == "RandomForest":
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", RandomForestClassifier(n_estimators=60, max_depth=7, min_samples_leaf=100, max_features="sqrt", max_samples=0.4, n_jobs=12, random_state=seed))])
    if family == "HistGradientBoosting":
        return HistGradientBoostingClassifier(max_iter=80, learning_rate=0.06, max_leaf_nodes=15, max_depth=4, max_bins=128, min_samples_leaf=100, l2_regularization=5.0, random_state=seed)
    if family == "LogisticRegression_L2":
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", LogisticRegression(C=0.1, max_iter=500, random_state=seed))])
    raise ValueError(f"Unknown family: {family!r}")


def _prep_x(X_df: pd.DataFrame, family: str) -> pd.DataFrame:
    out = X_df.replace([np.inf, -np.inf], np.nan).copy()
    keep_nan = family in ("LightGBM", "HistGradientBoosting")
    fill_cols = [c for c in out.columns if not (keep_nan and c in OPT_NAN)]
    if fill_cols:
        out[fill_cols] = out[fill_cols].fillna(0.0)
    return out


def _balanced_sample_weights(y: np.ndarray, u_w: np.ndarray) -> np.ndarray:
    ya, w = np.asarray(y, dtype=int), np.asarray(u_w, dtype=np.float64).copy()
    classes, cnts = np.unique(ya, return_counts=True)
    if len(classes) > 0:
        n_tot, n_cls = float(len(ya)), float(len(classes))
        for c, cnt in zip(classes, cnts):
            if cnt > 0:
                w[ya == c] *= n_tot / (n_cls * float(cnt))
    m = float(np.mean(w))
    return (w / m) if m > 1e-12 else np.ones_like(w)


def _fit_est(est: Any, X: pd.DataFrame, y: np.ndarray, sw: np.ndarray) -> Any:
    if isinstance(est, Pipeline):
        est.fit(X, y, clf__sample_weight=sw)
    else:
        est.fit(X, y, sample_weight=sw)
    return est


def _eval_prob_metrics(y_true: np.ndarray, y_proba: np.ndarray) -> Dict[str, Any]:
    ya, yp_prob = np.asarray(y_true, dtype=int), _norm_proba(y_proba, 3)
    yp = np.argmax(yp_prob, axis=1)
    ll, auc, ece = ModelTrainer._compute_probabilistic_metrics(ya, yp_prob, np.array([0, 1, 2]))
    brier = float(np.mean(np.sum((yp_prob - np.eye(3, dtype=np.float64)[ya]) ** 2, axis=1)))
    f1m, acc = float(f1_score(ya, yp, average="macro", zero_division=0)), float(accuracy_score(ya, yp))
    cp = {f"class_{c}_precision": round(float(precision_score(ya == c, yp == c, zero_division=0)), 6) for c in (0, 1, 2)}
    shares = {f"class_{c}_share": 0.0 for c in (0, 1, 2)}
    for u, cnt in zip(*np.unique(yp, return_counts=True)):
        shares[f"class_{int(u)}_share"] = round(float(cnt / len(yp)), 6)
    m: Dict[str, Any] = {
        "samples_evaluated": int(len(ya)), "global_accuracy": round(acc, 6), "f1_macro": round(f1m, 6),
        "log_loss": round(float(ll), 6), "brier": round(brier, 6), "roc_auc_ovr": round(float(auc), 6),
        "ece": round(float(ece), 6), "class_precisions": cp, "predicted_class_shares": shares,
    }
    ac_ok, ac_why = check_multiclass_anti_collapse_gate(m)
    m["anti_collapse_passed"], m["anti_collapse_reason"] = bool(ac_ok), ac_why
    return m


def _compute_mda_folds(
    fold_models: Sequence[Tuple[Any, pd.DataFrame, np.ndarray]],
    fcols: Sequence[str],
    n_repeats: int = 2,
    seed: int = 42,
    max_rows_per_fold: int = 1500,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    deltas: Dict[str, List[float]] = {c: [] for c in fcols}
    for est, Xv, yv in fold_models:
        if len(Xv) == 0:
            continue
        if len(Xv) > max_rows_per_fold:
            idx = np.linspace(0, len(Xv) - 1, max_rows_per_fold, dtype=int)
            Xs, ys = Xv.iloc[idx].reset_index(drop=True), yv[idx]
        else:
            Xs, ys = Xv.reset_index(drop=True), yv
        base_ll = float(log_loss(ys, _norm_proba(est.predict_proba(Xs), 3), labels=[0, 1, 2]))
        for col in fcols:
            Xp = Xs.copy()
            orig = Xp[col].to_numpy(copy=True)
            for _ in range(n_repeats):
                Xp[col] = orig[rng.permutation(len(orig))]
                p_ll = float(log_loss(ys, _norm_proba(est.predict_proba(Xp), 3), labels=[0, 1, 2]))
                deltas[col].append(p_ll - base_ll)
            Xp[col] = orig
    ranked = sorted(
        [{"feature": c, "mean_delta_ll": round(float(np.mean(v)), 6), "std_delta_ll": round(float(np.std(v)), 6)} for c, v in deltas.items() if v],
        key=lambda r: r["mean_delta_ll"], reverse=True,
    )
    kept = [r["feature"] for r in ranked if r["mean_delta_ll"] > 0.0]
    return (kept if len(kept) >= 12 else [r["feature"] for r in ranked[:12]]), ranked


def _build_cutoff_panel(
    raw_train: Dict[str, pd.DataFrame], funding_map: Dict[str, Tuple[np.ndarray, np.ndarray]], cutoff_ms: int,
) -> Tuple[Dict[str, pd.DataFrame], List[str]]:
    btc_cut = raw_train["BTCUSDT"][raw_train["BTCUSDT"]["timestamp"] < int(cutoff_ms)].reset_index(drop=True)
    per_sym, fcols_ref = {}, []
    for sym, raw in raw_train.items():
        sub = raw[raw["timestamp"] < int(cutoff_ms)].reset_index(drop=True)
        if len(sub) < 1000:
            continue
        dff = build_f1_mtf_cross_features(sub, btc_cut, funding_map.get(sym))
        if not fcols_ref:
            fcols_ref = get_f1_feature_columns(dff)
        dff = dff.iloc[720:].reset_index(drop=True)
        if len(dff) >= 300:
            per_sym[sym] = dff
    return per_sym, fcols_ref


def _prepare_target_xy(
    per_sym: Dict[str, pd.DataFrame], fcols: Sequence[str], target_key: str,
    funding_map: Dict[str, Tuple[np.ndarray, np.ndarray]], cutoff_ms: int,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    horizon = int(TARGET_SPECS[target_key]["horizon"])
    max_entry = int(cutoff_ms) - horizon * B1H
    xp, yp, tp, op, sp, flp, fsp = [], [], [], [], [], [], []
    for sym, dff in per_sym.items():
        lbl = create_symmetric_cost_aware_labels(dff, target_key, funding_map.get(sym))
        yv, ts_s = lbl["labels"].to_numpy(dtype=np.float64), dff["timestamp"].to_numpy(dtype=np.int64)
        keep = (ts_s < max_entry) & np.isfinite(yv)
        if not np.any(keep):
            continue
        xp.append(dff.loc[keep, list(fcols)].reset_index(drop=True))
        yp.append(yv[keep].astype(int)); tp.append(ts_s[keep]); op.append(lbl["exit_offsets_bars"][keep])
        sp.append(np.full(int(keep.sum()), sym, dtype=object))
        flp.append(lbl["fwd_net_long"][keep]); fsp.append(lbl["fwd_net_short"][keep])
    X = pd.concat(xp, ignore_index=True)
    y, ts, offs, syms = np.concatenate(yp), np.concatenate(tp), np.concatenate(op), np.concatenate(sp)
    fl, fs = np.concatenate(flp), np.concatenate(fsp)
    ord_i = np.argsort(ts, kind="mergesort")
    X, y, ts, offs, syms, fl, fs = X.iloc[ord_i].reset_index(drop=True), y[ord_i], ts[ord_i], offs[ord_i], syms[ord_i], fl[ord_i], fs[ord_i]
    max_train_ts = int(ts[-1])
    assert max_train_ts + horizon * B1H < int(cutoff_ms), f"Embargo violated: {max_train_ts} vs {cutoff_ms}"
    return X, y, ts, compute_calendar_uniqueness_weights(ts, offs, group_ids=syms, bar_ms=B1H), fl, fs, max_train_ts


def _split_tr_val_causal(tr_i: np.ndarray, ts: np.ndarray, y: np.ndarray, emb_ms: float) -> Tuple[np.ndarray, np.ndarray]:
    min_n = 120 if len(tr_i) >= 300 else max(15, int(len(tr_i) * 0.20))
    for ratio in (0.72, 0.65, 0.60, 0.55):
        sp_pos = max(int(len(tr_i) * ratio), 1)
        tr_sub = tr_i[:sp_pos]
        val_sub = tr_i[ts[tr_i] >= int(ts[tr_sub[-1]]) + int(emb_ms)]
        if len(tr_sub) >= min_n and len(val_sub) >= min_n and len(np.unique(y[tr_sub])) >= 3 and len(np.unique(y[val_sub])) >= 2:
            assert int(ts[val_sub].min()) - int(ts[tr_sub].max()) >= int(emb_ms), "Inner sub-split embargo violated"
            return tr_sub, val_sub
    sp_pos = max(int(len(tr_i) * 0.65), 1)
    tr_sub = tr_i[:sp_pos]
    val_sub = tr_i[ts[tr_i] >= int(ts[tr_sub[-1]]) + int(emb_ms)]
    assert len(val_sub) > 0 and int(ts[val_sub].min()) - int(ts[tr_sub].max()) >= int(emb_ms), "Empty or non-purged val_sub"
    return tr_sub, val_sub


def _run_cv_and_mda(
    X: pd.DataFrame, y: np.ndarray, ts: np.ndarray, u_w: np.ndarray, fl: np.ndarray, fs: np.ndarray,
    fcols: Sequence[str], family: str, horizon: int, return_oof_arrays: bool = False,
) -> Dict[str, Any]:
    splitter = PurgedTimeSeriesSplit(n_splits=3, horizon_embargo=horizon, min_train_ratio=0.40)
    emb_ms = splitter.resolve_embargo_ms(ts, embargo_ms=float(horizon) * float(B1H))
    splits = splitter.split(X, timestamps=ts, embargo_ms=emb_ms)
    if not splits:
        raise RuntimeError(f"Empty purged splits for {family}")

    Xp_full = _prep_x(X[list(fcols)], family)
    cal_oof_by_cm: Dict[str, List[np.ndarray]] = {cm: [] for cm in CALIBRATOR_METHODS}
    oof_y_l, oof_ts_l, oof_fl_l, oof_fs_l, oof_fid_l = [], [], [], [], []
    last_pruned, last_ranked, max_mda_ts = list(fcols), [], int(ts[0])

    for fid, (tr_i, te_i) in enumerate(splits):
        assert int(ts[te_i].min()) - int(ts[tr_i].max()) >= int(emb_ms), "Inner CV embargo violated"
        tr_sub, val_sub = _split_tr_val_causal(tr_i, ts, y, emb_ms)
        sw_sub = _balanced_sample_weights(y[tr_sub], u_w[tr_sub])
        est_full = _fit_est(_build_estimator(family, seed=42 + fid), Xp_full.iloc[tr_sub], y[tr_sub], sw_sub)
        fold_pruned, fold_ranked = _compute_mda_folds(
            [(est_full, Xp_full.iloc[val_sub], y[val_sub])], fcols, n_repeats=2, seed=42 + fid, max_rows_per_fold=1500,
        )
        Xp_f = _prep_x(X[fold_pruned], family)
        est_p = _fit_est(_build_estimator(family, seed=42 + fid), Xp_f.iloc[tr_sub], y[tr_sub], sw_sub)
        raw_val = _norm_proba(est_p.predict_proba(Xp_f.iloc[val_sub]), 3)
        raw_te = _norm_proba(est_p.predict_proba(Xp_f.iloc[te_i]), 3)
        for cm in CALIBRATOR_METHODS:
            cal_oof_by_cm[cm].append(OOFProbabilityCalibrator(cm).fit(raw_val, y[val_sub]).transform(raw_te))
        oof_y_l.append(y[te_i]); oof_ts_l.append(ts[te_i]); oof_fl_l.append(fl[te_i]); oof_fs_l.append(fs[te_i])
        oof_fid_l.append(np.full(len(te_i), fid, dtype=int))
        last_pruned, last_ranked, max_mda_ts = fold_pruned, fold_ranked, int(ts[val_sub].max())

    y_oof, ts_oof = np.concatenate(oof_y_l), np.concatenate(oof_ts_l)
    fl_oof, fs_oof, fids = np.concatenate(oof_fl_l), np.concatenate(oof_fs_l), np.concatenate(oof_fid_l)
    cal_oof_cat = {cm: np.vstack(cal_oof_by_cm[cm]) for cm in CALIBRATOR_METHODS}
    cal_results = {
        cm: {"metrics": _eval_prob_metrics(y_oof, cal_oof_cat[cm]), "threshold_selection": select_threshold_oof(cal_oof_cat[cm], fl_oof, fs_oof, timestamps=ts_oof)}
        for cm in CALIBRATOR_METHODS
    }
    passing = [
        cm for cm in CALIBRATOR_METHODS
        if cal_results[cm]["metrics"]["anti_collapse_passed"] and float(cal_results[cm]["metrics"]["log_loss"]) < 1.095
        and int(cal_results[cm]["threshold_selection"]["selected"]["n_trades"]) > 0
    ]
    if not passing:
        passing = [cm for cm in CALIBRATOR_METHODS if float(cal_results[cm]["metrics"]["log_loss"]) < 1.095 and int(cal_results[cm]["threshold_selection"]["selected"]["n_trades"]) > 0]
    best_cal = min(passing or list(CALIBRATOR_METHODS), key=lambda c: (cal_results[c]["metrics"]["log_loss"], cal_results[c]["metrics"]["ece"]))
    out: Dict[str, Any] = {
        "n_train_rows": int(len(X)), "n_oof_rows": int(len(y_oof)), "max_mda_ts": int(max_mda_ts),
        "pruned_features": last_pruned, "n_pruned_features": len(last_pruned),
        "mda_top10": last_ranked[:10], "calibrators": cal_results, "best_calibrator": best_cal,
    }
    if return_oof_arrays:
        out.update(oof_cal_by_method=cal_oof_cat, oof_fids=fids, oof_splits=splits)
    return out


def _fit_and_persist_candidate(
    cand_id: str, target_key: str, family: str, cal_method: str, pruned_cols: Sequence[str],
    all_fcols: Sequence[str], X: pd.DataFrame, y: np.ndarray, ts: np.ndarray, u_w: np.ndarray,
    cut_name: str, cutoff_ms: int, max_train_ts: int, oof_info: Dict[str, Any],
) -> Dict[str, Any]:
    horizon = int(TARGET_SPECS[target_key]["horizon"])
    emb_ms = float(horizon) * float(B1H)
    Xp = _prep_x(X[list(pruned_cols)], family)
    max_mda_ts = int(oof_info["max_mda_ts"])
    fit_idx_end = max(int(len(Xp) * 0.80) - 1, min(len(Xp) - 1, 100))
    fit_end_ts = max(int(ts[fit_idx_end]), max_mda_ts)
    fit_mask = ts <= fit_end_ts
    cal_mask = ts >= int(ts[fit_mask].max()) + int(emb_ms)
    if int(cal_mask.sum()) < 200 or len(np.unique(y[fit_mask])) < 3:
        fit_mask = ts <= max_mda_ts
        cal_mask = ts >= int(ts[fit_mask].max()) + int(emb_ms)
    assert max_mda_ts <= int(ts[fit_mask].max()), "fit_mask must cover max_mda_ts"
    assert int(ts[cal_mask].min()) - int(ts[fit_mask].max()) >= int(emb_ms), "Final calibration embargo violated"

    base_est = _fit_est(_build_estimator(family, seed=42), Xp.iloc[fit_mask], y[fit_mask], _balanced_sample_weights(y[fit_mask], u_w[fit_mask]))
    wrapped = _disable_estimator_parallelism(S12CalibratedModel(base_est, calibrator=cal_method).fit(Xp.iloc[cal_mask], y[cal_mask]))

    os.makedirs(CAND_DIR, exist_ok=True)
    stem = f"{cand_id}_{cut_name}"
    joblib_path, manifest_path = os.path.join(CAND_DIR, f"{stem}.joblib"), os.path.join(CAND_DIR, f"{stem}_manifest.json")
    best_cal_res = oof_info["calibrators"][cal_method]
    oof_metrics = sanitize_json({**best_cal_res["metrics"], "oof_threshold": best_cal_res["threshold_selection"]["selected"]})
    payload = {
        "model": wrapped, "model_type": family, "target": target_key, "schema": "F1_MTF_CROSS",
        "features": list(all_fcols), "pruned_features": list(pruned_cols), "feature_names": list(pruned_cols),
        "calibrator": cal_method, "calibration_schema": cal_method, "horizon": horizon,
        "target_spec": TARGET_SPECS[target_key], "oof_selected_threshold": best_cal_res["threshold_selection"]["selected"],
        "cutoff_name": cut_name, "cutoff_ts_ms": int(cutoff_ms), "max_train_ts": int(max_train_ts),
        "max_mda_ts": max_mda_ts, "oof_metrics": oof_metrics, "created_at": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(payload, joblib_path + ".tmp", compress=3)
    os.replace(joblib_path + ".tmp", joblib_path)
    manifest = sanitize_json({
        "candidate_id": cand_id, "cutoff_name": cut_name, "target": target_key, "family": family,
        "schema": "F1_MTF_CROSS", "features": list(all_fcols), "pruned_features": list(pruned_cols),
        "calibrator": cal_method, "oof_selected_threshold": best_cal_res["threshold_selection"]["selected"],
        "cutoff_ts_ms": int(cutoff_ms), "max_train_ts": int(max_train_ts), "max_mda_ts": max_mda_ts,
        "max_label_end_ts": int(max_train_ts + horizon * B1H),
        "zero_lookahead_asserted": bool(max_train_ts + horizon * B1H < int(cutoff_ms)),
        "joblib_path": os.path.relpath(joblib_path, ROOT), "sha256": _sha256_file(joblib_path), "oof_metrics": oof_metrics,
    })
    with open(manifest_path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, allow_nan=False)
    os.replace(manifest_path + ".tmp", manifest_path)
    return manifest


def _select_winning_candidates(matrix_ref: Dict[str, Any]) -> List[Tuple[str, str, str, str]]:
    """Select up to 4 candidates strictly passing the Stage 2 persistence gate."""
    scored: List[Tuple[Tuple[float, float], str, str, str]] = []
    for tk in TARGETS:
        for fam in FAMILIES:
            entry = matrix_ref[tk][fam]
            cm = entry["best_calibrator"]
            met, sel = entry["calibrators"][cm]["metrics"], entry["calibrators"][cm]["threshold_selection"]["selected"]
            ok_gate = (
                bool(met["anti_collapse_passed"]) and float(met["ece"]) < 0.03
                and float(met["roc_auc_ovr"]) >= 0.55 and 0.0 < float(sel["skew"]) <= 2.5
                and int(sel["n_long"]) > 0 and int(sel["n_short"]) > 0
            )
            if not ok_gate:
                continue
            scored.append(((float(sel["sharpe_oof"]), -float(met["log_loss"])), tk, fam, cm))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [(f"s12_{tk.lower()}_{fam.lower()}", tk, fam, cm) for _, tk, fam, cm in scored[:4]]


def main() -> int:
    try:
        os.nice(10)
    except OSError as exc:
        _log(f"os.nice unavailable: {exc}")
    ap = argparse.ArgumentParser(description="Wave S12 Stage 2 ML 1h Zero-Lookahead Laboratory")
    ap.add_argument("--out", default=OUT_JSON)
    ap.add_argument("--log-trials", action="store_true")
    args = ap.parse_args()
    t0, sha_before = time.time(), _snapshot_protected()

    con = ro_connect(CACHE_DB)
    try:
        funding_map = load_funding_map(con, ML_1H_TRAINING_SYMBOLS)
        raw_train = {s: ModelEvolutionManager._load_symbol_candles_from_conn(con, s, "1h", DEFAULT_ML_1H_MAX_CANDLES) for s in ML_1H_TRAINING_SYMBOLS}
    finally:
        con.close()

    zl_btc = verify_zero_lookahead_f1(raw_train["BTCUSDT"].tail(2000).reset_index(drop=True), raw_train["BTCUSDT"].tail(2000).reset_index(drop=True), funding_map.get("BTCUSDT"))
    zl_eth = verify_zero_lookahead_f1(raw_train["ETHUSDT"].tail(2000).reset_index(drop=True), raw_train["BTCUSDT"].tail(2000).reset_index(drop=True), funding_map.get("ETHUSDT"))
    if zl_btc != 0.0 or zl_eth != 0.0:
        raise RuntimeError(f"Zero-lookahead invariant failed: btc={zl_btc}, eth={zl_eth}")
    _log(f"Zero-lookahead F1_MTF_CROSS verified (BTC={zl_btc}, ETH={zl_eth}). Building 4 cutoff panels...")

    panels, fcols = {}, []
    for cn, cms in CUTOFFS.items():
        panels[cn], fc = _build_cutoff_panel(raw_train, funding_map, cms)
        if not fcols:
            fcols = fc

    lab_results: Dict[str, Dict[str, Dict[str, Any]]] = {cn: {tk: {} for tk in TARGETS} for cn in CUTOFFS}
    total_jobs, done = len(CUTOFFS) * len(TARGETS) * len(FAMILIES), 0
    for cn, cms in CUTOFFS.items():
        for tk in TARGETS:
            X, y, ts, u_w, fl, fs, max_tr_ts = _prepare_target_xy(panels[cn], fcols, tk, funding_map, cms)
            h = int(TARGET_SPECS[tk]["horizon"])
            for fam in FAMILIES:
                done += 1
                tf = time.time()
                res = _run_cv_and_mda(X, y, ts, u_w, fl, fs, fcols, fam, h)
                res["max_train_ts"], res["cutoff_ts_ms"] = int(max_tr_ts), int(cms)
                lab_results[cn][tk][fam] = res
                cm = res["best_calibrator"]
                met, sel = res["calibrators"][cm]["metrics"], res["calibrators"][cm]["threshold_selection"]["selected"]
                _log(f"[{done}/{total_jobs}] {cn}/{tk}/{fam} ({time.time() - tf:.1f}s) cal={cm} LL={met['log_loss']:.4f} AUC={met['roc_auc_ovr']:.4f} ECE={met['ece']:.4f} ac={met['anti_collapse_passed']} oof_sh={sel['sharpe_oof']:.2f} n={sel['n_trades']}")

    ref_cut = "pre2025_1120"
    winners = _select_winning_candidates(lab_results[ref_cut])
    os.makedirs(CAND_DIR, exist_ok=True)
    for stale in glob.glob(os.path.join(CAND_DIR, "*")):
        if stale.endswith(".joblib") or stale.endswith("_manifest.json") or os.path.basename(stale) == "index.json":
            os.remove(stale)

    _log(f"Persisting {len(winners)} passing candidate specs across 4 cutoffs into {CAND_DIR}...")
    persisted: Dict[str, Dict[str, Any]] = {}
    for cid, tk, fam, _cm in winners:
        persisted[cid] = {}
        for cn, cms in CUTOFFS.items():
            X, y, ts, u_w, _fl, _fs, max_tr_ts = _prepare_target_xy(panels[cn], fcols, tk, funding_map, cms)
            info = lab_results[cn][tk][fam]
            persisted[cid][cn] = _fit_and_persist_candidate(
                cid, tk, fam, info["best_calibrator"], info["pruned_features"], fcols, X, y, ts, u_w, cn, cms, max_tr_ts, info,
            )

    idx_path = os.path.join(CAND_DIR, "index.json")
    with open(idx_path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(sanitize_json({"schema": "F1_MTF_CROSS", "winners": persisted}), fh, indent=2, allow_nan=False)
    os.replace(idx_path + ".tmp", idx_path)

    logged_ids: List[str] = []
    if args.log_trials:
        tl_df = pd.read_csv(TRIAL_LOG_PATH) if os.path.exists(TRIAL_LOG_PATH) else pd.DataFrame()
        existing = set(tl_df["experiment"].astype(str).tolist()) if not tl_df.empty and "experiment" in tl_df.columns else set()
        for tk in TARGETS:
            for fam in FAMILIES:
                exp_name = f"E_S12_R2_ML1H_{tk}_{fam}"
                if exp_name in existing:
                    continue
                info = lab_results[ref_cut][tk][fam]
                cm = info["best_calibrator"]
                met, sel = info["calibrators"][cm]["metrics"], info["calibrators"][cm]["threshold_selection"]["selected"]
                verdict = "S12_LAB_CANDIDATE" if any(w[1] == tk and w[2] == fam for w in winners) else "S12_LAB_EVAL"
                logged_ids.append(log_trial(
                    phase="S12", experiment=exp_name, strategy_name="DIRECTIONAL_1H_ML", symbol="ML_8_MAJORS",
                    timeframe="1h", params={"target": tk, "family": fam, "cal": cm, "n_feat": info["n_pruned_features"], "thr": sel["thr"], "margin": sel["margin"]},
                    sample_period="2020-11-15..2025-11-20", is_oos=True, trades_count=int(sel["n_trades"]),
                    net_pnl=round(float(sel["expectancy_net"]) * int(sel["n_trades"]) * 1000.0, 2),
                    net_pnl_pct=round(float(sel["expectancy_net"]) * 100.0, 4),
                    sharpe_ratio=float(sel["sharpe_oof"]), max_drawdown_pct=0.0, win_rate_pct=float(sel["wr_pct"]),
                    status_label=verdict, notes=f"LL={met['log_loss']} AUC={met['roc_auc_ovr']} ECE={met['ece']} ac={met['anti_collapse_passed']} PF={sel['pf']}",
                ))

    sha_after = _snapshot_protected()
    if sha_before != sha_after:
        raise RuntimeError("Protected .env or models/*.joblib SHA-256 changed!")
    summary_table = [
        {"target": tk, "family": fam, "best_cal": (bc := lab_results[ref_cut][tk][fam]["best_calibrator"]), "n_pruned": lab_results[ref_cut][tk][fam]["n_pruned_features"], **lab_results[ref_cut][tk][fam]["calibrators"][bc]["metrics"], "oof_threshold": lab_results[ref_cut][tk][fam]["calibrators"][bc]["threshold_selection"]["selected"]}
        for tk in TARGETS for fam in FAMILIES
    ]
    report = sanitize_json({
        "metadata": {
            "generated_utc": datetime.now(timezone.utc).isoformat(), "runtime_s": round(time.time() - t0, 2),
            "read_only_db": True, "live_models_unchanged_sha256": sha_before == sha_after, "sha256_snapshot": sha_after,
            "schema": "F1_MTF_CROSS", "n_features_raw": len(fcols), "features_raw": fcols,
            "zero_lookahead_diff": {"BTCUSDT": zl_btc, "ETHUSDT": zl_eth},
            "cutoffs": CUTOFFS, "logged_trial_ids": logged_ids,
        },
        "ref_cutoff": ref_cut, "comparison_summary_ref": summary_table,
        "results_by_cutoff": lab_results, "persisted_candidates": persisted, "index_path": os.path.relpath(idx_path, ROOT),
    })
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, allow_nan=False)
    os.replace(args.out + ".tmp", args.out)
    _log(f"Saved {args.out} in {report['metadata']['runtime_s']}s | winners={[w[0] for w in winners]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
