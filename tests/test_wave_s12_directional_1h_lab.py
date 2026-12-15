"""Independent test suite for Wave S12 Directional 1h Lab, E2E Gate & Isolation."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
import pytest

from model_trainer import PurgedTimeSeriesSplit
from scripts.eval_s12_directional_1h_e2e import _simulate_ladder_cost, evaluate_s12_go_gate
from scripts.eval_s12_ml1h_lab import OPT_NAN, _prep_x, _run_cv_and_mda, _select_winning_candidates
from scripts.s10b_directional_1h_autopsy import B1H, compute_calendar_uniqueness_weights, simulate_ladder_with_anatomy
from scripts.s12_ml1h_features import (
    CALIBRATOR_METHODS, F1_EXTRA_COLS, TARGET_SPECS, OOFProbabilityCalibrator, S12CalibratedModel,
    build_f1_mtf_cross_features, create_symmetric_cost_aware_labels, get_f1_feature_columns,
    select_threshold_oof, verify_zero_lookahead_f1,
)

ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = ROOT / "models" / "candidates" / "s12_dir1h" / "index.json"
SCORECARD_REPORT = ROOT / "datasets" / "reports" / "s12_agent_scorecard_20261214.json"
ML_LAB_REPORT = ROOT / "datasets" / "reports" / "s12_ml1h_lab_20261214.json"
OOS_E2E_REPORT = ROOT / "datasets" / "reports" / "s12_directional_1h_oos_20261214.json"
TRIAL_LOG_CSV = ROOT / "datasets" / "reports" / "trial_log.csv"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _strict_json_load(path: Path) -> Any:
    def _reject_const(val: str) -> Any:
        raise ValueError(f"Non-finite JSON constant {val!r} in {path}")

    data = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_const)
    stack = [data]
    while stack:
        obj = stack.pop()
        if isinstance(obj, float):
            assert math.isfinite(obj), f"Non-finite float {obj!r} in {path}"
        elif isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, list):
            stack.extend(obj)
    return data


def _make_synthetic_ohlcv(n: int = 1280, seed: int = 42, base_price: float = 100.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = 1_704_067_200_000 + np.arange(n, dtype=np.int64) * B1H
    closes = base_price * np.exp(np.cumsum(rng.normal(0.0001, 0.006, size=n)))
    opens = np.concatenate(([base_price], closes[:-1]))
    highs = np.maximum(opens, closes) + np.abs(rng.normal(0.0, 0.003, size=n)) * closes
    lows = np.maximum(1e-6, np.minimum(opens, closes) - np.abs(rng.normal(0.0, 0.003, size=n)) * closes)
    vols = rng.lognormal(mean=8.0, sigma=0.6, size=n)
    return pd.DataFrame({"timestamp": ts, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols})


def _make_synthetic_funding(ts_1h: np.ndarray, seed: int = 7) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    fts = ts_1h[::8].astype(np.int64)
    return fts, rng.normal(0.0001, 0.00025, size=len(fts)).astype(np.float64)


def _canonical_go_inputs() -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    cand = {
        "OOS_REF": {
            "profit_factor": 1.32, "expectancy_net_pct": 0.24, "net_pnl_usd": 1450.0,
            "sharpe_net": 0.92, "max_dd_pct": 11.4, "trades_count": 124,
            "trade_skew": 1.35, "n_long": 71, "n_short": 53, "dsr": 0.94,
        },
        "OOS_2025_2026": {"trades_count": 230},
        "WF_2024": {"net_pnl_usd": 620.0, "profit_factor": 1.21, "max_dd_pct": 10.5},
        "WF_2025": {"net_pnl_usd": 840.0, "profit_factor": 1.28, "max_dd_pct": 12.0},
        "WF_2026": {"net_pnl_usd": 490.0, "profit_factor": 1.18, "max_dd_pct": 13.5},
        "OOS_REF_STRESS_24BPS": {"profit_factor": 1.16},
        "pbo_family": 0.28, "pbo_vs_d0": 0.14, "dsr": 0.94,
    }
    p0 = {"net_pnl_usd": 1800.0, "profit_factor": 1.25, "sharpe_net": 1.00}
    p4 = {"net_pnl_usd": 2950.0, "profit_factor": 1.36, "sharpe_net": 1.32}
    return cand, p4, p0


def test_f1_future_perturbation_zero_lookahead_and_model_predict_proba() -> None:
    sym_df = _make_synthetic_ohlcv(n=1280, seed=101, base_price=150.0)
    btc_df = _make_synthetic_ohlcv(n=1280, seed=202, base_price=42000.0)
    funding = _make_synthetic_funding(sym_df["timestamp"].to_numpy(np.int64), seed=303)
    probe_idx = 840
    cutoff_ts = int(sym_df["timestamp"].iloc[probe_idx])

    sym_p, btc_p = sym_df.copy(), btc_df.copy()
    for frame, mult, shift in ((sym_p, 1.75, 41.0), (btc_p, 0.55, 850.0)):
        future = frame["timestamp"].to_numpy(np.int64) > cutoff_ts
        for col in ("open", "high", "low", "close", "volume"):
            frame.loc[future, col] = frame.loc[future, col].astype(float) * mult + shift
    fts_p, fvals_p = funding[0].copy(), funding[1].copy()
    fvals_p[fts_p > cutoff_ts] = fvals_p[fts_p > cutoff_ts] * -4.0 + 0.008
    funding_p = (fts_p, fvals_p)

    base_f1 = build_f1_mtf_cross_features(sym_df, btc_df, funding)
    pert_f1 = build_f1_mtf_cross_features(sym_p, btc_p, funding_p)
    fcols = get_f1_feature_columns(base_f1)
    assert len(fcols) == 54 and len(F1_EXTRA_COLS) == 21 and fcols[-21:] == list(F1_EXTRA_COLS)

    le_mask = base_f1["timestamp"].to_numpy(np.int64) <= cutoff_ts
    changed_future_cols = 0
    for c in fcols:
        a, b = base_f1.loc[le_mask, c].to_numpy(np.float64), pert_f1.loc[le_mask, c].to_numpy(np.float64)
        na_a, na_b = np.isnan(a), np.isnan(b)
        assert np.array_equal(na_a, na_b), f"NaN mask shifted at <= t on {c}"
        if np.any(~na_a):
            assert float(np.max(np.abs(a[~na_a] - b[~na_a]))) == 0.0, f"Lookahead on {c}"
        af, bf = base_f1.loc[~le_mask, c].to_numpy(np.float64), pert_f1.loc[~le_mask, c].to_numpy(np.float64)
        ok = (~np.isnan(af)) & (~np.isnan(bf))
        if np.any(ok) and float(np.max(np.abs(af[ok] - bf[ok]))) > 1e-9:
            changed_future_cols += 1
    assert changed_future_cols >= 35
    assert verify_zero_lookahead_f1(sym_df, btc_df, funding, probe_idx=probe_idx) == 0.0

    x_probe = base_f1[fcols].iloc[:30].copy()
    opt_col = next(c for c in OPT_NAN if c in x_probe.columns)
    x_probe.iloc[0, x_probe.columns.get_loc(opt_col)] = np.nan
    assert pd.isna(_prep_x(x_probe, "HistGradientBoosting")[opt_col].iloc[0])
    assert _prep_x(x_probe, "RandomForest")[opt_col].iloc[0] == 0.0

    idx_data = _strict_json_load(INDEX_PATH)
    for cand_id, family in (
        ("s12_t3_net_edge_randomforest", "RandomForest"),
        ("s12_t3_net_edge_histgradientboosting", "HistGradientBoosting"),
    ):
        man = idx_data["winners"][cand_id]["pre2025_1120"]
        bundle = joblib.load(ROOT / man["joblib_path"])
        model, feats = bundle["model"], list(bundle["pruned_features"])
        assert isinstance(model, S12CalibratedModel)
        p_base = model.predict_proba(_prep_x(base_f1.loc[le_mask, feats], family))
        p_pert = model.predict_proba(_prep_x(pert_f1.loc[le_mask, feats], family))
        assert p_base.shape == (int(le_mask.sum()), 3) and np.all(np.isfinite(p_base))
        np.testing.assert_allclose(p_base.sum(axis=1), 1.0, atol=1e-6)
        assert float(np.max(np.abs(p_base - p_pert))) == 0.0, f"predict_proba leaked for {cand_id}"


@pytest.mark.parametrize("target_name", ["T1_ASYM_12H", "T2_SWING_24H"])
def test_barrier_targets_symmetric_under_mirrored_paths(target_name: str) -> None:
    spec = TARGET_SPECS[target_name]
    h, tp_m = int(spec["horizon"]), float(spec["tp"])
    p0, atr, n = 100.0, 2.0, h + 10
    ts = 1_704_067_200_000 + np.arange(n, dtype=np.int64) * B1H

    closes_up = np.full(n, p0, dtype=np.float64)
    highs_up, lows_up = np.full(n, p0 + 0.2 * atr), np.full(n, p0 - 0.2 * atr)
    for k in range(1, 5):
        closes_up[k] = p0 + (tp_m * k / 4.0) * atr
        highs_up[k], lows_up[k] = closes_up[k] + 0.1 * atr, closes_up[k] - 0.1 * atr
    closes_up[5:], highs_up[5:], lows_up[5:] = closes_up[4], closes_up[4] + 0.1 * atr, closes_up[4] - 0.1 * atr

    df_up = pd.DataFrame({"timestamp": ts, "close": closes_up, "high": highs_up, "low": lows_up, "atr_14": np.full(n, atr)})
    df_dn = pd.DataFrame({"timestamp": ts, "close": 2.0 * p0 - closes_up, "high": 2.0 * p0 - lows_up, "low": 2.0 * p0 - highs_up, "atr_14": np.full(n, atr)})
    out_up = create_symmetric_cost_aware_labels(df_up, target_name)
    out_dn = create_symmetric_cost_aware_labels(df_dn, target_name)
    assert out_up["labels"].iloc[0] == 1.0 and out_dn["labels"].iloc[0] == 2.0
    assert int(out_up["exit_offsets_bars"][0]) == int(out_dn["exit_offsets_bars"][0]) == 4
    assert np.isnan(out_up["labels"].iloc[-h:]).all()

    rng = np.random.default_rng(77)
    m = 300
    ts_m = 1_704_067_200_000 + np.arange(m, dtype=np.int64) * B1H
    c_a = 100.0 + np.cumsum(rng.normal(0.0, 0.7, size=m))
    w_hi, w_lo = np.abs(rng.normal(0.0, 0.35, size=m)), np.abs(rng.normal(0.0, 0.35, size=m))
    df_a = pd.DataFrame({"timestamp": ts_m, "close": c_a, "high": c_a + w_hi, "low": c_a - w_lo, "atr_14": np.full(m, 1.5)})
    c_b = 200.0 - c_a
    df_b = pd.DataFrame({"timestamp": ts_m, "close": c_b, "high": c_b + w_lo, "low": c_b - w_hi, "atr_14": np.full(m, 1.5)})
    ya = create_symmetric_cost_aware_labels(df_a, target_name)["labels"].dropna().to_numpy()
    yb = create_symmetric_cost_aware_labels(df_b, target_name)["labels"].dropna().to_numpy()
    assert int(np.sum(ya == 1.0)) > 10 and int(np.sum(ya == 2.0)) > 10
    np.testing.assert_array_equal(ya == 1.0, yb == 2.0)
    np.testing.assert_array_equal(ya == 2.0, yb == 1.0)
    np.testing.assert_array_equal(ya == 0.0, yb == 0.0)


def test_t3_net_edge_cost_funding_and_timestamp_gap_guard() -> None:
    h = int(TARGET_SPECS["T3_NET_EDGE"]["horizon"])
    assert h == 18 and TARGET_SPECS["T3_NET_EDGE"]["edge_thresh"] == pytest.approx(0.0025)
    n = h + 4
    ts = 1_704_067_200_000 + np.arange(n, dtype=np.int64) * B1H

    def _run(ret_pct: float, fund_rate: float = 0.0) -> Tuple[float, float, float]:
        closes = np.full(n, 100.0, dtype=np.float64)
        closes[h:] = 100.0 * (1.0 + ret_pct)
        df = pd.DataFrame({"timestamp": ts, "close": closes, "high": closes, "low": closes})
        ft = (ts[::8], np.full(len(ts[::8]), fund_rate, dtype=np.float64)) if fund_rate != 0.0 else None
        out = create_symmetric_cost_aware_labels(df, "T3_NET_EDGE", funding_tuple=ft, cost_rt=0.0016)
        return float(out["labels"].iloc[0]), float(out["fwd_net_long"][0]), float(out["fwd_net_short"][0])

    lbl_35, l_35, _ = _run(0.0035)
    assert lbl_35 == 0.0 and 0.0018 < l_35 < 0.0020
    lbl_45, l_45, _ = _run(0.0045)
    lbl_m45, _, s_m45 = _run(-0.0045)
    assert lbl_45 == 1.0 and l_45 > 0.0025 and lbl_m45 == 2.0 and s_m45 > 0.0025
    lbl_45_f, l_45_f, _ = _run(0.0045, fund_rate=0.0005)
    assert lbl_45_f == 0.0 and (l_45 - l_45_f) == pytest.approx(0.0010, abs=1e-12)
    lbl_m36_0, _, s_m36_0 = _run(-0.0036, fund_rate=0.0)
    lbl_m36_f, _, s_m36_f = _run(-0.0036, fund_rate=0.0005)
    assert lbl_m36_0 == 0.0 and lbl_m36_f == 2.0 and (s_m36_f - s_m36_0) == pytest.approx(0.0010, abs=1e-12)

    # Timestamp gap guard (> (horizon + 2) * B1H) must emit NaN across both net_edge & barrier modes
    for target_name in ("T3_NET_EDGE", "T1_ASYM_12H"):
        th = int(TARGET_SPECS[target_name]["horizon"])
        m = th * 3 + 10
        gap_pos = th + 4
        ts_g = 1_704_067_200_000 + np.arange(m, dtype=np.int64) * B1H
        ts_g[gap_pos:] += 48 * B1H
        closes_g = np.linspace(100.0, 112.0, m)
        df_g = pd.DataFrame({"timestamp": ts_g, "close": closes_g, "high": closes_g + 0.5, "low": closes_g - 0.5, "atr_14": np.full(m, 1.0)})
        lbls = create_symmetric_cost_aware_labels(df_g, target_name)["labels"].to_numpy()
        assert np.isfinite(lbls[0]), f"Pre-gap bar should be labeled for {target_name}"
        assert np.isnan(lbls[gap_pos - th : gap_pos]).all(), f"Gap-spanning bars must be NaN for {target_name}"
        assert np.isfinite(lbls[gap_pos]), f"Post-gap continuous bar should be labeled for {target_name}"


def test_manifests_persistence_gate_and_report_parity() -> None:
    # Unit test _select_winning_candidates strict gate enforcement
    def _mk(ac: bool = True, ece: float = 0.01, auc: float = 0.58, skew: float = 1.4, nl: int = 50, ns: int = 50, sh: float = 1.5) -> Dict[str, Any]:
        return {
            "best_calibrator": "dir_eq_platt_v1",
            "calibrators": {"dir_eq_platt_v1": {
                "metrics": {"anti_collapse_passed": ac, "ece": ece, "roc_auc_ovr": auc, "log_loss": 0.99},
                "threshold_selection": {"selected": {"skew": skew, "n_long": nl, "n_short": ns, "sharpe_oof": sh}},
            }},
        }

    syn_matrix = {
        "T0_CTRL": {"LightGBM": _mk(ac=False), "RandomForest": _mk(ece=0.031), "HistGradientBoosting": _mk(auc=0.549), "LogisticRegression_L2": _mk(skew=2.6)},
        "T1_ASYM_12H": {f: _mk(ns=0) for f in ("LightGBM", "RandomForest", "HistGradientBoosting", "LogisticRegression_L2")},
        "T2_SWING_24H": {f: _mk(ac=False) for f in ("LightGBM", "RandomForest", "HistGradientBoosting", "LogisticRegression_L2")},
        "T3_NET_EDGE": {"LightGBM": _mk(sh=1.2), "RandomForest": _mk(sh=2.1), "HistGradientBoosting": _mk(sh=1.7), "LogisticRegression_L2": _mk(sh=1.9)},
    }
    selected = _select_winning_candidates(syn_matrix)
    assert [c[0] for c in selected] == ["s12_t3_net_edge_randomforest", "s12_t3_net_edge_logisticregression_l2", "s12_t3_net_edge_histgradientboosting", "s12_t3_net_edge_lightgbm"]

    # Live artifact verification: exact parity between index.json and s12_ml1h_lab_20261214.json
    idx_data = _strict_json_load(INDEX_PATH)
    lab_data = _strict_json_load(ML_LAB_REPORT)
    assert idx_data["schema"] == "F1_MTF_CROSS"
    winners, persisted = idx_data["winners"], lab_data["persisted_candidates"]
    assert set(winners.keys()) == set(persisted.keys()) and 1 <= len(winners) <= 4
    ref_cut = lab_data["ref_cutoff"]

    checked = 0
    for cid, cutoffs in winners.items():
        assert set(cutoffs.keys()) == set(persisted[cid].keys()) == {"pre2024", "pre2025", "pre2025_1120", "pre2026"}
        for cn, man in cutoffs.items():
            assert man == persisted[cid][cn], f"Manifest divergence on {cid}/{cn}"
            horizon = int(TARGET_SPECS[man["target"]]["horizon"])
            assert man["zero_lookahead_asserted"] is True
            assert int(man["max_mda_ts"]) <= int(man["max_train_ts"])
            assert int(man["max_train_ts"]) + horizon * B1H < int(man["cutoff_ts_ms"])
            assert int(man["max_label_end_ts"]) < int(man["cutoff_ts_ms"])
            om, th = man["oof_metrics"], man["oof_metrics"]["oof_threshold"]
            if cn == ref_cut:
                assert om["anti_collapse_passed"] is True, f"{cid}/{cn} failed anti_collapse_passed"
            assert float(om["ece"]) < 0.03 and float(om["roc_auc_ovr"]) >= 0.55
            assert 0.0 < float(th["skew"]) <= 2.5 and int(th["n_long"]) > 0 and int(th["n_short"]) > 0
            jpath = ROOT / man["joblib_path"]
            assert jpath.exists() and _sha256_file(jpath) == man["sha256"]
            checked += 1
    assert checked == len(winners) * 4


def test_purged_split_embargo_and_calendar_uniqueness_weights() -> None:
    base_ts = 1_704_067_200_000 + np.arange(400, dtype=np.int64) * B1H
    ts_panel = np.tile(base_ts, 3)
    X = pd.DataFrame({"x": np.arange(len(ts_panel), dtype=np.float64)})

    for horizon in (5, 12, 18, 24):
        folds = PurgedTimeSeriesSplit(n_splits=4, horizon_embargo=horizon, min_train_ratio=0.4).split(X, timestamps=ts_panel)
        assert len(folds) == 4
        for tr_idx, te_idx in folds:
            assert len(np.intersect1d(tr_idx, te_idx)) == 0
            assert int(ts_panel[te_idx].min()) - int(ts_panel[tr_idx].max()) >= horizon * B1H

    ts_u = np.array([0, 1, 2, 3, 4, 5, 100, 101], dtype=np.int64) * B1H
    offs = np.array([12, 12, 12, 12, 12, 12, 4, 4], dtype=np.int64)
    gids = ["BTC", "BTC", "BTC", "BTC", "BTC", "BTC", "ETH", "ETH"]
    for w in (
        compute_calendar_uniqueness_weights(ts_u, offs, group_ids=None, bar_ms=B1H),
        compute_calendar_uniqueness_weights(ts_u, offs, group_ids=gids, bar_ms=B1H),
    ):
        assert np.all(np.isfinite(w)) and np.all(w > 0.0)
        assert float(np.mean(w)) == pytest.approx(1.0, abs=1e-12)


def test_run_cv_and_mda_direct_causal_isolation_and_calibrator_unit() -> None:
    rng = np.random.default_rng(7)
    n, horizon = 660, 12
    ts = 1_704_067_200_000 + np.arange(n, dtype=np.int64) * B1H
    y = rng.choice([0, 1, 2], size=n, p=[0.40, 0.30, 0.30])
    fcols = [f"f{k}" for k in range(14)]
    data = {c: rng.normal(0.0, 1.0, size=n) for c in fcols}
    data["f0"] += np.where(y == 1, 1.2, np.where(y == 2, -1.2, 0.0))
    data["f1"] += np.where(y == 0, 1.0, -0.5)
    X = pd.DataFrame(data)
    u_w = np.ones(n, dtype=np.float64)
    fl = np.where(y == 1, 0.006, -0.004) + rng.normal(0.0, 0.001, size=n)
    fs = np.where(y == 2, 0.006, -0.004) + rng.normal(0.0, 0.001, size=n)

    base = _run_cv_and_mda(X, y, ts, u_w, fl, fs, fcols, family="LightGBM", horizon=horizon, return_oof_arrays=True)
    splits, fids = base["oof_splits"], base["oof_fids"]
    assert len(splits) == 3
    for tr_i, te_i in splits:
        assert int(ts[te_i].min()) - int(ts[tr_i].max()) >= horizon * B1H
    te2 = splits[-1][1]

    # (1) Mutate ONLY te_2 (X, y, fl, fs): folds 0 & 1 OOF probabilities, pruned_features & mda_top10 must have 0.0 diff
    Xp, yp, flp, fsp = X.copy(), y.copy(), fl.copy(), fs.copy()
    Xp.iloc[te2] = Xp.iloc[te2] * -5.0 + 99.0
    yp[te2] = (yp[te2] + 1) % 3
    flp[te2], fsp[te2] = -99.0, -99.0
    pert = _run_cv_and_mda(Xp, yp, ts, u_w, flp, fsp, fcols, family="LightGBM", horizon=horizon, return_oof_arrays=True)
    assert pert["pruned_features"] == base["pruned_features"]
    assert pert["mda_top10"] == base["mda_top10"]
    for cm in CALIBRATOR_METHODS:
        p_b, p_p = base["oof_cal_by_method"][cm], pert["oof_cal_by_method"][cm]
        assert float(np.max(np.abs(p_b[fids < 2] - p_p[fids < 2]))) == 0.0, f"Leak into folds < 2 on {cm}"
        assert float(np.max(np.abs(p_b[fids == 2] - p_p[fids == 2]))) > 0.05, f"te_2 X perturbation was a no-op on {cm}"

    # (2) Mutate ONLY y/fl/fs on te_2 (keep X intact): even fold 2 probabilities must be 0.0 diff (no target leak)
    pert_y = _run_cv_and_mda(X, yp, ts, u_w, flp, fsp, fcols, family="LightGBM", horizon=horizon, return_oof_arrays=True)
    assert pert_y["pruned_features"] == base["pruned_features"]
    for cm in CALIBRATOR_METHODS:
        assert float(np.max(np.abs(base["oof_cal_by_method"][cm] - pert_y["oof_cal_by_method"][cm]))) == 0.0

    # (3) Direct non-tautological unit checks on OOFProbabilityCalibrator & select_threshold_oof
    raw_p = base["oof_cal_by_method"]["dir_eq_platt_v1"]
    y_oof = np.concatenate([y[te_i] for _, te_i in splits])
    fl_oof = np.concatenate([fl[te_i] for _, te_i in splits])
    fs_oof = np.concatenate([fs[te_i] for _, te_i in splits])
    ts_oof = np.concatenate([ts[te_i] for _, te_i in splits])
    for cm in CALIBRATOR_METHODS:
        c_fit = OOFProbabilityCalibrator(cm).fit(raw_p, y_oof)
        c_inv = OOFProbabilityCalibrator(cm).fit(raw_p, (y_oof + 1) % 3)
        p_tr = c_fit.transform(raw_p[:30])
        np.testing.assert_allclose(p_tr.sum(axis=1), 1.0, atol=1e-6)
        assert float(np.max(np.abs(p_tr - c_inv.transform(raw_p[:30])))) > 1e-3
    sel_pos = select_threshold_oof(raw_p, fl_oof, fs_oof, timestamps=ts_oof)["selected"]
    sel_neg = select_threshold_oof(raw_p, -fl_oof, -fs_oof, timestamps=ts_oof)["selected"]
    assert not sel_pos.get("fallback", False) and sel_pos["n_trades"] >= 30 and sel_pos["skew"] <= 2.5
    assert sel_pos["expectancy_net"] > sel_neg["expectancy_net"]


def test_s12_reports_finite_readonly_sha256_and_trial_log_monotonic() -> None:
    sc, lab, oos = _strict_json_load(SCORECARD_REPORT), _strict_json_load(ML_LAB_REPORT), _strict_json_load(OOS_E2E_REPORT)

    for rep in (sc, lab, oos):
        assert rep["metadata"]["read_only_db"] is True
        snap = rep["metadata"]["sha256_snapshot"]
        assert ".env" in snap
        for rel_path, expected_sha in snap.items():
            assert _sha256_file(ROOT / rel_path) == expected_sha, f"Protected file drift: {rel_path}"

    assert sc["metadata"]["protected_files_sha256_unchanged"] is True
    assert lab["metadata"]["live_models_unchanged_sha256"] is True
    assert oos["metadata"]["live_models_unchanged_sha256"] is True
    assert oos["summary"]["verdict"] == "NO-GO" and oos["summary"]["go_candidates"] == []

    # Verify matched_window D0 exact parity & consistent parity status
    parity = oos["metadata"]["s10b_control_parity"]
    mw = parity["matched_window"]
    assert mw["d0_delta_trades"] == 0 and mw["d0_delta_pf"] == 0.0
    expected_mw_pass = (
        abs(mw["d0_delta_trades"]) <= 3 and abs(mw["d0_delta_pf"]) <= 0.01
        and abs(mw["p0_delta_trades"]) <= 3 and abs(mw["p0_delta_pf"]) <= 0.01
    )
    assert mw["passed"] is expected_mw_pass and parity["passed"] is mw["passed"]

    # Verify stored gates match live evaluate_s12_go_gate and DSR is finite
    p0_oos = oos["controls"]["P0_3STRAT_OOS_REF"]
    for cid, gate_saved in oos["gates"].items():
        cand = oos["candidates"][cid]
        assert math.isfinite(float(cand["dsr"])) and 0.0 <= float(cand["dsr"]) <= 1.0
        assert evaluate_s12_go_gate(cand, oos["portfolio_4strat_oos_ref"][cid], p0_oos) == gate_saved

    # Verify trial_log.csv monotonic TRIAL_0229..TRIAL_0272 matching n_trials_total == len(trial_log) == 272
    with TRIAL_LOG_CSV.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert oos["metadata"]["n_trials_total"] == 272 and len(rows) >= 272
    expected_ids = [f"TRIAL_{i:04d}" for i in range(229, 273)]
    s12_rows = rows[272 - len(expected_ids) : 272]
    assert [r["trial_id"] for r in s12_rows] == expected_ids
    assert all(r["phase"] == "S12" for r in s12_rows)


def test_simulate_ladder_cost_parity_and_24bps_stress() -> None:
    n = 48
    ts = 1_704_067_200_000 + np.arange(n, dtype=np.int64) * B1H
    atr = np.full(n, 2.0, dtype=np.float64)
    ftuple = (ts[::8], np.full(len(ts[::8]), 0.0002, dtype=np.float64))
    ladder = (1.5, 1.0, 2.0, 0.35, 0.35, 0.8, 30)

    scenarios = [
        np.concatenate([np.linspace(100.0, 108.0, 16), np.linspace(107.5, 102.0, n - 16)]),
        np.concatenate([np.array([100.0]), np.linspace(99.0, 94.0, 8), np.full(n - 9, 95.0)]),
        np.full(n, 100.0) + np.sin(np.arange(n) * 0.4) * 0.4,
    ]
    reasons_seen = set()
    for closes in scenarios:
        highs, lows = closes + 0.5, closes - 0.5
        for d_int in (1, -1):
            c16 = _simulate_ladder_cost(ts, highs, lows, closes, atr, 2, d_int, ladder, ftuple, cost_side=0.0008)
            ref = simulate_ladder_with_anatomy(ts, highs, lows, closes, atr, 2, d_int, *ladder, ftuple)
            assert c16 is not None and ref is not None
            reasons_seen.add(c16["reason"])
            assert c16["reason"] == ref["reason"] and c16["duration_bars"] == ref["duration_bars"]
            assert c16["open_t"] == ref["open_t"] and c16["close_t"] == ref["close_t"]
            for k in ("sl_pct", "gross_f", "gross_ex_funding_f", "cost_f", "fund_f", "net_f", "r_net"):
                assert abs(float(c16[k]) - float(ref[k])) <= 1e-12, f"Parity diff on {k}"
            c24 = _simulate_ladder_cost(ts, highs, lows, closes, atr, 2, d_int, ladder, ftuple, cost_side=0.0012)
            assert c24 is not None and c24["cost_f"] > c16["cost_f"] and c24["net_f"] < c16["net_f"]
            assert (c16["net_f"] - c24["net_f"]) == pytest.approx(c24["cost_f"] - c16["cost_f"], abs=1e-12)
    assert {"SL", "TRAIL", "TIMEOUT"}.issubset(reasons_seen)


def test_evaluate_s12_go_gate_boundaries() -> None:
    base_cand, base_p4, base_p0 = _canonical_go_inputs()
    g_ok = evaluate_s12_go_gate(base_cand, base_p4, base_p0)
    assert g_ok["verdict"] == "GO" and len(g_ok["checks"]) == 11 and g_ok["failed_checks"] == []

    c_alt_pass = copy.deepcopy(base_cand)
    c_alt_pass["OOS_REF"]["trades_count"], c_alt_pass["OOS_2025_2026"]["trades_count"] = 85, 210
    assert evaluate_s12_go_gate(c_alt_pass, base_p4, base_p0)["verdict"] == "GO"

    c_alt_fail = copy.deepcopy(c_alt_pass)
    c_alt_fail["WF_2024"] = {"net_pnl_usd": -120.0, "profit_factor": 0.92, "max_dd_pct": 14.0}
    g_alt_fail = evaluate_s12_go_gate(c_alt_fail, base_p4, base_p0)
    assert g_alt_fail["checks"]["n_ge_100_or_alt80"] is False and g_alt_fail["verdict"] == "NO-GO"

    c_wf26 = copy.deepcopy(base_cand)
    c_wf26["WF_2026"]["profit_factor"] = 0.95
    assert evaluate_s12_go_gate(c_wf26, base_p4, base_p0)["checks"]["wf_2026_no_collapse"] is False

    c_24 = copy.deepcopy(base_cand)
    c_24["OOS_REF_STRESS_24BPS"]["profit_factor"] = 1.04
    assert evaluate_s12_go_gate(c_24, base_p4, base_p0)["checks"]["stress_24bps_and_portfolio_beats_p0"] is False

    p4_weak = copy.deepcopy(base_p4)
    p4_weak["sharpe_net"] = base_p0["sharpe_net"]
    assert evaluate_s12_go_gate(base_cand, p4_weak, base_p0)["checks"]["stress_24bps_and_portfolio_beats_p0"] is False

    c_skew = copy.deepcopy(base_cand)
    c_skew["OOS_REF"]["trade_skew"] = 2.6
    assert evaluate_s12_go_gate(c_skew, base_p4, base_p0)["checks"]["skew_le_2_5x"] is False


def test_nogo_production_isolation() -> None:
    assert not (ROOT / "data" / "directional_1h_v2.py").exists()
    sim_txt = (ROOT / "scripts" / "run_paper_simulation.py").read_text(encoding="utf-8")
    assert "DIRECTIONAL_1H_V2_ENABLED" not in sim_txt
