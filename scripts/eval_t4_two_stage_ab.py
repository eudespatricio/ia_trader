#!/usr/bin/env python3
"""Wave T4d Strictly Purged Walk-Forward A/B Benchmark (`scripts/eval_t4_two_stage_ab.py`).
Compares Baseline 3-class `ModelTrainer` vs Challenger `TwoStageMetaModel` (v3 features) across
1h (6 Majors: 180d + 47d live micro overlap) and 15m (3 Majors: 60d + 47d live micro overlap).
Strictly read-only (`?mode=ro`) on SQLite DBs; writes slim challengers ONLY to `models/challengers/`."""

from __future__ import annotations

from datetime import datetime, timezone
import math, os, sqlite3, sys, time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import joblib, numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from agents.technical_agent import _disable_estimator_parallelism  # noqa: E402
from data.feature_engineering import FeatureEngineer  # noqa: E402
from data.ml_features_v2 import TIMEFRAME_MS  # noqa: E402
from data.ml_features_v3 import V3_FEATURE_COLUMNS, build_v3_features_batch, clear_v3_cache  # noqa: E402
from db_conn import connect as _db_connect  # noqa: E402
from ml_two_stage import TwoStageMetaModel, compute_brier_skill_score  # noqa: E402
from model_trainer import DEAD_ML_FEATURES, ModelTrainer, PurgedTimeSeriesSplit, RAW_EVAL_METRIC_KEYS, _atomic_joblib_dump, _slim_eval_metrics  # noqa: E402
from smart_trade import MAKER_SLIPPAGE_PCT, MARKET_SLIPPAGE_PCT  # noqa: E402

SYMS_1H: Tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "LINKUSDT", "NEARUSDT")
SYMS_15M: Tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
MICRO_OVERLAP_START_MS = int(pd.Timestamp("2026-10-15T00:00:00Z").timestamp() * 1000)
TAKER_FEE, MAKER_FEE = 0.0006, 0.0002
WARMUP_BARS = 240
NON_STAT_BASE = frozenset({
    "timestamp", "open", "high", "low", "close", "volume", "quote_volume", "exchange", "symbol", "timeframe",
    "sma_20", "sma_50", "sma_200", "ema_9", "ema_21", "bb_high", "bb_mid", "bb_low",
    "obv", "vol_sma_20", "atr_14", "nearest_bsl", "nearest_ssl",
}) | DEAD_ML_FEATURES
NATIVE_NAN_SR = frozenset({"dist_resistance_pct", "dist_support_pct"})


def _connect_ro(db_path: str) -> sqlite3.Connection:
    ap = os.path.abspath(db_path)
    if not os.path.exists(ap):
        raise FileNotFoundError(f"Database not found: {ap}")
    con = _db_connect(f"file:{ap}?mode=ro", uri=True, timeout=20.0)
    con.execute("PRAGMA busy_timeout=5000")
    return con


def _load_recent_candles_ro(cache_db: str, symbol: str, timeframe: str, max_bars: int) -> pd.DataFrame:
    tf_ms, now_ms = TIMEFRAME_MS[timeframe], int(time.time() * 1000)
    con: Optional[sqlite3.Connection] = None
    try:
        con = _connect_ro(cache_db)
        rows = con.execute(
            "SELECT exchange, timestamp, open, high, low, close, volume FROM candles "
            "WHERE symbol=? AND timeframe=? ORDER BY timestamp DESC LIMIT ?",
            (symbol, timeframe, int(max_bars) * 2 + 10),
        ).fetchall()
    finally:
        if con is not None:
            con.close()
    cols = ["exchange", "timestamp", "open", "high", "low", "close", "volume"]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows, columns=cols)
    df["_prio"] = df["exchange"].astype(str).str.lower() != "binance"
    df = df.sort_values(["timestamp", "_prio"]).drop_duplicates("timestamp", keep="first").drop(columns=["_prio"]).reset_index(drop=True)
    if len(df) > 1 and (int(df["timestamp"].iloc[-1]) + tf_ms) > now_ms:
        df = df.iloc[:-1].reset_index(drop=True)
    return df.iloc[-int(max_bars):].reset_index(drop=True) if len(df) > max_bars else df


def _prepare_suite_frames(
    cache_db: str, micro_db: str, symbols: Sequence[str], timeframe: str, eval_bars_per_sym: int,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], List[str]]:
    base_map: Dict[str, pd.DataFrame] = {}
    v3_map: Dict[str, pd.DataFrame] = {}
    btc_1h_raw = _load_recent_candles_ro(cache_db, "BTCUSDT", "1h", 6000)
    btc_1h_clean = btc_1h_raw.drop(columns=["exchange"], errors="ignore")
    cand_cols: List[set] = []

    for sym in symbols:
        raw = _load_recent_candles_ro(cache_db, sym, timeframe, eval_bars_per_sym + WARMUP_BARS)
        if len(raw) < WARMUP_BARS + 200:
            raise RuntimeError(f"Insufficient {timeframe} candles for {sym}: {len(raw)}")
        b_df = FeatureEngineer.compute_all_features(raw.drop(columns=["exchange"], errors="ignore"), drop_na=False)
        if "nearest_bsl" in b_df.columns and "dist_resistance_pct" in b_df.columns:
            b_df.loc[b_df["nearest_bsl"].isna() | (b_df["nearest_bsl"] <= 0.0), "dist_resistance_pct"] = np.nan
        if "nearest_ssl" in b_df.columns and "dist_support_pct" in b_df.columns:
            b_df.loc[b_df["nearest_ssl"].isna() | (b_df["nearest_ssl"] <= 0.0), "dist_support_pct"] = np.nan
        v3_df = build_v3_features_batch(raw, sym, timeframe=timeframe, cache_db_path=cache_db, micro_db_path=micro_db, df_1h_btc=btc_1h_clean)

        b_df = b_df.iloc[-eval_bars_per_sym:].reset_index(drop=True)
        v3_df = v3_df.iloc[-eval_bars_per_sym:].reset_index(drop=True)
        base_map[sym], v3_map[sym] = b_df, v3_df
        num_c = [c for c in b_df.select_dtypes(include=[np.number]).columns if c not in NON_STAT_BASE and (c in NATIVE_NAN_SR or float(b_df[c].notna().mean()) > 0.95)]
        cand_cols.append(set(num_c))

    base_cols = sorted(set.intersection(*cand_cols))
    return base_map, v3_map, base_cols


def _realized_payoffs_and_trades(
    df_sym: pd.DataFrame, p_buy: np.ndarray, p_sell: np.ndarray, thresh: float,
    horizon: int, tp_mult: float, sl_mult: float, cooldown_bars: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, float]]]:
    n, h = len(df_sym), max(1, int(horizon))
    if n <= h:
        return np.empty(0), np.empty(0), np.empty(0, dtype=bool), []
    closes = pd.to_numeric(df_sym["close"], errors="coerce").to_numpy(np.float64)
    highs = pd.to_numeric(df_sym["high"], errors="coerce").to_numpy(np.float64)
    lows = pd.to_numeric(df_sym["low"], errors="coerce").to_numpy(np.float64)
    atrs = pd.to_numeric(df_sym["atr_14"], errors="coerce").to_numpy(np.float64)
    ts = pd.to_numeric(df_sym["timestamp"], errors="coerce").to_numpy(np.int64)

    y_win_list: List[float] = []
    p_win_list: List[float] = []
    emit_list: List[bool] = []
    trades: List[Tuple[int, float]] = []
    next_free = 0

    for i in range(n - h):
        c0, atr0 = closes[i], atrs[i]
        if not (math.isfinite(c0) and c0 > 0.0 and math.isfinite(atr0) and atr0 > 0.0):
            continue
        pb, ps = float(p_buy[i]), float(p_sell[i])
        sgn = 1.0 if pb >= ps else -1.0
        p_win = max(pb, ps)
        emit = (pb >= thresh and pb > ps) or (ps >= thresh and ps > pb)

        entry_px = c0 * (1.0 + sgn * MARKET_SLIPPAGE_PCT)
        sl_px, tp_px = entry_px - sgn * sl_mult * atr0, entry_px + sgn * tp_mult * atr0
        if sl_px <= 0.0 or tp_px <= 0.0:
            continue
        risk_pct = max(abs(entry_px - sl_px) / entry_px, 1e-4)
        exit_idx, exit_px, exit_fee = i + h, closes[i + h] * (1.0 - sgn * MARKET_SLIPPAGE_PCT), TAKER_FEE
        for j in range(i + 1, i + h + 1):
            if (lows[j] <= sl_px) if sgn > 0.0 else (highs[j] >= sl_px):
                exit_px, exit_fee, exit_idx = sl_px * (1.0 - sgn * MARKET_SLIPPAGE_PCT), TAKER_FEE, j
                break
            if (highs[j] >= tp_px) if sgn > 0.0 else (lows[j] <= tp_px):
                exit_px, exit_fee, exit_idx = tp_px * (1.0 - sgn * MAKER_SLIPPAGE_PCT), MAKER_FEE, j
                break
        r_mult = float((sgn * (exit_px - entry_px) / entry_px - TAKER_FEE - exit_fee) / risk_pct)
        y_win_list.append(1.0 if r_mult > 0.0 else 0.0)
        p_win_list.append(np.clip(p_win, 0.0, 1.0))
        emit_list.append(bool(emit))
        if emit and i >= next_free:
            trades.append((int(ts[exit_idx]), r_mult))
            next_free = exit_idx + cooldown_bars

    return np.asarray(y_win_list, np.float64), np.asarray(p_win_list, np.float64), np.asarray(emit_list, bool), trades


def _summarize_oos(y_wins: List[np.ndarray], p_wins: List[np.ndarray], emits: List[np.ndarray], trades: List[Tuple[int, float]]) -> Dict[str, Any]:
    y_all = np.concatenate(y_wins) if y_wins else np.empty(0)
    p_all = np.concatenate(p_wins) if p_wins else np.empty(0)
    e_all = np.concatenate(emits) if emits else np.empty(0, dtype=bool)
    cov = float(np.mean(e_all)) if len(e_all) > 0 else 0.0
    bss = compute_brier_skill_score(y_all, p_all) if len(y_all) > 0 else 0.0
    ordered_r = np.array([r for _, r in sorted(trades, key=lambda t: t[0])], dtype=np.float64)
    if len(ordered_r) > 0:
        exp_r, wr = float(np.mean(ordered_r)), float(np.mean(ordered_r > 0.0))
        gp, gl = float(np.sum(ordered_r[ordered_r > 0.0])), float(np.abs(np.sum(ordered_r[ordered_r < 0.0])))
        pf = (gp / gl) if gl > 1e-12 else (99.0 if gp > 0.0 else 0.0)
        eq = np.concatenate(([0.0], np.cumsum(ordered_r)))
        mdd = float(np.max(np.maximum.accumulate(eq) - eq))
    else:
        exp_r, pf, wr, mdd = 0.0, 0.0, 0.0, 0.0
    gate = bool(0.05 <= cov <= 0.35 and bss > 0.0 and exp_r > 0.0 and pf >= 1.25)
    return {
        "coverage_pct": cov, "brier_skill_score": bss, "net_expectancy_r": exp_r,
        "profit_factor_oos": pf, "win_rate_oos": wr, "max_drawdown_r": mdd,
        "trades": int(len(ordered_r)), "samples_evaluated": int(len(y_all)), "gate_passed": gate,
    }


def _stack_panel(df_map: Dict[str, pd.DataFrame], symbols: Sequence[str], min_ts_ms: int = 0) -> pd.DataFrame:
    parts: List[pd.DataFrame] = []
    for sym in symbols:
        sub = df_map[sym]
        sub = sub[sub["timestamp"] >= int(min_ts_ms)].copy() if min_ts_ms > 0 else sub.copy()
        sub["_sym"] = sym
        parts.append(sub)
    cat = pd.concat(parts, ignore_index=True)
    return cat.sort_values(["timestamp", "_sym"], kind="mergesort").reset_index(drop=True)


def _predict_3col(est: Any, X: pd.DataFrame) -> np.ndarray:
    raw = np.asarray(est.predict_proba(X), dtype=np.float64)
    cls = np.asarray(getattr(est, "classes_", [0, 1, 2]))
    if raw.shape[1] == 3 and np.array_equal(cls, [0, 1, 2]):
        return raw
    out = np.zeros((len(X), 3), dtype=np.float64)
    for ci, cv in enumerate(cls):
        if int(cv) in (0, 1, 2) and ci < raw.shape[1]:
            out[:, int(cv)] = raw[:, ci]
    return out


def _eval_window_ab(
    base_map: Dict[str, pd.DataFrame], v3_map: Dict[str, pd.DataFrame], base_cols: List[str],
    symbols: Sequence[str], timeframe: str, min_ts_ms: int,
    base_cfg: Tuple[int, float, float, float], chal_cfg: Tuple[int, float, float, float],
    challenger_out_dir: Optional[str] = None, save_tag: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    tf_ms = TIMEFRAME_MS[timeframe]
    cooldown = 2 if timeframe == "1h" else 4
    b_h, b_tp, b_sl, b_th = base_cfg
    c_h, c_tp, c_sl, c_th = chal_cfg

    p_base = _stack_panel(base_map, symbols, min_ts_ms=min_ts_ms)
    p_v3 = _stack_panel(v3_map, symbols, min_ts_ms=min_ts_ms)
    ts_arr = p_v3["timestamp"].to_numpy(np.int64)
    max_h = max(b_h, c_h)
    emb_ms = float(max_h * tf_ms)
    splits = PurgedTimeSeriesSplit(n_splits=4, horizon_embargo=max_h).split(p_v3, timestamps=ts_arr, embargo_ms=emb_ms)

    by_w, bp_w, be_w, b_tr = [], [], [], []
    cy_w, cp_w, ce_w, c_tr = [], [], [], []
    ohlcv_cols = ["timestamp", "open", "high", "low", "close", "atr_14"]
    non_sr_b = [c for c in base_cols if c not in NATIVE_NAN_SR]

    for fold_i, (tr_idx, te_idx) in enumerate(splits):
        assert float(np.min(ts_arr[te_idx]) - np.max(ts_arr[tr_idx])) >= emb_ms
        # 1. Baseline 3-class (LGBM + RF)
        chal_tmp_dir = challenger_out_dir or os.path.join(ROOT, "models", "challengers")
        tr_b_sub = p_base.iloc[tr_idx]
        xb_l, yb_l, tsb_l = [], [], []
        prep_tr = ModelTrainer(model_type="lgbm", horizon=b_h, multiple_tp=b_tp, multiple_sl=b_sl, confidence_threshold=b_th, calibration_method="platt", n_jobs=8, models_dir=chal_tmp_dir)
        for sym in symbols:
            gs = tr_b_sub[tr_b_sub["_sym"] == sym].reset_index(drop=True)
            if len(gs) > b_h + 5:
                xs, ys = prep_tr.prepare_dataset(gs, feature_columns=base_cols)
                xs = xs.replace([np.inf, -np.inf], np.nan)
                xs[non_sr_b] = xs[non_sr_b].fillna(0.0)
                xb_l.append(xs); yb_l.append(ys); tsb_l.append(gs.loc[xs.index, "timestamp"].to_numpy(np.int64))
        Xb_tr, yb_tr, tsb_tr = pd.concat(xb_l, ignore_index=True), pd.concat(yb_l, ignore_index=True), np.concatenate(tsb_l)
        ob = np.argsort(tsb_tr, kind="mergesort")
        Xb_tr, yb_tr, tsb_tr = Xb_tr.iloc[ob].reset_index(drop=True), yb_tr.iloc[ob].reset_index(drop=True), tsb_tr[ob]

        b_models = {}
        for mtype in ("lgbm", "rf"):
            mtr = ModelTrainer(model_type=mtype, horizon=b_h, multiple_tp=b_tp, multiple_sl=b_sl, confidence_threshold=b_th, calibration_method="platt", n_jobs=8, models_dir=chal_tmp_dir)
            Xf = Xb_tr if mtype == "lgbm" else Xb_tr.fillna(0.0)
            b_models[mtype] = _disable_estimator_parallelism(mtr._fit_with_optional_calibration(Xf, yb_tr, np.arange(len(Xf)), ts_arr=tsb_tr, eff_embargo_ms=float(b_h * tf_ms), random_state=42 + fold_i))

        te_b_sub = p_base.iloc[te_idx]
        for sym in symbols:
            gs = te_b_sub[te_b_sub["_sym"] == sym].reset_index(drop=True)
            if len(gs) <= b_h:
                continue
            Xte = gs[base_cols].replace([np.inf, -np.inf], np.nan).copy()
            Xte[non_sr_b] = Xte[non_sr_b].fillna(0.0)
            pb3 = 0.5 * (_predict_3col(b_models["lgbm"], Xte) + _predict_3col(b_models["rf"], Xte.fillna(0.0)))
            yw, pw, em, trs = _realized_payoffs_and_trades(gs, pb3[:, 1], pb3[:, 2], b_th, b_h, b_tp, b_sl, cooldown)
            if len(yw) > 0:
                by_w.append(yw); bp_w.append(pw); be_w.append(em); b_tr.extend(trs)

        # 2. Challenger TwoStageMetaModel (LGBM + RF on v3 features)
        tr_c_sub = p_v3.iloc[tr_idx]
        Xc_tr = tr_c_sub[V3_FEATURE_COLUMNS].reset_index(drop=True)
        oc_tr = tr_c_sub[ohlcv_cols].reset_index(drop=True)
        tsc_tr, symc_tr = tr_c_sub["timestamp"].to_numpy(np.int64), tr_c_sub["_sym"].to_numpy()
        c_models = {}
        for mtype in ("lgbm", "rf"):
            cm = TwoStageMetaModel(model_type=mtype, calibration_method="isotonic", tp_mult=c_tp, sl_mult=c_sl, meta_threshold=c_th, n_jobs=8, random_state=42 + fold_i)
            cm.fit(Xc_tr, oc_tr, timestamps=tsc_tr, symbol_ids=symc_tr, horizon=c_h, round_trip_cost_pct=2 * TAKER_FEE, embargo_ms=float(c_h * tf_ms))
            c_models[mtype] = _disable_estimator_parallelism(cm)

        te_c_sub = p_v3.iloc[te_idx]
        for sym in symbols:
            gs = te_c_sub[te_c_sub["_sym"] == sym].reset_index(drop=True)
            if len(gs) <= c_h:
                continue
            Xte = gs[V3_FEATURE_COLUMNS]
            pc3 = 0.5 * (c_models["lgbm"].predict_proba(Xte) + c_models["rf"].predict_proba(Xte))
            yw, pw, em, trs = _realized_payoffs_and_trades(gs, pc3[:, 1], pc3[:, 2], c_th, c_h, c_tp, c_sl, cooldown)
            if len(yw) > 0:
                cy_w.append(yw); cp_w.append(pw); ce_w.append(em); c_tr.extend(trs)

    base_res, chal_res = _summarize_oos(by_w, bp_w, be_w, b_tr), _summarize_oos(cy_w, cp_w, ce_w, c_tr)

    if challenger_out_dir and save_tag:
        os.makedirs(challenger_out_dir, exist_ok=True)
        Xc_full = p_v3[V3_FEATURE_COLUMNS].reset_index(drop=True)
        oc_full = p_v3[ohlcv_cols].reset_index(drop=True)
        sym_full = p_v3["_sym"].to_numpy()
        for mtype in ("lgbm", "rf"):
            mdl = TwoStageMetaModel(model_type=mtype, calibration_method="isotonic", tp_mult=c_tp, sl_mult=c_sl, meta_threshold=c_th, n_jobs=8, random_state=42)
            mdl.fit(Xc_full, oc_full, timestamps=ts_arr, symbol_ids=sym_full, horizon=c_h, round_trip_cost_pct=2 * TAKER_FEE, embargo_ms=float(c_h * tf_ms))
            _disable_estimator_parallelism(mdl)
            out_path = os.path.join(challenger_out_dir, f"{mtype}_{save_tag}.joblib")
            payload = {
                "model": mdl, "model_type": mtype, "two_stage": True, "feature_pipeline": "ml_features_v3",
                "schema_version": "3.0.0", "features": list(V3_FEATURE_COLUMNS), "feature_names": list(V3_FEATURE_COLUMNS),
                "timeframe": timeframe, "symbols": list(symbols), "horizon": c_h, "multiple_tp": c_tp, "multiple_sl": c_sl,
                "metrics": _slim_eval_metrics(chal_res), "created_at": datetime.now(timezone.utc).isoformat(),
            }
            _atomic_joblib_dump(payload, out_path, compress=3)
            loaded = joblib.load(out_path)
            assert all(k not in loaded["metrics"] for k in RAW_EVAL_METRIC_KEYS), f"Raw array leaked in {out_path}"

    return base_res, chal_res


def _fmt_row(suite: str, window: str, variant: str, m: Dict[str, Any], promote: str) -> str:
    return (
        f"| {suite} | {window} | {variant} | {m['coverage_pct']*100:.2f}% | {m['brier_skill_score']:+.4f} | "
        f"{m['net_expectancy_r']:+.4f}R | {m['profit_factor_oos']:.3f} | {m['win_rate_oos']*100:.2f}% | "
        f"{m['max_drawdown_r']:.2f}R | {m['trades']} | {m['gate_passed']} | {promote} |"
    )


def main() -> None:
    cache_db = os.path.join(ROOT, "datasets", "market_cache.db")
    micro_db = os.path.join(ROOT, "datasets", "microstructure.db")
    chal_dir = os.path.join(ROOT, "models", "challengers")
    champ_files = [os.path.join(ROOT, "models", f) for f in ("lgbm_model_v1.joblib", "rf_model_v1.joblib", "lgbm_15m_v1.joblib", "rf_15m_v1.joblib")]
    champ_mtimes = {p: (os.stat(p).st_mtime_ns if os.path.exists(p) else None) for p in champ_files}

    clear_v3_cache()
    t0 = time.monotonic()
    b1_map, v3_1_map, b1_cols = _prepare_suite_frames(cache_db, micro_db, SYMS_1H, "1h", eval_bars_per_sym=4320)
    b15_map, v3_15_map, b15_cols = _prepare_suite_frames(cache_db, micro_db, SYMS_15M, "15m", eval_bars_per_sym=5760)

    rows_md: List[str] = []
    for suite, syms, tf, bm, vm, bcols, bcfg, ccfg, full_lbl, tag in (
        ("1h (6M)", SYMS_1H, "1h", b1_map, v3_1_map, b1_cols, (5, 1.2, 1.2, 0.50), (12, 2.0, 1.0, 0.50), "180d", "1h_t4_v3"),
        ("15m (3M)", SYMS_15M, "15m", b15_map, v3_15_map, b15_cols, (5, 1.2, 1.2, 0.45), (8, 1.8, 1.0, 0.50), "60d", "15m_t4_v3"),
    ):
        rb_full, rc_full = _eval_window_ab(bm, vm, bcols, syms, tf, 0, bcfg, ccfg, challenger_out_dir=chal_dir, save_tag=tag)
        rb_47d, rc_47d = _eval_window_ab(bm, vm, bcols, syms, tf, MICRO_OVERLAP_START_MS, bcfg, ccfg)
        for w_lbl, rb, rc in ((full_lbl, rb_full, rc_full), ("47d_micro", rb_47d, rc_47d)):
            prom = "YES" if (rc["gate_passed"] and rc["net_expectancy_r"] > rb["net_expectancy_r"]) else "NO"
            rows_md.append(_fmt_row(suite, w_lbl, "Baseline_3C", rb, "-"))
            rows_md.append(_fmt_row(suite, w_lbl, "TwoStage_v3", rc, prom))

    for p, mt0 in champ_mtimes.items():
        assert (os.stat(p).st_mtime_ns if os.path.exists(p) else None) == mt0, f"Champion touched: {p}"

    print(f"\n### Wave T4 Purged Walk-Forward OOS A/B Benchmark ({time.monotonic() - t0:.1f}s)\n")
    print("| Suite | Window | Model | Coverage | BSS | Net_Exp_R | PF_OOS | WinRate | MaxDD_R | Trades | Gate | PROMOTE |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for r in rows_md:
        print(r)


if __name__ == "__main__":
    main()
