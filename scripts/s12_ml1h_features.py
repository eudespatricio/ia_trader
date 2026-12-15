#!/usr/bin/env python3
"""scripts/s12_ml1h_features.py - Wave S12 Zero-Lookahead F1_MTF_CROSS Features, Symmetric Targets & OOF Calibrators."""
from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data.feature_engineering import FeatureEngineer  # noqa: E402
from data.swing_4h_strategy import SWING_4H_BAR_MS, resample_1h_to_closed_4h  # noqa: E402
from model_trainer import DEAD_ML_FEATURES, F0_TECH_NON_STATIONARY_EXTRA  # noqa: E402
from scripts.majors_s6_sim import B1H, DAY, lookup_funding  # noqa: E402

F0_NON_STAT = (
    {"timestamp", "open", "high", "low", "close", "volume", "quote_volume", "sma_20", "sma_50", "sma_200",
     "ema_9", "ema_21", "bb_high", "bb_mid", "bb_low", "obv", "vol_sma_20", "atr_14", "nearest_bsl", "nearest_ssl"}
    | set(DEAD_ML_FEATURES) | set(F0_TECH_NON_STATIONARY_EXTRA)
)
OPT_NAN = frozenset({"dist_resistance_pct", "dist_support_pct"})
HTF4H_COLS: Tuple[str, ...] = ("htf4h_ema21_slope", "htf4h_dist_ema21", "htf4h_dist_sma50", "htf4h_donchian_pos_20", "htf4h_adx_14", "vol_ratio_1h_4h")
HTF1D_COLS: Tuple[str, ...] = ("htf1d_ema21_slope", "htf1d_dist_ema21", "htf1d_donchian_pos_20", "htf1d_ret_5d", "vol_ratio_1h_1d")
BTC_CROSS_COLS: Tuple[str, ...] = ("btc_ret_lag1", "btc_ret_lag4", "btc_ret_lag24", "btc_vol_zscore_lag1", "sym_vs_btc_ret_6h", "sym_vs_btc_ret_24h")
FUND_VOL_COLS: Tuple[str, ...] = ("funding_zscore_72h", "funding_delta_24h", "vol_zscore_48h", "vol_ratio_1h_24h")
F1_EXTRA_COLS: Tuple[str, ...] = HTF4H_COLS + HTF1D_COLS + BTC_CROSS_COLS + FUND_VOL_COLS
CALIBRATOR_METHODS: Tuple[str, ...] = ("dir_eq_platt_v1", "isotonic_oof", "temp_scaling")
TARGET_SPECS: Dict[str, Dict[str, Any]] = {
    "T0_CTRL": {"mode": "barrier", "horizon": 5, "tp": 1.2, "sl": 1.2},
    "T1_ASYM_12H": {"mode": "barrier", "horizon": 12, "tp": 2.0, "sl": 1.0},
    "T2_SWING_24H": {"mode": "barrier", "horizon": 24, "tp": 2.5, "sl": 1.2},
    "T3_NET_EDGE": {"mode": "net_edge", "horizon": 18, "edge_thresh": 0.0025},
}


def _safe_div(num: np.ndarray, den: np.ndarray, default: float = np.nan) -> np.ndarray:
    na, da = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    out = np.full(na.shape, default, dtype=np.float64)
    ok = np.isfinite(na) & np.isfinite(da) & (np.abs(da) > 1e-12)
    out[ok] = na[ok] / da[ok]
    return out


def _wilder_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_c = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    up_m, dn_m = high.diff(), -low.diff()
    pdm = pd.Series(np.where((up_m > dn_m) & (up_m > 0.0), up_m, 0.0), index=high.index)
    mdm = pd.Series(np.where((dn_m > up_m) & (dn_m > 0.0), dn_m, 0.0), index=high.index)
    alpha = 1.0 / float(period)
    tr_s = tr.ewm(alpha=alpha, min_periods=period, adjust=False).mean().replace(0.0, np.nan)
    pdi = 100.0 * pdm.ewm(alpha=alpha, min_periods=period, adjust=False).mean() / tr_s
    mdi = 100.0 * mdm.ewm(alpha=alpha, min_periods=period, adjust=False).mean() / tr_s
    dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0.0, np.nan)
    return dx.ewm(alpha=alpha, min_periods=period, adjust=False).mean()


def _resample_1h_to_closed_1d(df_1h: pd.DataFrame) -> pd.DataFrame:
    cols = ["timestamp", "open", "high", "low", "close", "volume"]
    if df_1h is None or df_1h.empty:
        return pd.DataFrame(columns=cols)
    work = df_1h[cols].copy()
    for c in cols:
        work[c] = pd.to_numeric(work[c], errors="coerce")
    work = work.dropna(subset=["timestamp", "open", "high", "low", "close"]).copy()
    if work.empty:
        return pd.DataFrame(columns=cols)
    work["timestamp"] = work["timestamp"].astype(np.int64)
    work = work.sort_values("timestamp").drop_duplicates("timestamp", keep="first")
    work["bucket"] = (work["timestamp"] // DAY) * DAY
    agg = (
        work.groupby("bucket", sort=True, as_index=False)
        .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
             close=("close", "last"), volume=("volume", "sum"), cnt=("close", "count"))
        .rename(columns={"bucket": "timestamp"})
    )
    agg = agg[agg["cnt"] >= 24].drop(columns=["cnt"]).reset_index(drop=True)
    if not agg.empty:
        agg["timestamp"] = agg["timestamp"].astype(np.int64)
    return agg


def _align_htf_bars(df_htf: pd.DataFrame, bar_ms: int, ts_1h: np.ndarray, vol_1h: np.ndarray, is_4h: bool) -> Dict[str, np.ndarray]:
    """Align strictly prior closed HTF bars (shift(1) post-resample + close_ts <= bar1h_open_ts)."""
    cols = HTF4H_COLS if is_4h else HTF1D_COLS
    out = {c: np.full(len(ts_1h), np.nan, dtype=np.float64) for c in cols}
    if df_htf.empty:
        return out
    ch, hh, lh, vh = df_htf["close"].astype(float), df_htf["high"].astype(float), df_htf["low"].astype(float), df_htf["volume"].astype(float)
    ema21 = ch.ewm(span=21, adjust=False).mean()
    hi20, lo20 = hh.rolling(20, min_periods=20).max(), lh.rolling(20, min_periods=20).min()
    don20 = pd.Series(_safe_div((ch - lo20).to_numpy(float), (hi20 - lo20).to_numpy(float), 0.5), index=df_htf.index)
    hrs = 4.0 if is_4h else 24.0
    series_map: Dict[str, np.ndarray] = {
        ("htf4h_ema21_slope" if is_4h else "htf1d_ema21_slope"): ema21.pct_change(1).shift(1).to_numpy(float),
        ("htf4h_dist_ema21" if is_4h else "htf1d_dist_ema21"): pd.Series(_safe_div((ch - ema21).to_numpy(float), ema21.to_numpy(float)), index=df_htf.index).shift(1).to_numpy(float),
        ("htf4h_donchian_pos_20" if is_4h else "htf1d_donchian_pos_20"): don20.shift(1).to_numpy(float),
    }
    if is_4h:
        sma50 = ch.rolling(50, min_periods=50).mean()
        series_map["htf4h_dist_sma50"] = pd.Series(_safe_div((ch - sma50).to_numpy(float), sma50.to_numpy(float)), index=df_htf.index).shift(1).to_numpy(float)
        series_map["htf4h_adx_14"] = _wilder_adx(hh, lh, ch, 14).shift(1).to_numpy(float)
    else:
        series_map["htf1d_ret_5d"] = ch.pct_change(5).shift(1).to_numpy(float)
    v_avg = (vh / hrs).shift(1).to_numpy(float)

    close_ts = df_htf["timestamp"].to_numpy(np.int64) + int(bar_ms)
    pos = np.searchsorted(close_ts, ts_1h, side="right") - 1
    valid, ps = pos >= 0, np.maximum(pos, 0)
    if np.any(valid):
        assert np.all(close_ts[pos[valid]] <= ts_1h[valid]), "HTF causal alignment violated"
    for k, arr in series_map.items():
        out[k] = np.where(valid, arr[ps], np.nan)
    out["vol_ratio_1h_4h" if is_4h else "vol_ratio_1h_1d"] = _safe_div(vol_1h, np.where(valid, v_avg[ps], np.nan))
    return out


def _align_btc_cross_causal(df_1h: pd.DataFrame, ts_1h: np.ndarray, btc_df: pd.DataFrame) -> Dict[str, np.ndarray]:
    out = {c: np.full(len(ts_1h), np.nan, dtype=np.float64) for c in BTC_CROSS_COLS}
    if btc_df is None or btc_df.empty:
        return out
    bw = btc_df[["timestamp", "close", "volume"]].copy()
    for c in ("timestamp", "close", "volume"):
        bw[c] = pd.to_numeric(bw[c], errors="coerce")
    bw = bw.dropna(subset=["timestamp", "close"]).sort_values("timestamp").drop_duplicates("timestamp", keep="first")
    if bw.empty:
        return out
    btc_ts = bw["timestamp"].to_numpy(np.int64)
    bc, bv = bw["close"].astype(float), bw["volume"].astype(float)
    b_r1, b_r4 = bc.pct_change(1).to_numpy(float), bc.pct_change(4).to_numpy(float)
    b_r6, b_r24 = bc.pct_change(6).to_numpy(float), bc.pct_change(24).to_numpy(float)
    b_vz = _safe_div((bv - bv.rolling(48, min_periods=12).mean()).to_numpy(float), bv.rolling(48, min_periods=12).std(ddof=0).to_numpy(float), 0.0)

    pos = np.searchsorted(btc_ts, ts_1h - B1H, side="right") - 1
    valid, ps = pos >= 0, np.maximum(pos, 0)
    if np.any(valid):
        assert np.all(btc_ts[pos[valid]] <= ts_1h[valid] - B1H), "BTC >=1h lag violated"
    out["btc_ret_lag1"] = np.where(valid, b_r1[ps], np.nan)
    out["btc_ret_lag4"] = np.where(valid, b_r4[ps], np.nan)
    out["btc_ret_lag24"] = np.where(valid, b_r24[ps], np.nan)
    out["btc_vol_zscore_lag1"] = np.where(valid, b_vz[ps], np.nan)
    sc = pd.Series(df_1h["close"].astype(float).to_numpy(float))
    out["sym_vs_btc_ret_6h"] = sc.pct_change(6).to_numpy(float) - np.where(valid, b_r6[ps], np.nan)
    out["sym_vs_btc_ret_24h"] = sc.pct_change(24).to_numpy(float) - out["btc_ret_lag24"]
    return out


def _align_funding_and_vol_causal(
    ts_1h: np.ndarray, vol_1h: np.ndarray, funding_tuple: Optional[Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, np.ndarray]:
    n = len(ts_1h)
    vs = pd.Series(vol_1h, dtype=float)
    out = {
        "funding_zscore_72h": np.zeros(n, dtype=np.float64),
        "funding_delta_24h": np.zeros(n, dtype=np.float64),
        "vol_zscore_48h": _safe_div((vs - vs.rolling(48, min_periods=12).mean()).to_numpy(float), vs.rolling(48, min_periods=12).std(ddof=0).to_numpy(float), 0.0),
        "vol_ratio_1h_24h": _safe_div(vol_1h, vs.rolling(24, min_periods=6).mean().to_numpy(float)),
    }
    if funding_tuple is not None and len(funding_tuple[0]) > 0:
        f_ts = np.asarray(funding_tuple[0], dtype=np.int64)
        ord_i = np.argsort(f_ts, kind="mergesort")
        f_ts = f_ts[ord_i]
        f_val = pd.Series(np.asarray(funding_tuple[1], dtype=np.float64)[ord_i])
        fm9, fs9 = f_val.rolling(9, min_periods=3).mean(), f_val.rolling(9, min_periods=3).std(ddof=0).to_numpy(float)
        fz = _safe_div((f_val - fm9).to_numpy(float), fs9, 0.0)
        fd24 = (f_val - f_val.shift(3)).fillna(0.0).to_numpy(float)
        pos = np.searchsorted(f_ts, ts_1h, side="right") - 1
        valid, ps = pos >= 0, np.maximum(pos, 0)
        if np.any(valid):
            assert np.all(f_ts[pos[valid]] <= ts_1h[valid]), "funding causal alignment violated"
        out["funding_zscore_72h"] = np.where(valid, np.nan_to_num(fz[ps], nan=0.0), 0.0)
        out["funding_delta_24h"] = np.where(valid, np.nan_to_num(fd24[ps], nan=0.0), 0.0)
    return out


def build_f1_mtf_cross_features(
    df: pd.DataFrame,
    btc_df: pd.DataFrame,
    funding_tuple: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> pd.DataFrame:
    """Build 54 stationary zero-lookahead F1_MTF_CROSS features (33 F0 + 21 MTF/BTC/Funding)."""
    work = df.sort_values("timestamp").reset_index(drop=True).copy()
    dff = FeatureEngineer().compute_all_features(work, drop_na=False)
    for lvl_c, dst_c in (("nearest_bsl", "dist_resistance_pct"), ("nearest_ssl", "dist_support_pct")):
        if lvl_c in dff.columns and dst_c in dff.columns:
            dff.loc[dff[lvl_c].isna() | (dff[lvl_c] <= 0.0), dst_c] = np.nan

    ts_1h = dff["timestamp"].to_numpy(np.int64)
    vol_1h = pd.to_numeric(dff["volume"], errors="coerce").to_numpy(dtype=np.float64)
    extra: Dict[str, np.ndarray] = {}
    extra.update(_align_htf_bars(resample_1h_to_closed_4h(work), SWING_4H_BAR_MS, ts_1h, vol_1h, is_4h=True))
    extra.update(_align_htf_bars(_resample_1h_to_closed_1d(work), DAY, ts_1h, vol_1h, is_4h=False))
    extra.update(_align_btc_cross_causal(work, ts_1h, btc_df))
    extra.update(_align_funding_and_vol_causal(ts_1h, vol_1h, funding_tuple))
    for col, arr in extra.items():
        dff[col] = np.where(np.isfinite(arr), arr, np.nan)
    return dff


def get_f1_feature_columns(df: pd.DataFrame) -> List[str]:
    """Return exact 54 F1_MTF_CROSS feature names in deterministic order."""
    f0 = [c for c in df.select_dtypes(include=["number"]).columns if c not in F0_NON_STAT and c not in F1_EXTRA_COLS]
    if len(f0) != 33 or "funding_rate" in f0 or "funding_zscore" in f0:
        raise RuntimeError(f"F0 base contract violated ({len(f0)}): {f0}")
    cols = f0 + list(F1_EXTRA_COLS)
    if len(cols) != 54 or any(c not in df.columns for c in cols):
        raise RuntimeError(f"F1_MTF_CROSS contract violated: len={len(cols)}")
    return cols


def verify_zero_lookahead_f1(
    df: pd.DataFrame,
    btc_df: pd.DataFrame,
    funding_tuple: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    probe_idx: Optional[int] = None,
) -> float:
    """Perturb all rows > t and return max abs diff on all 54 F1 features at <= t (must be 0.0)."""
    base = build_f1_mtf_cross_features(df, btc_df, funding_tuple)
    fcols = get_f1_feature_columns(base)
    cutoff_ts = int(base["timestamp"].iloc[int(probe_idx) if probe_idx is not None else int(len(df) * 0.7)])
    df_p, btc_p = df.copy(), btc_df.copy()
    for frame, mult, add in ((df_p, 1.43, 17.0), (btc_p, 0.71, 29.0)):
        msk = frame["timestamp"].to_numpy(np.int64) > cutoff_ts
        for col in ("open", "high", "low", "close", "volume"):
            frame.loc[msk, col] = frame.loc[msk, col].astype(float) * mult + add
    f_p = funding_tuple
    if funding_tuple is not None and len(funding_tuple[0]) > 0:
        fts, fv = np.asarray(funding_tuple[0], dtype=np.int64).copy(), np.asarray(funding_tuple[1], dtype=np.float64).copy()
        fv[fts > cutoff_ts] = fv[fts > cutoff_ts] * -3.0 + 0.005
        f_p = (fts, fv)

    pert = build_f1_mtf_cross_features(df_p, btc_p, f_p)
    le_mask = base["timestamp"].to_numpy(np.int64) <= cutoff_ts
    max_diff = 0.0
    for c in fcols:
        a, b = base.loc[le_mask, c].to_numpy(np.float64), pert.loc[le_mask, c].to_numpy(np.float64)
        na_a, na_b = np.isnan(a), np.isnan(b)
        if not np.array_equal(na_a, na_b):
            return float("inf")
        if np.any(~na_a):
            max_diff = max(max_diff, float(np.max(np.abs(a[~na_a] - b[~na_a]))))
    return max_diff


def _sum_funding_8h(ts_arr: np.ndarray, i: int, exit_off: int, ftuple: Optional[Tuple[np.ndarray, np.ndarray]]) -> float:
    if ftuple is None or len(ftuple[0]) == 0 or exit_off < 8:
        return 0.0
    return float(sum(lookup_funding(ftuple, int(ts_arr[i + m]) + B1H) for m in range(8, exit_off + 1, 8)))


def create_symmetric_cost_aware_labels(
    df: pd.DataFrame,
    target_spec: Union[str, Dict[str, Any]],
    funding_tuple: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    cost_rt: float = 0.0016,
) -> Dict[str, Any]:
    """Symmetric cost-aware target generator (zero artificial SELL skew, forward NumPy scan)."""
    spec = TARGET_SPECS[target_spec] if isinstance(target_spec, str) else dict(target_spec)
    horizon, mode = int(spec["horizon"]), str(spec.get("mode", "barrier"))
    n = len(df)
    y = np.full(n, np.nan, dtype=np.float64)
    exit_off = np.zeros(n, dtype=np.int64)
    fwd_long, fwd_short = np.full(n, np.nan, dtype=np.float64), np.full(n, np.nan, dtype=np.float64)
    ts_arr = df["timestamp"].to_numpy(np.int64)
    closes, highs, lows = df["close"].to_numpy(np.float64), df["high"].to_numpy(np.float64), df["low"].to_numpy(np.float64)
    atrs = df["atr_14"].to_numpy(np.float64) if "atr_14" in df.columns else (closes * 0.01)
    half_c = 0.5 * float(cost_rt)

    if mode == "net_edge":
        eth = float(spec.get("edge_thresh", 0.0025))
        for i in range(max(0, n - horizon)):
            if int(ts_arr[i + horizon] - ts_arr[i]) > (horizon + 2) * B1H:
                continue
            p0, p1 = closes[i], closes[i + horizon]
            if not (np.isfinite(p0) and np.isfinite(p1) and p0 > 0.0 and p1 > 0.0):
                continue
            c_fee = half_c * (1.0 + p1 / p0)
            f_sum = _sum_funding_8h(ts_arr, i, horizon, funding_tuple)
            l_net, s_net = (p1 - p0) / p0 - c_fee - f_sum, (p0 - p1) / p0 - c_fee + f_sum
            fwd_long[i], fwd_short[i], exit_off[i] = l_net, s_net, horizon
            y[i] = 1.0 if (l_net > eth and l_net > s_net) else (2.0 if (s_net > eth and s_net > l_net) else 0.0)
    else:
        tp_m, sl_m = float(spec["tp"]), float(spec["sl"])
        for i in range(max(0, n - horizon)):
            if int(ts_arr[i + horizon] - ts_arr[i]) > (horizon + 2) * B1H:
                continue
            p0 = closes[i]
            if not (np.isfinite(p0) and p0 > 0.0):
                continue
            atr = atrs[i] if (np.isfinite(atrs[i]) and atrs[i] > 0.0) else (p0 * 0.01)
            l_tp, l_sl, s_tp, s_sl = p0 + tp_m * atr, p0 - sl_m * atr, p0 - tp_m * atr, p0 + sl_m * atr
            wh, wl = highs[i + 1 : i + horizon + 1], lows[i + 1 : i + horizon + 1]
            hl_tp, hl_sl = wh >= l_tp, wl <= l_sl
            k_ltp = (int(np.argmax(hl_tp)) + 1) if np.any(hl_tp) else None
            k_lsl = (int(np.argmax(hl_sl)) + 1) if np.any(hl_sl) else None
            l_win = (k_ltp is not None) and (k_lsl is None or k_ltp < k_lsl)

            hs_tp, hs_sl = wl <= s_tp, wh >= s_sl
            k_stp = (int(np.argmax(hs_tp)) + 1) if np.any(hs_tp) else None
            k_ssl = (int(np.argmax(hs_sl)) + 1) if np.any(hs_sl) else None
            s_win = (k_stp is not None) and (k_ssl is None or k_stp < k_ssl)

            off_l, px_l = (int(k_ltp), l_tp) if l_win else ((int(k_lsl), l_sl) if k_lsl is not None else (horizon, closes[i + horizon]))
            off_s, px_s = (int(k_stp), s_tp) if s_win else ((int(k_ssl), s_sl) if k_ssl is not None else (horizon, closes[i + horizon]))
            fl, fs = _sum_funding_8h(ts_arr, i, off_l, funding_tuple), _sum_funding_8h(ts_arr, i, off_s, funding_tuple)
            fwd_long[i] = (px_l - p0) / p0 - half_c * (1.0 + px_l / p0) - fl
            fwd_short[i] = (p0 - px_s) / p0 - half_c * (1.0 + px_s / p0) + fs
            if l_win and not s_win:
                y[i], exit_off[i] = 1.0, int(k_ltp)
            elif s_win and not l_win:
                y[i], exit_off[i] = 2.0, int(k_stp)
            else:
                y[i], exit_off[i] = 0.0, horizon

    return {"labels": pd.Series(y, index=df.index, name="target"), "exit_offsets_bars": exit_off, "fwd_net_long": fwd_long, "fwd_net_short": fwd_short}


def _norm_proba(raw_p: np.ndarray, n_classes: int = 3) -> np.ndarray:
    arr = np.clip(np.nan_to_num(np.asarray(raw_p, dtype=np.float64), nan=1.0 / max(n_classes, 1), posinf=1.0, neginf=1e-7), 1e-7, 1.0)
    rs = arr.sum(axis=1, keepdims=True)
    return arr / np.where(rs > 0.0, rs, 1.0)


class OOFProbabilityCalibrator:
    """Array-level multiclass calibrator supporting dir_eq_platt_v1, isotonic_oof, and temp_scaling."""

    def __init__(self, method: str = "dir_eq_platt_v1"):
        if method not in CALIBRATOR_METHODS:
            raise ValueError(f"Unsupported calibrator: {method!r}")
        self.method = method
        self.classes_ = np.array([0, 1, 2], dtype=int)
        self.calibrators_: List[Optional[Any]] = []
        self.temperature_: float = 1.0

    @staticmethod
    def _to_logit(p: np.ndarray) -> np.ndarray:
        c = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        return np.log(c / (1.0 - c)).reshape(-1, 1)

    @staticmethod
    def _temp_transform(raw_p: np.ndarray, temp: float) -> np.ndarray:
        logits = np.log(np.clip(np.asarray(raw_p, dtype=np.float64), 1e-7, 1.0)) / max(float(temp), 1e-3)
        ex = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return _norm_proba(ex / np.sum(ex, axis=1, keepdims=True), raw_p.shape[1])

    def fit(self, raw_proba: np.ndarray, y_true: np.ndarray) -> "OOFProbabilityCalibrator":
        rp, ya = _norm_proba(raw_proba, 3), np.asarray(y_true, dtype=int)
        self.calibrators_ = []
        if self.method == "temp_scaling":
            if len(ya) >= 10 and len(np.unique(ya)) >= 2:
                res = minimize_scalar(lambda t: float(log_loss(ya, self._temp_transform(rp, t), labels=[0, 1, 2])), bounds=(0.05, 10.0), method="bounded")
                self.temperature_ = float(res.x) if res.success else 1.0
            else:
                self.temperature_ = 1.0
            return self
        sw = None
        if self.method == "dir_eq_platt_v1":
            nb, ns = int(np.sum(ya == 1)), int(np.sum(ya == 2))
            if nb > 0 and ns > 0:
                sw, mid = np.ones(len(ya), dtype=np.float64), 0.5 * float(nb + ns)
                sw[ya == 1], sw[ya == 2] = mid / float(nb), mid / float(ns)
        for ci, cv in enumerate(self.classes_):
            yb = (ya == cv).astype(int)
            if len(ya) < 5 or len(np.unique(yb)) < 2:
                self.calibrators_.append(None)
                continue
            if self.method == "dir_eq_platt_v1":
                cal = LogisticRegression(C=1.0, max_iter=500)
                cal.fit(self._to_logit(rp[:, ci]), yb, sample_weight=sw)
            else:
                cal = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                cal.fit(np.clip(rp[:, ci], 0.0, 1.0), yb)
            self.calibrators_.append(cal)
        return self

    def transform(self, raw_proba: np.ndarray) -> np.ndarray:
        rp = _norm_proba(raw_proba, 3)
        if self.method == "temp_scaling":
            return self._temp_transform(rp, self.temperature_)
        if not self.calibrators_:
            return rp
        out = np.empty_like(rp)
        for ci in range(rp.shape[1]):
            cal = self.calibrators_[ci] if ci < len(self.calibrators_) else None
            if cal is None:
                out[:, ci] = rp[:, ci]
            elif self.method == "dir_eq_platt_v1":
                out[:, ci] = cal.predict_proba(self._to_logit(rp[:, ci]))[:, 1]
            else:
                out[:, ci] = cal.predict(np.clip(rp[:, ci], 0.0, 1.0))
        return _norm_proba(out, rp.shape[1])


class S12CalibratedModel:
    """Picklable calibrated model wrapper compatible with _DefaultMLEnsemble."""

    def __init__(self, base_estimator: Any, calibrator: Union[str, OOFProbabilityCalibrator] = "dir_eq_platt_v1"):
        self.base_estimator = base_estimator
        self.calibrator_ = OOFProbabilityCalibrator(calibrator) if isinstance(calibrator, str) else calibrator
        self.calibration_method = self.calibrator_.method
        self.calibration_schema = self.calibrator_.method
        self.classes_ = np.asarray(getattr(base_estimator, "classes_", [0, 1, 2]))

    @property
    def feature_names_in_(self) -> np.ndarray:
        if hasattr(self.base_estimator, "feature_names_in_"):
            return getattr(self.base_estimator, "feature_names_in_")
        raise AttributeError("base_estimator has no feature_names_in_")

    def fit(self, X_cal: Any, y_cal: Any) -> "S12CalibratedModel":
        self.calibrator_.fit(np.asarray(self.base_estimator.predict_proba(X_cal), dtype=np.float64), np.asarray(y_cal, dtype=int))
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        raw_p = np.asarray(self.base_estimator.predict_proba(X), dtype=np.float64)
        return self.calibrator_.transform(raw_p.reshape(1, -1) if raw_p.ndim == 1 else raw_p)

    def predict(self, X: Any) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def select_threshold_oof(
    oof_proba: np.ndarray,
    fwd_net_long: np.ndarray,
    fwd_net_short: np.ndarray,
    timestamps: Optional[np.ndarray] = None,
    min_trades: int = 30,
    max_skew: float = 2.5,
) -> Dict[str, Any]:
    """Select (thr, margin) strictly on inner OOF predictions & forward net returns."""
    p = _norm_proba(oof_proba, 3)
    fl, fs = np.asarray(fwd_net_long, dtype=np.float64), np.asarray(fwd_net_short, dtype=np.float64)
    ok = np.isfinite(fl) & np.isfinite(fs)
    ph, pb, ps, fl_ok, fs_ok = p[ok, 0], p[ok, 1], p[ok, 2], fl[ok], fs[ok]
    ts_ok = np.asarray(timestamps, dtype=np.int64)[ok] if timestamps is not None else None
    best_pos, best_any, n_grid = None, None, 0

    for thr in (0.32, 0.35, 0.38, 0.40, 0.42, 0.45, 0.48, 0.50, 0.52, 0.55):
        for margin in (0.04, 0.06, 0.08, 0.10, 0.12):
            m_b = (pb >= thr) & ((pb - ps) >= margin)
            m_s = (ps >= thr) & ((ps - pb) >= margin)
            nb, ns = int(m_b.sum()), int(m_s.sum())
            nt = nb + ns
            if nt == 0:
                continue
            n_grid += 1
            skew = (max(nb, ns) / min(nb, ns)) if min(nb, ns) > 0 else 999.0
            rets = np.concatenate([fl_ok[m_b], fs_ok[m_s]])
            exp = float(np.mean(rets))
            gp, gl = float(rets[rets > 0.0].sum()), float(np.abs(rets[rets <= 0.0].sum()))
            pf = (gp / gl) if gl > 0.0 else (999.0 if gp > 0.0 else 0.0)
            if ts_ok is not None:
                d_df = pd.DataFrame({"d": np.concatenate([ts_ok[m_b], ts_ok[m_s]]) // DAY, "r": rets}).groupby("d")["r"].mean()
                sh = float(d_df.mean() / d_df.std(ddof=1) * np.sqrt(365.0)) if len(d_df) >= 5 and d_df.std(ddof=1) > 1e-12 else 0.0
            else:
                sh = float(np.mean(rets) / np.std(rets, ddof=1) * np.sqrt(252.0)) if nt >= 5 and np.std(rets, ddof=1) > 1e-12 else 0.0
            row = {
                "thr": float(thr), "margin": float(margin), "n_trades": nt, "n_long": nb, "n_short": ns,
                "skew": round(float(skew), 4), "expectancy_net": round(exp, 6), "pf": round(float(pf), 4),
                "sharpe_oof": round(float(sh), 4), "wr_pct": round(100.0 * float((rets > 0.0).mean()), 2),
            }
            if nt >= min_trades and nb >= 5 and ns >= 5 and skew <= max_skew:
                if best_any is None or (row["sharpe_oof"], row["expectancy_net"]) > (best_any["sharpe_oof"], best_any["expectancy_net"]):
                    best_any = row
                if exp > 0.0 and (best_pos is None or (row["sharpe_oof"], row["expectancy_net"]) > (best_pos["sharpe_oof"], best_pos["expectancy_net"])):
                    best_pos = row

    chosen = best_pos or best_any or {"thr": 0.45, "margin": 0.06, "n_trades": 0, "n_long": 0, "n_short": 0, "skew": 0.0, "expectancy_net": 0.0, "pf": 0.0, "sharpe_oof": 0.0, "wr_pct": 0.0, "fallback": True}
    return {"selected": chosen, "n_grid_evaluated": n_grid}
