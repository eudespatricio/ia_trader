"""Two-Stage Meta-Labeling ML Architecture (`ml_two_stage.py`).
López de Prado Stage-1 directional first-touch labeling (UP/DOWN without HOLD), asymmetric R:R
Triple-Barrier meta-labeling (SL-first + fees), uniqueness weights, purged OOF Stage-2 + calibration."""

from __future__ import annotations
import inspect, math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
import model_trainer as _mt

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
    _LGB_HAS_EVAL_XY = "eval_X" in inspect.signature(lgb.LGBMClassifier.fit).parameters
except ImportError:
    HAS_LIGHTGBM, _LGB_HAS_EVAL_XY = False, False

_NATIVE_NAN_COLS = frozenset({"dist_resistance_pct", "dist_support_pct"})


def _stage1_labels_and_offsets(df: pd.DataFrame, horizon: int = 12, move_atr: float = 1.0, atr_col: str = "atr_14") -> Tuple[np.ndarray, np.ndarray]:
    n, h = len(df), max(1, int(horizon))
    labels, offsets = np.full(n, np.nan, dtype=np.float64), np.full(n, h, dtype=np.int64)
    if n <= h:
        return labels, offsets
    closes = pd.to_numeric(df["close"], errors="coerce").to_numpy(np.float64)
    highs, lows = pd.to_numeric(df["high"], errors="coerce").to_numpy(np.float64), pd.to_numeric(df["low"], errors="coerce").to_numpy(np.float64)
    atrs = pd.to_numeric(df[atr_col], errors="coerce").to_numpy(np.float64) if atr_col in df.columns else (closes * 0.01)
    for i in range(n - h):
        p0 = closes[i]
        if not (math.isfinite(p0) and p0 > 0.0):
            continue
        atr = atrs[i] if (math.isfinite(atrs[i]) and atrs[i] > 0.0) else (p0 * 0.01)
        up_lvl, dn_lvl = p0 + float(move_atr) * atr, p0 - float(move_atr) * atr
        hit_up, hit_dn = None, None
        for k in range(i + 1, i + h + 1):
            if hit_up is None and highs[k] >= up_lvl:
                hit_up = k
            if hit_dn is None and lows[k] <= dn_lvl:
                hit_dn = k
            if hit_up is not None and hit_dn is not None:
                break
        if hit_up is not None and (hit_dn is None or hit_up < hit_dn):
            labels[i], offsets[i] = 1.0, hit_up - i
        elif hit_dn is not None and (hit_up is None or hit_dn < hit_up):
            labels[i], offsets[i] = 0.0, hit_dn - i
    return labels, offsets


def create_stage1_direction_labels(df: pd.DataFrame, horizon: int = 12, move_atr: float = 1.0, atr_col: str = "atr_14") -> pd.Series:
    """First-touch symmetric `±move_atr*ATR` over `1..horizon`: UP=1.0, DOWN=0.0, tie/neither/tail=NaN."""
    labels, _ = _stage1_labels_and_offsets(df, horizon=horizon, move_atr=move_atr, atr_col=atr_col)
    return pd.Series(labels, index=df.index, name="stage1_dir", dtype=np.float64)


def create_asymmetric_meta_labels(
    df: pd.DataFrame, sides: Union[pd.Series, np.ndarray, Sequence[float]],
    horizon: int = 12, tp_mult: float = 2.0, sl_mult: float = 1.0,
    round_trip_cost_pct: float = 0.0010, atr_col: str = "atr_14",
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Asymmetric Triple-Barrier meta-labels given Stage-1 `sides` (+1/-1), conservative SL-before-TP."""
    n, h = len(df), max(1, int(horizon))
    y_meta, net_r, offs = np.full(n, np.nan, dtype=np.float64), np.full(n, np.nan, dtype=np.float64), np.full(n, h, dtype=np.int64)
    if n <= h:
        return pd.Series(y_meta, index=df.index), pd.Series(net_r, index=df.index), pd.Series(offs, index=df.index)
    sides_arr, closes = np.asarray(sides, dtype=np.float64), pd.to_numeric(df["close"], errors="coerce").to_numpy(np.float64)
    highs, lows = pd.to_numeric(df["high"], errors="coerce").to_numpy(np.float64), pd.to_numeric(df["low"], errors="coerce").to_numpy(np.float64)
    atrs = pd.to_numeric(df[atr_col], errors="coerce").to_numpy(np.float64) if atr_col in df.columns else (closes * 0.01)
    tp_m, sl_m, cost_pct = float(tp_mult), max(float(sl_mult), 1e-8), float(round_trip_cost_pct)
    rr_tp = tp_m / sl_m
    for i in range(n - h):
        sv, p0 = sides_arr[i], closes[i]
        if not (math.isfinite(sv) and sv != 0.0 and math.isfinite(p0) and p0 > 0.0):
            continue
        sgn = 1.0 if sv > 0.0 else -1.0
        atr = atrs[i] if (math.isfinite(atrs[i]) and atrs[i] > 0.0) else (p0 * 0.01)
        risk_dist = sl_m * atr
        fee_r, tp_px, sl_px = (cost_pct * p0) / risk_dist, p0 + sgn * tp_m * atr, p0 - sgn * risk_dist
        r_out, off_out = None, h
        for k in range(i + 1, i + h + 1):
            if (lows[k] <= sl_px) if sgn > 0.0 else (highs[k] >= sl_px):
                r_out, off_out = -1.0 - fee_r, k - i
                break
            if (highs[k] >= tp_px) if sgn > 0.0 else (lows[k] <= tp_px):
                r_out, off_out = rr_tp - fee_r, k - i
                break
        if r_out is None:
            r_out, off_out = (sgn * (closes[i + h] - p0) / risk_dist) - fee_r, h
        net_r[i], y_meta[i], offs[i] = r_out, (1.0 if r_out > 0.0 else 0.0), off_out
    return pd.Series(y_meta, index=df.index, dtype=np.float64), pd.Series(net_r, index=df.index, dtype=np.float64), pd.Series(offs, index=df.index, dtype=np.int64)


def compute_sample_uniqueness_weights(exit_offsets: Sequence[Union[int, float]], group_ids: Optional[Sequence[Any]] = None) -> np.ndarray:
    """Compute López de Prado forward-span uniqueness weights `u_i = mean(1 / c_t)` normalized to mean 1.0."""
    offs_raw = np.asarray(exit_offsets, dtype=np.float64)
    n = len(offs_raw)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    raw_u = np.ones(n, dtype=np.float64)
    if group_ids is None:
        groups = [np.arange(n, dtype=np.int64)]
    else:
        g_arr = np.asarray(group_ids)
        if len(g_arr) != n:
            raise ValueError(f"group_ids length ({len(g_arr)}) != exit_offsets length ({n})")
        seen: Dict[Any, List[int]] = {}
        for idx, gv in enumerate(g_arr.tolist()):
            seen.setdefault(gv, []).append(idx)
        groups = [np.asarray(ix, dtype=np.int64) for ix in seen.values()]
    for g_idx in groups:
        g_len = len(g_idx)
        if g_len <= 1:
            raw_u[g_idx] = 1.0
            continue
        spans = np.maximum(1, np.where(np.isfinite(offs_raw[g_idx]) & (offs_raw[g_idx] >= 1.0), np.rint(offs_raw[g_idx]).astype(np.int64), 1))
        starts, ends = np.arange(g_len, dtype=np.int64), np.minimum(g_len, np.arange(g_len, dtype=np.int64) + spans)
        diff = np.zeros(g_len + 1, dtype=np.float64)
        np.add.at(diff, starts, 1.0)
        np.add.at(diff, ends, -1.0)
        pref_inv = np.concatenate(([0.0], np.cumsum(1.0 / np.maximum(1.0, np.cumsum(diff[:-1])))))
        raw_u[g_idx] = (pref_inv[ends] - pref_inv[starts]) / np.maximum(1, ends - starts)
    mean_u = float(np.mean(raw_u))
    return (raw_u / mean_u) if mean_u > 1e-12 else np.ones(n, dtype=np.float64)


def compute_brier_skill_score(y_true_bin: Sequence[float], y_proba_bin: Sequence[float], ref_rate: Optional[float] = None) -> float:
    """Compute `1.0 - BS / BS_ref`, returning `0.0` when `BS_ref <= 1e-12` or empty."""
    y, p = np.asarray(y_true_bin, dtype=np.float64), np.clip(np.asarray(y_proba_bin, dtype=np.float64), 0.0, 1.0)
    mask = np.isfinite(y) & np.isfinite(p)
    if not np.any(mask):
        return 0.0
    y, p = y[mask], p[mask]
    r = float(np.mean(y)) if ref_rate is None else float(ref_rate)
    bs, bs_ref = float(np.mean((p - y) ** 2)), float(np.mean((r - y) ** 2))
    return 0.0 if bs_ref <= 1e-12 else float(1.0 - (bs / bs_ref))


def fractional_kelly_size(p_meta: float, rr_ratio: float, kelly_fraction: float = 0.25, max_scale: float = 1.0) -> float:
    """Fractional Kelly scale `clip(kelly_fraction * max(0, (p*(b+1)-1)/b), 0, max_scale)`."""
    if not (math.isfinite(p_meta) and math.isfinite(rr_ratio) and rr_ratio > 0.0 and max_scale > 0.0):
        return 0.0
    return float(np.clip(float(kelly_fraction) * max(0.0, (float(p_meta) * (float(rr_ratio) + 1.0) - 1.0) / float(rr_ratio)), 0.0, float(max_scale)))


def _compute_binary_ece(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> float:
    if len(y_true) == 0:
        return 0.0
    edges, ece, n_tot = np.linspace(0.0, 1.0, max(1, int(n_bins)) + 1), 0.0, float(len(y_true))
    for b in range(len(edges) - 1):
        lo, hi = edges[b], edges[b + 1]
        m = ((y_proba >= lo) & (y_proba <= hi)) if b == 0 else ((y_proba > lo) & (y_proba <= hi))
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n_tot) * abs(float(np.mean(y_true[m])) - float(np.mean(y_proba[m])))
    return float(ece)


class _BinaryMetaCalibrator:
    """Picklable top-level OOF calibrator supporting `'isotonic'`, `'temperature'`, `'platt'`, `'none'`."""

    def __init__(self, method: str = "isotonic"):
        m = str(method or "isotonic").strip().lower()
        if m not in ("isotonic", "temperature", "platt", "none"):
            raise ValueError(f"Unsupported calibration_method: {method!r}")
        self.method, self.iso_, self.platt_, self.temperature_, self.n_jobs = m, None, None, 1.0, 1

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        c = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        return np.log(c / (1.0 - c))

    def fit(self, raw_p: np.ndarray, y_bin: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> "_BinaryMetaCalibrator":
        p, y = np.clip(np.asarray(raw_p, dtype=np.float64), 1e-6, 1.0 - 1e-6), np.asarray(y_bin, dtype=np.int64)
        if self.method == "none" or len(y) < 12 or len(np.unique(y)) < 2:
            return self
        if self.method == "isotonic":
            self.iso_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            self.iso_.fit(p, y, sample_weight=sample_weight)
        elif self.method == "platt":
            self.platt_ = LogisticRegression(C=1.0, max_iter=500)
            self.platt_.fit(self._logit(p).reshape(-1, 1), y, sample_weight=sample_weight)
        else:
            logits, w = self._logit(p), (np.ones_like(p) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64))
            best_t, best_nll = 1.0, float("inf")
            for t_cand in np.geomspace(0.2, 8.0, 48):
                q = 1.0 / (1.0 + np.exp(-np.clip(logits / t_cand, -30.0, 30.0)))
                nll = float(-np.average(y * np.log(np.clip(q, 1e-7, 1.0)) + (1 - y) * np.log(np.clip(1.0 - q, 1e-7, 1.0)), weights=w))
                if nll < best_nll:
                    best_nll, best_t = nll, float(t_cand)
            self.temperature_ = best_t
        return self

    def transform(self, raw_p: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(raw_p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        if self.iso_ is not None:
            return np.clip(np.asarray(self.iso_.predict(p), dtype=np.float64), 0.0, 1.0)
        if self.platt_ is not None:
            return np.clip(self.platt_.predict_proba(self._logit(p).reshape(-1, 1))[:, 1], 0.0, 1.0)
        if self.method == "temperature" and self.temperature_ != 1.0:
            return np.clip(1.0 / (1.0 + np.exp(-np.clip(self._logit(p) / max(self.temperature_, 1e-3), -30.0, 30.0))), 0.0, 1.0)
        return p


def _grouped_stage1(df_ohlcv: pd.DataFrame, sym_arr: Optional[np.ndarray], horizon: int, move_atr: float) -> Tuple[np.ndarray, np.ndarray]:
    if sym_arr is None:
        return _stage1_labels_and_offsets(df_ohlcv, horizon=horizon, move_atr=move_atr)
    n = len(df_ohlcv)
    y_out, off_out = np.full(n, np.nan, dtype=np.float64), np.full(n, max(1, int(horizon)), dtype=np.int64)
    for sym in dict.fromkeys(sym_arr.tolist()):
        idx = np.flatnonzero(sym_arr == sym)
        y_out[idx], off_out[idx] = _stage1_labels_and_offsets(df_ohlcv.iloc[idx], horizon=horizon, move_atr=move_atr)
    return y_out, off_out


def _grouped_stage2(df_ohlcv: pd.DataFrame, sides: np.ndarray, sym_arr: Optional[np.ndarray], horizon: int, tp_mult: float, sl_mult: float, round_trip_cost_pct: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if sym_arr is None:
        ym, nr, of = create_asymmetric_meta_labels(df_ohlcv, sides, horizon=horizon, tp_mult=tp_mult, sl_mult=sl_mult, round_trip_cost_pct=round_trip_cost_pct)
        return ym.to_numpy(np.float64), nr.to_numpy(np.float64), of.to_numpy(np.int64)
    n = len(df_ohlcv)
    ym_out, nr_out, of_out = np.full(n, np.nan, dtype=np.float64), np.full(n, np.nan, dtype=np.float64), np.full(n, max(1, int(horizon)), dtype=np.int64)
    for sym in dict.fromkeys(sym_arr.tolist()):
        idx = np.flatnonzero(sym_arr == sym)
        ym, nr, of = create_asymmetric_meta_labels(df_ohlcv.iloc[idx], sides[idx], horizon=horizon, tp_mult=tp_mult, sl_mult=sl_mult, round_trip_cost_pct=round_trip_cost_pct)
        ym_out[idx], nr_out[idx], of_out[idx] = ym.to_numpy(np.float64), nr.to_numpy(np.float64), of.to_numpy(np.int64)
    return ym_out, nr_out, of_out


class TwoStageMetaModel:
    """Two-stage directional + asymmetric meta-labeling classifier with `[HOLD, BUY, SELL]` proba interface."""

    def __init__(self, model_type: str = "lgbm", calibration_method: str = "isotonic", tp_mult: float = 2.0, sl_mult: float = 1.0, meta_threshold: float = 0.50, kelly_fraction: float = 0.25, n_jobs: int = 4, random_state: int = 42):
        self.model_type, self.calibration_method = str(model_type or "lgbm").lower(), str(calibration_method or "isotonic").lower()
        self.tp_mult, self.sl_mult, self.meta_threshold, self.kelly_fraction = float(tp_mult), float(sl_mult), float(meta_threshold), float(kelly_fraction)
        self.n_jobs, self.random_state = int(n_jobs), int(random_state)
        self.classes_, self.feature_names_in_ = np.array([0, 1, 2]), np.array([], dtype=object)
        self.stage1_model: Optional[Any] = None
        self.stage2_model: Optional[Any] = None
        self.calibrator_: _BinaryMetaCalibrator = _BinaryMetaCalibrator(self.calibration_method)
        self._s1_constant_p, self._s2_constant_p = 0.5, 0.5

    def _is_lgbm(self) -> bool:
        return self.model_type == "lgbm" and HAS_LIGHTGBM

    def _build_binary_estimator(self, n_rows: int, seed_offset: int = 0) -> Any:
        eff_jobs = max(1, int(self.n_jobs))
        if self._is_lgbm():
            return lgb.LGBMClassifier(
                objective="binary", n_estimators=220, learning_rate=0.03, max_depth=4, num_leaves=15,
                min_child_samples=(100 if n_rows >= 500 else max(10, n_rows // 12)),
                colsample_bytree=0.6, subsample=0.7, subsample_freq=1, reg_alpha=1.0, reg_lambda=5.0,
                class_weight=None, n_jobs=min(eff_jobs, 8), random_state=self.random_state + seed_offset, verbosity=-1,
            )
        return RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=(50 if n_rows >= 500 else max(5, n_rows // 25)),
            max_features="sqrt", class_weight=None, n_jobs=eff_jobs, random_state=self.random_state + seed_offset,
        )

    def _coerce_frame(self, X: Any) -> pd.DataFrame:
        cols = [str(c) for c in self.feature_names_in_.tolist()]
        if isinstance(X, pd.DataFrame):
            df = X.reindex(columns=cols).copy() if cols else X.copy()
        elif isinstance(X, dict):
            keys = cols if cols else list(X.keys())
            df = pd.DataFrame([{k: X.get(k, np.nan if k in _NATIVE_NAN_COLS else 0.0) for k in keys}])
        elif isinstance(X, pd.Series) and any(isinstance(k, str) for k in X.index):
            row = X.to_dict()
            keys = cols if cols else list(row.keys())
            df = pd.DataFrame([{k: row.get(k, np.nan if k in _NATIVE_NAN_COLS else 0.0) for k in keys}])
        else:
            arr = np.asarray(X.to_numpy() if isinstance(X, pd.Series) else X, dtype=np.float64)
            arr = arr.reshape(1, -1) if arr.ndim == 1 else arr
            df = pd.DataFrame(arr, columns=cols if len(cols) == arr.shape[1] else [f"f{i}" for i in range(arr.shape[1])])
        keep_nan = self._is_lgbm()
        for c in df.columns:
            vals = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
            df[c] = np.where(np.isfinite(vals), vals, np.nan if (keep_nan and c in _NATIVE_NAN_COLS) else 0.0)
        return df

    @staticmethod
    def _purged_tail_split(idx_arr: np.ndarray, horizon: int, ts_arr: Optional[np.ndarray], eff_emb_ms: Optional[float], ratio: float = 0.82) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        s_idx = np.sort(np.asarray(idx_arr, dtype=np.int64))
        if len(s_idx) < 60:
            return None
        fit_i = s_idx[:max(1, int(len(s_idx) * ratio))]
        min_val = int(fit_i[-1]) + max(1, int(horizon))
        if ts_arr is not None and eff_emb_ms is not None:
            end_ts = float(ts_arr[fit_i[-1]])
            fit_i = s_idx[ts_arr[s_idx] <= end_ts]
            if len(fit_i) == 0:
                return None
            min_val = int(fit_i[-1]) + max(1, int(horizon))
            val_i = s_idx[(s_idx >= min_val) & (ts_arr[s_idx] >= end_ts + float(eff_emb_ms))]
        else:
            val_i = s_idx[s_idx >= min_val]
        return (fit_i, val_i) if (len(fit_i) >= 20 and len(val_i) >= 12) else None

    def _fit_binary(self, X_df: pd.DataFrame, y_bin: np.ndarray, weights: np.ndarray, idx_arr: np.ndarray, horizon: int, ts_arr: Optional[np.ndarray], eff_emb_ms: Optional[float], seed_offset: int = 0) -> Tuple[Any, float]:
        est = self._build_binary_estimator(len(idx_arr), seed_offset=seed_offset)
        y_sub = y_bin[idx_arr].astype(np.int64)
        p_mean = float(np.mean(y_sub)) if len(y_sub) > 0 else 0.5
        if len(y_sub) == 0 or len(np.unique(y_sub)) < 2:
            X_dummy = X_df.iloc[:2].fillna(0.0) if len(X_df) >= 2 else pd.DataFrame(np.zeros((2, X_df.shape[1])), columns=X_df.columns)
            est.fit(X_dummy, np.array([0, 1], dtype=np.int64))
            return est, p_mean
        if self._is_lgbm() and len(idx_arr) >= 180:
            sp = self._purged_tail_split(idx_arr, horizon, ts_arr, eff_emb_ms, ratio=0.85)
            if sp is not None and len(np.unique(y_bin[sp[0]])) >= 2 and len(np.unique(y_bin[sp[1]])) >= 2:
                ev_x, ev_y = X_df.iloc[sp[1]], y_bin[sp[1]].astype(np.int64)
                ev_kw = {"eval_X": ev_x, "eval_y": ev_y} if _LGB_HAS_EVAL_XY else {"eval_set": [(ev_x, ev_y)]}
                est.fit(X_df.iloc[sp[0]], y_bin[sp[0]].astype(np.int64), sample_weight=weights[sp[0]], callbacks=[lgb.early_stopping(25, verbose=False)], **ev_kw)
                return est, -1.0
        est.fit(X_df.iloc[idx_arr], y_sub, sample_weight=weights[idx_arr])
        return est, -1.0

    @staticmethod
    def _pos_proba(est: Any, X_df: pd.DataFrame, const_p: float) -> np.ndarray:
        if const_p >= 0.0:
            return np.full(len(X_df), const_p, dtype=np.float64)
        raw = np.asarray(est.predict_proba(X_df), dtype=np.float64)
        if raw.ndim == 1:
            return np.clip(raw, 1e-6, 1.0 - 1e-6)
        cls = np.asarray(getattr(est, "classes_", [0, 1]))
        pos = np.where(cls == 1)[0]
        return np.clip(np.nan_to_num(raw[:, pos[0]] if len(pos) > 0 else raw[:, -1], nan=0.5), 1e-6, 1.0 - 1e-6)

    def fit(self, X: Any, df_ohlcv_meta: pd.DataFrame, timestamps: Optional[Any] = None, symbol_ids: Optional[Any] = None, horizon: int = 12, move_atr: float = 1.0, round_trip_cost_pct: float = 0.0010, embargo_ms: Optional[float] = None) -> "TwoStageMetaModel":
        h = max(1, int(horizon))
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray([str(c) for c in X.columns], dtype=object)
        else:
            arr0 = np.asarray(X)
            self.feature_names_in_ = np.asarray([f"f{i}" for i in range(arr0.shape[1] if arr0.ndim == 2 else 1)], dtype=object)
        X_df, ohlcv = self._coerce_frame(X).reset_index(drop=True), df_ohlcv_meta.reset_index(drop=True)
        n = len(X_df)
        ts_arr = np.asarray(timestamps, dtype=np.int64) if timestamps is not None else None
        sym_arr = np.asarray(symbol_ids) if symbol_ids is not None else None
        if ts_arr is not None and not np.all(ts_arr[:-1] <= ts_arr[1:]):
            order = np.argsort(ts_arr, kind="mergesort")
            X_df, ohlcv, ts_arr = X_df.iloc[order].reset_index(drop=True), ohlcv.iloc[order].reset_index(drop=True), ts_arr[order]
            sym_arr = sym_arr[order] if sym_arr is not None else None

        y_dir, s1_offs = _grouped_stage1(ohlcv, sym_arr, horizon=h, move_atr=move_atr)
        w_s1_all, mov_all = np.ones(n, dtype=np.float64), np.flatnonzero(np.isfinite(y_dir))
        if len(mov_all) > 0:
            w_s1_all[mov_all] = compute_sample_uniqueness_weights(s1_offs[mov_all], group_ids=sym_arr[mov_all] if sym_arr is not None else None)
        oof_splitter = _mt.PurgedTimeSeriesSplit(n_splits=(4 if n >= 320 else 3), horizon_embargo=h, min_train_ratio=0.25)
        eff_emb_ms = oof_splitter.resolve_embargo_ms(ts_arr, embargo_ms=embargo_ms) if ts_arr is not None else None
        oof_p_up = np.full(n, np.nan, dtype=np.float64)
        for f_i, (tr_idx, val_idx) in enumerate(oof_splitter.split(X_df, timestamps=ts_arr, embargo_ms=eff_emb_ms)):
            tr_mov = tr_idx[np.isfinite(y_dir[tr_idx])]
            if len(tr_mov) >= 10:
                s1_fold, c_p = self._fit_binary(X_df, y_dir, w_s1_all, tr_mov, h, ts_arr, eff_emb_ms, seed_offset=10 + f_i)
                oof_p_up[val_idx] = self._pos_proba(s1_fold, X_df.iloc[val_idx], c_p)

        self.stage1_model, self._s1_constant_p = self._fit_binary(X_df, y_dir, w_s1_all, mov_all, h, ts_arr, eff_emb_ms, seed_offset=0)
        oof_side = np.where(np.isfinite(oof_p_up), np.where(oof_p_up >= 0.5, 1.0, -1.0), np.nan)
        y_meta, _, s2_offs = _grouped_stage2(ohlcv, oof_side, sym_arr, horizon=h, tp_mult=self.tp_mult, sl_mult=self.sl_mult, round_trip_cost_pct=round_trip_cost_pct)

        s2_valid, X_s2 = np.flatnonzero(np.isfinite(oof_p_up) & np.isfinite(y_meta)), X_df.copy()
        X_s2["s1_p_up"] = np.where(np.isfinite(oof_p_up), oof_p_up, 0.5)
        X_s2["s1_dir_conf"] = np.abs(X_s2["s1_p_up"].to_numpy(np.float64) - 0.5) * 2.0
        X_s2["s1_side"] = np.where(X_s2["s1_p_up"].to_numpy(np.float64) >= 0.5, 1.0, -1.0)
        w_s2_all = np.ones(n, dtype=np.float64)
        if len(s2_valid) > 0:
            w_s2_all[s2_valid] = compute_sample_uniqueness_weights(s2_offs[s2_valid], group_ids=sym_arr[s2_valid] if sym_arr is not None else None)

        self.calibrator_ = _BinaryMetaCalibrator(self.calibration_method)
        cal_sp = self._purged_tail_split(s2_valid, h, ts_arr, eff_emb_ms, ratio=0.80) if self.calibration_method != "none" else None
        if cal_sp is not None and len(np.unique(y_meta[cal_sp[0]])) >= 2 and len(np.unique(y_meta[cal_sp[1]])) >= 2:
            self.stage2_model, self._s2_constant_p = self._fit_binary(X_s2, y_meta, w_s2_all, cal_sp[0], h, ts_arr, eff_emb_ms, seed_offset=100)
            self.calibrator_.fit(self._pos_proba(self.stage2_model, X_s2.iloc[cal_sp[1]], self._s2_constant_p), y_meta[cal_sp[1]].astype(np.int64), sample_weight=w_s2_all[cal_sp[1]])
        else:
            self.stage2_model, self._s2_constant_p = self._fit_binary(X_s2, y_meta, w_s2_all, s2_valid, h, ts_arr, eff_emb_ms, seed_offset=100)
        return self

    def predict_meta(self, X: Any) -> Dict[str, np.ndarray]:
        if self.stage1_model is None or self.stage2_model is None:
            raise RuntimeError("TwoStageMetaModel must be fitted before prediction.")
        X_df = self._coerce_frame(X)
        p_up = self._pos_proba(self.stage1_model, X_df, self._s1_constant_p)
        side, dir_conf = np.where(p_up >= 0.5, 1, -1).astype(np.int64), np.abs(p_up - 0.5) * 2.0
        X_s2 = X_df.copy()
        X_s2["s1_p_up"], X_s2["s1_dir_conf"], X_s2["s1_side"] = p_up, dir_conf, side.astype(np.float64)
        p_meta = np.clip(self.calibrator_.transform(self._pos_proba(self.stage2_model, X_s2, self._s2_constant_p)), 0.0, 1.0)
        emit, rr = p_meta >= self.meta_threshold, self.tp_mult / max(self.sl_mult, 1e-8)
        kelly = np.clip(self.kelly_fraction * np.maximum(0.0, (p_meta * (rr + 1.0) - 1.0) / rr), 0.0, 1.0)
        return {"p_up": p_up, "side": side, "dir_conf": dir_conf, "p_meta": p_meta, "emit": emit, "kelly_size": kelly}

    def predict_proba(self, X: Any) -> np.ndarray:
        meta = self.predict_meta(X)
        pm, sd = meta["p_meta"], meta["side"]
        return np.column_stack([np.clip(1.0 - pm, 0.0, 1.0), np.where(sd == 1, pm, 0.0), np.where(sd == -1, pm, 0.0)])

    def predict(self, X: Any) -> np.ndarray:
        meta = self.predict_meta(X)
        return np.where(meta["emit"], np.where(meta["side"] == 1, 1, 2), 0).astype(np.int64)


def evaluate_two_stage_walk_forward(
    X: pd.DataFrame, df_ohlcv_meta: pd.DataFrame, model_type: str = "lgbm", n_splits: int = 4,
    timestamps: Optional[Any] = None, symbol_ids: Optional[Any] = None, horizon: int = 12,
    move_atr: float = 1.0, tp_mult: float = 2.0, sl_mult: float = 1.0,
    round_trip_cost_pct: float = 0.0010, meta_threshold: float = 0.50, kelly_fraction: float = 0.25,
    calibration_method: str = "isotonic", embargo_ms: Optional[float] = None,
    n_jobs: int = 4, random_state: int = 42,
) -> Dict[str, Any]:
    """Purged walk-forward evaluator for `TwoStageMetaModel` with OOS R-expectancy & BSS gate."""
    h, X_r, ohlcv_r = max(1, int(horizon)), X.reset_index(drop=True), df_ohlcv_meta.reset_index(drop=True)
    ts_arr = np.asarray(timestamps, dtype=np.int64) if timestamps is not None else None
    sym_arr = np.asarray(symbol_ids) if symbol_ids is not None else None
    splitter = _mt.PurgedTimeSeriesSplit(n_splits=n_splits, horizon_embargo=h)
    eff_emb_ms = splitter.resolve_embargo_ms(ts_arr, embargo_ms=embargo_ms) if ts_arr is not None else None
    splits = splitter.split(X_r, timestamps=ts_arr, embargo_ms=eff_emb_ms)
    if not splits:
        raise ValueError("Insufficient samples for PurgedTimeSeriesSplit in evaluate_two_stage_walk_forward.")

    all_p_meta, all_y_meta, all_net_r, fold_details = [], [], [], []
    full_sides = np.zeros(len(X_r), dtype=np.float64)
    for fold_i, (tr_idx, te_idx) in enumerate(splits):
        if ts_arr is not None and eff_emb_ms is not None:
            assert float(np.min(ts_arr[te_idx]) - np.max(ts_arr[tr_idx])) >= float(eff_emb_ms), "Walk-forward timestamp embargo violated"
        else:
            assert int(np.min(te_idx) - np.max(tr_idx)) >= h, "Walk-forward index embargo violated"
        mdl = TwoStageMetaModel(model_type=model_type, calibration_method=calibration_method, tp_mult=tp_mult, sl_mult=sl_mult, meta_threshold=meta_threshold, kelly_fraction=kelly_fraction, n_jobs=n_jobs, random_state=random_state + fold_i)
        mdl.fit(X_r.iloc[tr_idx], ohlcv_r.iloc[tr_idx], timestamps=ts_arr[tr_idx] if ts_arr is not None else None, symbol_ids=sym_arr[tr_idx] if sym_arr is not None else None, horizon=h, move_atr=move_atr, round_trip_cost_pct=round_trip_cost_pct, embargo_ms=eff_emb_ms)
        meta_te = mdl.predict_meta(X_r.iloc[te_idx])
        full_sides[:] = np.nan
        full_sides[te_idx] = meta_te["side"].astype(np.float64)
        ym_all, nr_all, _ = _grouped_stage2(ohlcv_r, full_sides, sym_arr, horizon=h, tp_mult=tp_mult, sl_mult=sl_mult, round_trip_cost_pct=round_trip_cost_pct)
        ym_te, nr_te, pm_te = ym_all[te_idx], nr_all[te_idx], meta_te["p_meta"]
        valid = np.isfinite(ym_te) & np.isfinite(nr_te) & np.isfinite(pm_te)
        if not np.any(valid):
            continue
        ym_v, nr_v, pm_v = ym_te[valid], nr_te[valid], pm_te[valid]
        em_v = pm_v >= float(meta_threshold)
        all_p_meta.append(pm_v)
        all_y_meta.append(ym_v)
        all_net_r.append(nr_v)
        fold_details.append({"fold": fold_i + 1, "train_size": len(tr_idx), "test_size": int(len(ym_v)), "emitted": int(np.sum(em_v)), "expectancy_r": float(np.mean(nr_v[em_v])) if np.any(em_v) else 0.0})

    if not all_y_meta:
        raise RuntimeError("No valid OOS samples evaluated across walk-forward folds.")
    p_arr, y_arr, r_arr = np.concatenate(all_p_meta), np.concatenate(all_y_meta), np.concatenate(all_net_r)
    n_eval, emit_mask = int(len(y_arr)), (p_arr >= float(meta_threshold))
    n_emit, cov_pct = int(np.sum(emit_mask)), (float(np.sum(emit_mask) / len(y_arr)) if len(y_arr) > 0 else 0.0)
    bs, clim_p = float(np.mean((p_arr - y_arr) ** 2)), float(np.mean(y_arr))
    bs_clim, bss = float(np.mean((clim_p - y_arr) ** 2)), compute_brier_skill_score(y_arr, p_arr)
    em_r = r_arr[emit_mask]
    if len(em_r) > 0:
        exp_r, wr = float(np.mean(em_r)), float(np.mean(em_r > 0.0))
        gp, gl = float(np.sum(em_r[em_r > 0.0])), float(np.abs(np.sum(em_r[em_r < 0.0])))
        pf = (gp / gl) if gl > 1e-12 else (99.0 if gp > 0.0 else 0.0)
        eq = np.concatenate(([0.0], np.cumsum(em_r)))
        mdd_r = float(np.max(np.maximum.accumulate(eq) - eq))
    else:
        exp_r, pf, wr, mdd_r = 0.0, 0.0, 0.0, 0.0
    p_clip = np.clip(p_arr, 1e-6, 1.0 - 1e-6)
    ll = float(log_loss(y_arr.astype(np.int64), np.column_stack([1.0 - p_clip, p_clip]), labels=[0, 1]))
    n_pos = int(np.sum(y_arr == 1.0))
    auc = float(roc_auc_score(y_arr.astype(np.int64), p_clip)) if (0 < n_pos < n_eval) else 0.5
    ece = _compute_binary_ece(y_arr, p_clip, n_bins=10)
    gate_passed = bool(0.05 <= cov_pct <= 0.35 and bss > 0.0 and exp_r > 0.0 and pf >= 1.25)
    return {
        "coverage_pct": cov_pct, "emitted_signals_count": n_emit, "samples_evaluated": n_eval,
        "brier_score": bs, "brier_climatology": bs_clim, "brier_skill_score": bss,
        "net_expectancy_r": exp_r, "profit_factor_oos": pf, "win_rate_oos": wr, "max_drawdown_r": mdd_r,
        "ece": ece, "log_loss": ll, "roc_auc": auc, "roc_auc_ovr": auc,
        "emitted_signals_accuracy": wr, "global_accuracy": float(np.mean((p_arr >= 0.5) == (y_arr == 1.0))),
        "meta_threshold": float(meta_threshold), "fold_details": fold_details, "gate_passed": gate_passed,
    }
