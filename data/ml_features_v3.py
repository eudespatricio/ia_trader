"""Causal Feature Pipeline v3 (`data/ml_features_v3.py`).
Extends `ml_features_v2` with structural flags + native NaN S/R distances, multi-horizon BTC
relative returns, rolling BTC beta, causal universe RS rank, and read-only (`?mode=ro`)
microstructure CVD/book/derivs/liquidation signals with `IndexPriceStaleGuard` (`<= 1e-6` parity)."""

from __future__ import annotations
import math, threading
from typing import Any, Dict, List, Optional, Tuple
import numpy as np, pandas as pd

from data.book_imbalance import compute_row_vol_weighted_imbalance
from data.feature_engineering import FeatureEngineer
from data.microstructure_reader import BOOK_MAX_AGE_S, DERIVS_MAX_AGE_S, INDEX_PRICE_STALE_TICKS, is_index_series_stale
from data.ml_features_v2 import (
    TIMEFRAME_MS, V2_FEATURE_COLUMNS, _HOUR_MS, _NEUTRAL_DEFAULTS as _V2_DEFAULTS, _TECH_STATIONARY_COLS,
    _asof_lookup, _cached_call, _db_sig, _load_closed_1h, _query_ro, _resolve_sym_1h, _safe_float,
    build_v2_features_batch, clear_v2_cache, enrich_v2_features_live,
)
from model_trainer import DEAD_ML_FEATURES

V3_MICRO_CROSS_COLUMNS: Tuple[str, ...] = (
    "has_overhead_bsl", "has_underlying_ssl", "ret_rel_btc_15m", "ret_rel_btc_1h", "ret_rel_btc_4h",
    "btc_beta_rolling_24h", "rs_rank_universe", "cvd_5m_z", "cvd_15m_z", "cvd_60m_z", "btc_cvd_15m_z",
    "taker_buy_ratio_5m", "taker_buy_ratio_15m", "oi_delta_1h", "basis_bps_fresh",
    "imb_top5_vol_weighted", "liq_imbalance_15m",
)
V3_FEATURE_COLUMNS: List[str] = [c for c in dict.fromkeys([*V2_FEATURE_COLUMNS, *V3_MICRO_CROSS_COLUMNS]) if c not in DEAD_ML_FEATURES]

_V3_SIG_COLS = frozenset(V3_MICRO_CROSS_COLUMNS)
_NATIVE_NAN_SR_COLS = ("dist_resistance_pct", "dist_support_pct")
_V3_NEUTRAL_DEFAULTS: Dict[str, float] = {
    **_V2_DEFAULTS, **{c: 0.0 for c in V3_MICRO_CROSS_COLUMNS},
    "rs_rank_universe": 0.5, "taker_buy_ratio_5m": 0.5, "taker_buy_ratio_15m": 0.5,
}
_M15_MS, _H4_MS, _D1_MS, _CVD_Z_WINDOW, _CVD_Z_MIN = 900_000, 14_400_000, 86_400_000, 96, 8
_V3_LOCK = threading.Lock()
_V3_CROSS_CACHE: Dict[Any, Tuple[float, Any]] = {}
_V3_MICRO_CACHE: Dict[Any, Tuple[float, Any]] = {}


def clear_v3_cache() -> None:
    """Clear all v3 and underlying v2 in-memory caches."""
    clear_v2_cache()
    with _V3_LOCK:
        _V3_CROSS_CACHE.clear()
        _V3_MICRO_CACHE.clear()


def is_v3_feature_bundle(bundle: Any) -> bool:
    """Return True if a model bundle dict or fitted estimator uses the v3 feature schema."""
    if bundle is None:
        return False
    if isinstance(bundle, dict):
        sv = str(bundle.get("schema_version", "")).strip().lower()
        if bundle.get("feature_pipeline") == "ml_features_v3" or sv.startswith("3.") or sv in ("3", "v3"):
            return True
        fn = bundle.get("feature_names") or bundle.get("features")
        if isinstance(fn, (list, tuple, set, np.ndarray, pd.Index)) and (set(fn) & _V3_SIG_COLS):
            return True
        mdl = bundle.get("model")
        return mdl is not None and mdl is not bundle and is_v3_feature_bundle(mdl)
    for attr in ("feature_names", "feature_names_in_", "feature_name_"):
        fn = getattr(bundle, attr, None)
        if fn is not None and isinstance(fn, (list, tuple, set, np.ndarray, pd.Index)) and (set(fn) & _V3_SIG_COLS):
            return True
    return False


def _load_closed_tf(symbol: str, timeframe: str, cache_db_path: Optional[str], min_open_ts: int, max_close_ts: int) -> pd.DataFrame:
    tf_ms, cols = TIMEFRAME_MS[timeframe], ["timestamp", "close"]
    rows = _query_ro(
        cache_db_path,
        "SELECT timestamp, close, exchange FROM candles WHERE symbol=? AND timeframe=? AND timestamp>=? AND timestamp<=? "
        "ORDER BY timestamp ASC, CASE WHEN LOWER(exchange)='binance' THEN 0 ELSE 1 END ASC",
        (symbol, timeframe, int(min_open_ts), int(max_close_ts) - tf_ms),
    )
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows, columns=["timestamp", "close", "exchange"]).drop_duplicates("timestamp", keep="first")
    return df[cols].apply(pd.to_numeric, errors="coerce").dropna().sort_values("timestamp").reset_index(drop=True)


def _resolve_closed_closes(df_src: pd.DataFrame, symbol: str, timeframe: str, cache_db_path: Optional[str], min_open_ts: int, max_close_ts: int) -> Tuple[np.ndarray, np.ndarray]:
    tf_ms = TIMEFRAME_MS[timeframe]
    db_df = _load_closed_tf(symbol, timeframe, cache_db_path, min_open_ts, max_close_ts)
    cur = pd.DataFrame({"timestamp": pd.to_numeric(df_src["timestamp"], errors="coerce"), "close": pd.to_numeric(df_src["close"], errors="coerce")}).dropna()
    cur = cur[cur["timestamp"] + tf_ms <= int(max_close_ts)].sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    merged = pd.concat([db_df[db_df["timestamp"] < int(cur["timestamp"].min())], cur], ignore_index=True) if (not db_df.empty and not cur.empty) else (cur if not cur.empty else db_df)
    if merged.empty:
        return np.empty(0, dtype="int64"), np.empty(0, dtype="float64")
    merged = merged.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    return merged["timestamp"].to_numpy("int64") + tf_ms, merged["close"].to_numpy("float64")


def _window_return_at(bar_close_ts: np.ndarray, closes: np.ndarray, target_close_ts: np.ndarray, window_ms: int) -> np.ndarray:
    n = len(target_close_ts)
    if len(bar_close_ts) < 2 or n == 0:
        return np.full(n, np.nan, dtype="float64")
    idx_now = np.searchsorted(bar_close_ts, target_close_ts, side="right") - 1
    prev_target = target_close_ts - int(window_ms)
    idx_prev = np.searchsorted(bar_close_ts, prev_target, side="right") - 1
    s_now, s_prev = np.clip(idx_now, 0, len(bar_close_ts) - 1), np.clip(idx_prev, 0, len(bar_close_ts) - 1)
    c_now, c_prev = closes[s_now], closes[s_prev]
    valid = (
        (idx_now >= 0) & (idx_prev >= 0) & (s_now > s_prev)
        & ((target_close_ts - bar_close_ts[s_now]) <= int(window_ms))
        & ((prev_target - bar_close_ts[s_prev]) <= int(window_ms))
        & np.isfinite(c_now) & np.isfinite(c_prev) & (c_prev > 0.0)
    )
    return np.where(valid, (c_now - c_prev) / np.where(c_prev > 0.0, c_prev, 1.0), np.nan)


def _compute_btc_beta_table(sym_1h: pd.DataFrame, btc_1h: pd.DataFrame) -> pd.DataFrame:
    cols = ["h1_close_ts", "btc_beta_rolling_24h"]
    if sym_1h.empty or btc_1h.empty:
        return pd.DataFrame(columns=cols)
    s = sym_1h[["timestamp", "close"]].apply(pd.to_numeric, errors="coerce").dropna().sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    b = btc_1h[["timestamp", "close"]].apply(pd.to_numeric, errors="coerce").dropna().sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    if len(s) < 9 or len(b) < 9:
        return pd.DataFrame(columns=cols)
    s_df = pd.DataFrame({"h1_close_ts": s["timestamp"].to_numpy("int64") + _HOUR_MS, "rs": s["close"].pct_change(fill_method=None).to_numpy("float64")})
    b_df = pd.DataFrame({"h1_close_ts": b["timestamp"].to_numpy("int64") + _HOUR_MS, "rb": b["close"].pct_change(fill_method=None).to_numpy("float64")})
    m = s_df.merge(b_df, on="h1_close_ts", how="inner").dropna(subset=["rs", "rb"]).sort_values("h1_close_ts").reset_index(drop=True)
    if len(m) < 8:
        return pd.DataFrame(columns=cols)
    cov, var = m["rs"].rolling(24, min_periods=8).cov(m["rb"]).to_numpy("float64"), m["rb"].rolling(24, min_periods=8).var().to_numpy("float64")
    beta = np.where(np.isfinite(cov) & np.isfinite(var) & (var > 1e-12), np.clip(cov / np.where(var > 1e-12, var, 1.0), -3.0, 5.0), 0.0)
    return pd.DataFrame({"h1_close_ts": m["h1_close_ts"].to_numpy("int64"), "btc_beta_rolling_24h": beta})


def _compute_universe_rs_rank(close_ts: np.ndarray, symbol: str, sym_1h: pd.DataFrame, cache_db_path: Optional[str], min_open_ts: int, max_close_ts: int) -> np.ndarray:
    n = len(close_ts)
    default_rank = np.full(n, 0.5, dtype="float64")
    if n == 0 or not cache_db_path:
        return default_rank
    rows = _query_ro(
        cache_db_path,
        "SELECT symbol, timestamp, close, exchange FROM candles WHERE timeframe='1h' AND timestamp>=? AND timestamp<=? "
        "ORDER BY symbol ASC, timestamp ASC, CASE WHEN LOWER(exchange)='binance' THEN 0 ELSE 1 END ASC",
        (int(min_open_ts) - 36 * _HOUR_MS, int(max_close_ts) - _HOUR_MS),
    )
    if not rows:
        return default_rank
    u_df = pd.DataFrame(rows, columns=["symbol", "timestamp", "close", "exchange"]).drop_duplicates(["symbol", "timestamp"], keep="first")
    u_df["timestamp"], u_df["close"] = pd.to_numeric(u_df["timestamp"], errors="coerce"), pd.to_numeric(u_df["close"], errors="coerce")
    u_df = u_df.dropna(subset=["symbol", "timestamp", "close"])
    sym_u, series_map = str(symbol).upper(), {}
    for s_name, grp in u_df.groupby(u_df["symbol"].astype(str).str.upper(), sort=False):
        g = grp.sort_values("timestamp")
        series_map[str(s_name)] = (g["timestamp"].to_numpy("int64") + _HOUR_MS, g["close"].to_numpy("float64"))
    if not sym_1h.empty and {"timestamp", "close"}.issubset(sym_1h.columns):
        s_loc = sym_1h[["timestamp", "close"]].apply(pd.to_numeric, errors="coerce").dropna().sort_values("timestamp").drop_duplicates("timestamp", keep="last")
        s_loc = s_loc[s_loc["timestamp"] + _HOUR_MS <= int(max_close_ts)]
        if not s_loc.empty:
            series_map[sym_u] = (s_loc["timestamp"].to_numpy("int64") + _HOUR_MS, s_loc["close"].to_numpy("float64"))
    if len(series_map) < 2 or sym_u not in series_map:
        return default_rank

    uniq_h = np.unique((close_ts // _HOUR_MS) * _HOUR_MS)
    syms = sorted(series_map.keys())
    sym_idx = syms.index(sym_u)
    mat = np.column_stack([_window_return_at(series_map[s][0], series_map[s][1], uniq_h, _D1_MS) for s in syms])
    ranks_h = np.full(len(uniq_h), 0.5, dtype="float64")
    for i in range(len(uniq_h)):
        row_v, sv = mat[i], mat[i, sym_idx]
        fin = np.isfinite(row_v)
        m_cnt = int(np.sum(fin))
        if m_cnt >= 2 and np.isfinite(sv):
            valid_v = row_v[fin]
            ranks_h[i] = np.clip((float(np.sum(valid_v < sv)) + 0.5 * max(0.0, float(np.sum(valid_v == sv)) - 1.0)) / float(m_cnt - 1), 0.0, 1.0)
    return ranks_h[np.clip(np.searchsorted(uniq_h, (close_ts // _HOUR_MS) * _HOUR_MS), 0, len(uniq_h) - 1)]


def _compute_cross_asset_arrays(
    df_src: pd.DataFrame, close_ts: np.ndarray, symbol: str, timeframe: str,
    cache_db_path: Optional[str], sym_1h: pd.DataFrame, btc_1h: pd.DataFrame,
) -> Dict[str, np.ndarray]:
    n, sym_u = len(close_ts), str(symbol).upper()
    min_open_ts = int(close_ts[0] - TIMEFRAME_MS[timeframe]) if n > 0 else 0
    max_close_ts = int(close_ts[-1]) if n > 0 else 0
    out: Dict[str, np.ndarray] = {
        "ret_rel_btc_15m": np.zeros(n, dtype="float64"), "ret_rel_btc_1h": np.zeros(n, dtype="float64"),
        "ret_rel_btc_4h": np.zeros(n, dtype="float64"),
        "btc_beta_rolling_24h": np.ones(n, dtype="float64") if sym_u == "BTCUSDT" else np.zeros(n, dtype="float64"),
        "rs_rank_universe": _compute_universe_rs_rank(close_ts, sym_u, sym_1h, cache_db_path, min_open_ts, max_close_ts),
    }
    if n == 0 or sym_u == "BTCUSDT":
        return out
    if timeframe == "15m":
        s_cts, s_cls = _resolve_closed_closes(df_src, sym_u, "15m", cache_db_path, min_open_ts - 8 * _HOUR_MS, max_close_ts)
        btc_df = _load_closed_tf("BTCUSDT", "15m", cache_db_path, min_open_ts - 8 * _HOUR_MS, max_close_ts)
        b_cts = btc_df["timestamp"].to_numpy("int64") + _M15_MS if not btc_df.empty else np.empty(0, dtype="int64")
        b_cls = btc_df["close"].to_numpy("float64") if not btc_df.empty else np.empty(0, dtype="float64")
        pairs: Tuple[Tuple[str, int], ...] = (("ret_rel_btc_15m", _M15_MS), ("ret_rel_btc_1h", _HOUR_MS), ("ret_rel_btc_4h", _H4_MS))
    else:
        s1 = sym_1h[["timestamp", "close"]].apply(pd.to_numeric, errors="coerce").dropna().sort_values("timestamp").drop_duplicates("timestamp", keep="last") if not sym_1h.empty else pd.DataFrame(columns=["timestamp", "close"])
        b1 = btc_1h[["timestamp", "close"]].apply(pd.to_numeric, errors="coerce").dropna().sort_values("timestamp").drop_duplicates("timestamp", keep="last") if not btc_1h.empty else pd.DataFrame(columns=["timestamp", "close"])
        s_cts, s_cls = (s1["timestamp"].to_numpy("int64") + _HOUR_MS, s1["close"].to_numpy("float64")) if not s1.empty else (np.empty(0, dtype="int64"), np.empty(0, dtype="float64"))
        b_cts, b_cls = (b1["timestamp"].to_numpy("int64") + _HOUR_MS, b1["close"].to_numpy("float64")) if not b1.empty else (np.empty(0, dtype="int64"), np.empty(0, dtype="float64"))
        pairs = (("ret_rel_btc_1h", _HOUR_MS), ("ret_rel_btc_4h", _H4_MS))
    for col, w_ms in pairs:
        rs, rb = _window_return_at(s_cts, s_cls, close_ts, w_ms), _window_return_at(b_cts, b_cls, close_ts, w_ms)
        out[col] = np.where(np.isfinite(rs) & np.isfinite(rb), rs - rb, 0.0)
    b_look = _asof_lookup(close_ts, _compute_btc_beta_table(sym_1h, btc_1h), "h1_close_ts", ["btc_beta_rolling_24h"])["btc_beta_rolling_24h"]
    out["btc_beta_rolling_24h"] = np.where(np.isfinite(b_look), b_look, 0.0)
    return out


def _tick_window_metrics(close_ts: np.ndarray, m_close: np.ndarray, pref_b: np.ndarray, pref_s: np.ndarray, window_ms: int) -> Tuple[np.ndarray, np.ndarray]:
    n = len(close_ts)
    if n == 0 or len(m_close) == 0:
        return np.zeros(n, dtype="float64"), np.full(n, 0.5, dtype="float64")
    hi, lo = np.searchsorted(m_close, close_ts, side="right"), np.searchsorted(m_close, close_ts - int(window_ms), side="right")
    cnt, wb, ws = hi - lo, pref_b[hi] - pref_b[lo], pref_s[hi] - pref_s[lo]
    tot = wb + ws
    ratio = np.where((cnt > 0) & (tot > 0.0), np.clip(wb / np.where(tot > 0.0, tot, 1.0), 0.0, 1.0), 0.5)
    cvd_raw = np.where(cnt > 0, wb - ws, np.nan)
    s = pd.Series(cvd_raw, dtype="float64")
    rm, rs = s.rolling(_CVD_Z_WINDOW, min_periods=_CVD_Z_MIN).mean().to_numpy("float64"), s.rolling(_CVD_Z_WINDOW, min_periods=_CVD_Z_MIN).std().to_numpy("float64")
    z = np.where(np.isfinite(cvd_raw) & np.isfinite(rm) & np.isfinite(rs) & (rs > 1e-8), np.clip((cvd_raw - rm) / np.where(rs > 1e-8, rs, 1.0), -10.0, 10.0), 0.0)
    return z, ratio


def _load_tick_prefix(micro_db_path: Optional[str], symbol: str, min_close_ts: int, max_close_ts: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = _query_ro(
        micro_db_path,
        "SELECT minute_ms, COALESCE(buy_notional, 0.0), COALESCE(sell_notional, 0.0) FROM tick_agg WHERE symbol=? AND minute_ms>=? AND minute_ms<=? ORDER BY minute_ms ASC",
        (str(symbol).upper(), int(min_close_ts) - _HOUR_MS - 60_000, int(max_close_ts) - 60_000),
    )
    if not rows:
        return np.empty(0, dtype="int64"), np.zeros(1, dtype="float64"), np.zeros(1, dtype="float64")
    arr = np.asarray(rows, dtype="float64")
    m_close = arr[:, 0].astype("int64") + 60_000
    valid = m_close <= int(max_close_ts)
    return m_close[valid], np.concatenate(([0.0], np.cumsum(np.nan_to_num(arr[valid, 1], nan=0.0)))), np.concatenate(([0.0], np.cumsum(np.nan_to_num(arr[valid, 2], nan=0.0))))


def _compute_micro_arrays(close_ts: np.ndarray, symbol: str, micro_db_path: Optional[str]) -> Dict[str, np.ndarray]:
    n, sym_u = len(close_ts), str(symbol).upper()
    out: Dict[str, np.ndarray] = {
        "cvd_5m_z": np.zeros(n, dtype="float64"), "cvd_15m_z": np.zeros(n, dtype="float64"),
        "cvd_60m_z": np.zeros(n, dtype="float64"), "btc_cvd_15m_z": np.zeros(n, dtype="float64"),
        "taker_buy_ratio_5m": np.full(n, 0.5, dtype="float64"), "taker_buy_ratio_15m": np.full(n, 0.5, dtype="float64"),
        "oi_delta_1h": np.zeros(n, dtype="float64"), "basis_bps_fresh": np.zeros(n, dtype="float64"),
        "imb_top5_vol_weighted": np.zeros(n, dtype="float64"), "liq_imbalance_15m": np.zeros(n, dtype="float64"),
    }
    if n == 0 or not micro_db_path:
        return out
    min_cts, max_cts = int(close_ts[0]), int(close_ts[-1])
    mc_s, pb_s, ps_s = _load_tick_prefix(micro_db_path, sym_u, min_cts, max_cts)
    out["cvd_5m_z"], out["taker_buy_ratio_5m"] = _tick_window_metrics(close_ts, mc_s, pb_s, ps_s, 300_000)
    out["cvd_15m_z"], out["taker_buy_ratio_15m"] = _tick_window_metrics(close_ts, mc_s, pb_s, ps_s, _M15_MS)
    out["cvd_60m_z"], _ = _tick_window_metrics(close_ts, mc_s, pb_s, ps_s, _HOUR_MS)
    if sym_u == "BTCUSDT":
        out["btc_cvd_15m_z"] = out["cvd_15m_z"].copy()
    else:
        mc_b, pb_b, ps_b = _load_tick_prefix(micro_db_path, "BTCUSDT", min_cts, max_cts)
        out["btc_cvd_15m_z"], _ = _tick_window_metrics(close_ts, mc_b, pb_b, ps_b, _M15_MS)

    b_schema = _query_ro(micro_db_path, "PRAGMA table_info(book_features)")
    b_existing = {str(r[1]) for r in b_schema}
    b_wanted = (
        "ts_ms", "mid", "spread_bps", "bid_sz1", "ask_sz1",
        "bid_n2", "ask_n2", "bid_n5", "ask_n5", "bid_n10", "ask_n10",
        "bid_n25", "ask_n25", "bid_n50", "ask_n50", "bid_n100", "ask_n100",
    )
    b_cols = [c for c in b_wanted if c in b_existing]
    b_rows = (
        _query_ro(
            micro_db_path,
            f"SELECT {', '.join(b_cols)} FROM book_features WHERE symbol=? AND ts_ms>=? AND ts_ms<=? ORDER BY ts_ms ASC",
            (sym_u, min_cts - int(BOOK_MAX_AGE_S * 1000.0) - 60_000, max_cts),
        )
        if ("ts_ms" in b_cols and len(b_cols) >= 2)
        else []
    )
    if b_rows:
        bts = np.array([int(r[0]) for r in b_rows], dtype="int64")
        bidx = np.searchsorted(bts, close_ts, side="right") - 1
        sb = np.clip(bidx, 0, len(bts) - 1)
        bfresh = (bidx >= 0) & ((close_ts - bts[sb]) <= BOOK_MAX_AGE_S * 1000.0)
        imb_arr = np.zeros(n, dtype="float64")
        row_cache: Dict[int, float] = {}
        for i in np.flatnonzero(bfresh):
            pos = int(sb[i])
            cached_v = row_cache.get(pos)
            if cached_v is None:
                imb_vw, _ = compute_row_vol_weighted_imbalance(dict(zip(b_cols, b_rows[pos])))
                cached_v = float(np.clip(imb_vw, -1.0, 1.0)) if math.isfinite(imb_vw) else 0.0
                row_cache[pos] = cached_v
            imb_arr[i] = cached_v
        out["imb_top5_vol_weighted"] = imb_arr

    d_rows = _query_ro(micro_db_path, "SELECT ts_ms, open_interest, mark_price, index_price FROM derivs WHERE symbol=? AND ts_ms>=? AND ts_ms<=? ORDER BY ts_ms ASC", (sym_u, min_cts - _HOUR_MS - 300_000, max_cts))
    if d_rows:
        dts = np.array([int(r[0]) for r in d_rows], dtype="int64")
        oi = np.array([_safe_float(r[1], np.nan) for r in d_rows], dtype="float64")
        mk = np.array([_safe_float(r[2], np.nan) for r in d_rows], dtype="float64")
        ix = np.array([_safe_float(r[3], np.nan) for r in d_rows], dtype="float64")
        didx = np.searchsorted(dts, close_ts, side="right") - 1
        sd = np.clip(didx, 0, len(dts) - 1)
        dfresh = (didx >= 0) & ((close_ts - dts[sd]) <= DERIVS_MAX_AGE_S * 1000.0)
        pidx = np.searchsorted(dts, close_ts - _HOUR_MS, side="right") - 1
        sp = np.clip(pidx, 0, len(dts) - 1)
        pfresh = (pidx >= 0) & (((close_ts - _HOUR_MS) - dts[sp]) <= _M15_MS) & np.isfinite(oi[sd]) & np.isfinite(oi[sp]) & (oi[sp] > 0.0) & (oi[sd] > 0.0)
        out["oi_delta_1h"] = np.where(dfresh & pfresh, np.clip((oi[sd] - oi[sp]) / np.where(oi[sp] > 0.0, oi[sp], 1.0), -0.20, 0.20), 0.0)

        limit_n, basis = max(int(INDEX_PRICE_STALE_TICKS) + 2, 5), np.zeros(n, dtype="float64")
        for i in np.flatnonzero(dfresh):
            pos = int(sd[i])
            mk_i, ix_i = mk[pos], ix[pos]
            if not (np.isfinite(mk_i) and mk_i > 0.0 and np.isfinite(ix_i) and ix_i > 0.0):
                continue
            if pos >= 1 and np.isfinite(ix[pos - 1]) and ix[pos - 1] > 0.0 and ix_i != ix[pos - 1]:
                stale = False
            else:
                seq = [(int(dts[j]), d_rows[j][2], d_rows[j][3]) for j in range(max(0, pos - limit_n + 1), pos + 1)]
                is_st, n_st = is_index_series_stale(seq, stale_ticks_threshold=INDEX_PRICE_STALE_TICKS)
                stale = bool(is_st or n_st >= int(INDEX_PRICE_STALE_TICKS))
            if not stale and math.isfinite(((mk_i - ix_i) / ix_i) * 10_000.0):
                basis[i] = ((mk_i - ix_i) / ix_i) * 10_000.0
        out["basis_bps_fresh"] = basis

    l_rows = _query_ro(micro_db_path, "SELECT ts_ms, UPPER(COALESCE(side, '')), COALESCE(notional_usd, 0.0) FROM liquidations WHERE symbol=? AND ts_ms>? AND ts_ms<=? ORDER BY ts_ms ASC", (sym_u, min_cts - _M15_MS - 60_000, max_cts))
    if l_rows:
        lts = np.array([int(r[0]) for r in l_rows], dtype="int64")
        plb = np.concatenate(([0.0], np.cumsum([_safe_float(r[2], 0.0) if r[1] == "BUY" else 0.0 for r in l_rows])))
        pls = np.concatenate(([0.0], np.cumsum([_safe_float(r[2], 0.0) if r[1] == "SELL" else 0.0 for r in l_rows])))
        lhi, llo = np.searchsorted(lts, close_ts, side="right"), np.searchsorted(lts, close_ts - _M15_MS, side="right")
        bsum, ssum = plb[lhi] - plb[llo], pls[lhi] - pls[llo]
        ltot = bsum + ssum
        out["liq_imbalance_15m"] = np.where(ltot > 0.0, np.clip((bsum - ssum) / np.where(ltot > 0.0, ltot, 1.0), -1.0, 1.0), 0.0)
    return out


def _apply_sr_flags_and_native_nan(feat: pd.DataFrame) -> None:
    bsl = pd.to_numeric(feat["nearest_bsl"], errors="coerce").to_numpy("float64") if "nearest_bsl" in feat.columns else np.zeros(len(feat), dtype="float64")
    ssl = pd.to_numeric(feat["nearest_ssl"], errors="coerce").to_numpy("float64") if "nearest_ssl" in feat.columns else np.zeros(len(feat), dtype="float64")
    has_bsl, has_ssl = np.isfinite(bsl) & (bsl > 0.0), np.isfinite(ssl) & (ssl > 0.0)
    feat["has_overhead_bsl"], feat["has_underlying_ssl"] = has_bsl.astype("float64"), has_ssl.astype("float64")
    d_res = pd.to_numeric(feat["dist_resistance_pct"], errors="coerce").to_numpy("float64")
    d_sup = pd.to_numeric(feat["dist_support_pct"], errors="coerce").to_numpy("float64")
    feat["dist_resistance_pct"] = np.where(has_bsl & np.isfinite(d_res), d_res, np.nan)
    feat["dist_support_pct"] = np.where(has_ssl & np.isfinite(d_sup), d_sup, np.nan)


def build_v3_features_batch(
    df_candles: pd.DataFrame, symbol: str, timeframe: str = "1h",
    cache_db_path: Optional[str] = None, micro_db_path: Optional[str] = None,
    funding_df: Optional[pd.DataFrame] = None, macro_df: Optional[pd.DataFrame] = None,
    df_1h_sym: Optional[pd.DataFrame] = None, df_1h_btc: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Build causal v3 feature DataFrame with native NaN S/R distances and finite float64 elsewhere."""
    if timeframe not in TIMEFRAME_MS:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    empty_cols = ["timestamp", "open", "high", "low", "close", "volume", *V3_FEATURE_COLUMNS]
    if df_candles is None or len(df_candles) == 0:
        return pd.DataFrame(columns=empty_cols)
    feat = build_v2_features_batch(df_candles, symbol, timeframe=timeframe, cache_db_path=cache_db_path, funding_df=funding_df, macro_df=macro_df, df_1h_sym=df_1h_sym, df_1h_btc=df_1h_btc)
    if feat.empty:
        return pd.DataFrame(columns=empty_cols)
    _apply_sr_flags_and_native_nan(feat)
    tf_ms = TIMEFRAME_MS[timeframe]
    ts = pd.to_numeric(feat["timestamp"], errors="coerce").to_numpy("int64")
    close_ts = ts + tf_ms
    min_open_ts, max_close_ts = int(ts[0]), int(close_ts[-1])
    sym_1h = _resolve_sym_1h(feat, symbol, timeframe, tf_ms, cache_db_path, min_open_ts, max_close_ts, df_1h_sym)
    btc_1h = df_1h_btc[pd.to_numeric(df_1h_btc["timestamp"], errors="coerce") + _HOUR_MS <= max_close_ts].copy() if df_1h_btc is not None else (sym_1h if str(symbol).upper() == "BTCUSDT" else _load_closed_1h("BTCUSDT", cache_db_path, min_open_ts - 45 * _D1_MS, max_close_ts))
    for col, arr in _compute_cross_asset_arrays(feat, close_ts, symbol, timeframe, cache_db_path, sym_1h, btc_1h).items():
        feat[col] = arr
    for col, arr in _compute_micro_arrays(close_ts, symbol, micro_db_path).items():
        feat[col] = arr
    for col in V3_FEATURE_COLUMNS:
        if col not in _NATIVE_NAN_SR_COLS:
            v = pd.to_numeric(feat[col], errors="coerce").to_numpy("float64")
            dv = 1.0 if (col == "btc_beta_rolling_24h" and str(symbol).upper() == "BTCUSDT") else _V3_NEUTRAL_DEFAULTS[col]
            feat[col] = np.where(np.isfinite(v), v, dv)
    return feat


def enrich_v3_features_live(
    symbol: str, df_feat: Optional[pd.DataFrame], timeframe: str,
    cache_db_path: Optional[str], decision_ts_ms: int, micro_db_path: Optional[str] = None,
) -> Dict[str, float]:
    """Compute causal v3 live feature dict at `decision_ts_ms` with `<= 1e-6` batch parity."""
    if timeframe not in TIMEFRAME_MS:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    sym_u = str(symbol).upper()
    fallback = {
        **{c: float(_V3_NEUTRAL_DEFAULTS[c]) for c in V3_FEATURE_COLUMNS},
        "btc_beta_rolling_24h": 1.0 if sym_u == "BTCUSDT" else 0.0,
        "dist_resistance_pct": np.nan, "dist_support_pct": np.nan,
    }
    if df_feat is None or df_feat.empty or "timestamp" not in df_feat.columns:
        return fallback
    tf_ms, dec_ts = TIMEFRAME_MS[timeframe], int(decision_ts_ms)
    ts_arr = pd.to_numeric(df_feat["timestamp"], errors="coerce").to_numpy("float64")
    closed = np.isfinite(ts_arr) & ((ts_arr + tf_ms) <= dec_ts)
    if not closed.any():
        return fallback
    work = df_feat if closed.all() else df_feat.loc[closed]
    feat = (work if work["timestamp"].is_monotonic_increasing else work.sort_values("timestamp")) if all(c in work.columns for c in (*_TECH_STATIONARY_COLS, "nearest_bsl", "nearest_ssl")) else FeatureEngineer.compute_all_features(work, drop_na=False)
    if feat.empty:
        return fallback

    out: Dict[str, float] = enrich_v2_features_live(symbol, feat, timeframe, cache_db_path, dec_ts, micro_db_path=None)
    last_row = feat.iloc[-1]
    bsl_v, ssl_v = _safe_float(last_row.get("nearest_bsl", 0.0), 0.0), _safe_float(last_row.get("nearest_ssl", 0.0), 0.0)
    out["has_overhead_bsl"], out["has_underlying_ssl"] = (1.0 if bsl_v > 0.0 else 0.0), (1.0 if ssl_v > 0.0 else 0.0)
    out["dist_resistance_pct"] = _safe_float(last_row.get("dist_resistance_pct"), np.nan) if bsl_v > 0.0 else np.nan
    out["dist_support_pct"] = _safe_float(last_row.get("dist_support_pct"), np.nan) if ssl_v > 0.0 else np.nan

    last_close_ts = int(last_row["timestamp"]) + tf_ms
    csig, msig = _db_sig(cache_db_path), _db_sig(micro_db_path)
    ckey = ("CROSS", csig, sym_u, timeframe, last_close_ts, _safe_float(last_row.get("close"), 0.0), len(feat))
    def _eval_cross() -> Dict[str, float]:
        sym_1h = _resolve_sym_1h(feat, sym_u, timeframe, tf_ms, cache_db_path, last_close_ts, last_close_ts)
        btc_1h = sym_1h if sym_u == "BTCUSDT" else _load_closed_1h("BTCUSDT", cache_db_path, last_close_ts - 45 * _D1_MS, last_close_ts)
        return {k: float(v[0]) for k, v in _compute_cross_asset_arrays(feat, np.array([last_close_ts], dtype="int64"), sym_u, timeframe, cache_db_path, sym_1h, btc_1h).items()}
    out.update(_cached_call(_V3_CROSS_CACHE, ckey, _eval_cross))

    tail_close_ts = pd.to_numeric(feat["timestamp"].iloc[-_CVD_Z_WINDOW:], errors="coerce").to_numpy("int64") + tf_ms
    mkey = ("MICRO", msig, sym_u, timeframe, int(tail_close_ts[0]), int(tail_close_ts[-1]), len(tail_close_ts))
    out.update(_cached_call(_V3_MICRO_CACHE, mkey, lambda: {k: float(v[-1]) for k, v in _compute_micro_arrays(tail_close_ts, sym_u, micro_db_path).items()}))

    res: Dict[str, float] = {}
    for col in V3_FEATURE_COLUMNS:
        val = out.get(col, np.nan)
        if col in _NATIVE_NAN_SR_COLS:
            res[col] = float(val) if (val is not None and math.isfinite(float(val))) else np.nan
        else:
            dv = 1.0 if (col == "btc_beta_rolling_24h" and sym_u == "BTCUSDT") else _V3_NEUTRAL_DEFAULTS[col]
            res[col] = _safe_float(val, dv)
    return res
