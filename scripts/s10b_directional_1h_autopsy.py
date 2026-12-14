#!/usr/bin/env python3
"""scripts/s10b_directional_1h_autopsy.py - Wave S10-B Forensic Autopsy & Causal Shared Helpers."""
from __future__ import annotations

import multiprocessing as mp, os, sys
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from agents.golden_pot_agent import GoldenPotAgent, STABLECOIN_EXCLUSIONS  # noqa: E402
from agents.technical_agent import TechnicalAgent, _DefaultMLEnsemble  # noqa: E402
from core import TradingCore  # noqa: E402
from data.swing_4h_strategy import SWING_4H_BAR_MS, resample_1h_to_closed_4h  # noqa: E402
from leverage_policy import decide_leverage  # noqa: E402
from scripts.eval_golden_pot_s6_oos import is_macro_btc_blocked  # noqa: E402
from scripts.eval_s8_wave1_oos import CONF_MIN, DIR_SYMS, SCALP_SYMS, SYM_ORDER, _build_sd_task, align_h1_context, load_binance_candles, utc_ms  # noqa: E402
from scripts.eval_s9b_portfolio_reference import ALL_TRADFI, DIR_P, GP_P, SCALP_P, _collect_swing_4h_events, _fit_causal_ens, _gp_seg_worker, _uniform_ladder_outcome  # noqa: E402
from scripts.majors_s6_sim import B15, B1H, DAY, FastCachedEnricher, SD, lookup_funding  # noqa: E402
from statistical_rigor import calculate_annualized_sharpe  # noqa: E402

OOS_REF_MS, Y2024, Y2025, Y2026 = utc_ms(2025, 11, 20), utc_ms(2024, 1, 1), utc_ms(2025, 1, 1), utc_ms(2026, 1, 1)
PILOT_MS = int(datetime(2026, 11, 20, 13, 15, 34, tzinfo=timezone.utc).timestamp() * 1000)
COST_SIDE, BE_BUF, B5M = 0.0008, 0.0004, 300_000
INITIAL_CAPITAL, BASE_RISK_PCT, MAX_MARGIN_UTIL, CORR_CAP, F0_COLS_COUNT = 10_000.0, 0.01, 0.85, 2, 33
_SIGNED_F0_COLS = frozenset({"macd_line", "macd_signal", "macd_hist", "macd_diff", "dist_sma_20", "dist_ema_9", "dist_ema_21", "dist_vwap_pct", "returns", "log_returns"})
_CENTER_F0_COLS: Dict[str, float] = {"rsi_14": 50.0, "stoch_k": 50.0, "stoch_d": 50.0, "bb_pband": 0.5}
_SWAP_F0_PAIRS: Tuple[Tuple[str, str], ...] = (("rsi_overbought", "rsi_oversold"), ("liquidity_sweep_bull", "liquidity_sweep_bear"), ("dist_resistance_pct", "dist_support_pct"), ("inside_bullish_fvg", "inside_bearish_fvg"), ("inside_bullish_ob", "inside_bearish_ob"), ("at_bullish_poi", "at_bearish_poi"))


def align_4h_to_1h_causal(raw_1h: pd.DataFrame, sd_1h: SD) -> pd.DataFrame:
    """Resample 1h -> closed 4h bars and align strictly with bar4h_close_ts <= bar1h_close_ts."""
    cols = ["ema_21_4h", "sma_50_4h", "sma_200_4h", "adx_14_4h", "c_4h", "bar4h_close_ts"]
    df4, idx_1h = resample_1h_to_closed_4h(raw_1h), sd_1h.df.index
    if df4.empty:
        return pd.DataFrame({c: np.full(sd_1h.n, np.nan) for c in cols}, index=idx_1h)
    h4, l4, c4 = df4["high"].astype(float), df4["low"].astype(float), df4["close"].astype(float)
    prev_c = c4.shift(1)
    tr = pd.concat([(h4 - l4), (h4 - prev_c).abs(), (l4 - prev_c).abs()], axis=1).max(axis=1)
    up_m, dn_m = h4.diff(), -l4.diff()
    pdm = pd.Series(np.where((up_m > dn_m) & (up_m > 0.0), up_m, 0.0), index=df4.index)
    mdm = pd.Series(np.where((dn_m > up_m) & (dn_m > 0.0), dn_m, 0.0), index=df4.index)
    alpha = 1.0 / 14.0
    tr_s = tr.ewm(alpha=alpha, min_periods=14, adjust=False).mean().replace(0.0, np.nan)
    pdi = 100.0 * pdm.ewm(alpha=alpha, min_periods=14, adjust=False).mean() / tr_s
    mdi = 100.0 * mdm.ewm(alpha=alpha, min_periods=14, adjust=False).mean() / tr_s
    dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0.0, np.nan)
    ema21, sma50, sma200 = c4.ewm(span=21, adjust=False).mean().to_numpy(float), c4.rolling(50, min_periods=50).mean().to_numpy(float), c4.rolling(200, min_periods=200).mean().to_numpy(float)
    adx14, c4_arr = dx.ewm(alpha=alpha, min_periods=14, adjust=False).mean().to_numpy(float), c4.to_numpy(float)
    close4_ts, bar1h_close_ts = df4["timestamp"].to_numpy(np.int64) + SWING_4H_BAR_MS, sd_1h.ts + B1H
    pos = np.searchsorted(close4_ts, bar1h_close_ts, side="right") - 1
    valid, pos_safe = pos >= 0, np.maximum(pos, 0)
    c4_close_aligned = np.where(valid, close4_ts[pos_safe].astype(float), np.nan)
    fin = np.isfinite(c4_close_aligned)
    if np.any(fin):
        assert np.all(c4_close_aligned[fin] <= bar1h_close_ts[fin]), "4h->1h causal close timestamp violated"
    return pd.DataFrame({"ema_21_4h": np.where(valid, ema21[pos_safe], np.nan), "sma_50_4h": np.where(valid, sma50[pos_safe], np.nan), "sma_200_4h": np.where(valid, sma200[pos_safe], np.nan), "adx_14_4h": np.where(valid, adx14[pos_safe], np.nan), "c_4h": np.where(valid, c4_arr[pos_safe], np.nan), "bar4h_close_ts": c4_close_aligned}, index=idx_1h)


def side_align_f0_features(df_f0: pd.DataFrame, sides: np.ndarray, fcols: Sequence[str]) -> pd.DataFrame:
    """Side-align exact 33 F0 stationary features (+1 long, -1 short mirror)."""
    cols = list(fcols)
    if len(cols) != F0_COLS_COUNT:
        raise ValueError(f"Expected exactly {F0_COLS_COUNT} F0 columns, got {len(cols)}")
    s_arr = np.asarray(sides, dtype=np.float64)
    if len(s_arr) != len(df_f0):
        raise ValueError(f"sides length ({len(s_arr)}) != df_f0 length ({len(df_f0)})")
    is_short = s_arr < 0.0
    sgn = np.where(is_short, -1.0, 1.0)
    out = pd.DataFrame({c: pd.to_numeric(df_f0[c], errors="coerce").to_numpy(dtype=np.float64) for c in cols}, index=df_f0.index)
    for c in _SIGNED_F0_COLS:
        if c in out.columns:
            out[c] = out[c].to_numpy(dtype=np.float64) * sgn
    for c, center in _CENTER_F0_COLS.items():
        if c in out.columns:
            out[c] = (out[c].to_numpy(dtype=np.float64) - center) * sgn
    for b_col, s_col in _SWAP_F0_PAIRS:
        if b_col in out.columns and s_col in out.columns:
            bv, sv = out[b_col].to_numpy(dtype=np.float64).copy(), out[s_col].to_numpy(dtype=np.float64).copy()
            out[b_col], out[s_col] = np.where(is_short, sv, bv), np.where(is_short, bv, sv)
    return out[cols]


def compute_calendar_uniqueness_weights(
    ts_ms: Sequence[int], offsets_bars: Sequence[int], group_ids: Optional[Sequence[Any]] = None, bar_ms: int = B1H,
) -> np.ndarray:
    """Calendar-time uniqueness weights u_i = avg_t(1 / c(t)) over [t_i, t_i + offset*bar_ms), mean=1.0."""
    ts_arr, offs_raw = np.asarray(ts_ms, dtype=np.int64), np.asarray(offsets_bars, dtype=np.float64)
    n = len(ts_arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if len(offs_raw) != n:
        raise ValueError(f"ts_ms length ({n}) != offsets_bars length ({len(offs_raw)})")
    raw_u = np.ones(n, dtype=np.float64)
    if group_ids is None:
        groups = [np.arange(n, dtype=np.int64)]
    else:
        seen: Dict[Any, List[int]] = {}
        for idx, gv in enumerate(np.asarray(group_ids).tolist()):
            seen.setdefault(gv, []).append(idx)
        groups = [np.asarray(ix, dtype=np.int64) for ix in seen.values()]
    for g_idx in groups:
        if len(g_idx) <= 1:
            raw_u[g_idx] = 1.0
            continue
        starts = ts_arr[g_idx]
        spans_b = np.where(np.isfinite(offs_raw[g_idx]) & (offs_raw[g_idx] >= 1.0), np.rint(offs_raw[g_idx]).astype(np.int64), 1)
        ends = starts + np.maximum(1, spans_b) * int(bar_ms)
        pts = np.unique(np.concatenate([starts, ends]))
        s_i, e_i = np.searchsorted(pts, starts), np.searchsorted(pts, ends)
        diff = np.zeros(len(pts), dtype=np.float64)
        np.add.at(diff, s_i, 1.0); np.add.at(diff, e_i, -1.0)
        conc, seg_dt = np.cumsum(diff[:-1]), np.diff(pts).astype(np.float64)
        pref = np.concatenate(([0.0], np.cumsum(np.where(conc > 0.0, seg_dt / np.maximum(1.0, conc), 0.0))))
        raw_u[g_idx] = (pref[e_i] - pref[s_i]) / np.maximum(1.0, (ends - starts).astype(np.float64))
    mean_u = float(np.mean(raw_u))
    return (raw_u / mean_u) if mean_u > 1e-12 else np.ones(n, dtype=np.float64)


def simulate_ladder_with_anatomy(
    ts_a: np.ndarray, h_a: np.ndarray, l_a: np.ndarray, c_a: np.ndarray, atr_a: np.ndarray,
    i: int, d_int: int, sl_m: float, tp1_m: float, tp2_m: float, f1: float, f2: float,
    trail_m: float, max_hold: int, ftuple: Optional[Tuple[np.ndarray, np.ndarray]],
) -> Optional[Dict[str, Any]]:
    """Simulate 1h ladder with exact parity to _uniform_ladder_outcome plus MFE/MAE/TP anatomy."""
    n = len(ts_a)
    if n - 1 - i < 1 or not (atr_a[i] > 0.0) or not (c_a[i] > 0.0):
        return None
    sgn, atr, raw_entry = float(d_int), float(atr_a[i]), float(c_a[i])
    sl_d = float(sl_m) * atr
    stop = raw_entry - sgn * sl_d
    tp1 = raw_entry + sgn * float(tp1_m) * atr if f1 > 0.0 else 0.0
    tp2 = raw_entry + sgn * float(tp2_m) * atr if f2 > 0.0 else 0.0
    be = raw_entry * (1.0 + sgn * BE_BUF)
    rem, gross_f, cost_f, fund_f = 1.0, 0.0, COST_SIDE, 0.0
    tp1_h, tp2_h, best, max_fav_f, max_adv_f = False, False, raw_entry, 0.0, 0.0
    last = min(i + int(max_hold), n - 1)
    exit_idx, reason, done = last, "TIMEOUT", False

    def _leg(px: float, fr: float) -> None:
        nonlocal rem, gross_f, cost_f
        if fr <= 0.0:
            return
        gross_f += fr * sgn * (px - raw_entry) / raw_entry
        cost_f += fr * (px / raw_entry) * COST_SIDE
        rem = max(0.0, rem - fr)

    for j in range(i + 1, last + 1):
        if ftuple is not None and (j - i) % 8 == 0:
            fund_f += (-sgn) * rem * lookup_funding(ftuple, int(ts_a[j]) + B1H)
        hi, lo = float(h_a[j]), float(l_a[j])
        fav = (hi - raw_entry) / raw_entry if sgn > 0 else (raw_entry - lo) / raw_entry
        adv = (raw_entry - lo) / raw_entry if sgn > 0 else (hi - raw_entry) / raw_entry
        max_fav_f, max_adv_f = max(max_fav_f, fav), max(max_adv_f, adv)
        if (lo <= stop) if sgn > 0 else (hi >= stop):
            _leg(stop, rem)
            exit_idx, reason, done = j, ("SL" if not tp1_h else ("TRAIL" if tp2_h else "BE")), True
            break
        if f1 > 0.0 and not tp1_h and ((hi >= tp1) if sgn > 0 else (lo <= tp1)):
            _leg(tp1, min(f1, rem))
            tp1_h, stop = True, (max(stop, be) if sgn > 0 else min(stop, be))
        if f2 > 0.0 and tp1_h and not tp2_h and ((hi >= tp2) if sgn > 0 else (lo <= tp2)):
            _leg(tp2, min(f2, rem))
            tp2_h = True
        if tp2_h and trail_m > 0.0:
            best = max(best, hi) if sgn > 0 else min(best, lo)
            tr_px = best - sgn * float(trail_m) * atr
            stop = max(stop, tr_px) if sgn > 0 else min(stop, tr_px)
    if not done and rem > 1e-9:
        _leg(float(c_a[last]), rem)
    net_f, sl_pct = gross_f + fund_f - cost_f, max(1e-4, sl_d / raw_entry)
    return {
        "open_t": int(ts_a[i]) + B1H, "close_t": int(ts_a[exit_idx]) + B1H, "sl_pct": float(sl_pct),
        "gross_f": float(gross_f + fund_f), "gross_ex_funding_f": float(gross_f), "cost_f": float(cost_f),
        "fund_f": float(fund_f), "net_f": float(net_f), "reason": reason, "mfe_r": float(max_fav_f / sl_pct),
        "mae_r": float(max_adv_f / sl_pct), "mfe_pct": float(max_fav_f * 100.0), "mae_pct": float(max_adv_f * 100.0),
        "duration_bars": int(exit_idx - i), "tp1_hit": bool(tp1_h), "tp2_hit": bool(tp2_h),
        "r_gross": float(gross_f / sl_pct), "r_net": float(net_f / sl_pct),
    }


def classify_technical_trigger_source(sig: Any) -> str:
    """Classify TechnicalAgent signal origin (ML vs RSI fallback vs sweep vs hold)."""
    if isinstance(sig, dict):
        rat, met, dr = str(sig.get("rationale") or ""), sig.get("metrics") or {}, str(sig.get("direction") or "HOLD").upper()
    else:
        rat, met, dr = str(getattr(sig, "rationale", "") or ""), getattr(sig, "metrics", None) or {}, str(getattr(sig, "direction", "HOLD") or "HOLD").upper()
    if dr == "HOLD":
        return "HOLD_NEAR_SR_PENALTY" if "neutralizado" in rat else ("HOLD_RSI_EXHAUSTION" if "Exaust" in rat else "HOLD_NEUTRAL")
    if met.get("structural_sub_rule") == "sweep_trigger" or "Gatilho Estrutural" in rat:
        return "SWEEP_TRIGGER"
    if "Ensemble ML" in rat or "Modelo ML" in rat:
        return "ML_ENSEMBLE"
    if "Pullback institucional" in rat or "Repique corretivo" in rat:
        return "RSI_PULLBACK_REPIQUE"
    return "RSI_MOMENTUM_FALLBACK" if "Neurônio de Momentum Ativo" in rat else "OTHER"


def simulate_unified_ledger_ext(candidates: Sequence[Dict[str, Any]], t0: int, t1: int, allowed_strategies: Optional[set] = None) -> Dict[str, Any]:
    """Chronological unified ledger matching _simulate_unified_ledger + per-trade/daily outputs."""
    ev_list = [e for e in candidates if t0 <= int(e["open_t"]) < t1 and (allowed_strategies is None or e["strategy"] in allowed_strategies)]
    prio = {"SWING_4H": 0, "DIRECTIONAL": 1, "SCALP": 2, "GOLDEN_POT": 3}
    ev_list.sort(key=lambda e: (int(e["open_t"]), prio.get(e["strategy"], 9), SYM_ORDER.get(e["sym"], 50), -float(e.get("rank", 0.0))))
    balance, open_pos, cd_until, streak = INITIAL_CAPITAL, [], {}, {}
    gp_bar_taken, sc_bar_taken, gp_day_cnt, closed_trades, daily_eq = set(), set(), Counter(), [], {}

    def _flush_closed(up_to_ts: int) -> None:
        nonlocal balance, open_pos
        still = []
        for p in sorted(open_pos, key=lambda x: x["close_t"]):
            if p["close_t"] <= up_to_ts:
                balance = max(0.0, balance + p["net_usd"])
                closed_trades.append(p)
                daily_eq[int(p["close_t"] // DAY)] = balance
                sk = (p["strategy"], p["sym"])
                streak[sk] = (streak.get(sk, 0) + 1) if p["net_usd"] < 0 else 0
                if p["strategy"] == "DIRECTIONAL":
                    cd_until[sk] = p["close_t"] + (int(p.get("cd2_ms", 2 * B1H)) if streak[sk] >= 2 else int(p.get("cd1_ms", B1H)))
                elif p["strategy"] == "SCALP":
                    cd_until[sk] = p["close_t"] + (8 if streak[sk] >= 2 else 4) * B15
                elif p["strategy"] == "GOLDEN_POT":
                    cd_until[sk] = p["close_t"] + 12 * B5M
            else:
                still.append(p)
        open_pos = still

    for ev in ev_list:
        ot = int(ev["open_t"])
        _flush_closed(ot)
        st, sym, d_int = ev["strategy"], ev["sym"], int(ev["d"])
        if ot < cd_until.get((st, sym), 0):
            continue
        if st in ("DIRECTIONAL", "SCALP"):
            if any(p["sym"] == sym and p["strategy"] in ("DIRECTIONAL", "SCALP") for p in open_pos) or sum(1 for p in open_pos if p["strategy"] == st and p["d"] == d_int) >= CORR_CAP:
                continue
            if st == "SCALP" and (ot // B15) in sc_bar_taken:
                continue
        elif st == "SWING_4H":
            if any(p["sym"] == sym and p["strategy"] == "SWING_4H" for p in open_pos) or sum(1 for p in open_pos if p["strategy"] == "SWING_4H" and p["d"] == d_int) >= CORR_CAP:
                continue
        elif st == "GOLDEN_POT":
            if (ot // B5M) in gp_bar_taken or gp_day_cnt[ot // DAY] >= 3 or any(p["sym"] == sym and p["strategy"] == "GOLDEN_POT" for p in open_pos) or sum(1 for p in open_pos if p["strategy"] == "GOLDEN_POT") >= 6:
                continue
        used_m = sum(p["margin"] for p in open_pos)
        free_m, lev = max(0.0, balance * MAX_MARGIN_UTIL - used_m), float(ev["lev"])
        desired_m = (balance * BASE_RISK_PCT * float(ev["risk_scale"])) / max(1e-4, float(ev["sl_pct"]) * lev)
        margin = min(desired_m, free_m * 0.95, balance * float(ev["cap_pct"]))
        if margin < 10.0 or (used_m + margin) > balance * MAX_MARGIN_UTIL:
            continue
        notional = margin * lev
        open_pos.append({**ev, "margin": margin, "notional": notional, "net_usd": notional * float(ev["net_f"]), "net_pct": float(ev["net_f"]) * 100.0})
        if st == "SCALP":
            sc_bar_taken.add(ot // B15)
        elif st == "GOLDEN_POT":
            gp_bar_taken.add(ot // B5M); gp_day_cnt[ot // DAY] += 1

    _flush_closed(1 << 60)
    days = max(1.0, (t1 - t0) / DAY)
    d0, d1 = int(t0 // DAY), max(int(t0 // DAY), int(max(t1 - 1, t0) // DAY))
    eq_vals = pd.Series(daily_eq, dtype=float).reindex(np.arange(d0, d1 + 1, dtype=np.int64)).ffill().fillna(INITIAL_CAPITAL).to_numpy(float)
    prev_eq = np.insert(eq_vals[:-1], 0, INITIAL_CAPITAL)
    d_rets = (eq_vals - prev_eq) / np.maximum(1.0, prev_eq)
    peaks = np.maximum.accumulate(np.insert(eq_vals, 0, INITIAL_CAPITAL))[1:]
    max_dd = float(np.max((peaks - eq_vals) / np.maximum(1.0, peaks)) * 100.0) if len(eq_vals) else 0.0
    n_tr = len(closed_trades)
    nets = np.array([x["net_usd"] for x in closed_trades], dtype=float) if n_tr else np.empty(0)
    pcts = np.array([x["net_pct"] for x in closed_trades], dtype=float) if n_tr else np.empty(0)
    nl, ns = sum(1 for x in closed_trades if int(x["d"]) > 0), sum(1 for x in closed_trades if int(x["d"]) < 0)
    skew = (max(nl, ns) / min(nl, ns)) if min(nl, ns) > 0 else (999.0 if max(nl, ns) > 0 else 0.0)
    gp, gl = (float(nets[nets > 0].sum()) if n_tr else 0.0), (float(abs(nets[nets <= 0].sum())) if n_tr else 0.0)
    pf = (gp / gl) if gl > 0 else (999.0 if gp > 0 else 0.0)
    net_pnl = float(eq_vals[-1] - INITIAL_CAPITAL) if len(eq_vals) else 0.0
    metrics = {
        "trades_count": int(n_tr), "n_long": int(nl), "n_short": int(ns), "trade_skew": round(float(skew), 4),
        "days": round(days, 2), "trades_per_day": round(n_tr / days, 4),
        "win_rate_pct": round((int((nets > 0).sum()) / n_tr) * 100.0, 2) if n_tr else 0.0,
        "profit_factor": round(pf, 3), "expectancy_net_pct": round(float(pcts.mean()), 4) if n_tr else 0.0,
        "sharpe_net": round(float(calculate_annualized_sharpe(d_rets, 365.0)), 4), "max_dd_pct": round(max_dd, 2),
        "net_pnl_usd": round(net_pnl, 2), "net_pnl_pct": round((net_pnl / INITIAL_CAPITAL) * 100.0, 2),
    }
    return {"metrics": metrics, "closed_trades": closed_trades, "daily_returns": d_rets}


def collect_other_3_strats(con: Any, raw1h: Dict[str, pd.DataFrame], funding_map: Dict[str, Any], btc_cts: np.ndarray, btc_reg: np.ndarray, ens1h_oos: _DefaultMLEnsemble, cache_db: str, micro_db: str, tmp_dir: str) -> List[Dict[str, Any]]:
    """Collect causal SWING_4H, SCALP 15m, and GOLDEN_POT 5m events under uniform 0.08%/side cost."""
    ev_sw = _collect_swing_4h_events({s: raw1h[s] for s in DIR_SYMS}, funding_map)
    raw15 = {s: load_binance_candles(con, s, "15m") for s in SCALP_SYMS}
    ens15_a = _fit_causal_ens(con, ("BTCUSDT", "DOGEUSDT", "LINKUSDT", "NEARUSDT"), "15m", 50_000, OOS_REF_MS, 8, 1.4, 1.4, "balanced", tmp_dir)
    ens15_b = _fit_causal_ens(con, DIR_SYMS, "15m", 50_000, utc_ms(2026, 6, 1), 8, 1.4, 1.4, "balanced", tmp_dir)
    df5_all = pd.read_sql_query("SELECT symbol, exchange, timestamp, open, high, low, close, volume FROM candles WHERE timeframe='5m' ORDER BY symbol ASC, timestamp ASC", con)
    with mp.get_context("fork").Pool(6) as pool:
        sd15 = dict(pool.map(_build_sd_task, [(s, raw15[s]) for s in SCALP_SYMS]))
    jun26, enr_l = utc_ms(2026, 6, 1), FastCachedEnricher(cache_db, micro_db)
    core_sc = TradingCore(min_consensus_threshold=0.30, technical_agent=TechnicalAgent(model=ens1h_oos, confidence_threshold=0.55))
    core_sc.learning_tracker = None
    ev_sc: List[Dict[str, Any]] = []
    for sym in SCALP_SYMS:
        sd = sd15[sym]; d200, _, b_reg = align_h1_context(sd, raw1h[sym], btc_cts, btc_reg)
        pr = np.where((sd.ts < jun26)[:, None], ens15_a.predict_proba(sd.df), ens15_b.predict_proba(sd.df))
        c, o, atr, kc_hi, kc_lo = sd.c, sd.o, sd.atr, sd.kc_mid + 1.5 * sd.atr, sd.kc_mid - 1.5 * sd.atr
        sqz = (sd.df["bb_high"].astype(float).to_numpy() < kc_hi) & (sd.df["bb_low"].astype(float).to_numpy() > kc_lo)
        sqz2 = np.r_[False, sqz[:-1]] & np.r_[False, False, sqz[:-2]]
        vz, natr = pd.to_numeric(sd.df["volume_zscore_20"], errors="coerce").to_numpy(float), (atr / np.where(c > 0.0, c, np.nan)) * 10_000.0
        ok = (np.arange(sd.n) >= 3) & sqz2 & np.isfinite(atr) & (atr > 0) & (c > 0) & np.isfinite(d200) & (vz >= 1.0) & (natr >= 35.0)
        b_tr, s_tr = ok & (c > o) & (c > kc_hi) & (d200 >= 0.0) & (pr[:, 1] >= 0.45) & (pr[:, 1] > pr[:, 2]), ok & (c < o) & (c < kc_lo) & (d200 <= 0.0) & (pr[:, 2] >= 0.45) & (pr[:, 2] > pr[:, 1])
        for i in np.nonzero(b_tr | s_tr)[0]:
            ts = int(sd.ts[i])
            if ts < OOS_REF_MS or np.any(np.diff(sd.ts[i : min(i + 31, sd.n)]) > 1_800_000):
                continue
            want = "BUY" if b_tr[i] else "SELL"
            ctx = enr_l.enrich(sym, {**sd.df.iloc[i].to_dict(), "symbol": sym, "regime": str(b_reg[i])}, sd.df.iloc[max(0, i - 199) : i + 1], ts + B15, timeframe="15m")
            sig = core_sc.evaluate_market_deterministic(ctx, sym, float(c[i]), float(atr[i]), ts)
            if sig.is_vetoed or sig.direction != want or float(sig.confidence) < CONF_MIN:
                continue
            out = _uniform_ladder_outcome(sd.ts, sd.h, sd.l, sd.c, sd.atr, int(i), (1 if want == "BUY" else -1), B15, SCALP_P.sl_atr_mult, 0.0, 0.0, SCALP_P.tp3_atr_mult, 0.0, 0.0, 0.0, SCALP_P.max_holding_bars, funding_map.get(sym))
            if out is not None:
                ev_sc.append({"strategy": "SCALP", "sym": sym, "d": (1 if want == "BUY" else -1), "lev": float(decide_leverage(float(sig.confidence), atr_pct=max(float(atr[i]) / float(c[i]), 0.0025), regime_alignment=True, timeframe="15m", max_leverage=3.0)), "risk_scale": 0.50, "cap_pct": 0.20, **out})

    df5_all["_prio"] = np.where(df5_all["exchange"] == "binance", 0, 1)
    df5_all = df5_all.sort_values(["symbol", "timestamp", "_prio"]).drop_duplicates(["symbol", "timestamp"], keep="first")
    segs, dir_set = [], set(DIR_SYMS)
    for sym, grp in df5_all.groupby("symbol", sort=True):
        ss = str(sym).strip().upper()
        if ss in dir_set or ss in STABLECOIN_EXCLUSIONS or GoldenPotAgent.extract_base_asset(ss) in ALL_TRADFI or len(grp) <= 1:
            continue
        g = grp.iloc[:-1][["timestamp", "open", "high", "low", "close", "volume"]].sort_values("timestamp").reset_index(drop=True)
        brks = [0] + (np.where(np.diff(g["timestamp"].to_numpy(np.int64)) > 900_000)[0] + 1).tolist() + [len(g)]
        for b0, b1 in zip(brks[:-1], brks[1:]):
            if b1 - b0 >= 250:
                segs.append((len(segs), ss, g.iloc[b0:b1].copy().reset_index(drop=True)))
    btc_c = raw1h["BTCUSDT"]["close"].astype(float)
    btc_d200 = ((btc_c - (s200 := btc_c.rolling(200, min_periods=200).mean())) / s200).to_numpy(float)
    btc_cts_5, ev_gp = raw1h["BTCUSDT"]["timestamp"].to_numpy(np.int64) + B1H, []
    with mp.get_context("fork").Pool(6) as pool:
        for res_seg in pool.imap_unordered(_gp_seg_worker, segs, chunksize=8):
            if res_seg is None:
                continue
            _sid, sym, df_s, cands = res_seg
            ts_s, h_s, l_s, c_s, atr_s = df_s["timestamp"].to_numpy(np.int64), df_s["high"].to_numpy(float), df_s["low"].to_numpy(float), df_s["close"].to_numpy(float), df_s["atr_14"].to_numpy(float)
            for cd in cands:
                c5_ts = int(cd["ts"]) + B5M
                ib = int(np.searchsorted(btc_cts_5, c5_ts, side="right")) - 1
                if is_macro_btc_blocked(cd["dir"], float(btc_d200[ib]) if ib >= 0 else None, 0.015):
                    continue
                reg_gp, i_idx = (str(btc_reg[min(max(ib, 0), len(btc_reg) - 1)]) if ib >= 0 else "SIDEWAYS_RANGE"), int(cd["i"])
                ctx = enr_l.enrich(sym, {**df_s.iloc[i_idx].to_dict(), "symbol": sym, "regime": reg_gp}, df_s.iloc[max(0, i_idx - 199) : i_idx + 1], c5_ts, timeframe="5m")
                sig = core_sc.evaluate_market_deterministic(ctx, sym, float(cd["c"]), float(cd["atr"]), int(cd["ts"]))
                if sig.is_vetoed or sig.direction != cd["dir"] or float(sig.confidence) < CONF_MIN:
                    continue
                out = _uniform_ladder_outcome(ts_s, h_s, l_s, c_s, atr_s, i_idx, (1 if cd["dir"] == "BUY" else -1), B5M, float(cd["sl_m"]), GP_P.tp1_atr_mult, GP_P.tp2_atr_mult, 0.0, GP_P.tp1_fraction, GP_P.tp2_fraction, GP_P.trail_atr_mult, GP_P.max_holding_bars, None)
                if out is not None:
                    ev_gp.append({"strategy": "GOLDEN_POT", "sym": sym, "d": (1 if cd["dir"] == "BUY" else -1), "lev": float(decide_leverage(float(sig.confidence), atr_pct=float(cd["atr"]) / float(cd["c"]), regime_alignment=True, timeframe="5m", max_leverage=2.0)), "risk_scale": 0.30, "cap_pct": 0.15, "rank": float(cd["rank"]), **out})
    enr_l.close()
    return ev_sw + ev_sc + ev_gp


def _agg_trade_slice(trades: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {"n": 0, "n_long": 0, "n_short": 0, "wr_pct": 0.0, "pf": 0.0, "net_usd": 0.0, "gross_ex_funding_usd": 0.0, "cost_usd": 0.0, "fund_usd": 0.0, "sum_r_net": 0.0, "avg_net_bps": 0.0}
    nets, nots = np.array([float(t.get("net_usd", 0.0)) for t in trades], float), np.array([float(t.get("notional", 1000.0)) for t in trades], float)
    gf = np.array([float(t.get("gross_ex_funding_f", t.get("gross_f", 0.0) - t.get("fund_f", 0.0))) for t in trades], float)
    cf, ff, nf = np.array([float(t.get("cost_f", 0.0)) for t in trades], float), np.array([float(t.get("fund_f", 0.0)) for t in trades], float), np.array([float(t.get("net_f", 0.0)) for t in trades], float)
    rn = np.array([float(t.get("r_net", 0.0)) for t in trades], float)
    gp, gl = float(nets[nets > 0].sum()), float(abs(nets[nets <= 0].sum()))
    return {"n": int(n), "n_long": int(sum(1 for t in trades if int(t.get("d", 0)) > 0)), "n_short": int(sum(1 for t in trades if int(t.get("d", 0)) < 0)), "wr_pct": round(100.0 * float((nets > 0).mean()), 2), "pf": round((gp / gl) if gl > 0 else (999.0 if gp > 0 else 0.0), 4), "net_usd": round(float(nets.sum()), 2), "gross_ex_funding_usd": round(float((gf * nots).sum()), 2), "cost_usd": round(float((cf * nots).sum()), 2), "fund_usd": round(float((ff * nots).sum()), 2), "sum_r_net": round(float(rn.sum()), 4), "avg_net_bps": round(float(nf.mean()) * 10_000.0, 2)}


def _build_regime_matrix(trades: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    syms, regs = sorted({str(t.get("sym")) for t in trades}), sorted({str(t.get("reg", "UNKNOWN")) for t in trades})
    sym_reg_side = {s: {r: {"ALL": _agg_trade_slice([t for t in trades if t.get("sym") == s and t.get("reg") == r]), "LONG": _agg_trade_slice([t for t in trades if t.get("sym") == s and t.get("reg") == r and int(t.get("d", 0)) > 0]), "SHORT": _agg_trade_slice([t for t in trades if t.get("sym") == s and t.get("reg") == r and int(t.get("d", 0)) < 0])} for r in sorted({str(t.get("reg", "UNKNOWN")) for t in trades if t.get("sym") == s})} for s in syms}
    return {"by_symbol": {s: _agg_trade_slice([t for t in trades if t.get("sym") == s]) for s in syms}, "by_regime": {r: _agg_trade_slice([t for t in trades if t.get("reg") == r]) for r in regs}, "by_side": {"LONG": _agg_trade_slice([t for t in trades if int(t.get("d", 0)) > 0]), "SHORT": _agg_trade_slice([t for t in trades if int(t.get("d", 0)) < 0])}, "symbol_regime_side": sym_reg_side}


def _dist_stats(arr: np.ndarray) -> Dict[str, float]:
    if len(arr) == 0:
        return {"mean": 0.0, "median": 0.0, "p75": 0.0, "p90": 0.0}
    return {"mean": round(float(arr.mean()), 3), "median": round(float(np.median(arr)), 3), "p75": round(float(np.percentile(arr, 75)), 3), "p90": round(float(np.percentile(arr, 90)), 3)}


def _build_economic_anatomy(trades_oos: Sequence[Dict[str, Any]], bar_records: Sequence[Dict[str, Any]], sd1h: Dict[str, Any], funding_map: Dict[str, Any], t0: Optional[int] = None, t1: Optional[int] = None) -> Dict[str, Any]:
    n = len(trades_oos)
    win_tr = [t for t in trades_oos if float(t.get("net_usd", 0.0)) > 0.0]
    los_tr = [t for t in trades_oos if float(t.get("net_usd", 0.0)) <= 0.0]
    arr_of = lambda trs, k: np.array([float(t.get(k, 0.0)) for t in trs], float)  # noqa: E731
    mfe_r, mae_r = arr_of(trades_oos, "mfe_r"), arr_of(trades_oos, "mae_r")
    mfe_p, mae_p = arr_of(trades_oos, "mfe_pct"), arr_of(trades_oos, "mae_pct")
    w_mfe_r, l_mfe_r = arr_of(win_tr, "mfe_r"), arr_of(los_tr, "mfe_r")
    w_mae_r, l_mae_r = arr_of(win_tr, "mae_r"), arr_of(los_tr, "mae_r")
    w_mfe_p, l_mfe_p = arr_of(win_tr, "mfe_pct"), arr_of(los_tr, "mfe_pct")
    w_mae_p, l_mae_p = arr_of(win_tr, "mae_pct"), arr_of(los_tr, "mae_pct")
    dur, w_dur, l_dur = arr_of(trades_oos, "duration_bars"), arr_of(win_tr, "duration_bars"), arr_of(los_tr, "duration_bars")

    oos_cands: List[Dict[str, Any]] = []
    for br in bar_records:
        if br.get("d0_pass") and int(br.get("open_t", 0)) >= OOS_REF_MS and br.get("d") in (-1, 1):
            sym, i_b, d_int = str(br["sym"]), int(br["i"]), int(br["d"])
            s_d = sd1h.get(sym)
            out = simulate_ladder_with_anatomy(s_d.ts, s_d.h, s_d.l, s_d.c, s_d.atr, i_b, d_int, DIR_P.sl_atr_mult, DIR_P.tp1_atr_mult, DIR_P.tp2_atr_mult, DIR_P.tp1_fraction, DIR_P.tp2_fraction, DIR_P.trail_atr_mult, DIR_P.max_holding_bars, funding_map.get(sym)) if s_d is not None else None
            if out is not None:
                oos_cands.append({"strategy": "DIRECTIONAL", "sym": sym, "i": i_b, "ts": int(br["ts"]), "d": d_int, "lev": float(br.get("lev", 2.0)), "risk_scale": 1.0, "cap_pct": 0.25, **out})
    src_ev = oos_cands if oos_cands else list(trades_oos)
    eff_t0 = int(t0) if t0 is not None else min((int(x["open_t"]) for x in src_ev), default=OOS_REF_MS)
    eff_t1 = int(t1) if t1 is not None else (max((int(x["open_t"]) for x in src_ev), default=OOS_REF_MS + B1H) + B1H)
    cd_sens = {f"{cd_h}h": simulate_unified_ledger_ext([{**x, "cd1_ms": cd_h * B1H, "cd2_ms": 2 * cd_h * B1H} for x in src_ev], eff_t0, eff_t1, {"DIRECTIONAL"})["metrics"] for cd_h in (1, 4, 12, 24)}

    natr_pairs = []
    for t in trades_oos:
        nv = t.get("natr_14")
        if nv is None and (sd_t := sd1h.get(str(t.get("sym")))) is not None and "i" in t:
            nv = float(sd_t.df["natr_14"].iloc[int(t["i"])])
        if nv is not None and np.isfinite(float(nv)):
            natr_pairs.append((float(nv), t))
    natr_q: Dict[str, Any] = {}
    if natr_pairs:
        q25, q50, q75 = (round(float(x), 4) for x in np.percentile([p[0] for p in natr_pairs], [25, 50, 75]))
        natr_q["thresholds"] = {"q25": q25, "q50": q50, "q75": q75}
        natr_q["Q1_low"] = _agg_trade_slice([t for v, t in natr_pairs if v <= q25])
        natr_q["Q2"] = _agg_trade_slice([t for v, t in natr_pairs if q25 < v <= q50])
        natr_q["Q3"] = _agg_trade_slice([t for v, t in natr_pairs if q50 < v <= q75])
        natr_q["Q4_high"] = _agg_trade_slice([t for v, t in natr_pairs if v > q75])
    conf_buckets = {lbl: _agg_trade_slice([t for t in trades_oos if lo <= float(t.get("dec_conf", 0.70)) < hi]) for lbl, lo, hi in (("0.70_0.75", 0.70, 0.75), ("0.75_0.80", 0.75, 0.80), ("0.80_0.85", 0.80, 0.85), ("0.85_1.00", 0.85, 1.01))}

    return {
        "oos_totals": _agg_trade_slice(trades_oos),
        "per_trade_avg_bps": {k: (round(10_000.0 * float(np.mean([t.get(fk, 0.0) for t in trades_oos])), 2) if n else 0.0) for k, fk in (("gross_ex_funding", "gross_ex_funding_f"), ("cost", "cost_f"), ("funding", "fund_f"), ("net", "net_f"))},
        "exit_reasons": dict(Counter(str(t.get("reason", "NA")) for t in trades_oos)),
        "tp1_hit_rate_pct": round(100.0 * float(np.mean([bool(t.get("tp1_hit")) for t in trades_oos])), 2) if n else 0.0,
        "tp2_hit_rate_pct": round(100.0 * float(np.mean([bool(t.get("tp2_hit")) for t in trades_oos])), 2) if n else 0.0,
        "mfe_mae": {
            "overall_r": {"mfe": _dist_stats(mfe_r), "mae": _dist_stats(mae_r)},
            "overall_pct": {"mfe": _dist_stats(mfe_p), "mae": _dist_stats(mae_p)},
            "winners_r": {"mfe": _dist_stats(w_mfe_r), "mae": _dist_stats(w_mae_r)},
            "losers_r": {"mfe": _dist_stats(l_mfe_r), "mae": _dist_stats(l_mae_r)},
            "winners_pct": {"mfe": _dist_stats(w_mfe_p), "mae": _dist_stats(w_mae_p)},
            "losers_pct": {"mfe": _dist_stats(l_mfe_p), "mae": _dist_stats(l_mae_p)},
            "losers_pct_mfe_ge_1r": round(100.0 * float(np.mean(l_mfe_r >= 1.0)), 2) if len(l_mfe_r) else 0.0,
        },
        "duration_bars": {"overall": _dist_stats(dur), "winners": _dist_stats(w_dur), "losers": _dist_stats(l_dur)},
        "natr_14_quartiles_oos": natr_q,
        "dec_conf_buckets_oos": conf_buckets,
        "cooldown_sensitivity_oos": cd_sens,
    }


def run_forensic_autopsy(bar_records: Sequence[Dict[str, Any]], d0_trades_all: Sequence[Dict[str, Any]], d0_trades_oos: Sequence[Dict[str, Any]], sd1h: Dict[str, Any], funding_map: Dict[str, Any], t0: Optional[int] = None, t1: Optional[int] = None) -> Dict[str, Any]:
    """Run 4-part forensic autopsy of production DIRECTIONAL 1h (D0_PROD)."""
    oos_bars = [b for b in bar_records if int(b.get("open_t", 0)) >= OOS_REF_MS]
    src_bars = oos_bars if oos_bars else list(bar_records)
    n_bars = max(1, len(src_bars))
    trig_bars = Counter(str(b.get("trigger_source", "UNKNOWN")) for b in src_bars)
    ml_ge_55 = sum(1 for b in src_bars if max(float(b.get("ml_pb", 0.0)), float(b.get("ml_ps", 0.0))) >= 0.55)
    ml_ge_65 = sum(1 for b in src_bars if max(float(b.get("ml_pb", 0.0)), float(b.get("ml_ps", 0.0))) >= 0.65)
    max_ml_p = max((max(float(b.get("ml_pb", 0.0)), float(b.get("ml_ps", 0.0))) for b in src_bars), default=0.0)
    conf_bands = {
        "lt_0.55": sum(1 for b in src_bars if b.get("dec_dir") in ("BUY", "SELL") and float(b.get("dec_conf", 0.0)) < 0.55),
        "0.55_to_0.70_suppressed": sum(1 for b in src_bars if b.get("dec_dir") in ("BUY", "SELL") and 0.55 <= float(b.get("dec_conf", 0.0)) < 0.70),
        "ge_0.70_passed": sum(1 for b in src_bars if b.get("dec_dir") in ("BUY", "SELL") and float(b.get("dec_conf", 0.0)) >= 0.70),
    }
    return {
        "trigger_source_breakdown": {
            "oos_bar_counts": dict(trig_bars), "oos_bar_shares_pct": {k: round(100.0 * v / n_bars, 3) for k, v in trig_bars.items()},
            "ml_activation_audit": {"bars_evaluated": len(src_bars), "ml_prob_ge_055_bars": ml_ge_55, "ml_prob_ge_065_bars": ml_ge_65, "ml_prob_ge_055_pct": round(100.0 * ml_ge_55 / n_bars, 4), "max_ml_proba_observed": round(float(max_ml_p), 4)},
            "oos_trades_by_trigger": {s: _agg_trade_slice([t for t in d0_trades_oos if str(t.get("trigger_source", "UNKNOWN")) == s]) for s in sorted({str(t.get("trigger_source", "UNKNOWN")) for t in d0_trades_oos})},
            "all_trades_by_trigger": {s: _agg_trade_slice([t for t in d0_trades_all if str(t.get("trigger_source", "UNKNOWN")) == s]) for s in sorted({str(t.get("trigger_source", "UNKNOWN")) for t in d0_trades_all})},
        },
        "regime_symbol_side_matrix": {"oos_ref": _build_regime_matrix(d0_trades_oos), "all_history": _build_regime_matrix(d0_trades_all)},
        "committee_and_threshold_audit": {
            "bars_evaluated": len(src_bars), "decision_direction_counts": dict(Counter(str(b.get("dec_dir", "HOLD")) for b in src_bars)),
            "conf_min_070_suppression": conf_bands,
            "vetoes_and_sr": {"risk_sentinel_p1": sum(1 for b in src_bars if b.get("veto_p1")), "risk_sentinel_p2": sum(1 for b in src_bars if b.get("veto_p2")), "near_sr_blocked": sum(1 for b in src_bars if b.get("sr_blocked"))},
            "agent_vote_distributions": {
                "OrderFlow_flow_source": dict(Counter(str(b.get("of_flow_source", "none")) for b in src_bars)),
                "OnChain_direction": dict(Counter(str(b.get("onch_dir", "HOLD")) for b in src_bars)),
                "Macro_direction": dict(Counter(str(b.get("macro_dir", "HOLD")) for b in src_bars)),
                "Sentiment_direction": dict(Counter(str(b.get("sent_dir", "HOLD")) for b in src_bars)),
            },
        },
        "economic_anatomy": _build_economic_anatomy(d0_trades_oos, bar_records, sd1h, funding_map, t0=t0, t1=t1),
    }
