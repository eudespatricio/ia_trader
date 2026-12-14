#!/usr/bin/env python3
"""scripts/eval_s9b_portfolio_reference.py - Wave S9-B Consolidated 4-Strategy Portfolio Reference (A9)."""
from __future__ import annotations

import argparse, json, math, multiprocessing as mp, os, shutil, sys, tempfile, time, warnings
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

for _k, _v in (("OMP_NUM_THREADS", "12"), ("OPENBLAS_NUM_THREADS", "2"), ("MKL_NUM_THREADS", "2"), ("MALLOC_ARENA_MAX", "2")):
    os.environ.setdefault(_k, _v)

import numpy as np, pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

from agents.golden_pot_agent import GoldenPotAgent, NON_CRYPTO_BASE_EXCLUSIONS, STABLECOIN_EXCLUSIONS  # noqa: E402
from agents.technical_agent import TechnicalAgent, _DefaultMLEnsemble, _disable_estimator_parallelism  # noqa: E402
from core import TradingCore  # noqa: E402
from data.feature_engineering import FeatureEngineer  # noqa: E402
from data.swing_4h_strategy import SWING_4H_BAR_MS, SWING_4H_COOLDOWN_BARS, SWING_4H_MAX_HOLDING_BARS, SWING_4H_SL_ATR_MULT, SWING_4H_TRAIL_ATR_MULT, compute_swing_4h_indicators, evaluate_swing_4h_entry, resample_1h_to_closed_4h, should_exit_swing_4h_channel  # noqa: E402
from learning_tracker import DEFAULT_ML_1H_MAX_CANDLES, ML_1H_TRAINING_SYMBOLS, ModelEvolutionManager  # noqa: E402
from leverage_policy import decide_leverage  # noqa: E402
from model_trainer import DEAD_ML_FEATURES, F0_TECH_NON_STATIONARY_EXTRA, ModelTrainer, PurgedTimeSeriesSplit  # noqa: E402
from scripts.eval_golden_pot_s6_oos import EXTRA_TRADFI_BASES, is_climax_blocked, is_macro_btc_blocked  # noqa: E402
from scripts.eval_s8_wave1_oos import CONF_MIN, CORR_CAP, DIR_SYMS, SCALP_SYMS, SYM_ORDER, _build_sd_task, align_h1_context, compute_btc_1h_regimes, load_binance_candles, utc_ms  # noqa: E402
from scripts.majors_s6_sim import B15, B1H, DAY, FastCachedEnricher, _PrecomputedEnsemble, lookup_funding, load_funding_map, ro_connect, sanitize_json  # noqa: E402
from scripts.run_paper_simulation import PaperTradingDaemon  # noqa: E402
from smart_trade import STRATEGY_PROFILES  # noqa: E402
from statistical_rigor import calculate_annualized_sharpe, log_trial  # noqa: E402

CACHE_DB, MICRO_DB = os.path.join(ROOT, "datasets", "market_cache.db"), os.path.join(ROOT, "datasets", "microstructure.db")
OUT_REF = os.path.join(ROOT, "docs", "pilot_backtest_reference.json")
OOS_SPLIT_MS = utc_ms(2025, 11, 20)
PILOT_MS = int(datetime(2026, 11, 20, 13, 15, 34, tzinfo=timezone.utc).timestamp() * 1000)
INITIAL_CAPITAL, TAKER_FEE, SLIP, COST_SIDE = 10_000.0, 0.0006, 0.0002, 0.0008
BE_BUF, MAX_MARGIN_UTIL, BASE_RISK_PCT = 0.0004, 0.85, 0.01
B5M = 300_000
ALL_TRADFI = NON_CRYPTO_BASE_EXCLUSIONS | EXTRA_TRADFI_BASES
NON_STAT = ({"timestamp", "open", "high", "low", "close", "volume", "quote_volume", "sma_20", "sma_50", "sma_200", "ema_9", "ema_21", "bb_high", "bb_mid", "bb_low", "obv", "vol_sma_20", "atr_14", "nearest_bsl", "nearest_ssl"} | set(DEAD_ML_FEATURES) | set(F0_TECH_NON_STATIONARY_EXTRA))
OPT_NAN = frozenset({"dist_resistance_pct", "dist_support_pct"})
DIR_P, SCALP_P, GP_P, GW = STRATEGY_PROFILES["DIRECTIONAL"], STRATEGY_PROFILES["SCALP"], STRATEGY_PROFILES["GOLDEN_POT"], {}


def log(msg: str) -> None: print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _iso(ms: int) -> str: return datetime.fromtimestamp(ms / 1000.0, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fit_causal_ens(con: Any, syms: Sequence[str], tf: str, max_c: int, cutoff_ms: int, h: int, tp: float, sl: float, cw: Optional[str], tmp_dir: str) -> _DefaultMLEnsemble:
    bar_ms, fe, per_sym = (B1H if tf == "1h" else B15), FeatureEngineer(), {}
    for sym in syms:
        raw = ModelEvolutionManager._load_symbol_candles_from_conn(con, sym, tf, max_c)
        raw = raw[raw["timestamp"] < int(cutoff_ms)].reset_index(drop=True)
        if len(raw) < 400: continue
        dff = fe.compute_all_features(raw, drop_na=False)
        if "nearest_bsl" in dff.columns and "dist_resistance_pct" in dff.columns:
            dff.loc[dff["nearest_bsl"].isna() | (dff["nearest_bsl"] <= 0.0), "dist_resistance_pct"] = np.nan
        if "nearest_ssl" in dff.columns and "dist_support_pct" in dff.columns:
            dff.loc[dff["nearest_ssl"].isna() | (dff["nearest_ssl"] <= 0.0), "dist_support_pct"] = np.nan
        if len(dff) > 210: dff = dff.iloc[210:].reset_index(drop=True)
        if len(dff) >= 250: per_sym[sym] = dff
    used = list(per_sym.keys())
    fcols = [c for c in per_sym[used[0]].select_dtypes(include=["number"]).columns
             if c not in NON_STAT and all(c in d.columns for d in per_sym.values()) and (c in OPT_NAN or all(d[c].notna().mean() > 0.95 for d in per_sym.values()))]
    base_cols, max_entry, pairs = ["timestamp", "open", "high", "low", "close", "atr_14"], int(cutoff_ms) - int(h) * bar_ms, []
    for mt in ("lgbm", "rf"):
        tr = ModelTrainer(model_type=mt, horizon=h, multiple_tp=tp, multiple_sl=sl, confidence_threshold=(0.50 if tf == "1h" else 0.45),
                          n_jobs=12, models_dir=tmp_dir, calibration_method="platt", class_weight=cw)
        xp, yp, tp_a = [], [], []
        for dff in per_sym.values():
            sub = dff[base_cols + fcols].copy().replace([np.inf, -np.inf], np.nan)
            if mt == "lgbm":
                fz = [c for c in sub.columns if c not in OPT_NAN]; sub[fz] = sub[fz].fillna(0.0)
            else: sub = sub.fillna(0.0)
            xs, ys = tr.prepare_dataset(sub, feature_columns=fcols)
            ts_s = sub.loc[xs.index, "timestamp"].to_numpy(np.int64); keep = ts_s < max_entry
            xp.append(xs.loc[keep].reset_index(drop=True)); yp.append(ys.loc[keep].reset_index(drop=True)); tp_a.append(ts_s[keep])
        xc, yc, tc = pd.concat(xp, ignore_index=True), pd.concat(yp, ignore_index=True), np.concatenate(tp_a)
        ord_i = np.argsort(tc, kind="mergesort")
        X, y, tss = xc.iloc[ord_i].reset_index(drop=True), yc.iloc[ord_i].reset_index(drop=True), tc[ord_i]
        assert int(tss[-1]) + int(h) * bar_ms < int(cutoff_ms)
        emb = PurgedTimeSeriesSplit(horizon_embargo=h).resolve_embargo_ms(tss, embargo_ms=float(h) * float(bar_ms))
        pairs.append((_disable_estimator_parallelism(tr._fit_with_optional_calibration(X, y, np.arange(len(X), dtype=int), ts_arr=tss, eff_embargo_ms=emb, random_state=42)), list(fcols)))
    return _DefaultMLEnsemble(models_with_features=pairs)


def _uniform_ladder_outcome(
    ts_a: np.ndarray, h_a: np.ndarray, l_a: np.ndarray, c_a: np.ndarray, atr_a: np.ndarray,
    i: int, d_int: int, bar_ms: int, sl_m: float, tp1_m: float, tp2_m: float, tp3_m: float,
    f1: float, f2: float, trail_m: float, max_hold: int, ftuple: Optional[Tuple[np.ndarray, np.ndarray]],
) -> Optional[Dict[str, Any]]:
    """Simulate position under UNIFORM 0.08%/side stress costs (0.06% fee + 0.02% slip on every fill leg) + real 8h funding."""
    n = len(ts_a)
    if n - 1 - i < 1 or not (atr_a[i] > 0.0) or not (c_a[i] > 0.0): return None
    sgn, atr, raw_entry = float(d_int), float(atr_a[i]), float(c_a[i])
    sl_d = sl_m * atr
    stop = raw_entry - sgn * sl_d
    tp1 = raw_entry + sgn * tp1_m * atr if f1 > 0.0 else 0.0
    tp2 = raw_entry + sgn * tp2_m * atr if f2 > 0.0 else 0.0
    tp3 = raw_entry + sgn * tp3_m * atr if tp3_m > 0.0 else 0.0
    be = raw_entry * (1.0 + sgn * BE_BUF)
    rem, gross_f, cost_f, fund_f = 1.0, 0.0, COST_SIDE, 0.0
    tp1_h, tp2_h, best = False, False, raw_entry
    last = min(i + max_hold, n - 1)
    exit_idx, reason, done = last, "TIMEOUT", False
    fund_step = max(1, int(round(28_800_000 / bar_ms)))

    def _leg(px: float, fr: float) -> None:
        nonlocal rem, gross_f, cost_f
        if fr <= 0.0: return
        gross_f += fr * sgn * (px - raw_entry) / raw_entry
        cost_f += fr * (px / raw_entry) * COST_SIDE
        rem = max(0.0, rem - fr)

    for j in range(i + 1, last + 1):
        if ftuple is not None and (j - i) % fund_step == 0:
            fund_f += (-sgn) * rem * lookup_funding(ftuple, int(ts_a[j]) + bar_ms)
        hi, lo = float(h_a[j]), float(l_a[j])
        if (lo <= stop) if sgn > 0 else (hi >= stop):
            _leg(stop, rem); exit_idx, reason, done = j, ("SL" if not tp1_h else ("TRAIL" if tp2_h else "BE")), True; break
        if tp3_m > 0.0 and ((hi >= tp3) if sgn > 0 else (lo <= tp3)):
            _leg(tp3, rem); exit_idx, reason, done = j, "TP3", True; break
        if f1 > 0.0 and not tp1_h and ((hi >= tp1) if sgn > 0 else (lo <= tp1)):
            _leg(tp1, min(f1, rem)); tp1_h, stop = True, (max(stop, be) if sgn > 0 else min(stop, be))
        if f2 > 0.0 and tp1_h and not tp2_h and ((hi >= tp2) if sgn > 0 else (lo <= tp2)):
            _leg(tp2, min(f2, rem)); tp2_h = True
        if tp2_h and trail_m > 0.0:
            best = max(best, hi) if sgn > 0 else min(best, lo)
            tr_px = best - sgn * trail_m * atr
            stop = max(stop, tr_px) if sgn > 0 else min(stop, tr_px)
    if not done and rem > 1e-9:
        _leg(float(c_a[last]), rem)
    net_f = gross_f + fund_f - cost_f
    return {"open_t": int(ts_a[i]) + bar_ms, "close_t": int(ts_a[exit_idx]) + bar_ms, "sl_pct": max(1e-4, sl_d / raw_entry),
            "gross_f": float(gross_f + fund_f), "cost_f": float(cost_f), "fund_f": float(fund_f), "net_f": float(net_f), "reason": reason}


def _dir_pool_init() -> None:
    GW["enr"] = FastCachedEnricher(GW["cache_db"], GW["micro_db"])
    GW["core_is"] = TradingCore(min_consensus_threshold=0.30, technical_agent=TechnicalAgent(model=GW["pe_is"], confidence_threshold=0.55))
    GW["core_oos"] = TradingCore(min_consensus_threshold=0.30, technical_agent=TechnicalAgent(model=GW["pe_oos"], confidence_threshold=0.55))
    GW["core_is"].learning_tracker = GW["core_oos"].learning_tracker = None


def _dir_worker(task: Tuple[str, int]) -> Optional[Dict[str, Any]]:
    sym, i = task; sd = GW["sd1h"][sym]; ts = int(sd.ts[i]); reg = str(GW["reg1h"][sym][i])
    row = {**sd.df.iloc[i].to_dict(), "symbol": sym, "regime": reg}
    ctx = GW["enr"].enrich(sym, row, sd.df.iloc[max(0, i - 199) : i + 1], ts + B1H, timeframe="1h")
    pe, core = (GW["pe_is"], GW["core_is"]) if ts < OOS_SPLIT_MS else (GW["pe_oos"], GW["core_oos"])
    pe.set_active_symbol(sym)
    sig = core.evaluate_market_deterministic(ctx, sym, float(sd.c[i]), float(sd.atr[i]), ts)
    if sig.is_vetoed or sig.direction not in ("BUY", "SELL") or float(sig.confidence) < CONF_MIN: return None
    if PaperTradingDaemon._directional_near_sr_blocked(sig.direction, row) is not None: return None
    lev = decide_leverage(float(sig.confidence), atr_pct=float(sd.atr[i]) / float(sd.c[i]), regime_alignment=True, timeframe="1h", max_leverage=3.0)
    return {"strategy": "DIRECTIONAL", "sym": sym, "i": i, "ts": ts, "open_t": ts + B1H, "d": (1 if sig.direction == "BUY" else -1), "conf": float(sig.confidence), "lev": float(lev), "risk_scale": 1.0, "cap_pct": 0.25}


def _gp_seg_worker(item: Tuple[int, str, pd.DataFrame]) -> Optional[Tuple[int, str, pd.DataFrame, List[Dict[str, Any]]]]:
    seg_id, sym, seg_raw = item
    dff = FeatureEngineer.compute_all_features(seg_raw, drop_na=False)
    sma = pd.to_numeric(dff["sma_200"], errors="coerce").to_numpy(float)
    df = dff.loc[np.isfinite(sma) & (sma > 0.0)].copy().reset_index(drop=True)
    if len(df) <= GP_P.max_holding_bars + 20: return None
    df["atr_median"] = df["atr_14"].shift(1).rolling(48, min_periods=20).median()
    ts_a, o_a, h_a, l_a, c_a = df["timestamp"].to_numpy(np.int64), df["open"].to_numpy(float), df["high"].to_numpy(float), df["low"].to_numpy(float), df["close"].to_numpy(float)
    atr_a, med_a, vz_a = df["atr_14"].to_numpy(float), df["atr_median"].to_numpy(float), df["volume_zscore_20"].to_numpy(float)
    rsi_a = df["rsi_14"].to_numpy(float) if "rsi_14" in df.columns else np.full(len(df), 50.0)
    ph12, pl12 = df["high"].shift(1).rolling(12, min_periods=12).max().to_numpy(float), df["low"].shift(1).rolling(12, min_periods=12).min().to_numpy(float)
    cands: List[Dict[str, Any]] = []
    for i in range(12, len(df) - GP_P.max_holding_bars):
        o, h, l, c, atr, med, vz = float(o_a[i]), float(h_a[i]), float(l_a[i]), float(c_a[i]), float(atr_a[i]), float(med_a[i]), float(vz_a[i])
        if not (np.isfinite(o) and np.isfinite(h) and np.isfinite(l) and np.isfinite(c) and np.isfinite(atr) and np.isfinite(med) and np.isfinite(vz)) or atr <= 0 or med <= 0 or h <= l:
            continue
        atr_exp, rng_atr, cpos = atr / med, (h - l) / atr, (c - l) / (h - l)
        if atr_exp < 1.3 or rng_atr < 1.1 or vz < 1.0: continue
        dr = "BUY" if (c > o and cpos >= 0.70 and np.isfinite(ph12[i]) and c > ph12[i]) else ("SELL" if (c < o and cpos <= 0.30 and np.isfinite(pl12[i]) and c < pl12[i]) else None)
        if dr is None: continue
        c3, c4 = (c - float(c_a[i - 3])) / atr, (c - float(c_a[i - 4])) / atr
        cm = c3 if abs(c3) >= abs(c4) else c4
        rsi = float(rsi_a[i]) if np.isfinite(rsi_a[i]) else 50.0
        if is_climax_blocked(dr, rsi, cm, "prod"): continue
        mr3 = max((h - l) / atr, (float(h_a[i - 1]) - float(l_a[i - 1])) / atr, (float(h_a[i - 2]) - float(l_a[i - 2])) / atr)
        sl_m = max(1.5, mr3 * 1.15) if mr3 > 1.5 else 1.5
        cands.append({"seg_id": seg_id, "sym": sym, "i": i, "ts": int(ts_a[i]), "dir": dr, "rank": float(atr_exp * vz), "sl_m": float(sl_m), "c": c, "atr": atr})
    return (seg_id, sym, df, cands) if cands else None


def _collect_swing_4h_events(raw1h: Dict[str, pd.DataFrame], funding_map: Dict[str, Any]) -> List[Dict[str, Any]]:
    c4 = {s: compute_swing_4h_indicators(resample_1h_to_closed_4h(raw1h[s])) for s in DIR_SYMS}
    events: List[Dict[str, Any]] = []
    for sym, df in c4.items():
        if df.empty: continue
        ts_a, o_a, h_a, l_a, c_a = df["timestamp"].to_numpy(np.int64), df["open"].to_numpy(float), df["high"].to_numpy(float), df["low"].to_numpy(float), df["close"].to_numpy(float)
        atr_a = pd.to_numeric(df["atr_14"], errors="coerce").to_numpy(float)
        cd_bar = -1
        i = 0
        while i < len(df) - 1:
            bar_id = int(ts_a[i] // SWING_4H_BAR_MS)
            if bar_id >= cd_bar:
                trig = evaluate_swing_4h_entry(df.iloc[i : i + 1])
                if trig is not None:
                    dr, _, met = trig
                    ent_i = i + 1
                    raw_entry = float(o_a[ent_i])
                    atr = float(met["atr_14"])
                    if raw_entry > 0 and math.isfinite(raw_entry) and atr > 0:
                        sgn = 1.0 if dr == "BUY" else -1.0
                        lev = float(min(2.0, decide_leverage(0.75, atr_pct=atr / raw_entry, regime_alignment=True, timeframe="4h", max_leverage=2.0)))
                        sl_d = SWING_4H_SL_ATR_MULT * atr
                        stop, tref, fund_f, ex_px, ex_ts, reason = raw_entry - sgn * sl_d, raw_entry, 0.0, raw_entry, int(ts_a[ent_i]), "TIMEOUT"
                        for k in range(ent_i, min(len(df), ent_i + SWING_4H_MAX_HOLDING_BARS)):
                            bh = k - ent_i + 1
                            if bh % 2 == 0:
                                fund_f += (-sgn) * lookup_funding(funding_map.get(sym), int(ts_a[k]) + SWING_4H_BAR_MS)
                            ok_p, hk_p, lk_p, ck_p = float(o_a[k]), float(h_a[k]), float(l_a[k]), float(c_a[k])
                            if bh >= SWING_4H_MAX_HOLDING_BARS:
                                ex_px, ex_ts, reason = ok_p, int(ts_a[k]), "HORIZON_TIMEOUT"; break
                            if (lk_p <= stop) if sgn > 0 else (hk_p >= stop):
                                ex_px = min(stop, ok_p) if sgn > 0 else max(stop, ok_p)
                                ex_ts, reason = int(ts_a[k]), "STOP_OR_TRAIL"; break
                            ra = float(atr_a[k]) if np.isfinite(atr_a[k]) and atr_a[k] > 0 else atr
                            if sgn > 0:
                                tref = max(tref, hk_p); stop = max(stop, tref - SWING_4H_TRAIL_ATR_MULT * ra)
                            else:
                                tref = min(tref, lk_p); stop = min(stop, tref + SWING_4H_TRAIL_ATR_MULT * ra)
                            if k >= 11 and should_exit_swing_4h_channel(df.iloc[k : k + 1], "LONG" if sgn > 0 else "SHORT")[0]:
                                ex_px, ex_ts, reason = ck_p, int(ts_a[k]) + SWING_4H_BAR_MS, "CHANNEL_EXIT_10"; break
                        gross_f = sgn * (ex_px - raw_entry) / raw_entry
                        cost_f = COST_SIDE + (ex_px / raw_entry) * COST_SIDE
                        events.append({"strategy": "SWING_4H", "sym": sym, "d": (1 if sgn > 0 else -1), "open_t": int(ts_a[ent_i]), "close_t": ex_ts,
                                       "sl_pct": max(1e-4, sl_d / raw_entry), "lev": lev, "risk_scale": 1.0, "cap_pct": 0.25,
                                       "gross_f": float(gross_f + fund_f), "cost_f": float(cost_f), "fund_f": float(fund_f), "net_f": float(gross_f + fund_f - cost_f), "reason": reason})
                        cd_bar = int(ex_ts // SWING_4H_BAR_MS) + SWING_4H_COOLDOWN_BARS
                        i = int(np.searchsorted(ts_a, ex_ts, side="left"))
                        continue
            i += 1
    return events


def _simulate_unified_ledger(
    candidates: Sequence[Dict[str, Any]], t0: int, t1: int, allowed_strategies: Optional[set] = None
) -> Dict[str, Any]:
    """Simulate chronological multi-strategy portfolio on $10,000 capital under uniform 0.08%/side stress costs."""
    ev_list = [e for e in candidates if t0 <= int(e["open_t"]) < t1 and (allowed_strategies is None or e["strategy"] in allowed_strategies)]
    prio = {"SWING_4H": 0, "DIRECTIONAL": 1, "SCALP": 2, "GOLDEN_POT": 3}
    ev_list.sort(key=lambda e: (int(e["open_t"]), prio.get(e["strategy"], 9), SYM_ORDER.get(e["sym"], 50), -float(e.get("rank", 0.0))))

    balance, open_pos, cd_until, streak = INITIAL_CAPITAL, [], {}, {}
    gp_bar_taken, sc_bar_taken, gp_day_cnt = set(), set(), Counter()
    closed_trades: List[Dict[str, Any]] = []
    daily_eq: Dict[int, float] = {}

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
                if p["strategy"] == "DIRECTIONAL": cd_until[sk] = p["close_t"] + (2 if streak[sk] >= 2 else 1) * B1H
                elif p["strategy"] == "SCALP": cd_until[sk] = p["close_t"] + (8 if streak[sk] >= 2 else 4) * B15
                elif p["strategy"] == "GOLDEN_POT": cd_until[sk] = p["close_t"] + 12 * B5M
            else: still.append(p)
        open_pos = still

    for ev in ev_list:
        ot = int(ev["open_t"])
        _flush_closed(ot)
        st, sym, d_int = ev["strategy"], ev["sym"], int(ev["d"])
        if ot < cd_until.get((st, sym), 0): continue
        if st in ("DIRECTIONAL", "SCALP"):
            if any(p["sym"] == sym and p["strategy"] in ("DIRECTIONAL", "SCALP") for p in open_pos): continue
            if sum(1 for p in open_pos if p["strategy"] == st and p["d"] == d_int) >= CORR_CAP: continue
            if st == "SCALP":
                bid = ot // B15
                if bid in sc_bar_taken: continue
        elif st == "SWING_4H":
            if any(p["sym"] == sym and p["strategy"] == "SWING_4H" for p in open_pos): continue
            if sum(1 for p in open_pos if p["strategy"] == "SWING_4H" and p["d"] == d_int) >= CORR_CAP: continue
        elif st == "GOLDEN_POT":
            bid, did = ot // B5M, ot // DAY
            if bid in gp_bar_taken or gp_day_cnt[did] >= 3: continue
            if any(p["sym"] == sym and p["strategy"] == "GOLDEN_POT" for p in open_pos): continue
            if sum(1 for p in open_pos if p["strategy"] == "GOLDEN_POT") >= 6: continue

        used_m = sum(p["margin"] for p in open_pos)
        free_m = max(0.0, balance * MAX_MARGIN_UTIL - used_m)
        lev = float(ev["lev"])
        desired_m = (balance * BASE_RISK_PCT * float(ev["risk_scale"])) / max(1e-4, float(ev["sl_pct"]) * lev)
        margin = min(desired_m, free_m * 0.95, balance * float(ev["cap_pct"]))
        if margin < 10.0 or (used_m + margin) > balance * MAX_MARGIN_UTIL: continue
        notional = margin * lev
        rec = {**ev, "margin": margin, "notional": notional, "net_usd": notional * float(ev["net_f"]), "net_pct": float(ev["net_f"]) * 100.0}
        open_pos.append(rec)
        if st == "SCALP": sc_bar_taken.add(ot // B15)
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
    gp, gl = (float(nets[nets > 0].sum()) if n_tr else 0.0), (float(abs(nets[nets <= 0].sum())) if n_tr else 0.0)
    pf = (gp / gl) if gl > 0 else (999.0 if gp > 0 else 0.0)
    sharpe = float(calculate_annualized_sharpe(d_rets, 365.0))
    net_pnl = float(eq_vals[-1] - INITIAL_CAPITAL) if len(eq_vals) else 0.0
    return {"trades_count": int(n_tr), "days": round(days, 2), "trades_per_day": round(n_tr / days, 4),
            "win_rate_pct": round((int((nets > 0).sum()) / n_tr) * 100.0, 2) if n_tr else 0.0,
            "profit_factor": round(pf, 3), "expectancy_net_pct": round(float(pcts.mean()), 4) if n_tr else 0.0,
            "sharpe_net": round(sharpe, 4), "max_dd_pct": round(max_dd, 2),
            "net_pnl_usd": round(net_pnl, 2), "net_pnl_pct": round((net_pnl / INITIAL_CAPITAL) * 100.0, 2)}


def main() -> int:
    try: os.nice(10)
    except OSError as exc: log(f"os.nice unavailable: {exc}")
    ap = argparse.ArgumentParser(description="Wave S9-B Consolidated 4-Strategy Portfolio Reference (A9)")
    ap.add_argument("--out", default=OUT_REF); ap.add_argument("--no-write", action="store_true"); ap.add_argument("--log-trial", action="store_true")
    args, t_start = ap.parse_args(), time.time()

    tmp_dir = tempfile.mkdtemp(prefix="s9b_portref_")
    con = ro_connect(CACHE_DB)
    try:
        r5 = con.execute("SELECT COUNT(*), COUNT(DISTINCT symbol), MIN(timestamp), MAX(timestamp) FROM candles WHERE timeframe='5m'").fetchone()
        r15 = con.execute("SELECT COUNT(*), COUNT(DISTINCT symbol), MIN(timestamp), MAX(timestamp) FROM candles WHERE timeframe='15m'").fetchone()
        r1h = con.execute("SELECT COUNT(*), COUNT(DISTINCT symbol), MIN(timestamp), MAX(timestamp) FROM candles WHERE timeframe='1h'").fetchone()
        funding_map = load_funding_map(con, SCALP_SYMS)
        raw1h = {s: load_binance_candles(con, s, "1h") for s in SCALP_SYMS}
        raw15 = {s: load_binance_candles(con, s, "15m") for s in SCALP_SYMS}
        log("Fitting zero-leakage causal 1h (pre-2023 & pre-2025-11-20) and 15m (pre-2025-11-20 & pre-2026-06-01) ensembles...")
        ens1h_is = _fit_causal_ens(con, DIR_SYMS, "1h", DEFAULT_ML_1H_MAX_CANDLES, utc_ms(2023, 1, 1), 12, 1.5, 1.0, None, tmp_dir)
        ens1h_oos = _fit_causal_ens(con, ML_1H_TRAINING_SYMBOLS, "1h", DEFAULT_ML_1H_MAX_CANDLES, OOS_SPLIT_MS, 12, 1.5, 1.0, None, tmp_dir)
        ens15_a = _fit_causal_ens(con, ("BTCUSDT", "DOGEUSDT", "LINKUSDT", "NEARUSDT"), "15m", 50_000, OOS_SPLIT_MS, 8, 1.4, 1.4, "balanced", tmp_dir)
        ens15_b = _fit_causal_ens(con, DIR_SYMS, "15m", 50_000, utc_ms(2026, 6, 1), 8, 1.4, 1.4, "balanced", tmp_dir)
        df5_all = pd.read_sql_query("SELECT symbol, exchange, timestamp, open, high, low, close, volume FROM candles WHERE timeframe='5m' ORDER BY symbol ASC, timestamp ASC", con)
    finally:
        con.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    full_start, full_end = int(r1h[2]), int(r1h[3]) + B1H
    gp_min_ts, gp_max_ts = int(r5[2]), int(r5[3])
    log("1) Collecting SWING_4H events (uniform 0.08%/side stress + real 8h funding)...")
    ev_swing4h = _collect_swing_4h_events({s: raw1h[s] for s in DIR_SYMS}, funding_map)

    log("2) Collecting DIRECTIONAL 1h events...")
    with mp.get_context("fork").Pool(6) as pool:
        sd1h = dict(pool.map(_build_sd_task, [(s, raw1h[s]) for s in DIR_SYMS]))
        sd15 = dict(pool.map(_build_sd_task, [(s, raw15[s]) for s in SCALP_SYMS]))
    btc_cts, btc_reg = compute_btc_1h_regimes(raw1h["BTCUSDT"])
    reg1h = {s: np.where((ib := np.searchsorted(btc_cts, sd1h[s].ts + B1H, side="right") - 1) >= 0, btc_reg[np.maximum(ib, 0)], "SIDEWAYS_RANGE") for s in DIR_SYMS}
    pe_is = _PrecomputedEnsemble.from_ensemble(ens1h_is, {s: sd1h[s].df for s in DIR_SYMS})
    pe_oos = _PrecomputedEnsemble.from_ensemble(ens1h_oos, {s: sd1h[s].df for s in DIR_SYMS})
    GW.update(cache_db=CACHE_DB, micro_db=MICRO_DB, sd1h=sd1h, reg1h=reg1h, pe_is=pe_is, pe_oos=pe_oos)
    dir_tasks = [(s, int(i)) for s in DIR_SYMS for i in np.nonzero((sd1h[s].ts >= utc_ms(2023, 1, 1)) & np.isfinite(sd1h[s].atr) & (sd1h[s].atr > 0))[0]]
    ev_dir: List[Dict[str, Any]] = []
    with mp.get_context("fork").Pool(6, initializer=_dir_pool_init) as pool:
        for rec in pool.imap_unordered(_dir_worker, dir_tasks, chunksize=128):
            if rec is None: continue
            s_d = sd1h[rec["sym"]]
            out = _uniform_ladder_outcome(s_d.ts, s_d.h, s_d.l, s_d.c, s_d.atr, rec["i"], rec["d"], B1H, DIR_P.sl_atr_mult, DIR_P.tp1_atr_mult, DIR_P.tp2_atr_mult, 0.0, DIR_P.tp1_fraction, DIR_P.tp2_fraction, DIR_P.trail_atr_mult, DIR_P.max_holding_bars, funding_map.get(rec["sym"]))
            if out is not None: ev_dir.append({**rec, **out})

    log("3) Collecting SCALP 15m events...")
    jun26 = utc_ms(2026, 6, 1)
    enr_local = FastCachedEnricher(CACHE_DB, MICRO_DB)
    core_sc = TradingCore(min_consensus_threshold=0.30, technical_agent=TechnicalAgent(model=ens1h_oos, confidence_threshold=0.55))
    core_sc.learning_tracker = None
    ev_scalp: List[Dict[str, Any]] = []
    for sym in SCALP_SYMS:
        sd = sd15[sym]
        d200, _, b_reg = align_h1_context(sd, raw1h[sym], btc_cts, btc_reg)
        pa, pb_m = ens15_a.predict_proba(sd.df), ens15_b.predict_proba(sd.df)
        pr = np.where((sd.ts < jun26)[:, None], pa, pb_m)
        pb, ps = pr[:, 1], pr[:, 2]
        c, o, atr, kc_hi, kc_lo = sd.c, sd.o, sd.atr, sd.kc_mid + 1.5 * sd.atr, sd.kc_mid - 1.5 * sd.atr
        sqz = (sd.df["bb_high"].astype(float).to_numpy() < kc_hi) & (sd.df["bb_low"].astype(float).to_numpy() > kc_lo)
        sqz2 = np.r_[False, sqz[:-1]] & np.r_[False, False, sqz[:-2]]
        vz, natr = pd.to_numeric(sd.df["volume_zscore_20"], errors="coerce").to_numpy(float), (atr / np.where(c > 0.0, c, np.nan)) * 10_000.0
        ok = (np.arange(sd.n) >= 3) & sqz2 & np.isfinite(atr) & (atr > 0) & (c > 0) & np.isfinite(d200) & (vz >= 1.0) & (natr >= 35.0)
        b_tr = ok & (c > o) & (c > kc_hi) & (d200 >= 0.0) & (pb >= 0.45) & (pb > ps)
        s_tr = ok & (c < o) & (c < kc_lo) & (d200 <= 0.0) & (ps >= 0.45) & (ps > pb)
        for i in np.nonzero(b_tr | s_tr)[0]:
            ts = int(sd.ts[i])
            if ts < OOS_SPLIT_MS or np.any(np.diff(sd.ts[i : min(i + 31, sd.n)]) > 1_800_000): continue
            want = "BUY" if b_tr[i] else "SELL"
            ctx = enr_local.enrich(sym, {**sd.df.iloc[i].to_dict(), "symbol": sym, "regime": str(b_reg[i])}, sd.df.iloc[max(0, i - 199) : i + 1], ts + B15, timeframe="15m")
            sig = core_sc.evaluate_market_deterministic(ctx, sym, float(c[i]), float(atr[i]), ts)
            if sig.is_vetoed or sig.direction != want or float(sig.confidence) < CONF_MIN: continue
            out = _uniform_ladder_outcome(sd.ts, sd.h, sd.l, sd.c, sd.atr, int(i), (1 if want == "BUY" else -1), B15, SCALP_P.sl_atr_mult, 0.0, 0.0, SCALP_P.tp3_atr_mult, 0.0, 0.0, 0.0, SCALP_P.max_holding_bars, funding_map.get(sym))
            if out is not None:
                lev = decide_leverage(float(sig.confidence), atr_pct=max(float(atr[i]) / float(c[i]), 0.0025), regime_alignment=True, timeframe="15m", max_leverage=3.0)
                ev_scalp.append({"strategy": "SCALP", "sym": sym, "d": (1 if want == "BUY" else -1), "lev": float(lev), "risk_scale": 0.50, "cap_pct": 0.20, **out})

    log("4) Collecting GOLDEN_POT 5m events (exact DB 5m coverage)...")
    df5_all["_prio"] = np.where(df5_all["exchange"] == "binance", 0, 1)
    df5_all = df5_all.sort_values(["symbol", "timestamp", "_prio"]).drop_duplicates(["symbol", "timestamp"], keep="first")
    segs: List[Tuple[int, str, pd.DataFrame]] = []
    kept_alts = 0
    for sym, grp in df5_all.groupby("symbol", sort=True):
        ss = str(sym).strip().upper()
        if ss in DIR_SYMS or ss in STABLECOIN_EXCLUSIONS or GoldenPotAgent.extract_base_asset(ss) in ALL_TRADFI or len(grp) <= 1:
            continue
        kept_alts += 1
        g = grp.iloc[:-1][["timestamp", "open", "high", "low", "close", "volume"]].sort_values("timestamp").reset_index(drop=True)
        tsa = g["timestamp"].to_numpy(np.int64)
        brks = [0] + (np.where(np.diff(tsa) > 900_000)[0] + 1).tolist() + [len(g)]
        for b0, b1 in zip(brks[:-1], brks[1:]):
            if b1 - b0 >= 250: segs.append((len(segs), ss, g.iloc[b0:b1].copy().reset_index(drop=True)))
    del df5_all

    btc_1h_c = raw1h["BTCUSDT"]["close"].astype(float)
    btc_1h_d200 = ((btc_1h_c - (s200 := btc_1h_c.rolling(200, min_periods=200).mean())) / s200).to_numpy(float)
    btc_1h_close_ts = raw1h["BTCUSDT"]["timestamp"].to_numpy(np.int64) + B1H
    ev_gp: List[Dict[str, Any]] = []
    with mp.get_context("fork").Pool(6) as pool:
        for res_seg in pool.imap_unordered(_gp_seg_worker, segs, chunksize=8):
            if res_seg is None: continue
            _sid, sym, df_s, cands = res_seg
            ts_s, h_s, l_s, c_s, atr_s = df_s["timestamp"].to_numpy(np.int64), df_s["high"].to_numpy(float), df_s["low"].to_numpy(float), df_s["close"].to_numpy(float), df_s["atr_14"].to_numpy(float)
            for cd in cands:
                close_5m_ts = int(cd["ts"]) + B5M
                ib = int(np.searchsorted(btc_1h_close_ts, close_5m_ts, side="right")) - 1
                bd = float(btc_1h_d200[ib]) if ib >= 0 else None
                if is_macro_btc_blocked(cd["dir"], bd, 0.015): continue
                reg_gp = str(btc_reg[min(max(ib, 0), len(btc_reg) - 1)]) if ib >= 0 else "SIDEWAYS_RANGE"
                i_idx = int(cd["i"])
                ctx = enr_local.enrich(sym, {**df_s.iloc[i_idx].to_dict(), "symbol": sym, "regime": reg_gp}, df_s.iloc[max(0, i_idx - 199) : i_idx + 1], close_5m_ts, timeframe="5m")
                sig = core_sc.evaluate_market_deterministic(ctx, sym, float(cd["c"]), float(cd["atr"]), int(cd["ts"]))
                if sig.is_vetoed or sig.direction != cd["dir"] or float(sig.confidence) < CONF_MIN: continue
                out = _uniform_ladder_outcome(ts_s, h_s, l_s, c_s, atr_s, i_idx, (1 if cd["dir"] == "BUY" else -1), B5M, float(cd["sl_m"]), GP_P.tp1_atr_mult, GP_P.tp2_atr_mult, 0.0, GP_P.tp1_fraction, GP_P.tp2_fraction, GP_P.trail_atr_mult, GP_P.max_holding_bars, None)
                if out is not None:
                    lev = decide_leverage(float(sig.confidence), atr_pct=float(cd["atr"]) / float(cd["c"]), regime_alignment=True, timeframe="5m", max_leverage=2.0)
                    ev_gp.append({"strategy": "GOLDEN_POT", "sym": sym, "d": (1 if cd["dir"] == "BUY" else -1), "lev": float(lev), "risk_scale": 0.30, "cap_pct": 0.15, "rank": float(cd["rank"]), **out})
    enr_local.close()

    all_events = ev_swing4h + ev_dir + ev_scalp + ev_gp
    win_defs = {"IS": (full_start, OOS_SPLIT_MS), "OOS": (OOS_SPLIT_MS, full_end), "FULL": (full_start, full_end),
                "OOS_5M_OVERLAP_60D": (gp_min_ts, full_end), "PILOT_WINDOW": (PILOT_MS, full_end)}
    port_wins = {wn: _simulate_unified_ledger(all_events, w0, w1, None) for wn, (w0, w1) in win_defs.items()}
    per_strat = {st: {"IS": _simulate_unified_ledger(all_events, full_start, OOS_SPLIT_MS, {st}),
                      "OOS": _simulate_unified_ledger(all_events, OOS_SPLIT_MS, full_end, {st}),
                      "OOS_5M_OVERLAP_60D": _simulate_unified_ledger(all_events, gp_min_ts, full_end, {st}),
                      "PILOT_WINDOW": _simulate_unified_ledger(all_events, PILOT_MS, full_end, {st}),
                      "FULL": _simulate_unified_ledger(all_events, full_start, full_end, {st})}
                 for st in ("DIRECTIONAL", "SCALP", "GOLDEN_POT", "SWING_4H")}

    oos_ref = port_wins["OOS"]
    payload = sanitize_json({
        "strategy": "PORTFOLIO_4_STRATEGIES", "active_strategies": ["DIRECTIONAL", "SCALP", "GOLDEN_POT", "SWING_4H"],
        "source_window": "OOS", "expectancy_net_pct": oos_ref["expectancy_net_pct"], "sharpe_net": oos_ref["sharpe_net"],
        "trades_per_day": oos_ref["trades_per_day"], "max_dd_pct": oos_ref["max_dd_pct"],
        "cost_model": {
            "initial_capital_usd": INITIAL_CAPITAL, "taker_fee_per_side": TAKER_FEE, "slippage_per_side": SLIP,
            "uniform_stress_cost_per_side": COST_SIDE, "round_trip_stress_bps": 16.0, "maker_discount_ignored": True,
            "funding_model": "real_8h_funding_rates_with_1bp_fallback",
            "golden_pot_5m_coverage": {"start_utc": _iso(gp_min_ts), "end_utc": _iso(gp_max_ts), "coverage_days": round((gp_max_ts - gp_min_ts) / DAY, 2),
                                       "total_5m_candles": int(r5[0]), "total_5m_symbols_in_db": int(r5[1]), "eligible_pure_crypto_altcoins": kept_alts,
                                       "contiguous_segments_ge_250": len(segs), "note": "5m altcoin history in market_cache.db starts 2026-10-15T01:45:00Z (~60.07d); GOLDEN_POT contributes 0 trades prior to 2026-10-15. See windows.OOS_5M_OVERLAP_60D for simultaneous 4-strategy window."},
            "scalp_15m_coverage": {"start_utc": _iso(int(r15[2])), "end_utc": _iso(int(r15[3])), "note": "BTC/DOGE/LINK/NEAR cover full OOS >=2025-11-20; ETH starts 2025-12-24; SOL starts 2026-02-03."},
        },
        "windows": port_wins, "per_strategy": per_strat,
    })

    log(f"4-Strategy OOS (>=2025-11-20): n={oos_ref['trades_count']} tpd={oos_ref['trades_per_day']} PF={oos_ref['profit_factor']} exp={oos_ref['expectancy_net_pct']}% Sharpe={oos_ref['sharpe_net']} MaxDD={oos_ref['max_dd_pct']}% PnL=${oos_ref['net_pnl_usd']}")
    log(f"4-Strategy 60d Overlap (>=2026-10-15): {port_wins['OOS_5M_OVERLAP_60D']}")
    for st, sm in per_strat.items():
        log(f"  per_strategy[{st}] OOS: n={sm['OOS']['trades_count']} PF={sm['OOS']['profit_factor']} exp={sm['OOS']['expectancy_net_pct']}% Sharpe={sm['OOS']['sharpe_net']} PnL=${sm['OOS']['net_pnl_usd']}")

    if not args.no_write:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out + ".tmp", "w", encoding="utf-8") as fh: json.dump(payload, fh, indent=2, allow_nan=False)
        os.replace(args.out + ".tmp", args.out)
        log(f"Saved {args.out} ({time.time() - t_start:.1f}s)")

    if args.log_trial:
        tid = log_trial("S9B", "E_S9B_PORTFOLIO_4STRAT_REF", "PORTFOLIO_4_STRATEGIES", "MULTI", "5m/15m/1h/4h",
                        {"cost_side": COST_SIDE, "initial_capital": INITIAL_CAPITAL}, "2025-11-20..2026-12-14", True,
                        oos_ref["trades_count"], oos_ref["net_pnl_usd"], oos_ref["net_pnl_pct"], oos_ref["sharpe_net"],
                        oos_ref["max_dd_pct"], oos_ref["win_rate_pct"], "S9B_PORTFOLIO_REF_OOS",
                        f"PF={oos_ref['profit_factor']};tpd={oos_ref['trades_per_day']};exp={oos_ref['expectancy_net_pct']}%")
        log(f"Logged portfolio trial: {tid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
