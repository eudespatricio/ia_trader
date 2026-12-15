#!/usr/bin/env python3
"""scripts/eval_s12_directional_1h_e2e.py - Wave S12 Stage 3 Clean Committee E2E, Stress & 11-Point Gate."""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time
import warnings
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

for _k, _v in (("OMP_NUM_THREADS", "8"), ("OPENBLAS_NUM_THREADS", "2"), ("MKL_NUM_THREADS", "2"), ("MALLOC_ARENA_MAX", "2")):
    os.environ.setdefault(_k, _v)

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore", category=UserWarning)

from agents.macro_agent import MacroAgent  # noqa: E402
from agents.onchain_agent import OnChainAgent  # noqa: E402
from agents.orderflow_agent import OrderFlowAgent  # noqa: E402
from agents.risk_sentinel_agent import RiskSentinelAgent  # noqa: E402
from agents.sentiment_agent import SentimentAgent  # noqa: E402
from agents.tape_reading_agent import TapeReadingAgent  # noqa: E402
from agents.technical_agent import TechnicalAgent, _disable_estimator_parallelism  # noqa: E402
from core import TradingCore  # noqa: E402
from learning_tracker import DEFAULT_ML_1H_MAX_CANDLES, ML_1H_TRAINING_SYMBOLS  # noqa: E402
from leverage_policy import decide_leverage  # noqa: E402
from scripts.eval_s8_wave1_oos import CONF_MIN, DIR_SYMS, SCALP_SYMS, _build_sd_task, compute_btc_1h_regimes, load_binance_candles, prior_sharpe_variance_floor  # noqa: E402
from scripts.eval_s9b_portfolio_reference import DIR_P, _fit_causal_ens  # noqa: E402
from scripts.eval_s10b_directional_1h_redesign import run_monte_carlo_dd  # noqa: E402
from scripts.eval_s12_ml1h_lab import _prep_x  # noqa: E402
from scripts.majors_s6_sim import B1H, FastCachedEnricher, SD, _PrecomputedEnsemble, load_funding_map, lookup_funding, ro_connect, sanitize_json  # noqa: E402
from scripts.run_paper_simulation import PaperTradingDaemon  # noqa: E402
from scripts.s10b_directional_1h_autopsy import (  # noqa: E402
    BE_BUF, OOS_REF_MS, PILOT_MS, Y2024, Y2025, Y2026, _build_regime_matrix,
    classify_technical_trigger_source, collect_other_3_strats, simulate_ladder_with_anatomy, simulate_unified_ledger_ext,
)
from scripts.s12_ml1h_features import build_f1_mtf_cross_features  # noqa: E402
from statistical_rigor import TRIAL_LOG_PATH, bootstrap_performance_metrics, deflated_sharpe_ratio, log_trial, probability_of_backtest_overfitting  # noqa: E402

CACHE_DB = os.path.join(ROOT, "datasets", "market_cache.db")
MICRO_DB = os.path.join(ROOT, "datasets", "microstructure.db")
CAND_INDEX = os.path.join(ROOT, "models", "candidates", "s12_dir1h", "index.json")
S10B_JSON = os.path.join(ROOT, "datasets", "reports", "s10b_directional_1h_oos_20261214.json")
OUT_JSON = os.path.join(ROOT, "datasets", "reports", "s12_directional_1h_oos_20261214.json")
OCT15_MS = int(datetime(2026, 10, 15, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
D3_LADDER = (1.5, 2.0, 3.5, 0.40, 0.30, 1.5, 48)
T3_LADDER = (1.5, 2.2, 4.0, 0.40, 0.30, 1.8, 24)
CAND_SPECS: Tuple[str, ...] = ("S12_C1_RF_D3_LADDER", "S12_C2_RF_T3_LADDER", "S12_C3_ENS_TOP2_T3", "S12_C4_ENS_TOP2_TAPE")
GW: Dict[str, Any] = {}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _snapshot_protected() -> Dict[str, str]:
    return {
        ".env": _sha256_file(os.path.join(ROOT, ".env")),
        **{f"models/{os.path.basename(p)}": _sha256_file(p) for p in sorted(glob.glob(os.path.join(ROOT, "models", "*.joblib")))},
    }


def _simulate_ladder_cost(
    ts_a: np.ndarray, h_a: np.ndarray, l_a: np.ndarray, c_a: np.ndarray, atr_a: np.ndarray,
    i: int, d_int: int, ladder: Tuple[float, float, float, float, float, float, int],
    ftuple: Optional[Tuple[np.ndarray, np.ndarray]], cost_side: float = 0.0008,
) -> Optional[Dict[str, Any]]:
    """Simulate 1h ladder with parameterized cost_side (exact parity with simulate_ladder_with_anatomy at 0.0008)."""
    sl_m, tp1_m, tp2_m, f1, f2, trail_m, max_hold = ladder
    n = len(ts_a)
    if n - 1 - i < 1 or not (atr_a[i] > 0.0) or not (c_a[i] > 0.0):
        return None
    sgn, atr, raw_entry = float(d_int), float(atr_a[i]), float(c_a[i])
    sl_d = float(sl_m) * atr
    stop = raw_entry - sgn * sl_d
    tp1 = raw_entry + sgn * float(tp1_m) * atr if f1 > 0.0 else 0.0
    tp2 = raw_entry + sgn * float(tp2_m) * atr if f2 > 0.0 else 0.0
    be = raw_entry * (1.0 + sgn * BE_BUF)
    rem, gross_f, cost_f, fund_f = 1.0, 0.0, float(cost_side), 0.0
    tp1_h, tp2_h, best = False, False, raw_entry
    last = min(i + int(max_hold), n - 1)
    exit_idx, reason, done = last, "TIMEOUT", False

    def _leg(px: float, fr: float) -> None:
        nonlocal rem, gross_f, cost_f
        if fr <= 0.0:
            return
        gross_f += fr * sgn * (px - raw_entry) / raw_entry
        cost_f += fr * (px / raw_entry) * float(cost_side)
        rem = max(0.0, rem - fr)

    for j in range(i + 1, last + 1):
        if ftuple is not None and (j - i) % 8 == 0:
            fund_f += (-sgn) * rem * lookup_funding(ftuple, int(ts_a[j]) + B1H)
        hi, lo = float(h_a[j]), float(l_a[j])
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
        "fund_f": float(fund_f), "net_f": float(net_f), "reason": reason,
        "duration_bars": int(exit_idx - i), "r_net": float(net_f / sl_pct),
    }


def evaluate_s12_go_gate(
    cand_metrics: Dict[str, Any],
    portfolio_4strat_oos: Dict[str, Any],
    p0_3strat_oos: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate strict 11-point S12 GO/NO-GO gate on OOS >= 2025-11-20 (16 bps + 24 bps stress)."""
    oos = cand_metrics.get("OOS_REF", cand_metrics)
    oos_2526 = cand_metrics.get("OOS_2025_2026", {})
    wf24, wf25, wf26 = cand_metrics.get("WF_2024", {}), cand_metrics.get("WF_2025", {}), cand_metrics.get("WF_2026", {})
    stress_24 = cand_metrics.get("OOS_REF_STRESS_24BPS", {})

    pf, exp_pct, pnl = float(oos.get("profit_factor", oos.get("pf_stress", 0.0))), float(oos.get("expectancy_net_pct", 0.0)), float(oos.get("net_pnl_usd", 0.0))
    sh, mdd, n_tr = float(oos.get("sharpe_net", 0.0)), float(oos.get("max_dd_pct", 100.0)), int(oos.get("trades_count", 0))
    n_2526 = int(oos_2526.get("trades_count", oos.get("oos_2025_2026_trades_count", 0)))
    skew, dsr = float(oos.get("trade_skew", oos.get("skew", 999.0))), float(oos.get("dsr", cand_metrics.get("dsr", 0.0)))
    pbo_fam, pbo_d0 = float(cand_metrics.get("pbo_family", oos.get("pbo_family", 1.0))), float(cand_metrics.get("pbo_vs_d0", oos.get("pbo_vs_d0", 1.0)))
    pos_yrs = sum(1 for w in (wf24, wf25, wf26) if float(w.get("net_pnl_usd", 0.0)) > 0.0 and float(w.get("profit_factor", 0.0)) > 1.0)
    pf_24 = float(stress_24.get("profit_factor", oos.get("pf_stress_24bps", 0.0)))
    p4_pnl, p4_pf, p4_sh = float(portfolio_4strat_oos.get("net_pnl_usd", 0.0)), float(portfolio_4strat_oos.get("profit_factor", 0.0)), float(portfolio_4strat_oos.get("sharpe_net", 0.0))
    p0_pnl, p0_sh = float(p0_3strat_oos.get("net_pnl_usd", 0.0)), float(p0_3strat_oos.get("sharpe_net", 0.0))

    checks = {
        "pf_ge_1_15": pf >= 1.15,
        "expectancy_and_pnl_gt_0": (exp_pct > 0.0) and (pnl > 0.0),
        "sharpe_ge_0_50": sh >= 0.50,
        "max_dd_le_20": mdd <= 20.0,
        "n_ge_100_or_alt80": (n_tr >= 100) or (n_tr >= 80 and n_2526 >= 200 and pos_yrs == 3),
        "wf_positive_ge_2of3": pos_yrs >= 2,
        "wf_2026_no_collapse": float(wf26.get("profit_factor", 0.0)) >= 1.00 and float(wf26.get("max_dd_pct", 100.0)) <= 25.0,
        "pbo_lt_0_50": (pbo_fam < 0.50) and (pbo_d0 < 0.50),
        "dsr_ge_0_90": dsr >= 0.90,
        "skew_le_2_5x": (0.0 < skew <= 2.5) and (int(oos.get("n_long", 1)) > 0 and int(oos.get("n_short", 1)) > 0),
        "stress_24bps_and_portfolio_beats_p0": (pf_24 >= 1.05) and (p4_pnl > 0.0) and (p4_pf > 1.0) and (p4_sh > 0.0) and (p4_sh > p0_sh) and (p4_pnl > p0_pnl),
    }
    return {"verdict": "GO" if all(checks.values()) else "NO-GO", "checks": checks, "failed_checks": [k for k, ok in checks.items() if not ok]}


def _bar_worker_init() -> None:
    GW["enr"] = FastCachedEnricher(GW["cache_db"], GW["micro_db"])
    GW["sentinel"] = RiskSentinelAgent()
    GW["tape"] = TapeReadingAgent(db_path=GW["micro_db"])
    GW["of"], GW["sent"], GW["macro"], GW["onch"] = OrderFlowAgent(), SentimentAgent(), MacroAgent(), OnChainAgent()
    GW["core_is"] = TradingCore(min_consensus_threshold=0.30, technical_agent=TechnicalAgent(model=GW["pe_is"], confidence_threshold=0.55))
    GW["core_oos"] = TradingCore(min_consensus_threshold=0.30, technical_agent=TechnicalAgent(model=GW["pe_oos"], confidence_threshold=0.55))
    GW["core_is"].learning_tracker = GW["core_oos"].learning_tracker = None


def _bar_worker(task: Tuple[str, int]) -> Dict[str, Any]:
    sym, i = task
    sd = GW["sd1h"][sym]
    ts, reg = int(sd.ts[i]), str(GW["reg1h"][sym][i])
    close_ts = ts + B1H
    row = {**sd.df.iloc[i].to_dict(), "symbol": sym, "regime": reg}
    ctx = GW["enr"].enrich(sym, row, sd.df.iloc[max(0, i - 199) : i + 1], close_ts, timeframe="1h")
    pe, core = (GW["pe_is"], GW["core_is"]) if ts < OOS_REF_MS else (GW["pe_oos"], GW["core_oos"])
    pe.set_active_symbol(sym)
    sig = core.evaluate_market_deterministic(ctx, sym, float(sd.c[i]), float(sd.atr[i]), ts)
    s_p1 = GW["sentinel"].evaluate(ctx)
    p1_v = bool(s_p1.is_veto)
    vp2_b = p1_v or bool(GW["sentinel"].evaluate({**ctx, "intended_direction": "BUY"}).is_veto)
    vp2_s = p1_v or bool(GW["sentinel"].evaluate({**ctx, "intended_direction": "SELL"}).is_veto)
    sr_b = PaperTradingDaemon._directional_near_sr_blocked("BUY", row) is not None
    sr_s = PaperTradingDaemon._directional_near_sr_blocked("SELL", row) is not None
    tr = GW["tape"].evaluate(sym, now_ms=close_ts, allow_live_fallback=False) if close_ts >= OCT15_MS else {"status": "UNAVAILABLE", "vote": "HOLD"}
    d0_sr = False if sig.direction not in ("BUY", "SELL") else (sr_b if sig.direction == "BUY" else sr_s)
    d0_pass = (not sig.is_vetoed) and (sig.direction in ("BUY", "SELL")) and (float(sig.confidence) >= CONF_MIN) and (not d0_sr)
    d0_lev = decide_leverage(float(sig.confidence), atr_pct=float(sd.atr[i]) / float(sd.c[i]), regime_alignment=True, timeframe="1h", max_leverage=3.0) if d0_pass else 2.0
    ag_map = {a["agent_name"]: a for a in (sig.contributing_agents or []) if isinstance(a, dict)}
    ta_sig = ag_map.get("TechnicalAgent")
    return {
        "sym": sym, "i": i, "ts": ts, "reg": reg, "d0_pass": d0_pass,
        "d0_d": (1 if sig.direction == "BUY" else (-1 if sig.direction == "SELL" else 0)), "d0_lev": float(d0_lev),
        "trigger_source": classify_technical_trigger_source(ta_sig) if ta_sig else "HOLD_VETO",
        "vp1": p1_v, "vp2_b": vp2_b, "vp2_s": vp2_s, "sr_b": sr_b, "sr_s": sr_s,
        "tape_ok": str(tr.get("status")) == "OK",
        "tape_v": (1 if tr.get("vote") == "BUY" else (-1 if tr.get("vote") == "SELL" else 0)),
    }


def _load_spliced_probs(
    idx_winners: Dict[str, Any], cand_id: str, family: str, raw1h: Dict[str, pd.DataFrame],
    sd1h: Dict[str, SD], funding_map: Dict[str, Any],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Any]]:
    cuts_meta = idx_winners[cand_id]
    loaded = {}
    for cn, man in cuts_meta.items():
        b = joblib.load(os.path.join(ROOT, man["joblib_path"]))
        loaded[cn] = {
            "model": _disable_estimator_parallelism(b["model"]),
            "feats": list(b["pruned_features"]),
            "thr": float(man["oof_selected_threshold"]["thr"]),
            "margin": float(man["oof_selected_threshold"]["margin"]),
        }
    probs_s, thrs_s, margs_s = {}, {}, {}
    for sym in DIR_SYMS:
        df_f1 = build_f1_mtf_cross_features(raw1h[sym], raw1h["BTCUSDT"], funding_map.get(sym))
        ts = sd1h[sym].ts
        f1_ts = df_f1["timestamp"].to_numpy(np.int64)
        pos = np.searchsorted(f1_ts, ts)
        assert np.all(pos < len(f1_ts)) and np.array_equal(f1_ts[pos], ts), f"Timestamp mismatch on {sym}"
        df_f1 = df_f1.iloc[pos].reset_index(drop=True)
        pr = np.zeros((len(ts), 3), dtype=np.float64)
        th, mg = np.zeros(len(ts), dtype=np.float64), np.zeros(len(ts), dtype=np.float64)
        masks = (("pre2024", ts < Y2025), ("pre2025", (ts >= Y2025) & (ts < OOS_REF_MS)), ("pre2025_1120", (ts >= OOS_REF_MS) & (ts < Y2026)), ("pre2026", ts >= Y2026))
        for cn, m in masks:
            if np.any(m):
                X_sub = _prep_x(df_f1.loc[m, loaded[cn]["feats"]], family)
                pr[m] = loaded[cn]["model"].predict_proba(X_sub)
                th[m], mg[m] = loaded[cn]["thr"], loaded[cn]["margin"]
        probs_s[sym], thrs_s[sym], margs_s[sym] = pr, th, mg
    return probs_s, thrs_s, margs_s, {cn: {"thr": loaded[cn]["thr"], "margin": loaded[cn]["margin"], "n_feats": len(loaded[cn]["feats"])} for cn in loaded}


def _build_s12_events(
    probs_s: Dict[str, np.ndarray], thrs_s: Dict[str, np.ndarray], margs_s: Dict[str, np.ndarray],
    sd1h: Dict[str, SD], reg1h: Dict[str, np.ndarray], funding_map: Dict[str, Any],
    audit_map: Dict[Tuple[str, int], Dict[str, Any]], ladder: Tuple[float, float, float, float, float, float, int],
    cd_h: int, use_tape_gate: bool, cost_side: float,
) -> List[Dict[str, Any]]:
    evs: List[Dict[str, Any]] = []
    for sym in DIR_SYMS:
        sd, pr, th, mg = sd1h[sym], probs_s[sym], thrs_s[sym], margs_s[sym]
        pb, ps = pr[:, 1], pr[:, 2]
        b_m = (sd.ts >= Y2024) & (pb >= th) & ((pb - ps) >= mg)
        s_m = (sd.ts >= Y2024) & (ps >= th) & ((ps - pb) >= mg)
        for i in np.nonzero(b_m | s_m)[0]:
            d_int = 1 if b_m[i] else -1
            au = audit_map.get((sym, int(i)))
            if au is not None:
                if au["vp1"] or (au["vp2_b"] if d_int > 0 else au["vp2_s"]) or (au["sr_b"] if d_int > 0 else au["sr_s"]):
                    continue
                if use_tape_gate and au["tape_ok"] and au["tape_v"] != d_int:
                    continue
            out = _simulate_ladder_cost(sd.ts, sd.h, sd.l, sd.c, sd.atr, int(i), d_int, ladder, funding_map.get(sym), cost_side=cost_side)
            if out is not None:
                p_dir = float(pb[i] if d_int > 0 else ps[i])
                conf = min(0.92, 0.72 + max(0.0, p_dir - float(th[i])) * 1.25)
                lev = float(decide_leverage(conf, atr_pct=float(sd.atr[i]) / float(sd.c[i]), regime_alignment=True, timeframe="1h", max_leverage=3.0))
                evs.append({
                    "strategy": "DIRECTIONAL", "sym": sym, "i": int(i), "ts": int(sd.ts[i]),
                    "reg": str(reg1h[sym][i]), "d": d_int, "conf": conf, "lev": lev,
                    "risk_scale": 1.0, "cap_pct": 0.25, "cd1_ms": cd_h * B1H, "cd2_ms": 2 * cd_h * B1H, **out,
                })
    return evs


def _select_top2_from_index(idx_data: Dict[str, Any]) -> List[Tuple[str, str, str, float]]:
    ranked = []
    for cid, cuts in idx_data.items():
        man = cuts.get("pre2025_1120") or next(iter(cuts.values()))
        met = man.get("oof_metrics", {})
        sh = float((met.get("oof_threshold") or {}).get("sharpe_oof", 0.0))
        ll = float(met.get("log_loss", 9.9))
        ranked.append(((1 if man.get("target") == "T3_NET_EDGE" else 0, sh, -ll), cid, str(man["family"]), str(man["target"]), sh))
    ranked.sort(key=lambda x: x[0], reverse=True)
    if len(ranked) < 2:
        raise RuntimeError(f"Expected >=2 Stage 2 candidates in index.json, found {len(ranked)}")
    return [(r[1], r[2], r[3], r[4]) for r in ranked[:2]]


def _trade_pf_bootstrap(trades: Sequence[Dict[str, Any]], n_iters: int = 1000, seed: int = 42) -> Tuple[float, float]:
    if len(trades) < 5:
        return 0.0, 0.0
    nets = np.array([float(t["net_usd"]) for t in trades], dtype=np.float64)
    rng = np.random.default_rng(seed)
    samp = rng.choice(nets, size=(n_iters, len(nets)), replace=True)
    gp = np.sum(np.where(samp > 0.0, samp, 0.0), axis=1)
    gl = np.sum(np.where(samp <= 0.0, np.abs(samp), 0.0), axis=1)
    pfs = np.where(gl > 0.0, gp / np.maximum(gl, 1e-12), 999.0)
    return round(float(np.percentile(pfs, 2.5)), 4), round(float(np.percentile(pfs, 97.5)), 4)


def main() -> int:
    try:
        os.nice(10)
    except OSError as exc:
        _log(f"os.nice unavailable: {exc}")
    ap = argparse.ArgumentParser(description="Wave S12 Stage 3 Directional 1h E2E, Stress & 11-Point Gate")
    ap.add_argument("--out", default=OUT_JSON)
    ap.add_argument("--log-trials", action="store_true")
    args = ap.parse_args()
    t0_wall, sha_before = time.time(), _snapshot_protected()

    idx_data = json.load(open(CAND_INDEX, "r", encoding="utf-8"))["winners"]
    tmp_dir, con = tempfile.mkdtemp(prefix="s12_e2e_"), ro_connect(CACHE_DB)
    try:
        funding_map = load_funding_map(con, SCALP_SYMS)
        raw1h = {s: load_binance_candles(con, s, "1h") for s in SCALP_SYMS}
        ens_is = _fit_causal_ens(con, DIR_SYMS, "1h", DEFAULT_ML_1H_MAX_CANDLES, int(datetime(2023, 1, 1, tzinfo=timezone.utc).timestamp() * 1000), 12, 1.5, 1.0, None, tmp_dir)
        ens_oos_ref = _fit_causal_ens(con, ML_1H_TRAINING_SYMBOLS, "1h", DEFAULT_ML_1H_MAX_CANDLES, OOS_REF_MS, 12, 1.5, 1.0, None, tmp_dir)
        btc_cts, btc_reg = compute_btc_1h_regimes(raw1h["BTCUSDT"])
        gp_min_ts = int(con.execute("SELECT MIN(timestamp) FROM candles WHERE timeframe='5m'").fetchone()[0])
        ev_other3 = collect_other_3_strats(con, raw1h, funding_map, btc_cts, btc_reg, ens_oos_ref, CACHE_DB, MICRO_DB, tmp_dir)
    finally:
        con.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    with mp.get_context("fork").Pool(3) as pool:
        sd1h = dict(pool.map(_build_sd_task, [(s, raw1h[s]) for s in DIR_SYMS]))
    reg1h = {s: np.where((ib := np.searchsorted(btc_cts, sd1h[s].ts + B1H, side="right") - 1) >= 0, btc_reg[np.maximum(ib, 0)], "SIDEWAYS_RANGE") for s in DIR_SYMS}
    common_end = min(int(sd1h[s].ts[-1]) for s in DIR_SYMS) + B1H

    # Parity assertion between parameterized _simulate_ladder_cost(0.0008) and simulate_ladder_with_anatomy
    for sym in DIR_SYMS:
        i_probe = int(sd1h[sym].n * 0.8)
        ref_l = simulate_ladder_with_anatomy(sd1h[sym].ts, sd1h[sym].h, sd1h[sym].l, sd1h[sym].c, sd1h[sym].atr, i_probe, 1, *T3_LADDER, funding_map.get(sym))
        new_l = _simulate_ladder_cost(sd1h[sym].ts, sd1h[sym].h, sd1h[sym].l, sd1h[sym].c, sd1h[sym].atr, i_probe, 1, T3_LADDER, funding_map.get(sym), 0.0008)
        if ref_l is not None and new_l is not None:
            assert abs(ref_l["net_f"] - new_l["net_f"]) < 1e-12, f"Ladder parity mismatch on {sym}"

    _log("Running bar-level D0_PROD & Sentinel/SR/TapeReading audit across 2024-2026...")
    GW.update(cache_db=CACHE_DB, micro_db=MICRO_DB, sd1h=sd1h, reg1h=reg1h,
              pe_is=_PrecomputedEnsemble.from_ensemble(ens_is, {s: sd1h[s].df for s in DIR_SYMS}),
              pe_oos=_PrecomputedEnsemble.from_ensemble(ens_oos_ref, {s: sd1h[s].df for s in DIR_SYMS}))
    bar_tasks = [(s, int(i)) for s in DIR_SYMS for i in np.nonzero((sd1h[s].ts >= Y2024) & np.isfinite(sd1h[s].atr) & (sd1h[s].atr > 0.0))[0]]
    bar_records: List[Dict[str, Any]] = []
    with mp.get_context("fork").Pool(6, initializer=_bar_worker_init) as pool:
        for rec in pool.imap_unordered(_bar_worker, bar_tasks, chunksize=128):
            bar_records.append(rec)
    audit_map = {(r["sym"], r["i"]): r for r in bar_records}

    d0_lad = (DIR_P.sl_atr_mult, DIR_P.tp1_atr_mult, DIR_P.tp2_atr_mult, DIR_P.tp1_fraction, DIR_P.tp2_fraction, DIR_P.trail_atr_mult, DIR_P.max_holding_bars)
    _log("Loading & splicing causal S12 Stage 2 top-2 candidate probabilities from index.json...")
    top2 = _select_top2_from_index(idx_data)
    c1_id, c1_fam, c1_tgt, c1_sh = top2[0]
    c2_id, c2_fam, c2_tgt, c2_sh = top2[1]
    c1_p, c1_th, c1_mg, c1_meta = _load_spliced_probs(idx_data, c1_id, c1_fam, raw1h, sd1h, funding_map)
    c2_p, c2_th, c2_mg, c2_meta = _load_spliced_probs(idx_data, c2_id, c2_fam, raw1h, sd1h, funding_map)
    en_p = {s: 0.5 * (c1_p[s] + c2_p[s]) for s in DIR_SYMS}
    en_th = {s: 0.5 * (c1_th[s] + c2_th[s]) for s in DIR_SYMS}
    en_mg = {s: 0.5 * (c1_mg[s] + c2_mg[s]) for s in DIR_SYMS}
    ev_by_cost = {
        cs: {
            "D0_PROD": [
                {"strategy": "DIRECTIONAL", "sym": r["sym"], "i": r["i"], "ts": r["ts"], "reg": r["reg"], "d": r["d0_d"], "lev": r["d0_lev"], "risk_scale": 1.0, "cap_pct": 0.25, **({"trigger_source": r["trigger_source"]} if cs == 0.0008 else {}), **out}
                for r in bar_records if r["d0_pass"] and r["d0_d"] in (-1, 1)
                and (out := _simulate_ladder_cost(sd1h[r["sym"]].ts, sd1h[r["sym"]].h, sd1h[r["sym"]].l, sd1h[r["sym"]].c, sd1h[r["sym"]].atr, r["i"], r["d0_d"], d0_lad, funding_map.get(r["sym"]), cs)) is not None
            ],
            "S12_C1_RF_D3_LADDER": _build_s12_events(c1_p, c1_th, c1_mg, sd1h, reg1h, funding_map, audit_map, D3_LADDER, 2, False, cs),
            "S12_C2_RF_T3_LADDER": _build_s12_events(c1_p, c1_th, c1_mg, sd1h, reg1h, funding_map, audit_map, T3_LADDER, 4, False, cs),
            "S12_C3_ENS_TOP2_T3": _build_s12_events(en_p, en_th, en_mg, sd1h, reg1h, funding_map, audit_map, T3_LADDER, 4, False, cs),
            "S12_C4_ENS_TOP2_TAPE": _build_s12_events(en_p, en_th, en_mg, sd1h, reg1h, funding_map, audit_map, T3_LADDER, 4, True, cs),
        }
        for cs in (0.0008, 0.0012)
    }
    ev_map_16, ev_map_24 = ev_by_cost[0.0008], ev_by_cost[0.0012]

    windows = {"WF_2024": (Y2024, Y2025), "WF_2025": (Y2025, Y2026), "WF_2026": (Y2026, common_end), "OOS_2025_2026": (Y2025, common_end), "OOS_REF": (OOS_REF_MS, common_end), "Pilot_Recent": (PILOT_MS, common_end)}
    port_wins = {"OOS_REF": (OOS_REF_MS, common_end), "OOS_5M_OVERLAP_60D": (gp_min_ts, common_end), "PILOT_WINDOW": (PILOT_MS, common_end)}
    p0_windows = {wn: simulate_unified_ledger_ext(ev_other3, w0, w1, {"SWING_4H", "SCALP", "GOLDEN_POT"})["metrics"] for wn, (w0, w1) in port_wins.items()}
    p0_oos = p0_windows["OOS_REF"]

    sims_16 = {k: {wn: simulate_unified_ledger_ext(evs, w0, w1, {"DIRECTIONAL"}) for wn, (w0, w1) in windows.items()} for k, evs in ev_map_16.items()}
    sims_24 = {k: simulate_unified_ledger_ext(evs, OOS_REF_MS, common_end, {"DIRECTIONAL"}) for k, evs in ev_map_24.items()}

    (floor_var, _) = prior_sharpe_variance_floor()
    tl_df = pd.read_csv(TRIAL_LOG_PATH) if os.path.exists(TRIAL_LOG_PATH) else pd.DataFrame()
    existing_exp = set(tl_df["experiment"].astype(str).tolist()) if not tl_df.empty and "experiment" in tl_df.columns else set()
    existing_e2e = [str(x) for x in tl_df.loc[tl_df["experiment"].astype(str).str.startswith("E_S12_R2_E2E_"), "trial_id"].tolist()] if not tl_df.empty and "experiment" in tl_df.columns else []
    n_new = sum(1 for k in ("D0_PROD", "P0_3STRAT", *CAND_SPECS) if f"E_S12_R2_E2E_{k}" not in existing_exp) if args.log_trials else 0
    n_trials_tot = len(tl_df) + n_new

    vt = max(float(np.var([sims_16[k]["OOS_REF"]["metrics"]["sharpe_net"] for k in ("D0_PROD", *CAND_SPECS)], ddof=1)), floor_var)
    pbo_fam = float(probability_of_backtest_overfitting(np.column_stack([sims_16[k]["OOS_REF"]["daily_returns"] for k in CAND_SPECS]), n_splits=10, periods_per_year=365.0)["pbo"])
    dr_d0 = sims_16["D0_PROD"]["OOS_REF"]["daily_returns"]

    results, cons_port, port4_oos, gates = {}, {"P0_3STRAT": p0_windows}, {}, {}
    for k in ("D0_PROD", *CAND_SPECS):
        w_m = {wn: dict(sims_16[k][wn]["metrics"]) for wn in windows}
        dr_c, tr_c = sims_16[k]["OOS_REF"]["daily_returns"], sims_16[k]["OOS_REF"]["closed_trades"]
        dsr_v = float(deflated_sharpe_ratio(w_m["OOS_REF"]["sharpe_net"], dr_c, n_trials_tot, vt, 365.0)["dsr"])
        pbo_d0 = float(probability_of_backtest_overfitting(np.column_stack([dr_d0, dr_c]), n_splits=10, periods_per_year=365.0)["pbo"]) if k != "D0_PROD" else 0.5
        boot = bootstrap_performance_metrics(dr_c, n_iterations=1000, periods_per_year=365.0, seed=42, block_size=5)
        mc_dd = run_monte_carlo_dd(np.array([float(t.get("r_net", 0.0)) for t in tr_c], float), n_iters=1000, seed=42)
        pf_ci = _trade_pf_bootstrap(tr_c, n_iters=1000, seed=42)
        w_m["OOS_REF"].update(dsr=round(dsr_v, 4), pbo_family=round(pbo_fam, 4), pbo_vs_d0=round(pbo_d0, 4),
                              pf_95ci=list(pf_ci), sharpe_95ci=[round(float(x), 4) for x in boot["sharpe_ci"]],
                              max_dd_mc_95ci=[round(float(mc_dd["median_max_dd_pct"]), 2), round(float(mc_dd["p95_max_dd_pct"]), 2)],
                              monte_carlo_dd=mc_dd)
        results[k] = {
            **w_m, "OOS_REF_STRESS_24BPS": dict(sims_24[k]["metrics"]),
            "pbo_family": round(pbo_fam, 4), "pbo_vs_d0": round(pbo_d0, 4), "dsr": round(dsr_v, 4),
            "oos_ref_breakdown": _build_regime_matrix(tr_c),
        }
        cons_port[k] = {wn: simulate_unified_ledger_ext(ev_other3 + ev_map_16[k], w0, w1, None)["metrics"] for wn, (w0, w1) in port_wins.items()}
        port4_oos[k] = cons_port[k]["OOS_REF"]
        if k in CAND_SPECS:
            gates[k] = evaluate_s12_go_gate(results[k], port4_oos[k], p0_oos)

    s10b = json.load(open(S10B_JSON, "r", encoding="utf-8"))
    ref_d0, ref_p0 = s10b["controls"]["D0_PROD"]["OOS_REF"], s10b["controls"]["P0_3STRAT_OOS_REF"]
    s10b_end_ms = OOS_REF_MS + int(round(float(ref_p0["days"]) * 86_400_000))
    d0_matched = simulate_unified_ledger_ext(ev_map_16["D0_PROD"], OOS_REF_MS, s10b_end_ms, {"DIRECTIONAL"})["metrics"]
    p0_matched = simulate_unified_ledger_ext(ev_other3, OOS_REF_MS, s10b_end_ms, {"SWING_4H", "SCALP", "GOLDEN_POT"})["metrics"]
    d0_m = results["D0_PROD"]["OOS_REF"]
    parity_check = {
        "matched_window": {
            "s10b_end_ms": int(s10b_end_ms), "d0_delta_trades": int(d0_matched["trades_count"] - ref_d0["trades_count"]), "d0_delta_pf": round(float(d0_matched["profit_factor"] - ref_d0["profit_factor"]), 4),
            "p0_delta_trades": int(p0_matched["trades_count"] - ref_p0["trades_count"]), "p0_delta_pf": round(float(p0_matched["profit_factor"] - ref_p0["profit_factor"]), 4),
            "passed": bool(abs(d0_matched["trades_count"] - ref_d0["trades_count"]) <= 3 and abs(d0_matched["profit_factor"] - ref_d0["profit_factor"]) <= 0.01 and abs(p0_matched["trades_count"] - ref_p0["trades_count"]) <= 3 and abs(p0_matched["profit_factor"] - ref_p0["profit_factor"]) <= 0.01),
        },
        "full_live_window": {"common_end_ms": int(common_end), "d0_delta_trades": int(d0_m["trades_count"] - ref_d0["trades_count"]), "d0_delta_pf": round(float(d0_m["profit_factor"] - ref_d0["profit_factor"]), 4), "p0_delta_trades": int(p0_oos["trades_count"] - ref_p0["trades_count"]), "p0_delta_pf": round(float(p0_oos["profit_factor"] - ref_p0["profit_factor"]), 4)},
    }
    parity_check["passed"] = parity_check["matched_window"]["passed"]

    logged_ids: List[str] = list(existing_e2e)
    if args.log_trials:
        for k in ("D0_PROD", "P0_3STRAT", *CAND_SPECS):
            exp_name = f"E_S12_R2_E2E_{k}"
            if exp_name in existing_exp:
                continue
            m = p0_oos if k == "P0_3STRAT" else results[k]["OOS_REF"]
            st_lbl = "S12_CONTROL" if k in ("D0_PROD", "P0_3STRAT") else f"S12_{gates[k]['verdict']}"
            logged_ids.append(log_trial(
                "S12", exp_name, "PORTFOLIO_3STRAT" if k == "P0_3STRAT" else "DIRECTIONAL_1H",
                "MULTI" if k == "P0_3STRAT" else "BTC_ETH_SOL", "1h", {"cand": k, "cost_side": 0.0008},
                "2025-11-20..2026-12-14", True, int(m["trades_count"]), float(m["net_pnl_usd"]),
                float(m["net_pnl_pct"]), float(m["sharpe_net"]), float(m["max_dd_pct"]), float(m["win_rate_pct"]),
                st_lbl, f"PF={m['profit_factor']};exp={m['expectancy_net_pct']}%",
            ))

    sha_after = _snapshot_protected()
    if sha_before != sha_after:
        raise RuntimeError("Protected .env or models/*.joblib SHA-256 changed!")
    go_cands = [k for k in CAND_SPECS if gates[k]["verdict"] == "GO"]
    report = sanitize_json({
        "metadata": {
            "wave": "S12", "stage": "Stage 3 — Clean Committee E2E, Stress & 11-Point Gate",
            "generated_utc": datetime.now(timezone.utc).isoformat(), "runtime_s": round(time.time() - t0_wall, 2),
            "read_only_db": True, "live_models_unchanged_sha256": sha_before == sha_after, "sha256_snapshot": sha_after,
            "n_trials_total": n_trials_tot, "var_trials_used": round(vt, 4), "family_pbo_oos_ref": round(pbo_fam, 4),
            "s10b_control_parity": parity_check,
            "selected_stage2_candidates": [{"candidate_id": c1_id, "family": c1_fam, "target": c1_tgt, "oof_sharpe": c1_sh}, {"candidate_id": c2_id, "family": c2_fam, "target": c2_tgt, "oof_sharpe": c2_sh}],
            "model_cutoffs": {c1_id: c1_meta, c2_id: c2_meta}, "logged_trial_ids": logged_ids,
        },
        "controls": {"D0_PROD": results["D0_PROD"], "P0_3STRAT": p0_windows, "P0_3STRAT_OOS_REF": p0_oos},
        "candidates": results, "portfolio_4strat_oos_ref": port4_oos, "consolidated_portfolio_comparison": cons_port,
        "gates": gates, "summary": {"verdict": "GO" if go_cands else "NO-GO", "go_candidates": go_cands},
    })
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, allow_nan=False)
    os.replace(args.out + ".tmp", args.out)
    _log(f"Saved {args.out} in {report['metadata']['runtime_s']}s | summary={report['summary']} | parity={parity_check}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
