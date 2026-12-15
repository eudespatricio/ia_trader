#!/usr/bin/env python3
"""Wave S12-B: Forensic Ablation Core-2 (Tech+OrderFlow) + L2 TapeReading & Side-Stratified Permutation."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore", category=UserWarning)

from agents import AgentSignal, MacroAgent, OnChainAgent, OrderFlowAgent, RiskSentinelAgent, SentimentAgent, TechnicalAgent  # noqa: E402
from agents.tape_reading_agent import TapeReadingAgent  # noqa: E402
from consensus_judge import ConsensusJudge  # noqa: E402
from learning_tracker import DEFAULT_ML_1H_MAX_CANDLES, ML_1H_TRAINING_SYMBOLS  # noqa: E402
from leverage_policy import decide_leverage  # noqa: E402
from scripts.eval_s8_wave1_oos import CONF_MIN, DIR_SYMS, _build_sd_task, compute_btc_1h_regimes, load_binance_candles, prior_sharpe_variance_floor, utc_ms  # noqa: E402
from scripts.eval_s9b_portfolio_reference import DIR_P, _fit_causal_ens  # noqa: E402
from scripts.eval_s12_agent_scorecard import _SplicedCausalEnsemble, _build_d3_ml_tech_signal, _eval_committee_variant, _snapshot_protected  # noqa: E402
from scripts.eval_s12_directional_1h_e2e import _simulate_ladder_cost, _trade_pf_bootstrap  # noqa: E402
from scripts.majors_s6_sim import B1H, FastCachedEnricher, SD, _PrecomputedEnsemble, load_funding_map, ro_connect, sanitize_json  # noqa: E402
from scripts.run_paper_simulation import PaperTradingDaemon  # noqa: E402
from scripts.s10b_directional_1h_autopsy import OOS_REF_MS, Y2024, Y2025, Y2026, _build_regime_matrix, simulate_unified_ledger_ext  # noqa: E402
from statistical_rigor import TRIAL_LOG_PATH, deflated_sharpe_ratio, log_trial  # noqa: E402

CACHE_DB, MICRO_DB = os.path.join(ROOT, "datasets", "market_cache.db"), os.path.join(ROOT, "datasets", "microstructure.db")
S12_JSON = os.path.join(ROOT, "datasets", "reports", "s12_directional_1h_oos_20261214.json")
OUT_JSON = os.path.join(ROOT, "datasets", "reports", "s12b_dir1h_core_tape_ablation_20261215.json")
MICRO_SYMS_3: Tuple[str, ...] = tuple(DIR_SYMS)
MICRO_SYMS_6: Tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "NEARUSDT", "LINKUSDT", "DOGEUSDT")
MICRO_START_MS, PRE_2048_SPLIT_MS = utc_ms(2026, 10, 15) + 12 * B1H, utc_ms(2026, 11, 20)
D0_LADDER = (DIR_P.sl_atr_mult, DIR_P.tp1_atr_mult, DIR_P.tp2_atr_mult, DIR_P.tp1_fraction, DIR_P.tp2_fraction, DIR_P.trail_atr_mult, DIR_P.max_holding_bars)
COST_REGIMES: Dict[str, float] = {"10bps": 0.0005, "16bps": 0.0008, "24bps": 0.0012}
ALL_VARIANTS: Tuple[str, ...] = (
    "V0_PROD_6AG_NO_TAPE", "V1_PROD_6AG_WITH_TAPE",
    "V2_CORE2_NO_TAPE", "V3_CORE2_WITH_TAPE", "V4_CORE2_WITH_TAPE_STRICT_MICRO",
    "V5_TECH_ONLY_WITH_TAPE", "V6_D3_ML_WITH_TAPE", "V7_D3_ML_CORE2_TAPE",
)
WORKERS, N_PERM = 8, 2000
GW: Dict[str, Any] = {}


def _log(msg: str) -> None: print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
def _iso(ms: int) -> str: return datetime.fromtimestamp(int(ms) / 1000.0, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _apply_tape_gate(d_int: int, conf: float, mode: str, tr_ok: bool, tr_v: int) -> Tuple[int, float]:
    """Apply post-committee TapeReading gate: none, fail_open, or fail_closed."""
    if d_int not in (-1, 1) or mode == "none":
        return d_int, float(conf)
    if mode == "fail_open":
        return (0, float(conf)) if (tr_ok and tr_v != d_int) else (d_int, float(conf))
    if mode == "fail_closed":
        return (d_int, float(conf)) if (tr_ok and tr_v == d_int) else (0, float(conf))
    raise ValueError(f"Unknown tape mode: {mode}")


def _eval_single_primary(sig: AgentSignal, min_conf: float, p1_v: bool, vp2_b: bool, vp2_s: bool, sr_b: bool, sr_s: bool) -> Tuple[int, float]:
    """Evaluate standalone primary signal bypassing ConsensusJudge min_directional_agents=2."""
    if p1_v:
        return 0, 1.0
    d_raw = 1 if sig.direction == "BUY" else (-1 if sig.direction == "SELL" else 0)
    if d_raw == 0:
        return 0, float(sig.confidence)
    if vp2_b if d_raw > 0 else vp2_s:
        return 0, 1.0
    conf = float(sig.confidence)
    return (0, conf) if (conf < float(min_conf) or (sr_b if d_raw > 0 else sr_s)) else (d_raw, conf)


def decide_variant_signal(
    variant: str, judge: ConsensusJudge, ta_d0: AgentSignal, ta_d3: AgentSignal,
    of_s: AgentSignal, snt_s: AgentSignal, mac_s: AgentSignal, onc_s: AgentSignal,
    reg_raw: str, p1_v: bool, vp2_b: bool, vp2_s: bool, sr_b: bool, sr_s: bool,
    tr_ok: bool, tr_v: int, conf_min: float = CONF_MIN,
) -> Tuple[int, float]:
    """Deterministically resolve (direction_int, confidence) for one of the 8 S12-B variants."""
    if variant not in ALL_VARIANTS:
        raise ValueError(f"Unknown S12-B variant: {variant}")
    s_clear = AgentSignal("RiskSentinelAgent", "HOLD", 0.50, 1.0, "CLEAR", is_veto=False, timestamp=ta_d0.timestamp)

    def _comm(sigs: List[AgentSignal]) -> Tuple[int, float]:
        d_raw, conf, _, _ = _eval_committee_variant(judge, sigs, reg_raw, p1_v, vp2_b, vp2_s, sr_b, sr_s, True)
        return (0, conf) if (d_raw != 0 and conf < float(conf_min)) else (d_raw, conf)

    if variant in ("V0_PROD_6AG_NO_TAPE", "V1_PROD_6AG_WITH_TAPE"):
        mode = "none" if variant == "V0_PROD_6AG_NO_TAPE" else "fail_open"
        return _apply_tape_gate(*_comm([s_clear, ta_d0, of_s, snt_s, mac_s, onc_s]), mode, tr_ok, tr_v)
    if variant in ("V2_CORE2_NO_TAPE", "V3_CORE2_WITH_TAPE", "V4_CORE2_WITH_TAPE_STRICT_MICRO"):
        mode = "none" if variant == "V2_CORE2_NO_TAPE" else ("fail_open" if variant == "V3_CORE2_WITH_TAPE" else "fail_closed")
        return _apply_tape_gate(*_comm([s_clear, ta_d0, of_s]), mode, tr_ok, tr_v)
    if variant == "V5_TECH_ONLY_WITH_TAPE":
        return _apply_tape_gate(*_eval_single_primary(ta_d0, conf_min, p1_v, vp2_b, vp2_s, sr_b, sr_s), "fail_closed", tr_ok, tr_v)
    if variant == "V6_D3_ML_WITH_TAPE":
        return _apply_tape_gate(*_eval_single_primary(ta_d3, 0.72, p1_v, vp2_b, vp2_s, sr_b, sr_s), "fail_closed", tr_ok, tr_v)
    return _apply_tape_gate(*_comm([s_clear, ta_d3, of_s]), "fail_closed", tr_ok, tr_v)


def _worker_init() -> None:
    GW["enr"] = FastCachedEnricher(GW["cache_db"], GW["micro_db"])
    GW["sentinel"], GW["of"], GW["macro"], GW["onch"], GW["sent"] = RiskSentinelAgent(), OrderFlowAgent(), MacroAgent(), OnChainAgent(), SentimentAgent()
    GW["tech_d0"] = TechnicalAgent(model=GW["spliced_pe"], confidence_threshold=0.55)
    GW["tape"], GW["judge"] = TapeReadingAgent(db_path=GW["micro_db"]), ConsensusJudge(min_consensus_threshold=0.30)


def _audit_bar_worker(task: Tuple[str, int]) -> Dict[str, Any]:
    sym, i = task
    sd = GW["sd1h"][sym]
    ts, reg_raw = int(sd.ts[i]), str(GW["reg1h"][sym][i])
    close_ts = ts + B1H
    row = {**sd.df.iloc[i].to_dict(), "symbol": sym, "regime": reg_raw}
    ctx = GW["enr"].enrich(sym, row, sd.df.iloc[max(0, i - 199) : i + 1], close_ts, timeframe="1h")
    GW["spliced_pe"].set_active_symbol(sym)
    ph, pb, ps = (float(x) for x in GW["spliced_pe"].predict_proba(row)[0])
    s_p1 = GW["sentinel"].evaluate(ctx)
    p1_v = bool(s_p1.is_veto)
    vp2_b = p1_v or bool(GW["sentinel"].evaluate({**ctx, "intended_direction": "BUY"}).is_veto)
    vp2_s = p1_v or bool(GW["sentinel"].evaluate({**ctx, "intended_direction": "SELL"}).is_veto)
    ta_d0, ta_d3 = GW["tech_d0"].evaluate(ctx), _build_d3_ml_tech_signal(row, ph, pb, ps, ts)
    of_s, mac_s, onc_s, snt_s = GW["of"].evaluate(ctx), GW["macro"].evaluate(ctx), GW["onch"].evaluate(ctx), GW["sent"].evaluate(ctx)
    tr_res = GW["tape"].evaluate(sym, now_ms=close_ts, allow_live_fallback=False) if close_ts >= MICRO_START_MS else {"status": "UNAVAILABLE", "vote": "HOLD"}
    tr_ok = str(tr_res.get("status")) == "OK"
    tr_v = 1 if tr_res.get("vote") == "BUY" else (-1 if tr_res.get("vote") == "SELL" else 0)
    sr_b, sr_s = (PaperTradingDaemon._directional_near_sr_blocked(ds, row) is not None for ds in ("BUY", "SELL"))
    s_clear, j = AgentSignal("RiskSentinelAgent", "HOLD", 0.50, 1.0, "CLEAR", is_veto=False, timestamp=ts), GW["judge"]

    c6 = _eval_committee_variant(j, [s_clear, ta_d0, of_s, snt_s, mac_s, onc_s], reg_raw, p1_v, vp2_b, vp2_s, sr_b, sr_s, True)[:2]
    c2 = _eval_committee_variant(j, [s_clear, ta_d0, of_s], reg_raw, p1_v, vp2_b, vp2_s, sr_b, sr_s, True)[:2]
    c2_d3 = _eval_committee_variant(j, [s_clear, ta_d3, of_s], reg_raw, p1_v, vp2_b, vp2_s, sr_b, sr_s, True)[:2]
    s5 = _eval_single_primary(ta_d0, CONF_MIN, p1_v, vp2_b, vp2_s, sr_b, sr_s)
    s6 = _eval_single_primary(ta_d3, 0.72, p1_v, vp2_b, vp2_s, sr_b, sr_s)
    vars_out = {
        "V0_PROD_6AG_NO_TAPE": c6, "V1_PROD_6AG_WITH_TAPE": _apply_tape_gate(*c6, "fail_open", tr_ok, tr_v),
        "V2_CORE2_NO_TAPE": c2, "V3_CORE2_WITH_TAPE": _apply_tape_gate(*c2, "fail_open", tr_ok, tr_v),
        "V4_CORE2_WITH_TAPE_STRICT_MICRO": _apply_tape_gate(*c2, "fail_closed", tr_ok, tr_v),
        "V5_TECH_ONLY_WITH_TAPE": _apply_tape_gate(*s5, "fail_closed", tr_ok, tr_v),
        "V6_D3_ML_WITH_TAPE": _apply_tape_gate(*s6, "fail_closed", tr_ok, tr_v),
        "V7_D3_ML_CORE2_TAPE": _apply_tape_gate(*c2_d3, "fail_closed", tr_ok, tr_v),
    }
    return {"sym": sym, "i": i, "ts": ts, "open_t": close_ts, "reg": reg_raw, "tr_ok": tr_ok, "vars": vars_out}


def run_side_stratified_permutation_test(
    executed_trades: Sequence[Dict[str, Any]], bar_pool_by_sym_side: Dict[Tuple[str, int], np.ndarray],
    n_perm: int = N_PERM, seed: int = 42,
) -> Dict[str, Any]:
    """Test whether entry timing beats side- and symbol-stratified random 1h entries in the same window."""
    if not executed_trades:
        return {"n_trades": 0, "n_perm": int(n_perm), "obs_avg_r": 0.0, "null_mean_avg_r": 0.0, "null_std_avg_r": 0.0, "alpha_over_side_null_r": 0.0, "z_score": 0.0, "p_perm_side_stratified": 1.0, "by_side": {}}
    strata = Counter((str(t["sym"]), int(t["d"])) for t in executed_trades)
    obs_all = np.array([float(t["r_net"]) for t in executed_trades], dtype=np.float64)
    n_tot, obs_mean, rng = len(obs_all), float(np.mean(obs_all)), np.random.default_rng(seed)
    null_all = np.zeros(int(n_perm), dtype=np.float64)
    side_sums = {-1: np.zeros(int(n_perm), dtype=np.float64), 1: np.zeros(int(n_perm), dtype=np.float64)}
    side_cnt = {-1: sum(k for (_, d), k in strata.items() if d < 0), 1: sum(k for (_, d), k in strata.items() if d > 0)}
    for (sym, d_int), k in sorted(strata.items()):
        pool = np.asarray(bar_pool_by_sym_side.get((sym, d_int), np.empty(0, dtype=np.float64)), dtype=np.float64)
        if len(pool) == 0:
            raise ValueError(f"Empty bar_pool for stratum ({sym}, {d_int})")
        idx = np.column_stack([rng.choice(len(pool), size=k, replace=False) for _ in range(int(n_perm))]).T if k <= len(pool) else rng.integers(0, len(pool), size=(int(n_perm), k))
        draws = pool[idx].sum(axis=1)
        null_all += draws
        side_sums[1 if d_int > 0 else -1] += draws

    null_avg = null_all / float(n_tot)
    null_mean, null_std = float(np.mean(null_avg)), float(np.std(null_avg, ddof=1)) if n_perm > 1 else 0.0
    p_val = float((1 + int(np.sum(null_avg >= obs_mean))) / (int(n_perm) + 1))
    by_side: Dict[str, Any] = {}
    for d_int, lbl in ((1, "LONG"), (-1, "SHORT")):
        cnt = side_cnt[d_int]
        if cnt == 0:
            by_side[lbl] = {"n": 0, "obs_avg_r": 0.0, "null_mean_avg_r": 0.0, "alpha_over_side_null_r": 0.0, "p_perm": 1.0}
            continue
        o_s = float(np.mean([float(t["r_net"]) for t in executed_trades if (1 if int(t["d"]) > 0 else -1) == d_int]))
        n_s = side_sums[d_int] / float(cnt)
        by_side[lbl] = {"n": int(cnt), "obs_avg_r": round(o_s, 4), "null_mean_avg_r": round(float(np.mean(n_s)), 4), "alpha_over_side_null_r": round(o_s - float(np.mean(n_s)), 4), "p_perm": round(float((1 + int(np.sum(n_s >= o_s))) / (int(n_perm) + 1)), 4)}
    return {"n_trades": int(n_tot), "n_perm": int(n_perm), "obs_avg_r": round(obs_mean, 4), "null_mean_avg_r": round(null_mean, 4), "null_std_avg_r": round(null_std, 4), "alpha_over_side_null_r": round(obs_mean - null_mean, 4), "z_score": round((obs_mean - null_mean) / null_std, 3) if null_std > 1e-12 else 0.0, "p_perm_side_stratified": round(p_val, 4), "by_side": by_side}


def _summarize_r_group(r_vals: Sequence[float], net_f_vals: Sequence[float]) -> Dict[str, Any]:
    if not r_vals:
        return {"n": 0, "wr_pct": 0.0, "pf": 0.0, "avg_r": 0.0, "sum_r": 0.0, "avg_net_bps": 0.0}
    ra, na = np.asarray(r_vals, dtype=np.float64), np.asarray(net_f_vals, dtype=np.float64)
    gp, gl = float(np.sum(ra[ra > 0.0])), float(np.sum(np.abs(ra[ra <= 0.0])))
    pf = (gp / gl) if gl > 0.0 else (999.0 if gp > 0.0 else 0.0)
    return {"n": int(len(ra)), "wr_pct": round(100.0 * float(np.mean(ra > 0.0)), 2), "pf": round(pf, 3), "avg_r": round(float(np.mean(ra)), 4), "sum_r": round(float(np.sum(ra)), 2), "avg_net_bps": round(10_000.0 * float(np.mean(na)), 2)}


def replay_live_flow_gate_log(
    con_cache: Any, sd1h: Dict[str, SD], funding_map: Dict[str, Any], cost_side: float, n_perm: int = N_PERM, seed: int = 42,
) -> Dict[str, Any]:
    """Replay causal DIR_P ladder on live flow_gate_log events and run side-stratified label permutation."""
    rows = con_cache.execute("SELECT ts_ms, symbol, direction, decision FROM flow_gate_log WHERE strategy_type='DIRECTIONAL' AND decision IN ('PASSED','BLOCKED') ORDER BY ts_ms ASC").fetchall()
    eval_rows: List[Tuple[str, str, int, float, float]] = []
    skipped = 0
    for ts_ms, sym, direc, dec in rows:
        sym_s, d_s = str(sym), str(direc).upper()
        if sym_s not in sd1h or d_s not in ("BUY", "SELL"):
            skipped += 1; continue
        bar_open = ((int(ts_ms) // B1H) * B1H) - B1H
        ts_arr = sd1h[sym_s].ts
        pos = int(np.searchsorted(ts_arr, bar_open))
        if pos >= len(ts_arr) or int(ts_arr[pos]) != bar_open:
            skipped += 1; continue
        sd = sd1h[sym_s]
        out = _simulate_ladder_cost(sd.ts, sd.h, sd.l, sd.c, sd.atr, pos, (1 if d_s == "BUY" else -1), D0_LADDER, funding_map.get(sym_s), cost_side=cost_side)
        if out is None:
            skipped += 1; continue
        eval_rows.append((sym_s, d_s, 1 if str(dec) == "PASSED" else 0, float(out["r_net"]), float(out["net_f"])))

    grp = lambda df, sf=None: _summarize_r_group([x[3] for x in eval_rows if x[2] == df and (sf is None or x[1] == sf)], [x[4] for x in eval_rows if x[2] == df and (sf is None or x[1] == sf)])  # noqa: E731
    rng = np.random.default_rng(seed)

    def _perm_diff(sub: List[Tuple[str, str, int, float, float]], stratify: bool) -> Dict[str, Any]:
        pr, br = [x[3] for x in sub if x[2] == 1], [x[3] for x in sub if x[2] == 0]
        if not pr or not br:
            return {"diff_avg_r": 0.0, "p_perm": 1.0}
        obs, rv, lv = float(np.mean(pr) - np.mean(br)), np.array([x[3] for x in sub], dtype=np.float64), np.array([x[2] for x in sub], dtype=np.int64)
        grps: Dict[Any, List[int]] = defaultdict(list)
        for idx, x in enumerate(sub):
            grps[(x[0], x[1]) if stratify else "ALL"].append(idx)
        ig = [(np.asarray(v, dtype=np.int64), lv[np.asarray(v, dtype=np.int64)]) for v in grps.values()]
        np_f, nb_f, tot_r, diffs = float(len(pr)), float(len(br)), float(np.sum(rv)), np.empty(int(n_perm), dtype=np.float64)
        for k in range(int(n_perm)):
            pl = np.empty_like(lv)
            for idxs, glv in ig:
                pl[idxs] = rng.permutation(glv)
            sp = float(np.sum(rv[pl == 1]))
            diffs[k] = (sp / np_f) - ((tot_r - sp) / nb_f)
        return {"diff_avg_r": round(obs, 4), "p_perm": round(float((1 + int(np.sum(diffs >= obs))) / (int(n_perm) + 1)), 4)}

    return {
        "total_db_rows": len(rows), "evaluated_rows": len(eval_rows), "skipped_rows": skipped, "cost_rt_bps": round(2.0 * cost_side * 10_000.0, 1),
        "groups": {"PASSED": {"ALL": grp(1), "BUY": grp(1, "BUY"), "SELL": grp(1, "SELL")}, "BLOCKED": {"ALL": grp(0), "BUY": grp(0, "BUY"), "SELL": grp(0, "SELL")}},
        "permutation_test": {"n_perm": int(n_perm), "side_stratified": _perm_diff(eval_rows, True), "pooled_unstratified": _perm_diff(eval_rows, False), "buy_only": _perm_diff([x for x in eval_rows if x[1] == "BUY"], True), "sell_only": _perm_diff([x for x in eval_rows if x[1] == "SELL"], True)},
    }


def _build_events_for_variant(
    recs: Sequence[Dict[str, Any]], vname: str, ladder_map_cs: Dict[Tuple[str, int, int], Optional[Dict[str, Any]]],
    sd1h: Dict[str, SD], start_by_sym: Dict[str, int], end_ms: int,
) -> List[Dict[str, Any]]:
    evs: List[Dict[str, Any]] = []
    for r in recs:
        sym, i_b, ot = str(r["sym"]), int(r["i"]), int(r["open_t"])
        d_int, conf = r["vars"][vname]
        if sym not in start_by_sym or ot < start_by_sym[sym] or ot >= end_ms or d_int not in (-1, 1):
            continue
        out = ladder_map_cs.get((sym, i_b, int(d_int)))
        if out is None:
            continue
        sd = sd1h[sym]
        lev = float(decide_leverage(max(0.55, float(conf)), atr_pct=float(sd.atr[i_b]) / float(sd.c[i_b]), regime_alignment=True, timeframe="1h", max_leverage=3.0))
        evs.append({"strategy": "DIRECTIONAL", "sym": sym, "i": i_b, "ts": int(r["ts"]), "reg": str(r["reg"]), "d": int(d_int), "conf": float(conf), "lev": lev, "risk_scale": 1.0, "cap_pct": 0.25, **out})
    return evs


def _sim_metrics(evs: Sequence[Dict[str, Any]], t0: int, t1: int, n_trials_tot: int, vt: float, extras: bool = True) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    sim = simulate_unified_ledger_ext(evs, t0, t1, {"DIRECTIONAL"})
    m, dr, tr = dict(sim["metrics"]), sim["daily_returns"], sim["closed_trades"]
    m["dsr"] = round(float(deflated_sharpe_ratio(m["sharpe_net"], dr, n_trials_tot, vt, 365.0)["dsr"]) if len(dr) > 2 else 0.0, 4)
    if extras:
        m["pf_95ci"] = list(_trade_pf_bootstrap(tr, n_iters=1000, seed=42))
        m["breakdown"] = _build_regime_matrix(tr)
    return m, tr


def main() -> int:
    try:
        os.nice(10)
    except OSError as exc:
        _log(f"os.nice skipped: {exc}")
    ap = argparse.ArgumentParser(description="Wave S12-B: Core-2 + TapeReading Ablation & Side-Stratified Permutation")
    ap.add_argument("--out", default=OUT_JSON)
    ap.add_argument("--no-log-trials", action="store_true")
    args, t0_wall, sha_before = ap.parse_args(), time.time(), _snapshot_protected()

    tmp_dir, con = tempfile.mkdtemp(prefix="s12b_"), ro_connect(CACHE_DB)
    try:
        pilot_row = con.execute("SELECT value FROM simulation_settings WHERE key='pilot_start_utc'").fetchone()
        cb_row = con.execute("SELECT state, is_trading_allowed FROM circuit_breaker_state WHERE id=1").fetchone()
        funding_map = load_funding_map(con, MICRO_SYMS_6)
        raw1h = {s: load_binance_candles(con, s, "1h") for s in MICRO_SYMS_6}
        _log("Fitting causal 1h ensembles (pre2024, pre2025, pre2025_1120) in temp dir...")
        ens24 = _fit_causal_ens(con, DIR_SYMS, "1h", DEFAULT_ML_1H_MAX_CANDLES, Y2024, 12, 1.5, 1.0, None, tmp_dir)
        ens25 = _fit_causal_ens(con, ML_1H_TRAINING_SYMBOLS, "1h", DEFAULT_ML_1H_MAX_CANDLES, Y2025, 12, 1.5, 1.0, None, tmp_dir)
        ens_oos = _fit_causal_ens(con, ML_1H_TRAINING_SYMBOLS, "1h", DEFAULT_ML_1H_MAX_CANDLES, OOS_REF_MS, 12, 1.5, 1.0, None, tmp_dir)
    finally:
        con.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    mcon = ro_connect(MICRO_DB)
    try:
        book_cov, micro_start_6 = {}, {}
        for s in MICRO_SYMS_6:
            cnt, mn, mx = mcon.execute("SELECT COUNT(*), MIN(ts_ms), MAX(ts_ms) FROM book_features WHERE symbol=?", (s,)).fetchone()
            micro_start_6[s] = max(MICRO_START_MS, ((int(mn) + B1H - 1) // B1H) * B1H)
            book_cov[s] = {"rows": int(cnt), "min_utc": _iso(int(mn)), "max_utc": _iso(int(mx)), "first_1h_close_utc": _iso(micro_start_6[s])}
    finally:
        mcon.close()

    with mp.get_context("fork").Pool(6) as pool:
        sd1h = dict(pool.map(_build_sd_task, [(s, raw1h[s]) for s in MICRO_SYMS_6]))
    btc_cts, btc_reg = compute_btc_1h_regimes(raw1h["BTCUSDT"])
    reg1h = {s: np.where((ib := np.searchsorted(btc_cts, sd1h[s].ts + B1H, side="right") - 1) >= 0, btc_reg[np.maximum(ib, 0)], "SIDEWAYS_RANGE") for s in MICRO_SYMS_6}
    common_end = min(int(sd1h[s].ts[-1]) for s in MICRO_SYMS_3) + B1H
    common_end_6 = min(int(sd1h[s].ts[-1]) for s in MICRO_SYMS_6) + B1H

    dfs_3, dfs_6 = {s: sd1h[s].df for s in MICRO_SYMS_3}, {s: sd1h[s].df for s in MICRO_SYMS_6}
    spliced_pe = _SplicedCausalEnsemble(_PrecomputedEnsemble.from_ensemble(ens24, dfs_3), _PrecomputedEnsemble.from_ensemble(ens25, dfs_3), _PrecomputedEnsemble.from_ensemble(ens_oos, dfs_6))
    GW.update(cache_db=CACHE_DB, micro_db=MICRO_DB, sd1h=sd1h, reg1h=reg1h, spliced_pe=spliced_pe)

    tasks = [(s, int(i)) for s in MICRO_SYMS_6 for i in np.nonzero((sd1h[s].ts >= (Y2024 if s in MICRO_SYMS_3 else micro_start_6[s] - B1H)) & np.isfinite(sd1h[s].atr) & (sd1h[s].atr > 0.0))[0]]
    _log(f"Auditing {len(tasks)} causal 1h bars across 6 majors (3 core >=2024, 3 extra >=book_features)...")
    with mp.get_context("fork").Pool(WORKERS, initializer=_worker_init) as pool:
        recs = sorted(pool.imap_unordered(_audit_bar_worker, tasks, chunksize=180), key=lambda r: (int(r["ts"]), str(r["sym"])))

    needed_keys: set[Tuple[str, int, int]] = set()
    for r in recs:
        sym, i_b, ot = str(r["sym"]), int(r["i"]), int(r["open_t"])
        for d_int, _ in r["vars"].values():
            if d_int in (-1, 1):
                needed_keys.add((sym, i_b, int(d_int)))
        if micro_start_6[sym] <= ot < common_end_6:
            needed_keys.update(((sym, i_b, 1), (sym, i_b, -1)))

    _log(f"Precomputing DIR_P ladders ({len(needed_keys)} keys x 3 costs)...")
    ladder_by_cs = {cn: {(s, ib, d): _simulate_ladder_cost(sd1h[s].ts, sd1h[s].h, sd1h[s].l, sd1h[s].c, sd1h[s].atr, ib, d, D0_LADDER, funding_map.get(s), cside) for (s, ib, d) in needed_keys} for cn, cside in COST_REGIMES.items()}

    bar_pool_3, bar_pool_6 = {}, {}
    for cname in ("10bps", "16bps"):
        p3, p6, cmap = defaultdict(list), defaultdict(list), ladder_by_cs[cname]
        for r in recs:
            sym, i_b, ot = str(r["sym"]), int(r["i"]), int(r["open_t"])
            if not (micro_start_6[sym] <= ot < common_end_6):
                continue
            for d_int in (-1, 1):
                if (out := cmap.get((sym, i_b, d_int))) is not None:
                    p6[(sym, d_int)].append(float(out["r_net"]))
                    if sym in MICRO_SYMS_3:
                        p3[(sym, d_int)].append(float(out["r_net"]))
        bar_pool_3[cname] = {k: np.asarray(v, dtype=np.float64) for k, v in p3.items()}
        bar_pool_6[cname] = {k: np.asarray(v, dtype=np.float64) for k, v in p6.items()}

    tl_df = pd.read_csv(TRIAL_LOG_PATH) if os.path.exists(TRIAL_LOG_PATH) else pd.DataFrame()
    existing_exp = set(tl_df["experiment"].astype(str)) if not tl_df.empty and "experiment" in tl_df.columns else set()
    existing_ids = [str(x) for x in tl_df.loc[tl_df["experiment"].astype(str).str.startswith("E_S12B_"), "trial_id"]] if not tl_df.empty and "experiment" in tl_df.columns else []
    pending = [f"E_S12B_3M_{v}" for v in ("V0_PROD_6AG_NO_TAPE", "V2_CORE2_NO_TAPE", "V3_CORE2_WITH_TAPE")] + [f"E_S12B_M60_{v}_16BPS" for v in ALL_VARIANTS]
    n_trials_tot = len(tl_df) + (0 if args.no_log_trials else sum(1 for e in pending if e not in existing_exp))
    (floor_var, _) = prior_sharpe_variance_floor()

    long_vars = ("V0_PROD_6AG_NO_TAPE", "V2_CORE2_NO_TAPE", "V3_CORE2_WITH_TAPE")
    long_evs = {v: _build_events_for_variant(recs, v, ladder_by_cs["16bps"], sd1h, {s: Y2024 for s in MICRO_SYMS_3}, common_end) for v in long_vars}
    long_wins = {"WF_2024": (Y2024, Y2025), "WF_2025": (Y2025, Y2026), "WF_2026": (Y2026, common_end), "OOS_REF": (OOS_REF_MS, common_end)}
    vt_long = max(float(np.var([simulate_unified_ledger_ext(long_evs[v], OOS_REF_MS, common_end, {"DIRECTIONAL"})["metrics"]["sharpe_net"] for v in long_vars], ddof=1)), floor_var)
    long_res = {v: {wn: _sim_metrics(long_evs[v], w0, w1, n_trials_tot, vt_long, extras=(wn == "OOS_REF"))[0] for wn, (w0, w1) in long_wins.items()} for v in long_vars}

    s12_ref = json.load(open(S12_JSON, "r", encoding="utf-8"))
    s12_d0, s12_end = s12_ref["candidates"]["D0_PROD"]["OOS_REF"], int(s12_ref["metadata"]["s10b_control_parity"]["full_live_window"]["common_end_ms"])
    v0_m = simulate_unified_ledger_ext(long_evs["V0_PROD_6AG_NO_TAPE"], OOS_REF_MS, s12_end, {"DIRECTIONAL"})["metrics"]
    parity_check = {
        "s12_oos_end_ms": s12_end, "s12b_common_end_ms": int(common_end),
        "s12_d0_n": int(s12_d0["trades_count"]), "s12_d0_pf": float(s12_d0["profit_factor"]),
        "v0_matched_n": int(v0_m["trades_count"]), "v0_matched_pf": float(v0_m["profit_factor"]),
        "delta_n": int(v0_m["trades_count"]) - int(s12_d0["trades_count"]), "delta_pf": round(float(v0_m["profit_factor"]) - float(s12_d0["profit_factor"]), 4),
        "passed": abs(int(v0_m["trades_count"]) - int(s12_d0["trades_count"])) <= 2 and abs(float(v0_m["profit_factor"]) - float(s12_d0["profit_factor"])) <= 0.005,
    }

    def _run_micro(syms: Tuple[str, ...], start_map: Dict[str, int], end_t: int, pool_map: Dict[str, Dict[Tuple[str, int], np.ndarray]]) -> Dict[str, Any]:
        suite: Dict[str, Any] = {}
        s_map = {s: start_map[s] for s in syms}
        for cname in COST_REGIMES:
            ev_v = {v: _build_events_for_variant(recs, v, ladder_by_cs[cname], sd1h, s_map, end_t) for v in ALL_VARIANTS}
            vt_c = max(float(np.var([simulate_unified_ledger_ext(ev_v[v], MICRO_START_MS, end_t, {"DIRECTIONAL"})["metrics"]["sharpe_net"] for v in ALL_VARIANTS], ddof=1)), floor_var)
            c_out = {}
            for v in ALL_VARIANTS:
                m, tr = _sim_metrics(ev_v[v], MICRO_START_MS, end_t, n_trials_tot, vt_c, extras=True)
                m["by_subperiod"] = {"Oct15_Nov19": simulate_unified_ledger_ext(ev_v[v], MICRO_START_MS, PRE_2048_SPLIT_MS, {"DIRECTIONAL"})["metrics"], "Nov20_Dec14": simulate_unified_ledger_ext(ev_v[v], PRE_2048_SPLIT_MS, end_t, {"DIRECTIONAL"})["metrics"]}
                if cname in pool_map:
                    m["side_stratified_permutation"] = run_side_stratified_permutation_test(tr, pool_map[cname], n_perm=N_PERM, seed=42)
                c_out[v] = m
            suite[cname] = c_out
        return suite

    _log("Running MICRO_60D (3 & 6 majors) x 10/16/24 bps + side-stratified permutation...")
    micro_3 = _run_micro(MICRO_SYMS_3, {s: MICRO_START_MS for s in MICRO_SYMS_3}, common_end, bar_pool_3)
    micro_6 = _run_micro(MICRO_SYMS_6, micro_start_6, common_end_6, bar_pool_6)

    con_ro = ro_connect(CACHE_DB)
    try:
        fg_replay = {c: replay_live_flow_gate_log(con_ro, sd1h, funding_map, cs, n_perm=N_PERM, seed=42) for c, cs in (("10bps", 0.0005), ("16bps", 0.0008))}
    finally:
        con_ro.close()

    logged_ids = list(existing_ids)
    if not args.no_log_trials:
        for v in long_vars:
            if (exp := f"E_S12B_3M_{v}") not in existing_exp:
                m = long_res[v]["OOS_REF"]
                logged_ids.append(log_trial("S12-B", exp, "DIRECTIONAL_1H", "BTC_ETH_SOL", "1h", {"variant": v, "cost_side": 0.0008}, "2025-11-20..2026-12-15", True, int(m["trades_count"]), float(m["net_pnl_usd"]), float(m["net_pnl_pct"]), float(m["sharpe_net"]), float(m["max_dd_pct"]), float(m["win_rate_pct"]), "S12B_DIAG", f"PF={m['profit_factor']};skew={m['trade_skew']};DSR={m['dsr']}"))
        for v in ALL_VARIANTS:
            if (exp := f"E_S12B_M60_{v}_16BPS") not in existing_exp:
                m = micro_3["16bps"][v]; pm = m["side_stratified_permutation"]
                logged_ids.append(log_trial("S12-B", exp, "DIRECTIONAL_1H", "BTC_ETH_SOL", "1h", {"variant": v, "cost_side": 0.0008, "win": "MICRO_60D"}, "2026-10-15..2026-12-15", True, int(m["trades_count"]), float(m["net_pnl_usd"]), float(m["net_pnl_pct"]), float(m["sharpe_net"]), float(m["max_dd_pct"]), float(m["win_rate_pct"]), "S12B_MICRO", f"PF={m['profit_factor']};alphaR={pm['alpha_over_side_null_r']};p_perm={pm['p_perm_side_stratified']}"))

    v3_16, fg16 = micro_3["16bps"]["V3_CORE2_WITH_TAPE"], fg_replay["16bps"]
    v3_pm = v3_16["side_stratified_permutation"]
    verdict = {
        "core2_beats_v0_on_oos_ref_16bps": bool(long_res["V2_CORE2_NO_TAPE"]["OOS_REF"]["profit_factor"] > long_res["V0_PROD_6AG_NO_TAPE"]["OOS_REF"]["profit_factor"]),
        "v3_core2_tape_long_horizon_positive_years": sum(1 for w in ("WF_2024", "WF_2025", "WF_2026") if long_res["V3_CORE2_WITH_TAPE"][w]["profit_factor"] >= 1.0),
        "v3_micro60d_16bps_pf": v3_16["profit_factor"], "v3_micro60d_16bps_p_perm_side_stratified": v3_pm["p_perm_side_stratified"], "v3_micro60d_16bps_alpha_over_side_null_r": v3_pm["alpha_over_side_null_r"],
        "flow_gate_log_16bps_p_perm_side_stratified": fg16["permutation_test"]["side_stratified"]["p_perm"],
        "timing_signal_confirmed_micro60d": bool(v3_16["profit_factor"] >= 1.15 and v3_pm["p_perm_side_stratified"] < 0.05),
        "ready_for_live_promotion": False,
        "note": "MICRO_60D spans ~60d of mostly bear trend (-40% to -45%); full promotion requires >= 90-120d mixed regimes even if p_perm < 0.05.",
    }
    sha_after = _snapshot_protected()
    if sha_before != sha_after:
        raise RuntimeError("Protected .env or models/*.joblib SHA-256 changed!")
    report = sanitize_json({
        "metadata": {
            "wave": "S12-B", "stage": "Forensic Ablation Core-2 (Tech+OrderFlow) + L2 TapeReading & Side-Stratified Permutation",
            "generated_utc": datetime.now(timezone.utc).isoformat(), "runtime_s": round(time.time() - t0_wall, 2),
            "read_only_db": True, "live_models_unchanged_sha256": sha_before == sha_after, "sha256_snapshot": sha_after,
            "pilot_state_snapshot": {"pilot_start_utc": pilot_row[0] if pilot_row else None, "circuit_breaker_state": cb_row[0] if cb_row else None, "is_trading_allowed": int(cb_row[1]) if cb_row else None},
            "n_trials_total": n_trials_tot, "logged_trial_ids": logged_ids,
            "micro_60d_window": {"start_utc": _iso(MICRO_START_MS), "split_2048a51_utc": _iso(PRE_2048_SPLIT_MS), "end_3m_utc": _iso(common_end), "end_6m_utc": _iso(common_end_6)},
            "micro_6majors_coverage": book_cov,
        },
        "parity_check": parity_check, "long_horizon_3majors_16bps": long_res,
        "micro_60d_3majors": micro_3, "micro_60d_6majors": micro_6, "live_flow_gate_counterfactual": fg_replay, "verdict": verdict,
    })
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, allow_nan=False)
    os.replace(args.out + ".tmp", args.out)
    _log(f"Saved {args.out} in {report['metadata']['runtime_s']}s | parity={parity_check['passed']} | verdict={verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
