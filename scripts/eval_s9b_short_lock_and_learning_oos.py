#!/usr/bin/env python3
"""scripts/eval_s9b_short_lock_and_learning_oos.py - Wave S9-B STR-01 & LRN-01 Causal OOS Study."""
from __future__ import annotations

import argparse, dataclasses, hashlib, json, multiprocessing as mp, os, sqlite3, sys, tempfile, time, warnings
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

for _k, _v in (("OMP_NUM_THREADS", "2"), ("OPENBLAS_NUM_THREADS", "2"), ("MKL_NUM_THREADS", "2"), ("MALLOC_ARENA_MAX", "2")):
    os.environ.setdefault(_k, _v)

import numpy as np, pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

from agents.base_agent import AgentSignal  # noqa: E402
from agents.macro_agent import MacroAgent  # noqa: E402
from agents.onchain_agent import OnChainAgent  # noqa: E402
from agents.orderflow_agent import OrderFlowAgent  # noqa: E402
from agents.risk_sentinel_agent import RiskSentinelAgent  # noqa: E402
from agents.sentiment_agent import SentimentAgent  # noqa: E402
from agents.technical_agent import TechnicalAgent  # noqa: E402
from consensus_judge import ConsensusJudge  # noqa: E402
from learning_attribution import HierarchicalBetaShrinkage  # noqa: E402
from learning_tracker import LearningTracker  # noqa: E402
from scripts.eval_s8_wave1_oos import CONF_MIN, CORR_CAP, DIR_SYMS, SYM_ORDER, _build_sd_task, compute_btc_1h_regimes, load_binance_candles, load_joblib_ensemble, prior_sharpe_variance_floor, utc_ms  # noqa: E402
from scripts.majors_s6_sim import B1H, DAY, FastCachedEnricher, _pf_of, _PrecomputedEnsemble, directional_cooldown_fn, directional_outcome, load_funding_map, ro_connect, sanitize_json, simulate_portfolio_with_caps  # noqa: E402
from statistical_rigor import calculate_annualized_sharpe, deflated_sharpe_ratio, get_prior_trials_count, log_trial, probability_of_backtest_overfitting  # noqa: E402

CACHE_DB, MICRO_DB = os.path.join(ROOT, "datasets", "market_cache.db"), os.path.join(ROOT, "datasets", "microstructure.db")
OUT_JSON = os.path.join(ROOT, "datasets", "reports", "s9b_short_lock_learning_oos_20261214.json")
Y2024, Y2025, Y2026 = utc_ms(2024, 1, 1), utc_ms(2025, 1, 1), utc_ms(2026, 1, 1)
PILOT_START, S7_S8_START = utc_ms(2026, 11, 20), utc_ms(2026, 11, 30)
S8_START = int(datetime(2026, 12, 7, 1, 0, tzinfo=timezone.utc).timestamp() * 1000)
STR_VARS = ("B0_PROD", "S1_SIDEWAYS_CTX_NEUTRAL", "S2_SIDEWAYS_CTX_DAMPEN_015", "S3_MACRO_ABSTAIN_SIDEWAYS", "S4_NO_MACRO_GLOBAL", "S5_SKIP_SIDEWAYS_DIR")
LRN_VARS = ("L0_PROD", "L1_WIN120_TTL7D", "L2_PER_REGIME_30_BAYES", "L3A_HBS_097", "L3B_HBS_099")
BASE_W, PRIM_AGENTS = dict(LearningTracker.DEFAULT_BASE_WEIGHTS), frozenset({"TechnicalAgent", "OrderFlowAgent"})
REGIMES = ("BULL_TREND", "BEAR_TREND", "SIDEWAYS_RANGE", "HIGH_VOLATILITY_PANIC")
GW: Dict[str, Any] = {}


def log(msg: str) -> None: print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, np.ndarray): return sanitize_json(obj.tolist())
    if isinstance(obj, dict): return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [_clean_json(v) for v in obj]
    return sanitize_json(obj)


def _db_sha_head(path: str) -> Tuple[int, str]:
    st, h = os.stat(path), hashlib.sha256()
    with open(path, "rb") as fh: h.update(fh.read(65536))
    return int(st.st_size), h.hexdigest()


def _pool_init() -> None:
    GW["enr"] = FastCachedEnricher(GW["cache_db"], GW["micro_db"])
    GW["sent_a"], GW["ta"] = RiskSentinelAgent(), TechnicalAgent(model=GW["pe"], confidence_threshold=0.55)
    GW["of_a"], GW["se_a"], GW["ma_a"], GW["on_a"] = OrderFlowAgent(), SentimentAgent(), MacroAgent(), OnChainAgent()


def _extract_bar_signals(task: Tuple[str, int]) -> Tuple[str, int, str, bool, bool, bool, Optional[Tuple[AgentSignal, ...]]]:
    sym, i = task
    sd = GW["sd"][sym]; ts, reg = int(sd.ts[i]), str(GW["reg"][sym][i])
    ctx = GW["enr"].enrich(sym, {**sd.df.iloc[i].to_dict(), "symbol": sym, "regime": reg}, sd.df.iloc[max(0, i - 199) : i + 1], ts + B1H, timeframe="1h")
    s_p1 = GW["sent_a"].evaluate(ctx)
    if s_p1.is_veto: return sym, i, reg, True, True, True, None
    GW["pe"].set_active_symbol(sym)
    sigs = (s_p1, GW["ta"].evaluate(ctx), GW["of_a"].evaluate(ctx), GW["se_a"].evaluate(ctx), GW["ma_a"].evaluate(ctx), GW["on_a"].evaluate(ctx))
    return sym, i, reg, False, bool(GW["sent_a"].evaluate({**ctx, "intended_direction": "BUY"}).is_veto), bool(GW["sent_a"].evaluate({**ctx, "intended_direction": "SELL"}).is_veto), sigs


def _daily_rets(trades: Sequence[Dict[str, Any]], t0: int, t1: int) -> np.ndarray:
    d0, d1 = int(t0 // DAY), max(int(t0 // DAY), int(max(t1 - 1, t0) // DAY))
    eq, daily_eq = 10_000.0, {}
    for tr in sorted(trades, key=lambda x: (int(x.get("close_t", x["exit_ts"])), int(x["ts"]))):
        eq = max(0.0, eq + eq * 0.01 * float(tr["r"]))
        daily_eq[min(max(int(tr.get("close_t", tr["exit_ts"]) // DAY), d0), d1)] = eq
    eq_ser = pd.Series(daily_eq, dtype=float).reindex(np.arange(d0, d1 + 1, dtype=np.int64)).ffill().fillna(10_000.0).to_numpy(float)
    prev = np.insert(eq_ser[:-1], 0, 10_000.0)
    return (eq_ser - prev) / np.maximum(1.0, prev)


def _summarize_trades(trades: Sequence[Dict[str, Any]], t0: int, t1: int, vt: float, nt: int) -> Tuple[Dict[str, Any], np.ndarray]:
    ordered = sorted(trades, key=lambda x: (int(x.get("close_t", x["exit_ts"])), int(x["ts"])))
    n, d_rets = len(ordered), _daily_rets(ordered, t0, t1)
    if n == 0:
        return {"n_trades": 0, "n_long": 0, "n_short": 0, "short_share_pct": 0.0, "trade_skew": 0.0, "wr_pct": 0.0, "pf_stress": 0.0,
                "sum_r": 0.0, "avg_r": 0.0, "long_wr_pct": 0.0, "long_pf": 0.0, "long_sum_r": 0.0, "short_wr_pct": 0.0,
                "short_pf": 0.0, "short_sum_r": 0.0, "max_dd_pct": 0.0, "net_pnl_usd": 0.0, "sharpe_net": 0.0, "dsr": 0.0}, d_rets
    r_all = np.array([float(x["r"]) for x in ordered], dtype=float)
    rl, rs = np.array([float(x["r"]) for x in ordered if x["d"] > 0], dtype=float), np.array([float(x["r"]) for x in ordered if x["d"] < 0], dtype=float)
    nl, ns, eq, peak, mdd = len(rl), len(rs), 10_000.0, 10_000.0, 0.0
    for r_v in r_all:
        eq = max(0.0, eq + eq * 0.01 * float(r_v)); peak = max(peak, eq)
        if peak > 0.0: mdd = max(mdd, ((peak - eq) / peak) * 100.0)
    sh = float(calculate_annualized_sharpe(d_rets, 365.0))
    dsr = float(deflated_sharpe_ratio(sh, d_rets, max(1, nt), max(vt, 1e-4), 365.0)["dsr"])
    skew = (max(nl, ns) / min(nl, ns)) if min(nl, ns) > 0 else (999.0 if max(nl, ns) > 0 else 0.0)
    return {"n_trades": n, "n_long": nl, "n_short": ns, "short_share_pct": round(100.0 * ns / n, 2), "trade_skew": round(float(skew), 4),
            "wr_pct": round(100.0 * float((r_all > 0).mean()), 2), "pf_stress": round(float(_pf_of(r_all)), 4),
            "sum_r": round(float(r_all.sum()), 4), "avg_r": round(float(r_all.mean()), 4),
            "long_wr_pct": round(100.0 * float((rl > 0).mean()), 2) if nl else 0.0, "long_pf": round(float(_pf_of(rl)), 4) if nl else 0.0, "long_sum_r": round(float(rl.sum()), 4) if nl else 0.0,
            "short_wr_pct": round(100.0 * float((rs > 0).mean()), 2) if ns else 0.0, "short_pf": round(float(_pf_of(rs)), 4) if ns else 0.0, "short_sum_r": round(float(rs.sum()), 4) if ns else 0.0,
            "max_dd_pct": round(float(mdd), 2), "net_pnl_usd": round(eq - 10_000.0, 2), "sharpe_net": round(sh, 4), "dsr": round(dsr, 4)}, d_rets


def _per_symbol_attribution(trades: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for sym in DIR_SYMS:
        st = [x for x in trades if x["sym"] == sym]
        if not st:
            out[sym] = {"n_trades": 0, "pf_stress": 0.0, "sum_r": 0.0}; continue
        r_a = np.array([float(x["r"]) for x in st], dtype=float)
        rl, rs = np.array([float(x["r"]) for x in st if x["d"] > 0], dtype=float), np.array([float(x["r"]) for x in st if x["d"] < 0], dtype=float)
        reasons = Counter(str(x.get("reason", "NA")) for x in st)
        by_reg = {rg: {"n": int(len(rr)), "pf": round(float(_pf_of(rr)), 4), "sum_r": round(float(rr.sum()), 4), "wr_pct": round(100.0 * float((rr > 0).mean()), 2)}
                  for rg in REGIMES if len(rr := np.array([float(x["r"]) for x in st if x.get("reg") == rg], dtype=float))}
        out[sym] = {"n_trades": len(st), "wr_pct": round(100.0 * float((r_a > 0).mean()), 2), "pf_stress": round(float(_pf_of(r_a)), 4),
                    "sum_r": round(float(r_a.sum()), 4), "avg_r": round(float(r_a.mean()), 4),
                    "n_long": len(rl), "long_pf": round(float(_pf_of(rl)), 4) if len(rl) else 0.0, "long_sum_r": round(float(rl.sum()), 4) if len(rl) else 0.0,
                    "n_short": len(rs), "short_pf": round(float(_pf_of(rs)), 4) if len(rs) else 0.0, "short_sum_r": round(float(rs.sum()), 4) if len(rs) else 0.0,
                    "exit_reasons": dict(reasons), "by_regime": by_reg}
    return out


def _compute_ece(preds: List[Tuple[float, bool]]) -> float:
    tot = len(preds)
    if tot >= 20:
        bins: List[List[Tuple[float, bool]]] = [[] for _ in range(5)]
        for conf, ok in preds: bins[min(4, max(0, int((conf - 0.50) / 0.10)))].append((conf, ok))
        return round(sum((len(b) / tot) * abs((sum(1 for _, c in b if c) / len(b)) - (sum(c for c, _ in b) / len(b))) for b in bins if b), 4)
    return round(abs((sum(1 for _, c in preds if c) / tot) - (sum(c for c, _ in preds) / tot)), 4) if tot >= 5 else 0.0


def _solve_ridge_weights(closed_mem: List[Dict[str, Any]], now_ms: int, policy: str) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, Dict[str, float]]], Dict[str, int]]:
    if policy in ("L3A_HBS_097", "L3B_HBS_099"):
        lam, obs, emp = (0.97 if policy == "L3A_HBS_097" else 0.99), [], {}
        tail_mem = closed_mem[-1200:]
        for item in tail_mem:
            for ag, _vd, conf, is_ok in item["votes_parsed"]:
                obs.append({"regime": item["regime"], "strategy": item["strategy"], "agent": ag, "win": is_ok, "timestamp": item["entry_ts"], "weight": item["obs_w"]})
                if item["obs_w"] >= 0.99: emp.setdefault((item["regime"], ag), []).append((conf, is_ok))
        hbs, w_out, c_out, last_ts = HierarchicalBetaShrinkage(decay_lambda=lam).fit(obs), {}, {}, {}
        for r in REGIMES:
            r_items = [x["entry_ts"] for x in closed_mem if x["regime"] == r and x["obs_w"] >= 0.99]
            last_ts[r], w_out[r], c_out[r] = (max(r_items) if r_items else 0), {}, {}
            for ag, bw in BASE_W.items():
                w_out[r][ag] = 1.5 if ag == "RiskSentinelAgent" else round(hbs.calibrated_weight(r, "DIRECTIONAL", ag, bw), 4)
                pr = emp.get((r, ag), []); tot = len(pr)
                acc = (sum(1 for _, ok in pr if ok) / tot) if tot else float(hbs.posterior(r, "DIRECTIONAL", ag)["mean"])
                c_out[r][ag] = {"accuracy": acc, "total_samples": tot, "ece": _compute_ece(pr)}
        return w_out, c_out, last_ts

    ttl_ms, min_s = (72 if policy == "L0_PROD" else 168) * B1H, (5 if policy == "L2_PER_REGIME_30_BAYES" else 12)
    exec_desc = sorted([x for x in closed_mem if x["obs_w"] >= 0.99], key=lambda x: x["entry_ts"], reverse=True)
    if policy == "L2_PER_REGIME_30_BAYES":
        by_reg = {r: [x for x in exec_desc if x["regime"] == r][:30] for r in REGIMES}
    else:
        lim = 30 if policy == "L0_PROD" else 120
        by_reg = {r: [x for x in exec_desc[:lim] if x["regime"] == r] for r in REGIMES}

    w_out, c_out, last_ts = {}, {}, {}
    for r in REGIMES:
        r_rows = by_reg.get(r, [])
        last_ts[r] = int(r_rows[0]["entry_ts"]) if r_rows else 0
        if not r_rows or (now_ms - int(r_rows[0]["entry_ts"])) >= ttl_ms:
            active = []
        else:
            active, prev_t = [r_rows[0]], int(r_rows[0]["entry_ts"])
            for row in r_rows[1:]:
                ct = int(row["entry_ts"])
                if (prev_t - ct) >= ttl_ms: break
                active.append(row); prev_t = ct
        stats_r: Dict[str, List[Tuple[float, bool]]] = {}
        samples_r: List[Tuple[float, Dict[str, float]]] = []
        for row in active:
            vmap: Dict[str, float] = {}
            for ag, v_dir, conf, is_ok in row["votes_parsed"]:
                vmap[ag] = conf if v_dir == "BUY" else -conf; stats_r.setdefault(ag, []).append((conf, is_ok))
            if vmap: samples_r.append((row["y_target"], vmap))
        w_r, c_r = {**BASE_W, "RiskSentinelAgent": 1.5}, {}
        act_ags = [ag for ag in BASE_W if ag != "RiskSentinelAgent" and len(stats_r.get(ag, [])) >= min_s]
        if act_ags and samples_r:
            valid = [s for s in samples_r if any(ag in s[1] for ag in act_ags)]
            if valid:
                S = np.array([[s[1].get(ag, 0.0) for ag in act_ags] for s in valid], dtype=float)
                yv, wp = np.array([s[0] for s in valid], dtype=float), np.array([BASE_W[ag] for ag in act_ags], dtype=float)
                bnds = [(0.30 if ag in PRIM_AGENTS else 0.15, 2.50) for ag in act_ags]
                res = minimize(lambda w: float(np.mean((S @ w - yv) ** 2) + 0.5 * np.sum((w - wp) ** 2)), wp, bounds=bnds, method="L-BFGS-B")
                wo = res.x if res.success else wp
                wf = (wo * (float(np.sum(wp)) / max(float(np.sum(wo)), 1e-9))) if len(act_ags) > 1 else wo
                for idx_a, ag in enumerate(act_ags):
                    val = float(wf[idx_a])
                    if policy == "L2_PER_REGIME_30_BAYES":
                        alpha = len(stats_r[ag]) / (len(stats_r[ag]) + 12.0)
                        val = (1.0 - alpha) * BASE_W[ag] + alpha * val
                    w_r[ag] = round(min(2.50, max(0.30 if ag in PRIM_AGENTS else 0.15, val)), 4)
        for ag in BASE_W:
            pr = stats_r.get(ag, []); tot = len(pr)
            c_r[ag] = {"accuracy": (sum(1 for _, ok in pr if ok) / tot) if tot else 0.50, "total_samples": tot, "ece": _compute_ece(pr)}
        w_out[r], c_out[r] = w_r, c_r
    return w_out, c_out, last_ts


def _parse_votes(signals: Sequence[Any], y_target: float) -> List[Tuple[str, str, float, bool]]:
    out = []
    for s in signals:
        ag = s.agent_name if hasattr(s, "agent_name") else str(s.get("agent_name") or "")
        dr = (s.direction if hasattr(s, "direction") else str(s.get("direction") or "HOLD")).upper()
        if not ag or dr not in ("BUY", "SELL"): continue
        cf = float(s.confidence if hasattr(s, "confidence") else (s.get("confidence") or 0.5))
        out.append((ag, dr, cf, bool((cf if dr == "BUY" else -cf) * y_target > 0)))
    return out


def _replay_oos_causal_ledger(
    timeline_bars: List[Tuple[int, List[Tuple[str, int, str, bool, bool, Tuple[AgentSignal, ...]]]]],
    sd: Dict[str, Any], out_fn: Any, t0: int, t1: int, policy: str,
) -> List[Dict[str, Any]]:
    judge, ttl_ms, is_hbs = ConsensusJudge(min_consensus_threshold=0.30), (72 if policy == "L0_PROD" else 168) * B1H, policy in ("L3A_HBS_097", "L3B_HBS_099")
    closed_mem, pending_close, pending_cf, open_pos, executed = [], [], [], [], []
    cd_until, streak, dirty = {}, {}, False
    w_cache: Dict[str, Dict[str, float]] = {r: {**BASE_W, "RiskSentinelAgent": 1.5} for r in REGIMES}
    c_cache: Dict[str, Dict[str, Dict[str, float]]] = {r: {} for r in REGIMES}
    last_ts: Dict[str, int] = {r: 0 for r in REGIMES}

    for ts, sym_entries in timeline_bars:
        if ts < t0 or ts >= t1: continue
        open_pos = [p for p in open_pos if p["close_t"] > ts]
        still_p = []
        for ct, mem_item in pending_close:
            if ct <= ts:
                closed_mem.append(mem_item); dirty = True; st_sym = mem_item["sym"]
                streak[st_sym] = (streak.get(st_sym, 0) + 1) if mem_item["r"] < 0 else 0
                cd_until[st_sym] = ct + directional_cooldown_fn({}, {}, streak[st_sym])
            else: still_p.append((ct, mem_item))
        pending_close = still_p
        if is_hbs and pending_cf:
            still_cf, added_cf = [], False
            for ct, cf_item in pending_cf:
                if ct <= ts: closed_mem.append(cf_item); added_cf = True
                else: still_cf.append((ct, cf_item))
            pending_cf = still_cf
            if added_cf and (ts % DAY == 0): dirty = True
        if dirty:
            w_cache, c_cache, last_ts = _solve_ridge_weights(closed_mem, ts, policy); dirty = False

        for sym, i, reg, vb, vs, sigs in sorted(sym_entries, key=lambda x: SYM_ORDER.get(x[0], 99)):
            stale = (not is_hbs) and (last_ts.get(reg, 0) <= 0 or (ts - last_ts[reg]) >= ttl_ms)
            dec = judge.judge_deterministic(list(sigs), weights_override=({**BASE_W, "RiskSentinelAgent": 1.5} if stale else w_cache.get(reg)),
                                            regime=reg, agent_calibration=({} if stale else c_cache.get(reg)))
            if dec.direction not in ("BUY", "SELL"):
                if is_hbs and any(s.direction in ("BUY", "SELL") for s in sigs[1:3]) and i + 2 < sd[sym].n and sd[sym].c[i] > 0:
                    t_dir = sigs[1].direction if sigs[1].direction in ("BUY", "SELL") else sigs[2].direction
                    r2h = ((1.0 if t_dir == "BUY" else -1.0) * (sd[sym].c[i + 2] - sd[sym].c[i])) / max(1e-9, sd[sym].atr[i])
                    if abs(r2h) > 0.05:
                        yt = (1.0 if r2h > 0 else -1.0) if t_dir == "BUY" else (-1.0 if r2h > 0 else 1.0)
                        pending_cf.append((ts + 3 * B1H, {"entry_ts": ts, "regime": reg, "strategy": "DIRECTIONAL", "y_target": yt, "obs_w": 0.5, "votes_parsed": _parse_votes(sigs, yt)}))
                continue
            if (dec.direction == "BUY" and vb) or (dec.direction == "SELL" and vs) or dec.confidence < CONF_MIN: continue
            d_int, open_t = (1 if dec.direction == "BUY" else -1), ts + B1H
            if open_t < cd_until.get(sym, 0) or any(p["sym"] == sym for p in open_pos) or sum(1 for p in open_pos if p["d"] == d_int) >= CORR_CAP: continue
            out = out_fn({"sym": sym, "i": i, "d": d_int})
            if out is None: continue
            tr_rec = {"sym": sym, "i": i, "ts": ts, "open_t": open_t, "close_t": int(out["close_t"]), "exit_ts": int(out["exit_ts"]), "d": d_int, "r": float(out["r"]), "reason": out["reason"], "reg": reg}
            open_pos.append(tr_rec); executed.append(tr_rec)
            is_win = float(out["r"]) > 0.0
            yt = 1.0 if ((is_win and d_int > 0) or (not is_win and d_int < 0)) else -1.0
            pending_close.append((int(out["close_t"]), {"sym": sym, "entry_ts": ts, "regime": reg, "strategy": "DIRECTIONAL", "r": float(out["r"]), "y_target": yt, "obs_w": 1.0, "votes_parsed": _parse_votes(sigs, yt)}))
    return executed


def _replay_live_db_temp_copy(cache_db: str) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="s9b_lrn_live_") as tmp_dir:
        tmp_db = os.path.join(tmp_dir, "live_learning_copy.db")
        src, dst = ro_connect(cache_db), sqlite3.connect(tmp_db, timeout=10.0)
        try:
            for tbl in ("simulation_settings", "agent_learning_memory", "counterfactual_ledger", "paper_positions", "paper_trades"):
                ddl = src.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (tbl,)).fetchone()
                if ddl and ddl[0]:
                    dst.execute(ddl[0]); rows = src.execute(f"SELECT * FROM {tbl}").fetchall()
                    if rows: dst.executemany(f"INSERT INTO {tbl} VALUES ({','.join(['?'] * len(rows[0]))})", rows)
            dst.commit()
        finally:
            src.close()
        dst.row_factory = sqlite3.Row
        p_row = dst.execute("SELECT value FROM simulation_settings WHERE key='pilot_start_utc'").fetchone()
        pilot_str = str(p_row["value"]) if p_row else "2026-11-20 13:15:34"
        pilot_ms = int(pd.Timestamp(pilot_str, tz="UTC").timestamp() * 1000)
        alm_rows = [dict(r) for r in dst.execute(
            "SELECT m.*, COALESCE(pt.max_close_ts, m.timestamp + 3600000) AS close_ts, COALESCE(p.strategy_type, 'DIRECTIONAL') AS strat "
            "FROM agent_learning_memory m LEFT JOIN paper_positions p ON p.position_id = m.position_id "
            "LEFT JOIN (SELECT position_id, MAX(timestamp) AS max_close_ts FROM paper_trades GROUP BY position_id) pt ON pt.position_id = m.position_id "
            "WHERE m.outcome IN ('WIN', 'LOSS') AND m.timestamp >= ? ORDER BY m.timestamp ASC", (pilot_ms,)).fetchall()]
        cf_rows = [dict(r) for r in dst.execute(
            "SELECT ts_ms, strategy, side, regime, agent_votes_json, r_1h, r_2h FROM counterfactual_ledger "
            "WHERE status IN ('SCORED', 'PARTIAL') AND COALESCE(r_2h, r_1h) IS NOT NULL AND ts_ms >= ? ORDER BY ts_ms ASC", (pilot_ms,)).fetchall()]
        dst.close()

        judge = ConsensusJudge(min_consensus_threshold=0.30)
        results: Dict[str, Any] = {"pilot_start_utc": pilot_str, "pilot_epoch_ms": pilot_ms, "post_pilot_closed_trades": len(alm_rows), "post_pilot_scored_cfs": len(cf_rows), "policies": {}}
        for pol in LRN_VARS:
            is_hbs, ttl_ms = pol in ("L3A_HBS_097", "L3B_HBS_099"), (72 if pol == "L0_PROD" else 168) * B1H
            accepted_pnl, blocked_losses, blocked_wins, non_factory_evals = [], 0, 0, 0
            for idx_r, row in enumerate(alm_rows):
                now_ms, reg, mem_now = int(row["timestamp"]), str(row["regime"] or "SIDEWAYS_RANGE"), []
                for prev in alm_rows[:idx_r]:
                    if int(prev["close_ts"]) <= now_ms:
                        c_dir = str(prev["consensus_direction"]).upper()
                        yt = 1.0 if ((prev["outcome"] == "WIN" and c_dir == "BUY") or (prev["outcome"] == "LOSS" and c_dir == "SELL")) else -1.0
                        mem_now.append({"entry_ts": int(prev["timestamp"]), "regime": str(prev["regime"] or "SIDEWAYS_RANGE"), "strategy": str(prev["strat"] or "DIRECTIONAL"), "y_target": yt, "obs_w": 1.0, "votes_parsed": _parse_votes(json.loads(prev["agent_signals_json"] or "[]"), yt)})
                if is_hbs:
                    for cf in cf_rows:
                        if int(cf["ts_ms"]) + (7_200_000 if cf["r_2h"] is not None else 3_600_000) <= now_ms:
                            rr = float(cf["r_2h"] if cf["r_2h"] is not None else cf["r_1h"])
                            if abs(rr) < 1e-9: continue
                            cs = str(cf["side"] or "BUY").upper()
                            yt = (1.0 if rr > 0 else -1.0) if cs == "BUY" else (-1.0 if rr > 0 else 1.0)
                            mem_now.append({"entry_ts": int(cf["ts_ms"]), "regime": str(cf["regime"] or "SIDEWAYS_RANGE"), "strategy": str(cf["strategy"] or "DIRECTIONAL"), "y_target": yt, "obs_w": 0.5, "votes_parsed": _parse_votes(json.loads(cf["agent_votes_json"] or "[]"), yt)})
                w_map, c_map, l_ts = _solve_ridge_weights(mem_now, now_ms, pol)
                stale = (not is_hbs) and (l_ts.get(reg, 0) <= 0 or (now_ms - l_ts[reg]) >= ttl_ms)
                w_ov = {**BASE_W, "RiskSentinelAgent": 1.5} if stale else w_map.get(reg, {**BASE_W, "RiskSentinelAgent": 1.5})
                c_ov = {} if stale else c_map.get(reg, {})
                if any(abs(w_ov.get(k, bw) - bw) > 1e-4 for k, bw in BASE_W.items() if k != "RiskSentinelAgent"): non_factory_evals += 1
                raw_sigs = [AgentSignal(agent_name=str(s.get("agent_name", "")), direction=str(s.get("direction", "HOLD")), confidence=float(s.get("confidence", 0.5)), rationale="", weight=float(s.get("weight", 1.0)), is_veto=bool(s.get("is_veto", False)), metrics=dict(s.get("metrics") or {})) for s in json.loads(row["agent_signals_json"] or "[]")]
                dec = judge.judge_deterministic(raw_sigs, weights_override=w_ov, regime=reg, agent_calibration=c_ov)
                pnl = float(row["realized_pnl"] or 0.0)
                if dec.direction == str(row["consensus_direction"]).upper() and dec.confidence >= CONF_MIN: accepted_pnl.append(pnl)
                elif pnl < 0: blocked_losses += 1
                else: blocked_wins += 1
            arr = np.array(accepted_pnl, dtype=float)
            gp, gl = (float(arr[arr > 0].sum()) if len(arr) else 0.0), (float(-arr[arr < 0].sum()) if len(arr) else 0.0)
            results["policies"][pol] = {"accepted_trades": len(accepted_pnl), "blocked_losses": blocked_losses, "blocked_wins": blocked_wins, "non_factory_weight_decisions": non_factory_evals, "net_pnl_usd": round(float(arr.sum()) if len(arr) else 0.0, 2), "pf": round((gp / gl) if gl > 0 else (99.0 if gp > 0 else 0.0), 4), "wr_pct": round(100.0 * float((arr > 0).mean()), 2) if len(arr) else 0.0}
        return results


def main() -> int:
    try: os.nice(10)
    except OSError as exc: log(f"os.nice unavailable: {exc}")
    ap = argparse.ArgumentParser(description="S9-B STR-01 Short-Lock & LRN-01 LearningTracker Causal OOS Study")
    ap.add_argument("--out", default=OUT_JSON); ap.add_argument("--no-log-trials", action="store_true")
    args, t_start = ap.parse_args(), time.time()
    db_before = (_db_sha_head(CACHE_DB), _db_sha_head(MICRO_DB))

    con = ro_connect(CACHE_DB)
    try:
        funding_map, raw1h = load_funding_map(con, DIR_SYMS), {s: load_binance_candles(con, s, "1h") for s in DIR_SYMS}
    finally:
        con.close()

    with mp.get_context("fork").Pool(3) as pool: sd = dict(pool.map(_build_sd_task, list(raw1h.items())))
    common_end = min(int(sd[s].ts[-1]) for s in DIR_SYMS) + B1H
    btc_cts, btc_reg = compute_btc_1h_regimes(raw1h["BTCUSDT"])
    reg_map = {s: np.where((ib := np.searchsorted(btc_cts, sd[s].ts + B1H, side="right") - 1) >= 0, btc_reg[np.maximum(ib, 0)], "SIDEWAYS_RANGE") for s in DIR_SYMS}
    pe = _PrecomputedEnsemble.from_ensemble(load_joblib_ensemble(["models/lgbm_model_v1.joblib", "models/rf_model_v1.joblib"]), {s: sd[s].df for s in DIR_SYMS})
    GW.update(sd=sd, reg=reg_map, cache_db=CACHE_DB, micro_db=MICRO_DB, pe=pe)

    bar_tasks = [(s, int(i)) for s in DIR_SYMS for i in np.nonzero((sd[s].ts >= Y2024) & (sd[s].ts < common_end) & np.isfinite(sd[s].atr) & (sd[s].atr > 0.0))[0]]
    log(f"Extracting 6-agent bar signals once across {len(bar_tasks)} bars (2024..2026)...")
    by_ts: Dict[int, List[Tuple[str, int, str, bool, bool, Tuple[AgentSignal, ...]]]] = {}
    str_cands: Dict[str, List[Dict[str, Any]]] = {v: [] for v in STR_VARS}
    j35, j15 = ConsensusJudge(min_consensus_threshold=0.30, max_contextual_weight_ratio=0.35), ConsensusJudge(min_consensus_threshold=0.30, max_contextual_weight_ratio=0.15)

    with mp.get_context("fork").Pool(6, initializer=_pool_init) as pool:
        for done_b, (sym, i, reg, veto1, vb, vs, sigs) in enumerate(pool.imap_unordered(_extract_bar_signals, bar_tasks, chunksize=128), 1):
            if veto1 or sigs is None: continue
            ts = int(sd[sym].ts[i])
            by_ts.setdefault(ts, []).append((sym, i, reg, vb, vs, sigs))
            s_p1, s_te, s_of, s_se, s_ma, s_on = sigs
            ma_abs, is_sw = dataclasses.replace(s_ma, direction="ABSTAIN"), reg == "SIDEWAYS_RANGE"
            v_decs = {
                "B0_PROD": j35.judge_deterministic([s_p1, s_te, s_of, s_se, s_ma, s_on], regime=reg),
                "S1_SIDEWAYS_CTX_NEUTRAL": j35.judge_deterministic([s_p1, s_te, s_of, dataclasses.replace(s_se, direction="ABSTAIN") if is_sw else s_se, ma_abs if is_sw else s_ma, dataclasses.replace(s_on, direction="ABSTAIN") if is_sw else s_on], regime=reg),
                "S2_SIDEWAYS_CTX_DAMPEN_015": (j15 if is_sw else j35).judge_deterministic([s_p1, s_te, s_of, s_se, s_ma, s_on], regime=reg),
                "S3_MACRO_ABSTAIN_SIDEWAYS": j35.judge_deterministic([s_p1, s_te, s_of, s_se, ma_abs if is_sw else s_ma, s_on], regime=reg),
                "S4_NO_MACRO_GLOBAL": j35.judge_deterministic([s_p1, s_te, s_of, s_se, ma_abs, s_on], regime=reg),
            }
            for vk, dec in v_decs.items():
                if dec.direction == "BUY" and not vb and dec.confidence >= CONF_MIN: str_cands[vk].append({"sym": sym, "i": i, "ts": ts, "open_t": ts + B1H, "d": 1, "reg": reg})
                elif dec.direction == "SELL" and not vs and dec.confidence >= CONF_MIN: str_cands[vk].append({"sym": sym, "i": i, "ts": ts, "open_t": ts + B1H, "d": -1, "reg": reg})
            if not is_sw and str_cands["B0_PROD"] and str_cands["B0_PROD"][-1]["ts"] == ts and str_cands["B0_PROD"][-1]["sym"] == sym:
                str_cands["S5_SKIP_SIDEWAYS_DIR"].append(dict(str_cands["B0_PROD"][-1]))
            if done_b % 25000 == 0: log(f"  extracted {done_b}/{len(bar_tasks)} ({time.time() - t_start:.1f}s)")

    dc: Dict[Tuple[str, int, int], Any] = {}
    out_fn = lambda c: dc.setdefault((c["sym"], c["i"], c["d"]), directional_outcome(sd[c["sym"]], c["i"], c["d"], funding_map.get(c["sym"])))  # noqa: E731
    prior_n, (floor_var, s6_var) = max(206, int(get_prior_trials_count())), prior_sharpe_variance_floor()
    nt_str = prior_n + len(STR_VARS)
    windows = {"WF_2024": (Y2024, Y2025), "WF_2025": (Y2025, Y2026), "WF_2026": (Y2026, common_end), "OOS_2025_2026": (Y2025, common_end),
               "Pilot_Recent": (PILOT_START, common_end), "S7_S8_Tail": (S7_S8_START, common_end), "S8_Only": (S8_START, common_end)}

    log("Part A (STR-01): Simulating portfolio & per-symbol/side attribution...")
    str_oos_dr: Dict[str, np.ndarray] = {}
    for vk in STR_VARS:
        sub = [c for c in str_cands[vk] if Y2025 <= c["ts"] < common_end]
        sim = simulate_portfolio_with_caps(sub, out_fn, corr_cap=CORR_CAP, cooldown_fn=directional_cooldown_fn, sym_order=SYM_ORDER, one_entry_per_bar=False, t0=Y2025, t1=common_end, bootstrap_iters=0)
        _, str_oos_dr[vk] = _summarize_trades(sim["trades"], Y2025, common_end, floor_var, nt_str)
    vt_str = max(float(np.var([float(calculate_annualized_sharpe(dr, 365.0)) for dr in str_oos_dr.values()], ddof=1)), floor_var)
    pbo_str_fam = float(probability_of_backtest_overfitting(np.column_stack([str_oos_dr[v] for v in STR_VARS]), n_splits=10, periods_per_year=365.0)["pbo"])

    part_a_variants: Dict[str, Any] = {}
    for vk in STR_VARS:
        w_rep: Dict[str, Any] = {}
        for wn, (w0, w1) in windows.items():
            sub = [c for c in str_cands[vk] if w0 <= c["ts"] < w1]
            sim = simulate_portfolio_with_caps(sub, out_fn, corr_cap=CORR_CAP, cooldown_fn=directional_cooldown_fn, sym_order=SYM_ORDER, one_entry_per_bar=False, t0=w0, t1=w1, bootstrap_iters=0)
            reg_lookup = {(c["sym"], c["ts"]): c["reg"] for c in sub}
            for tr in sim["trades"]: tr["reg"] = reg_lookup.get((tr["sym"], tr["ts"]), "SIDEWAYS_RANGE")
            m_w, _ = _summarize_trades(sim["trades"], w0, w1, vt_str, nt_str)
            if wn in ("OOS_2025_2026", "Pilot_Recent", "S7_S8_Tail"): m_w["per_symbol"] = _per_symbol_attribution(sim["trades"])
            w_rep[wn] = m_w
        pbo_pair = 0.0 if vk == "B0_PROD" else float(probability_of_backtest_overfitting(np.column_stack([str_oos_dr["B0_PROD"], str_oos_dr[vk]]), n_splits=10, periods_per_year=365.0)["pbo"])
        w_rep["pbo_vs_b0"], w_rep["pbo_family"] = round(pbo_pair, 4), round(pbo_str_fam, 4)
        part_a_variants[vk] = w_rep

    b0, str_gates = part_a_variants["B0_PROD"], {}
    for vk in STR_VARS[1:]:
        v = part_a_variants[vk]
        wf_pos = sum(1 for fn in ("WF_2024", "WF_2025", "WF_2026") if v[fn]["pf_stress"] > b0[fn]["pf_stress"])
        s78_v, s78_b = v["S7_S8_Tail"], b0["S7_S8_Tail"]
        red_short = (s78_v["short_share_pct"] < s78_b["short_share_pct"]) or (s78_v["n_short"] < s78_b["n_short"] and s78_v["sum_r"] > s78_b["sum_r"])
        no_long_blowup = (v["OOS_2025_2026"]["long_sum_r"] >= b0["OOS_2025_2026"]["long_sum_r"] - 5.0) and (s78_v["long_sum_r"] >= s78_b["long_sum_r"] - 2.0)
        ch = {"oos_pf_ge_b0_plus_005": bool(v["OOS_2025_2026"]["pf_stress"] >= b0["OOS_2025_2026"]["pf_stress"] + 0.05), "wf_pos_delta_ge_2of3": bool(wf_pos >= 2),
              "max_dd_not_worse_by_2pp": bool(v["OOS_2025_2026"]["max_dd_pct"] <= b0["OOS_2025_2026"]["max_dd_pct"] + 2.0),
              "reduces_s7_s8_short_skew_no_long_blowup": bool(red_short and no_long_blowup), "pbo_lt_050": bool(v["pbo_vs_b0"] < 0.50)}
        str_gates[vk] = {"verdict": "GO" if all(ch.values()) else "NO-GO", "checks": ch, "failed_checks": [k for k, ok in ch.items() if not ok], "wf_positive_years": wf_pos}

    eth_oos, btc_oos, sol_oos = (b0["OOS_2025_2026"]["per_symbol"][s] for s in ("ETHUSDT", "BTCUSDT", "SOLUSDT"))
    eth_diagnosis = {
        "eth_oos_2025_2026": eth_oos, "btc_oos_2025_2026": btc_oos, "sol_oos_2025_2026": sol_oos,
        "eth_pilot_recent": b0["Pilot_Recent"]["per_symbol"]["ETHUSDT"], "eth_s7_s8_tail": b0["S7_S8_Tail"]["per_symbol"]["ETHUSDT"],
        "finding": (f"ETHUSDT OOS PF={eth_oos['pf_stress']} (sumR={eth_oos['sum_r']}, LONG PF={eth_oos['long_pf']}/{eth_oos['long_sum_r']}R, "
                    f"SHORT PF={eth_oos['short_pf']}/{eth_oos['short_sum_r']}R) vs BTC PF={btc_oos['pf_stress']} ({btc_oos['sum_r']}R) and SOL PF={sol_oos['pf_stress']} ({sol_oos['sum_r']}R)."),
    }

    log("Part B (LRN-01): Running strict causal chronological replay on OOS 2025-2026 ledger & temp copy of live DB...")
    timeline = sorted(by_ts.items(), key=lambda kv: kv[0])
    lrn_trs = {pol: _replay_oos_causal_ledger(timeline, sd, out_fn, Y2025, common_end, pol) for pol in LRN_VARS}
    nt_lrn = prior_n + len(STR_VARS) + len(LRN_VARS)
    lrn_drs = {pol: _daily_rets(trs, Y2025, common_end) for pol, trs in lrn_trs.items()}
    vt_lrn = max(float(np.var([float(calculate_annualized_sharpe(dr, 365.0)) for dr in lrn_drs.values()], ddof=1)), floor_var)
    pbo_lrn_fam = float(probability_of_backtest_overfitting(np.column_stack([lrn_drs[p] for p in LRN_VARS]), n_splits=10, periods_per_year=365.0)["pbo"])
    lrn_oos_rep: Dict[str, Any] = {}
    for pol in LRN_VARS:
        m_all, _ = _summarize_trades(lrn_trs[pol], Y2025, common_end, vt_lrn, nt_lrn)
        m_pil, _ = _summarize_trades([x for x in lrn_trs[pol] if x["ts"] >= PILOT_START], PILOT_START, common_end, vt_lrn, nt_lrn)
        m_s78, _ = _summarize_trades([x for x in lrn_trs[pol] if x["ts"] >= S7_S8_START], S7_S8_START, common_end, vt_lrn, nt_lrn)
        pbo_p = 0.0 if pol == "L0_PROD" else float(probability_of_backtest_overfitting(np.column_stack([lrn_drs["L0_PROD"], lrn_drs[pol]]), n_splits=10, periods_per_year=365.0)["pbo"])
        lrn_oos_rep[pol] = {"OOS_2025_2026": m_all, "Pilot_Recent": m_pil, "S7_S8_Tail": m_s78, "pbo_vs_l0": round(pbo_p, 4), "pbo_family": round(pbo_lrn_fam, 4)}

    live_replay = _replay_live_db_temp_copy(CACHE_DB)
    l0_oos, l0_live, lrn_gates = lrn_oos_rep["L0_PROD"]["OOS_2025_2026"], live_replay["policies"]["L0_PROD"], {}
    for pol in LRN_VARS[1:]:
        vo, vl = lrn_oos_rep[pol]["OOS_2025_2026"], live_replay["policies"][pol]
        ch = {"causal_oos_pf_ge_l0_plus_003": bool(vo["pf_stress"] >= l0_oos["pf_stress"] + 0.03), "causal_oos_sharpe_ge_l0_plus_010": bool(vo["sharpe_net"] >= l0_oos["sharpe_net"] + 0.10),
              "zero_degradation_post_pilot_real_trades": bool(vl["net_pnl_usd"] >= l0_live["net_pnl_usd"] - 1e-6 and vl["pf"] >= l0_live["pf"] - 1e-4)}
        lrn_gates[pol] = {"verdict": "GO" if all(ch.values()) else "NO-GO", "checks": ch, "failed_checks": [k for k, ok in ch.items() if not ok]}

    logged_ids: List[str] = []
    if not args.no_log_trials:
        for vk in STR_VARS:
            mo = part_a_variants[vk]["OOS_2025_2026"]; lbl = "BASELINE" if vk == "B0_PROD" else str_gates[vk]["verdict"]
            logged_ids.append(log_trial("S9B", f"E_S9B_STR01_{vk}", "DIRECTIONAL_1H", "BTC_ETH_SOL", "1h", {"variant": vk}, "2025-01-01..2026-12-14", True, mo["n_trades"], mo["net_pnl_usd"], mo["net_pnl_usd"] / 100.0, mo["sharpe_net"], mo["max_dd_pct"], mo["wr_pct"], f"S9B_STR01_{lbl}", f"PF={mo['pf_stress']} sumR={mo['sum_r']}"))
        for pol in LRN_VARS:
            mo = lrn_oos_rep[pol]["OOS_2025_2026"]; lbl = "BASELINE" if pol == "L0_PROD" else lrn_gates[pol]["verdict"]
            logged_ids.append(log_trial("S9B", f"E_S9B_LRN01_{pol}", "DIRECTIONAL_1H_LRN", "BTC_ETH_SOL", "1h", {"policy": pol}, "2025-01-01..2026-12-14", True, mo["n_trades"], mo["net_pnl_usd"], mo["net_pnl_usd"] / 100.0, mo["sharpe_net"], mo["max_dd_pct"], mo["wr_pct"], f"S9B_LRN01_{lbl}", f"PF={mo['pf_stress']} sumR={mo['sum_r']}"))

    db_after = (_db_sha_head(CACHE_DB), _db_sha_head(MICRO_DB))
    str_go, lrn_go = [k for k, g in str_gates.items() if g["verdict"] == "GO"], [k for k, g in lrn_gates.items() if g["verdict"] == "GO"]
    report = _clean_json({
        "metadata": {"generated_utc": datetime.now(timezone.utc).isoformat(), "runtime_s": round(time.time() - t_start, 2), "read_only_db": True, "db_header_unchanged": db_before == db_after, "prior_trials_n": prior_n, "prior_s6_s7_sharpe_var": round(s6_var, 4), "logged_trial_ids": logged_ids},
        "part_a_str01_short_lock": {"family_pbo": round(pbo_str_fam, 4), "variants": part_a_variants, "ethusdt_bleed_diagnosis": eth_diagnosis, "gates": str_gates, "verdict": "GO" if str_go else "NO-GO", "passing_variants": str_go},
        "part_b_lrn01_learning_tracker": {"family_pbo": round(pbo_lrn_fam, 4), "oos_causal_ledger_2025_2026": lrn_oos_rep, "live_db_temp_copy_post_pilot_replay": live_replay, "gates": lrn_gates, "verdict": "GO" if lrn_go else "NO-GO", "passing_policies": lrn_go},
        "summary_verdicts": {"STR_01": "GO" if str_go else "NO-GO", "STR_01_passing": str_go, "LRN_01": "GO" if lrn_go else "NO-GO", "LRN_01_passing": lrn_go},
    })
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".tmp", "w", encoding="utf-8") as fh: json.dump(report, fh, indent=2, allow_nan=False)
    os.replace(args.out + ".tmp", args.out)
    log(f"Saved {args.out} in {report['metadata']['runtime_s']}s | verdicts={report['summary_verdicts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
