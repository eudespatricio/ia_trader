#!/usr/bin/env python3
"""scripts/eval_s8_wave3_risk_scalp_oos.py - S8-3 Stage 1 read-only audit: Track B (RiskSentinel proximity veto), C1 (SCALP S0/S1 aligned windows), C2 (CAL-01 dampening).

Zero tracked-code edits: every variant is an in-memory subclass/post-hoc filter. Phase-2 veto is disabled once in the core (NoPhase2Sentinel); RS0..RS3 are then
exact post-hoc filters on the recorded (dist, volume_zscore_20, natr_14) of each candidate (phase 2 never alters the committee direction/confidence upstream of it)."""
from __future__ import annotations

import argparse, json, multiprocessing as mp, os, shutil, sqlite3, sys, tempfile, time, warnings
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Sequence, Tuple

for _k, _v in (("OMP_NUM_THREADS", "2"), ("OPENBLAS_NUM_THREADS", "2"), ("MKL_NUM_THREADS", "2"), ("MALLOC_ARENA_MAX", "2")):
    os.environ.setdefault(_k, _v)
import numpy as np, pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")
from agents.base_agent import AgentSignal  # noqa: E402
from agents.risk_sentinel_agent import RiskSentinelAgent  # noqa: E402
from consensus_judge import ConsensusJudge  # noqa: E402
from learning_tracker import LearningTracker  # noqa: E402
import scripts.eval_s8_wave2_ml_oos as w2  # noqa: E402
from scripts.eval_s8_wave1_oos import (CACHE_DB, CONF_MIN, DIR_SYMS, IS_START_1H, MICRO_DB, OOS_START_1H, PILOT_START, SCALP_SYMS, _build_sd_task, _Override15mModel,  # noqa: E402
                                       align_h1_context, compute_btc_1h_regimes, load_binance_candles, prior_sharpe_variance_floor, summarize_variant, utc_ms)
from scripts.majors_s6_sim import B15, B1H, DAY, FastCachedEnricher, _PrecomputedEnsemble, directional_cooldown_fn, directional_outcome, load_funding_map, ro_connect, scalp_cooldown_fn, scalp_outcome  # noqa: E402
from statistical_rigor import get_prior_trials_count  # noqa: E402

OUT_JSON = os.path.join(ROOT, "datasets", "reports", "s8_wave3_risk_scalp_oos_20261210.json")
WORKERS, NAN = 4, float("nan")
OOD_SYMS, POST_DEC02 = ("DOGEUSDT", "LINKUSDT", "NEARUSDT"), utc_ms(2026, 12, 3)
GW: Dict[str, Any] = {}
log = lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)  # noqa: E731
_fl = lambda v: (float(v) if v is not None and np.isfinite(float(v)) else NAN)  # noqa: E731
# RS variants: f(strategy, dist_pct, volume_zscore_20, natr_14_pct) -> True if the phase-2 structural veto fires. NaN dist => never fires (== live guards).
VETO: Dict[str, Callable[..., bool]] = {
    "RS0_CURRENT": lambda s, d, vz, n: 0.0 < d < 0.15,
    "RS1_NO_PROXIMITY_VETO": lambda s, d, vz, n: False,
    "RS2_SCALP_BREAKOUT_EXEMPT": lambda s, d, vz, n: (0.0 < d < 0.15) and (s == "DIRECTIONAL" and not vz >= 1.0),
    "RS3_ATR_SCALED_010": lambda s, d, vz, n: 0.0 < d < (min(0.15, 0.10 * n) if np.isfinite(n) else 0.15),
}


class NoPhase2Sentinel(RiskSentinelAgent):
    """In-memory RS1: phase-1 vetoes (ATR/volume/spread/macro/NATR/funding) intact; structural S/R proximity veto (phase 2) disabled."""
    def evaluate(self, context: Dict[str, Any]) -> AgentSignal:
        if context.get("intended_direction") is not None: context = {k: v for k, v in context.items() if k != "intended_direction"}
        return super().evaluate(context)


def make_core(model: Any) -> Any:
    core = w2.make_d0_core(model); core.risk_sentinel = NoPhase2Sentinel(); return core


def prox_info(ctx: Dict[str, Any], dr: str, c: float, atr: float) -> Tuple[float, float, float]:
    """(dist%, volume_zscore_20, natr_14%) for direction dr applying the exact live phase-2 guards (valid BSL/SSL level, no sweep)."""
    if dr not in ("BUY", "SELL"): return (NAN, NAN, NAN)
    buy = dr == "BUY"; d, lvl = ctx.get("dist_resistance_pct" if buy else "dist_support_pct"), ctx.get("nearest_bsl" if buy else "nearest_ssl")
    ok = d is not None and (lvl is None or float(lvl or 0.0) > 0.0) and not bool(ctx.get("liquidity_sweep_bull" if buy else "liquidity_sweep_bear", 0))
    nt = ctx.get("natr_14")
    return (_fl(d) if ok else NAN, _fl(ctx.get("volume_zscore_20")), _fl(nt) if nt is not None else (100.0 * atr / c if c > 0 else NAN))


def _pool_init() -> None: GW["enr"] = FastCachedEnricher(CACHE_DB, MICRO_DB)


def _w1h(task: Tuple[str, int]) -> Tuple[str, int, Tuple[str, float, bool], Tuple[float, float, float]]:
    sym, i = task; sd = GW["sd1h"][sym]
    ctx = GW["enr"].enrich(sym, {**sd.df.iloc[i].to_dict(), "symbol": sym, "regime": str(GW["reg"][sym][i])}, sd.df.iloc[max(0, i - 199): i + 1], int(sd.ts[i]) + B1H, timeframe="1h")
    GW["ens"].set_active_symbol(sym); c, atr = float(sd.c[i]), float(sd.atr[i])
    s = GW["core"].evaluate_market_deterministic(ctx, sym, c, atr, int(sd.ts[i]))
    return sym, i, (s.direction, float(s.confidence), bool(s.is_vetoed)), prox_info(ctx, s.direction, c, atr)


def _w15(task: Tuple[str, int, Tuple[Any, ...]]) -> Tuple[str, int, Any, Tuple[Any, ...]]:
    sym, i, probs = task; sd = GW["sd15"][sym]
    ctx = GW["enr"].enrich(sym, sd.df.iloc[i], sd.df.iloc[max(0, i - 199): i + 1], int(sd.ts[i]) + B15, timeframe="15m")
    GW["ens"].set_active_symbol(sym); c, atr, ts = float(sd.c[i]), float(sd.atr[i]), int(sd.ts[i])
    pack = lambda s: (s.direction, float(s.confidence), bool(s.is_vetoed), prox_info(ctx, s.direction, c, atr))  # noqa: E731
    s0 = pack(GW["core_s0"].evaluate_market_deterministic(ctx, sym, c, atr, ts))
    return sym, i, s0, tuple(None if p is None else pack(GW["core_s1"].evaluate_market_deterministic({**ctx, "ml_override_proba_buy": p[0], "ml_override_proba_sell": p[1]}, sym, c, atr, ts)) for p in probs)


def slim(m: Dict[str, Any], n_c: int) -> Dict[str, Any]:
    keys = ("n_trades", "n_long", "n_short", "wr", "pf", "long_pf", "short_pf", "long_sum_r", "short_sum_r", "sum_r", "max_dd_pct", "sharpe")
    return {"n_cands": n_c, **{k: m[k] for k in keys}}


def eval_variants(cands: List[Dict[str, Any]], strat: str, out_fn: Callable, cd_fn: Callable, t0: int, t1: int, one_bar: bool, fv: float, nt: int) -> Dict[str, Any]:
    """Full-portfolio stats for RS0..RS3 + vetoed-only subset (candidates RS0 blocks that RS1 would allow, simulated as their own portfolio)."""
    wc, res = [c for c in cands if t0 <= c["ts"] < t1], {}
    sim = lambda cl: slim(summarize_variant(cl, out_fn, cd_fn, t0, t1, [], one_bar, fv, nt), len(cl))  # noqa: E731
    for vn, fn in VETO.items(): res[vn] = sim([c for c in wc if not fn(strat, *c["px"])])
    res["VETOED_ONLY_RS0_blocked"] = sim([c for c in wc if VETO["RS0_CURRENT"](strat, *c["px"])])
    return res


def cf_stats(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    nm = lambda k: [float(r[k]) for r in rows if r.get(k) is not None and np.isfinite(float(r[k]))]  # noqa: E731
    av = lambda k: (round(float(np.mean(nm(k))), 4) if nm(k) else None)  # noqa: E731
    r4, hit = nm("r_4h"), [int(r["hit_tp1_first"]) for r in rows if r.get("hit_tp1_first") is not None]
    return {"n": len(rows), "n_scored": sum(1 for r in rows if r.get("status") == "SCORED"), "avg_r1h": av("r_1h"), "avg_r4h": av("r_4h"), "sum_r4h": round(float(sum(r4)), 4),
            "avg_mfe": av("mfe_r"), "avg_mae": av("mae_r"), "hit_tp1_first": round(float(np.mean(hit)), 4) if hit else None, "n_hit_obs": len(hit),
            "r4h_pos": sum(1 for v in r4 if v > 0), "r4h_neg": sum(1 for v in r4 if v <= 0), "r4h_pos_share": round(sum(1 for v in r4 if v > 0) / len(r4), 4) if r4 else None}


def group_stats(rows: Sequence[Dict[str, Any]], keyf: Callable) -> Dict[str, Any]:
    g: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows: g["|".join(str(x) for x in keyf(r))].append(r)
    return {k: cf_stats(v) for k, v in sorted(g.items())}


def load_ledger(con: sqlite3.Connection, where: str = "1=1") -> List[Dict[str, Any]]:
    cur = con.execute(f"SELECT * FROM counterfactual_ledger WHERE {where} ORDER BY ts_ms"); cols = [c[0] for c in cur.description]
    out = []
    for t in cur.fetchall():
        r = dict(zip(cols, t))
        try: r["votes"] = json.loads(r["agent_votes_json"] or "[]")
        except ValueError: r["votes"] = []
        r["veto_type"] = next((str(v.get("metrics", {}).get("veto_type")) for v in reversed(r["votes"]) if v.get("is_veto")), "NONE"); out.append(r)
    return out


# ------------------------------------------------------------------ Sub-study B: DB forensics + ETH replay
def forensics_b(con: sqlite3.Connection) -> Dict[str, Any]:
    rows = [r for r in load_ledger(con) if r["reject_stage"] == "veto" or "PROXIMITY" in (r["agent_votes_json"] or "")]
    lite = lambda r: {"ts_utc": datetime.fromtimestamp(r["ts_ms"] / 1000, timezone.utc).strftime("%m-%d %H:%M"), "strategy": r["strategy"], "sym": r["symbol"], "side": r["side"], "veto": r["veto_type"],
                      "r_15m": r["r_15m"], "r_1h": r["r_1h"], "r_4h": r["r_4h"], "mfe": r["mfe_r"], "mae": r["mae_r"], "tp1_first": r["hit_tp1_first"], "status": r["status"]}
    return {"n_rows": len(rows), "overall": cf_stats(rows), "by_strategy_side_vetotype": group_stats(rows, lambda r: (r["strategy"], r["side"], r["veto_type"])),
            "by_strategy": group_stats(rows, lambda r: (r["strategy"],)), "rows": [lite(r) for r in rows]}


def replay_eth(con: sqlite3.Connection, sd: Any, champ_1h: Any, live15: Any) -> Dict[str, Any]:
    t_lo, t_hi = utc_ms(2026, 12, 9) + 12 * 3_600_000, utc_ms(2026, 12, 9) + 17 * 3_600_000
    led = [r for r in load_ledger(con, f"symbol='ETHUSDT' AND ts_ms BETWEEN {t_lo} AND {t_hi}")]
    fun = con.execute("SELECT hour_ms, strategy, stage, count FROM signal_funnel WHERE hour_ms BETWEEN ? AND ? AND strategy='SCALP' AND (stage LIKE 'reject:%' OR stage IN ('candidate','gate_passed','executed')) ORDER BY hour_ms, stage", (t_lo, t_hi)).fetchall()
    idx = np.nonzero((sd.ts >= t_lo) & (sd.ts <= t_lo + 3_600_000))[0]
    ens0 = _PrecomputedEnsemble.from_ensemble(champ_1h, {"ETHUSDT": sd.df.iloc[idx]}); pr15 = live15.predict_proba(sd.df.iloc[idx]); enr = FastCachedEnricher(CACHE_DB, MICRO_DB)
    c_rs0, c_s0, c_s1 = w2.make_d0_core(ens0), make_core(ens0), make_core(_Override15mModel())
    bars = []
    for k, i in enumerate(idx):
        i = int(i); f = sd.df.iloc[i]; ctx = enr.enrich("ETHUSDT", f, sd.df.iloc[max(0, i - 199): i + 1], int(sd.ts[i]) + B15, timeframe="15m"); ens0.set_active_symbol("ETHUSDT")
        c, atr, ts = float(sd.c[i]), float(sd.atr[i]), int(sd.ts[i]); fwd = lambda j: round(float((sd.c[min(i + j, sd.n - 1)] - c) / (1.4 * atr)), 4)  # noqa: E731  (BUY-side R, SL=1.4 ATR)
        real = c_rs0.evaluate_market_deterministic(ctx, "ETHUSDT", c, atr, ts); s0 = c_s0.evaluate_market_deterministic(ctx, "ETHUSDT", c, atr, ts)
        s1 = c_s1.evaluate_market_deterministic({**ctx, "ml_override_proba_buy": float(pr15[k, 1]), "ml_override_proba_sell": float(pr15[k, 2])}, "ETHUSDT", c, atr, ts)
        so = scalp_outcome(sd, i, 1)
        bars.append({"open_utc": datetime.fromtimestamp(ts / 1000, timezone.utc).strftime("%H:%M"), "close": c, "nearest_bsl": _fl(f["nearest_bsl"]), "dist_resistance_pct": _fl(f["dist_resistance_pct"]),
                     "sweep_bull": int(f["liquidity_sweep_bull"]), "volume_zscore_20": _fl(f["volume_zscore_20"]), "ctx_dist_res": _fl(ctx.get("dist_resistance_pct")),
                     "S0_RS0_live": [real.direction, round(float(real.confidence), 3), bool(real.is_vetoed)], "S0_noP2": [s0.direction, round(float(s0.confidence), 3), prox_info(ctx, s0.direction, c, atr)[0]],
                     "S1_noP2": [s1.direction, round(float(s1.confidence), 3), prox_info(ctx, s1.direction, c, atr)[0]], "S0_noP2_conf_ge_0.70": bool(s0.confidence >= CONF_MIN), "ml15_buy_sell": [round(float(pr15[k, 1]), 3), round(float(pr15[k, 2]), 3)],
                     "BUY_r_15m": fwd(1), "BUY_r_1h": fwd(4), "BUY_r_4h": fwd(16), "BUY_scalp_outcome": None if so is None else {"r": round(so["r"], 4), "reason": so["reason"], "bars_held": so["exit_idx"] - i}})
    sd_fe = sd.df.iloc[int(idx[0])]
    return {"note": "dist_resistance_pct is computed on the SAME timeframe df (15m for SCALP) by MarketStructureDetector: fractal swing_window=3 bars (confirmed 3 bars later = 45min on 15m), pool = last 20 swing highs, nearest above close. NOT a 1h swing lookback.",
            "ledger_rows_ETH_scalp_dec9_12_17Z": [{"ts_ms": r["ts_ms"], "strategy": r["strategy"], "side": r["side"], "reject_stage": r["reject_stage"], "veto_type": r["veto_type"]} for r in led],
            "signal_funnel_SCALP_dec9_12_17Z": [list(x) for x in fun], "bars_12_00_to_13_00_open_utc": bars, "first_bar_nearest_bsl_valid": bool(sd_fe["nearest_bsl"] > 0)}


# ------------------------------------------------------------------ Track B (DIRECTIONAL_1H) + C1/B (SCALP_15M)
def run_directional(con: sqlite3.Connection, champ_1h: Any, prior_n: int, fv: float) -> Dict[str, Any]:
    raw = {s: load_binance_candles(con, s, "1h") for s in DIR_SYMS}; fm = load_funding_map(con, DIR_SYMS)
    with mp.get_context("fork").Pool(3) as pool: sd1h = dict(pool.map(_build_sd_task, list(raw.items())))
    cs, ce = max(IS_START_1H, max(int(sd1h[s].ts[0]) for s in DIR_SYMS)), min(int(sd1h[s].ts[-1]) for s in DIR_SYMS) + B1H
    bc, br = compute_btc_1h_regimes(raw["BTCUSDT"]); reg = {s: np.where((ib := np.searchsorted(bc, sd1h[s].ts + B1H, side="right") - 1) >= 0, br[np.maximum(ib, 0)], "SIDEWAYS_RANGE") for s in DIR_SYMS}
    ens = _PrecomputedEnsemble.from_ensemble(champ_1h, {s: sd1h[s].df for s in DIR_SYMS}); GW.update(sd1h=sd1h, reg=reg, ens=ens, core=make_core(ens))
    tasks = [(s, int(i)) for s in DIR_SYMS for i in np.nonzero((sd1h[s].ts >= cs) & (sd1h[s].ts < ce) & np.isfinite(sd1h[s].atr) & (sd1h[s].atr > 0.0))[0]]
    log(f"DIRECTIONAL_1H: {len(tasks)} aligned bars"); cands: List[Dict[str, Any]] = []
    with mp.get_context("fork").Pool(WORKERS, initializer=_pool_init) as pool:
        for n, (sym, i, (dr, cf, vt), px) in enumerate(pool.imap_unordered(_w1h, tasks, chunksize=128), 1):
            if not vt and dr in ("BUY", "SELL") and cf >= CONF_MIN: ts = int(sd1h[sym].ts[i]); cands.append({"sym": sym, "i": i, "ts": ts, "open_t": ts + B1H, "d": 1 if dr == "BUY" else -1, "px": px})
            if n % 45000 == 0: log(f"  1h {n}/{len(tasks)}")
    dc: Dict[Any, Any] = {}
    out_fn = lambda c: dc.setdefault((c["sym"], c["i"], c["d"]), directional_outcome(sd1h[c["sym"]], c["i"], c["d"], fm.get(c["sym"])))  # noqa: E731
    wins = {"IS_2022_2024": (cs, OOS_START_1H), "OOS_2025_2026": (OOS_START_1H, ce), "Pilot_Recent": (PILOT_START, ce)}
    return {"aligned": {"start_ms": cs, "oos_start_ms": OOS_START_1H, "pilot_start_ms": PILOT_START, "end_ms": ce}, "n_candidates_RS1": len(cands),
            "windows": {w: eval_variants(cands, "DIRECTIONAL", out_fn, directional_cooldown_fn, t0, t1, False, fv, prior_n + 4) for w, (t0, t1) in wins.items()}}


def squeeze_trigger(sd: Any, d200: np.ndarray) -> np.ndarray:
    c, o, atr = sd.c, sd.o, sd.atr; hi, lo = sd.kc_mid + 1.5 * atr, sd.kc_mid - 1.5 * atr
    sq = (sd.df["bb_high"].astype(float).to_numpy() < hi) & (sd.df["bb_low"].astype(float).to_numpy() > lo); sq2 = np.r_[False, sq[:-1]] & np.r_[False, False, sq[:-2]]
    vz, natr = pd.to_numeric(sd.df["volume_zscore_20"], errors="coerce").to_numpy(float), (atr / np.where(c > 0.0, c, np.nan)) * 10_000.0
    ok = (np.arange(sd.n) >= 3) & sq2 & np.isfinite(atr) & (atr > 0.0) & (c > 0.0) & np.isfinite(d200) & (vz >= 1.0) & (natr >= 35.0)
    return np.where(ok, np.where((c > o) & (c > hi) & (d200 >= 0.0), 1, np.where((c < o) & (c < lo) & (d200 <= 0.0), -1, 0)), 0)


def run_scalp(con: sqlite3.Connection, champ_1h: Any, live15: Any, prior_n: int, fv: float) -> Dict[str, Any]:
    raw15, raw1h = {s: load_binance_candles(con, s, "15m") for s in SCALP_SYMS}, {s: load_binance_candles(con, s, "1h") for s in SCALP_SYMS}
    with mp.get_context("fork").Pool(WORKERS) as pool: sd15 = dict(pool.map(_build_sd_task, list(raw15.items())))
    c6s, c6e = max(int(sd15[s].ts[0]) for s in SCALP_SYMS), min(int(sd15[s].ts[-1]) for s in SCALP_SYMS) + B15
    cut30, ood_start = c6e - 30 * DAY, max(int(sd15[s].ts[0]) for s in OOD_SYMS)
    tmp = tempfile.mkdtemp(prefix="s83_fit_"); w2.CAND_DIR = tmp  # ModelTrainer mkdirs models_dir; keep it out of the repo
    try:
        m_pre, i_pre = w2.fit_causal_candidate_ensemble(con, w2.TRAIN_15M_SYMS, "15m", 25_000, cut30, 8, 1.4, 1.4, "balanced")
        m_d02, i_d02 = w2.fit_causal_candidate_ensemble(con, w2.TRAIN_15M_SYMS, "15m", 25_000, POST_DEC02, 8, 1.4, 1.4, "balanced")
    finally: shutil.rmtree(tmp, ignore_errors=True)
    models = {"CAUSAL_PRE30D": m_pre, "CAUSAL_DEC02": m_d02, "LIVE_BUNDLE": live15}
    WINS = {"CAUSAL_PRE30D_6sym_30d": (SCALP_SYMS, cut30, c6e, ("CAUSAL_PRE30D",)), "Strict_PostDec02_6sym": (SCALP_SYMS, POST_DEC02, c6e, ("CAUSAL_DEC02", "LIVE_BUNDLE")),
            "OutOfDomain_DOGE_LINK_NEAR": (OOD_SYMS, ood_start, c6e, ("LIVE_BUNDLE",))}
    bc, br = compute_btc_1h_regimes(raw1h["BTCUSDT"]); mks = tuple(models); r0s, probs, trig, need, sqz = {}, {m: {} for m in mks}, {m: {} for m in mks}, set(), {}
    for s in SCALP_SYMS:
        sd = sd15[s]; d200, _, _ = align_h1_context(sd, raw1h[s], bc, br); r0s[s] = r0 = squeeze_trigger(sd, d200)
        for mk, ens in models.items():
            pr = ens.predict_proba(sd.df); pb, ps = pr[:, 1], pr[:, 2]; probs[mk][s] = (pb, ps)
            tr = np.where(np.where(r0 > 0, (pb >= 0.45) & (pb > ps), np.where(r0 < 0, (ps >= 0.45) & (ps > pb), False)), r0, 0)
            msk = np.zeros(sd.n, bool)
            for wn, (syms, t0, t1, wm) in WINS.items():
                if s in syms and mk in wm:
                    m = (sd.ts >= t0) & (sd.ts < t1); msk |= m; a = sqz.setdefault((wn, mk), {"n_squeeze": 0, "n_ml_pass": 0, "buy_pass": 0, "sell_pass": 0})
                    a["n_squeeze"] += int(((r0 != 0) & m).sum()); a["n_ml_pass"] += int(((tr != 0) & m).sum()); a["buy_pass"] += int(((tr == 1) & m).sum()); a["sell_pass"] += int(((tr == -1) & m).sum())
            trig[mk][s] = np.where(msk, tr, 0); need.update((s, int(i)) for i in np.nonzero(trig[mk][s] != 0)[0])
    log(f"SCALP_15M: {len(need)} triggered bars")
    ens0 = _PrecomputedEnsemble.from_ensemble(champ_1h, {s: sd15[s].df.iloc[sorted({i for sy, i in need if sy == s})] for s in SCALP_SYMS})
    GW.update(sd15=sd15, ens=ens0, core_s0=make_core(ens0), core_s1=make_core(_Override15mModel()))
    wt = [(s, i, tuple((float(probs[mk][s][0][i]), float(probs[mk][s][1][i])) if trig[mk][s][i] != 0 else None for mk in mks)) for s, i in sorted(need)]
    cands: Dict[Tuple[str, str], List[Dict[str, Any]]] = {(mk, md): [] for mk in mks for md in ("S0", "S1")}
    with mp.get_context("fork").Pool(WORKERS, initializer=_pool_init) as pool:
        for s, i, r_s0, r_s1 in pool.imap_unordered(_w15, wt, chunksize=32):
            ts = int(sd15[s].ts[i])
            for k, mk in enumerate(mks):
                td = int(trig[mk][s][i])
                if td == 0: continue
                for md, cr in (("S0", r_s0), ("S1", r_s1[k])):
                    if cr is not None and not cr[2] and cr[0] == ("BUY" if td > 0 else "SELL") and cr[1] >= CONF_MIN: cands[(mk, md)].append({"sym": s, "i": i, "ts": ts, "open_t": ts + B15, "d": td, "px": cr[3]})
    dc: Dict[Any, Any] = {}
    out_fn = lambda c: dc.setdefault((c["sym"], c["i"], c["d"]), scalp_outcome(sd15[c["sym"]], c["i"], c["d"]))  # noqa: E731
    res: Dict[str, Any] = {}
    for wn, (syms, t0, t1, wm) in WINS.items():
        res[wn] = {}
        for mk in wm:
            pd_ = w2.eval_proba_and_calibration(sd15, syms, models[mk], t0, t1, 0.45, 8, 1.4, 1.4); keep = ("n_bars", "active_rate", "skew_ratio", "emitted_buy", "emitted_sell", "ece", "emitted_signals_accuracy")
            a = sqz[(wn, mk)]; a["ml_pass_rate"] = round(a["n_ml_pass"] / a["n_squeeze"], 4) if a["n_squeeze"] else 0.0
            res[wn][mk] = {"proba": {k: pd_[k] for k in keep}, "squeeze_ml_filter": a, **{md: eval_variants([c for c in cands[(mk, md)] if c["sym"] in syms], "SCALP", out_fn, scalp_cooldown_fn, t0, t1, True, fv, prior_n + 8) for md in ("S0", "S1")}}
    eth = replay_eth(con, sd15["ETHUSDT"], champ_1h, live15); GW.clear()
    return {"aligned": {"common6_start_ms": c6s, "cut_30d_ms": cut30, "post_dec02_start_ms": POST_DEC02, "common6_end_ms": c6e, "ood_start_ms": ood_start, "ood_n_bars_total": int(sum(sd15[s].n for s in OOD_SYMS)),
            "ood_n_bars_window": int(sum(((sd15[s].ts >= ood_start) & (sd15[s].ts < c6e)).sum() for s in OOD_SYMS))}, "fit_manifests": {"pre30d": i_pre, "dec02": i_d02}, "windows": res, "eth_dec9_replay": eth}


# ------------------------------------------------------------------ Sub-study C2: CAL-01
def asof_counts(rows: List[Tuple[int, str, str, str, str]], T: int, pilot: Any, ttl: int, epoch: int = 1793577600000) -> Dict[Tuple[str, str], int]:
    """Replicates LearningTracker.recalc stats: last 30 WIN/LOSS rows (>= max(S3 epoch, pilot), <= T) -> per-regime TTL(72h)+silence-gap clustering -> #BUY/SELL votes per (regime, agent)."""
    sel = [r for r in rows if max(epoch, pilot or 0) <= r[0] <= T][-30:][::-1]; by: Dict[str, List[Any]] = defaultdict(list)
    for r in sel: by[r[1]].append(r)
    cnt: Dict[Tuple[str, str], int] = defaultdict(int)
    for rg, rr in by.items():
        if T - rr[0][0] >= ttl: continue
        act, prev = [rr[0]], rr[0][0]
        for r in rr[1:]:
            if prev - r[0] >= ttl: break
            act.append(r); prev = r[0]
        for r in act:
            for sg in json.loads(r[3]):
                if sg.get("direction") in ("BUY", "SELL"): cnt[(rg, sg.get("agent_name", ""))] += 1
    return cnt


def rejudge(r: Dict[str, Any], restore: Callable[[Dict[str, Any]], bool]) -> Tuple[str, float, bool]:
    sigs = []
    for v in r["votes"]:
        m = dict(v.get("metrics") or {}); cf = float(v["confidence"])
        if m.get("calibrated_dampened") and restore(v): cf = float(m["raw_confidence"])
        sigs.append(AgentSignal(v["agent_name"], v["direction"], cf, float(v.get("weight", 1.0)), "", bool(v.get("is_veto")), m, v.get("timestamp")))
    d = ConsensusJudge(min_consensus_threshold=0.30).judge_deterministic(sigs, dict(LearningTracker.DEFAULT_BASE_WEIGHTS), regime=r["regime"], agent_calibration={a.agent_name: {"total_samples": 0, "accuracy": 1.0, "ece": 0.0} for a in sigs})
    return d.direction, float(d.confidence), bool(d.is_vetoed)


def run_cal01(con: sqlite3.Connection) -> Dict[str, Any]:
    now_ms, ttl = int(time.time() * 1000), LearningTracker.CALIBRATION_STALE_TTL_MS; q = lambda s: con.execute(s).fetchall()  # noqa: E731
    prow = q("SELECT value FROM simulation_settings WHERE key='pilot_start_utc'"); pilot = int(datetime.fromisoformat(str(prow[0][0]).replace("Z", "+00:00")).timestamp() * 1000) if prow and prow[0][0] else None
    mem = q("SELECT timestamp, regime, consensus_direction, agent_signals_json, outcome FROM agent_learning_memory WHERE outcome IN ('WIN','LOSS') ORDER BY timestamp ASC")
    iso = lambda ms: datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M") if ms else None  # noqa: E731
    cal = {(r[0], r[1]): r for r in q("SELECT regime, agent_name, ece, brier_score, updated_at FROM agent_regime_calibration")}; now_cnt = asof_counts(mem, now_ms, pilot, ttl)
    wts = q("SELECT regime, agent_name, weight, accuracy, total_samples, updated_at FROM agent_regime_weights ORDER BY regime, agent_name")
    state: Dict[str, Any] = {"pilot_start": iso(pilot), "now_utc": iso(now_ms), "regimes": {}}
    for rg in ("BULL_TREND", "BEAR_TREND", "SIDEWAYS_RANGE", "HIGH_VOLATILITY_PANIC"):
        rr = [m for m in mem if m[1] == rg]; last = rr[-1][0] if rr else None
        state["regimes"][rg] = {"n_wl_total": len(rr), "first": iso(rr[0][0]) if rr else None, "last": iso(last), "age_h": round((now_ms - last) / 3.6e6, 1) if last else None, "stale_72h_now": bool(last is None or now_ms - last >= ttl),
                                "n_in_last30_window": sum(1 for m in mem[-30:] if m[1] == rg),
                                "agents": {w[1]: {"weight": w[2], "default_w": LearningTracker.DEFAULT_BASE_WEIGHTS.get(w[1]), "table_n": w[4], "table_acc": round(w[3], 4), "ece": cal.get((rg, w[1]), (0, 0, None))[2],
                                                  "replica_n_now": now_cnt.get((rg, w[1]), 0), "updated": iso(w[5])} for w in wts if w[0] == rg}}
    damp = [r for r in load_ledger(con) if "calibrated_dampened\": true" in (r["agent_votes_json"] or "")]
    for r in damp:
        non = [v for v in r["votes"] if v["agent_name"] != "RiskSentinelAgent"]; r["unanimous"] = all(v["direction"] == r["side"] for v in non) and len(non) >= 5
        r["dampened"] = [v["agent_name"] for v in r["votes"] if (v.get("metrics") or {}).get("calibrated_dampened")]; cnt = asof_counts(mem, int(r["ts_ms"]), pilot, ttl)
        r["n_asof"] = {a: cnt.get((r["regime"], a), 0) for a in r["dampened"]}; r["min_n"] = min(r["n_asof"].values()) if r["n_asof"] else 0
        r["bucket"] = "n<5" if r["min_n"] < 5 else ("n5-11" if r["min_n"] < 12 else "n>=12")
    base = {i: rejudge(r, lambda v: False) for i, r in enumerate(damp)}
    elig = lambda r: r["reject_stage"] in ("low_confidence", "committee_disagree")  # noqa: E731
    ok = lambda r, o: elig(r) and o[0] == r["side"] and not o[2] and o[1] >= 0.70  # noqa: E731
    consist = [(r["reject_stage"] == "low_confidence") == (base[i][0] == r["side"] and base[i][1] < 0.70) for i, r in enumerate(damp) if r["reject_stage"] == "low_confidence"]
    sims: Dict[str, Any] = {}
    for nm, fn in (("A_guard_n_lt_12", lambda r: (lambda v: r["n_asof"].get(v["agent_name"], 0) < 12)), ("B_scalp_exempt_technical", lambda r: (lambda v: r["strategy"] == "SCALP" and v["agent_name"] == "TechnicalAgent")),
                   ("C_no_dampening_upper_bound", lambda r: (lambda v: True))):
        un, kept = [], []
        for r in damp:
            if not elig(r): continue
            o = rejudge(r, fn(r)); (un if ok(r, o) else kept).append({**r, "new_conf": o[1]})
        sims[nm] = {"unblocked": cf_stats(un), "kept_blocked": cf_stats(kept), "unblocked_by_strategy": group_stats(un, lambda r: (r["strategy"],)), "unblocked_by_bucket": group_stats(un, lambda r: (r["bucket"],)),
                    "mean_new_conf_unblocked": round(float(np.mean([r["new_conf"] for r in un])), 4) if un else None}
    t_lo, t_hi = utc_ms(2026, 12, 10) + (22 * 60 + 30) * 60_000, utc_ms(2026, 12, 10) + (23 * 60 + 15) * 60_000  # 19:45 BRT = 22:45Z
    spot = [{"ts_utc": iso(r["ts_ms"]), "sym": r["symbol"], "side": r["side"], "stage": r["reject_stage"], "regime": r["regime"], "unanimous_5of5": r["unanimous"], "dampened": r["dampened"], "n_asof": r["n_asof"],
             "votes": {v["agent_name"][:5]: [v["direction"], round(v["confidence"], 3), v.get("metrics", {}).get("raw_confidence")] for v in r["votes"] if v["agent_name"] != "RiskSentinelAgent"},
             "judge_stored_votes": [base[i][0], round(base[i][1], 4)], "judge_A": list(rejudge(r, lambda v, r=r: r["n_asof"].get(v["agent_name"], 0) < 12)[:2]), "judge_B": list(rejudge(r, lambda v: v["agent_name"] == "TechnicalAgent")[:2]),
             "r_4h": r["r_4h"], "r_1h": r["r_1h"], "mfe": r["mfe_r"], "mae": r["mae_r"]} for i, r in enumerate(damp) if r["strategy"] == "SCALP" and t_lo <= r["ts_ms"] <= t_hi]
    allr = load_ledger(con)
    return {"state": state, "n_dampened_rows": len(damp), "dampened_all": cf_stats(damp), "by_strategy": group_stats(damp, lambda r: (r["strategy"],)), "by_strategy_stage": group_stats(damp, lambda r: (r["strategy"], r["reject_stage"])),
            "by_regime": group_stats(damp, lambda r: (r["regime"],)), "by_unanimity": group_stats(damp, lambda r: (r["strategy"], "unanimous5" if r["unanimous"] else "split")), "by_nsamples_bucket": group_stats(damp, lambda r: (r["bucket"],)),
            "non_dampened_reference": cf_stats([r for r in allr if "calibrated_dampened\": true" not in (r["agent_votes_json"] or "")]), "replica_consistency_low_conf_rows": {"n": len(consist), "agree": int(sum(consist))},
            "simulations": sims, "spotcheck_dec10_19_45_BRT_scalp": spot,
            "approximations": ["n_asof uses decision timestamps (outcome-close latency ignored => overstates n slightly)", "rejudge uses DEFAULT_BASE_WEIGHTS (live regime weights unavailable per row)", "ledger r_* are counterfactual R multiples"]}


# ------------------------------------------------------------------ Gates
def _imp(w: Dict[str, Any]) -> Dict[str, bool]:
    b = w["RS0_CURRENT"]; return {v: bool(w[v]["pf"] > b["pf"] and w[v]["sum_r"] > b["sum_r"] and w[v]["max_dd_pct"] <= b["max_dd_pct"] + 1.5) for v in ("RS1_NO_PROXIMITY_VETO", "RS2_SCALP_BREAKOUT_EXEMPT", "RS3_ATR_SCALED_010")}


def gates(dr: Dict[str, Any], sc: Dict[str, Any], c2: Dict[str, Any]) -> Dict[str, Any]:
    vet = lambda w: bool(w["VETOED_ONLY_RS0_blocked"]["n_trades"] >= 10 and w["VETOED_ONLY_RS0_blocked"]["pf"] > 1.05)  # noqa: E731
    w = dr["windows"]["OOS_2025_2026"]; imp = _imp(w); gd = {"vetoed_subset_ok": vet(w), "n_vetoed": w["VETOED_ONLY_RS0_blocked"]["n_trades"], "vetoed_pf": w["VETOED_ONLY_RS0_blocked"]["pf"], "improves_oos": imp}
    gd["verdict"] = "GO" if gd["vetoed_subset_ok"] and any(imp.values()) else "NO-GO"
    per, c1 = {}, {}
    for wn, mm in sc["windows"].items():
        for mk, e in mm.items():
            s0, s1 = e["S0"], e["S1"]; sk = e["proba"]["skew_ratio"]; per[f"{wn}/{mk}"] = {"vetoed_subset_ok": vet(s0), "n_vetoed": s0["VETOED_ONLY_RS0_blocked"]["n_trades"], "vetoed_pf": s0["VETOED_ONLY_RS0_blocked"]["pf"], "improves": _imp(s0)}
            chk = lambda a, b: bool(a["pf"] >= b["pf"] and a["sum_r"] >= b["sum_r"] and a["max_dd_pct"] <= b["max_dd_pct"] + 1.5 and sk <= 2.5)  # noqa: E731
            c1[f"{wn}/{mk}"] = {"S1_vs_S0": chk(s1["RS0_CURRENT"], s0["RS0_CURRENT"]), "S1+RS1_vs_S0": chk(s1["RS1_NO_PROXIMITY_VETO"], s0["RS0_CURRENT"]), "S1+RS2_vs_S0": chk(s1["RS2_SCALP_BREAKOUT_EXEMPT"], s0["RS0_CURRENT"]),
                                "proba_skew": sk, "S1_identical_S0": bool(s1["RS0_CURRENT"] == s0["RS0_CURRENT"]), "S0_RS0": {k: s0["RS0_CURRENT"][k] for k in ("n_trades", "pf", "sum_r", "max_dd_pct")}, "S1_RS0": {k: s1["RS0_CURRENT"][k] for k in ("n_trades", "pf", "sum_r", "max_dd_pct")},
                                "S1_trade_skew": round(max(s1["RS0_CURRENT"]["n_long"], s1["RS0_CURRENT"]["n_short"]) / max(1, min(s1["RS0_CURRENT"]["n_long"], s1["RS0_CURRENT"]["n_short"])), 3)}
    gs = {"per_window_model": per, "verdict": "GO" if all(p["vetoed_subset_ok"] and any(p["improves"].values()) for p in per.values()) else "NO-GO", "rule": "fail-closed: every (window, model) needs n_vetoed>=10 & pf>1.05 AND a relaxing variant strictly improving pf & sum_r (dd<=base+1.5) on S0"}
    s = c2["simulations"]["A_guard_n_lt_12"]["unblocked"]
    g2 = {"A_n_unblocked": s["n"], "A_n_scored": s["n_scored"], "A_avg_r4h": s["avg_r4h"], "A_r4h_pos_share": s["r4h_pos_share"], "B_unblocked": c2["simulations"]["B_scalp_exempt_technical"]["unblocked"],
          "bucket_5_11_all_dampened": c2["by_nsamples_bucket"].get("n5-11"), "n_dampened_rows_with_n_ge_12": c2["by_nsamples_bucket"].get("n>=12", {}).get("n", 0), "rule": "GO iff guard n<12 unblocks >=10 scored rows with avg_r4h>0 (dampening blocks net-positive signals)"}
    g2["verdict"] = "GO" if (s["n_scored"] >= 10 and (s["avg_r4h"] or 0.0) > 0.0) else "NO-GO"
    return {"track_b_directional": gd, "track_b_scalp": gs, "track_c1": {"per_window_model": c1, "mechanical_verdict_ge_rules": "GO" if all(v["S1_vs_S0"] for v in c1.values()) else "NO-GO", "n_windows_S1_identical_to_S0": sum(v["S1_identical_S0"] for v in c1.values()),
                 "verdict": "GO" if all(v["S1_vs_S0"] and not v["S1_identical_S0"] for v in c1.values()) else "NO-GO", "rule": "mechanical >= gate AND S1 must differ from S0 (ties/identical trade stats are non-informative, not a win)"}, "track_c2": g2}


def main() -> int:
    ap = argparse.ArgumentParser(description="S8-3 Stage 1 Track B/C read-only audit"); ap.add_argument("--out", default=OUT_JSON); ap.add_argument("--only", default="db,dir,scalp"); a = ap.parse_args(); t0 = time.time()
    try: os.nice(10)
    except OSError: pass
    con = ro_connect(CACHE_DB); parts = set(a.only.split(","))
    try:
        prior_n, (fv, s6v) = max(200, int(get_prior_trials_count())), prior_sharpe_variance_floor()
        champ_1h, _ = w2.load_ensemble_from_dir(w2.CHAMP_DIR, ("lgbm_model_v1.joblib", "rf_model_v1.joblib")); live15, meta15 = w2.load_ensemble_from_dir(w2.CHAMP_DIR, ("lgbm_15m_v1.joblib", "rf_15m_v1.joblib"))
        fb, c2 = forensics_b(con), run_cal01(con); log("DB forensics + CAL-01 done")
        dr = run_directional(con, champ_1h, prior_n, fv) if "dir" in parts else None; sc = run_scalp(con, champ_1h, live15, prior_n, fv) if "scalp" in parts else None
    finally: con.close()
    rep: Dict[str, Any] = {"metadata": {"generated_utc": datetime.now(timezone.utc).isoformat(), "runtime_s": round(time.time() - t0, 1), "read_only_db": True, "prior_trials_n": prior_n, "trial_log_appended": False,
                                        "live_15m_bundles": meta15, "window_note": "Strict_PostDec02 window starts 2026-12-03 00:00Z (strictly after Dec-02 training day; live bundle created 2026-12-10 => in-sample on BTC/ETH/SOL, valid only on OOD syms)",
                                        "s0_s1_note": "S0=1h champion model/RSI routed on 15m bars; S1=ml_override_proba from 15m ensemble. RS1 core = NoPhase2Sentinel; RS0/2/3 exact post-hoc filters. Committee regime ctx omitted on 15m exactly as S8-1/S8-2."},
                           "track_b_forensics_db": fb, "track_b_directional_1h": dr, "track_bc_scalp_15m": sc, "track_c2_cal01": c2}
    if dr and sc: rep["gates"] = gates(dr, sc, c2)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out + ".tmp", "w", encoding="utf-8") as fh: json.dump(w2._clean_json(rep), fh, indent=1, allow_nan=False)
    os.replace(a.out + ".tmp", a.out); log(f"Saved {a.out} in {time.time() - t0:.0f}s | gates={ {k: v.get('verdict') for k, v in rep.get('gates', {}).items()} }"); return 0


if __name__ == "__main__": raise SystemExit(main())
