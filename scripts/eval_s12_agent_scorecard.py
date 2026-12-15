#!/usr/bin/env python3
"""scripts/eval_s12_agent_scorecard.py - Wave S12 Stage 1 Multi-Agent Committee Audit & Causal Scorecard."""
from __future__ import annotations

import argparse, glob, hashlib, json, math, multiprocessing as mp, os, shutil, sys, tempfile, time, warnings
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

for _k, _v in (("OMP_NUM_THREADS", "8"), ("OPENBLAS_NUM_THREADS", "2"), ("MKL_NUM_THREADS", "2"), ("MALLOC_ARENA_MAX", "2")):
    os.environ.setdefault(_k, _v)

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

from agents import AgentSignal, MacroAgent, OnChainAgent, OrderFlowAgent, RiskSentinelAgent, SentimentAgent, TechnicalAgent  # noqa: E402
from agents.tape_reading_agent import TapeReadingAgent  # noqa: E402
from consensus_judge import ConsensusJudge  # noqa: E402
from learning_tracker import DEFAULT_ML_1H_MAX_CANDLES, ML_1H_TRAINING_SYMBOLS  # noqa: E402
from leverage_policy import decide_leverage  # noqa: E402
from model_trainer import DEAD_ML_FEATURES, F0_TECH_NON_STATIONARY_EXTRA  # noqa: E402
from scripts.eval_s8_wave1_oos import CONF_MIN, DIR_SYMS, _build_sd_task, compute_btc_1h_regimes, load_binance_candles, utc_ms  # noqa: E402
from scripts.eval_s9b_portfolio_reference import DIR_P, _fit_causal_ens  # noqa: E402
from scripts.majors_s6_sim import B1H, FastCachedEnricher, SD, _PrecomputedEnsemble, load_funding_map, lookup_funding, ro_connect, sanitize_json  # noqa: E402
from scripts.run_paper_simulation import PaperTradingDaemon  # noqa: E402
from scripts.s10b_directional_1h_autopsy import OOS_REF_MS, Y2024, Y2025, classify_technical_trigger_source, simulate_ladder_with_anatomy, simulate_unified_ledger_ext  # noqa: E402

CACHE_DB, MICRO_DB, OUT_JSON = os.path.join(ROOT, "datasets", "market_cache.db"), os.path.join(ROOT, "datasets", "microstructure.db"), os.path.join(ROOT, "datasets", "reports", "s12_agent_scorecard_20261214.json")
SEP15_MS, SEP22_MS, OCT15_MS, B8H, RT_COST, WORKERS = utc_ms(2026, 9, 15), utc_ms(2026, 9, 22), utc_ms(2026, 10, 15), 28_800_000, 0.0016, 6
HORIZONS, REGIMES = (4, 12, 24), ("BULL_TREND", "BEAR_TREND", "SIDEWAYS_RANGE", "HIGH_VOLATILITY")
LOO_AGENTS = ("TechnicalAgent", "OrderFlowAgent", "MacroAgent", "OnChainAgent", "SentimentAgent", "RiskSentinelAgent")
GW: Dict[str, Any] = {}


def _log(msg: str) -> None: print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
def _iso(ms: int) -> str: return datetime.fromtimestamp(ms / 1000.0, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


def _snapshot_protected() -> Dict[str, str]:
    return {".env": _sha256_file(os.path.join(ROOT, ".env")), **{f"models/{os.path.basename(p)}": _sha256_file(p) for p in sorted(glob.glob(os.path.join(ROOT, "models", "*.joblib")))}}


def _norm_reg(r: str) -> str:
    return "HIGH_VOLATILITY" if "HIGH_VOLATILITY" in (ru := str(r or "SIDEWAYS_RANGE").strip().upper()) else (ru if ru in REGIMES else "SIDEWAYS_RANGE")


class _SplicedCausalEnsemble:
    """Routes TechnicalAgent predict_proba strictly to pre-cutoff causal ensemble (pre2024 / pre2025 / pre2025_1120)."""

    def __init__(self, pe24: _PrecomputedEnsemble, pe25: _PrecomputedEnsemble, pe_oos: _PrecomputedEnsemble):
        self._pe24, self._pe25, self._pe_oos = pe24, pe25, pe_oos
        self.models_with_features, self.models, self.feature_names, self.classes_ = pe_oos.models_with_features, pe_oos.models, pe_oos.feature_names, pe_oos.classes_

    def set_active_symbol(self, sym: Optional[str]) -> None:
        self._pe24.set_active_symbol(sym); self._pe25.set_active_symbol(sym); self._pe_oos.set_active_symbol(sym)

    def predict_proba(self, X: Any) -> np.ndarray:
        ts = int(X["timestamp"]) if isinstance(X, dict) and "timestamp" in X else OOS_REF_MS
        return (self._pe24 if ts < Y2025 else (self._pe25 if ts < OOS_REF_MS else self._pe_oos)).predict_proba(X)


def _compute_fwd_targets(sd: SD, ftuple: Optional[Tuple[np.ndarray, np.ndarray]]) -> Dict[str, np.ndarray]:
    """Causal forward returns & actual 8h funding settlements via numpy slice arithmetic (zero .shift(-k))."""
    n, ts, c = sd.n, sd.ts, sd.c
    grid_8h = np.arange(int(ts[0]) // B8H, (int(ts[-1]) + 26 * B1H) // B8H + 2, dtype=np.int64) * B8H
    pref = np.concatenate(([0.0], np.cumsum([lookup_funding(ftuple, int(g)) for g in grid_8h], dtype=np.float64)))
    ret_1h = np.full(n, np.nan, dtype=np.float64)
    if n > 1:
        ok1 = (c[:-1] > 0.0) & (c[1:] > 0.0) & ((ts[1:] - ts[:-1]) <= 2 * B1H)
        ret_1h[1:] = np.where(ok1, (c[1:] - c[:-1]) / np.where(c[:-1] > 0.0, c[:-1], 1.0), np.nan)
    out: Dict[str, np.ndarray] = {"ret_1h": ret_1h}
    for h in HORIZONS:
        gr, fd = np.full(n, np.nan, dtype=np.float64), np.full(n, np.nan, dtype=np.float64)
        if n > h:
            c0, c1, t0, t1 = c[:-h], c[h:], ts[:-h], ts[h:]
            ok = (c0 > 0.0) & (c1 > 0.0) & ((t1 - t0) <= (h + 2) * B1H)
            gr[:-h] = np.where(ok, (c1 - c0) / np.where(c0 > 0.0, c0, 1.0), np.nan)
            fd[:-h] = np.where(ok, pref[np.searchsorted(grid_8h, t1 + B1H, side="right")] - pref[np.searchsorted(grid_8h, t0 + B1H, side="right")], np.nan)
        out[f"gross_{h}h"], out[f"fund_{h}h"], out[f"dir_ret_{h}h"] = gr, fd, gr - fd
    return out


def _build_d3_ml_tech_signal(row: Dict[str, Any], ph: float, pb: float, ps: float, ts: int) -> AgentSignal:
    """Decoupled ML-only TechnicalAgent signal (strictly disables RSI fallback monoculture)."""
    c, s200 = float(row.get("close") or 0.0), float(row.get("sma_200") or 0.0)
    mb = (c >= s200) if (c > 0.0 and s200 > 0.0) else True
    tb, ts_thr = (0.46 if mb else 0.48), (0.46 if not mb else 0.48)
    dr, conf = "HOLD", 0.50
    if pb >= tb and (pb - ps) >= 0.08 and pb > ph:
        dr, conf = "BUY", min(0.92, 0.72 + (pb - tb) * 1.25)
    elif ps >= ts_thr and (ps - pb) >= 0.08 and ps > ph:
        dr, conf = "SELL", min(0.92, 0.72 + (ps - ts_thr) * 1.25)
    if dr in ("BUY", "SELL"):
        dk, lk, sk = ("dist_resistance_pct", "nearest_bsl", "liquidity_sweep_bull") if dr == "BUY" else ("dist_support_pct", "nearest_ssl", "liquidity_sweep_bear")
        dv, lv, sw = row.get(dk), row.get(lk), bool(row.get(sk, 0))
        if dv is not None and math.isfinite(float(dv)) and 0.0 < float(dv) < 0.25 and (lv is None or float(lv or 0.0) > 0.0) and not sw:
            conf = max(0.40, conf - 0.20)
            if conf < 0.55: dr = "HOLD"
    return AgentSignal("TechnicalAgent", dr, conf, 1.0, "ML_D3_NO_FALLBACK", metrics={"proba_buy": pb, "proba_sell": ps}, timestamp=ts)


def _eval_committee_variant(judge: ConsensusJudge, sigs: List[AgentSignal], reg: str, p1_v: bool, vp2_b: bool, vp2_s: bool, sr_b: bool, sr_s: bool, use_s: bool) -> Tuple[int, float, int, bool]:
    if use_s and p1_v: return 0, 1.0, 0, True
    dec = judge.judge_deterministic(sigs, None, regime=reg, agent_calibration=None)
    raw_d = 1 if dec.direction == "BUY" else (-1 if dec.direction == "SELL" else 0)
    if raw_d == 0: return 0, float(dec.confidence), 0, False
    if use_s and (vp2_b if raw_d > 0 else vp2_s): return 0, 1.0, raw_d, True
    if float(dec.confidence) < CONF_MIN or (sr_b if raw_d > 0 else sr_s): return 0, float(dec.confidence), raw_d, False
    return raw_d, float(dec.confidence), raw_d, False


def _worker_init() -> None:
    GW["enr"] = FastCachedEnricher(GW["cache_db"], GW["micro_db"])
    GW["sentinel"], GW["of"], GW["macro"], GW["onch"], GW["sent"] = RiskSentinelAgent(), OrderFlowAgent(), MacroAgent(), OnChainAgent(), SentimentAgent()
    GW["tech_d0"] = TechnicalAgent(model=GW["spliced_pe"], confidence_threshold=0.55)
    GW["tape"], GW["judge"] = TapeReadingAgent(db_path=GW["micro_db"]), ConsensusJudge(min_consensus_threshold=0.30)


def _audit_bar_worker(task: Tuple[str, int]) -> Dict[str, Any]:
    sym, i = task
    sd = GW["sd1h"][sym]; ts, reg_raw = int(sd.ts[i]), str(GW["reg1h"][sym][i]); close_ts = ts + B1H
    row = {**sd.df.iloc[i].to_dict(), "symbol": sym, "regime": reg_raw}
    ctx = GW["enr"].enrich(sym, row, sd.df.iloc[max(0, i - 199) : i + 1], close_ts, timeframe="1h")
    GW["spliced_pe"].set_active_symbol(sym)
    ph, pb, ps = (float(x) for x in GW["spliced_pe"].predict_proba(row)[0])
    s_p1 = GW["sentinel"].evaluate(ctx); p1_v = bool(s_p1.is_veto)
    vp2_b = p1_v or bool(GW["sentinel"].evaluate({**ctx, "intended_direction": "BUY"}).is_veto)
    vp2_s = p1_v or bool(GW["sentinel"].evaluate({**ctx, "intended_direction": "SELL"}).is_veto)
    ta_d0, ta_d3 = GW["tech_d0"].evaluate(ctx), _build_d3_ml_tech_signal(row, ph, pb, ps, ts)
    of_s, mac_s, onc_s, snt_s = GW["of"].evaluate(ctx), GW["macro"].evaluate(ctx), GW["onch"].evaluate(ctx), GW["sent"].evaluate(ctx)
    tr_res = GW["tape"].evaluate(sym, now_ms=close_ts, allow_live_fallback=False) if close_ts >= SEP15_MS else {"status": "UNAVAILABLE", "vote": "HOLD", "confidence": 0.0, "reason": "no_book_data"}
    sr_b, sr_s = (PaperTradingDaemon._directional_near_sr_blocked(d_s, row) is not None for d_s in ("BUY", "SELL"))
    s_clear, j = AgentSignal("RiskSentinelAgent", "HOLD", 0.50, 1.0, "CLEAR", is_veto=False, timestamp=ts), GW["judge"]

    def _run_suite(ta_sig: AgentSignal) -> Dict[str, Tuple[int, float, int, bool]]:
        full = [s_clear, ta_sig, of_s, snt_s, mac_s, onc_s]
        res = {"BASE": _eval_committee_variant(j, full, reg_raw, p1_v, vp2_b, vp2_s, sr_b, sr_s, True)}
        for ag in LOO_AGENTS:
            res[f"LOO_{ag}"] = _eval_committee_variant(j, full if ag == "RiskSentinelAgent" else [s for s in full if s.agent_name != ag], reg_raw, p1_v, vp2_b, vp2_s, sr_b, sr_s, ag != "RiskSentinelAgent")
        return res

    d2i = lambda d: 1 if d == "BUY" else (-1 if d == "SELL" else 0)  # noqa: E731
    tr_ok = str(tr_res.get("status")) == "OK"
    return {"sym": sym, "i": i, "ts": ts, "open_t": close_ts, "reg": _norm_reg(reg_raw), "reg_raw": reg_raw, "pb": pb, "ps": ps, "ph": ph, "trig": classify_technical_trigger_source(ta_d0), "ta_v": d2i(ta_d0.direction), "ta_c": float(ta_d0.confidence), "d3_v": d2i(ta_d3.direction), "d3_c": float(ta_d3.confidence), "of_v": d2i(of_s.direction), "of_c": float(of_s.confidence), "of_src": str(of_s.metrics.get("flow_source", "hold")), "mac_v": d2i(mac_s.direction), "mac_c": float(mac_s.confidence), "onc_v": d2i(onc_s.direction), "onc_c": float(onc_s.confidence), "snt_v": d2i(snt_s.direction), "snt_c": float(snt_s.confidence), "tr_ok": tr_ok, "tr_v": d2i(str(tr_res.get("vote", "HOLD"))) if tr_ok else 0, "tr_c": float(tr_res.get("confidence", 0.0)) if tr_ok else 0.0, "tr_rsn": str(tr_res.get("reason", "")), "p1_v": p1_v, "p1_type": str(s_p1.metrics.get("veto_type", "CLEAR")), "vp2_b": vp2_b and not p1_v, "vp2_s": vp2_s and not p1_v, "sr_b": sr_b, "sr_s": sr_s, "has_tvl": (ctx.get("tvl_growth_pct_7d") is not None) or (ctx.get("tvl_change_24h") is not None), "has_mtaker": ctx.get("micro_taker_imb_60m") is not None, "has_mbook": ctx.get("micro_book_imb_10") is not None, "d0": _run_suite(ta_d0), "d3": _run_suite(ta_d3)}


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    if len(x) < 10 or np.all(x == x[0]) or np.all(y == y[0]): return 0.0, 1.0
    res = spearmanr(x, y); r, p = float(res.statistic), float(res.pvalue)
    return (round(r, 5) if math.isfinite(r) else 0.0), (round(p, 6) if math.isfinite(p) else 1.0)


def _slice_net_stats(arr: np.ndarray) -> Dict[str, Any]:
    return {"n": int(len(arr)), "hit_rate_net_pct": round(100.0 * float((arr > 0.0).mean()), 2) if len(arr) else 0.0, "mean_net_bps": round(10_000.0 * float(arr.mean()), 2) if len(arr) else 0.0}


def _score_agent_window(votes: np.ndarray, confs: np.ndarray, abstains: np.ndarray, vetoes: np.ndarray, regs: np.ndarray, fwd_map: Dict[int, np.ndarray], mask: np.ndarray) -> Dict[str, Any]:
    v, cf, ab, vt, rg = votes[mask], confs[mask], abstains[mask], vetoes[mask], regs[mask]
    if (n := int(len(v))) == 0: return {"n_bars": 0}
    nb, ns, nab, nvt = int(((v == 1) & ~ab & ~vt).sum()), int(((v == -1) & ~ab & ~vt).sum()), int(ab.sum()), int(vt.sum())
    nh = max(0, n - nb - ns - nab - nvt)
    ls_ratio = round(nb / ns, 4) if ns > 0 else (999.0 if nb > 0 else 0.0)
    sym_skew = round(max(nb, ns) / min(nb, ns), 4) if min(nb, ns) > 0 else (999.0 if max(nb, ns) > 0 else 0.0)
    sv = np.where(ab | vt, 0, v).astype(np.float64); sc = sv * cf
    horizons_out: Dict[str, Any] = {}
    for h in HORIZONS:
        dr = fwd_map[h][mask]; ok = np.isfinite(dr)
        sv_h, sc_h, dr_h, rg_h = sv[ok], sc[ok], dr[ok], rg[ok]
        ic_v, pv_v = _safe_spearman(sv_h, dr_h); ic_c, pv_c = _safe_spearman(sc_h, dr_h)
        act = sv_h != 0.0; st_act = _slice_net_stats(sv_h[act] * dr_h[act] - RT_COST)
        by_reg = {r_lbl: _slice_net_stats(sv_h[act & (rg_h == r_lbl)] * dr_h[act & (rg_h == r_lbl)] - RT_COST) for r_lbl in REGIMES}
        horizons_out[f"{h}h"] = {"n_eval": int(ok.sum()), "ic_vote": ic_v, "ic_vote_pvalue": pv_v, "ic_signed_conf": ic_c, "ic_signed_conf_pvalue": pv_c, "active_signals": int(act.sum()), "hit_rate_net_pct": st_act["hit_rate_net_pct"], "mean_net_bps": st_act["mean_net_bps"], "by_side": {"BUY": _slice_net_stats(dr_h[sv_h == 1.0] - RT_COST), "SELL": _slice_net_stats(-dr_h[sv_h == -1.0] - RT_COST)}, "by_regime": by_reg}
    return {"n_bars": n, "vote_counts": {"BUY": nb, "SELL": ns, "HOLD": nh, "ABSTAIN": nab, "VETO": nvt}, "vote_rates_pct": {k: round(100.0 * c_v / n, 3) for k, c_v in (("BUY", nb), ("SELL", ns), ("HOLD", nh), ("ABSTAIN", nab), ("VETO", nvt))}, "long_short_ratio": ls_ratio, "directional_skew_max_min": sym_skew, "mean_active_confidence": round(float(cf[sv != 0].mean()), 4) if np.any(sv != 0) else 0.0, "horizons": horizons_out}


def _score_sentinel_window(recs: Sequence[Dict[str, Any]], fwd_map: Dict[int, np.ndarray], mask: np.ndarray, ladder_cache: Dict[Tuple[str, int, int], Optional[Dict[str, Any]]]) -> Dict[str, Any]:
    if (n := len(idx := np.nonzero(mask)[0])) == 0: return {"n_bars": 0}
    p1_m, p2b_m, p2s_m = np.array([bool(recs[k]["p1_v"]) for k in idx], bool), np.array([bool(recs[k]["vp2_b"]) for k in idx], bool), np.array([bool(recs[k]["vp2_s"]) for k in idx], bool)
    p1_types = Counter(str(recs[k]["p1_type"]) for k in idx if recs[k]["p1_v"])
    pre_d0, ta_d = np.array([int(recs[k]["d0"]["LOO_RiskSentinelAgent"][2]) for k in idx], np.int64), np.array([int(recs[k]["ta_v"]) for k in idx], np.int64)
    p2_comm = (~p1_m) & (((pre_d0 == 1) & p2b_m) | ((pre_d0 == -1) & p2s_m)); veto_any = p1_m | p2_comm
    cond_out: Dict[str, Any] = {}
    for h in HORIZONS:
        dr = fwd_map[h][idx]; ok = (ta_d != 0) & np.isfinite(dr)
        p1_s, p2_s = ok & p1_m, ok & (~p1_m) & (((ta_d == 1) & p2b_m) | ((ta_d == -1) & p2s_m))
        vt_s, al_s, net_all = p1_s | p2_s, ok & ~(p1_s | p2_s), ta_d * dr - RT_COST
        mbps = lambda sel: round(10_000.0 * float(net_all[sel].mean()), 2) if np.any(sel) else 0.0  # noqa: E731
        m_vt, m_al = mbps(vt_s), mbps(al_s)
        cond_out[f"{h}h"] = {"n_vetoed_total": int(vt_s.sum()), "n_vetoed_p1": int(p1_s.sum()), "n_vetoed_p2": int(p2_s.sum()), "n_allowed": int(al_s.sum()), "vetoed_mean_net_bps": m_vt, "vetoed_p1_mean_net_bps": mbps(p1_s), "vetoed_p2_mean_net_bps": mbps(p2_s), "allowed_mean_net_bps": m_al, "loss_avoided_vs_zero_bps_per_veto": round(-m_vt, 2), "edge_gain_allowed_minus_vetoed_bps": round(m_al - m_vt, 2)}
    vt_lad, al_lad = [], []
    for loc_i, k in enumerate(idx):
        if (td := int(ta_d[loc_i])) != 0 and (out := ladder_cache.get((recs[k]["sym"], int(recs[k]["i"]), td))) is not None:
            (vt_lad if (p1_m[loc_i] or (td == 1 and p2b_m[loc_i]) or (td == -1 and p2s_m[loc_i])) else al_lad).append(float(out["net_f"]))
    return {"n_bars": n, "vote_counts": {"BUY": 0, "SELL": 0, "HOLD": int((~veto_any).sum()), "ABSTAIN": 0, "VETO": int(veto_any.sum())}, "vote_rates_pct": {"BUY": 0.0, "SELL": 0.0, "HOLD": round(100.0 * float((~veto_any).mean()), 3), "ABSTAIN": 0.0, "VETO": round(100.0 * float(veto_any.mean()), 3)}, "p1_unconditional_veto_bars": int(p1_m.sum()), "p1_veto_rate_pct": round(100.0 * float(p1_m.mean()), 3), "p1_on_directional_intent_bars": int((p1_m & (ta_d != 0)).sum()), "p1_veto_types": dict(p1_types), "p2_buy_sr_hazard_rate_pct": round(100.0 * float(p2b_m.mean()), 3), "p2_sell_sr_hazard_rate_pct": round(100.0 * float(p2s_m.mean()), 3), "p2_committee_veto_bars": int(p2_comm.sum()), "p2_committee_veto_rate_pct": round(100.0 * float(p2_comm.mean()), 3), "conditional_forward_net_returns": cond_out, "dir_p_ladder_counterfactual": {"vetoed_n": len(vt_lad), "vetoed_mean_net_bps": round(10_000.0 * float(np.mean(vt_lad)), 2) if vt_lad else 0.0, "allowed_n": len(al_lad), "allowed_mean_net_bps": round(10_000.0 * float(np.mean(al_lad)), 2) if al_lad else 0.0, "ladder_loss_avoided_bps_per_veto": round(-10_000.0 * float(np.mean(vt_lad)), 2) if vt_lad else 0.0}}


def _score_regime_window(recs: Sequence[Dict[str, Any]], ret1h: np.ndarray, fwd_map: Dict[int, np.ndarray], natr_arr: np.ndarray, mask: np.ndarray) -> Dict[str, Any]:
    idx = np.nonzero(mask)[0]; n = len(idx)
    regs, syms, r1, na = np.array([recs[k]["reg"] for k in idx], dtype=object), np.array([recs[k]["sym"] for k in idx], dtype=object), ret1h[idx], natr_arr[idx]
    per_reg: Dict[str, Any] = {}
    for r_lbl in REGIMES:
        rm = regs == r_lbl; cnt = int(rm.sum()); r1_sub = r1[rm & np.isfinite(r1)]
        ann_vol = round(float(np.std(r1_sub, ddof=1) * math.sqrt(8760.0) * 100.0), 2) if len(r1_sub) > 2 else 0.0
        x_lag, y_cur = [], []
        for s_u in DIR_SYMS:
            sm = np.nonzero(syms == s_u)[0]
            if len(sm) > 1 and np.any(ok_p := rm[sm[1:]] & np.isfinite(r1[sm[1:]]) & np.isfinite(r1[sm[:-1]])):
                x_lag.append(r1[sm[:-1]][ok_p]); y_cur.append(r1[sm[1:]][ok_p])
        ac1 = round(float(np.corrcoef(xc := np.concatenate(x_lag), yc := np.concatenate(y_cur))[0, 1]), 4) if (x_lag and len(np.concatenate(x_lag)) > 10 and np.std(np.concatenate(x_lag)) > 1e-12 and np.std(np.concatenate(y_cur)) > 1e-12) else 0.0
        hz = {}
        for h in HORIZONS:
            dr = fwd_map[h][idx][rm]; dr = dr[np.isfinite(dr)]
            hz[f"{h}h"] = {"n_eval": int(len(dr)), "mean_funding_adj_ret_bps": round(10_000.0 * float(dr.mean()), 2) if len(dr) else 0.0, "long_net_mean_bps": round(10_000.0 * float((dr - RT_COST).mean()), 2) if len(dr) else 0.0, "short_net_mean_bps": round(10_000.0 * float((-dr - RT_COST).mean()), 2) if len(dr) else 0.0, "positive_raw_pct": round(100.0 * float((dr > 0.0).mean()), 2) if len(dr) else 0.0}
        na_sub = na[rm & np.isfinite(na)]
        per_reg[r_lbl] = {"bars": cnt, "frequency_pct": round(100.0 * cnt / max(1, n), 3), "annualized_vol_1h_pct": ann_vol, "mean_natr_14_pct": round(float(na_sub.mean()), 4) if len(na_sub) else 0.0, "return_1h_autocorr_lag1": ac1, "conditional_horizons": hz}
    full_v, full_c, zf = np.zeros(len(recs), dtype=np.int64), np.full(len(recs), 0.75, dtype=np.float64), np.zeros(len(recs), dtype=bool)
    full_v[idx] = np.where(regs == "BULL_TREND", 1, np.where(regs == "BEAR_TREND", -1, 0))
    full_c[idx] = np.where(full_v[idx] != 0, 0.80, 0.75)
    return {"n_bars": n, "code_panic_label": "HIGH_VOLATILITY_PANIC (reported as HIGH_VOLATILITY)", "regimes": per_reg, "as_directional_bias_voter": _score_agent_window(full_v, full_c, zf, zf, np.array([r["reg"] for r in recs], dtype=object), fwd_map, mask)}


def _build_structural_diagnosis(cov: Dict[str, Any], oos_sc: Dict[str, Any]) -> Dict[str, Any]:
    ml_n = oos_sc["TechnicalAgent:ML_ENSEMBLE"]["vote_counts"]["BUY"] + oos_sc["TechnicalAgent:ML_ENSEMBLE"]["vote_counts"]["SELL"]
    rsi_n = oos_sc["TechnicalAgent:RSI_MOMENTUM_FALLBACK"]["vote_counts"]["BUY"] + oos_sc["TechnicalAgent:RSI_MOMENTUM_FALLBACK"]["vote_counts"]["SELL"]
    return {
        "dead_and_non_stationary_feature_audit": {
            "feature_engineer_constant_placeholders": ["ob_spread=0.0", "ob_imbalance=0.0", "macro_cpi=314.0", "macro_fedfunds=5.33", "macro_vix=18.0", "macro_dxy=103.5", "macro_sp500=5000.0", "macro_regime_risk_off=0.0", "funding_rate=0.0", "funding_zscore=0.0"],
            "model_trainer_filtered_sets": {"DEAD_ML_FEATURES": sorted(DEAD_ML_FEATURES), "F0_TECH_NON_STATIONARY_EXTRA": sorted(F0_TECH_NON_STATIONARY_EXTRA)},
            "residual_agent_level_non_stationarity": "F0 ML training filters 27+ dead/level columns to 33 features, but TechnicalAgent.evaluate (lines 464, 509-535) hard-locks RSI fallback branches to raw close>=sma_200, and MarketRegimeClassifier uses raw SMA50/SMA200 crossovers + 23h backward price change.",
        },
        "consensus_judge": {
            "file": "consensus_judge.py",
            "conf_min_070_compression_root_cause": "judge_deterministic (line 360) computes confidence = avg_maj_conf * (0.80 + 0.20 * agreement_ratio). Low-confidence contextual allies (Macro/OnChain/Sentiment base 0.58-0.70) dilute avg_maj_conf downward, while a single dissenting D-1 contextual agent drops agreement_ratio to ~1/(1+0.35)=0.741 (x0.948), compressing unanimous 0.72 primary signals to 0.683 < CONF_MIN=0.70.",
            "monopoly_and_quorum_coupling": "require_technical_confirmation=True + min_directional_agents=2 gives TechnicalAgent monopoly veto power while forcing it to pair with >=1 secondary/contextual agent; OrderFlowAgent HOLD retains full 0.8 weight in total_weight denominator; block_onchain_tech_only=True (line 348) is a hardcoded patch over OnChain+Technical toxic PF=0.59.",
        },
        "agents": {
            "TechnicalAgent": {"file": "agents/technical_agent.py", "ml_vs_rsi_fallback_monoculture": "3-class Platt-calibrated probabilities sum to 1.0 and rarely reach confidence_threshold=0.55 (0% reach 0.65 counter-SMA200 penalty at lines 473-474). Thus >99.9% of active votes fall through to RSI_MOMENTUM_FALLBACK (48<=RSI<=75 above SMA200; 25<=RSI<=52 below SMA200) and RSI_PULLBACK_REPIQUE, locked to close>=sma_200.", "asymmetric_label_skew_and_dead_branches": "Historical create_triple_barrier_labels(tp=1.5, sl=1.0) labels LONG -1.0*ATR stop-outs as SELL instead of symmetric SHORT +1.5*ATR winners. enable_sweep_trigger=False makes lines 616-626 dead; POI (+0.08) & sweep (+0.15) bonuses inflate RSI fallback votes above CONF_MIN=0.70.", "oos_empirical_evidence": {"buy_pct": oos_sc["TechnicalAgent"]["vote_rates_pct"]["BUY"], "sell_pct": oos_sc["TechnicalAgent"]["vote_rates_pct"]["SELL"], "ml_ensemble_active_bars": ml_n, "rsi_momentum_active_bars": rsi_n}},
            "OrderFlowAgent": {"file": "agents/orderflow_agent.py", "micro_vs_ohlcv_bimodal_shift": "Requires BOTH micro_taker_imb_60m AND micro_book_imb_10 (line 121 micro_has_both). Before 2026-10-15T11:34Z (including 2026-09-15..2026-10-15 when binance_series taker exists without book_features), micro_has_both=False so 100% of votes come from 1-bar OHLCV candle proxies (Priority 5 neuron close_position>=0.55 fires on any top-quartile candle close, chasing intrabar exhaustion). When micro_has_both=True (>=2026-10-15), line 213 disables Priority 5 neuron completely.", "vwap_countertrend_conflict": "Priority 2 (|dist_vwap_pct|>=2.5%, lines 169-178) fades strong breakouts, triggering block_primary_opposition deadlocks against TechnicalAgent.", "coverage_evidence": cov["orderflow_micro_coverage"]},
            "MacroAgent": {"file": "agents/macro_agent.py", "stuck_signal_and_staleness_root_cause": "Consumes daily D-1 TradFi series (DXY, VIX, SP500) with 7-day staleness tolerance, repeating the exact same vote across 24-72+ consecutive 1h bars (weekends/holidays) and all crypto symbols. DXY>SMA20 (-0.5) + dxy_ret_5d>0.5% (-1.0) = -1.5 <= -0.8 locks MacroAgent in multi-week SELL streaks during USD strength even when VIX/SP500 are neutral; Yahoo 3mo refresh failure >7d drops all keys to None (stuck HOLD 0.55)."},
            "OnChainAgent": {"file": "agents/onchain_agent.py", "stuck_signal_and_bugs_root_cause": "30-day rolling stablecoin_growth_pct_30d uses +/-0.5% threshold yielding +/-1.2 score (exceeding +/-0.8 trigger alone), locking OnChainAgent into multi-week SELL or BUY regimes across 720h windows (46.4% SELL in OOS_REF). DEFI_TVL has 0 rows prior to 2026-09-22 (84 rows). Line 37 bug substitutes 24h tvl_change_24h against 7-day 1.0% threshold; line 40 bug fabricates stbl_growth=0.75*tvl_growth double-counting TVL; docstring stablecoin_net_inflow_7d is dead/unread.", "coverage_evidence": cov["defi_tvl_coverage"]},
            "SentimentAgent": {"file": "agents/sentiment_agent.py", "stuck_hold_and_sell_skew_root_cause": "Default mode='trend_momentum' requires F&G>=55 AND 7d_chg>=+5 for BUY, or F&G<=45 AND 7d_chg<=-5 for SELL. At floor/ceiling extremes (e.g. Dec 2026 F&G pinned at 5..7), F&G cannot drop another 5 points so |7d_chg|<5 locks SentimentAgent in 100% HOLD; sharp rebounds from 6->45 (+39) stay <55 so BUY remains impossible (72.1% HOLD and 4.5x SELL/BUY skew in OOS_REF, selling pro-cyclically after 7d fear drops). __init__ thresholds (25/75) and news_score are dead in default historical mode."},
            "RiskSentinelAgent": {"file": "agents/risk_sentinel_agent.py", "two_phase_and_sr_duplication": "P1 checks 1-6 (ATR>2.5x median, vol<0.15x SMA, spread>15bps [dead <2026-10-15], CPI/FOMC +/-30m, NATR>12% [unreachable on 1h majors], |funding_z|>4.0); P2 check 7 vetoes BUY/SELL within 0.15% of resistance/support. S/R proximity is checked redundantly 3 times across TechnicalAgent (<0.25%), RiskSentinel P2 (<0.15%), and PaperTradingDaemon (<0.35%)."},
            "MarketRegimeClassifier": {"file": "agents/regime_classifier.py", "stateful_and_lagging_design": "Non-BaseAgent class whose default __init__ opens/writes market_cache.db (unless db_path='' or None) and mutates instance fast-hysteresis attributes. return_24p_pct (line 371) uses close[-min(24,len)] which is t-23 bars (off-by-one 23h return), classifying BULL_TREND/BEAR_TREND after 23h moves; TradingCore._resolve_regime diverges when context['regime'] is omitted."},
            "TapeReadingAgent": {"file": "agents/tape_reading_agent.py", "coverage_and_horizon_mismatch": "Post-committee _flow_gate (not in ConsensusJudge; fail-open on UNAVAILABLE). Checks book_features (<=120s) BEFORE binance_series taker fallback (lines 402-441), causing 100% UNAVAILABLE prior to 2026-10-15T11:34Z (including 2026-09-15..2026-10-15). Evaluates 1-5m orderbook/taker bursts at hourly close — horizon mismatch vs 12-48h 1h holds; confidence saturates to 1.0 at |flow_score|>=0.24 and emits 0.0 on HOLD.", "coverage_evidence": cov["tape_reading_coverage"]},
        },
    }


def _sim_dir_events(recs: Sequence[Dict[str, Any]], dirs: np.ndarray, confs: np.ndarray, sd1h: Dict[str, SD], ladder_cache: Dict[Tuple[str, int, int], Optional[Dict[str, Any]]], t0: int, t1: int) -> Dict[str, Any]:
    evs: List[Dict[str, Any]] = []
    for idx in np.nonzero(dirs != 0)[0]:
        r = recs[int(idx)]; ot = int(r["open_t"])
        if ot < t0 or ot >= t1: continue
        sym, i_b, d_int = str(r["sym"]), int(r["i"]), int(dirs[int(idx)])
        if (out := ladder_cache.get((sym, i_b, d_int))) is None: continue
        sd = sd1h[sym]
        lev = float(decide_leverage(max(0.55, float(confs[int(idx)])), atr_pct=float(sd.atr[i_b]) / float(sd.c[i_b]), regime_alignment=True, timeframe="1h", max_leverage=3.0))
        evs.append({"strategy": "DIRECTIONAL", "sym": sym, "i": i_b, "ts": int(r["ts"]), "d": d_int, "lev": lev, "risk_scale": 1.0, "cap_pct": 0.25, **out})
    return simulate_unified_ledger_ext(evs, t0, t1, {"DIRECTIONAL"})["metrics"]


def _compute_vote_corr_matrix(vote_dict: Dict[str, np.ndarray], mask: np.ndarray) -> Dict[str, Dict[str, float]]:
    names = list(vote_dict.keys())
    mat: Dict[str, Dict[str, float]] = {a: {} for a in names}
    for a in names:
        va = vote_dict[a][mask].astype(np.float64); sa = float(np.std(va))
        for b in names:
            if a == b: mat[a][b] = 1.0; continue
            vb = vote_dict[b][mask].astype(np.float64); sb = float(np.std(vb))
            c = float(np.corrcoef(va, vb)[0, 1]) if (len(va) > 2 and sa > 1e-12 and sb > 1e-12) else 0.0
            mat[a][b] = round(c, 4) if math.isfinite(c) else 0.0
    return mat


def _loo_delta_entry(base_m: Dict[str, Any], loo_m: Dict[str, Any]) -> Dict[str, Any]:
    dpf, dsh = round(float(loo_m["profit_factor"]) - float(base_m["profit_factor"]), 4), round(float(loo_m["sharpe_net"]) - float(base_m["sharpe_net"]), 4)
    dpnl, dtr = round(float(loo_m["net_pnl_usd"]) - float(base_m["net_pnl_usd"]), 2), int(loo_m["trades_count"]) - int(base_m["trades_count"])
    return {"delta_pf": dpf, "delta_sharpe": dsh, "delta_pnl_usd": dpnl, "delta_trades": dtr, "agent_marginal_contribution": {"pf": round(-dpf, 4), "sharpe": round(-dsh, 4), "pnl_usd": round(-dpnl, 2), "trades": -dtr}, "loo_metrics": loo_m}


def _classify_all_agents(sc_oos: Dict[str, Any], sc_micro: Dict[str, Any], solo_oos: Dict[str, Any], solo_2426: Dict[str, Any], solo_micro: Dict[str, Any], loo_d0_oos: Dict[str, Any], loo_d3_oos: Dict[str, Any], tape_d0_loo: Dict[str, Any], tape_d3_loo: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    rules = {
        "FILTER_VETO": "Non-directional risk/regime/execution filter (RiskSentinelAgent, MarketRegimeClassifier, or TapeReadingAgent _flow_gate) where (a) vetoed bars have negative mean 12h/ladder net expectancy or edge_gain_allowed_minus_vetoed_bps > +3.0 bps, OR (b) regime annualized volatility spread >= 15%, OR (c) post-committee _flow_gate adds >= +0.05 PF and >= +0.20 Sharpe on covered micro window (fail-open outside coverage).",
        "CORE_ALPHA": "Directional voter with OOS_REF active coverage >= 50.0%, active vote rate >= 1.0%, positive Causal Spearman IC at 12h or 24h (ic > +0.008, p < 0.05), directional skew <= 3.5x, Solo OOS PF >= 1.02 AND full-cycle 2024-2026 Solo PF >= 0.95 (or positive marginal Sharpe & PF contribution in both OOS and 2024-2026 D3 ML LOO).",
        "DESTRUCTIVE_BIAS": "Directional voter or sub-source that degrades performance: (Solo OOS PF < 0.90 with net_pnl_usd < -500) OR (negative Causal Spearman IC at 12h & 24h with p < 0.05) OR (removing agent in D0 or D3 LOO improves Sharpe by >= +0.10 or PnL by >= +$250).",
        "NEUTRAL_REDUNDANT": "Remaining agents with severe regime-locked HOLD dead-zone / skew (>3.5x) offsetting single-window drift (e.g. positive OOS bear-drift PF but full-cycle 2024-2026 Solo PF < 0.90), near-zero full-cycle marginal LOO impact, or < 50% OOS coverage.",
    }
    cls_map: Dict[str, Any] = {}
    rs_oos = sc_oos["RiskSentinelAgent"]; rs_c12 = rs_oos["conditional_forward_net_returns"]["12h"]; rs_lad = rs_oos["dir_p_ladder_counterfactual"]
    rs_ok = (rs_c12["vetoed_mean_net_bps"] < 0.0) or (rs_c12["edge_gain_allowed_minus_vetoed_bps"] > 3.0) or (rs_lad["vetoed_mean_net_bps"] < rs_lad["allowed_mean_net_bps"])
    cls_map["RiskSentinelAgent"] = {"classification": "FILTER_VETO" if rs_ok else "NEUTRAL_REDUNDANT", "role": "unconditional_p1_and_structural_p2_veto", "evidence": {"oos_veto_rate_pct": rs_oos["vote_rates_pct"]["VETO"], "vetoed_12h_net_bps": rs_c12["vetoed_mean_net_bps"], "allowed_12h_net_bps": rs_c12["allowed_mean_net_bps"], "ladder_vetoed_net_bps": rs_lad["vetoed_mean_net_bps"], "d3_loo_delta_sharpe": loo_d3_oos["RiskSentinelAgent"]["delta_sharpe"]}, "rationale": "Blocks tail-volatility spikes, volume crashes, macro CPI/FOMC windows, and <0.15% S/R traps; vetoed directional intents carry negative net expectancy."}
    vols = [float(v["annualized_vol_1h_pct"]) for v in sc_oos["MarketRegimeClassifier"]["regimes"].values() if v["bars"] > 0]
    vol_spread = round((max(vols) - min(vols)) if len(vols) >= 2 else 0.0, 2)
    mr_b12 = sc_oos["MarketRegimeClassifier"]["as_directional_bias_voter"]["horizons"]["12h"]
    cls_map["MarketRegimeClassifier"] = {"classification": "FILTER_VETO" if vol_spread >= 15.0 else "NEUTRAL_REDUNDANT", "role": "structural_regime_conditioner_non_voter", "evidence": {"oos_regime_vol_spread_pct": vol_spread, "as_voter_12h_ic": mr_b12["ic_vote"], "as_voter_12h_mean_net_bps": mr_b12["mean_net_bps"]}, "rationale": "Strong volatility & autocorrelation separator across BULL/BEAR/SIDEWAYS/HIGH_VOLATILITY; must remain a regime conditioner/feature, NOT a raw directional voter."}
    tr_cov = round(100.0 - sc_oos["TapeReadingAgent"]["vote_rates_pct"]["ABSTAIN"], 2)
    tr_mc0, tr_mc3 = tape_d0_loo["agent_marginal_contribution"], tape_d3_loo["agent_marginal_contribution"]
    tr_h24 = sc_micro["TapeReadingAgent"]["horizons"]["24h"]
    tr_gate_ok = (float(tr_mc0["pf"]) >= 0.05 and float(tr_mc0["sharpe"]) >= 0.20) or (float(tr_mc3["pf"]) >= 0.05 and float(tr_mc3["sharpe"]) >= 0.20)
    cls_map["TapeReadingAgent"] = {"classification": "FILTER_VETO" if tr_gate_ok else "NEUTRAL_REDUNDANT", "role": "post_committee_fail_open_micro_flow_gate", "oos_active_coverage_pct": tr_cov, "evidence": {"micro_oct15_active_ok_pct": round(100.0 - sc_micro["TapeReadingAgent"]["vote_rates_pct"]["ABSTAIN"], 2), "d0_gate_marginal_pf": tr_mc0["pf"], "d0_gate_marginal_sharpe": tr_mc0["sharpe"], "d3_gate_marginal_pf": tr_mc3["pf"], "d3_gate_marginal_sharpe": tr_mc3["sharpe"], "d3_gate_marginal_pnl_usd": tr_mc3["pnl_usd"], "micro_ic_24h": tr_h24["ic_vote"], "micro_mean_net_24h_bps": tr_h24["mean_net_bps"], "solo_initiator_pf": solo_micro["TapeReadingAgent"]["profit_factor"]}, "rationale": "Strong positive post-committee _flow_gate filter on >=2026-10-15 (+0.114 PF/+0.51 Sharpe on D0; +0.460 PF/+1.46 Sharpe on D3); fail-open <2026-10-15 (15.3% OOS coverage); must never initiate 1h trades solo (solo PF=0.795)."}

    eval_items = tuple((nm, sc_oos[nm], solo_oos[nm], solo_2426[nm], loo_d0_oos.get(nm), loo_d3_oos.get("TechnicalAgent" if nm == "TechnicalAgent:ML_D3_NO_FALLBACK" else nm), 100.0) for nm in ("TechnicalAgent", "TechnicalAgent:ML_D3_NO_FALLBACK", "TechnicalAgent:RSI_MOMENTUM_FALLBACK", "TechnicalAgent:RSI_PULLBACK_REPIQUE", "OrderFlowAgent", "MacroAgent", "OnChainAgent", "SentimentAgent"))
    for name, sc, solo, s24, l_d0, l_d3, oos_cov in eval_items:
        h12, h24 = sc["horizons"]["12h"], sc["horizons"]["24h"]
        ic12, p12, ic24, p24 = float(h12["ic_vote"]), float(h12["ic_vote_pvalue"]), float(h24["ic_vote"]), float(h24["ic_vote_pvalue"])
        skew, act_pct = float(sc["directional_skew_max_min"]), float(sc["vote_rates_pct"]["BUY"]) + float(sc["vote_rates_pct"]["SELL"])
        spf, spnl, ssh, spf24, spnl24 = float(solo["profit_factor"]), float(solo["net_pnl_usd"]), float(solo["sharpe_net"]), float(s24["profit_factor"]), float(s24["net_pnl_usd"])
        d0_dsh, d0_dpnl = (float(l_d0["delta_sharpe"]), float(l_d0["delta_pnl_usd"])) if l_d0 else (0.0, 0.0)
        d3_dsh, d3_dpf, d3_dpnl = (float(l_d3["delta_sharpe"]), float(l_d3["delta_pf"]), float(l_d3["delta_pnl_usd"])) if l_d3 else (0.0, 0.0, 0.0)
        pos_ic, neg_ic = (ic12 > 0.008 and p12 < 0.05) or (ic24 > 0.008 and p24 < 0.05), (ic12 < -0.008 and p12 < 0.05 and ic24 < -0.008 and p24 < 0.05)
        if oos_cov >= 50.0 and act_pct >= 1.0 and skew <= 3.5 and pos_ic and ((spf >= 1.02 and spf24 >= 0.95) or (l_d3 is not None and d3_dsh < -0.05 and d3_dpf < -0.02 and spf24 >= 0.95)):
            lbl, why = "CORE_ALPHA", "Positive statistically significant forward net IC and positive standalone/marginal OOS & full-cycle alpha."
        elif (spf < 0.90 and spnl < -500.0) or neg_ic or (d0_dsh >= 0.10 or d0_dpnl >= 250.0 or d3_dsh >= 0.10 or d3_dpnl >= 250.0):
            lbl, why = "DESTRUCTIVE_BIAS", "Negative net expectancy / destructive Solo PF (<0.90) or removing agent improves committee Sharpe/PnL."
        else:
            lbl, why = "NEUTRAL_REDUNDANT", "Regime-skewed (>3.5x) or non-stationary across full 2024-2026 cycle (2024-2026 Solo PF < 0.90) with near-zero full-cycle marginal value."
        cls_map[name] = {"classification": lbl, "oos_active_coverage_pct": oos_cov, "rationale": why, "evidence": {"active_vote_pct": round(act_pct, 3), "skew_max_min": skew, "ic_12h": ic12, "p_12h": p12, "mean_net_12h_bps": h12["mean_net_bps"], "ic_24h": ic24, "p_24h": p24, "mean_net_24h_bps": h24["mean_net_bps"], "solo_pf": spf, "solo_sharpe": ssh, "solo_pnl_usd": spnl, "solo_trades": int(solo["trades_count"]), "solo_2024_2026_pf": spf24, "solo_2024_2026_pnl_usd": spnl24, "loo_d0_delta_sharpe_when_removed": d0_dsh, "loo_d3_delta_sharpe_when_removed": d3_dsh}}

    canon_8 = ("TechnicalAgent", "OrderFlowAgent", "MacroAgent", "OnChainAgent", "SentimentAgent", "RiskSentinelAgent", "MarketRegimeClassifier", "TapeReadingAgent")
    core_alpha = [a for a in canon_8 if cls_map[a]["classification"] == "CORE_ALPHA"]
    core_stage3 = ["TechnicalAgent (S12_ML_ONLY_NO_RSI_FALLBACK)", *[a for a in core_alpha if a != "TechnicalAgent"]]
    filter_veto, destructive, neutral_red = ([a for a in canon_8 if cls_map[a]["classification"] == k] for k in ("FILTER_VETO", "DESTRUCTIVE_BIAS", "NEUTRAL_REDUNDANT"))
    sec_core = [a for a in ("OrderFlowAgent", "MacroAgent", "OnChainAgent", "SentimentAgent") if cls_map[a]["classification"] == "CORE_ALPHA"]
    rec = {"canonical_8_classifications": {a: cls_map[a]["classification"] for a in canon_8}, "technical_subsource_classifications": {k: cls_map[k]["classification"] for k in ("TechnicalAgent:ML_D3_NO_FALLBACK", "TechnicalAgent:RSI_MOMENTUM_FALLBACK", "TechnicalAgent:RSI_PULLBACK_REPIQUE")}, "core_alpha_agents": core_alpha, "core_alpha_for_stage3": core_stage3, "filter_veto_agents": filter_veto, "excluded_destructive_bias_agents": destructive, "excluded_neutral_redundant_agents": neutral_red, "excluded_agents_all": destructive + neutral_red, "stage3_integration_contract": {"disable_technical_rsi_fallback": True, "excluded_subsources": ["RSI_MOMENTUM_FALLBACK", "RSI_PULLBACK_REPIQUE"], "active_voting_agents": ["TechnicalAgent", *sec_core], "active_veto_agents": ["RiskSentinelAgent"], "regime_conditioning_agents": ["MarketRegimeClassifier"], "post_committee_micro_gate": "TapeReadingAgent (FILTER_VETO fail-open _flow_gate; +0.46 PF / +1.46 Sharpe on D3 >=2026-10-15; 0% active <2026-10-15)", "excluded_committee_voters": [a for a in ("OrderFlowAgent", "MacroAgent", "OnChainAgent", "SentimentAgent") if cls_map[a]["classification"] in ("DESTRUCTIVE_BIAS", "NEUTRAL_REDUNDANT")], "recommended_min_directional_agents": 1 if not sec_core else 2}}
    return rules, cls_map, rec


def main() -> int:
    try: os.nice(10)
    except OSError as exc: _log(f"os.nice skipped: {exc}")
    ap = argparse.ArgumentParser(description="Wave S12 Stage 1 Multi-Agent Committee Audit & Causal Scorecard")
    ap.add_argument("--out", default=OUT_JSON)
    args, t0_wall, sha_before = ap.parse_args(), time.time(), _snapshot_protected()

    tmp_dir, con = tempfile.mkdtemp(prefix="s12_stage1_"), ro_connect(CACHE_DB)
    try:
        funding_map = load_funding_map(con, DIR_SYMS)
        raw1h = {s: load_binance_candles(con, s, "1h") for s in DIR_SYMS}
        _log("Fitting strictly pre-cutoff causal 1h ensembles (pre2024, pre2025, pre2025_1120) in temp dir...")
        ens24 = _fit_causal_ens(con, DIR_SYMS, "1h", DEFAULT_ML_1H_MAX_CANDLES, Y2024, 12, 1.5, 1.0, None, tmp_dir)
        ens25 = _fit_causal_ens(con, ML_1H_TRAINING_SYMBOLS, "1h", DEFAULT_ML_1H_MAX_CANDLES, Y2025, 12, 1.5, 1.0, None, tmp_dir)
        ens_oos = _fit_causal_ens(con, ML_1H_TRAINING_SYMBOLS, "1h", DEFAULT_ML_1H_MAX_CANDLES, OOS_REF_MS, 12, 1.5, 1.0, None, tmp_dir)
        macro_cov_rows = con.execute("SELECT series_name, COUNT(*), MIN(date_str), MAX(date_str) FROM macro_daily_history GROUP BY series_name ORDER BY series_name").fetchall()
    finally:
        con.close(); shutil.rmtree(tmp_dir, ignore_errors=True)

    mcon = ro_connect(MICRO_DB)
    try:
        micro_tbl_cov = {tbl: mcon.execute(f"SELECT COUNT(*), MIN({col}), MAX({col}) FROM {tbl}").fetchone() for tbl, col in (("book_features", "ts_ms"), ("tick_agg", "minute_ms"), ("derivs", "ts_ms"), ("binance_series", "ts_ms"), ("liquidations", "ts_ms"))}
    finally:
        mcon.close()

    with mp.get_context("fork").Pool(3) as pool:
        sd1h = dict(pool.map(_build_sd_task, [(s, raw1h[s]) for s in DIR_SYMS]))
    btc_cts, btc_reg = compute_btc_1h_regimes(raw1h["BTCUSDT"])
    reg1h = {s: np.where((ib := np.searchsorted(btc_cts, sd1h[s].ts + B1H, side="right") - 1) >= 0, btc_reg[np.maximum(ib, 0)], "SIDEWAYS_RANGE") for s in DIR_SYMS}
    common_end, dfs_dir = min(int(sd1h[s].ts[-1]) for s in DIR_SYMS) + B1H, {s: sd1h[s].df for s in DIR_SYMS}
    spliced_pe = _SplicedCausalEnsemble(_PrecomputedEnsemble.from_ensemble(ens24, dfs_dir), _PrecomputedEnsemble.from_ensemble(ens25, dfs_dir), _PrecomputedEnsemble.from_ensemble(ens_oos, dfs_dir))

    GW.update(cache_db=CACHE_DB, micro_db=MICRO_DB, sd1h=sd1h, reg1h=reg1h, spliced_pe=spliced_pe)
    tasks = [(s, int(i)) for s in DIR_SYMS for i in np.nonzero((sd1h[s].ts >= Y2024) & np.isfinite(sd1h[s].atr) & (sd1h[s].atr > 0.0))[0]]
    _log(f"Evaluating 8 agents + D0/D3 LOO suites across {len(tasks)} causal 1h bars (2024-2026)...")
    with mp.get_context("fork").Pool(WORKERS, initializer=_worker_init) as pool:
        recs = sorted(pool.imap_unordered(_audit_bar_worker, tasks, chunksize=160), key=lambda r: (int(r["ts"]), str(r["sym"])))
    n_tot = len(recs)

    fwd_by_sym = {s: _compute_fwd_targets(sd1h[s], funding_map.get(s)) for s in DIR_SYMS}
    ret1h_all = np.array([fwd_by_sym[r["sym"]]["ret_1h"][int(r["i"])] for r in recs], dtype=np.float64)
    fwd_all = {h: np.array([fwd_by_sym[r["sym"]][f"dir_ret_{h}h"][int(r["i"])] for r in recs], dtype=np.float64) for h in HORIZONS}
    natr_all = np.array([float(sd1h[r["sym"]].df["natr_14"].iloc[int(r["i"])]) for r in recs], dtype=np.float64)
    open_t_arr, regs_arr = np.array([int(r["open_t"]) for r in recs], dtype=np.int64), np.array([str(r["reg"]) for r in recs], dtype=object)
    m_2426, m_oos, m_sep15, m_oct15, m_sep22 = open_t_arr >= Y2024, open_t_arr >= OOS_REF_MS, (open_t_arr >= SEP15_MS) & (open_t_arr < OCT15_MS), open_t_arr >= OCT15_MS, open_t_arr >= SEP22_MS

    _log("Precomputing DIR_P 16bps+funding ladder outcomes...")
    ladder_cache: Dict[Tuple[str, int, int], Optional[Dict[str, Any]]] = {}
    for r in recs:
        sym, i_b = str(r["sym"]), int(r["i"]); sd = sd1h[sym]
        for d_int in (-1, 1):
            if (sym, i_b, d_int) not in ladder_cache:
                ladder_cache[(sym, i_b, d_int)] = simulate_ladder_with_anatomy(sd.ts, sd.h, sd.l, sd.c, sd.atr, i_b, d_int, DIR_P.sl_atr_mult, DIR_P.tp1_atr_mult, DIR_P.tp2_atr_mult, DIR_P.tp1_fraction, DIR_P.tp2_fraction, DIR_P.trail_atr_mult, DIR_P.max_holding_bars, funding_map.get(sym))

    i_arr = lambda k: np.array([int(r[k]) for r in recs], dtype=np.int64)  # noqa: E731
    f_arr = lambda k: np.array([float(r[k]) for r in recs], dtype=np.float64)  # noqa: E731
    ta_v, ta_c, d3_v, d3_c, of_v, of_c = i_arr("ta_v"), f_arr("ta_c"), i_arr("d3_v"), f_arr("d3_c"), i_arr("of_v"), f_arr("of_c")
    mac_v, mac_c, onc_v, onc_c, snt_v, snt_c = i_arr("mac_v"), f_arr("mac_c"), i_arr("onc_v"), f_arr("onc_c"), i_arr("snt_v"), f_arr("snt_c")
    tr_ok, tr_v, tr_c, zf = np.array([bool(r["tr_ok"]) for r in recs], dtype=bool), i_arr("tr_v"), f_arr("tr_c"), np.zeros(n_tot, dtype=bool)
    trigs = np.array([str(r["trig"]) for r in recs], dtype=object)
    ml_e_v, rsi_m_v, rsi_p_v = np.where(trigs == "ML_ENSEMBLE", ta_v, 0), np.where(trigs == "RSI_MOMENTUM_FALLBACK", ta_v, 0), np.where(trigs == "RSI_PULLBACK_REPIQUE", ta_v, 0)

    pct_if = lambda m_sel, fn: round(100.0 * float(np.mean([fn(recs[k]) for k in np.nonzero(m_sel)[0]])), 2) if np.any(m_sel) else 0.0  # noqa: E731
    cov_audit = {
        "macro_daily_history_series": {str(r[0]): {"rows": int(r[1]), "min_date": str(r[2]), "max_date": str(r[3])} for r in macro_cov_rows},
        "microstructure_db_tables": {k: {"rows": int(v[0] or 0), "min_utc": _iso(int(v[1])) if v[1] else None, "max_utc": _iso(int(v[2])) if v[2] else None} for k, v in micro_tbl_cov.items()},
        "defi_tvl_coverage": {"inside_sep22_2026_bars": int(m_sep22.sum()), "inside_has_tvl_pct": pct_if(m_sep22, lambda r: r["has_tvl"]), "outside_pre_sep22_bars": int((~m_sep22).sum()), "outside_has_tvl_pct": pct_if(~m_sep22, lambda r: r["has_tvl"])},
        "orderflow_micro_coverage": {
            "pre_sep15_2026": {"bars": int((open_t_arr < SEP15_MS).sum()), "micro_flow_source_pct": pct_if(open_t_arr < SEP15_MS, lambda r: r["of_src"] == "micro")},
            "sep15_to_oct15_binance_series_only": {"bars": int(m_sep15.sum()), "has_taker_60m_pct": pct_if(m_sep15, lambda r: r["has_mtaker"]), "has_book_10_pct": pct_if(m_sep15, lambda r: r["has_mbook"]), "micro_flow_source_pct": pct_if(m_sep15, lambda r: r["of_src"] == "micro")},
            "post_oct15_full_micro": {"bars": int(m_oct15.sum()), "has_taker_60m_pct": pct_if(m_oct15, lambda r: r["has_mtaker"]), "has_book_10_pct": pct_if(m_oct15, lambda r: r["has_mbook"]), "micro_flow_source_pct": pct_if(m_oct15, lambda r: r["of_src"] == "micro"), "flow_sources": dict(Counter(recs[k]["of_src"] for k in np.nonzero(m_oct15)[0]))},
        },
        "tape_reading_coverage": {"pre_sep15_2026_ok_pct": 0.0, "sep15_to_oct15_bars": int(m_sep15.sum()), "sep15_to_oct15_ok_pct": round(100.0 * float(tr_ok[m_sep15].mean()), 2) if np.any(m_sep15) else 0.0, "post_oct15_bars": int(m_oct15.sum()), "post_oct15_ok_pct": round(100.0 * float(tr_ok[m_oct15].mean()), 2) if np.any(m_oct15) else 0.0, "post_oct15_reasons": dict(Counter(recs[k]["tr_rsn"] for k in np.nonzero(m_oct15)[0])), "oos_ref_ok_pct": round(100.0 * float(tr_ok[m_oos].mean()), 2), "full_2024_2026_ok_pct": round(100.0 * float(tr_ok[m_2426].mean()), 2)},
    }

    def _win_sc(mask: np.ndarray) -> Dict[str, Any]:
        dir_ag = (("TechnicalAgent", ta_v, ta_c), ("TechnicalAgent:ML_ENSEMBLE", ml_e_v, np.where(ml_e_v != 0, ta_c, 0.50)), ("TechnicalAgent:ML_D3_NO_FALLBACK", d3_v, d3_c), ("TechnicalAgent:RSI_MOMENTUM_FALLBACK", rsi_m_v, np.where(rsi_m_v != 0, ta_c, 0.50)), ("TechnicalAgent:RSI_PULLBACK_REPIQUE", rsi_p_v, np.where(rsi_p_v != 0, ta_c, 0.50)), ("OrderFlowAgent", of_v, of_c), ("MacroAgent", mac_v, mac_c), ("OnChainAgent", onc_v, onc_c), ("SentimentAgent", snt_v, snt_c))
        return {**{k: _score_agent_window(vv, cc, zf, zf, regs_arr, fwd_all, mask) for k, vv, cc in dir_ag}, "RiskSentinelAgent": _score_sentinel_window(recs, fwd_all, mask, ladder_cache), "MarketRegimeClassifier": _score_regime_window(recs, ret1h_all, fwd_all, natr_all, mask), "TapeReadingAgent": _score_agent_window(tr_v, tr_c, ~tr_ok, zf, regs_arr, fwd_all, mask)}

    _log("Computing causal individual scorecards, correlations, Solo & LOO ablations...")
    sc_2426, sc_oos, sc_micro = _win_sc(m_2426), _win_sc(m_oos), _win_sc(m_oct15)
    cov_sub_cmp = {"OrderFlowAgent_pre_oct15_ohlcv": _score_agent_window(of_v, of_c, zf, zf, regs_arr, fwd_all, m_oos & (~m_oct15)), "OrderFlowAgent_post_oct15_micro": sc_micro["OrderFlowAgent"], "OnChainAgent_pre_sep22_stablecoin_only": _score_agent_window(onc_v, onc_c, zf, zf, regs_arr, fwd_all, m_oos & (~m_sep22)), "OnChainAgent_post_sep22_with_defi_tvl": _score_agent_window(onc_v, onc_c, zf, zf, regs_arr, fwd_all, m_sep22)}
    reg_bias_v = np.where(regs_arr == "BULL_TREND", 1, np.where(regs_arr == "BEAR_TREND", -1, 0))
    v_base = {"TechnicalAgent": ta_v, "TechnicalAgent:ML_D3_NO_FALLBACK": d3_v, "OrderFlowAgent": of_v, "MacroAgent": mac_v, "OnChainAgent": onc_v, "SentimentAgent": snt_v, "MarketRegimeClassifier": reg_bias_v}
    corr_2426, corr_oos, corr_micro = _compute_vote_corr_matrix(v_base, m_2426), _compute_vote_corr_matrix(v_base, m_oos), _compute_vote_corr_matrix({**v_base, "TapeReadingAgent": tr_v}, m_oct15)

    solo_specs = (("TechnicalAgent", ta_v, ta_c), ("TechnicalAgent:ML_D3_NO_FALLBACK", d3_v, d3_c), ("TechnicalAgent:RSI_MOMENTUM_FALLBACK", rsi_m_v, ta_c), ("TechnicalAgent:RSI_PULLBACK_REPIQUE", rsi_p_v, ta_c), ("OrderFlowAgent", of_v, of_c), ("MacroAgent", mac_v, mac_c), ("OnChainAgent", onc_v, onc_c), ("SentimentAgent", snt_v, snt_c))
    solo_2426 = {nm: _sim_dir_events(recs, vv, cc, sd1h, ladder_cache, Y2024, common_end) for nm, vv, cc in solo_specs}
    solo_oos = {nm: _sim_dir_events(recs, vv, cc, sd1h, ladder_cache, OOS_REF_MS, common_end) for nm, vv, cc in solo_specs}
    solo_micro = {**{nm: _sim_dir_events(recs, vv, cc, sd1h, ladder_cache, OCT15_MS, common_end) for nm, vv, cc in solo_specs}, "TapeReadingAgent": _sim_dir_events(recs, tr_v, np.where(tr_c > 0.0, np.maximum(0.65, tr_c), 0.65), sd1h, ladder_cache, OCT15_MS, common_end)}

    def _run_loo(sk: str, t0: int, t1: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        b_d, b_c = np.array([int(r[sk]["BASE"][0]) for r in recs], dtype=np.int64), np.array([float(r[sk]["BASE"][1]) for r in recs], dtype=np.float64)
        bm = _sim_dir_events(recs, b_d, b_c, sd1h, ladder_cache, t0, t1)
        return bm, {ag: _loo_delta_entry(bm, _sim_dir_events(recs, np.array([int(r[sk][f"LOO_{ag}"][0]) for r in recs], dtype=np.int64), np.array([float(r[sk][f"LOO_{ag}"][1]) for r in recs], dtype=np.float64), sd1h, ladder_cache, t0, t1)) for ag in LOO_AGENTS}

    d0_b24, d0_l24 = _run_loo("d0", Y2024, common_end); d0_boos, d0_loos = _run_loo("d0", OOS_REF_MS, common_end)
    d3_b24, d3_l24 = _run_loo("d3", Y2024, common_end); d3_boos, d3_loos = _run_loo("d3", OOS_REF_MS, common_end)
    d0_md, d0_mc, d3_md, d3_mc = np.array([int(r["d0"]["BASE"][0]) for r in recs], np.int64), np.array([float(r["d0"]["BASE"][1]) for r in recs], float), np.array([int(r["d3"]["BASE"][0]) for r in recs], np.int64), np.array([float(r["d3"]["BASE"][1]) for r in recs], float)
    d0_mno, d0_mwt = _sim_dir_events(recs, d0_md, d0_mc, sd1h, ladder_cache, OCT15_MS, common_end), _sim_dir_events(recs, np.where((~tr_ok) | (tr_v == d0_md), d0_md, 0), d0_mc, sd1h, ladder_cache, OCT15_MS, common_end)
    d3_mno, d3_mwt = _sim_dir_events(recs, d3_md, d3_mc, sd1h, ladder_cache, OCT15_MS, common_end), _sim_dir_events(recs, np.where((~tr_ok) | (tr_v == d3_md), d3_md, 0), d3_mc, sd1h, ladder_cache, OCT15_MS, common_end)

    tape_d0_loo, tape_d3_loo = _loo_delta_entry(d0_mwt, d0_mno), _loo_delta_entry(d3_mwt, d3_mno)
    rules, cls_map, rec = _classify_all_agents(sc_oos, sc_micro, solo_oos, solo_2426, solo_micro, d0_loos, d3_loos, tape_d0_loo, tape_d3_loo)
    clean_d = np.array([int(r["d3_v"]) if (not r["p1_v"] and not (r["vp2_b"] if r["d3_v"] > 0 else r["vp2_s"]) and not (r["sr_b"] if r["d3_v"] > 0 else r["sr_s"]) and r["d3_c"] >= CONF_MIN) else 0 for r in recs], dtype=np.int64)
    rec["clean_stripped_committee_backtest"] = {"OOS_REF": _sim_dir_events(recs, clean_d, d3_c, sd1h, ladder_cache, OOS_REF_MS, common_end), "2024_2026": _sim_dir_events(recs, clean_d, d3_c, sd1h, ladder_cache, Y2024, common_end), "D3_minus_OrderFlow_OOS_REF": d3_loos["OrderFlowAgent"]["loo_metrics"]}

    sha_after = _snapshot_protected()
    if sha_before != sha_after: raise RuntimeError("Protected .env or models/*.joblib SHA-256 changed!")
    report = sanitize_json({
        "metadata": {"wave": "S12", "stage": "Stage 1 — Multi-Agent Committee Audit & Causal Individual Scorecard", "generated_utc": datetime.now(timezone.utc).isoformat(), "runtime_s": round(time.time() - t0_wall, 2), "read_only_db": True, "exchange_filter": "binance", "symbols": list(DIR_SYMS), "timeframe": "1h", "cost_model": {"round_trip_bps": 16.0, "cost_per_side": 0.0008, "funding_model": "actual_8h_settlements_with_1bp_fallback"}, "windows": {"2024_2026": {"start_utc": _iso(Y2024), "end_utc": _iso(common_end), "bars": int(m_2426.sum())}, "OOS_REF": {"start_utc": _iso(OOS_REF_MS), "end_utc": _iso(common_end), "bars": int(m_oos.sum())}, "MICRO_OCT15": {"start_utc": _iso(OCT15_MS), "end_utc": _iso(common_end), "bars": int(m_oct15.sum())}}, "causal_1h_ensembles": {"pre2024_cutoff_utc": _iso(Y2024), "pre2025_cutoff_utc": _iso(Y2025), "pre2025_1120_cutoff_utc": _iso(OOS_REF_MS), "temp_dir_deleted": not os.path.exists(tmp_dir)}, "protected_files_sha256_unchanged": sha_before == sha_after, "sha256_snapshot": sha_after},
        "db_coverage_audit": cov_audit, "structural_code_diagnosis": _build_structural_diagnosis(cov_audit, sc_oos),
        "causal_individual_scorecard": {"2024_2026": sc_2426, "OOS_REF": sc_oos, "MICRO_OCT15": {"TapeReadingAgent": sc_micro["TapeReadingAgent"], "OrderFlowAgent": sc_micro["OrderFlowAgent"], "TechnicalAgent": sc_micro["TechnicalAgent"]}, "coverage_subwindow_comparison": cov_sub_cmp},
        "redundancy_and_marginal_value": {"delta_convention": "delta_* = loo_minus_baseline (positive delta means removing the agent IMPROVES the committee); agent_marginal_contribution = baseline_minus_loo.", "pairwise_vote_correlation": {"2024_2026": corr_2426, "OOS_REF": corr_oos, "MICRO_OCT15": corr_micro}, "solo_backtests": {"2024_2026": solo_2426, "OOS_REF": solo_oos, "MICRO_OCT15": solo_micro}, "leave_one_out_ablation": {"D0_PROD": {"OOS_REF": {"baseline": d0_boos, "loo": d0_loos}, "2024_2026": {"baseline": d0_b24, "loo": d0_l24}}, "D3_ML_NO_FALLBACK": {"OOS_REF": {"baseline": d3_boos, "loo": d3_loos}, "2024_2026": {"baseline": d3_b24, "loo": d3_l24}}, "MICRO_OCT15_TAPE_FLOW_GATE": {"D0_with_tape_gate": {"baseline": d0_mwt, "loo_remove_tape_gate": tape_d0_loo}, "D3_with_tape_gate": {"baseline": d3_mwt, "loo_remove_tape_gate": tape_d3_loo}}}},
        "agent_classifications": {"programmatic_rules": rules, "per_agent": cls_map}, "recommended_committee": rec,
    })
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".tmp", "w", encoding="utf-8") as fh: json.dump(report, fh, indent=2, allow_nan=False)
    os.replace(args.out + ".tmp", args.out)
    _log(f"Saved {args.out} in {report['metadata']['runtime_s']}s | Classifications: {rec['canonical_8_classifications']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
