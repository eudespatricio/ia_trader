#!/usr/bin/env python3
"""scripts/eval_s8_wave3_dir_oos.py - Wave S8-3 Track A: zero-leakage causal OOS for DIRECTIONAL_1H (read-only).

Studies (all in-memory; no tracked file, model bundle or trial_log is written):
  A1/A2  isolated counter-rally SELL guard (+ symmetric bull-trap BUY guard) on the RSI fallback, zero new BUY unlocks.
  A3     1h ML threshold decoupling (0.48..0.55) standalone (PURE_*) and inside the full committee (COMM_*), plus the
         TechnicalAgent -> ConsensusJudge confidence flow vs CONF_MIN=0.70.
  WF     3 strictly causal walk-forward folds (2024 / 2025 / 2026) with per-fold retrained models.
"""
from __future__ import annotations

import argparse, glob, inspect, json, multiprocessing as mp, os, shutil, sys, tempfile, textwrap, time, warnings
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

for _k, _v in (("OMP_NUM_THREADS", "2"), ("OPENBLAS_NUM_THREADS", "2"), ("MKL_NUM_THREADS", "2"), ("MALLOC_ARENA_MAX", "2")):
    os.environ.setdefault(_k, _v)

import numpy as np, pandas as pd  # noqa: E402,F401

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import agents.technical_agent as TA_MOD  # noqa: E402
import scripts.eval_s8_wave2_ml_oos as W2  # noqa: E402
from agents.technical_agent import TechnicalAgent  # noqa: E402
from core import TradingCore  # noqa: E402
from learning_tracker import DEFAULT_ML_1H_MAX_CANDLES, ML_1H_TRAINING_SYMBOLS  # noqa: E402
from model_trainer import ModelTrainer, create_triple_barrier_labels  # noqa: E402
from scripts.eval_s8_wave1_oos import CONF_MIN, DEC6_START, DIR_SYMS, IS_START_1H, OOS_START_1H, PILOT_START, _build_sd_task, compute_btc_1h_regimes, load_binance_candles, prior_sharpe_variance_floor, summarize_variant, utc_ms  # noqa: E402
from scripts.majors_s6_sim import B1H, DAY, FastCachedEnricher, _PrecomputedEnsemble, directional_cooldown_fn, directional_outcome, load_funding_map, ro_connect  # noqa: E402
from statistical_rigor import get_prior_trials_count  # noqa: E402

CACHE_DB, MICRO_DB = os.path.join(ROOT, "datasets", "market_cache.db"), os.path.join(ROOT, "datasets", "microstructure.db")
OUT_JSON = os.path.join(ROOT, "datasets", "reports", "s8_wave3_dir_oos_20261210.json")
W2_JSON = os.path.join(ROOT, "datasets", "reports", "s8_wave2_ml_oos_20261210.json")
CHAMP_DIR, WORKERS, THRS = os.path.join(ROOT, "models"), 4, (0.48, 0.50, 0.52, 0.55)
Y2024, Y2025, Y2026 = utc_ms(2024, 1, 1), utc_ms(2025, 1, 1), utc_ms(2026, 1, 1)
H, TPSL = 16, 1.5
GW: Dict[str, Any] = {}
log = lambda msg: print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)  # noqa: E731
tag = lambda t: f"{int(round(t * 100)):03d}"  # noqa: E731


def _cf(v: Any) -> Optional[float]:
    try: fv = float(v)
    except (TypeError, ValueError): return None
    return fv if np.isfinite(fv) else None


# --- In-memory TechnicalAgent wrapper -------------------------------------------------------------------------------
# Why source-patching instead of re-implementing evaluate(): the live method has ~270 lines of structural/POI/S-R
# post-processing; re-implementing it (as Wave 1 did) silently drifts from live. We patch only 7 anchors (asserted
# unique) and verify bit-parity with the untouched live agent before any variant is trusted (parity_check()).
_PATCHES = (
    ("eff_buy_thresh = self.confidence_threshold if (macro_bull is not False) else self.confidence_threshold + 0.10",
     "eff_buy_thresh = self._ml_thr if (macro_bull is not False or not self._pen) else self._ml_thr + 0.10"),
    ("eff_sell_thresh = self.confidence_threshold if (macro_bull is not True) else self.confidence_threshold + 0.10",
     "eff_sell_thresh = self._ml_thr if (macro_bull is not True or not self._pen) else self._ml_thr + 0.10"),
    ("elif macro_bull is not None and rsi_14 is not None:",
     "elif macro_bull is not None and rsi_14 is not None and not (self._nofb and (implicit_ml_buy > 0.0 or implicit_ml_sell > 0.0)):"),
    ("if macro_bull and rsi_val <= 42.0 and vwap_val <= 0.5:",
     "if macro_bull and rsi_val <= 42.0 and vwap_val <= 0.5 and self._ok(1, context, implicit_ml_buy, implicit_ml_sell):"),
    ("elif not macro_bull and rsi_val >= 58.0 and vwap_val >= -0.5:",
     "elif not macro_bull and rsi_val >= 58.0 and vwap_val >= -0.5 and self._ok(-1, context, implicit_ml_buy, implicit_ml_sell):"),
    ("elif macro_bull and 48.0 <= rsi_val <= 75.0:",
     "elif macro_bull and 48.0 <= rsi_val <= 75.0 and self._ok(1, context, implicit_ml_buy, implicit_ml_sell):"),
    ("elif not macro_bull and 25.0 <= rsi_val <= 52.0:",
     "elif not macro_bull and 25.0 <= rsi_val <= 52.0 and self._ok(-1, context, implicit_ml_buy, implicit_ml_sell):"),
)


def _build_patched_evaluate() -> Any:
    src = textwrap.dedent(inspect.getsource(TechnicalAgent.evaluate))
    for old, new in _PATCHES:
        if src.count(old) != 1: raise RuntimeError(f"Patch anchor missing/non-unique in live TechnicalAgent.evaluate: {old!r}")
        src = src.replace(old, new)
    ns: Dict[str, Any] = {}
    exec(compile(src, "<s83_patched_technical_agent>", "exec"), dict(vars(TA_MOD)), ns)  # noqa: S102 - trusted repo source
    return ns["evaluate"]


class RefTechnicalAgent(TechnicalAgent):
    """Exact live agent; only records its last output for the committee confidence diagnostic."""
    def evaluate(self, context: Dict[str, Any]) -> Any:
        s = super().evaluate(context); self._last = (s.direction, float(s.confidence)); return s


class W3TechnicalAgent(TechnicalAgent):
    _patched = staticmethod(_build_patched_evaluate())

    def __init__(self, model: Any, ml_thr: float = 0.55, pen: bool = True, nofb: bool = False,
                 guard_s: bool = False, guard_b: bool = False, gate_ml: bool = False):
        super().__init__(model=model)  # confidence_threshold stays 0.55: downstream S/R neutralisation is untouched
        self._ml_thr, self._pen, self._nofb, self._gs, self._gb, self._gate, self._last = float(ml_thr), pen, nofb, guard_s, guard_b, gate_ml, None

    def _ok(self, side: int, ctx: Dict[str, Any], ib: float, is_: float) -> bool:
        close, sma50, ema21 = (_cf(ctx.get(k)) for k in ("close", "sma_50", "ema_21"))
        reg, trio = str(ctx.get("regime") or "").strip().upper(), (close is not None and sma50 is not None and ema21 is not None)
        if side < 0 and self._gs and (reg == "BULL_TREND" or (trio and close > sma50 and ema21 > sma50)): return False
        if side > 0 and self._gb and (reg == "BEAR_TREND" or (trio and close < sma50 and ema21 < sma50)): return False
        if self._gate and (ib > 0.0 or is_ > 0.0):
            d, o = (ib, is_) if side > 0 else (is_, ib)
            return bool(d > o and d >= 0.42)
        return True

    def evaluate(self, context: Dict[str, Any]) -> Any:
        s = W3TechnicalAgent._patched(self, context); self._last = (s.direction, float(s.confidence)); return s


def make_core(ta: TechnicalAgent) -> TradingCore:
    core = TradingCore(min_consensus_threshold=0.30, technical_agent=ta)
    core.learning_tracker = None
    return core


CHAMP_VARS: Dict[str, Optional[Dict[str, Any]]] = {"D0_BASELINE": None, "A1_SELL_GUARD_ONLY": {"guard_s": True},
                                                   "A2_NO_BULLTRAP_SYMMETRIC": {"guard_s": True, "guard_b": True}}
ML_VARS: Dict[str, Dict[str, Any]] = {f"COMM_ML1H_NOFALLBACK_{tag(t)}_{m}": {"ml_thr": t, "pen": m == "pen", "nofb": True} for t in THRS for m in ("pen", "sym")}
ML_VARS.update({"COMM_ML1H_GATED_RSI": {"ml_thr": 0.55, "guard_s": True, "gate_ml": True}, "COMM_ML1H_GATED_RSI_050": {"ml_thr": 0.50, "guard_s": True, "gate_ml": True}})
PURE_VARS = {f"PURE_ML1H_CAUSAL_{tag(t)}{m}": (t, m) for t in THRS for m in ("", "_A1", "_SMA200")}


def _pool_init() -> None: GW["enr"] = FastCachedEnricher(GW["cache_db"], GW["micro_db"])


def _ctx(enr: Any, sym: str, i: int) -> Dict[str, Any]:
    sd = GW["sd"][sym]
    row = {**sd.df.iloc[i].to_dict(), "symbol": sym, "regime": str(GW["reg"][sym][i])}
    return enr.enrich(sym, row, sd.df.iloc[max(0, i - 199): i + 1], int(sd.ts[i]) + B1H, timeframe="1h")


def _in_wf_refit(ts: int) -> bool: return (Y2024 <= ts < Y2025) or ts >= Y2026


def _w1h(task: Tuple[str, int]) -> Tuple[str, int, Tuple[Any, ...]]:
    sym, i = task; sd = GW["sd"][sym]
    ctx, ts, c, atr = _ctx(GW["enr"], sym, i), int(sd.ts[i]), float(sd.c[i]), float(sd.atr[i])
    for e in GW["ens"].values(): e.set_active_symbol(sym)
    wf, out = _in_wf_refit(ts), []
    for k, core in GW["cores"]:
        if k.startswith("WF:") and not wf: out.append(None); continue
        core.technical_agent._last = None
        s = core.evaluate_market_deterministic(ctx, sym, c, atr, ts)
        out.append((s.direction, float(s.confidence), bool(s.is_vetoed)) + tuple(core.technical_agent._last or ("NA", 0.0)))
    return sym, i, tuple(out)


def parity_check(champ_pe: Any, tasks: List[Tuple[str, int]], n: int = 400) -> Dict[str, Any]:
    enr, ref, pat, a1 = FastCachedEnricher(CACHE_DB, MICRO_DB), RefTechnicalAgent(model=champ_pe), W3TechnicalAgent(champ_pe), W3TechnicalAgent(champ_pe, guard_s=True)
    mism, a1_changed, regs, dirs = 0, 0, Counter(), Counter()
    for j in np.linspace(0, len(tasks) - 1, n).astype(int):
        sym, i = tasks[int(j)]; ctx = _ctx(enr, sym, i); champ_pe.set_active_symbol(sym)
        r, p = ref.evaluate(ctx), pat.evaluate(ctx)
        mism += int(r.direction != p.direction or abs(float(r.confidence) - float(p.confidence)) > 1e-12)
        a1_changed += int(a1.evaluate(ctx).direction != r.direction); regs[str(ctx.get("regime"))] += 1; dirs[r.direction] += 1
    res = {"n_sampled": n, "mismatches_patched_d0_vs_live": mism, "a1_changed_tech_direction": a1_changed, "regime_counts": dict(regs), "live_tech_dir_counts": dict(dirs), "passed": mism == 0}
    if mism: raise RuntimeError(f"Patched D0 TechnicalAgent diverges from live on {mism}/{n} bars: {res}")
    return res


def proba_stats(probs: Dict[str, np.ndarray], labels: Dict[str, np.ndarray], t0: int, t1: int) -> Dict[str, Any]:
    pa_l, pl_l, yl_l = [], [], []
    for sym in DIR_SYMS:
        ts = GW["sd"][sym].ts; m = (ts >= t0) & (ts < t1)
        if not m.any(): continue
        pr, y = probs[sym][m], labels[sym][m]; ok = np.isfinite(y)
        pa_l.append(pr); pl_l.append(pr[ok]); yl_l.append(y[ok].astype(int))
    pa, pl, yl = np.vstack(pa_l), np.vstack(pl_l), np.concatenate(yl_l)
    if not np.all(np.isfinite(pa)): raise ValueError("Non-finite probabilities")
    ll, auc, ece = ModelTrainer._compute_probabilistic_metrics(yl, pl, np.array([0, 1, 2]))
    q = lambda a: {k: round(float(f(a)), 4) for k, f in (("mean", np.mean), ("p50", np.median), ("p95", lambda x: np.percentile(x, 95)), ("p99", lambda x: np.percentile(x, 99)), ("max", np.max))}  # noqa: E731
    mx = float(max(pa[:, 1].max(), pa[:, 2].max()))
    out: Dict[str, Any] = {"n_bars": int(len(pa)), "n_labeled": int(len(yl)), "BUY_class1": q(pa[:, 1]), "SELL_class2": q(pa[:, 2]), "max_dir_prob": round(mx, 4),
                           "caps_below_055": bool(mx < 0.55), "ece": round(float(ece), 6), "log_loss": round(float(ll), 6), "roc_auc_ovr": round(float(auc), 6), "by_threshold": {}}
    for t in THRS:
        b, s = (pa[:, 1] >= t) & (pa[:, 1] > pa[:, 2]), (pa[:, 2] >= t) & (pa[:, 2] > pa[:, 1])
        lb, ls = (pl[:, 1] >= t) & (pl[:, 1] > pl[:, 2]), (pl[:, 2] >= t) & (pl[:, 2] > pl[:, 1])
        nb, ns, la = int(b.sum()), int(s.sum()), lb | ls
        out["by_threshold"][f"{t:.2f}"] = {
            "emitted_buy": nb, "emitted_sell": ns, "active_rate": round((nb + ns) / len(pa), 6),
            "skew_ratio": round(max(nb, ns) / min(nb, ns), 4) if min(nb, ns) > 0 else 999.0,
            "emitted_signals_accuracy": round(float(np.mean(yl[la] == np.where(pl[la, 1] >= pl[la, 2], 1, 2))), 4) if la.any() else 0.0,
            "buy_emitted_acc": round(float(np.mean(yl[lb] == 1)), 4) if lb.any() else 0.0, "sell_emitted_acc": round(float(np.mean(yl[ls] == 2)), 4) if ls.any() else 0.0}
    return out


def pure_cands(probs: Dict[str, np.ndarray], thr: float, mode: str, t0: int, t1: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for sym in DIR_SYMS:
        sd, pr, f = GW["sd"][sym], probs[sym], GW["filt"][sym]
        ok = (sd.ts >= t0) & (sd.ts < t1) & np.isfinite(sd.atr) & (sd.atr > 0.0)
        b, s = ok & (pr[:, 1] >= thr) & (pr[:, 1] > pr[:, 2]), ok & (pr[:, 2] >= thr) & (pr[:, 2] > pr[:, 1])
        if mode == "_A1": s &= ~f["blk_s"]
        elif mode == "_SMA200": b &= f["above200"]; s &= ~f["above200"]
        for i in np.nonzero(b | s)[0]:
            ts = int(sd.ts[i]); out.append({"sym": sym, "i": int(i), "ts": ts, "open_t": ts + B1H, "d": 1 if b[i] else -1})
    return out


def summ(cands: List[Dict[str, Any]], t0: int, t1: int) -> Dict[str, Any]:
    sel = [c for c in cands if t0 <= c["ts"] < t1]
    r = summarize_variant(sel, GW["out_fn"], directional_cooldown_fn, t0, t1, [c for c in sel if c["ts"] >= DEC6_START], False, GW["vt"], GW["nt"])
    nl, ns = r["n_long"], r["n_short"]
    r.update(n=r["n_trades"], n_signals=len(sel), skew=round(max(nl, ns) / min(nl, ns), 4) if min(nl, ns) > 0 else 999.0)
    return r


def comm_diag(rows: List[Tuple[Any, ...]]) -> Dict[str, Any]:
    if not rows: return {"n_bars": 0}
    dr, conf, veto, tdir, tconf = (np.array([r[k] for r in rows]) for k in range(5))
    conf, tconf, veto = conf.astype(float), tconf.astype(float), veto.astype(bool)
    is_dir, t_dir = np.isin(dr, ("BUY", "SELL")) & ~veto, np.isin(tdir, ("BUY", "SELL"))
    qd = lambda a: ({"n": int(len(a)), "p50": round(float(np.median(a)), 4), "p95": round(float(np.percentile(a, 95)), 4), "max": round(float(a.max()), 4)} if len(a) else {"n": 0})  # noqa: E731
    passed = is_dir & (conf >= CONF_MIN)
    return {
        "n_bars": int(len(rows)), "tech_directional_conf": qd(tconf[t_dir]), "tech_dir_conf_le_055": int((t_dir & (tconf <= 0.55)).sum()),
        "committee_directional_conf": qd(conf[is_dir]), "committee_conf_hist": {f"{lo:.2f}-{lo + 0.05:.2f}": int((is_dir & (conf >= lo) & (conf < lo + 0.05)).sum()) for lo in np.arange(0.50, 1.0, 0.05)},
        "n_committee_conf_ge_070": int(passed.sum()),
        "reasons": {"sentinel_veto": int(veto.sum()), "tech_hold_or_na": int((~veto & ~t_dir).sum()),
                    "tech_dir_but_committee_hold": int((~veto & t_dir & ~is_dir).sum()), "committee_dir_conf_lt_070": int((is_dir & (conf < CONF_MIN)).sum()),
                    "pass_conf_ge_070": int(passed.sum()), "pass_with_tech_conf_le_055": int((passed & (tconf <= 0.55)).sum())},
        "pass_tech_conf": qd(tconf[passed]),
    }


def fit(con: Any, cutoff: int) -> Tuple[Any, Dict[str, Any]]:
    t = time.time(); ens, info = W2.fit_causal_candidate_ensemble(con, ML_1H_TRAINING_SYMBOLS, "1h", DEFAULT_ML_1H_MAX_CANDLES, cutoff, H, TPSL, TPSL, None)
    info["fit_s"] = round(time.time() - t, 1); log(f"  fit cutoff={cutoff} -> {info['n_samples']} rows, zero_lookahead={info['zero_lookahead_verified']} ({info['fit_s']}s)")
    if not info["zero_lookahead_verified"]: raise RuntimeError(f"Causal embargo violated: {info}")
    return ens, info


def _pe(ens: Any, probs: Dict[str, np.ndarray]) -> _PrecomputedEnsemble:
    return _PrecomputedEnsemble(ens, {s: {int(t): probs[s][j: j + 1].copy() for j, t in enumerate(GW["sd"][s].ts)} for s in DIR_SYMS})


def _models_fingerprint() -> Dict[str, Tuple[int, float]]:
    return {os.path.basename(p): (os.path.getsize(p), os.path.getmtime(p)) for p in sorted(glob.glob(os.path.join(CHAMP_DIR, "*.joblib")))}


def wf_report(cands_by_fold: Dict[str, List[Dict[str, Any]]], folds: Dict[str, Tuple[int, int]]) -> Dict[str, Any]:
    rep = {y: {k: v for k, v in summ(cands_by_fold[y], *folds[y]).items() if k in ("n", "n_long", "n_short", "pf", "sum_r", "max_dd_pct", "long_pf", "short_pf", "skew", "wr")} for y in folds}
    rep["positive_folds"] = int(sum(1 for y in folds if rep[y]["sum_r"] > 0 and rep[y]["pf"] > 1.0))
    return rep


def defensive_gate(v: Dict[str, Any], d0: Dict[str, Any]) -> Dict[str, Any]:
    o, b = v["OOS"], d0["OOS"]
    ch = {"oos_pf_gt_d0": o["pf"] > b["pf"], "oos_sum_r_gt_d0": o["sum_r"] > b["sum_r"], "oos_short_sum_r_gt_d0": o["short_sum_r"] > b["short_sum_r"],
          "is_pf_gt_d0": v["IS"]["pf"] > d0["IS"]["pf"], "pilot_sum_r_gt_d0": v["Pilot_Recent"]["sum_r"] > d0["Pilot_Recent"]["sum_r"],
          "oos_long_pf_ge_d0_m0005": o["long_pf"] >= b["long_pf"] - 0.005, "oos_long_sum_r_ge_d0_m1": o["long_sum_r"] >= b["long_sum_r"] - 1.0}
    ch = {k: bool(x) for k, x in ch.items()}
    return {"verdict": "GO" if all(ch.values()) else "NO-GO", "checks": ch, "failed_checks": [k for k, x in ch.items() if not x]}


def ml_gate(v: Dict[str, Any], d0: Dict[str, Any], thr: float, pc: Dict[str, Any], pfull: Dict[str, Any], wf: Dict[str, Any]) -> Dict[str, Any]:
    o, k, tc, tf = v["OOS"], f"{thr:.2f}", pc["by_threshold"][f"{thr:.2f}"], pfull["by_threshold"][f"{thr:.2f}"]
    ch = {"oos_pf_ge_105": o["pf"] >= 1.05, "oos_pf_ge_d0_p005": o["pf"] >= d0["OOS"]["pf"] + 0.05, "oos_sum_r_gt_0": o["sum_r"] > 0.0,
          "oos_dd_lt_d0": o["max_dd_pct"] < d0["OOS"]["max_dd_pct"], "skew_le_2_5_causal_signals": tc["skew_ratio"] <= 2.5,
          "active_rate_causal_in_1_45pct": 0.01 <= tc["active_rate"] <= 0.45, "active_rate_full_bundle_in_1_45pct": 0.01 <= tf["active_rate"] <= 0.45,
          "ece_le_0_12_causal": pc["ece"] <= 0.12, "wf_ge_2of3_positive": wf["positive_folds"] >= 2}
    ch = {kk: bool(x) for kk, x in ch.items()}
    return {"threshold": k, "verdict": "GO" if all(ch.values()) else "NO-GO", "checks": ch, "failed_checks": [kk for kk, x in ch.items() if not x],
            "info": {"oos_trade_skew": o["skew"], "full_bundle_signal_skew": tf["skew_ratio"], "causal_active_rate": tc["active_rate"], "full_active_rate": tf["active_rate"]}}


def main() -> int:
    try: os.nice(10)
    except (AttributeError, OSError) as exc: log(f"os.nice unavailable: {exc}")
    ap = argparse.ArgumentParser(description="S8 Wave 3 Track A DIRECTIONAL_1H zero-leakage OOS"); ap.add_argument("--out", default=OUT_JSON)
    args, t_start, fp0 = ap.parse_args(), time.time(), _models_fingerprint()
    tmp_dir = tempfile.mkdtemp(prefix="s83_dir_"); W2.CAND_DIR = tmp_dir  # ModelTrainer makedirs(models_dir): keep it out of the repo
    con = ro_connect(CACHE_DB)
    try:
        funding_map = load_funding_map(con, DIR_SYMS)
        champ, meta_champ = W2.load_ensemble_from_dir(CHAMP_DIR, ("lgbm_model_v1.joblib", "rf_model_v1.joblib"))
        prior_n, (floor_var, s6_var) = max(200, int(get_prior_trials_count())), prior_sharpe_variance_floor()
        raw1h = {s: load_binance_candles(con, s, "1h") for s in DIR_SYMS}
        with mp.get_context("fork").Pool(3) as pool: sd = dict(pool.map(_build_sd_task, list(raw1h.items())))
        cs, ce = max(IS_START_1H, max(int(sd[s].ts[0]) for s in DIR_SYMS)), min(int(sd[s].ts[-1]) for s in DIR_SYMS) + B1H
        btc_cts, btc_reg = compute_btc_1h_regimes(raw1h["BTCUSDT"])
        reg = {s: np.where((ib := np.searchsorted(btc_cts, sd[s].ts + B1H, side="right") - 1) >= 0, btc_reg[np.maximum(ib, 0)], "SIDEWAYS_RANGE") for s in DIR_SYMS}
        GW.update(sd=sd, reg=reg, cache_db=CACHE_DB, micro_db=MICRO_DB)
        filt = {}
        for s in DIR_SYMS:
            f = sd[s].df; c, s50, e21, s200 = (pd.to_numeric(f[k], errors="coerce").to_numpy(float) for k in ("close", "sma_50", "ema_21", "sma_200"))
            with np.errstate(invalid="ignore"): filt[s] = {"blk_s": (reg[s] == "BULL_TREND") | ((c > s50) & (e21 > s50)), "above200": c >= s200}
        GW["filt"] = filt
        log("Fitting causal 1h ensembles (H=16, tp/sl=1.5, cw=None, dir_eq_platt_v1, 33 F0 feats): cutoffs 2024/2025/2026/full...")
        models, fit_info = {}, {}
        for name, cut in (("causal_pre2024", Y2024), ("causal_pre2025", Y2025), ("causal_pre2026", Y2026), ("full_history", ce)):
            models[name], fit_info[name] = fit(con, cut)
    finally:
        con.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)
    log("Precomputing probabilities...")
    P = {"champion": {s: champ.predict_proba(sd[s].df) for s in DIR_SYMS}}
    P.update({n: {s: m.predict_proba(sd[s].df) for s in DIR_SYMS} for n, m in models.items()})
    P["wf_spliced"] = {s: np.where((sd[s].ts < Y2025)[:, None], P["causal_pre2024"][s], np.where((sd[s].ts < Y2026)[:, None], P["causal_pre2025"][s], P["causal_pre2026"][s])) for s in DIR_SYMS}
    labels = {s: np.asarray(create_triple_barrier_labels(sd[s].df, horizon=H, multiple_tp=TPSL, multiple_sl=TPSL), dtype=float) for s in DIR_SYMS}
    wins = {"OOS_2025_2026": (Y2025, ce), "Last_30d": (ce - 30 * DAY, ce), "all_bars": (cs, ce), "Pilot_Recent": (PILOT_START, ce)}
    proba = {m: {w: proba_stats(P[m], labels, *wins[w]) for w in wins} for m in ("causal_pre2025", "full_history")}
    proba["wf_fold_models_on_test"] = {"2024_causal_pre2024": proba_stats(P["causal_pre2024"], labels, Y2024, Y2025), "2026_causal_pre2026": proba_stats(P["causal_pre2026"], labels, Y2026, ce)}
    for m in ("causal_pre2025", "full_history"):
        log(f"  proba {m} OOS: max={proba[m]['OOS_2025_2026']['max_dir_prob']} active@thr={ {k: v['active_rate'] for k, v in proba[m]['OOS_2025_2026']['by_threshold'].items()} }")

    ens = {"champ": _pe(champ, P["champion"]), "c25": _pe(models["causal_pre2025"], P["causal_pre2025"]), "wf": _pe(models["causal_pre2025"], P["wf_spliced"])}
    cores = [(k, make_core(RefTechnicalAgent(model=ens["champ"]) if kw is None else W3TechnicalAgent(ens["champ"], **kw))) for k, kw in CHAMP_VARS.items()]
    cores += [(k, make_core(W3TechnicalAgent(ens["c25"], **kw))) for k, kw in ML_VARS.items()]
    cores += [("WF:" + k, make_core(W3TechnicalAgent(ens["wf"], **kw))) for k, kw in ML_VARS.items()]
    GW.update(ens=ens, cores=cores)
    tasks = [(s, int(i)) for s in DIR_SYMS for i in np.nonzero((sd[s].ts >= cs) & (sd[s].ts < ce) & np.isfinite(sd[s].atr) & (sd[s].atr > 0.0))[0]]
    parity = parity_check(ens["champ"], tasks)
    log(f"Parity patched-D0 vs live TechnicalAgent OK: {parity}")
    keys = [k for k, _ in cores]
    sc: Dict[str, List[Dict[str, Any]]] = {k: [] for k in keys}
    diag_rows: Dict[str, List[Tuple[Any, ...]]] = {k: [] for k in keys if not k.startswith("WF:")}
    log(f"Committee pass: {len(tasks)} bars x {len(keys)} cores (WF cores only on 2024 & 2026+)...")
    t_pool = time.time()
    with mp.get_context("fork").Pool(WORKERS, initializer=_pool_init) as pool:
        for n_done, (sym, i, res) in enumerate(pool.imap_unordered(_w1h, tasks, chunksize=64), 1):
            ts = int(sd[sym].ts[i])
            for k, r in zip(keys, res):
                if r is None: continue
                if ts >= Y2025 and k in diag_rows: diag_rows[k].append(r)
                if not r[2] and r[0] in ("BUY", "SELL") and r[1] >= CONF_MIN:
                    sc[k].append({"sym": sym, "i": i, "ts": ts, "open_t": ts + B1H, "d": 1 if r[0] == "BUY" else -1})
            if n_done % 20000 == 0: log(f"  {n_done}/{len(tasks)} ({time.time() - t_pool:.0f}s)")
    pure_c25 = {v: pure_cands(P["causal_pre2025"], t, m, cs, ce) for v, (t, m) in PURE_VARS.items()}
    pure_wf = {v: pure_cands(P["wf_spliced"], t, m, Y2024, ce) for v, (t, m) in PURE_VARS.items()}

    dc: Dict[Tuple[str, int, int], Any] = {}
    GW["out_fn"] = lambda c: dc.setdefault((c["sym"], c["i"], c["d"]), directional_outcome(sd[c["sym"]], c["i"], c["d"], funding_map.get(c["sym"])))
    main_vars = {**{k: sc[k] for k in keys if not k.startswith("WF:")}, **pure_c25}
    GW["nt"] = prior_n + len(main_vars)
    GW["vt"] = W2._var_trials_for([[c for c in v if c["ts"] >= Y2025] for v in main_vars.values()], GW["out_fn"], directional_cooldown_fn, Y2025, ce, False, floor_var)
    pwin = {"IS": (cs, Y2025), "OOS": (Y2025, ce), "Pilot_Recent": (PILOT_START, ce), "Dec_6_10": (DEC6_START, ce)}
    port = {v: {w: summ(cands, *pwin[w]) for w in pwin} for v, cands in main_vars.items()}
    folds = {"2024": (Y2024, Y2025), "2025": (Y2025, Y2026), "2026": (Y2026, ce)}
    wf: Dict[str, Any] = {k: wf_report({y: sc[k] for y in folds}, folds) for k in CHAMP_VARS}
    for k in ML_VARS: wf[k] = wf_report({"2024": sc["WF:" + k], "2025": sc[k], "2026": sc["WF:" + k]}, folds)
    for v in PURE_VARS: wf[v] = wf_report({y: pure_wf[v] for y in folds}, folds)

    d0 = port["D0_BASELINE"]
    g_ml = {v: ml_gate(port[v], d0, (ML_VARS[v]["ml_thr"] if v in ML_VARS else PURE_VARS[v][0]), proba["causal_pre2025"]["OOS_2025_2026"], proba["full_history"]["OOS_2025_2026"], wf[v])
            for v in (*ML_VARS, *PURE_VARS)}
    go_ml = [v for v, g in g_ml.items() if g["verdict"] == "GO"]
    best = max(go_ml or list(g_ml), key=lambda v: port[v]["OOS"]["sum_r"])
    gates = {"A1_SELL_GUARD_ONLY": defensive_gate(port["A1_SELL_GUARD_ONLY"], d0), "A2_NO_BULLTRAP_SYMMETRIC": defensive_gate(port["A2_NO_BULLTRAP_SYMMETRIC"], d0),
             "ML1H_DECOUPLED": {"verdict": "GO" if go_ml else "NO-GO", "passing_variants": go_ml, "selected_or_best_oos_sum_r": best, "per_variant": g_ml}}
    w2_ref = None
    if os.path.exists(W2_JSON):
        with open(W2_JSON, encoding="utf-8") as fh: w2_ref = json.load(fh)["track_1h_directional"]["portfolio_variants"].get("PURE_ML1H_CAUSAL_055", {}).get("OOS")
    fp1 = _models_fingerprint()
    report = W2._clean_json({
        "metadata": {
            "generated_utc": datetime.now(timezone.utc).isoformat(), "runtime_s": round(time.time() - t_start, 2), "read_only_db": True, "workers": WORKERS,
            "aligned_calendar": {"is_start_ms": cs, "oos_start_ms": Y2025, "pilot_start_ms": PILOT_START, "dec6_start_ms": DEC6_START, "end_ms": ce},
            "prior_trials_n": prior_n, "n_trials_used": GW["nt"], "var_trials": GW["vt"], "prior_s6_s7_sharpe_var": round(s6_var, 4), "conf_min": CONF_MIN,
            "champion_1h_bundle": meta_champ, "causal_fit_manifests": fit_info, "tmp_models_dir_removed": not os.path.exists(tmp_dir),
            "models_dir_unchanged": fp0 == fp1, "parity_patched_vs_live_technical_agent": parity,
            "disk_candidate_bundle_status": "models_s82_candidate/ absent on disk; full-history bundle refit in memory with identical recipe (cutoff=end_ms)",
            "notes": ["D0/A1/A2 use the live champion (trained 2026-11-29 on all history): their IS/OOS/WF are not leakage-free w.r.t. the model, only the rules are causal.",
                      "COMM_ML1H_* / PURE_* IS rows use the pre-2025 model in-sample; only OOS/Pilot/Dec and WF rows are zero-leakage.",
                      "WF 2024/2026 rows of ML variants use models refit with cutoffs 2024-01-01 / 2026-01-01; 2025 uses the pre-2025 model.",
                      "COMM_ML1H_* keep TechnicalAgent.confidence_threshold=0.55 for downstream S/R neutralisation; only the ML emission threshold changes.",
                      "full_history proba rows on OOS/all_bars are in-sample (activity/cap diagnostic only)."]},
        "proba_and_calibration": proba, "portfolio_variants": port, "walk_forward": wf,
        "committee_confidence_diag_oos": {k: comm_diag(v) for k, v in diag_rows.items()},
        "committee_confidence_mechanics": "ConsensusJudge conf = min(0.99, max(0.51, wavg_conf(majority agents) * (0.80 + 0.20*agreement))); "
                                          "a TechnicalAgent ML vote at 0.48..0.55 needs co-voters (OrderFlow/contextual) averaging well above 0.85 to reach CONF_MIN=0.70.",
        "wave2_reference_PURE_ML1H_CAUSAL_055_OOS": w2_ref, "gates": gates,
        "summary_verdicts": {k: g["verdict"] for k, g in gates.items()},
    })
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".tmp", "w", encoding="utf-8") as fh: json.dump(report, fh, indent=2, allow_nan=False)
    os.replace(args.out + ".tmp", args.out)
    log(f"Saved {args.out} in {report['metadata']['runtime_s']}s | {report['summary_verdicts']} | models_unchanged={fp0 == fp1}")
    return 0


if __name__ == "__main__": raise SystemExit(main())
