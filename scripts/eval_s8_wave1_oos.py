#!/usr/bin/env python3
"""scripts/eval_s8_wave1_oos.py - Stage 1 Zero-Leakage Causal IS/OOS Validator (Wave 1)."""
from __future__ import annotations

import argparse, json, multiprocessing as mp, os, sys, time, warnings
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import joblib, numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

from agents.base_agent import AgentSignal  # noqa: E402
from agents.orderflow_agent import OrderFlowAgent, _safe_finite_float  # noqa: E402
from agents.technical_agent import TechnicalAgent, _DefaultMLEnsemble, _disable_estimator_parallelism  # noqa: E402
from consensus_judge import ConsensusJudge  # noqa: E402
from core import TradingCore  # noqa: E402
from scripts.majors_s6_sim import (  # noqa: E402
    B15, B1H, DAY, FastCachedEnricher, SD, _PrecomputedEnsemble, _pf_of, build_sd,
    directional_cooldown_fn, directional_outcome, load_funding_map, ro_connect,
    sanitize_json, scalp_cooldown_fn, scalp_outcome, simulate_portfolio_with_caps,
)
from statistical_rigor import get_prior_trials_count  # noqa: E402

CACHE_DB, MICRO_DB = os.path.join(ROOT, "datasets", "market_cache.db"), os.path.join(ROOT, "datasets", "microstructure.db")
TRIAL_LOG_CSV, OUT_JSON = os.path.join(ROOT, "datasets", "reports", "trial_log.csv"), os.path.join(ROOT, "datasets", "reports", "s8_wave1_oos_20261210.json")
DIR_SYMS, SCALP_SYMS = ("BTCUSDT", "ETHUSDT", "SOLUSDT"), ("BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "LINKUSDT", "NEARUSDT")
SYM_ORDER: Dict[str, int] = {"ETHUSDT": 0, "SOLUSDT": 1, "BTCUSDT": 2, "LINKUSDT": 3, "NEARUSDT": 4, "DOGEUSDT": 5}
CONF_MIN, CORR_CAP, WORKERS = 0.70, 2, 6
utc_ms = lambda y, m, d: int(datetime(y, m, d, tzinfo=timezone.utc).timestamp() * 1000)  # noqa: E731
IS_START_1H, OOS_START_1H, PILOT_START, DEC6_START = utc_ms(2022, 1, 1), utc_ms(2025, 1, 1), utc_ms(2026, 11, 20), utc_ms(2026, 12, 6)
G: Dict[str, Any] = {}
log = lambda msg: print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)  # noqa: E731


def load_binance_candles(con: Any, sym: str, tf: str) -> pd.DataFrame:
    rows = con.execute("SELECT timestamp, open, high, low, close, volume FROM candles WHERE symbol=? AND timeframe=? AND exchange='binance' ORDER BY timestamp ASC", (sym, tf)).fetchall()
    cols = ["timestamp", "open", "high", "low", "close", "volume"]
    if not rows: return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows, columns=cols).drop_duplicates("timestamp", keep="first").sort_values("timestamp").reset_index(drop=True)
    return df.iloc[:-1].reset_index(drop=True) if len(df) > 1 else df


def _build_sd_task(args: Tuple[str, pd.DataFrame]) -> Tuple[str, SD]: return args[0], build_sd(args[0], args[1])


def load_joblib_ensemble(paths: Sequence[str]) -> _DefaultMLEnsemble:
    pairs = []
    for rel in paths:
        b = joblib.load(os.path.join(ROOT, rel))
        pairs.append((_disable_estimator_parallelism(b["model"]), list(b.get("feature_names") or b.get("features") or [])))
    return _DefaultMLEnsemble(models_with_features=pairs)


def compute_btc_1h_regimes(raw_btc: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Causal vectorized parity with MarketRegimeClassifier.classify_from_df (df_15m=None)."""
    c, h, l = raw_btc["close"].astype(float), raw_btc["high"].astype(float), raw_btc["low"].astype(float)
    sma20, sma50, sma200 = (c.rolling(w, min_periods=m).mean().to_numpy() for w, m in ((20, 5), (50, 10), (200, 200)))
    d = c.diff()
    g, ls = d.where(d > 0, 0).rolling(14, min_periods=5).mean().to_numpy(), (-d.where(d < 0, 0)).rolling(14, min_periods=5).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = 100.0 - (100.0 / (1.0 + np.where(ls == 0, np.nan, g / ls)))
    rsi = np.where(np.isnan(rsi), np.where((ls == 0) & (g > 0), 100.0, 50.0), rsi)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr14, atr50 = tr.rolling(14, min_periods=5).mean().to_numpy(), tr.rolling(50, min_periods=10).mean().to_numpy()
    ca = c.to_numpy()
    n, ib = len(ca), np.maximum(0, np.arange(len(ca)) - 23)
    ret24 = ((ca - ca[ib]) / np.maximum(ca[ib], 1e-12)) * 100.0
    reg = np.full(n, "SIDEWAYS_RANGE", dtype=object)
    has200 = (np.arange(n) >= 199) & np.isfinite(sma200) & (sma200 > 0.0)
    d200 = np.where(has200, (ca - sma200) / np.where(has200, sma200, 1.0), 0.0)
    bull = ((ca > sma50) & ((sma20 > sma50) | (has200 & (ca > sma200))) & (rsi >= 50.0) & (ret24 >= 1.5)) | (has200 & (ca > sma50) & (sma50 > sma200) & (d200 >= 0.015) & (rsi >= 48.0) & (ret24 >= -1.0))
    bear = ((ca < sma50) & ((sma20 < sma50) | (has200 & (ca < sma200))) & (rsi <= 50.0) & (ret24 <= -1.5)) | (has200 & (ca < sma50) & (sma50 < sma200) & (d200 <= -0.015) & (rsi <= 52.0) & (ret24 <= 1.0))
    panic = (np.where(atr50 > 0, atr14 / atr50, 1.0) >= 2.2) | (ret24 <= -12.0)
    reg[19:] = np.where(panic[19:], "HIGH_VOLATILITY_PANIC", np.where(bull[19:], "BULL_TREND", np.where(bear[19:], "BEAR_TREND", "SIDEWAYS_RANGE")))
    return raw_btc["timestamp"].to_numpy(np.int64) + B1H, reg


def align_h1_context(sd15: SD, raw1h: pd.DataFrame, btc_cts: np.ndarray, btc_reg: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    c1 = raw1h["close"].astype(float)
    d200 = ((c1 - (s200 := c1.rolling(200, min_periods=200).mean())) / s200).to_numpy(float)
    d50 = ((c1 - (s50 := c1.rolling(50, min_periods=50).mean())) / s50).to_numpy(float)
    tgt = sd15.ts + B15
    i1, ib = np.searchsorted(raw1h["timestamp"].to_numpy(np.int64) + B1H, tgt, side="right") - 1, np.searchsorted(btc_cts, tgt, side="right") - 1
    return np.where(i1 >= 0, d200[np.maximum(i1, 0)], np.nan), np.where(i1 >= 0, d50[np.maximum(i1, 0)], np.nan), np.where(ib >= 0, btc_reg[np.maximum(ib, 0)], "SIDEWAYS_RANGE")


class _Override15mModel:
    """Routes ml_override_proba_buy/sell into TechnicalAgent implicit_ml_buy/sell."""
    models_with_features = [(None, ["ml_override_proba_buy", "ml_override_proba_sell"])]
    models, feature_names, classes_ = [None], ["ml_override_proba_buy", "ml_override_proba_sell"], np.array([0, 1, 2])

    @staticmethod
    def predict_proba(ctx: Dict[str, Any]) -> np.ndarray:
        pb, ps = float(ctx.get("ml_override_proba_buy", 0.0) or 0.0), float(ctx.get("ml_override_proba_sell", 0.0) or 0.0)
        return np.array([[max(0.0, 1.0 - pb - ps), pb, ps]], dtype=float)


def _cf(v: Any) -> Optional[float]:
    try:
        fv = float(v); return fv if (v is not None and np.isfinite(fv)) else None
    except (TypeError, ValueError):
        return None


class Wave1TechnicalAgent(TechnicalAgent):
    """In-memory D1 symmetric regime guard wrapper (preserves disk agents/ untouched)."""
    def __init__(self, regime_guard: bool = False, **kwargs: Any):
        super().__init__(**kwargs)
        self.regime_guard = bool(regime_guard)

    def evaluate(self, context: Dict[str, Any]) -> AgentSignal:
        if not self.regime_guard: return super().evaluate(context)
        imp_b, imp_s = 0.0, 0.0
        if self.model is not None:
            try: pr = self.model.predict_proba(context)[0]; imp_b, imp_s = float(pr[1]), float(pr[2])
            except Exception: imp_b, imp_s = 0.0, 0.0
        close, sma200, d200, rsi, sma50, ema21, vwap = (_cf(context.get(k)) for k in ("close", "sma_200", "dist_sma_200", "rsi_14", "sma_50", "ema_21", "dist_vwap_pct"))
        regime = str(context.get("regime") or "").strip().upper()
        mb = (close >= sma200) if (close is not None and sma200 is not None) else ((d200 >= 0.0) if d200 is not None else None)
        eff_b = self.confidence_threshold if (mb is not False or regime == "BULL_TREND") else self.confidence_threshold + 0.10
        eff_s = self.confidence_threshold if (mb is not True or regime == "BEAR_TREND") else self.confidence_threshold + 0.10
        direction, confidence, pb, ps = "HOLD", max(imp_b, imp_s, 1.0 - imp_b - imp_s), 0.0, 0.0
        if imp_b >= eff_b and imp_b > imp_s: pb, ps, direction, confidence = imp_b, imp_s, "BUY", imp_b
        elif imp_s >= eff_s and imp_s > imp_b: pb, ps, direction, confidence = imp_b, imp_s, "SELL", imp_s
        elif mb is not None and rsi is not None:
            pb, ps, vw = imp_b, imp_s, (float(vwap) if vwap is not None else 0.0)
            blk_s = (regime == "BULL_TREND") or (close is not None and sma50 is not None and ema21 is not None and close > sma50 and ema21 > sma50)
            blk_b = (regime == "BEAR_TREND") or (close is not None and sma50 is not None and ema21 is not None and close < sma50 and ema21 < sma50)
            mid_b = (regime == "BULL_TREND" and close is not None and ema21 is not None and sma50 is not None and close > ema21 > sma50 and 50.0 <= rsi <= 72.0)
            mid_s = (regime == "BEAR_TREND" and close is not None and ema21 is not None and sma50 is not None and close < ema21 < sma50 and 28.0 <= rsi <= 50.0)
            if mb and rsi <= 42.0 and vw <= 0.5 and not blk_b: direction, confidence = "BUY", min(0.88, 0.60 + (45.0 - rsi) * 0.01)
            elif (not mb) and rsi >= 58.0 and vw >= -0.5 and not blk_s: direction, confidence = "SELL", min(0.88, 0.60 + (rsi - 55.0) * 0.01)
            elif (mb and 48.0 <= rsi <= 75.0) or mid_b: direction, confidence = "BUY", min(0.84, 0.62 + (rsi - 48.0) * 0.008)
            elif ((not mb) and 25.0 <= rsi <= 52.0 and not (mb and rsi > 75.0)) or mid_s: direction, confidence = "SELL", min(0.84, 0.62 + (52.0 - rsi) * 0.008)
            else: direction, confidence = "HOLD", 0.55
            if direction == "BUY" and imp_b > imp_s and imp_b >= 0.35: confidence = min(0.92, confidence + (imp_b - 0.35) * 0.25)
            elif direction == "SELL" and imp_s > imp_b and imp_s >= 0.35: confidence = min(0.92, confidence + (imp_s - 0.35) * 0.25)
        sw_b, sw_s, poi_b, poi_s = (bool(context.get(k, 0)) for k in ("liquidity_sweep_bull", "liquidity_sweep_bear", "at_bullish_poi", "at_bearish_poi"))
        d_sup, d_res, n_bsl, n_ssl = (_cf(context.get(k)) for k in ("dist_support_pct", "dist_resistance_pct", "nearest_bsl", "nearest_ssl"))
        if direction == "BUY":
            if sw_b or poi_b: confidence = min(0.98, confidence + (0.15 if sw_b else 0.08))
            if d_res is not None and 0.0 < d_res < 0.25 and (n_bsl is None or n_bsl > 0.0) and not sw_b:
                confidence = max(0.40, confidence - 0.20); direction = "HOLD" if confidence < self.confidence_threshold else direction
        elif direction == "SELL":
            if sw_s or poi_s: confidence = min(0.98, confidence + (0.15 if sw_s else 0.08))
            if d_sup is not None and 0.0 < d_sup < 0.25 and (n_ssl is None or n_ssl > 0.0) and not sw_s:
                confidence = max(0.40, confidence - 0.20); direction = "HOLD" if confidence < self.confidence_threshold else direction
        return AgentSignal(self.name, direction, confidence, self.weight, "Wave1", is_veto=False, metrics={"proba_buy": pb, "proba_sell": ps, "macro_bull": mb}, timestamp=context.get("timestamp"))


class Wave1OrderFlowAgent(OrderFlowAgent):
    """In-memory D2 symmetric VWAP guard wrapper."""
    def __init__(self, vwap_guard: bool = False, **kwargs: Any):
        super().__init__(**kwargs); self.vwap_guard = bool(vwap_guard)

    def evaluate(self, context: Dict[str, Any]) -> AgentSignal:
        sig = super().evaluate(context)
        if not self.vwap_guard or sig.metrics.get("flow_source") != "vwap": return sig
        regime, t60 = str(context.get("regime") or "").strip().upper(), _safe_finite_float(context.get("micro_taker_imb_60m"))
        if not ((sig.direction == "SELL" and (regime == "BULL_TREND" or (t60 is not None and t60 > 0.05))) or (sig.direction == "BUY" and (regime == "BEAR_TREND" or (t60 is not None and t60 < -0.05)))):
            return sig
        sig2 = super().evaluate({k: v for k, v in context.items() if k != "dist_vwap_pct"})
        if "dist_vwap_pct" in sig.metrics: sig2.metrics["dist_vwap_pct"] = sig.metrics["dist_vwap_pct"]
        return sig2


class Wave1ConsensusJudge(ConsensusJudge):
    """In-memory D3 symmetric primary agreement floor wrapper."""
    def __init__(self, floor_primary: bool = False, **kwargs: Any):
        super().__init__(**kwargs); self.floor_primary = bool(floor_primary)

    def _resolve_directional_side(self, *, target_dir: str, opposite_dir: str, maj_entries: List[Tuple[AgentSignal, float]],
                                  weighted_entries: List[Tuple[AgentSignal, float]], norm_score: float,
                                  tech_sig: Optional[AgentSignal], flow_sig: Optional[AgentSignal]) -> Tuple[str, float, str]:
        d, conf, summ = super()._resolve_directional_side(target_dir=target_dir, opposite_dir=opposite_dir, maj_entries=maj_entries, weighted_entries=weighted_entries, norm_score=norm_score, tech_sig=tech_sig, flow_sig=flow_sig)
        if self.floor_primary and d == target_dir and tech_sig and flow_sig and tech_sig.direction == target_dir and flow_sig.direction == target_dir:
            maj_w, act_w = sum(w for _, w in maj_entries), sum(w for s, w in weighted_entries if s.direction in ("BUY", "SELL"))
            avg_c = sum(w * s.confidence for s, w in maj_entries) / maj_w if maj_w > 0.0 else abs(norm_score)
            conf = min(0.99, max(0.51, avg_c * (0.80 + 0.20 * max(maj_w / act_w if act_w > 0.0 else 1.0, 0.90))))
        return d, conf, summ


def make_core(tech_model: Any, regime_guard: bool = False, vwap_guard: bool = False, floor_primary: bool = False) -> TradingCore:
    core = TradingCore(min_consensus_threshold=0.30, technical_agent=Wave1TechnicalAgent(regime_guard=regime_guard, model=tech_model))
    core.orderflow_agent, core.consensus_judge = Wave1OrderFlowAgent(vwap_guard=vwap_guard), Wave1ConsensusJudge(floor_primary=floor_primary, min_consensus_threshold=0.30)
    core.agents = [core.risk_sentinel, core.technical_agent, core.orderflow_agent, core.sentiment_agent, core.macro_agent, core.onchain_agent]
    core.learning_tracker = None
    return core


def _pool_init() -> None: G["enr"] = FastCachedEnricher(G["cache_db"], G["micro_db"])


def _study_a_worker(task: Tuple[str, int]) -> Tuple[str, int, Tuple[Tuple[str, float, bool], ...]]:
    sym, i = task
    sd = G["sd1h"][sym]
    row = {**sd.df.iloc[i].to_dict(), "regime": str(G["btc_reg_1h"][sym][i])}
    ctx = G["enr"].enrich(sym, row, sd.df.iloc[max(0, i - 199) : i + 1], int(sd.ts[i]) + B1H, timeframe="1h")
    G["ens_1h"].set_active_symbol(sym)
    c, atr, ts = float(sd.c[i]), float(sd.atr[i]), int(sd.ts[i])
    return sym, i, tuple((s.direction, float(s.confidence), bool(s.is_vetoed)) for s in (
        G["cores_a"][k].evaluate_market_deterministic(ctx, sym, c, atr, ts) for k in ("D0", "D1", "D2", "D3")))


def _study_b_worker(task: Tuple[str, int, float, float]) -> Tuple[str, int, Tuple[str, float, bool], Tuple[str, float, bool]]:
    sym, i, pb, ps = task
    sd = G["sd15"][sym]
    ctx = G["enr"].enrich(sym, sd.df.iloc[i], sd.df.iloc[max(0, i - 199) : i + 1], int(sd.ts[i]) + B15, timeframe="15m")
    G["ens_1h_15m"].set_active_symbol(sym)
    c, atr, ts = float(sd.c[i]), float(sd.atr[i]), int(sd.ts[i])
    s0 = G["core_s0"].evaluate_market_deterministic(ctx, sym, c, atr, ts)
    s1 = G["core_s1"].evaluate_market_deterministic({**ctx, "ml_override_proba_buy": pb, "ml_override_proba_sell": ps}, sym, c, atr, ts)
    return sym, i, (s0.direction, float(s0.confidence), bool(s0.is_vetoed)), (s1.direction, float(s1.confidence), bool(s1.is_vetoed))


def prior_sharpe_variance_floor() -> Tuple[float, float]:
    if not os.path.exists(TRIAL_LOG_CSV): return 0.25, 0.25
    df = pd.read_csv(TRIAL_LOG_CSV)
    sr = pd.to_numeric(df[df["phase"].astype(str).str.contains("S6|T|S7", na=False)]["sharpe_ratio"], errors="coerce").dropna().to_numpy(float)
    return 0.25, (float(np.var(sr, ddof=1)) if len(sr) > 1 else 1.0)


def summarize_variant(cands: List[Dict[str, Any]], out_fn: Callable, cd_fn: Callable, t0: int, t1: int,
                      dec6_cands: List[Dict[str, Any]], one_bar: bool, var_trials: float, n_trials: int) -> Dict[str, Any]:
    res = simulate_portfolio_with_caps(cands, out_fn, corr_cap=CORR_CAP, cooldown_fn=cd_fn, sym_order=SYM_ORDER,
                                       one_entry_per_bar=one_bar, t0=t0, t1=t1, var_trials=var_trials, n_trials=n_trials, bootstrap_iters=0)
    tr = res["trades"]
    ra, da = np.array([float(t["r"]) for t in tr], float), np.array([int(t["d"]) for t in tr], int)
    side_st = lambda sd: (int((da == sd).sum()), round(_pf_of(ra[da == sd]), 4) if (da == sd).any() else 0.0, round(float(ra[da == sd].sum()), 4) if (da == sd).any() else 0.0)  # noqa: E731
    nl, l_pf, l_sum = side_st(1); ns, s_pf, s_sum = side_st(-1)
    return {
        "n_trades": int(res["n"]), "n_long": nl, "n_short": ns, "wr": round(float(res["wr_pct"]), 2), "pf": round(float(res["pf"]), 4),
        "long_pf": l_pf, "short_pf": s_pf, "long_sum_r": l_sum, "short_sum_r": s_sum, "sum_r": round(float(res["sum_r"]), 4),
        "max_dd_pct": round(float(res["max_dd_pct"]), 2), "sharpe": round(float(res["sharpe_net"]), 4), "dsr": round(float(res["dsr"]), 4),
        "dsr_passed_95pct": bool(res["dsr_passed_95pct"]), "dec6_10_buy_signals": sum(1 for c in dec6_cands if c["d"] == 1),
        "dec6_10_sell_signals": sum(1 for c in dec6_cands if c["d"] == -1),
        "dec6_10_n_long": sum(1 for t in tr if t["ts"] >= DEC6_START and t["d"] == 1), "dec6_10_n_short": sum(1 for t in tr if t["ts"] >= DEC6_START and t["d"] == -1),
    }


def eval_go_nogo(oos: Dict[str, Any], base: Dict[str, Any]) -> Dict[str, Any]:
    c1 = (oos["pf"] >= base["pf"] - 0.02 and oos["pf"] >= 1.00) or (oos["sum_r"] > base["sum_r"] and oos["pf"] > base["pf"])
    c2, c3_b = oos["max_dd_pct"] <= base["max_dd_pct"] + 3.0, (oos["n_long"] > base["n_long"]) or (oos["dec6_10_buy_signals"] > 0)
    c3_s = True if base["n_short"] == 0 else (oos["n_short"] > 0 and oos["short_pf"] >= max(min(0.85, base["short_pf"] * 0.90), base["short_pf"] - 0.15))
    return {"verdict": "GO" if (c1 and c2 and c3_b and c3_s) else "NO-GO",
            "checks": {"pf_or_sumr_gate": bool(c1), "max_dd_gate": bool(c2), "buy_unlocked": bool(c3_b), "short_preserved": bool(c3_s)}}


def build_study_report(variants: Sequence[str], split_cands: Dict[str, Dict[str, List[Dict[str, Any]]]], out_fn: Callable, cd_fn: Callable,
                       t_is: Tuple[int, int], t_oos: Tuple[int, int], one_bar: bool, prior_n: int, floor_var: float, s6_var: float,
                       t_pilot: Optional[Tuple[int, int]] = None) -> Dict[str, Any]:
    nt = prior_n + len(variants)
    sh_oos = [simulate_portfolio_with_caps(split_cands[v]["OOS"], out_fn, corr_cap=CORR_CAP, cooldown_fn=cd_fn, sym_order=SYM_ORDER, one_entry_per_bar=one_bar, t0=t_oos[0], t1=t_oos[1], bootstrap_iters=0)["sharpe_net"] for v in variants]
    v_var = float(np.var(sh_oos, ddof=1)) if len(sh_oos) > 1 else 0.0
    vt = max(v_var, floor_var)
    out: Dict[str, Any] = {"dsr_params": {"n_trials": nt, "variant_sharpe_var": round(v_var, 4), "var_trials_used": round(vt, 4), "prior_s6_s7_var": round(s6_var, 4)}, "variants": {}}
    base_oos = None
    for v in variants:
        d6_is = [c for c in split_cands[v]["IS"] if c["ts"] >= DEC6_START]
        d6 = [c for c in split_cands[v]["OOS"] if c["ts"] >= DEC6_START]
        m_is, m_oos = summarize_variant(split_cands[v]["IS"], out_fn, cd_fn, t_is[0], t_is[1], d6_is, one_bar, vt, nt), summarize_variant(split_cands[v]["OOS"], out_fn, cd_fn, t_oos[0], t_oos[1], d6, one_bar, vt, nt)
        ent: Dict[str, Any] = {"IS": m_is, "OOS": m_oos}
        if t_pilot is not None: ent["Pilot_Recent"] = summarize_variant(split_cands[v].get("Pilot_Recent", []), out_fn, cd_fn, t_pilot[0], t_pilot[1], d6, one_bar, vt, nt)
        if base_oos is None: base_oos, ent["go_nogo"] = m_oos, {"verdict": "BASELINE", "checks": {}}
        else: ent["go_nogo"] = eval_go_nogo(m_oos, base_oos)
        out["variants"][v] = ent
    return out


def compute_ml15_diagnostic(sd15: Dict[str, SD], ens15: _DefaultMLEnsemble, max_ts: int) -> Dict[str, Any]:
    cut, (m_lgb, f_lgb), (m_rf, f_rf) = max_ts - 30 * DAY, ens15.models_with_features[0], ens15.models_with_features[1]
    e_lgb_w, e_rf_w = _DefaultMLEnsemble(models_with_features=[(m_lgb, f_lgb)]), _DefaultMLEnsemble(models_with_features=[(m_rf, f_rf)])
    by_m: Dict[str, List[np.ndarray]] = {"lgbm_15m_v1": [], "rf_15m_v1": [], "ensemble_15m": []}
    per_sym: Dict[str, Any] = {}
    for sym in SCALP_SYMS:
        sub = sd15[sym].df[sd15[sym].df["timestamp"] >= cut].reset_index(drop=True)
        pl, pr = e_lgb_w.predict_proba(sub), e_rf_w.predict_proba(sub); pa = 0.5 * (pl + pr)
        by_m["lgbm_15m_v1"].append(pl); by_m["rf_15m_v1"].append(pr); by_m["ensemble_15m"].append(pa)
        per_sym[sym] = {"n": int(len(sub)), "buy_ge_045": int((pa[:, 1] >= 0.45).sum()), "sell_ge_045": int((pa[:, 2] >= 0.45).sum()), "mean_buy": round(float(pa[:, 1].mean()), 4), "mean_sell": round(float(pa[:, 2].mean()), 4)}
    out: Dict[str, Any] = {"window_days": 30, "cutoff_ts_ms": int(cut), "per_symbol_ensemble": per_sym}
    for mn, arrs in by_m.items():
        p = np.vstack(arrs)
        out[mn] = {sd: {"n": int(len(p)), "mean": round(float(p[:, c].mean()), 4), "p50": round(float(np.median(p[:, c])), 4), "p95": round(float(np.percentile(p[:, c], 95)), 4), "max": round(float(p[:, c].max()), 4), "count_ge_045": int((p[:, c] >= 0.45).sum())} for c, sd in ((1, "BUY_class1"), (2, "SELL_class2"))}
    return out


def run_study_a(con: Any, funding_map: Dict[str, Any], ens_1h_raw: _DefaultMLEnsemble, prior_n: int, floor_var: float, s6_var: float) -> Dict[str, Any]:
    raw1h = {s: load_binance_candles(con, s, "1h") for s in DIR_SYMS}
    with mp.get_context("fork").Pool(3) as pool: sd1h = dict(pool.map(_build_sd_task, list(raw1h.items())))
    btc_cts, btc_reg = compute_btc_1h_regimes(raw1h["BTCUSDT"])
    btc_reg_map = {s: np.where((ib := np.searchsorted(btc_cts, sd1h[s].ts + B1H, side="right") - 1) >= 0, btc_reg[np.maximum(ib, 0)], "SIDEWAYS_RANGE") for s in DIR_SYMS}
    end_1h = max(int(sd1h[s].ts[-1]) for s in DIR_SYMS) + B1H
    ens_1h = _PrecomputedEnsemble.from_ensemble(ens_1h_raw, {s: sd1h[s].df for s in DIR_SYMS})
    cores_a = {"D0": make_core(ens_1h), "D1": make_core(ens_1h, True), "D2": make_core(ens_1h, True, True), "D3": make_core(ens_1h, True, True, True)}
    G.update(cache_db=CACHE_DB, micro_db=MICRO_DB, sd1h=sd1h, btc_reg_1h=btc_reg_map, ens_1h=ens_1h, cores_a=cores_a)
    tasks = [(s, int(i)) for s in DIR_SYMS for i in np.nonzero((sd1h[s].ts >= IS_START_1H) & np.isfinite(sd1h[s].atr) & (sd1h[s].atr > 0.0))[0]]
    log(f"Study A DIRECTIONAL_1H: {len(tasks)} bars across D0..D3...")
    variants = ("D0_BASELINE", "D1_TECH_REGIME_GUARD", "D2_D1_PLUS_OF_VWAP_GUARD", "D3_D2_PLUS_PRIMARY_AGREEMENT")
    sc: Dict[str, Dict[str, List[Dict[str, Any]]]] = {v: {"IS": [], "OOS": [], "Pilot_Recent": []} for v in variants}
    with mp.get_context("fork").Pool(WORKERS, initializer=_pool_init) as pool:
        for k, (sym, i, res_t) in enumerate(pool.imap_unordered(_study_a_worker, tasks, chunksize=128), 1):
            ts = int(sd1h[sym].ts[i])
            for v, (dr, conf, veto) in zip(variants, res_t):
                if not veto and dr in ("BUY", "SELL") and conf >= CONF_MIN:
                    rec = {"sym": sym, "i": i, "ts": ts, "open_t": ts + B1H, "d": 1 if dr == "BUY" else -1}
                    sc[v]["IS" if ts < OOS_START_1H else "OOS"].append(rec)
                    if ts >= PILOT_START: sc[v]["Pilot_Recent"].append(rec)
            if k % 40000 == 0: log(f"  Study A {k}/{len(tasks)}")
    dc: Dict[Tuple[str, int, int], Any] = {}
    out_fn = lambda c: dc.setdefault((c["sym"], c["i"], c["d"]), directional_outcome(sd1h[c["sym"]], c["i"], c["d"], funding_map.get(c["sym"])))  # noqa: E731
    return build_study_report(variants, sc, out_fn, directional_cooldown_fn, (IS_START_1H, OOS_START_1H), (OOS_START_1H, end_1h), False, prior_n, floor_var, s6_var, (PILOT_START, end_1h))


def run_study_b(con: Any, ens_1h_raw: _DefaultMLEnsemble, prior_n: int, floor_var: float, s6_var: float) -> Dict[str, Any]:
    raw15, raw1h = {s: load_binance_candles(con, s, "15m") for s in SCALP_SYMS}, {s: load_binance_candles(con, s, "1h") for s in SCALP_SYMS}
    with mp.get_context("fork").Pool(6) as pool: sd15 = dict(pool.map(_build_sd_task, list(raw15.items())))
    ens15_raw = load_joblib_ensemble(["models/lgbm_15m_v1.joblib", "models/rf_15m_v1.joblib"])
    btc_cts, btc_reg = compute_btc_1h_regimes(raw1h["BTCUSDT"])
    end_15, ml15_diag = max(int(sd15[s].ts[-1]) for s in SCALP_SYMS) + B15, compute_ml15_diagnostic(sd15, ens15_raw, max(int(sd15[s].ts[-1]) for s in SCALP_SYMS))
    splits, trig_s0, trig_s2, ml15_probs, tasks_set = {}, {}, {}, {}, set()
    for s in SCALP_SYMS:
        sd = sd15[s]
        splits[s] = {"n_bars": sd.n, "is_start_ts": int(sd.ts[0]), "split_ts": int(sd.ts[sd.n // 2]), "end_ts": int(sd.ts[-1])}
        d200, d50, b_reg = align_h1_context(sd, raw1h[s], btc_cts, btc_reg)
        pr15 = ens15_raw.predict_proba(sd.df); pb, ps = pr15[:, 1], pr15[:, 2]; ml15_probs[s] = (pb, ps)
        c, o, atr, kc_hi, kc_lo = sd.c, sd.o, sd.atr, sd.kc_mid + 1.5 * sd.atr, sd.kc_mid - 1.5 * sd.atr
        sqz = (sd.df["bb_high"].astype(float).to_numpy() < kc_hi) & (sd.df["bb_low"].astype(float).to_numpy() > kc_lo)
        sqz2 = np.r_[False, sqz[:-1]] & np.r_[False, False, sqz[:-2]]
        vz, natr = pd.to_numeric(sd.df["volume_zscore_20"], errors="coerce").to_numpy(float), (atr / np.where(c > 0.0, c, np.nan)) * 10_000.0
        ok = (np.arange(sd.n) >= 3) & sqz2 & np.isfinite(atr) & (atr > 0.0) & (c > 0.0) & np.isfinite(d200) & (vz >= 1.0) & (natr >= 35.0)
        r0 = np.where(ok, np.where((c > o) & (c > kc_hi) & (d200 >= 0.0), 1, np.where((c < o) & (c < kc_lo) & (d200 <= 0.0), -1, 0)), 0)
        b2, s2 = (c > o) & (c > kc_hi) & ((d200 >= 0.0) | ((b_reg == "BULL_TREND") & np.isfinite(d50) & (d50 >= 0.0))), (c < o) & (c < kc_lo) & ((d200 <= 0.0) | ((b_reg == "BEAR_TREND") & np.isfinite(d50) & (d50 <= 0.0)))
        r2 = np.where(ok, np.where(b2, 1, np.where(s2, -1, 0)), 0)
        ml_ok = lambda r: np.where(r > 0, (pb >= 0.45) & (pb > ps), np.where(r < 0, (ps >= 0.45) & (ps > pb), False))  # noqa: E731
        trig_s0[s], trig_s2[s] = np.where(ml_ok(r0), r0, 0), np.where(ml_ok(r2), r2, 0)
        tasks_set.update((s, int(i)) for i in np.nonzero((trig_s0[s] != 0) | (trig_s2[s] != 0))[0])
    log(f"Study B SCALP_15M: {len(tasks_set)} triggered bars across S0..S2...")
    ens_1h_15m = _PrecomputedEnsemble.from_ensemble(ens_1h_raw, {s: sd15[s].df.iloc[sorted({i for sym, i in tasks_set if sym == s})] for s in SCALP_SYMS})
    G.update(cache_db=CACHE_DB, micro_db=MICRO_DB, sd15=sd15, ens_1h_15m=ens_1h_15m, core_s0=make_core(ens_1h_15m), core_s1=make_core(_Override15mModel()))
    comm_res: Dict[Tuple[str, int], Tuple[Any, Any]] = {}
    if tasks_set:
        with mp.get_context("fork").Pool(WORKERS, initializer=_pool_init) as pool:
            for s, i, r0, r1 in pool.imap_unordered(_study_b_worker, [(s, i, float(ml15_probs[s][0][i]), float(ml15_probs[s][1][i])) for s, i in sorted(tasks_set)], chunksize=32):
                comm_res[(s, i)] = (r0, r1)
    variants = ("S0_BASELINE", "S1_ML15_COMMITTEE_OVERRIDE", "S2_S1_PLUS_H1_REGIME_BYPASS")
    sc: Dict[str, Dict[str, List[Dict[str, Any]]]] = {v: {"IS": [], "OOS": []} for v in variants}
    for (s, i), (r0, r1) in comm_res.items():
        ts, sp = int(sd15[s].ts[i]), ("IS" if i < (sd15[s].n // 2) else "OOS")
        for v, t_arr, cr in (("S0_BASELINE", trig_s0[s], r0), ("S1_ML15_COMMITTEE_OVERRIDE", trig_s0[s], r1), ("S2_S1_PLUS_H1_REGIME_BYPASS", trig_s2[s], r1)):
            td = int(t_arr[i])
            if td != 0 and not cr[2] and cr[0] == ("BUY" if td > 0 else "SELL") and cr[1] >= CONF_MIN: sc[v][sp].append({"sym": s, "i": i, "ts": ts, "open_t": ts + B15, "d": td})
    sc_c: Dict[Tuple[str, int, int], Any] = {}
    out_fn = lambda c: sc_c.setdefault((c["sym"], c["i"], c["d"]), scalp_outcome(sd15[c["sym"]], c["i"], c["d"]))  # noqa: E731
    rep = build_study_report(variants, sc, out_fn, scalp_cooldown_fn, (min(v["is_start_ts"] for v in splits.values()), max(v["split_ts"] for v in splits.values())), (min(v["split_ts"] for v in splits.values()), end_15), True, prior_n, floor_var, s6_var)
    rep["splits_per_symbol"], rep["ml15_diagnostic"] = splits, ml15_diag
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description="S8 Wave 1 Zero-Leakage Causal IS/OOS Validator")
    ap.add_argument("--out", default=OUT_JSON); args = ap.parse_args(); t0 = time.time()
    con = ro_connect(CACHE_DB)
    try:
        funding_map, ens_1h_raw = load_funding_map(con, DIR_SYMS), load_joblib_ensemble(["models/lgbm_model_v1.joblib", "models/rf_model_v1.joblib"])
        prior_n, (floor_var, s6_var) = max(200, int(get_prior_trials_count())), prior_sharpe_variance_floor()
        study_a, study_b = run_study_a(con, funding_map, ens_1h_raw, prior_n, floor_var, s6_var), run_study_b(con, ens_1h_raw, prior_n, floor_var, s6_var)
    finally: con.close()
    report = sanitize_json({
        "metadata": {
            "generated_utc": datetime.now(timezone.utc).isoformat(), "runtime_s": round(time.time() - t0, 2), "read_only_db": True, "exchange_filter": "binance",
            "approximations": [
                "learning_tracker=None across IS/OOS (avoids Dec 2026 DB calibration lookahead).",
                "Historical walk-forward omits TapeReadingAgent (_flow_gate) & live_price S/R filter (microstructure.db starts 2026-10-15); OrderFlowAgent consumes causal microstructure.db when >=2026-10-15 and OHLCV fallback earlier.",
                "Study A uses causal BTC 1h MarketRegimeClassifier regime in ctx['regime'] and default 1h models (lgbm_model_v1/rf_model_v1 created 2026-11-29; max proba <0.53 across all 176k bars so fallback neuron drives 100% of votes).",
                "Study B uses champion 15m models (lgbm_15m_v1/rf_15m_v1 created 2026-12-02 on BTC/ETH/SOL); pre-2026-12-02 BTC/ETH/SOL bars overlap training window while DOGE/LINK/NEAR are out-of-domain and 2026-12-03..2026-12-10 is strictly post-train OOS.",
            ],
        },
        "study_a_directional_1h": study_a, "study_b_scalp_15m": study_b,
    })
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".tmp", "w", encoding="utf-8") as fh: json.dump(report, fh, indent=2, allow_nan=False)
    os.replace(args.out + ".tmp", args.out); log(f"Saved {args.out} in {report['metadata']['runtime_s']}s")
    return 0


if __name__ == "__main__": raise SystemExit(main())
