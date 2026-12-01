"""
learning_attribution.py - Causal 4-axis trade attribution, hierarchical Beta
shrinkage with exponential decay, hard-negative sample weighting, and
economic Champion-Challenger promotion gates (Wave T5).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_DECAY_LAMBDA: float = 0.97
_ECON_REQUIRED_KEYS: Tuple[str, ...] = (
    "net_expectancy_r",
    "profit_factor",
    "brier_skill_score",
    "coverage",
    "max_drawdown_r",
)


def _finite_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


@dataclass
class TradeAttribution:
    """Four-axis causal post-mortem decomposition of an executed or shadow trade."""

    direction_ok: bool
    direction_score: float
    mfe_r: float
    mae_r: float
    mae_before_05r: float
    timing_score: float
    timing_label: str
    realized_r: float
    capture_eff: Optional[float]
    early_cut_saved_r: float
    exit_label: str
    fees_r: float
    slippage_r: float
    total_cost_r: float
    regime_lagged: bool
    cost_viable: bool
    cost_block_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def decompose_trade_attribution(
    *,
    side: str,
    entry_price: float,
    sl_price: Optional[float] = None,
    realized_r: float = 0.0,
    mfe_r: float = 0.0,
    mae_r: float = 0.0,
    mae_before_05r: Optional[float] = None,
    fees_r: float = 0.0,
    slippage_r: float = 0.0,
    strategy: str = "DIRECTIONAL",
    close_reason: str = "",
    live_regime: Optional[str] = None,
    recorded_regime: Optional[str] = None,
    roundtrip_be_8h: Optional[float] = None,
) -> TradeAttribution:
    """Decomposes trade performance into Direction, Timing, Exit, and Cost/Regime axes."""
    side_norm = str(side or "").strip().upper()
    if side_norm not in ("BUY", "LONG", "SELL", "SHORT"):
        raise ValueError(f"Invalid trade side: {side!r}")
    px = _finite_float(entry_price)
    if px is None or px <= 0.0:
        raise ValueError(f"Invalid entry_price: {entry_price!r}")
    _ = sl_price  # Kept in public signature for future raw-price R conversion

    mfe_val = max(0.0, float(_finite_float(mfe_r) or 0.0))
    mae_val = float(_finite_float(mae_r) or 0.0)
    pre_val = _finite_float(mae_before_05r)
    eff_mae_pre = pre_val if pre_val is not None else mae_val
    real_r = float(_finite_float(realized_r) or 0.0)

    # Axis 1: Direction quality
    direction_ok = bool(mfe_val >= 1.0)
    direction_score = float(np.clip(max(0.0, mfe_val), 0.0, 1.0))

    # Axis 2: Entry timing quality
    timing_score = float(np.clip(1.0 + eff_mae_pre, 0.0, 1.0))
    if mfe_val >= 1.0 and eff_mae_pre <= -0.8:
        timing_label = "EARLY_ENTRY_GOOD_DIRECTION"
    elif mae_val <= -1.0 and mfe_val < 0.5:
        timing_label = "STOPPED_ADVERSE"
    elif eff_mae_pre >= -0.35:
        timing_label = "CLEAN_ENTRY"
    else:
        timing_label = "HEAT_ENTRY"

    # Axis 3: Exit & thesis-invalidation capture quality
    capture_eff: Optional[float] = float(real_r / mfe_val) if mfe_val > 0.05 else None
    reason_up = str(close_reason or "").strip().upper()
    is_early_cut = (
        any(tok in reason_up for tok in ("FLOW_THESIS_INVERSION", "SQUEEZE_THESIS_DECAY", "EARLY_CUT"))
        and real_r > -1.0
    )
    early_cut_saved_r = float(max(0.0, real_r + 1.0)) if is_early_cut else 0.0

    if is_early_cut:
        exit_label = "EARLY_CUT_SAVED"
    elif capture_eff is not None and capture_eff >= 0.55 and real_r > 0.0:
        exit_label = "STRONG_CAPTURE"
    elif mfe_val >= 1.0 and (capture_eff is None or capture_eff < 0.25):
        exit_label = "GAVE_BACK_GAINS"
    elif real_r <= -0.8:
        exit_label = "FULL_STOP"
    else:
        exit_label = "NEUTRAL_EXIT"

    # Axis 4: Execution cost & regime-lag viability
    f_r = max(0.0, float(_finite_float(fees_r) or 0.0))
    s_r = max(0.0, float(_finite_float(slippage_r) or 0.0))
    total_cost_r = float(f_r + s_r)

    live_up = str(live_regime or "").strip().upper()
    rec_up = str(recorded_regime or "").strip().upper()
    regime_lagged = bool(live_up and rec_up and live_up != rec_up)

    strat_up = str(strategy or "").strip().upper()
    rt_be = _finite_float(roundtrip_be_8h)
    cost_viable = True
    cost_block_reason = ""
    if strat_up == "FUNDING_CARRY" and rt_be is not None and rt_be > 8.0:
        cost_viable = False
        cost_block_reason = "carry_rt_be_exceeds_8x8h"
    elif total_cost_r > 0.25:
        cost_viable = False
        cost_block_reason = "excessive_cost_r"

    return TradeAttribution(
        direction_ok=direction_ok,
        direction_score=direction_score,
        mfe_r=mfe_val,
        mae_r=mae_val,
        mae_before_05r=eff_mae_pre,
        timing_score=timing_score,
        timing_label=timing_label,
        realized_r=real_r,
        capture_eff=capture_eff,
        early_cut_saved_r=early_cut_saved_r,
        exit_label=exit_label,
        fees_r=f_r,
        slippage_r=s_r,
        total_cost_r=total_cost_r,
        regime_lagged=regime_lagged,
        cost_viable=cost_viable,
        cost_block_reason=cost_block_reason,
    )


class HierarchicalBetaShrinkage:
    """
    Four-level Empirical-Bayes Beta-Binomial shrinkage with exponential recency decay:
        global -> regime -> (regime, strategy) -> (regime, strategy, agent).
    Unseen regimes inherit `p_global` cleanly; small-sample stops never collapse weights.
    """

    def __init__(
        self,
        decay_lambda: float = DEFAULT_DECAY_LAMBDA,
        prior_alpha: float = 2.0,
        prior_beta: float = 2.0,
        tau_regime: float = 4.0,
        tau_strategy: float = 4.0,
        tau_agent: float = 6.0,
    ) -> None:
        if not (0.0 < float(decay_lambda) <= 1.0):
            raise ValueError(f"decay_lambda must be in (0, 1], got {decay_lambda!r}")
        self.decay_lambda = float(decay_lambda)
        self.prior_alpha = max(1e-6, float(prior_alpha))
        self.prior_beta = max(1e-6, float(prior_beta))
        self.tau_regime = max(1e-6, float(tau_regime))
        self.tau_strategy = max(1e-6, float(tau_strategy))
        self.tau_agent = max(1e-6, float(tau_agent))
        self._global_wn: Tuple[float, float] = (0.0, 0.0)
        self._regime_wn: Dict[str, Tuple[float, float]] = {}
        self._strat_wn: Dict[Tuple[str, str], Tuple[float, float]] = {}
        self._agent_wn: Dict[Tuple[str, str, str], Tuple[float, float]] = {}

    def _decayed_counts(self, items: List[Tuple[int, float, float]]) -> Tuple[float, float]:
        if not items:
            return 0.0, 0.0
        # Sort newest-first by timestamp; ties preserve deterministic input order
        ordered = sorted(items, key=lambda x: x[0], reverse=True)
        lam = self.decay_lambda
        wins = 0.0
        eff_n = 0.0
        decay = 1.0
        for _, win_val, w_obs in ordered:
            wt = decay * w_obs
            wins += wt * win_val
            eff_n += wt
            decay *= lam
        return wins, eff_n

    def fit(self, observations: Iterable[Dict[str, Any]]) -> "HierarchicalBetaShrinkage":
        g_bucket: List[Tuple[int, float, float]] = []
        r_buckets: Dict[str, List[Tuple[int, float, float]]] = {}
        s_buckets: Dict[Tuple[str, str], List[Tuple[int, float, float]]] = {}
        a_buckets: Dict[Tuple[str, str, str], List[Tuple[int, float, float]]] = {}

        for obs in observations:
            if not isinstance(obs, dict):
                continue
            reg = str(obs.get("regime") or "UNKNOWN").strip().upper()
            strat = str(obs.get("strategy") or "DIRECTIONAL").strip().upper()
            agent = str(obs.get("agent") or "").strip()
            if not agent:
                continue
            raw_win = obs.get("win", False)
            if isinstance(raw_win, bool):
                win_val = 1.0 if raw_win else 0.0
            else:
                parsed_win = _finite_float(raw_win)
                if parsed_win is None:
                    continue
                win_val = float(np.clip(parsed_win, 0.0, 1.0))
            ts_parsed = _finite_float(obs.get("timestamp", 0))
            ts = int(ts_parsed) if ts_parsed is not None else 0
            parsed_w = _finite_float(obs.get("weight", 1.0))
            if parsed_w is None or parsed_w <= 0.0:
                continue
            w_obs = float(parsed_w)
            rec = (ts, win_val, w_obs)
            g_bucket.append(rec)
            r_buckets.setdefault(reg, []).append(rec)
            s_buckets.setdefault((reg, strat), []).append(rec)
            a_buckets.setdefault((reg, strat, agent), []).append(rec)

        self._global_wn = self._decayed_counts(g_bucket)
        self._regime_wn = {k: self._decayed_counts(v) for k, v in r_buckets.items()}
        self._strat_wn = {k: self._decayed_counts(v) for k, v in s_buckets.items()}
        self._agent_wn = {k: self._decayed_counts(v) for k, v in a_buckets.items()}
        return self

    def posterior(self, regime: str, strategy: str, agent: str) -> Dict[str, float]:
        reg = str(regime or "UNKNOWN").strip().upper()
        strat = str(strategy or "DIRECTIONAL").strip().upper()
        ag = str(agent or "").strip()

        w_g, n_g = self._global_wn
        p_global = (self.prior_alpha + w_g) / (self.prior_alpha + self.prior_beta + n_g)

        w_r, n_r = self._regime_wn.get(reg, (0.0, 0.0))
        p_regime = (self.tau_regime * p_global + w_r) / (self.tau_regime + n_r)

        w_s, n_s = self._strat_wn.get((reg, strat), (0.0, 0.0))
        p_strategy = (self.tau_strategy * p_regime + w_s) / (self.tau_strategy + n_s)

        w_a, n_a = self._agent_wn.get((reg, strat, ag), (0.0, 0.0))
        alpha = self.tau_agent * p_strategy + w_a
        beta = self.tau_agent * (1.0 - p_strategy) + max(0.0, n_a - w_a)
        tot = alpha + beta
        mean = alpha / tot
        variance = (alpha * beta) / ((tot * tot) * (tot + 1.0))
        return {
            "alpha": float(alpha),
            "beta": float(beta),
            "mean": float(mean),
            "variance": float(variance),
            "eff_n": float(n_a),
            "p_global": float(p_global),
            "p_regime": float(p_regime),
            "p_strategy": float(p_strategy),
        }

    def sample_thompson(
        self,
        regime: str,
        strategy: str,
        agent: str,
        rng: Optional[np.random.Generator] = None,
    ) -> float:
        post = self.posterior(regime, strategy, agent)
        gen = rng if rng is not None else np.random.default_rng()
        return float(gen.beta(post["alpha"], post["beta"]))

    def calibrated_weight(
        self,
        regime: str,
        strategy: str,
        agent: str,
        base_weight: float,
        min_weight: float = 0.15,
        max_weight: float = 2.0,
    ) -> float:
        if str(agent or "").strip() == "RiskSentinelAgent":
            return 1.5
        post = self.posterior(regime, strategy, agent)
        raw = float(base_weight) * (0.50 + post["mean"])
        return float(np.clip(raw, float(min_weight), float(max_weight)))


def compute_hard_negative_weights(
    timestamps: Iterable[Any],
    symbols: Sequence[str],
    hard_negatives: Iterable[Dict[str, Any]],
    *,
    match_window_ms: int = 3_600_000,
    base_boost: float = 1.5,
    severe_boost: float = 2.0,
    severe_mae_r: float = -1.2,
) -> np.ndarray:
    """Assigns training sample weights boosting windows around severe/squeeze hard negatives."""
    ts_arr = np.asarray(list(timestamps), dtype=np.int64)
    sym_list = [str(s or "").strip().upper() for s in symbols]
    if len(ts_arr) != len(sym_list):
        raise ValueError("timestamps and symbols must have equal length")
    weights = np.ones(len(ts_arr), dtype=np.float64)
    if len(ts_arr) == 0:
        return weights

    win_ms = max(0, int(match_window_ms))
    sym_arr = np.asarray(sym_list, dtype=object)

    for ev in hard_negatives:
        if not isinstance(ev, dict):
            continue
        ev_sym = str(ev.get("symbol") or "").strip().upper()
        raw_ts = ev.get("ts_ms", ev.get("timestamp"))
        ev_ts = _finite_float(raw_ts)
        if not ev_sym or ev_ts is None:
            continue
        mae_r = _finite_float(ev.get("mae_r"))
        r_1h = _finite_float(ev.get("r_1h"))
        is_fbs = bool(ev.get("is_false_breakout_squeeze", False))

        qualifies = (
            (mae_r is not None and mae_r <= -0.8)
            or (r_1h is not None and r_1h <= -0.8)
            or is_fbs
        )
        if not qualifies:
            continue

        boost = float(severe_boost) if (mae_r is not None and mae_r <= float(severe_mae_r)) else float(base_boost)
        mask = (sym_arr == ev_sym) & (np.abs(ts_arr - int(ev_ts)) <= win_ms)
        if np.any(mask):
            weights[mask] = np.maximum(weights[mask], boost)

    return weights


def evaluate_economic_promotion_gate(
    champion_metrics: Optional[Dict[str, Any]],
    challenger_metrics: Optional[Dict[str, Any]],
    *,
    min_profit_factor: float = 1.25,
    min_coverage: float = 0.05,
    max_coverage: float = 0.35,
    max_dd_ratio: float = 1.10,
) -> Tuple[bool, str]:
    """
    Strict 5-criterion economic & calibration OOS gate for Challenger promotion:
      1. net_expectancy_r > 0
      2. profit_factor >= min_profit_factor (1.25)
      3. brier_skill_score > 0
      4. min_coverage <= coverage <= max_coverage ([0.05, 0.35])
      5. finite max_drawdown_r >= 0 and <= champ_max_dd * max_dd_ratio (if champ > 0)
    """
    if not isinstance(challenger_metrics, dict):
        return False, "PROMOÇÃO REJEITADA: challenger_metrics inválido."

    extracted: Dict[str, float] = {}
    for key in _ECON_REQUIRED_KEYS:
        val = _finite_float(challenger_metrics.get(key))
        if val is None:
            return False, f"PROMOÇÃO REJEITADA: métrica obrigatória ausente ou não-finita ({key})."
        extracted[key] = val

    net_exp = extracted["net_expectancy_r"]
    pf = extracted["profit_factor"]
    bss = extracted["brier_skill_score"]
    cov = extracted["coverage"]
    max_dd = extracted["max_drawdown_r"]

    failures: List[str] = []
    if net_exp <= 0.0:
        failures.append(f"net_expectancy_r={net_exp:+.4f} <= 0")
    if pf < float(min_profit_factor):
        failures.append(f"profit_factor={pf:.3f} < {min_profit_factor:.2f}")
    if bss <= 0.0:
        failures.append(f"brier_skill_score={bss:+.4f} <= 0")
    if not (float(min_coverage) <= cov <= float(max_coverage)):
        failures.append(f"coverage={cov:.4f} fora de [{min_coverage:.2f}, {max_coverage:.2f}]")
    if max_dd < 0.0:
        failures.append(f"max_drawdown_r={max_dd:.4f} < 0")
    elif isinstance(champion_metrics, dict):
        champ_dd = _finite_float(champion_metrics.get("max_drawdown_r"))
        if champ_dd is not None and champ_dd > 0.0:
            dd_cap = champ_dd * float(max_dd_ratio)
            if max_dd > dd_cap + 1e-12:
                failures.append(f"max_drawdown_r={max_dd:.3f} > cap {dd_cap:.3f} ({max_dd_ratio:.2f}x champ)")

    if failures:
        return False, "PROMOÇÃO REJEITADA (Gate Econômico T5): " + "; ".join(failures)
    return (
        True,
        f"PROMOÇÃO APROVADA (Gate Econômico T5): NetExp={net_exp:+.4f}R, PF={pf:.3f}, "
        f"BSS={bss:+.4f}, Cov={cov:.2%}, MaxDD={max_dd:.2f}R.",
    )
