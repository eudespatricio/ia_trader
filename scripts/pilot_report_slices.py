"""Slices informacionais por estratégia e comparação ex-DIRECTIONAL (P0_3STRAT) para pilot_report.py."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

CANONICAL_STRATEGIES = ("DIRECTIONAL", "SCALP", "GOLDEN_POT", "SWING_4H")
EX_DIRECTIONAL_STRATEGIES = ("SCALP", "GOLDEN_POT", "SWING_4H")
P0_3STRAT_REFERENCE: Dict[str, Any] = {
    "source": "S10-B TRIAL_0224 (P0_3STRAT OOS_REF >= 2025-11-20, 16 bps RT)",
    "window": "OOS_REF",
    "trades_count": 280,
    "trades_per_day": 0.7183,
    "win_rate_pct": 51.43,
    "profit_factor": 1.271,
    "expectancy_net_stress_pct": -0.0559,
    "sharpe_net": 1.0391,
    "max_dd_pct": 10.22,
    "net_pnl_usd": 1939.21,
}


def _finite_or_none(val: Any, digits: int = 4) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    f_val = float(val)
    return round(f_val, digits) if math.isfinite(f_val) else None


def compute_strategy_bucket(df: pd.DataFrame) -> Dict[str, Any]:
    """Calcula métricas líquidas em estresse (16 bps RT) para um subconjunto de posições fechadas."""
    empty = {"trades": 0, "win_rate_pct": None, "profit_factor": None, "net_pnl_usd": 0.0, "expectancy_net_stress_pct": None}
    if df is None or df.empty:
        return empty
    net = pd.to_numeric(df["net_stress"], errors="coerce").dropna()
    trades = int(len(df))
    if net.empty:
        return {**empty, "trades": trades}
    sum_pos = float(net[net > 0.0].sum())
    sum_neg = float(-net[net < 0.0].sum())
    pf = _finite_or_none(sum_pos / sum_neg, 4) if sum_neg > 0.0 else None
    wr = _finite_or_none(float((net > 0.0).sum()) / float(len(net)) * 100.0, 2)
    pnl_usd = _finite_or_none(float(net.sum()), 4)
    exp_pct: Optional[float] = None
    if "entry_notional" in df.columns:
        notional = pd.to_numeric(df["entry_notional"], errors="coerce")
        net_all = pd.to_numeric(df["net_stress"], errors="coerce")
        valid = net_all.notna() & notional.notna() & (notional > 0.0)
        if valid.any():
            exp_pct = _finite_or_none(float(((net_all[valid] / notional[valid]) * 100.0).mean()), 4)
    return {
        "trades": trades,
        "win_rate_pct": wr,
        "profit_factor": pf,
        "net_pnl_usd": pnl_usd if pnl_usd is not None else 0.0,
        "expectancy_net_stress_pct": exp_pct,
    }


def build_strategy_observability(
    P: pd.DataFrame, total_days: float
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Constrói `by_strategy` e `slice_ex_directional` sem afetar critérios oficiais."""
    if P is None or P.empty:
        work = pd.DataFrame(columns=["strategy_type", "net_stress", "entry_notional"])
    else:
        work = P.copy()
        if "strategy_type" not in work.columns:
            work["strategy_type"] = "UNKNOWN"
        else:
            work["strategy_type"] = (
                work["strategy_type"].fillna("UNKNOWN").astype(str).str.strip().str.upper().replace("", "UNKNOWN")
            )
    extras = sorted(s for s in work["strategy_type"].unique() if s not in CANONICAL_STRATEGIES)
    by_strategy = {
        strat: compute_strategy_bucket(work[work["strategy_type"] == strat])
        for strat in (*CANONICAL_STRATEGIES, *extras)
    }

    ex_bucket = compute_strategy_bucket(work[work["strategy_type"].isin(EX_DIRECTIONAL_STRATEGIES)])
    n_ex = int(ex_bucket["trades"])
    eff_days = float(total_days) if (total_days is not None and math.isfinite(float(total_days)) and float(total_days) > 0.0) else 0.0
    tpd = _finite_or_none(n_ex / eff_days, 4) if (n_ex > 0 and eff_days > 0.0) else 0.0
    ref = dict(P0_3STRAT_REFERENCE)
    if n_ex < 10:
        status = "INSUFFICIENT_SAMPLE"
    else:
        pf_ok = (ex_bucket["profit_factor"] is None and ex_bucket["net_pnl_usd"] > 0.0) or (
            ex_bucket["profit_factor"] is not None and ex_bucket["profit_factor"] >= ref["profit_factor"]
        )
        exp_ok = ex_bucket["expectancy_net_stress_pct"] is not None and ex_bucket["expectancy_net_stress_pct"] >= ref["expectancy_net_stress_pct"]
        status = "TRACKING_ABOVE_OR_IN_LINE" if (pf_ok and exp_ok) else "TRACKING_BELOW"

    vs_ref = {
        "delta_win_rate_pct": _finite_or_none(ex_bucket["win_rate_pct"] - ref["win_rate_pct"], 2) if ex_bucket["win_rate_pct"] is not None else None,
        "delta_profit_factor": _finite_or_none(ex_bucket["profit_factor"] - ref["profit_factor"], 4) if ex_bucket["profit_factor"] is not None else None,
        "delta_expectancy_net_stress_pct": _finite_or_none(ex_bucket["expectancy_net_stress_pct"] - ref["expectancy_net_stress_pct"], 4) if ex_bucket["expectancy_net_stress_pct"] is not None else None,
        "delta_trades_per_day": _finite_or_none((tpd or 0.0) - ref["trades_per_day"], 4),
        "status": status,
    }
    slice_ex_dir: Dict[str, Any] = {
        "informational_only": True,
        "affects_official_verdict": False,
        "strategies": list(EX_DIRECTIONAL_STRATEGIES),
        **ex_bucket,
        "trades_per_day": tpd if tpd is not None else 0.0,
        "p0_3strat_reference": ref,
        "vs_p0_3strat": vs_ref,
    }
    return by_strategy, slice_ex_dir


def format_strategy_observability_lines(
    by_strategy: Dict[str, Dict[str, Any]], slice_ex_dir: Dict[str, Any]
) -> List[str]:
    """Formata resumo textual compacto da observabilidade por estratégia (informativo)."""
    lines = ["\nOBSERVABILIDADE POR ESTRATÉGIA (informativo; não altera veredito):"]
    for strat, b in by_strategy.items():
        wr = f"{b['win_rate_pct']:.1f}%" if b["win_rate_pct"] is not None else "n/a"
        pf = f"{b['profit_factor']:.2f}" if b["profit_factor"] is not None else "n/a"
        exp = f"{b['expectancy_net_stress_pct']:+.3f}%" if b["expectancy_net_stress_pct"] is not None else "n/a"
        lines.append(f"  - {strat}: N={b['trades']} | WR={wr} | PF={pf} | PnL=${b['net_pnl_usd']:+.2f} | Exp={exp}")
    vs = slice_ex_dir.get("vs_p0_3strat") or {}
    pf_ex = f"{slice_ex_dir['profit_factor']:.2f}" if slice_ex_dir.get("profit_factor") is not None else "n/a"
    lines.append(
        f"  * Slice ex-DIRECTIONAL ({'+'.join(slice_ex_dir.get('strategies', []))}): "
        f"N={slice_ex_dir.get('trades', 0)} | PF={pf_ex} | "
        f"PnL=${slice_ex_dir.get('net_pnl_usd', 0.0):+.2f} | status={vs.get('status', 'INSUFFICIENT_SAMPLE')} vs P0_3STRAT"
    )
    return lines
