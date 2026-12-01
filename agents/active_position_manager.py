"""
agents/active_position_manager.py — Causal Flow Thesis Inversion early-cut state machine.

Monitors open directional positions using strictly read-only (`?mode=ro`) closed-minute
`tick_agg` (5m & 15m CVD) and desaturated volume-weighted orderbook imbalance (`book_imb_vw`).
Requires `confirm_ticks` (default 2) consecutive adverse flow readings spaced at least
`min_tick_spacing_ms` (default 60s) apart before triggering `FLOW_THESIS_INVERSION`,
protecting winners while cutting failing or round-tripping positions before a full -1.0R stop.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Tuple

from data.microstructure_reader import DEFAULT_MICRO_DB, MicrostructureReader

FLOW_INVERSION_REASON: str = "FLOW_THESIS_INVERSION"


@dataclass(frozen=True)
class FlowEarlyCutConfig:
    confirm_ticks: int = 2
    min_hold_ms: int = 300_000
    min_tick_spacing_ms: int = 60_000
    trigger_loss_r: float = -0.25
    allow_giveback_cut: bool = True
    giveback_mfe_r: float = 0.50
    giveback_max_r: float = 0.05
    skip_after_tp1: bool = True
    min_adverse_taker_5m: float = 0.25
    min_adverse_book_imb: float = 0.10
    min_adverse_flow_score: float = 0.25
    min_adverse_taker_15m: float = 0.05
    min_5m_notional_usd: float = 25_000.0
    max_micro_age_s: float = 120.0
    skip_strategies: Tuple[str, ...] = ("SWING_4H", "FUNDING_CARRY")

    @classmethod
    def conservative(cls) -> "FlowEarlyCutConfig":
        """Stricter 3-tick / -0.50R preset without giveback cuts for low false-positive rate."""
        return cls(
            confirm_ticks=3,
            trigger_loss_r=-0.50,
            allow_giveback_cut=False,
            min_adverse_taker_5m=0.35,
            min_adverse_taker_15m=0.15,
            min_adverse_book_imb=0.05,
            min_adverse_flow_score=0.25,
        )


@dataclass(frozen=True)
class FlowSnapshot:
    ts_ms: int
    taker_imb_5m: float
    taker_imb_15m: float
    book_imb_vw: float
    notional_5m_usd: float
    age_s: float
    fresh: bool
    reason: str = "ok"


@dataclass(frozen=True)
class EarlyCutDecision:
    should_cut: bool
    reason: str
    consecutive_ticks: int
    r_cur: float
    adverse_flow_score: float = 0.0
    details: str = ""


class FlowThesisInversionManager:
    """Per-position state machine for causal microstructure thesis-inversion early cuts."""

    def __init__(
        self,
        config: Optional[FlowEarlyCutConfig] = None,
        micro_db_path: Optional[str] = None,
    ) -> None:
        self.config: FlowEarlyCutConfig = config or FlowEarlyCutConfig()
        self.micro_db_path: str = micro_db_path or DEFAULT_MICRO_DB
        self._state: Dict[str, Dict[str, int]] = {}

    def read_flow_snapshot(self, symbol: str, now_ms: int) -> FlowSnapshot:
        """Read causal closed-minute 5m/15m CVD + fresh volume-weighted book imbalance (RO)."""
        eff_now = int(now_ms)
        reader = MicrostructureReader(self.micro_db_path)
        max_age = float(self.config.max_micro_age_s)

        cvd5 = reader.get_cvd_window(symbol, now_ms=eff_now, window_ms=300_000, max_stale_s=max_age)
        if not cvd5.get("fresh") or cvd5.get("buy_ratio") is None:
            return FlowSnapshot(
                ts_ms=eff_now,
                taker_imb_5m=0.0,
                taker_imb_15m=0.0,
                book_imb_vw=0.0,
                notional_5m_usd=float(cvd5.get("total_notional") or 0.0),
                age_s=float(cvd5["age_s"]) if cvd5.get("age_s") is not None else max_age + 1.0,
                fresh=False,
                reason=f"cvd5_{cvd5.get('reason', 'unavailable')}",
            )

        cvd15 = reader.get_cvd_window(symbol, now_ms=eff_now, window_ms=900_000, max_stale_s=max_age)
        if not cvd15.get("fresh") or cvd15.get("buy_ratio") is None:
            return FlowSnapshot(
                ts_ms=eff_now,
                taker_imb_5m=2.0 * float(cvd5["buy_ratio"]) - 1.0,
                taker_imb_15m=0.0,
                book_imb_vw=0.0,
                notional_5m_usd=float(cvd5.get("total_notional") or 0.0),
                age_s=float(cvd15["age_s"]) if cvd15.get("age_s") is not None else max_age + 1.0,
                fresh=False,
                reason=f"cvd15_{cvd15.get('reason', 'unavailable')}",
            )

        book = reader.get_fresh_book(symbol, now_ms=eff_now, max_age_s=max_age)
        if book is None:
            return FlowSnapshot(
                ts_ms=eff_now,
                taker_imb_5m=2.0 * float(cvd5["buy_ratio"]) - 1.0,
                taker_imb_15m=2.0 * float(cvd15["buy_ratio"]) - 1.0,
                book_imb_vw=0.0,
                notional_5m_usd=float(cvd5.get("total_notional") or 0.0),
                age_s=max_age + 1.0,
                fresh=False,
                reason="book_unavailable",
            )

        taker_5m = max(-1.0, min(1.0, 2.0 * float(cvd5["buy_ratio"]) - 1.0))
        taker_15m = max(-1.0, min(1.0, 2.0 * float(cvd15["buy_ratio"]) - 1.0))
        raw_bk = book.get("book_imb_vw")
        book_imb_vw = float(raw_bk) if (raw_bk is not None and math.isfinite(float(raw_bk))) else 0.0
        age_s = max(float(cvd5.get("age_s") or 0.0), float(book.get("age_s") or 0.0))
        if age_s > max_age:
            return FlowSnapshot(
                ts_ms=eff_now,
                taker_imb_5m=taker_5m,
                taker_imb_15m=taker_15m,
                book_imb_vw=book_imb_vw,
                notional_5m_usd=float(cvd5.get("total_notional") or 0.0),
                age_s=age_s,
                fresh=False,
                reason="micro_stale",
            )

        return FlowSnapshot(
            ts_ms=eff_now,
            taker_imb_5m=taker_5m,
            taker_imb_15m=taker_15m,
            book_imb_vw=book_imb_vw,
            notional_5m_usd=float(cvd5.get("total_notional") or 0.0),
            age_s=age_s,
            fresh=True,
            reason="ok",
        )

    def clear_position(self, position_id: str) -> None:
        self._state.pop(str(position_id), None)

    def prune_closed(self, open_position_ids: Iterable[str]) -> int:
        keep = {str(pid) for pid in open_position_ids}
        stale_ids = [pid for pid in self._state if pid not in keep]
        for pid in stale_ids:
            self._state.pop(pid, None)
        return len(stale_ids)

    def evaluate_position(
        self,
        position_id: str,
        symbol: str,
        side: str,
        entry_price: float,
        initial_stop_loss: float,
        current_price: float,
        entry_ts_ms: int,
        now_ms: int,
        *,
        tp1_hit: bool = False,
        mfe_r: float = 0.0,
        snapshot: Optional[FlowSnapshot] = None,
        strategy_type: str = "",
    ) -> EarlyCutDecision:
        """Evaluate one open position tick and advance/reset its adverse-flow state machine."""
        pid = str(position_id)
        side_u = str(side or "").upper().strip()
        if side_u not in ("LONG", "SHORT"):
            self.clear_position(pid)
            return EarlyCutDecision(False, "non_directional", 0, 0.0)

        ep = float(entry_price)
        sl = float(initial_stop_loss)
        cp = float(current_price)
        risk_dist = abs(ep - sl)
        if not (math.isfinite(ep) and math.isfinite(sl) and math.isfinite(cp) and ep > 0.0 and cp > 0.0 and risk_dist > 0.0):
            return EarlyCutDecision(False, "invalid_prices", 0, 0.0)

        sign = 1.0 if side_u == "LONG" else -1.0
        r_cur = sign * (cp - ep) / risk_dist
        cfg = self.config
        if str(strategy_type or "").upper().strip() in cfg.skip_strategies:
            self.clear_position(pid)
            return EarlyCutDecision(False, "strategy_exempt", 0, r_cur)
        eff_now = int(now_ms)
        hold_ms = eff_now - int(entry_ts_ms)

        if hold_ms < cfg.min_hold_ms:
            self.clear_position(pid)
            return EarlyCutDecision(False, "min_hold", 0, r_cur)

        if cfg.skip_after_tp1 and tp1_hit:
            self.clear_position(pid)
            return EarlyCutDecision(False, "tp1_hit_skip", 0, r_cur)

        if r_cur <= -1.0:
            self.clear_position(pid)
            return EarlyCutDecision(False, "at_or_beyond_sl", 0, r_cur)

        snap = snapshot if snapshot is not None else self.read_flow_snapshot(symbol, eff_now)
        if not snap.fresh or snap.age_s > cfg.max_micro_age_s:
            self.clear_position(pid)
            return EarlyCutDecision(False, f"micro_stale:{snap.reason}", 0, r_cur)

        if snap.notional_5m_usd < cfg.min_5m_notional_usd:
            self.clear_position(pid)
            return EarlyCutDecision(False, "low_5m_notional", 0, r_cur)

        # Positive values represent flow moving AGAINST the open position.
        adv_dir = -1.0 if side_u == "LONG" else 1.0
        adv_t5 = adv_dir * float(snap.taker_imb_5m)
        adv_t15 = adv_dir * float(snap.taker_imb_15m)
        adv_bk = adv_dir * float(snap.book_imb_vw)
        adv_score = 0.60 * adv_t5 + 0.25 * adv_bk + 0.15 * adv_t15

        is_adverse = (
            adv_t5 >= cfg.min_adverse_taker_5m
            and adv_t15 >= cfg.min_adverse_taker_15m
            and adv_bk >= cfg.min_adverse_book_imb
            and adv_score >= cfg.min_adverse_flow_score
        )
        if not is_adverse:
            self.clear_position(pid)
            return EarlyCutDecision(False, "flow_not_adverse", 0, r_cur, adv_score)

        st = self._state.get(pid)
        if st is None:
            st = {"ticks": 1, "last_tick_ms": eff_now}
            self._state[pid] = st
        elif (eff_now - st["last_tick_ms"]) >= cfg.min_tick_spacing_ms:
            st["ticks"] += 1
            st["last_tick_ms"] = eff_now

        ticks = st["ticks"]
        if ticks < cfg.confirm_ticks:
            return EarlyCutDecision(False, "confirming_adverse_flow", ticks, r_cur, adv_score)

        loss_cut = r_cur <= cfg.trigger_loss_r
        giveback_cut = bool(
            cfg.allow_giveback_cut
            and float(mfe_r) >= cfg.giveback_mfe_r
            and r_cur <= cfg.giveback_max_r
        )
        if loss_cut or giveback_cut:
            mode = "adverse_loss" if loss_cut else "giveback_collapse"
            return EarlyCutDecision(
                should_cut=True,
                reason=FLOW_INVERSION_REASON,
                consecutive_ticks=ticks,
                r_cur=r_cur,
                adverse_flow_score=adv_score,
                details=f"{mode}:r={r_cur:.3f},mfe={float(mfe_r):.3f},t5={adv_t5:.2f},t15={adv_t15:.2f},bk={adv_bk:.2f}",
            )

        return EarlyCutDecision(False, "pnl_protected", ticks, r_cur, adv_score)
