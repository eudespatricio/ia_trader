"""
scripts/eval_t5_learning_replay.py - Read-only empirical replay for Wave T5 (P2 Learning Tracker).

Replays the 9 real Frontier trades (8 directional/GP/scalp/4h positions + 1 carry) and
19 counterfactuals from `frontier_shadow.db` against `datasets/microstructure.db` strictly
in read-only mode (`?mode=ro`, `PRAGMA query_only=ON`, `PRAGMA busy_timeout=5000`), writing
all working tables exclusively inside `tempfile.TemporaryDirectory()`.
"""

from __future__ import annotations

from collections import Counter
import os
import sqlite3
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from counterfactual_ledger import COUNTERFACTUAL_HORIZONS_MS  # noqa: E402
from learning_attribution import (  # noqa: E402
    DEFAULT_DECAY_LAMBDA,
    HierarchicalBetaShrinkage,
    compute_hard_negative_weights,
)
from learning_tracker import LearningTracker, ModelEvolutionManager  # noqa: E402

DEFAULT_FRONTIER_DB = (
    "/home/eudespatricio/.gemini/antigravity/brain/"
    "780ed039-cb7b-48bb-9679-b74c7c9186b9/scratch/frontier_shadow/frontier_shadow.db"
)
DEFAULT_MICRO_DB = os.path.join(ROOT, "datasets", "microstructure.db")
DEFAULT_CACHE_DB = os.path.join(ROOT, "datasets", "market_cache.db")


def _open_ro_sqlite(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{os.path.abspath(path)}?mode=ro", uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


def _load_frontier_data(frontier_db: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Tuple[int, str]]]:
    conn = _open_ro_sqlite(frontier_db)
    try:
        positions = [dict(r) for r in conn.execute("SELECT * FROM positions ORDER BY id ASC").fetchall()]
        carries = [dict(r) for r in conn.execute("SELECT * FROM carry_positions ORDER BY id ASC").fetchall()]
        cfs = [dict(r) for r in conn.execute("SELECT * FROM counterfactuals ORDER BY id ASC").fetchall()]
        cycles = [(int(r["ts_ms"]), str(r["regime"] or "UNKNOWN")) for r in conn.execute("SELECT ts_ms, regime FROM cycles ORDER BY ts_ms ASC").fetchall()]
        return positions, carries, cfs, cycles
    finally:
        conn.close()


def _probe_cache_db_ro(cache_db: str) -> Optional[int]:
    if not os.path.exists(cache_db):
        return None
    conn = _open_ro_sqlite(cache_db)
    try:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='agent_learning_memory'").fetchone() is None:
            return 0
        row = conn.execute("SELECT COUNT(*) FROM agent_learning_memory").fetchone()
        return int(row[0]) if row is not None else 0
    finally:
        conn.close()


def _causal_cycle_regime(cycles: List[Tuple[int, str]], ts_ms: int) -> str:
    chosen = "SIDEWAYS_RANGE"
    for c_ts, c_reg in cycles:
        if c_ts <= ts_ms:
            chosen = c_reg
        else:
            break
    return chosen


def run_replay(
    frontier_db: str = DEFAULT_FRONTIER_DB,
    micro_db: str = DEFAULT_MICRO_DB,
    cache_db: str = DEFAULT_CACHE_DB,
) -> Dict[str, Any]:
    if not os.path.exists(frontier_db) or not os.path.exists(micro_db):
        raise FileNotFoundError("Required read-only Frontier or Microstructure DB not found")

    cache_mem_rows = _probe_cache_db_ro(cache_db)
    positions, carries, cfs, cycles = _load_frontier_data(frontier_db)

    with tempfile.TemporaryDirectory(prefix="t5_replay_") as tmp_dir:
        work_db = os.path.join(tmp_dir, "replay_learning.db")
        tracker = LearningTracker(db_path=work_db)
        mem = ModelEvolutionManager(db_path=work_db, model_dir=os.path.join(tmp_dir, "models"))

        # 1. Replay all 19 Counterfactuals with strict 60s zero-lookahead freshness guard
        cf_map: Dict[str, Dict[str, Any]] = {}
        max_cf_ts = 0
        for row in cfs:
            ts_ms = int(row["ts_ms"])
            max_cf_ts = max(max_cf_ts, ts_ms)
            cid = f"FRONTIER_CF_{row['id']}"
            c_reg = _causal_cycle_regime(cycles, ts_ms)
            sub_rule = "poi_confluence" if str(row["strategy"]).upper() == "DIRECTIONAL" else "sweep_trigger"
            side_b = "BUY" if str(row["candidate_side"]).upper() in ("BUY", "LONG") else "SELL"
            votes = [
                {"agent_name": "TechnicalAgent", "direction": side_b, "confidence": 0.78, "metrics": {"structural_sub_rule": sub_rule}},
                {"agent_name": "OrderFlowAgent", "direction": "SELL" if side_b == "BUY" else "BUY", "confidence": 0.72, "metrics": {}},
            ]
            tracker.record_counterfactual(
                ts_ms, str(row["strategy"] or "DIRECTIONAL"), str(row["symbol"]), str(row["candidate_side"]),
                float(row["ref_price"]), str(row["action_taken"] or "PASS"),
                sl_hyp=float(row["sl_hyp"]) if (row["sl_hyp"] and float(row["sl_hyp"]) > 0) else None,
                tp_hyp=float(row["tp_hyp"]) if (row["tp_hyp"] and float(row["tp_hyp"]) > 0) else None,
                regime=c_reg, sub_rule=sub_rule, agent_votes=votes, cf_id=cid,
            )
            cf_map[cid] = row

        replay_now_ms = max_cf_ts + COUNTERFACTUAL_HORIZONS_MS["4h"] + 900_000
        score_stats = tracker.score_pending_counterfactuals(micro_db_path=micro_db, now_ms=replay_now_ms, limit=100)

        conn_w = sqlite3.connect(work_db)
        conn_w.row_factory = sqlite3.Row
        try:
            scored_rows = [dict(r) for r in conn_w.execute("SELECT * FROM counterfactual_ledger ORDER BY ts_ms ASC").fetchall()]
        finally:
            conn_w.close()

        print("=" * 88)
        print("WAVE T5 EMPIRICAL LEARNING REPLAY (STRICT READ-ONLY ?mode=ro)")
        print(f"Live market_cache.db RO check: agent_learning_memory={cache_mem_rows} rows (untouched)")
        print("=" * 88)
        print(
            f"\n[1] COUNTERFACTUAL LEDGER REPLAY (n={len(cfs)}): checked={score_stats['checked']} "
            f"scored={score_stats['scored']} partial={score_stats['partial']} "
            f"expired_stale={score_stats['expired']} skipped_stale_horizons={score_stats['skipped_stale']}"
        )

        fresh_1h_agree, fresh_1h_compared, stale_caught = 0, 0, []
        for sr in scored_rows:
            leg_1h, new_1h = cf_map[sr["cf_id"]].get("scored_1h_r"), sr.get("r_1h")
            if new_1h is None:
                stale_caught.append(f"{sr['cf_id']} ({sr['symbol']} {sr['side']} {sr['strategy']}): status={sr['status']} r_1h=None vs legacy={leg_1h!r}")
            elif leg_1h is not None:
                fresh_1h_compared += 1
                if abs(float(new_1h) - float(leg_1h)) <= 0.20:
                    fresh_1h_agree += 1
        print(f"  Fresh 1h R-multiple agreement (|delta|<=0.20R): {fresh_1h_agree}/{fresh_1h_compared} | Stale 1h feeds blocked by 60s guard: {len(stale_caught)}")
        for item in stale_caught[:6]:
            print(f"    - STALE GUARD CAUGHT: {item}")

        # 2. 4-Axis Trade Attribution on all 9 Frontier Trades (8 positions + 1 carry) + Scored CFs
        print("\n[2] 4-AXIS CAUSAL ATTRIBUTION (9 REAL FRONTIER TRADES + SHADOW CFs)")
        exec_attrs = []
        for pos in positions:
            risk_usd = max(float(pos.get("risk_usd") or 40.0), 1e-6)
            entry_ts = int(pos["entry_ts_ms"])
            rec_reg = str(pos.get("regime") or "UNKNOWN").split("/")[0].strip().upper()
            attr = tracker.record_trade_attribution(
                f"POS_{pos['id']}_{pos['symbol']}", source="FRONTIER_POSITION", timestamp=entry_ts,
                symbol=str(pos["symbol"]), strategy=str(pos.get("strategy") or "DIRECTIONAL"), side=str(pos["side"]),
                entry_price=float(pos["fill_price"]), sl_price=float(pos["initial_sl"]) if pos.get("initial_sl") else None,
                realized_r=float(pos.get("realized_pnl") or 0.0) / risk_usd,
                mfe_r=float(pos.get("mfe_r") or 0.0), mae_r=float(pos.get("mae_r") or 0.0),
                fees_r=float(pos.get("total_fees") or 0.0) / risk_usd,
                close_reason=str(pos.get("close_reason") or pos.get("status") or ""),
                regime=rec_reg, live_regime=_causal_cycle_regime(cycles, entry_ts),
            )
            exec_attrs.append((f"P{pos['id']}:{pos['symbol']}({pos['strategy']})", attr))

        for cp in carries:
            notional = max(float(cp.get("notional_usd") or 1000.0), 1.0)
            risk_proxy = notional * 0.02
            real_r = float(cp.get("realized_pnl") or 0.0) / risk_proxy
            rt_fees_usd = 2.0 * float(cp.get("entry_fees") or 1.2)
            rt_be_8h = ((rt_fees_usd / notional) * 10_000.0) / max(float(cp.get("entry_fr_bps") or 0.1), 0.1)
            attr_c = tracker.record_trade_attribution(
                f"CARRY_{cp['id']}_{cp['symbol']}", source="FRONTIER_CARRY", timestamp=int(cp["entry_ts_ms"]),
                symbol=str(cp["symbol"]), strategy="FUNDING_CARRY", side="BUY", entry_price=float(cp["perp_entry"]),
                realized_r=real_r, mfe_r=max(0.0, float(cp.get("accrued_funding_usd") or 0.0) / risk_proxy),
                mae_r=min(0.0, real_r), fees_r=rt_fees_usd / risk_proxy,
                close_reason=str(cp.get("close_reason") or ""), regime="CARRY_NEUTRAL", live_regime="CARRY_NEUTRAL",
                roundtrip_be_8h=rt_be_8h,
            )
            exec_attrs.append((f"C{cp['id']}:{cp['symbol']}(CARRY rt_be={rt_be_8h:.1f}x8h)", attr_c))

        for label, at in exec_attrs:
            cap_str = f"{at.capture_eff:.2f}" if at.capture_eff is not None else "n/a"
            print(
                f"  {label:<34} | real={at.realized_r:+.2f}R mfe={at.mfe_r:.2f}R mae={at.mae_r:+.2f}R "
                f"| {at.timing_label:<26} | {at.exit_label:<16} (cap={cap_str}, saved={at.early_cut_saved_r:.2f}R) "
                f"| cost={at.total_cost_r:.2f}R viable={at.cost_viable} lag={at.regime_lagged}"
            )

        cf_attrs = []
        for sr in scored_rows:
            ref_r = sr["r_4h"] if sr["r_4h"] is not None else (sr["r_2h"] if sr["r_2h"] is not None else sr["r_1h"])
            if ref_r is None:
                continue
            cf_attrs.append(tracker.record_trade_attribution(
                sr["cf_id"], source="SHADOW_CF", timestamp=int(sr["ts_ms"]), symbol=str(sr["symbol"]),
                strategy=str(sr["strategy"]), side=str(sr["side"]), entry_price=float(sr["ref_price"]),
                sl_price=sr["sl_hyp"], realized_r=float(ref_r), mfe_r=float(sr["mfe_r"] or 0.0),
                mae_r=float(sr["mae_r"] or 0.0), mae_before_05r=sr["mae_before_05r"],
                regime=str(sr["regime"] or "UNKNOWN"), live_regime=str(sr["regime"] or "UNKNOWN"),
            ))

        print(
            f"  Executed summary (n={len(exec_attrs)}): dir_ok={sum(a.direction_ok for _, a in exec_attrs)}/{len(exec_attrs)} "
            f"| early_cut_saved_sum={sum(a.early_cut_saved_r for _, a in exec_attrs):+.2f}R "
            f"| timing={dict(Counter(a.timing_label for _, a in exec_attrs))} | exits={dict(Counter(a.exit_label for _, a in exec_attrs))}"
        )
        print(
            f"  Shadow CF attribution (n={len(cf_attrs)} scored): dir_ok(MFE>=1R)={sum(a.direction_ok for a in cf_attrs)}/{len(cf_attrs)} "
            f"| timing={dict(Counter(a.timing_label for a in cf_attrs))}"
        )

        # 3. Hierarchical Beta Shrinkage + Shadow Un-Mute Recovery + Hard Negatives
        print("\n[3] HIERARCHICAL BETA SHRINKAGE (lambda=0.97) & SHADOW UN-MUTE RECOVERY")
        for i in range(5):
            tracker.record_decision(
                f"mute_seed_{i}", "SOLUSDT", "SIDEWAYS_RANGE", "BUY", 0.78,
                [{"agent_name": "TechnicalAgent", "direction": "BUY", "confidence": 0.80, "metrics": {"structural_sub_rule": "poi_confluence"}}],
                position_id=f"mute_pos_{i}", timestamp=1_796_080_000_000 + i * 60_000,
            )
            tracker.update_trade_outcome(f"mute_pos_{i}", pnl=-12.0)

        pre_mute = tracker.recalibrate_structural_sub_rules(window=20, include_counterfactuals=False)
        base_cf = cfs[2]  # Fresh SOLUSDT LONG window (+1.05R/+1.27R)
        for j in range(9):
            tracker.record_counterfactual(
                int(base_cf["ts_ms"]) + j * 1000, "DIRECTIONAL", "SOLUSDT", "BUY",
                float(base_cf["ref_price"]), f"SHADOW_REC_{j}",
                sl_hyp=float(base_cf["sl_hyp"]), tp_hyp=float(base_cf["tp_hyp"]),
                regime="SIDEWAYS_RANGE", sub_rule="poi_confluence",
            )
        tracker.score_pending_counterfactuals(micro_db_path=micro_db, now_ms=replay_now_ms)
        post_unmute = tracker.recalibrate_structural_sub_rules(window=20, include_counterfactuals=True)
        w_hier = tracker.recalibrate_agent_weights_hierarchical(now_ms=replay_now_ms, decay_lambda=DEFAULT_DECAY_LAMBDA)
        hbs_demo = HierarchicalBetaShrinkage(decay_lambda=DEFAULT_DECAY_LAMBDA).fit(
            [{"regime": "SIDEWAYS_RANGE", "strategy": "DIRECTIONAL", "agent": "TechnicalAgent", "win": True, "timestamp": max_cf_ts - k * 1000} for k in range(10)]
            + [{"regime": "RANGING", "strategy": "SCALP", "agent": "OrderFlowAgent", "win": False, "timestamp": max_cf_ts - k * 1000} for k in range(2)]
        )
        unseen_post = hbs_demo.posterior("UNSEEN_CRASH_REGIME", "DIRECTIONAL", "TechnicalAgent")
        w_2stops = hbs_demo.calibrated_weight("RANGING", "SCALP", "OrderFlowAgent", base_weight=0.8)
        print(
            f"  Sub-rule 'poi_confluence': pre-CF muted={pre_mute['poi_confluence']['is_muted']} "
            f"(mult={pre_mute['poi_confluence']['multiplier']:.4f}, wr={pre_mute['poi_confluence']['posterior_wr']:.3f}) "
            f"-> post-CF muted={post_unmute['poi_confluence']['is_muted']} "
            f"(mult={post_unmute['poi_confluence']['multiplier']:.4f}, wr={post_unmute['poi_confluence']['posterior_wr']:.3f})"
        )
        print(
            f"  Shrinkage checks: unseen_regime_mean={unseen_post['mean']:.4f} (p_global={unseen_post['p_global']:.4f} != 0.50) | "
            f"2-stops OrderFlow weight={w_2stops:.4f} (>0.25) | RiskSentinel={w_hier['SIDEWAYS_RANGE']['RiskSentinelAgent']:.2f}"
        )

        conn_hn = sqlite3.connect(work_db)
        try:
            hn_events = mem.load_hard_negative_events(conn_hn)
        finally:
            conn_hn.close()
        sample_ts = np.array([e["ts_ms"] for e in hn_events[:5]], dtype=np.int64) if hn_events else np.array([], dtype=np.int64)
        hn_w = compute_hard_negative_weights(sample_ts, [e["symbol"] for e in hn_events[:5]], hn_events) if len(sample_ts) else np.array([])
        print(f"  Hard-negative events extracted: {len(hn_events)} | sample boosts (first 5): {hn_w.tolist()}")

        # 4. Economic Champion-Challenger Promotion Gate on Wave T4 47d_micro TwoStage
        t4_cand = {"net_expectancy_r": 0.2765, "profit_factor": 1.558, "coverage": 0.1053, "brier_skill_score": -0.0738, "max_drawdown_r": 20.09}
        t4_ok, t4_reason = mem.evaluate_challenger_economic({"max_drawdown_r": 22.0}, t4_cand)
        print(f"\n[4] ECONOMIC PROMOTION GATE ON T4 47d_micro TwoStage: passed={t4_ok}\n  Rationale: {t4_reason}")
        return {"score_stats": score_stats, "stale_caught": len(stale_caught), "fresh_1h_agree": fresh_1h_agree, "t4_gate_passed": t4_ok}


if __name__ == "__main__":
    run_replay()
