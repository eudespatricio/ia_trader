"""tests/test_patch_s7_postmortem_hardening.py
Independent Behavioral Test Suite for Patch S7 Post-Mortem Hardening.

Covers 4 contracts strictly via public interfaces and isolated tmp_path state:
1. learning_tracker.LearningTracker: Ridge hardening (floors, priors below min_samples, DB read clamping, contextual bounds).
2. consensus_judge.ConsensusJudge: Block TechnicalAgent+OnChainAgent-only consensus by default, with rollback switch and 3rd-voter unblock.
3. scripts.run_paper_simulation.PaperTradingDaemon: Directional near-S/R filter unit invariants, fail-open edge cases, and evaluate_swing_opportunities e2e.
4. rollback_guard.RollbackGuard: Streak baseline & equity reset persistence, post-reset counting, WIN auto-clear, and legacy DB auto-migration.
"""

from __future__ import annotations

import asyncio
import inspect
import math
import os
import sqlite3
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.base_agent import AgentSignal
from consensus_judge import ConsensusJudge
from learning_tracker import LearningTracker
from rollback_guard import RollbackGuard
import scripts.run_paper_simulation as rps
from smart_trade import PaperTradingEngine


# ============================================================================
# Shared Helpers
# ============================================================================

def _sig(
    name: str,
    direction: str,
    confidence: float = 0.80,
    weight: float = 1.0,
    is_veto: bool = False,
) -> AgentSignal:
    return AgentSignal(
        agent_name=name,
        direction=direction,
        confidence=confidence,
        weight=weight,
        rationale=f"{name} {direction} ({confidence:.2f})",
        is_veto=is_veto,
    )


def _record_closed_trade(
    tracker: LearningTracker,
    idx: int,
    regime: str,
    consensus_dir: str,
    outcome: str,
    signals: List[AgentSignal],
    ts_ms: int,
) -> None:
    pos_id = f"pos_{idx}"
    tracker.record_decision(
        decision_id=f"dec_{idx}",
        symbol="BTCUSDT",
        regime=regime,
        consensus_direction=consensus_dir,
        consensus_confidence=0.80,
        agent_signals=signals,
        position_id=pos_id,
        timestamp=ts_ms,
    )
    pnl = 120.0 if outcome == "WIN" else -100.0
    tracker.update_trade_outcome(pos_id, pnl=pnl, outcome_label=outcome)


# ============================================================================
# Contract 1: learning_tracker.LearningTracker Ridge Hardening
# ============================================================================

class TestLearningTrackerRidgeHardening:
    def test_class_constants_and_defaults(self):
        assert LearningTracker.PRIMARY_AGENT_MIN_WEIGHT == pytest.approx(0.50)
        assert LearningTracker.RIDGE_LAMBDA == pytest.approx(0.50)
        assert LearningTracker.MIN_SAMPLES_FOR_WEIGHTS == 12
        assert LearningTracker.MAX_CALIBRATED_WEIGHT == pytest.approx(2.00)

    @pytest.mark.parametrize("n_samples", [8, 11])
    def test_below_min_samples_returns_default_base_weights(self, tmp_path, n_samples: int):
        db_path = str(tmp_path / f"lt_small_{n_samples}.db")
        tracker = LearningTracker(db_path=db_path)
        now_ms = int(time.time() * 1000)

        # Every trade: consensus BUY -> LOSS (realized target = -1),
        # TechnicalAgent votes BUY (0% accurate), MacroAgent votes SELL (100% accurate).
        for i in range(n_samples):
            sigs = [
                _sig("TechnicalAgent", "BUY", 0.90, weight=1.0),
                _sig("OrderFlowAgent", "BUY", 0.85, weight=0.8),
                _sig("MacroAgent", "SELL", 0.90, weight=0.7),
            ]
            _record_closed_trade(
                tracker,
                idx=i,
                regime="BEAR_TREND",
                consensus_dir="BUY",
                outcome="LOSS",
                signals=sigs,
                ts_ms=now_ms - (n_samples - i) * 60_000,
            )

        recal = tracker.recalibrate_agent_weights(now_ms=now_ms)
        bear_recal = recal["BEAR_TREND"]
        bear_read = tracker.get_calibrated_weights_for_regime("BEAR_TREND", now_ms=now_ms)

        for agent_name, expected_w in LearningTracker.DEFAULT_BASE_WEIGHTS.items():
            assert bear_recal[agent_name] == pytest.approx(expected_w), (
                f"recalibrate below {LearningTracker.MIN_SAMPLES_FOR_WEIGHTS} must return prior for {agent_name}"
            )
            assert bear_read[agent_name] == pytest.approx(expected_w), (
                f"get_calibrated_weights_for_regime below {LearningTracker.MIN_SAMPLES_FOR_WEIGHTS} "
                f"must return prior for {agent_name}"
            )
        assert bear_read["RiskSentinelAgent"] == pytest.approx(1.5)

    def test_primary_agents_never_drop_below_floor_at_15_samples(self, tmp_path):
        db_path = str(tmp_path / "lt_15.db")
        tracker = LearningTracker(db_path=db_path)
        now_ms = int(time.time() * 1000)

        # 15 trades in BEAR_TREND: TechnicalAgent and OrderFlowAgent lose 100%,
        # while MacroAgent wins 100%.
        for i in range(15):
            sigs = [
                _sig("TechnicalAgent", "BUY", 0.95, weight=1.0),
                _sig("OrderFlowAgent", "BUY", 0.95, weight=0.8),
                _sig("MacroAgent", "SELL", 0.95, weight=0.7),
            ]
            _record_closed_trade(
                tracker,
                idx=i,
                regime="BEAR_TREND",
                consensus_dir="BUY",
                outcome="LOSS",
                signals=sigs,
                ts_ms=now_ms - (15 - i) * 60_000,
            )

        recal = tracker.recalibrate_agent_weights(now_ms=now_ms)["BEAR_TREND"]
        read_back = tracker.get_calibrated_weights_for_regime("BEAR_TREND", now_ms=now_ms)

        assert recal["TechnicalAgent"] >= LearningTracker.PRIMARY_AGENT_MIN_WEIGHT
        assert recal["OrderFlowAgent"] >= LearningTracker.PRIMARY_AGENT_MIN_WEIGHT
        assert read_back["TechnicalAgent"] >= LearningTracker.PRIMARY_AGENT_MIN_WEIGHT
        assert read_back["OrderFlowAgent"] >= LearningTracker.PRIMARY_AGENT_MIN_WEIGHT
        assert read_back["RiskSentinelAgent"] == pytest.approx(1.5)
        assert recal["MacroAgent"] > LearningTracker.DEFAULT_BASE_WEIGHTS["MacroAgent"]
        assert recal["MacroAgent"] <= LearningTracker.MAX_CALIBRATED_WEIGHT

    def test_old_db_row_below_floor_clamped_on_read(self, tmp_path):
        db_path = str(tmp_path / "lt_legacy_row.db")
        tracker = LearningTracker(db_path=db_path)
        now_ms = int(time.time() * 1000)

        # Insert 1 closed trade within TTL so regime calibration is not considered stale
        _record_closed_trade(
            tracker,
            idx=0,
            regime="BEAR_TREND",
            consensus_dir="SELL",
            outcome="WIN",
            signals=[_sig("TechnicalAgent", "SELL", 0.80)],
            ts_ms=now_ms - 60_000,
        )

        # Simulate legacy collapsed weights persisted before Patch S7
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO agent_regime_weights
                    (regime, agent_name, weight, accuracy, total_samples, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                ("BEAR_TREND", "TechnicalAgent", 0.19, 0.25, 15, now_ms),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO agent_regime_weights
                    (regime, agent_name, weight, accuracy, total_samples, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                ("BEAR_TREND", "OrderFlowAgent", 0.22, 0.30, 15, now_ms),
            )
            conn.commit()

        weights = tracker.get_calibrated_weights_for_regime("BEAR_TREND", now_ms=now_ms)
        assert weights["TechnicalAgent"] == pytest.approx(LearningTracker.PRIMARY_AGENT_MIN_WEIGHT)
        assert weights["OrderFlowAgent"] == pytest.approx(LearningTracker.PRIMARY_AGENT_MIN_WEIGHT)
        assert weights["RiskSentinelAgent"] == pytest.approx(1.5)

    def test_contextual_agents_allowed_down_to_0_10_and_up_to_2_00(self, tmp_path):
        # 1) Losing contextual agent (OnChainAgent) can drop below 0.50 down toward 0.10
        db_low = str(tmp_path / "lt_ctx_low.db")
        tracker_low = LearningTracker(db_path=db_low)
        now_ms = int(time.time() * 1000)

        for i in range(15):
            sigs = [
                _sig("TechnicalAgent", "SELL", 0.95, weight=1.0),
                _sig("OnChainAgent", "BUY", 0.95, weight=0.5),
            ]
            _record_closed_trade(
                tracker_low,
                idx=i,
                regime="BEAR_TREND",
                consensus_dir="SELL",
                outcome="WIN",
                signals=sigs,
                ts_ms=now_ms - (15 - i) * 60_000,
            )

        w_low = tracker_low.recalibrate_agent_weights(now_ms=now_ms)["BEAR_TREND"]
        assert 0.10 <= w_low["OnChainAgent"] < LearningTracker.PRIMARY_AGENT_MIN_WEIGHT

        # 2) Winning contextual agent (MacroAgent) can calibrate up to 2.00
        db_high = str(tmp_path / "lt_ctx_high.db")
        tracker_high = LearningTracker(db_path=db_high)
        for i in range(15):
            # Target y = -1; MacroAgent votes SELL with low conf (0.40) so optimal w > prior toward 2.00
            sigs = [_sig("MacroAgent", "SELL", 0.40, weight=0.7)]
            _record_closed_trade(
                tracker_high,
                idx=i,
                regime="BEAR_TREND",
                consensus_dir="SELL",
                outcome="WIN",
                signals=sigs,
                ts_ms=now_ms - (15 - i) * 60_000,
            )

        w_high = tracker_high.recalibrate_agent_weights(now_ms=now_ms)["BEAR_TREND"]
        assert LearningTracker.DEFAULT_BASE_WEIGHTS["MacroAgent"] < w_high["MacroAgent"] <= LearningTracker.MAX_CALIBRATED_WEIGHT


# ============================================================================
# Contract 2: consensus_judge.ConsensusJudge Tech + OnChain-Only Block
# ============================================================================

class TestConsensusBlockOnchainTechOnly:
    def test_default_block_onchain_tech_only_is_true(self):
        judge = ConsensusJudge()
        assert judge.block_onchain_tech_only is True

    @pytest.mark.parametrize("direction", ["SELL", "BUY"])
    def test_blocks_only_technical_plus_onchain(self, direction: str):
        judge = ConsensusJudge()
        signals = [
            _sig("RiskSentinelAgent", "HOLD", 0.50, weight=1.5, is_veto=False),
            _sig("TechnicalAgent", direction, 0.90, weight=1.0),
            _sig("OnChainAgent", direction, 0.90, weight=0.5),
            _sig("OrderFlowAgent", "HOLD", 0.50, weight=0.8),
            _sig("MacroAgent", "HOLD", 0.50, weight=0.6),
            _sig("SentimentAgent", "HOLD", 0.50, weight=0.6),
        ]
        dec = judge.judge_deterministic(signals)
        assert abs(dec.aggregated_score) > judge.min_consensus_threshold
        assert dec.is_vetoed is False
        assert dec.direction == "HOLD"
        assert dec.confidence == pytest.approx(0.50)

    @pytest.mark.parametrize("direction", ["SELL", "BUY"])
    def test_rollback_switch_allows_technical_plus_onchain_when_false(self, direction: str):
        judge = ConsensusJudge(block_onchain_tech_only=False)
        signals = [
            _sig("RiskSentinelAgent", "HOLD", 0.50, weight=1.5, is_veto=False),
            _sig("TechnicalAgent", direction, 0.90, weight=1.0),
            _sig("OnChainAgent", direction, 0.90, weight=0.5),
            _sig("OrderFlowAgent", "HOLD", 0.50, weight=0.8),
            _sig("MacroAgent", "HOLD", 0.50, weight=0.6),
            _sig("SentimentAgent", "HOLD", 0.50, weight=0.6),
        ]
        dec = judge.judge_deterministic(signals)
        assert dec.direction == direction
        assert dec.confidence > 0.50

    @pytest.mark.parametrize("direction", ["SELL", "BUY"])
    @pytest.mark.parametrize("third_voter", ["OrderFlowAgent", "MacroAgent", "SentimentAgent"])
    def test_third_confirming_voter_unblocks_tech_plus_onchain(self, direction: str, third_voter: str):
        judge = ConsensusJudge()
        others = {
            "OrderFlowAgent": ("HOLD", 0.8),
            "MacroAgent": ("HOLD", 0.6),
            "SentimentAgent": ("HOLD", 0.6),
        }
        others[third_voter] = (direction, others[third_voter][1])

        signals = [
            _sig("RiskSentinelAgent", "HOLD", 0.50, weight=1.5, is_veto=False),
            _sig("TechnicalAgent", direction, 0.85, weight=1.0),
            _sig("OnChainAgent", direction, 0.85, weight=0.5),
            _sig("OrderFlowAgent", others["OrderFlowAgent"][0], 0.80, weight=others["OrderFlowAgent"][1]),
            _sig("MacroAgent", others["MacroAgent"][0], 0.80, weight=others["MacroAgent"][1]),
            _sig("SentimentAgent", others["SentimentAgent"][0], 0.80, weight=others["SentimentAgent"][1]),
        ]
        dec = judge.judge_deterministic(signals)
        assert dec.direction == direction
        assert dec.confidence > 0.50

    @pytest.mark.parametrize("direction", ["SELL", "BUY"])
    @pytest.mark.parametrize("partner", ["OrderFlowAgent", "MacroAgent", "SentimentAgent"])
    def test_tech_plus_non_onchain_partner_alone_passes(self, direction: str, partner: str):
        judge = ConsensusJudge()
        signals = [
            _sig("RiskSentinelAgent", "HOLD", 0.50, weight=1.5, is_veto=False),
            _sig("TechnicalAgent", direction, 0.85, weight=1.0),
            _sig(partner, direction, 0.85, weight=0.8),
            _sig("OnChainAgent", "HOLD", 0.50, weight=0.5),
        ]
        dec = judge.judge_deterministic(signals)
        assert dec.direction == direction
        assert dec.confidence > 0.50


# ============================================================================
# Contract 3: PaperTradingDaemon Directional Near-S/R Filter
# ============================================================================

class FakeLoader:
    """Minimal loader named FakeLoader for offline daemon tests."""

    def __init__(self, data_by_key: Optional[Dict[Tuple[str, str], pd.DataFrame]] = None):
        self.data_by_key = data_by_key or {}

    async def get_candles(self, symbol: str, timeframe: str, limit: int = 1000, exchange: str = "binance"):
        df = self.data_by_key.get((symbol, timeframe))
        return df.copy() if df is not None else pd.DataFrame()

    async def close(self):
        return None


class _MatchTape:
    def __init__(self, db_path: str):
        self.db_path = db_path

    def evaluate(self, symbol, direction, now_ms=None, allow_live_fallback=True):
        return {
            "vote": direction,
            "status": "OK",
            "reason": "ok",
            "features": {
                "taker_imb_5m": 0.35 if direction == "BUY" else -0.35,
                "book_imb_10": 0.25 if direction == "BUY" else -0.25,
                "microprice_dev": 0.5,
                "spread_bps": 1.0,
            },
        }


def _make_closed_1h_df(n_bars: int = 280, close_price: float = 100.0) -> pd.DataFrame:
    bar_ms = rps.SWING_BAR_MS
    now_ms = int(time.time() * 1000)
    last_closed_open = ((now_ms // bar_ms) - 1) * bar_ms
    start = last_closed_open - (n_bars - 1) * bar_ms
    rows = []
    for i in range(n_bars):
        ts = start + i * bar_ms
        # Gentle drift so indicators (RSI, ATR, SMA200) are finite and non-zero
        px = close_price + 0.02 * (i - n_bars / 2) + 0.1 * math.sin(i / 5.0)
        rows.append({
            "timestamp": ts,
            "open": px - 0.2,
            "high": px + 0.6,
            "low": px - 0.6,
            "close": px,
            "volume": 1000.0 + (i % 10) * 50.0,
        })
    return pd.DataFrame(rows)


def _funnel_count(engine: PaperTradingEngine, strategy: str, stage: str) -> int:
    engine.funnel_flush()
    with sqlite3.connect(engine.db_path) as con:
        row = con.execute(
            "SELECT COALESCE(SUM(count), 0) FROM signal_funnel WHERE strategy = ? AND stage = ?",
            (strategy, stage),
        ).fetchone()
    return int(row[0]) if row else 0


class TestDirectionalNearSrFilter:
    def test_constant_and_default_flag(self, tmp_path, monkeypatch):
        assert rps.DIRECTIONAL_MIN_DIST_SR_PCT == pytest.approx(0.50)
        sig = inspect.signature(rps.PaperTradingDaemon.__init__)
        assert sig.parameters["enforce_directional_sr_filter"].default is True
        assert sig.parameters["directional_min_dist_sr_pct"].default == pytest.approx(0.50)

        monkeypatch.setattr(rps.PaperTradingDaemon, "_scalp_ml15_paths", staticmethod(lambda: []))
        eng = PaperTradingEngine(initial_capital=50_000.0, db_path=str(tmp_path / "def.db"), restore=False)
        daemon = rps.PaperTradingDaemon(
            poll_interval_seconds=0.01,
            engine=eng,
            loader=FakeLoader(),
            tape_agent=_MatchTape(str(tmp_path / "micro.db")),
            enable_realtime_monitor=False,
        )
        assert daemon.enforce_directional_sr_filter is True
        assert daemon.directional_min_dist_sr_pct == pytest.approx(0.50)

    @pytest.mark.parametrize("dist,should_block", [(0.0, True), (0.27, True), (0.49, True), (0.50, False), (0.85, False)])
    def test_sell_dist_support_threshold(self, dist: float, should_block: bool):
        latest = {"dist_support_pct": dist, "nearest_ssl": 99.0}
        res = rps.PaperTradingDaemon._directional_near_sr_blocked("SELL", latest)
        if should_block:
            assert isinstance(res, str) and len(res) > 0
        else:
            assert res is None

    @pytest.mark.parametrize("dist,should_block", [(0.0, True), (0.15, True), (0.49, True), (0.50, False), (1.20, False)])
    def test_buy_dist_resistance_threshold(self, dist: float, should_block: bool):
        latest = {"dist_resistance_pct": dist, "nearest_bsl": 101.0}
        res = rps.PaperTradingDaemon._directional_near_sr_blocked("BUY", latest)
        if should_block:
            assert isinstance(res, str) and len(res) > 0
        else:
            assert res is None

    def test_symmetry_and_fail_open_edge_cases(self):
        fn = rps.PaperTradingDaemon._directional_near_sr_blocked

        # Symmetry: SELL ignores dist_resistance_pct; BUY ignores dist_support_pct
        assert fn("SELL", {"dist_resistance_pct": 0.05, "dist_support_pct": 0.80, "nearest_ssl": 99.0}) is None
        assert fn("SELL", {"dist_resistance_pct": 0.05, "nearest_bsl": 100.05}) is None
        assert fn("BUY", {"dist_support_pct": 0.05, "dist_resistance_pct": 0.80, "nearest_bsl": 101.0}) is None
        assert fn("BUY", {"dist_support_pct": 0.05, "nearest_ssl": 99.95}) is None

        # Fail-open on NaN / None / missing / non-numeric
        for bad in (float("nan"), float("inf"), None, "invalid"):
            assert fn("SELL", {"dist_support_pct": bad, "nearest_ssl": 99.0}) is None
            assert fn("BUY", {"dist_resistance_pct": bad, "nearest_bsl": 101.0}) is None
        assert fn("SELL", {}) is None
        assert fn("BUY", {}) is None

        # Fail-open when structural level <= 0 even if dist == 0.0
        assert fn("SELL", {"dist_support_pct": 0.0, "nearest_ssl": 0.0}) is None
        assert fn("SELL", {"dist_support_pct": 0.0, "nearest_ssl": -1.0}) is None
        assert fn("BUY", {"dist_resistance_pct": 0.0, "nearest_bsl": 0.0}) is None
        assert fn("BUY", {"dist_resistance_pct": 0.0, "nearest_bsl": -5.0}) is None

    def test_fallback_to_dir_sig_technical_agent_metrics(self):
        fn = rps.PaperTradingDaemon._directional_near_sr_blocked
        latest_missing = {"nearest_ssl": 99.7, "nearest_bsl": 102.0}
        dir_sig_block = {
            "contributing_agents": [
                {"agent_name": "MacroAgent", "metrics": {"dist_support_pct": 5.0}},
                {"agent_name": "TechnicalAgent", "metrics": {"dist_support_pct": 0.27}},
            ]
        }
        assert fn("SELL", latest_missing, dir_sig=dir_sig_block) is not None

        dir_sig_allow = {
            "contributing_agents": [
                {"agent_name": "TechnicalAgent", "metrics": {"dist_support_pct": 0.50}},
            ]
        }
        assert fn("SELL", latest_missing, dir_sig=dir_sig_allow) is None

        dir_sig_buy_block = {
            "contributing_agents": [
                {"agent_name": "TechnicalAgent", "metrics": {"dist_resistance_pct": 0.15}},
            ]
        }
        assert fn("BUY", latest_missing, dir_sig=dir_sig_buy_block) is not None

    @pytest.mark.parametrize("enforce_flag", [True, False])
    def test_evaluate_swing_opportunities_e2e(self, tmp_path, monkeypatch, enforce_flag: bool):
        monkeypatch.setattr(rps.PaperTradingDaemon, "_scalp_ml15_paths", staticmethod(lambda: []))

        df_1h = _make_closed_1h_df(n_bars=280, close_price=100.0)
        loader = FakeLoader({("BTCUSDT", "1h"): df_1h})
        eng = PaperTradingEngine(
            initial_capital=50_000.0,
            db_path=str(tmp_path / f"e2e_{enforce_flag}.db"),
            restore=False,
            max_concurrent_positions=10,
        )

        class MockCore:
            def evaluate_multi_strategy(self, symbol, current_price, context, annualized_funding_rate=0.0, timestamp=0):
                atr_val = max(float(context.get("atr_14", 1.0) or 1.0), 1.0)
                return {
                    "symbol": symbol,
                    "timestamp": timestamp,
                    "current_price": current_price,
                    "regime": "BEAR_TREND",
                    "directional_signal": {
                        "signal_id": f"sig_{symbol}_{timestamp}",
                        "timestamp": timestamp,
                        "symbol": symbol,
                        "direction": "SELL",
                        "entry_price": current_price,
                        "stop_loss": current_price + 1.5 * atr_val,
                        "take_profit": current_price - 2.0 * atr_val,
                        "atr": atr_val,
                        "confidence": 0.85,
                        "consensus_score": -0.75,
                        "position_size": 10.0,
                        "risk_dollars": 100.0,
                        "rationale": "Mocked high-confidence SELL near support",
                        "is_vetoed": False,
                        "contributing_agents": [
                            {"agent_name": "TechnicalAgent", "direction": "SELL", "confidence": 0.85, "metrics": {"dist_support_pct": 0.27}},
                            {"agent_name": "OrderFlowAgent", "direction": "SELL", "confidence": 0.80, "metrics": {}},
                        ],
                        "metrics": {},
                    },
                }

        eng.core = MockCore()
        daemon = rps.PaperTradingDaemon(
            poll_interval_seconds=0.01,
            engine=eng,
            loader=loader,
            tape_agent=_MatchTape(str(tmp_path / f"micro_{enforce_flag}.db")),
            enable_realtime_monitor=False,
            enforce_directional_sr_filter=enforce_flag,
        )
        daemon.core_symbols = ["BTCUSDT"]

        orig_compute = daemon.fe.compute_all_features

        def _compute_with_near_support(df, drop_na=False):
            feat = orig_compute(df, drop_na=drop_na)
            if not feat.empty:
                feat = feat.copy()
                last_close = float(feat["close"].iloc[-1])
                feat["dist_support_pct"] = 0.27
                feat["nearest_ssl"] = last_close * 0.9973
                feat["dist_resistance_pct"] = 3.50
                feat["nearest_bsl"] = last_close * 1.035
            return feat

        daemon.fe.compute_all_features = _compute_with_near_support

        asyncio.run(daemon.evaluate_swing_opportunities())

        if enforce_flag:
            assert len(daemon.engine.positions) == 0
            assert _funnel_count(daemon.engine, "DAY_TRADE", "reject:gate_blocked") == 1
            assert _funnel_count(daemon.engine, "DAY_TRADE", "executed") == 0
        else:
            assert len(daemon.engine.positions) == 1
            assert _funnel_count(daemon.engine, "DAY_TRADE", "reject:gate_blocked") == 0
            assert _funnel_count(daemon.engine, "DAY_TRADE", "executed") == 1


# ============================================================================
# Contract 4: RollbackGuard Streak Baseline Reset & Auto-Migration
# ============================================================================

def _telemetry(
    streak_type: str,
    streak_count: int,
    equity: float = 10195.80,
    current_dd: float = 0.0,
) -> Dict[str, Any]:
    return {
        "current_drawdown_pct": current_dd,
        "max_drawdown_pct": current_dd,
        "max_consecutive_losses": streak_count if streak_type == "LOSS" else 0,
        "current_streak_type": streak_type,
        "current_streak_count": streak_count,
        "total_trades": 20,
        "win_rate": 50.0,
        "profit_factor": 1.1,
        "rolling_trades_count": 5,
        "rolling_win_rate": 50.0,
        "rolling_profit_factor": 1.1,
        "current_equity": equity,
    }


class TestRollbackGuardStreakBaselineReset:
    def test_reset_persists_baseline_and_survives_reinstantiation(self, tmp_path):
        db_path = str(tmp_path / "rg_reset.db")
        rg = RollbackGuard(db_path=db_path)

        # 4 consecutive losses trip COOLDOWN
        st = rg.evaluate_telemetry(_telemetry("LOSS", 4, equity=10195.80))
        assert st.state == "COOLDOWN"
        assert st.is_trading_allowed is False
        assert st.consecutive_losses == 4

        # Operator resets with current_loss_streak=4 and current_equity=10195.80
        rg.reset_circuit_breaker(
            operator_note="postmortem reset",
            current_loss_streak=4,
            current_equity=10195.80,
        )
        assert rg.status.state == "CLEAR"
        assert rg.status.is_trading_allowed is True
        assert rg.status.consecutive_losses == 0
        assert rg.status.daily_drawdown_pct == pytest.approx(0.0)
        assert rg.loss_streak_baseline == 4
        assert rg.day_start_equity == pytest.approx(10195.80)

        # Verify persisted in SQLite
        with sqlite3.connect(db_path) as con:
            row = con.execute("SELECT state, is_trading_allowed, loss_streak_baseline FROM circuit_breaker_state WHERE id=1").fetchone()
            assert row == ("CLEAR", 1, 4)

        # Re-instantiate on the same DB and re-evaluate the same 4 historical losses
        rg2 = RollbackGuard(db_path=db_path)
        assert rg2.loss_streak_baseline == 4
        assert rg2.day_start_equity == pytest.approx(10195.80)

        st2 = rg2.evaluate_telemetry(_telemetry("LOSS", 4, equity=10195.80))
        assert st2.state == "CLEAR"
        assert st2.is_trading_allowed is True
        assert st2.consecutive_losses == 0
        assert st2.daily_drawdown_pct == pytest.approx(0.0)

    def test_subsequent_losses_count_from_zero_until_4_new_losses_trip_cooldown(self, tmp_path):
        db_path = str(tmp_path / "rg_subsequent.db")
        rg = RollbackGuard(db_path=db_path)

        rg.evaluate_telemetry(_telemetry("LOSS", 4, equity=10195.80))
        rg.reset_circuit_breaker(
            operator_note="reset before new trades",
            current_loss_streak=4,
            current_equity=10195.80,
        )

        st5 = rg.evaluate_telemetry(_telemetry("LOSS", 5, equity=10150.0))
        assert st5.state == "CLEAR"
        assert st5.is_trading_allowed is True
        assert st5.consecutive_losses == 1

        st7 = rg.evaluate_telemetry(_telemetry("LOSS", 7, equity=10100.0))
        assert st7.state == "CLEAR"
        assert st7.is_trading_allowed is True
        assert st7.consecutive_losses == 3

        st8 = rg.evaluate_telemetry(_telemetry("LOSS", 8, equity=10050.0))
        assert st8.state == "COOLDOWN"
        assert st8.is_trading_allowed is False
        assert st8.consecutive_losses == 4

    def test_win_breaks_streak_and_autoclears_baseline(self, tmp_path):
        db_path = str(tmp_path / "rg_win_clear.db")
        rg = RollbackGuard(db_path=db_path)

        rg.evaluate_telemetry(_telemetry("LOSS", 4, equity=10195.80))
        rg.reset_circuit_breaker(
            operator_note="reset",
            current_loss_streak=4,
            current_equity=10195.80,
        )
        assert rg.loss_streak_baseline == 4

        # A WIN breaks the old streak -> raw_losses=0 < 4 -> baseline auto-clears to 0
        st_win = rg.evaluate_telemetry(_telemetry("WIN", 1, equity=10250.0))
        assert st_win.state == "CLEAR"
        assert st_win.consecutive_losses == 0
        assert rg.loss_streak_baseline == 0

        # Reloading confirms baseline=0 persisted
        rg_reloaded = RollbackGuard(db_path=db_path)
        assert rg_reloaded.loss_streak_baseline == 0

        # 3 new losses stay CLEAR, 4th new loss trips COOLDOWN again
        st_3 = rg_reloaded.evaluate_telemetry(_telemetry("LOSS", 3, equity=10180.0))
        assert st_3.state == "CLEAR"
        assert st_3.consecutive_losses == 3

        st_4 = rg_reloaded.evaluate_telemetry(_telemetry("LOSS", 4, equity=10120.0))
        assert st_4.state == "COOLDOWN"
        assert st_4.is_trading_allowed is False
        assert st_4.consecutive_losses == 4

    def test_legacy_db_schema_without_loss_streak_baseline_automigrates(self, tmp_path):
        db_path = str(tmp_path / "rg_legacy.db")
        now_ms = int(time.time() * 1000)
        future_cd = now_ms + 3_600_000

        with sqlite3.connect(db_path) as con:
            con.execute("""
                CREATE TABLE circuit_breaker_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    state TEXT NOT NULL,
                    is_trading_allowed INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    cooldown_until INTEGER NOT NULL,
                    is_rollback_active INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                )
            """)
            con.execute(
                """
                INSERT INTO circuit_breaker_state
                    (id, state, is_trading_allowed, reason, cooldown_until, is_rollback_active, updated_at)
                VALUES (1, 'COOLDOWN', 0, 'legacy cooldown', ?, 0, ?)
                """,
                (future_cd, now_ms),
            )
            con.commit()

        rg = RollbackGuard(db_path=db_path)
        assert rg.status.state == "COOLDOWN"
        assert rg.status.is_trading_allowed is False
        assert rg.loss_streak_baseline == 0

        with sqlite3.connect(db_path) as con:
            cols = {row[1] for row in con.execute("PRAGMA table_info(circuit_breaker_state)").fetchall()}
        assert "loss_streak_baseline" in cols

        rg.reset_circuit_breaker(
            operator_note="migrated reset",
            current_loss_streak=4,
            current_equity=10195.80,
        )
        rg2 = RollbackGuard(db_path=db_path)
        st = rg2.evaluate_telemetry(_telemetry("LOSS", 4, equity=10195.80))
        assert st.state == "CLEAR"
        assert st.is_trading_allowed is True
        assert st.consecutive_losses == 0
        assert st.daily_drawdown_pct == pytest.approx(0.0)
