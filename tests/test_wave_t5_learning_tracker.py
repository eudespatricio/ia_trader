"""Independent TDD RED-phase test suite for Wave T5 (P2 Learning Tracker Upgrade)."""
from __future__ import annotations

import importlib, inspect, os, sqlite3, sys
from contextlib import closing
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agents.tape_reading_agent import TapeReadingAgent  # noqa: E402
from learning_tracker import LearningTracker, ModelEvolutionManager  # noqa: E402
from scripts.run_paper_simulation import PaperTradingDaemon  # noqa: E402
from smart_trade import PaperTradingEngine  # noqa: E402

T0 = 1_796_000_000_000  # Fixed deterministic ms epoch (post-S3)
H15M, H1H, H2H, H4H = 900_000, 3_600_000, 7_200_000, 14_400_000
EXPECTED_CF_COLS = {
    "cf_id", "ts_ms", "strategy", "symbol", "side", "regime", "ref_price", "sl_hyp", "tp_hyp",
    "reject_stage", "sub_rule", "agent_votes_json", "micro_snapshot_json", "status", "r_15m",
    "r_1h", "r_2h", "r_4h", "mfe_r", "mae_r", "mae_before_05r", "hit_tp1_first", "tick_age_ms", "scored_at",
}


def _make_micro_db(
    path: os.PathLike[str] | str,
    book_rows: Iterable[Tuple[int, str, float]] = (),
    tick_rows: Iterable[Tuple[int, str, float]] = (),
) -> str:
    """Create isolated rollback-journal SQLite micro DB (no WAL) for RO checks."""
    db_path = str(path)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("CREATE TABLE IF NOT EXISTS book_features (ts_ms INTEGER, symbol TEXT, mid REAL, spread_bps REAL, microprice_dev_bps REAL, PRIMARY KEY (ts_ms, symbol))")
        conn.execute("CREATE TABLE IF NOT EXISTS tick_agg (minute_ms INTEGER, symbol TEXT, buy_qty REAL, sell_qty REAL, buy_notional REAL, sell_notional REAL, n_trades INTEGER, vwap REAL, saturated INTEGER, PRIMARY KEY (minute_ms, symbol))")
        if book_rows:
            conn.executemany("INSERT OR REPLACE INTO book_features VALUES (?, ?, ?, 1.0, 0.0)", list(book_rows))
        if tick_rows:
            conn.executemany("INSERT OR REPLACE INTO tick_agg VALUES (?, ?, 10.0, 10.0, 1000.0, 1000.0, 20, ?, 0)", list(tick_rows))
        conn.commit()
    return db_path


def _cf_row(db_path: str, cf_id: str) -> Optional[Dict[str, Any]]:
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM counterfactual_ledger WHERE cf_id = ?", (cf_id,)).fetchone()
        return dict(row) if row is not None else None


def _agent_signals(sub_rule: str = "poi_confluence", tech_dir: str = "BUY", of_dir: str = "SELL") -> List[Dict[str, Any]]:
    return [
        {"agent_name": "TechnicalAgent", "direction": tech_dir, "confidence": 0.85, "metrics": {"structural_sub_rule": sub_rule}},
        {"agent_name": "OrderFlowAgent", "direction": of_dir, "confidence": 0.80, "metrics": {}},
        {"agent_name": "RiskSentinelAgent", "direction": "SELL", "confidence": 0.75, "metrics": {}},
    ]


def test_t5_counterfactual_ledger_schema_validation_and_dedupe(tmp_path) -> None:
    cl = importlib.import_module("counterfactual_ledger")
    assert cl.COUNTERFACTUAL_MAX_TICK_AGE_MS == 60_000
    assert cl.COUNTERFACTUAL_HORIZONS_MS == {"15m": H15M, "1h": H1H, "2h": H2H, "4h": H4H}
    assert cl.COUNTERFACTUAL_SCORE_INTERVAL_S == pytest.approx(900.0)

    db_path = str(tmp_path / "market.db")
    micro_db = _make_micro_db(tmp_path / "micro.db", book_rows=[(T0 + H15M, "BTCUSDT", 102.0)])
    ledger = cl.CounterfactualLedger(db_path=db_path, micro_db_path=micro_db)
    ledger.ensure_table()

    with closing(sqlite3.connect(db_path)) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(counterfactual_ledger)").fetchall()}
    assert EXPECTED_CF_COLS.issubset(cols)

    cf_long = ledger.record_counterfactual(
        T0, "directional", "btcusdt", "LONG", 100.0, "SUB_RULE_MUTED",
        sl_hyp=98.0, tp_hyp=104.0, regime="TRENDING_BULL", sub_rule="poi_confluence",
        agent_votes=_agent_signals(), micro_snapshot={"spread_bps": 1.2},
    )
    assert cf_long == f"DIRECTIONAL:BTCUSDT:BUY:{T0}:SUB_RULE_MUTED"
    assert ledger.record_counterfactual(T0 + 1, "scalp", "ethusdt", "SHORT", 2000.0, "VETO") == f"SCALP:ETHUSDT:SELL:{T0 + 1}:VETO"

    for bad_side in ("HOLD", "", "FLAT"):
        with pytest.raises(ValueError):
            ledger.record_counterfactual(T0, "directional", "BTCUSDT", bad_side, 100.0, "VETO")
    for bad_px in (0.0, -5.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            ledger.record_counterfactual(T0, "directional", "BTCUSDT", "BUY", bad_px, "VETO")

    # Score cf_long at 15m, then verify INSERT OR IGNORE preserves scored row
    ledger.score_pending(now_ms=T0 + H15M)
    scored_before = _cf_row(db_path, cf_long)
    assert scored_before is not None and scored_before["r_15m"] == pytest.approx(1.0)
    ledger.record_counterfactual(
        T0, "directional", "btcusdt", "BUY", 500.0, "SUB_RULE_MUTED",
        sl_hyp=400.0, sub_rule="overwritten", cf_id=cf_long,
    )
    after_dup = _cf_row(db_path, cf_long)
    assert after_dup is not None and after_dup["ref_price"] == pytest.approx(100.0)
    assert after_dup["sub_rule"] == "poi_confluence" and after_dup["r_15m"] == pytest.approx(1.0)


def test_t5_counterfactual_zero_lookahead_freshness_expired_and_ro_micro(tmp_path) -> None:
    cl = importlib.import_module("counterfactual_ledger")
    # 1) Zero-lookahead perturbation (ticks > now_ms and unclosed tick_agg) + RO micro DB check
    base_books = [(T0 + 300_000, "BTCUSDT", 99.5), (T0 + H15M, "BTCUSDT", 101.0), (T0 + H1H, "BTCUSDT", 103.0)]
    micro_a = _make_micro_db(
        tmp_path / "micro_a.db",
        book_rows=base_books + [(T0 + H1H + 1, "BTCUSDT", 500.0), (T0 + H2H, "BTCUSDT", 1.0)],
        tick_rows=[(T0 + H1H - 50_000, "BTCUSDT", 999.0)],  # closes at T0+H1H+10_000 (> now_ms)
    )
    micro_b = _make_micro_db(
        tmp_path / "micro_b.db",
        book_rows=base_books + [(T0 + H1H + 1, "BTCUSDT", 2.0), (T0 + H4H, "BTCUSDT", 800.0)],
        tick_rows=[(T0 + H1H - 50_000, "BTCUSDT", 1.0)],
    )
    db_a, db_b = str(tmp_path / "a.db"), str(tmp_path / "b.db")
    led_a = cl.CounterfactualLedger(db_path=db_a, micro_db_path=micro_a)
    led_b = cl.CounterfactualLedger(db_path=db_b, micro_db_path=micro_b)
    cid_a = led_a.record_counterfactual(T0, "DIR", "BTCUSDT", "BUY", 100.0, "G1", sl_hyp=98.0, tp_hyp=104.0)
    cid_b = led_b.record_counterfactual(T0, "DIR", "BTCUSDT", "BUY", 100.0, "G1", sl_hyp=98.0, tp_hyp=104.0)

    mtime_before = os.stat(micro_a).st_mtime_ns
    res_a = led_a.score_pending(now_ms=T0 + H1H)
    res_b = led_b.score_pending(now_ms=T0 + H1H)
    assert not os.path.exists(micro_a + "-wal") and not os.path.exists(micro_a + "-shm")
    assert os.stat(micro_a).st_mtime_ns == mtime_before

    row_a, row_b = _cf_row(db_a, cid_a), _cf_row(db_b, cid_b)
    assert row_a is not None and row_b is not None
    for k in ("r_15m", "r_1h", "r_2h", "r_4h", "mfe_r", "mae_r", "mae_before_05r", "hit_tp1_first", "status"):
        assert row_a[k] == row_b[k]
    assert row_a["r_15m"] == pytest.approx(0.5) and row_a["r_1h"] == pytest.approx(1.5)
    assert row_a["r_2h"] is None and row_a["r_4h"] is None and row_a["status"] == "PARTIAL"
    assert res_a["partial"] == 1 and res_b["partial"] == 1

    # Target-horizon lookahead: tick at target_15m + 1ms must not pollute r_15m
    micro_t = _make_micro_db(tmp_path / "micro_t.db", book_rows=[(T0 + H15M - 10_000, "BTCUSDT", 101.0), (T0 + H15M + 1, "BTCUSDT", 190.0)])
    led_t = cl.CounterfactualLedger(db_path=str(tmp_path / "t.db"), micro_db_path=micro_t)
    cid_t = led_t.record_counterfactual(T0, "DIR", "BTCUSDT", "BUY", 100.0, "G1", sl_hyp=98.0)
    led_t.score_pending(now_ms=T0 + H15M + 10_000)
    assert _cf_row(str(tmp_path / "t.db"), cid_t)["r_15m"] == pytest.approx(0.5)

    # 2) Strict 60_000ms freshness guard + closed tick_agg fallback + EXPIRED_STALE
    micro_f = _make_micro_db(
        tmp_path / "micro_f.db",
        book_rows=[(T0 + H15M - 61_000, "SOLUSDT", 105.0), (T0 + H15M - 60_000, "ETHUSDT", 104.0)],
        tick_rows=[(T0 + H15M - 90_000, "AVAXUSDT", 102.0), (T0 + H15M - 30_000, "DOGEUSDT", 120.0)],
    )
    db_f = str(tmp_path / "f.db")
    led_f = cl.CounterfactualLedger(db_path=db_f, micro_db_path=micro_f)
    c_stale = led_f.record_counterfactual(T0, "DIR", "SOLUSDT", "BUY", 100.0, "G1", sl_hyp=98.0)
    c_bound = led_f.record_counterfactual(T0, "DIR", "ETHUSDT", "BUY", 100.0, "G1", sl_hyp=98.0)
    c_fb = led_f.record_counterfactual(T0, "DIR", "AVAXUSDT", "BUY", 100.0, "G1", sl_hyp=98.0)
    c_unclosed = led_f.record_counterfactual(T0, "DIR", "DOGEUSDT", "BUY", 100.0, "G1", sl_hyp=98.0)
    res_f = led_f.score_pending(now_ms=T0 + H15M)
    assert _cf_row(db_f, c_stale)["r_15m"] is None and res_f["skipped_stale"] >= 1
    assert _cf_row(db_f, c_bound)["r_15m"] == pytest.approx(2.0)
    assert _cf_row(db_f, c_fb)["r_15m"] == pytest.approx(1.0)
    assert _cf_row(db_f, c_unclosed)["r_15m"] is None

    res_exp = led_f.score_pending(now_ms=T0 + H4H + 900_000)
    assert _cf_row(db_f, c_stale)["status"] == "EXPIRED_STALE" and res_exp["expired"] >= 1

    # 3) Missing micro DB returns zeroed counts cleanly
    led_miss = cl.CounterfactualLedger(db_path=str(tmp_path / "m.db"), micro_db_path=str(tmp_path / "nope.db"))
    led_miss.record_counterfactual(T0, "DIR", "BTCUSDT", "BUY", 100.0, "G1")
    assert led_miss.score_pending(now_ms=T0 + H1H) == {"checked": 0, "scored": 0, "partial": 0, "skipped_stale": 0, "expired": 0}


def test_t5_counterfactual_path_metrics_tiebreak_and_fetch_scored(tmp_path) -> None:
    cl = importlib.import_module("counterfactual_ledger")
    micro = _make_micro_db(
        tmp_path / "micro_p.db",
        book_rows=[
            # BTCUSDT BUY ref=100, sl=98 (denom=2), tp=104
            (T0 + 60_000, "BTCUSDT", 99.2), (T0 + 120_000, "BTCUSDT", 101.0),
            (T0 + 180_000, "BTCUSDT", 98.6), (T0 + 240_000, "BTCUSDT", 104.2),
            (T0 + H15M, "BTCUSDT", 102.0), (T0 + H1H, "BTCUSDT", 103.0),
            (T0 + H2H, "BTCUSDT", 101.0), (T0 + H4H, "BTCUSDT", 104.0),
            # ETHUSDT SELL ref=100, sl=102 (denom=2), tp=96 -> SL strictly first
            (T0 + 60_000, "ETHUSDT", 102.5), (T0 + 120_000, "ETHUSDT", 95.0), (T0 + H4H, "ETHUSDT", 98.0),
            # SOLUSDT BUY same-tick conservative tie (sl=tp=99, tick=99 -> 0)
            (T0 + 60_000, "SOLUSDT", 99.0), (T0 + H4H, "SOLUSDT", 101.0),
            # AVAXUSDT BUY missing sl/tp -> denom=ref*0.01=1.0, hit_tp1_first=None
            (T0 + H4H, "AVAXUSDT", 103.0),
            # XRPUSDT BUY ultra-tight sl=99.95 -> denom floor ref*0.002=0.2
            (T0 + H4H, "XRPUSDT", 100.4),
        ],
    )
    db_p = str(tmp_path / "p.db")
    led = cl.CounterfactualLedger(db_path=db_p, micro_db_path=micro)
    c_btc = led.record_counterfactual(T0, "DIR", "BTCUSDT", "BUY", 100.0, "G1", sl_hyp=98.0, tp_hyp=104.0, regime="TRENDING_BULL", sub_rule="poi_confluence")
    c_eth = led.record_counterfactual(T0, "SCALP", "ETHUSDT", "SELL", 100.0, "G1", sl_hyp=102.0, tp_hyp=96.0, regime="RANGING", sub_rule="sweep_trigger")
    c_sol = led.record_counterfactual(T0, "DIR", "SOLUSDT", "BUY", 100.0, "G1", sl_hyp=99.0, tp_hyp=99.0, regime="RANGING", sub_rule="tie_rule")
    c_avax = led.record_counterfactual(T0, "DIR", "AVAXUSDT", "BUY", 100.0, "G1", regime="TRENDING_BULL", sub_rule="poi_confluence")
    c_xrp = led.record_counterfactual(T0, "DIR", "XRPUSDT", "BUY", 100.0, "G1", sl_hyp=99.95, regime="RANGING", sub_rule="floor_rule")

    assert led.score_pending(now_ms=T0 + H4H)["scored"] == 5
    r_btc = _cf_row(db_p, c_btc)
    assert r_btc["status"] == "SCORED" and r_btc["r_15m"] == pytest.approx(1.0) and r_btc["r_1h"] == pytest.approx(1.5)
    assert r_btc["r_2h"] == pytest.approx(0.5) and r_btc["r_4h"] == pytest.approx(2.0)
    assert r_btc["mfe_r"] == pytest.approx(2.1) and r_btc["mae_r"] == pytest.approx(-0.7)
    assert r_btc["mae_before_05r"] == pytest.approx(-0.4) and r_btc["hit_tp1_first"] == 1

    r_eth = _cf_row(db_p, c_eth)
    assert r_eth["r_4h"] == pytest.approx(1.0) and r_eth["hit_tp1_first"] == 0
    assert _cf_row(db_p, c_sol)["hit_tp1_first"] == 0
    assert _cf_row(db_p, c_avax)["r_4h"] == pytest.approx(3.0) and _cf_row(db_p, c_avax)["hit_tp1_first"] is None
    assert _cf_row(db_p, c_xrp)["r_4h"] == pytest.approx(2.0)

    assert {r["cf_id"] for r in led.fetch_scored(sub_rule="poi_confluence")} == {c_btc, c_avax}
    assert [r["cf_id"] for r in led.fetch_scored(strategy="SCALP")] == [c_eth]
    assert {r["cf_id"] for r in led.fetch_scored(regime="RANGING")} == {c_eth, c_sol, c_xrp}


def test_t5_trade_attribution_all_four_axes() -> None:
    la = importlib.import_module("learning_attribution")
    assert la.DEFAULT_DECAY_LAMBDA == pytest.approx(0.97)

    a1 = la.decompose_trade_attribution(
        side="BUY", entry_price=100.0, sl_price=98.0, realized_r=1.4, mfe_r=2.0, mae_r=-0.9,
        mae_before_05r=-0.85, fees_r=0.05, slippage_r=0.02, live_regime="TRENDING_BULL", recorded_regime="trending_bull",
    )
    assert {
        "direction_ok", "direction_score", "mfe_r", "mae_r", "mae_before_05r", "timing_score",
        "timing_label", "realized_r", "capture_eff", "early_cut_saved_r", "exit_label",
        "fees_r", "slippage_r", "total_cost_r", "regime_lagged", "cost_viable", "cost_block_reason",
    }.issubset(a1.to_dict().keys())
    assert a1.direction_ok is True and a1.direction_score == pytest.approx(1.0)
    assert a1.timing_label == "EARLY_ENTRY_GOOD_DIRECTION" and a1.exit_label == "STRONG_CAPTURE"
    assert a1.capture_eff == pytest.approx(0.7) and a1.total_cost_r == pytest.approx(0.07)
    assert a1.cost_viable is True and a1.regime_lagged is False

    for reason in ("FLOW_THESIS_INVERSION", "SQUEEZE_THESIS_DECAY", "EARLY_CUT_GUARD"):
        a_cut = la.decompose_trade_attribution(
            side="SELL", entry_price=100.0, sl_price=102.0, realized_r=-0.35,
            mfe_r=0.4, mae_r=-0.25, mae_before_05r=-0.25, close_reason=reason,
        )
        assert a_cut.timing_label == "CLEAN_ENTRY" and a_cut.exit_label == "EARLY_CUT_SAVED"
        assert a_cut.early_cut_saved_r == pytest.approx(0.65)

    a_gb = la.decompose_trade_attribution(
        side="BUY", entry_price=100.0, sl_price=98.0, realized_r=0.2, mfe_r=1.8, mae_r=-0.5,
        mae_before_05r=-0.5, live_regime="RANGING", recorded_regime="TRENDING_BULL",
    )
    assert a_gb.timing_label == "HEAT_ENTRY" and a_gb.exit_label == "GAVE_BACK_GAINS"
    assert a_gb.capture_eff == pytest.approx(0.2 / 1.8) and a_gb.regime_lagged is True

    a_stop = la.decompose_trade_attribution(side="BUY", entry_price=100.0, sl_price=98.0, realized_r=-1.0, mfe_r=0.02, mae_r=-1.1)
    assert a_stop.direction_ok is False and a_stop.timing_label == "STOPPED_ADVERSE" and a_stop.capture_eff is None

    a_carry_bad = la.decompose_trade_attribution(side="BUY", entry_price=100.0, strategy="FUNDING_CARRY", roundtrip_be_8h=9.5)
    assert a_carry_bad.cost_viable is False and a_carry_bad.cost_block_reason == "carry_rt_be_exceeds_8x8h"
    assert la.decompose_trade_attribution(side="BUY", entry_price=100.0, strategy="FUNDING_CARRY", roundtrip_be_8h=6.0, fees_r=0.05).cost_viable is True
    a_cost = la.decompose_trade_attribution(side="BUY", entry_price=100.0, fees_r=0.18, slippage_r=0.12)
    assert a_cost.total_cost_r == pytest.approx(0.30) and a_cost.cost_viable is False and bool(a_cost.cost_block_reason)


def test_t5_hierarchical_beta_shrinkage_and_tracker_persistence(tmp_path) -> None:
    la = importlib.import_module("learning_attribution")
    obs = (
        [{"regime": "TRENDING_BULL", "strategy": "DIRECTIONAL", "agent": "TechnicalAgent", "win": True, "timestamp": T0 + i * 1000} for i in range(20)]
        + [{"regime": "RANGING", "strategy": "DIRECTIONAL", "agent": "OrderFlowAgent", "win": False, "timestamp": T0 + i * 1000} for i in range(2)]
        + [{"regime": "TRENDING_BULL", "strategy": "DIRECTIONAL", "agent": "RiskSentinelAgent", "win": False, "timestamp": T0 + i * 1000} for i in range(10)]
    )
    hbs = la.HierarchicalBetaShrinkage(decay_lambda=0.97).fit(obs)
    post_unseen = hbs.posterior("VOLATILE_CRASH", "DIRECTIONAL", "TechnicalAgent")
    assert {"alpha", "beta", "mean", "variance", "eff_n", "p_global", "p_regime", "p_strategy"}.issubset(post_unseen.keys())
    assert post_unseen["p_global"] > 0.60 and post_unseen["mean"] == pytest.approx(post_unseen["p_global"], rel=1e-2)
    assert abs(post_unseen["mean"] - 0.50) > 0.08 and post_unseen["variance"] > 0.0

    w_two_stops = hbs.calibrated_weight("RANGING", "DIRECTIONAL", "OrderFlowAgent", base_weight=0.8)
    assert 0.15 <= w_two_stops <= 2.0 and w_two_stops > 0.25
    assert hbs.calibrated_weight("TRENDING_BULL", "DIRECTIONAL", "RiskSentinelAgent", base_weight=0.5) == pytest.approx(1.5)
    s1 = hbs.sample_thompson("TRENDING_BULL", "DIRECTIONAL", "TechnicalAgent", rng=np.random.default_rng(7))
    assert 0.0 < s1 < 1.0 and s1 == pytest.approx(hbs.sample_thompson("TRENDING_BULL", "DIRECTIONAL", "TechnicalAgent", rng=np.random.default_rng(7)))

    # Exponential decay: recent wins outweigh older losses
    obs_w = [{"regime": "R", "strategy": "S", "agent": "A", "win": (i >= 10), "timestamp": T0 + i * 1000} for i in range(20)]
    obs_l = [{"regime": "R", "strategy": "S", "agent": "A", "win": (i < 10), "timestamp": T0 + i * 1000} for i in range(20)]
    m_w = la.HierarchicalBetaShrinkage(decay_lambda=0.97).fit(obs_w).posterior("R", "S", "A")["mean"]
    m_l = la.HierarchicalBetaShrinkage(decay_lambda=0.97).fit(obs_l).posterior("R", "S", "A")["mean"]
    assert m_w > m_l + 0.05

    # LearningTracker.recalibrate_agent_weights_hierarchical DB persistence
    db_path = str(tmp_path / "tracker.db")
    tracker = LearningTracker(db_path=db_path)
    assert callable(getattr(tracker, "record_trade_attribution", None))
    for i in range(8):
        tracker.record_decision(f"dec_{i}", "BTCUSDT", "TRENDING_BULL", "BUY", 0.85, _agent_signals(), position_id=f"pos_{i}", timestamp=T0 + i * 60_000)
        tracker.update_trade_outcome(f"pos_{i}", pnl=15.0)
    weights = tracker.recalibrate_agent_weights_hierarchical(now_ms=T0 + 600_000, include_counterfactuals=True, decay_lambda=0.97, strategy="DIRECTIONAL")
    assert "TRENDING_BULL" in weights and weights["TRENDING_BULL"]["RiskSentinelAgent"] == pytest.approx(1.5)
    assert weights["TRENDING_BULL"]["TechnicalAgent"] > weights["TRENDING_BULL"]["OrderFlowAgent"]
    with closing(sqlite3.connect(db_path)) as conn:
        persisted = dict(conn.execute("SELECT agent_name, weight FROM agent_regime_weights WHERE regime = 'TRENDING_BULL'").fetchall())
    assert persisted["RiskSentinelAgent"] == pytest.approx(1.5) and persisted["TechnicalAgent"] == pytest.approx(weights["TRENDING_BULL"]["TechnicalAgent"])


def test_t5_shadow_unmute_recovery_from_counterfactuals(tmp_path) -> None:
    db_path = str(tmp_path / "unmute.db")
    tracker = LearningTracker(db_path=db_path)
    for i in range(5):
        tracker.record_decision(f"d_loss_{i}", "BTCUSDT", "TRENDING_BULL", "BUY", 0.8, _agent_signals("poi_confluence"), position_id=f"loss_{i}", timestamp=T0 + i * 60_000)
        tracker.update_trade_outcome(f"loss_{i}", pnl=-10.0)

    params = inspect.signature(tracker.recalibrate_structural_sub_rules).parameters
    kw_exact = {"window": 20, "decay_lambda": 1.0} if "decay_lambda" in params else {"window": 20}
    cal_muted = tracker.recalibrate_structural_sub_rules(**kw_exact)
    assert cal_muted["poi_confluence"]["is_muted"] is True and cal_muted["poi_confluence"]["multiplier"] == pytest.approx(0.0)
    assert cal_muted["poi_confluence"]["posterior_wr"] == pytest.approx(4.0 / 13.0)
    assert tracker.get_sub_rule_multipliers()["poi_confluence"] == pytest.approx(0.0)

    # 0 new executed trades: add 8 winning scored counterfactuals for 'poi_confluence'
    cf_base, book_rows = T0 + 10_000_000, []
    for k in range(8):
        ts_k, sym = cf_base + k * 60_000, f"CF{k}USDT"
        tracker.record_counterfactual(ts_k, "DIRECTIONAL", sym, "BUY", 100.0, "SUB_RULE_MUTED", sl_hyp=98.0, tp_hyp=104.0, regime="TRENDING_BULL", sub_rule="poi_confluence")
        book_rows.extend([(ts_k + H1H, sym, 103.0), (ts_k + H2H, sym, 104.0), (ts_k + H4H, sym, 104.0)])
    micro_db = _make_micro_db(tmp_path / "micro_unmute.db", book_rows=book_rows)
    assert tracker.score_pending_counterfactuals(micro_db_path=micro_db, now_ms=cf_base + 8 * 60_000 + H4H)["scored"] == 8

    cal_rec = tracker.recalibrate_structural_sub_rules(window=20)
    assert cal_rec["poi_confluence"]["is_muted"] is False and cal_rec["poi_confluence"]["multiplier"] > 0.0
    assert tracker.get_sub_rule_multipliers()["poi_confluence"] > 0.0
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM agent_learning_memory").fetchone()[0] == 5


def test_t5_hard_negative_weights_and_economic_promotion_gate(tmp_path) -> None:
    la = importlib.import_module("learning_attribution")
    cl = importlib.import_module("counterfactual_ledger")

    timestamps = np.array([T0, T0, T0, T0, T0 + 10_000_000, T0, T0], dtype=np.int64)
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "AVAXUSDT", "BTCUSDT", "XRPUSDT", "DOGEUSDT"]
    hard_negs = [
        {"symbol": "BTCUSDT", "ts_ms": T0 + 1_800_000, "mae_r": -0.95},
        {"symbol": "ETHUSDT", "ts_ms": T0 - 600_000, "mae_r": -1.50},
        {"symbol": "SOLUSDT", "ts_ms": T0, "mae_r": -0.30, "is_false_breakout_squeeze": True},
        {"symbol": "AVAXUSDT", "ts_ms": T0, "mae_r": -0.20, "r_1h": -0.90},
        {"symbol": "DOGEUSDT", "ts_ms": T0, "mae_r": -0.20, "r_1h": 0.10, "is_false_breakout_squeeze": False},
    ]
    np.testing.assert_allclose(la.compute_hard_negative_weights(timestamps, symbols, hard_negs), [1.5, 2.0, 1.5, 1.5, 1.0, 1.0, 1.0])

    db_hn = str(tmp_path / "hn.db")
    micro_hn = _make_micro_db(
        tmp_path / "micro_hn.db",
        book_rows=[
            (T0 + 60_000, "BTCUSDT", 97.0), (T0 + H1H, "BTCUSDT", 97.5), (T0 + H4H, "BTCUSDT", 98.0),
            (T0 + H4H + 60_000, "ETHUSDT", 97.0), (T0 + H4H + H1H, "ETHUSDT", 97.0), (T0 + 2 * H4H, "ETHUSDT", 97.0),
        ],
    )
    led = cl.CounterfactualLedger(db_path=db_hn, micro_db_path=micro_hn)
    led.record_counterfactual(T0, "DIR", "BTCUSDT", "BUY", 100.0, "G1", sl_hyp=98.0)
    led.record_counterfactual(T0 + H4H, "DIR", "ETHUSDT", "BUY", 100.0, "G1", sl_hyp=98.0)
    led.score_pending(now_ms=T0 + 2 * H4H)
    mem = ModelEvolutionManager(db_path=db_hn, model_dir=str(tmp_path / "models"))
    with closing(sqlite3.connect(db_hn)) as conn:
        ev_all = mem.load_hard_negative_events(conn, since_ms=T0 - 1)
        ev_recent = mem.load_hard_negative_events(conn, since_ms=T0 + 1)
    assert len(ev_all) >= 2 and len(ev_recent) == 1
    assert la.compute_hard_negative_weights(np.array([T0 + H4H]), ["ETHUSDT"], ev_recent)[0] >= 1.5

    champ = {"net_expectancy_r": 0.05, "profit_factor": 1.30, "brier_skill_score": 0.02, "coverage": 0.15, "max_drawdown_r": 4.0}
    good = {"net_expectancy_r": 0.12, "profit_factor": 1.45, "brier_skill_score": 0.08, "coverage": 0.20, "max_drawdown_r": 4.2}
    ok, reason = mem.evaluate_challenger_economic(champ, good)
    assert ok is True and isinstance(reason, str)
    for patch in (
        {"net_expectancy_r": 0.0}, {"net_expectancy_r": -0.05}, {"profit_factor": 1.24},
        {"brier_skill_score": 0.0}, {"brier_skill_score": -0.02}, {"coverage": 0.04}, {"coverage": 0.36},
        {"max_drawdown_r": 4.41}, {"max_drawdown_r": -0.1}, {"net_expectancy_r": None},
        {"profit_factor": float("nan")}, {"brier_skill_score": float("inf")}, {"max_drawdown_r": float("-inf")},
    ):
        passed, msg = mem.evaluate_challenger_economic(champ, {**good, **patch})
        assert passed is False and bool(msg), f"Expected fail for {patch}"
    for req_key in ("net_expectancy_r", "profit_factor", "brier_skill_score", "coverage", "max_drawdown_r"):
        assert mem.evaluate_challenger_economic(champ, {k: v for k, v in good.items() if k != req_key})[0] is False


def test_t5_paper_daemon_counterfactual_reject_and_score_throttle(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(PaperTradingDaemon, "_scalp_ml15_paths", staticmethod(lambda: []))
    paper_db = str(tmp_path / "paper.db")
    micro_db = _make_micro_db(
        tmp_path / "micro_daemon.db",
        book_rows=[(T0 + H15M, "BTCUSDT", 102.0), (T0 + 60_000 + H15M, "ETHUSDT", 2040.0)],
    )
    engine = PaperTradingEngine(db_path=paper_db, core=SimpleNamespace(llm_assistant=None, consensus_judge=None))
    daemon = PaperTradingDaemon(
        engine=engine, loader=SimpleNamespace(get_candles=lambda *a, **k: pd.DataFrame()),
        tape_agent=TapeReadingAgent(db_path=micro_db), enable_realtime_monitor=False,
        use_scalp_squeeze_ml15=False, enforce_gp_btc_macro=False, require_strict_tape_majors=False,
    )

    cf1 = daemon._record_counterfactual_reject(
        ts_ms=T0, strategy="DIRECTIONAL", symbol="BTCUSDT", side="BUY", ref_price=100.0,
        reject_stage="SUB_RULE_MUTED", sl_hyp=98.0, tp_hyp=104.0, regime="TRENDING_BULL", sub_rule="poi_confluence",
    )
    row1 = _cf_row(paper_db, cf1)
    assert row1 is not None and row1["status"] == "PENDING" and row1["sub_rule"] == "poi_confluence"

    daemon._score_counterfactuals_if_due(now_ms=T0 + H15M)
    r1s = _cf_row(paper_db, cf1)
    assert r1s is not None and r1s["r_15m"] == pytest.approx(1.0) and r1s["status"] == "PARTIAL"

    # Second CF due 60s later: within 900s throttle MUST stay PENDING
    cf2 = daemon._record_counterfactual_reject(
        ts_ms=T0 + 60_000, strategy="DIRECTIONAL", symbol="ETHUSDT", side="BUY", ref_price=2000.0,
        reject_stage="SUB_RULE_MUTED", sl_hyp=1960.0, tp_hyp=2080.0, regime="TRENDING_BULL", sub_rule="poi_confluence",
    )
    daemon._score_counterfactuals_if_due(now_ms=T0 + H15M + 60_000)
    assert _cf_row(paper_db, cf2)["status"] == "PENDING" and _cf_row(paper_db, cf2)["r_15m"] is None

    # After 900s throttle elapses, cf2 scores cleanly
    daemon._score_counterfactuals_if_due(now_ms=T0 + H15M + 900_000)
    r2s = _cf_row(paper_db, cf2)
    assert r2s is not None and r2s["r_15m"] == pytest.approx(1.0) and r2s["status"] == "PARTIAL"
