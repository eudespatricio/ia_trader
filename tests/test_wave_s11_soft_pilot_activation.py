"""Independent verification suite for Wave S11 Soft Pilot Activation (Etapa 2)."""
from __future__ import annotations

import asyncio, json, logging, math, os, sqlite3, sys, time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock

import numpy as np, pandas as pd, pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agents.base_agent import AgentSignal
from agents.golden_pot_agent import GoldenPotAgent
from agents.regime_classifier import MarketRegimeClassifier
from agents.tape_reading_agent import TapeReadingAgent
import flask_interface as fi
from consensus_judge import ConsensusJudge
from core import TradingCore
from counterfactual_ledger import CounterfactualLedger
from data.data_loader import DataLoader
from learning_tracker import LearningTracker
from pair_scanner import PairScanner
from performance_tracker import PerformanceTracker
from rollback_guard import RollbackGuard
from scripts import microstructure_collector as mc, pilot_report as pr, reset_pilot as rp
from scripts.run_paper_simulation import PaperTradingDaemon
from smart_trade import PaperTradingEngine

SWING_BAR_MS, MIN15_BAR_MS = 3_600_000, 900_000
FOUR_STRATEGIES: Tuple[str, ...] = ("SCALP", "GOLDEN_POT", "DIRECTIONAL", "SWING_4H")
PILOT_REPORT_SCHEMA = (
    "CREATE TABLE paper_trades (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp INTEGER, symbol TEXT, "
    "action TEXT, price REAL, quantity REAL, fee REAL, pnl REAL, position_id TEXT);"
    "CREATE TABLE paper_positions (position_id TEXT, status TEXT, realized_pnl REAL, strategy_type TEXT);"
    "CREATE TABLE paper_portfolio (timestamp INTEGER, equity REAL, unrealized_pnl REAL);"
    "CREATE TABLE circuit_breaker_events (timestamp INTEGER, event_type TEXT);"
    "CREATE TABLE simulation_settings (key TEXT PRIMARY KEY, value TEXT, updated_at TEXT);"
)


class FakeLoader:
    """Named FakeLoader so PaperTradingDaemon skips live DB enrichment and network sync."""
    def __init__(self, frames: Optional[Dict[Tuple[str, str], pd.DataFrame]] = None) -> None:
        self.frames: Dict[Tuple[str, str], pd.DataFrame] = dict(frames or {})

    async def get_candles(self, symbol: str, timeframe: str, limit: int = 400, exchange: str = "binance", force_refresh: bool = False) -> pd.DataFrame:
        _ = (exchange, force_refresh)
        df = self.frames.get((symbol, timeframe))
        return df.tail(limit).copy() if df is not None else pd.DataFrame()


def _make_closed_ohlcv(n: int = 300, tf_ms: int = SWING_BAR_MS, base_px: float = 100.0) -> pd.DataFrame:
    end_ms = ((int(time.time() * 1000) // tf_ms) - 2) * tf_ms
    ts = (end_ms - (n - 1) * tf_ms) + np.arange(n, dtype=np.int64) * tf_ms
    px = base_px + np.cumsum(np.sin(np.arange(n) * 0.25) * 0.6 + 0.05)
    return pd.DataFrame({"timestamp": ts, "open": px - 0.3, "high": px + 0.9, "low": px - 0.9, "close": px, "volume": np.full(n, 1500.0)})


def _discordant_votes() -> List[Dict[str, Any]]:
    return [
        {"agent_name": "TechnicalAgent", "direction": "BUY", "confidence": 0.86, "weight": 1.0, "rationale": "bull"},
        {"agent_name": "OrderFlowAgent", "direction": "SELL", "confidence": 0.84, "weight": 1.0, "rationale": "bear"},
    ]


def _count_rows(db_path: str, table: str) -> int:
    with closing(sqlite3.connect(db_path, timeout=10.0)) as con:
        return int(con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])


# --- 1. Soft-Epoch Anti-Re-Trip E2E ---


def test_s11_soft_epoch_anti_retrip_e2e_and_verify_engine_negative(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = str(tmp_path / "soft_epoch_s11.db")
    PaperTradingEngine(db_path=db, restore=False); RollbackGuard(db_path=db); LearningTracker(db_path=db)
    PerformanceTracker(db_path=db); MarketRegimeClassifier(db_path=db); CounterfactualLedger(db_path=db).ensure_table()
    GoldenPotAgent(db_path=db, binance_connector=MagicMock(), bitget_connector=MagicMock())._init_database_table()

    now_ms = int(time.time() * 1000)
    today_utc, base_ts = time.strftime("%Y-%m-%d", time.gmtime()), now_ms - 7_200_000

    with closing(sqlite3.connect(db, timeout=10.0)) as con:
        con.executescript(
            "CREATE TABLE IF NOT EXISTS candles (symbol TEXT, timeframe TEXT, timestamp INTEGER, close REAL);"
            "CREATE TABLE IF NOT EXISTS funding_rates (symbol TEXT, timestamp INTEGER, rate REAL);"
            "CREATE TABLE IF NOT EXISTS macro_series (name TEXT, ts INTEGER, value REAL);"
        )
        con.executemany("INSERT INTO candles VALUES ('BTCUSDT', '1h', ?, 90000.0)", [(base_ts + i * 1000,) for i in range(12)])
        con.executemany("INSERT INTO funding_rates VALUES ('BTCUSDT', ?, 0.0001)", [(base_ts + i * 1000,) for i in range(4)])
        con.executemany("INSERT INTO macro_series VALUES ('DXY', ?, 102.5)", [(base_ts + i * 1000,) for i in range(3)])
        closed_specs = [
            ("pos_c0", "BTCUSDT", "DIRECTIONAL", -180.0), ("pos_c1", "ETHUSDT", "SCALP", -140.0),
            ("pos_c2", "SOLUSDT", "GOLDEN_POT", -160.0), ("pos_c3", "BTCUSDT", "SWING_4H", -120.0),
            ("pos_c4", "ETHUSDT", "DIRECTIONAL", -150.0),
        ]
        for idx, (pid, sym, strat, pnl) in enumerate(closed_specs):
            t_open, t_close = base_ts + idx * 60_000, base_ts + idx * 60_000 + 30_000
            con.execute("INSERT INTO paper_positions (position_id, symbol, side, entry_price, current_price, quantity, notional, realized_pnl, status, strategy_type, entry_timestamp) VALUES (?, ?, 'LONG', 100.0, 98.0, 10.0, 1000.0, ?, 'CLOSED', ?, ?)", (pid, sym, pnl, strat, t_open))
            con.execute("INSERT INTO paper_trades (trade_id, position_id, symbol, action, price, quantity, fee, pnl, timestamp, rationale) VALUES (?, ?, ?, 'OPEN_LONG', 100.0, 10.0, 0.6, 0.0, ?, 'hist_open')", (f"tr_o_{idx}", pid, sym, t_open))
            con.execute("INSERT INTO paper_trades (trade_id, position_id, symbol, action, price, quantity, fee, pnl, timestamp, rationale) VALUES (?, ?, ?, 'CLOSE_LONG', 98.0, 10.0, 0.6, ?, ?, 'hist_close')", (f"tr_c_{idx}", pid, sym, pnl, t_close))
        for idx, (pid, sym, strat) in enumerate([("pos_o0", "BTCUSDT", "SWING_4H"), ("pos_o1", "ETHUSDT", "DIRECTIONAL")]):
            t_open = base_ts + 400_000 + idx * 60_000
            con.execute("INSERT INTO paper_positions (position_id, symbol, side, entry_price, current_price, quantity, notional, unrealized_pnl, realized_pnl, status, strategy_type, entry_timestamp) VALUES (?, ?, 'LONG', 100.0, 95.0, 5.0, 500.0, -25.0, 0.0, 'OPEN', ?, ?)", (pid, sym, strat, t_open))
            con.execute("INSERT INTO paper_trades (trade_id, position_id, symbol, action, price, quantity, fee, pnl, timestamp, rationale) VALUES (?, ?, ?, 'OPEN_LONG', 100.0, 5.0, 0.3, 0.0, ?, 'open_leg')", (f"tr_open_only_{idx}", pid, sym, t_open))
        con.executemany("INSERT INTO paper_portfolio (timestamp, equity, balance, margin_used, unrealized_pnl, realized_pnl_cum, total_fees_paid, open_positions_count) VALUES (?, ?, ?, ?, ?, ?, ?, ?)", [(base_ts + 10_000, 10600.0, 10600.0, 0.0, 0.0, 600.0, 2.0, 0), (base_ts + 250_000, 10120.0, 10120.0, 0.0, 0.0, 120.0, 4.0, 0), (base_ts + 500_000, 9620.0, 9870.0, 500.0, -250.0, -130.0, 5.0, 2)])
        con.executemany("INSERT INTO agent_learning_memory (decision_id, timestamp, symbol, regime, consensus_direction, consensus_confidence, agent_signals_json, position_id) VALUES (?, ?, 'BTCUSDT', 'BULL_TREND', 'BUY', 0.72, '[]', ?)", [("dec_1", base_ts + 1000, "pos_c0"), ("dec_2", base_ts + 2000, "pos_c1")])
        con.executemany("INSERT INTO agent_regime_weights VALUES (?, ?, 1.15, 0.58, 14, ?)", [("BULL_TREND", "TechnicalAgent", base_ts), ("BEAR_TREND", "OrderFlowAgent", base_ts)])
        con.executemany("INSERT INTO counterfactual_ledger (cf_id, ts_ms, strategy, symbol, side, regime, ref_price, sl_hyp, tp_hyp, reject_stage) VALUES (?, ?, 'DIRECTIONAL', 'BTCUSDT', 'BUY', 'SIDEWAYS_RANGE', 90000.0, 88500.0, 93000.0, 'committee_hold')", [("cf_s11_1", base_ts + 5000), ("cf_s11_2", base_ts + 9000)])
        con.execute("INSERT OR REPLACE INTO circuit_breaker_state (id, state, is_trading_allowed, reason, cooldown_until, is_rollback_active, updated_at, loss_streak_baseline) VALUES (1, 'TRIPPED', 0, 'Daily DD breached', 9999999999999, 1, ?, 5)", (now_ms - 30_000,))
        con.execute("INSERT OR REPLACE INTO circuit_breaker_daily (day_str, day_start_equity, high_water_equity, daily_drawdown_pct, updated_at) VALUES (?, 10600.0, 10600.0, 4.5, ?)", (today_utc, now_ms - 30_000))
        con.execute("INSERT OR REPLACE INTO circuit_breaker_daily (day_str, day_start_equity, high_water_equity, daily_drawdown_pct, updated_at) VALUES ('2025-01-01', 11250.0, 11250.0, 3.8, ?)", (now_ms + 3_600_000,))
        con.commit()

    preserved_tbls = ("paper_positions", "paper_trades", "agent_learning_memory", "agent_regime_weights", "counterfactual_ledger", "candles")
    before = {t: _count_rows(db, t) for t in (*preserved_tbls, "paper_portfolio")}
    flask_log, pilot_json = tmp_path / "flask.log", tmp_path / "pilot_report.json"
    flask_log.write_text("boot\n", encoding="utf-8"); pilot_json.write_text("{}", encoding="utf-8")

    report = rp.run_reset(
        db_path=db, backup_dir=str(tmp_path / "backups"), flask_log=str(flask_log),
        pilot_report=str(pilot_json), soft_epoch=True, check_daemons=False,
    )

    for tbl in preserved_tbls:
        assert _count_rows(db, tbl) == before[tbl], tbl
    assert _count_rows(db, "paper_portfolio") == before["paper_portfolio"] + 1
    with closing(sqlite3.connect(db, timeout=10.0)) as con:
        assert con.execute("SELECT COUNT(*) FROM paper_positions WHERE status = 'OPEN'").fetchone()[0] == 0
        anchor = con.execute("SELECT equity, balance, unrealized_pnl, open_positions_count FROM paper_portfolio ORDER BY timestamp DESC LIMIT 1").fetchone()
    assert anchor == (10000.0, 10000.0, 0.0, 0)

    eng = PaperTradingEngine(db_path=db, restore=True)
    assert eng.balance == 10000.0 and len(eng.positions) == 0 and len(eng.trade_history) == 0

    ev = report["engine_verification"]
    assert ev["ok"] is True and ev["circuit_breaker_state"] == "CLEAR"
    assert ev["circuit_breaker_allowed"] is True and ev["circuit_breaker_rollback_active"] is False

    guard = RollbackGuard(db_path=db)
    assert guard.status.state == "CLEAR" and guard.status.is_trading_allowed is True
    assert guard.status.is_rollback_active is False and guard.loss_streak_baseline == 0
    assert guard.day_start_equity == 10000.0 and guard.high_water_equity_day == 10000.0
    assert guard.can_open_new_position()[0] is True
    for strat in FOUR_STRATEGIES:
        assert guard.can_open_new_position("BTCUSDT", strategy=strat)[0] is True, strat

    st_eval = guard.evaluate_telemetry(PerformanceTracker(db_path=db).compute_metrics_from_db())
    assert st_eval.state == "CLEAR" and st_eval.is_trading_allowed is True and st_eval.is_rollback_active is False
    assert st_eval.daily_drawdown_pct == 0.0 and st_eval.current_drawdown_pct == 0.0

    with closing(sqlite3.connect(db, timeout=10.0)) as con:
        con.execute("UPDATE circuit_breaker_state SET state = 'TRIPPED', is_trading_allowed = 0 WHERE id = 1"); con.commit()
    v_trip = rp.verify_engine(db)
    assert v_trip["ok"] is False and v_trip["circuit_breaker_state"] == "TRIPPED" and v_trip["circuit_breaker_allowed"] is False

    with closing(sqlite3.connect(db, timeout=10.0)) as con:
        con.execute("UPDATE circuit_breaker_state SET state = 'CLEAR', is_trading_allowed = 1, is_rollback_active = 1 WHERE id = 1"); con.commit()
    v_rb = rp.verify_engine(db)
    assert v_rb["ok"] is False and v_rb["circuit_breaker_rollback_active"] is True

    fb_db = str(tmp_path / "fallback_daily.db")
    RollbackGuard(db_path=fb_db)
    with closing(sqlite3.connect(fb_db, timeout=10.0)) as con:
        con.execute("DELETE FROM circuit_breaker_daily")
        con.execute("INSERT INTO circuit_breaker_daily (day_str, day_start_equity, high_water_equity, daily_drawdown_pct, updated_at) VALUES ('2025-12-31', 10333.0, 10400.0, 0.5, 1700000000000)")
        con.commit()
    assert RollbackGuard(db_path=fb_db).day_start_equity == 10333.0
    monkeypatch.setattr(rp, "detect_daemons", lambda: [])


# --- 2. Arbiter Timeout Split (PaperTradingDaemon) ---


def _build_daemon_for_arbiter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, tag: str, mode: str = "shadow",
    poll_interval: int = 15, loader: Optional[FakeLoader] = None, core: Optional[TradingCore] = None,
) -> PaperTradingDaemon:
    monkeypatch.setenv("LLM_ARBITER_MODE", mode)
    monkeypatch.setenv("LLM_ARBITER_AUDIT_HOLD", "1")
    micro = tmp_path / f"micro_{tag}.db"
    with closing(sqlite3.connect(str(micro), timeout=10.0)) as con:
        con.executescript(mc.SCHEMA); con.commit()
    eng = PaperTradingEngine(db_path=str(tmp_path / f"eng_{tag}.db"), restore=False, core=core)
    daemon = PaperTradingDaemon(
        poll_interval_seconds=poll_interval, engine=eng, loader=loader or FakeLoader(),
        tape_agent=TapeReadingAgent(db_path=str(micro)), enable_realtime_monitor=False,
    )
    daemon.core_symbols = ["BTCUSDT"]
    return daemon


def test_s11_arbiter_timeout_split_env_precedence_and_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("LLM_ARBITER_LOOP_BUDGET_S", raising=False)
    monkeypatch.delenv("LLM_ARBITER_SHADOW_TIMEOUT_S", raising=False)

    d_def = _build_daemon_for_arbiter(tmp_path, monkeypatch, tag="def", poll_interval=15)
    assert d_def.arbiter_shadow_timeout_s == 30.0 and d_def.arbiter_loop_budget_s == 9.75
    d_cap = _build_daemon_for_arbiter(tmp_path, monkeypatch, tag="cap", poll_interval=25)
    assert d_cap.arbiter_loop_budget_s == 9.75 and d_cap.arbiter_shadow_timeout_s == 30.0

    monkeypatch.setenv("LLM_ARBITER_SHADOW_TIMEOUT_S", "24.5")
    d_sh = _build_daemon_for_arbiter(tmp_path, monkeypatch, tag="sh_only")
    assert d_sh.arbiter_shadow_timeout_s == 24.5 and d_sh.arbiter_loop_budget_s == 9.75

    monkeypatch.delenv("LLM_ARBITER_SHADOW_TIMEOUT_S", raising=False)
    monkeypatch.setenv("LLM_ARBITER_LOOP_BUDGET_S", "6.0")
    d_lb = _build_daemon_for_arbiter(tmp_path, monkeypatch, tag="lb_both")
    assert d_lb.arbiter_loop_budget_s == 6.0 and d_lb.arbiter_shadow_timeout_s == 6.0

    monkeypatch.setenv("LLM_ARBITER_LOOP_BUDGET_S", "6.0")
    monkeypatch.setenv("LLM_ARBITER_SHADOW_TIMEOUT_S", "24.5")
    d_both = _build_daemon_for_arbiter(tmp_path, monkeypatch, tag="both")
    assert d_both.arbiter_loop_budget_s == 6.0 and d_both.arbiter_shadow_timeout_s == 24.5

    caplog.set_level(logging.WARNING, logger="ia_trader.paper_simulation")
    for idx, bad_val in enumerate(("not-a-float", "-4.0", "0", "nan", "inf")):
        caplog.clear()
        monkeypatch.setenv("LLM_ARBITER_LOOP_BUDGET_S", bad_val)
        monkeypatch.setenv("LLM_ARBITER_SHADOW_TIMEOUT_S", bad_val)
        d_bad = _build_daemon_for_arbiter(tmp_path, monkeypatch, tag=f"bad_{idx}")
        assert d_bad.arbiter_loop_budget_s == 9.75 and d_bad.arbiter_shadow_timeout_s == 30.0
        assert any(r.levelno >= logging.WARNING for r in caplog.records), bad_val


def test_s11_arbiter_shadow_vs_active_runtime_timeout_passthrough(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_ARBITER_LOOP_BUDGET_S", raising=False)
    monkeypatch.delenv("LLM_ARBITER_SHADOW_TIMEOUT_S", raising=False)

    class _StubAssistant:
        enabled = True
        async def analyze_async(self, prompt: str) -> Dict[str, Any]:
            _ = prompt
            return {"direction": "HOLD", "confidence": 0.65, "rationale": "stub", "model": "stub", "fallback": False}

    shadow_core = TradingCore(llm_assistant=_StubAssistant())
    shadow_judge = ConsensusJudge(min_consensus_threshold=0.30, llm_arbiter_mode="shadow", audit_hold_discordance=True, allow_hold_tiebreak=False)
    shadow_core.consensus_judge = shadow_judge
    orig_shadow = shadow_judge.judge_async
    shadow_seen: List[Dict[str, Any]] = []
    release_gate: Optional[asyncio.Event] = None
    entered_gate: Optional[asyncio.Event] = None

    async def _slow_judge_spy(*args: Any, **kwargs: Any) -> Any:
        shadow_seen.append(dict(kwargs))
        if entered_gate is not None: entered_gate.set()
        if release_gate is not None: await release_gate.wait()
        return await orig_shadow(*args, **kwargs)

    shadow_judge.judge_async = _slow_judge_spy  # type: ignore[method-assign]
    shadow_daemon = _build_daemon_for_arbiter(tmp_path, monkeypatch, tag="rt_shadow", mode="shadow", core=shadow_core)

    async def _exercise_shadow() -> float:
        nonlocal release_gate, entered_gate
        release_gate, entered_gate = asyncio.Event(), asyncio.Event()
        try:
            t0 = time.monotonic()
            shadow_daemon._schedule_shadow_arbiter_audit(
                sym="BTCUSDT", bar_id=488_001, ts=1_760_000_000_000, context={},
                eval_res={"regime": "SIDEWAYS_RANGE", "directional_signal": {"direction": "HOLD", "is_vetoed": False, "contributing_agents": _discordant_votes(), "metrics": {"regime": "SIDEWAYS_RANGE"}}},
            )
            sched_dt = time.monotonic() - t0
            assert len(shadow_daemon._arbiter_shadow_tasks) == 1
            await asyncio.wait_for(entered_gate.wait(), timeout=1.0)
            release_gate.set()
            await asyncio.gather(*list(shadow_daemon._arbiter_shadow_tasks))
            return sched_dt
        finally:
            shadow_daemon.request_shutdown()

    assert asyncio.run(_exercise_shadow()) < 0.25
    assert len(shadow_seen) == 1 and shadow_seen[0]["llm_timeout_override"] == 30.0 and shadow_seen[0]["arbiter_mode"] == "shadow"

    df_1h = _make_closed_ohlcv(n=300, tf_ms=SWING_BAR_MS)
    active_core = TradingCore(llm_assistant=_StubAssistant())
    active_judge = ConsensusJudge(min_consensus_threshold=0.30, llm_arbiter_mode="active", audit_hold_discordance=True, allow_hold_tiebreak=False)
    active_core.consensus_judge = active_judge
    orig_active = active_judge.judge_async
    active_seen: List[Dict[str, Any]] = []

    async def _no_veto(ctx: Dict[str, Any]) -> AgentSignal:
        _ = ctx
        return AgentSignal(agent_name=active_core.risk_sentinel.name, direction="HOLD", confidence=0.5, weight=0.0, rationale="ok")

    async def _active_judge_spy(*args: Any, **kwargs: Any) -> Any:
        active_seen.append(dict(kwargs))
        return await orig_active(*args, **kwargs)

    active_core.risk_sentinel.evaluate_async = _no_veto  # type: ignore[method-assign]
    active_judge.judge_async = _active_judge_spy  # type: ignore[method-assign]
    active_daemon = _build_daemon_for_arbiter(tmp_path, monkeypatch, tag="rt_active", mode="active", poll_interval=15, loader=FakeLoader({("BTCUSDT", "1h"): df_1h}), core=active_core)

    async def _exercise_active() -> None:
        try: await active_daemon.evaluate_swing_opportunities()
        finally: active_daemon.request_shutdown()

    asyncio.run(_exercise_active())
    assert len(active_seen) == 1 and active_seen[0]["arbiter_mode"] == "active"
    assert active_seen[0]["llm_timeout_override"] == active_daemon.arbiter_loop_budget_s == 9.75


# --- 3. pilot_report.py Strategy Observability ---


def _ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def _insert_closed_trade_pair(con: sqlite3.Connection, pid: str, strategy: str, t_open: datetime, t_close: datetime, target_net_stress: float) -> None:
    booked_pnl = round(float(target_net_stress) + 0.10, 8)
    con.execute("INSERT INTO paper_trades (timestamp, symbol, action, price, quantity, fee, pnl, position_id) VALUES (?, 'BTCUSDT', 'OPEN_LONG', 100.0, 1.0, 0.06, 0.0, ?)", (_ms(t_open), pid))
    con.execute("INSERT INTO paper_trades (timestamp, symbol, action, price, quantity, fee, pnl, position_id) VALUES (?, 'BTCUSDT', 'CLOSE_LONG', 100.0, 1.0, 0.06, ?, ?)", (_ms(t_close), booked_pnl, pid))
    con.execute("INSERT INTO paper_positions VALUES (?, 'CLOSED', ?, ?)", (pid, booked_pnl, strategy))


def _run_pilot_report_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tag: str, post_specs: List[Tuple[str, float]], json_mode: bool = True) -> Any:
    db_file = tmp_path / f"pr_{tag}.db"
    for attr, val in (("DB", str(db_file)), ("SUP_STATE", str(tmp_path / "missing_sup.json")), ("SUP_LOG", str(tmp_path / "missing_sup.log")), ("OUT_JSON", str(tmp_path / f"out_{tag}.json"))):
        monkeypatch.setattr(pr, attr, val)
    monkeypatch.setattr(sys, "argv", ["pilot_report", "--ref", str(tmp_path / "missing_ref.json")] + (["--json"] if json_mode else []))
    reset_dt = datetime.now(timezone.utc) - timedelta(days=4)
    reset_iso = reset_dt.strftime("%Y-%m-%d %H:%M:%S")
    with closing(sqlite3.connect(str(db_file), timeout=10.0)) as con:
        con.executescript(PILOT_REPORT_SCHEMA)
        for i in range(12):
            _insert_closed_trade_pair(con, f"pre_{i}", "DIRECTIONAL" if i % 2 == 0 else "SCALP", reset_dt - timedelta(days=3, minutes=i * 15 + 10), reset_dt - timedelta(days=3, minutes=i * 15 + 2), -45.0)
        con.execute("INSERT INTO paper_portfolio VALUES (?, 7400.0, -2600.0)", (_ms(reset_dt - timedelta(days=2)),))
        for k, v in (("pilot_start_utc", reset_iso), ("pilot_reset_id", "reset_s11"), ("ledger_epoch_trade_rowid", "24"), ("MANUAL_RESET", "0")):
            con.execute("INSERT INTO simulation_settings VALUES (?, ?, ?)", (k, v, reset_iso))
        con.execute("INSERT INTO circuit_breaker_events VALUES (?, 'MANUAL_RESET')", (_ms(reset_dt) + 500,))
        con.execute("INSERT INTO paper_portfolio VALUES (?, 10000.0, 0.0)", (_ms(reset_dt) + 1000,))
        for idx, (strat, net_stress) in enumerate(post_specs):
            t_o = reset_dt + timedelta(hours=2 + idx * 2)
            _insert_closed_trade_pair(con, f"post_{idx}", strat, t_o, t_o + timedelta(minutes=30), net_stress)
        con.commit()
    assert pr.main() == 2
    out_txt = capsys.readouterr().out
    return json.loads(out_txt) if json_mode else out_txt


def test_s11_pilot_report_strategy_observability_and_day0_json_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    multi_specs: List[Tuple[str, float]] = [
        ("DIRECTIONAL", 1.0), ("DIRECTIONAL", -2.0), ("DIRECTIONAL", -2.0), ("DIRECTIONAL", -2.0),
        ("SCALP", 2.0), ("SCALP", 2.0), ("SCALP", 2.0), ("SCALP", -1.0),
        ("GOLDEN_POT", 2.0), ("GOLDEN_POT", 2.0), ("GOLDEN_POT", 2.0), ("GOLDEN_POT", -1.0), ("GOLDEN_POT", -1.0),
        ("SWING_4H", 3.0), ("SWING_4H", 3.0),
    ]
    out = _run_pilot_report_db(tmp_path, monkeypatch, capsys, "multi", multi_specs)

    by_s = out["by_strategy"]
    req_keys = {"trades", "win_rate_pct", "profit_factor", "net_pnl_usd", "expectancy_net_stress_pct"}
    for strat in FOUR_STRATEGIES:
        assert strat in by_s and req_keys.issubset(by_s[strat].keys())

    assert by_s["DIRECTIONAL"]["trades"] == 4 and by_s["DIRECTIONAL"]["win_rate_pct"] == pytest.approx(25.0)
    assert by_s["DIRECTIONAL"]["profit_factor"] == pytest.approx(0.1667, abs=1e-4) and by_s["DIRECTIONAL"]["net_pnl_usd"] == pytest.approx(-5.0, abs=1e-4)
    assert by_s["SCALP"]["trades"] == 4 and by_s["SCALP"]["win_rate_pct"] == pytest.approx(75.0)
    assert by_s["SCALP"]["profit_factor"] == pytest.approx(6.0, abs=1e-4) and by_s["SCALP"]["net_pnl_usd"] == pytest.approx(5.0, abs=1e-4)
    assert by_s["GOLDEN_POT"]["trades"] == 5 and by_s["GOLDEN_POT"]["win_rate_pct"] == pytest.approx(60.0)
    assert by_s["GOLDEN_POT"]["profit_factor"] == pytest.approx(3.0, abs=1e-4) and by_s["GOLDEN_POT"]["net_pnl_usd"] == pytest.approx(4.0, abs=1e-4)
    assert by_s["SWING_4H"]["trades"] == 2 and by_s["SWING_4H"]["win_rate_pct"] == pytest.approx(100.0)
    assert by_s["SWING_4H"]["profit_factor"] is None and by_s["SWING_4H"]["net_pnl_usd"] == pytest.approx(6.0, abs=1e-4)

    ex = out["slice_ex_directional"]
    assert ex["informational_only"] is True and ex["affects_official_verdict"] is False
    assert set(ex["strategies"]) == {"SCALP", "GOLDEN_POT", "SWING_4H"}
    assert ex["trades"] == 11 and ex["net_pnl_usd"] == pytest.approx(15.0, abs=1e-4)
    assert out["net_pnl_stress_usd"] == pytest.approx(10.0, abs=1e-4) and ex["profit_factor"] == pytest.approx(6.0, abs=1e-4)
    assert ex["p0_3strat_reference"]["profit_factor"] == pytest.approx(1.271)
    assert ex["p0_3strat_reference"]["net_pnl_usd"] == pytest.approx(1939.21)
    assert {"delta_win_rate_pct", "delta_profit_factor", "delta_expectancy_net_stress_pct", "delta_trades_per_day", "status"}.issubset(ex["vs_p0_3strat"].keys())

    txt = _run_pilot_report_db(tmp_path, monkeypatch, capsys, "multi_txt", multi_specs, json_mode=False)
    assert "DIRECTIONAL" in txt and "SCALP" in txt and "P0_3STRAT" in txt

    ctrl = _run_pilot_report_db(tmp_path, monkeypatch, capsys, "ctrl", [("SWING_4H", v) for _, v in multi_specs])
    assert [c["id"].split()[0] for c in out["criteria"]] == [f"A{i}" for i in range(1, 15)]
    assert out["criteria"] == ctrl["criteria"] and out["refutations"] == ctrl["refutations"] and out["verdict"] == ctrl["verdict"] == "INCONCLUSIVO"

    day0 = _run_pilot_report_db(tmp_path, monkeypatch, capsys, "day0", [])
    assert day0["closed_trades"] == 0 and day0["max_dd_stress_pct"] == 0.0
    for strat in FOUR_STRATEGIES:
        assert day0["by_strategy"][strat]["trades"] == 0 and day0["by_strategy"][strat]["net_pnl_usd"] == 0.0
    assert day0["slice_ex_directional"]["trades"] == 0 and day0["slice_ex_directional"]["vs_p0_3strat"]["status"] == "INSUFFICIENT_SAMPLE"

    strict_by = json.dumps(day0["by_strategy"], allow_nan=False)
    strict_ex = json.dumps(day0["slice_ex_directional"], allow_nan=False)
    assert "NaN" not in strict_by and "Infinity" not in strict_by and "NaN" not in strict_ex and "Infinity" not in strict_ex
    assert all(
        not (isinstance(v, float) and not math.isfinite(v))
        for bucket in list(by_s.values()) + [ex] for v in bucket.values() if isinstance(v, float)
    )


# --- 4. Operational Hygiene (sync_due_candles_once & /api/scanner/opportunities) ---


def test_s11_sync_due_candles_btc_5m_1d_throttle_and_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: List[Tuple[str, str, int]] = []
    fail_1d = [False]
    sample_df = _make_closed_ohlcv(n=5, tf_ms=300_000)

    class _SpyLoader:
        async def get_candles(self, symbol: str, timeframe: str, limit: int = 400, exchange: str = "binance", force_refresh: bool = False) -> pd.DataFrame:
            _ = (exchange, force_refresh)
            calls.append((symbol, timeframe, int(limit)))
            if timeframe == "1d" and fail_1d[0]: raise RuntimeError("transient_1d_upstream_timeout")
            return sample_df

        def sync_4h_from_1h(self, symbols: List[str], exchange: str, now_ms: Optional[int]) -> Dict[str, int]:
            _ = (symbols, exchange, now_ms)
            return {"BTCUSDT": 1}

    daemon = _build_daemon_for_arbiter(tmp_path, monkeypatch, tag="sync1d", loader=_SpyLoader())  # type: ignore[arg-type]
    daemon.core_symbols, daemon.scalp_symbols, daemon._recent_gp_symbols = ["BTCUSDT"], ["ETHUSDT"], []
    t0 = 1_760_006_400_000

    c1 = asyncio.run(daemon.sync_due_candles_once(now_ms=t0))
    assert set(c1.keys()) == {"5m", "15m", "1h", "4h", "1d"} and c1["1d"] == 1 and c1["5m"] == 1
    assert ("BTCUSDT", "5m") in [(s, tf) for s, tf, _ in calls] and ("BTCUSDT", "1d", 400) in calls
    calls.clear()
    c2 = asyncio.run(daemon.sync_due_candles_once(now_ms=t0 + 60_000))
    assert c2["1d"] == 0 and c2["5m"] == 1
    assert ("BTCUSDT", "5m") in [(s, tf) for s, tf, _ in calls] and ("BTCUSDT", "1d") not in [(s, tf) for s, tf, _ in calls]
    calls.clear()
    c3 = asyncio.run(daemon.sync_due_candles_once(now_ms=t0 + 3_600_000))
    assert c3["1d"] == 1 and ("BTCUSDT", "1d", 400) in calls
    calls.clear(); fail_1d[0] = True
    c4 = asyncio.run(daemon.sync_due_candles_once(now_ms=t0 + 7_200_000))
    assert c4["1d"] == 0 and ("BTCUSDT", "1d", 400) in calls
    calls.clear(); fail_1d[0] = False
    c5 = asyncio.run(daemon.sync_due_candles_once(now_ms=t0 + 7_260_000))
    assert c5["1d"] == 1 and ("BTCUSDT", "1d", 400) in calls


def _seed_valid_scanner_candles(db_path: Path) -> None:
    DataLoader(db_path=str(db_path))
    df_anom = _make_closed_ohlcv(n=96, tf_ms=MIN15_BAR_MS, base_px=100.0)
    df_anom.iloc[-15:, df_anom.columns.get_loc("high")] = df_anom.iloc[-15:]["close"] + 12.0
    df_anom.iloc[-15:, df_anom.columns.get_loc("low")] = df_anom.iloc[-15:]["close"] - 12.0
    df_anom.iloc[-1, df_anom.columns.get_loc("volume")] = 20_000.0
    with closing(sqlite3.connect(str(db_path), timeout=10.0)) as con:
        con.executemany(
            "INSERT INTO candles (symbol, timeframe, exchange, timestamp, open, high, low, close, volume, quote_volume) VALUES (?,?,?,?,?,?,?,?,?,?)",
            [("BTCUSDT", "15m", "binance", int(r.timestamp), float(r.open), float(r.high), float(r.low), float(r.close), float(r.volume), float(r.close * r.volume)) for r in df_anom.itertuples(index=False)],
        )
        con.commit()


def test_s11_scanner_and_flask_db_errors_return_500_never_cached_200(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    fi._SCANNER_OPPS_CACHE.clear()
    client = fi.app.test_client()
    no_tbl_db, bad_cols_db, corrupt_db = tmp_path / "no_candles_tbl.db", tmp_path / "missing_cols.db", tmp_path / "corrupt.db"
    with closing(sqlite3.connect(str(no_tbl_db), timeout=10.0)) as con:
        con.execute("CREATE TABLE other_table (id INTEGER PRIMARY KEY)"); con.commit()
    with pytest.raises(sqlite3.OperationalError):
        PairScanner(db_path=str(no_tbl_db)).scan_watchlist(["BTCUSDT"])
    with closing(sqlite3.connect(str(bad_cols_db), timeout=10.0)) as con:
        con.execute("CREATE TABLE candles (timestamp INTEGER, close REAL)"); con.commit()
    with pytest.raises(sqlite3.OperationalError):
        PairScanner(db_path=str(bad_cols_db)).scan_watchlist(["BTCUSDT"])
    corrupt_db.write_bytes(b"corrupt-sqlite-bytes-not-a-valid-header" * 4)
    with pytest.raises(sqlite3.DatabaseError):
        PairScanner(db_path=str(corrupt_db)).scan_watchlist(["BTCUSDT"])

    missing_db = tmp_path / "missing_then_valid.db"
    caplog.set_level(logging.WARNING)
    for bad_path in (missing_db, no_tbl_db, bad_cols_db, corrupt_db):
        caplog.clear(); monkeypatch.setattr(fi, "DB_PATH", str(bad_path))
        resp = client.get("/api/scanner/opportunities")
        assert resp.status_code == 500 and "error" in (resp.get_json() or {}), bad_path.name
        assert os.path.abspath(str(bad_path)) not in fi._SCANNER_OPPS_CACHE
        assert any(r.levelno >= logging.WARNING for r in caplog.records)

    monkeypatch.setattr(fi, "DB_PATH", str(missing_db))
    _seed_valid_scanner_candles(missing_db)
    resp_ok = client.get("/api/scanner/opportunities")
    assert resp_ok.status_code == 200
    payload = resp_ok.get_json()
    assert isinstance(payload, list) and len(payload) == 1 and payload[0]["symbol"] == "BTCUSDT"
