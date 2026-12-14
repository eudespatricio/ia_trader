"""Clean-room TDD contract suite for Phase 2 S8 closure (F1 RollbackGuard + F2 leaf loggers)."""

from __future__ import annotations

import importlib
import io
import logging
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from typing import Any

import pytest

from rollback_guard import DefensiveRiskPolicy, RiskPolicy, RollbackGuard

LEAF_LOGGER_TARGETS = [
    pytest.param("antigravity_cli_arbiter", "ia_trader.antigravity_arbiter", "[antigravity_arbiter]", id="antigravity"),
    pytest.param("chatgpt_assistant", "ia_trader.chatgpt_assistant", "[chatgpt_assistant]", id="chatgpt_assistant"),
    pytest.param("consensus_judge", "ia_trader.consensus", "[consensus]", id="consensus_judge"),
]


def _make_guard(db_path: Path) -> RollbackGuard:
    return RollbackGuard(
        db_path=str(db_path),
        max_consecutive_losses=4,
        min_win_rate_threshold=30.0,
        rolling_window_min_trades=10,
        max_total_drawdown_pct=15.0,
        max_daily_drawdown_pct=15.0,
    )


def _metrics(
    *,
    streak_type: str = "LOSS",
    streak_count: int = 0,
    rolling_count: int = 15,
    rolling_wr: float = 45.0,
    rolling_pf: float = 0.90,
    dd_pct: float = 5.0,
    equity: float = 10000.0,
) -> dict[str, Any]:
    return {
        "current_streak_type": streak_type,
        "current_streak_count": streak_count,
        "rolling_trades_count": rolling_count,
        "rolling_win_rate": rolling_wr,
        "rolling_profit_factor": rolling_pf,
        "total_trades": rolling_count,
        "win_rate": rolling_wr,
        "profit_factor": rolling_pf,
        "current_drawdown_pct": dd_pct,
        "current_equity": equity,
    }


def _query_state(db_path: Path) -> dict[str, Any]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT * FROM circuit_breaker_state WHERE id = 1").fetchone()
        assert row is not None, "circuit_breaker_state row id=1 missing"
        return dict(row)
    finally:
        conn.close()


def _query_events(db_path: Path) -> list[dict[str, Any]]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute("SELECT * FROM circuit_breaker_events ORDER BY id ASC").fetchall()]
    finally:
        conn.close()


def _set_cooldown_until(db_path: Path, guard: RollbackGuard, ts_ms: int) -> None:
    guard.status.cooldown_until = ts_ms
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("UPDATE circuit_breaker_state SET cooldown_until = ? WHERE id = 1", (ts_ms,))
        conn.commit()
    finally:
        conn.close()


def _seed_db(
    db_path: Path,
    *,
    state_row: tuple[str, int, str, int, int, int, int],
    events: list[tuple[int, str, str, str, float, int, int, str]] | None = None,
) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS circuit_breaker_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                state TEXT NOT NULL,
                reason TEXT NOT NULL,
                drawdown_pct REAL NOT NULL,
                consecutive_losses INTEGER NOT NULL,
                cooldown_until INTEGER,
                actions_json TEXT
            )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS circuit_breaker_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                state TEXT NOT NULL,
                is_trading_allowed INTEGER NOT NULL,
                reason TEXT NOT NULL,
                cooldown_until INTEGER NOT NULL,
                is_rollback_active INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                loss_streak_baseline INTEGER NOT NULL DEFAULT 0
            )"""
        )
        conn.execute(
            """INSERT OR REPLACE INTO circuit_breaker_state (
                id, state, is_trading_allowed, reason, cooldown_until,
                is_rollback_active, updated_at, loss_streak_baseline
            ) VALUES (1, ?, ?, ?, ?, ?, ?, ?)""",
            state_row,
        )
        for ev in events or []:
            conn.execute(
                """INSERT INTO circuit_breaker_events (
                    timestamp, event_type, state, reason, drawdown_pct,
                    consecutive_losses, cooldown_until, actions_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                ev,
            )
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# F1: RollbackGuard contracts
# ---------------------------------------------------------------------------


def test_f1_1_degradation_concurrent_with_cooldown_trip(tmp_path: Path) -> None:
    db_path = tmp_path / "f1_1.db"
    guard = _make_guard(db_path)

    status = guard.evaluate_telemetry(
        _metrics(streak_type="LOSS", streak_count=4, rolling_count=15, rolling_wr=26.67, rolling_pf=0.539, dd_pct=7.5)
    )

    assert status.state == "COOLDOWN"
    assert status.is_trading_allowed is False
    assert status.is_rollback_active is True
    assert isinstance(guard.get_risk_policy(), DefensiveRiskPolicy)
    assert "ROLLBACK_TO_DEFENSIVE_MODE" in status.actions_taken

    event_types = {e["event_type"] for e in _query_events(db_path)}
    assert "DEGRADATION_ROLLBACK_ACTIVATED" in event_types
    assert "CONSECUTIVE_LOSS_COOLDOWN" in event_types
    assert _query_state(db_path)["is_rollback_active"] == 1


def test_f1_2_degradation_during_active_cooldown(tmp_path: Path) -> None:
    db_path = tmp_path / "f1_2.db"
    guard = _make_guard(db_path)

    initial = guard.evaluate_telemetry(
        _metrics(streak_type="LOSS", streak_count=4, rolling_count=15, rolling_wr=45.0, rolling_pf=0.90, dd_pct=5.0)
    )
    assert initial.state == "COOLDOWN"
    assert initial.is_trading_allowed is False
    assert initial.is_rollback_active is False
    assert initial.cooldown_until > int(time.time() * 1000)

    status = guard.evaluate_telemetry(
        _metrics(streak_type="LOSS", streak_count=5, rolling_count=15, rolling_wr=26.67, rolling_pf=0.539, dd_pct=7.5)
    )

    assert status.state == "COOLDOWN"
    assert status.is_trading_allowed is False
    assert status.is_rollback_active is True
    assert isinstance(guard.get_risk_policy(), DefensiveRiskPolicy)

    state_row = _query_state(db_path)
    assert state_row["is_rollback_active"] == 1
    assert state_row["loss_streak_baseline"] == 5
    assert "DEGRADATION_ROLLBACK_ACTIVATED" in {e["event_type"] for e in _query_events(db_path)}


def test_f1_3_persistence_across_restart_expired_cooldown_preserves_rollback(tmp_path: Path) -> None:
    db_path = tmp_path / "f1_3_expired.db"
    past_ms = int(time.time() * 1000) - 60_000
    _seed_db(db_path, state_row=("COOLDOWN", 0, "COOLDOWN ACIONADO", past_ms, 1, past_ms - 60_000, 4))

    guard = _make_guard(db_path)

    assert guard.status.state == "CLEAR"
    assert guard.status.is_trading_allowed is True
    assert guard.status.cooldown_until == 0
    assert guard.status.is_rollback_active is True
    assert isinstance(guard.get_risk_policy(), DefensiveRiskPolicy)
    assert "ROLLBACK_TO_DEFENSIVE_MODE" in guard.status.actions_taken


def test_f1_3_persistence_across_restart_active_cooldown_preserves_state(tmp_path: Path) -> None:
    db_path = tmp_path / "f1_3_active.db"
    now_ms = int(time.time() * 1000)
    _seed_db(db_path, state_row=("COOLDOWN", 0, "COOLDOWN ACIONADO", now_ms + 3_600_000, 1, now_ms - 10_000, 4))

    guard = _make_guard(db_path)

    assert guard.status.state == "COOLDOWN"
    assert guard.status.is_trading_allowed is False
    assert guard.status.is_rollback_active is True
    assert isinstance(guard.get_risk_policy(), DefensiveRiskPolicy)


def test_f1_4_path_a_can_open_expiry_prevents_cooldown_retrip_loop(tmp_path: Path) -> None:
    db_path = tmp_path / "f1_4_a.db"
    guard = _make_guard(db_path)

    assert guard.evaluate_telemetry(_metrics(streak_type="LOSS", streak_count=4)).state == "COOLDOWN"
    assert guard.evaluate_telemetry(_metrics(streak_type="LOSS", streak_count=5)).state == "COOLDOWN"

    _set_cooldown_until(db_path, guard, int(time.time() * 1000) - 10_000)
    allowed, _ = guard.can_open_new_position("BTCUSDT", "DIRECTIONAL")
    assert allowed is True
    assert guard.status.state == "CLEAR"

    st_after = guard.evaluate_telemetry(_metrics(streak_type="LOSS", streak_count=5))
    assert st_after.state == "CLEAR"
    assert st_after.is_trading_allowed is True
    assert st_after.consecutive_losses == 0

    reloaded = _make_guard(db_path)
    st_reload = reloaded.evaluate_telemetry(_metrics(streak_type="LOSS", streak_count=5))
    assert st_reload.state == "CLEAR"
    assert st_reload.is_trading_allowed is True
    assert st_reload.consecutive_losses == 0
    assert sum(1 for e in _query_events(db_path) if e["event_type"] == "CONSECUTIVE_LOSS_COOLDOWN") == 1

    st_8 = reloaded.evaluate_telemetry(_metrics(streak_type="LOSS", streak_count=8))
    assert st_8.state == "CLEAR"
    assert st_8.consecutive_losses == 3

    st_9 = reloaded.evaluate_telemetry(_metrics(streak_type="LOSS", streak_count=9))
    assert st_9.state == "COOLDOWN"
    assert st_9.is_trading_allowed is False
    assert sum(1 for e in _query_events(db_path) if e["event_type"] == "CONSECUTIVE_LOSS_COOLDOWN") == 2


def test_f1_4_path_b_evaluate_telemetry_expiry_prevents_retrip_loop(tmp_path: Path) -> None:
    db_path = tmp_path / "f1_4_b.db"
    guard = _make_guard(db_path)

    assert guard.evaluate_telemetry(_metrics(streak_type="LOSS", streak_count=4)).state == "COOLDOWN"
    assert guard.evaluate_telemetry(_metrics(streak_type="LOSS", streak_count=5)).state == "COOLDOWN"

    _set_cooldown_until(db_path, guard, int(time.time() * 1000) - 10_000)
    st_after = guard.evaluate_telemetry(_metrics(streak_type="LOSS", streak_count=5))

    assert st_after.state == "CLEAR"
    assert st_after.is_trading_allowed is True
    assert st_after.consecutive_losses == 0
    assert guard.loss_streak_baseline >= 5
    assert _query_state(db_path)["loss_streak_baseline"] >= 5

    events = _query_events(db_path)
    assert any(e["event_type"] == "COOLDOWN_EXPIRED" for e in events)
    assert sum(1 for e in events if e["event_type"] == "CONSECUTIVE_LOSS_COOLDOWN") == 1


def test_f1_5_post_win_baseline_clears_and_stays_zero_on_reload(tmp_path: Path) -> None:
    db_path = tmp_path / "f1_5.db"
    guard = _make_guard(db_path)

    assert guard.evaluate_telemetry(_metrics(streak_type="LOSS", streak_count=4)).state == "COOLDOWN"
    _set_cooldown_until(db_path, guard, int(time.time() * 1000) - 10_000)
    assert guard.can_open_new_position("BTCUSDT", "DIRECTIONAL")[0] is True
    assert guard.loss_streak_baseline >= 4
    assert any(e["event_type"] == "COOLDOWN_EXPIRED" for e in _query_events(db_path))

    st_win = guard.evaluate_telemetry(_metrics(streak_type="WIN", streak_count=1, rolling_wr=50.0, rolling_pf=1.2))
    assert st_win.state == "CLEAR"
    assert guard.loss_streak_baseline == 0
    assert _query_state(db_path)["loss_streak_baseline"] == 0

    reloaded = _make_guard(db_path)
    assert reloaded.loss_streak_baseline == 0


def test_f1_6_legacy_pre_f1_db_seeding_and_live_deploy_sim(tmp_path: Path) -> None:
    db_path = tmp_path / "f1_6.db"
    now_ms = int(time.time() * 1000)
    _seed_db(
        db_path,
        state_row=("CLEAR", 1, "Cooldown expirado. Sistema liberado.", 0, 0, now_ms - 90_000, 0),
        events=[
            (now_ms - 300_000, "MANUAL_RESET", "CLEAR", "Reset manual", 0.0, 0, 0, "[]"),
            (now_ms - 200_000, "CONSECUTIVE_LOSS_COOLDOWN", "COOLDOWN", "COOLDOWN 4", 6.0, 4, now_ms - 100_000, "[]"),
            (now_ms - 100_000, "COOLDOWN_EXPIRED", "CLEAR", "Cooldown expirado. Sistema liberado.", 7.5, 5, 0, "[]"),
        ],
    )

    guard = _make_guard(db_path)
    assert guard.loss_streak_baseline == 5

    status = guard.evaluate_telemetry(
        _metrics(streak_type="LOSS", streak_count=5, rolling_count=15, rolling_wr=20.0, rolling_pf=0.3444, dd_pct=9.45)
    )

    assert status.state == "CLEAR"
    assert status.is_trading_allowed is True
    assert status.is_rollback_active is True
    assert isinstance(guard.get_risk_policy(), DefensiveRiskPolicy)

    events = _query_events(db_path)
    assert sum(1 for e in events if e["event_type"] == "CONSECUTIVE_LOSS_COOLDOWN") == 1
    assert any(e["event_type"] == "DEGRADATION_ROLLBACK_ACTIVATED" for e in events)


def test_f1_7_pre_manual_reset_events_ignored(tmp_path: Path) -> None:
    db_path = tmp_path / "f1_7.db"
    now_ms = int(time.time() * 1000)
    _seed_db(
        db_path,
        state_row=("CLEAR", 1, "Cooldown expirado. Sistema liberado.", 0, 0, now_ms - 50_000, 0),
        events=[
            (now_ms - 200_000, "COOLDOWN_EXPIRED", "CLEAR", "Cooldown expirado. Sistema liberado.", 7.5, 5, 0, "[]"),
            (now_ms - 100_000, "MANUAL_RESET", "CLEAR", "Reset manual", 0.0, 0, 0, "[]"),
        ],
    )

    assert _make_guard(db_path).loss_streak_baseline == 0


def test_f1_8_defensive_strategy_gating_and_recovery(tmp_path: Path) -> None:
    db_path = tmp_path / "f1_8.db"
    guard = _make_guard(db_path)

    st_deg = guard.evaluate_telemetry(
        _metrics(streak_type="LOSS", streak_count=1, rolling_count=15, rolling_wr=25.0, rolling_pf=0.50, dd_pct=4.0)
    )
    assert st_deg.state == "CLEAR"
    assert st_deg.is_rollback_active is True
    assert isinstance(guard.get_risk_policy(), DefensiveRiskPolicy)
    assert "ROLLBACK_TO_DEFENSIVE_MODE" in st_deg.actions_taken

    assert guard.can_open_new_position("BTCUSDT", "DIRECTIONAL")[0] is True
    assert guard.can_open_new_position("BTCUSDT", "SWING_4H")[0] is True
    assert guard.can_open_new_position("BTCUSDT", "SCALP")[0] is False
    assert guard.can_open_new_position("BTCUSDT", "GOLDEN_POT")[0] is False

    st_rec = guard.evaluate_telemetry(
        _metrics(streak_type="WIN", streak_count=3, rolling_count=15, rolling_wr=60.0, rolling_pf=1.50, dd_pct=1.0)
    )
    assert st_rec.is_rollback_active is False
    policy = guard.get_risk_policy()
    assert isinstance(policy, RiskPolicy) and not isinstance(policy, DefensiveRiskPolicy)
    assert "ROLLBACK_TO_DEFENSIVE_MODE" not in st_rec.actions_taken
    assert any(e["event_type"] == "DEGRADATION_ROLLBACK_RECOVERED" for e in _query_events(db_path))

    assert guard.can_open_new_position("BTCUSDT", "SCALP")[0] is True
    assert guard.can_open_new_position("BTCUSDT", "GOLDEN_POT")[0] is True


# ---------------------------------------------------------------------------
# F2: Leaf loggers contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("module_name", "logger_name", "tag"), LEAF_LOGGER_TARGETS)
def test_f2_leaf_logger_config_emission_and_reload(
    module_name: str,
    logger_name: str,
    tag: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    mod = importlib.import_module(module_name)
    leaf = logging.getLogger(logger_name)

    assert logging.getLogger("ia_trader").handlers == []
    assert leaf.getEffectiveLevel() == logging.INFO
    assert leaf.propagate is True
    assert len(leaf.handlers) == 1

    handler = leaf.handlers[0]
    assert isinstance(handler, logging.StreamHandler)
    assert not isinstance(handler, logging.FileHandler)
    assert handler.stream not in (sys.stderr, sys.__stderr__)
    assert handler.formatter is not None

    buf = io.StringIO()
    orig_stream = handler.setStream(buf)
    try:
        with caplog.at_level(logging.INFO, logger=logger_name):
            leaf.info("probe")
    finally:
        handler.setStream(orig_stream)

    lines = buf.getvalue().splitlines()
    assert len(lines) == 1
    assert tag in lines[0] and "probe" in lines[0]
    assert any(
        rec.name == logger_name and rec.levelno == logging.INFO and rec.getMessage() == "probe"
        for rec in caplog.records
    )

    importlib.reload(mod)
    assert len(logging.getLogger(logger_name).handlers) == 1
    assert logging.getLogger("ia_trader").handlers == []


@pytest.mark.parametrize(("module_name", "logger_name", "tag"), LEAF_LOGGER_TARGETS)
def test_f2_leaf_logger_clean_subprocess_writes_stdout(module_name: str, logger_name: str, tag: str) -> None:
    script = (
        f"import importlib, logging, sys; "
        f"importlib.import_module({module_name!r}); "
        f"assert logging.getLogger('ia_trader').handlers == []; "
        f"lg = logging.getLogger({logger_name!r}); "
        f"assert len(lg.handlers) == 1; "
        f"assert lg.handlers[0].stream is sys.stdout; "
        f"lg.info('probe')"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False, timeout=20)
    assert proc.returncode == 0, f"stderr={proc.stderr!r} stdout={proc.stdout!r}"
    stdout_lines = proc.stdout.splitlines()
    assert len(stdout_lines) == 1
    assert tag in stdout_lines[0] and "probe" in stdout_lines[0]
    assert proc.stderr == ""
