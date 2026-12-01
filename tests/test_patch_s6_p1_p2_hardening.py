"""Independent behavioral pytest suite for Patch S6 P1+P2 hardening contracts.

Contracts covered:
  - P1_1_non_blocking_ml_retrain
  - P1_2_no_double_walk_forward
  - P1_3_default_max_candles_8m
  - P2_1_lgbm_cuda_probe_clean_and_cached
  - P2_2_gp_climax_log_dedup_per_bar
  - P2_3_gitignore_archives

Strictly uses tmp_path SQLite DBs, temp model directories, and synthetic data.
Never touches production datasets/*.db or models/*.joblib.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import os
import sqlite3
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SCRIPTS_DIR = os.path.join(ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import learning_tracker as lt  # noqa: E402
import model_trainer as mt  # noqa: E402
from model_trainer import ModelTrainer  # noqa: E402
import scripts.run_paper_simulation as rps  # noqa: E402
from smart_trade import PaperTradingEngine  # noqa: E402


HOUR_MS = 3_600_000
GP_BAR_MS = rps.GP_BAR_MS


# ---------------------------------------------------------------------------
# Isolated test helpers
# ---------------------------------------------------------------------------

class FakeLoader:
    """Minimal loader named FakeLoader so daemon offline/test defaults activate cleanly."""

    def __init__(self, data_by_sym: Optional[Dict[str, pd.DataFrame]] = None):
        self.data_by_sym = data_by_sym or {}

    async def get_candles(self, symbol: str, timeframe: str, limit: int = 1000, exchange: str = "binance"):
        return self.data_by_sym.get(symbol, pd.DataFrame()).copy()

    async def close(self):
        return None


class _OneScanner:
    def __init__(self, symbol: str = "SOLUSDT"):
        self.symbol = symbol

    async def scan_market(self, force_refresh: bool = False):
        return {
            "top_swings": [{"symbol": self.symbol, "volume_24h_usd": 500e6}],
            "top_scalps": [],
        }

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


def _make_engine(db_path: str) -> PaperTradingEngine:
    return PaperTradingEngine(
        initial_capital=20_000.0,
        db_path=db_path,
        restore=False,
        max_concurrent_positions=10,
    )


def _make_daemon(tmp_path, db_name: str, loader: Optional[FakeLoader] = None, symbol: str = "SOLUSDT") -> rps.PaperTradingDaemon:
    eng = _make_engine(str(tmp_path / db_name))
    return rps.PaperTradingDaemon(
        poll_interval_seconds=0.005,
        engine=eng,
        loader=loader or FakeLoader(),
        golden_pot_agent=_OneScanner(symbol=symbol),
        tape_agent=_MatchTape(str(tmp_path / f"micro_{db_name}")),
        enforce_gp_btc_macro=False,
        enable_realtime_monitor=False,
    )


class _ShiftedTime:
    """Module proxy for rps.time that shifts monotonic() without touching stdlib time."""

    def __init__(self, shift_s: float = 0.0):
        self.shift_s = shift_s

    def __getattr__(self, name: str):
        return getattr(time, name)

    def monotonic(self) -> float:
        return time.monotonic() + self.shift_s


def _stub_daemon_cycle_evaluations(
    daemon: rps.PaperTradingDaemon,
    on_first_cycle: Optional[Any] = None,
) -> Dict[str, int]:
    state = {"cycles": 0}

    async def _noop():
        return None

    async def _tick_update():
        state["cycles"] += 1
        if state["cycles"] == 1 and on_first_cycle is not None:
            on_first_cycle()

    daemon.update_active_positions = _tick_update
    daemon.evaluate_golden_pot_opportunities = _noop
    daemon.evaluate_scalp_opportunities = _noop
    daemon.evaluate_swing_opportunities = _noop
    daemon.evaluate_swing_4h_opportunities = _noop
    daemon._run_daily_ml_retrain_15m = lambda *a, **k: {}
    return state


def _gp_climax_df(
    ts_last: int,
    *,
    side: str = "BUY",
    rsi_val: float = 82.0,
    n: int = 210,
) -> pd.DataFrame:
    """Build >= GP_MIN_WARMUP_CANDLES bars that trigger gp_momentum_trigger AND climax exhaustion."""
    sgn = 1.0 if side == "BUY" else -1.0
    close_last = 100.0
    atr_last = 1.0
    ts = ts_last - GP_BAR_MS * np.arange(n)[::-1]
    base = close_last - sgn * 3.0
    df = pd.DataFrame({
        "timestamp": ts,
        "open": np.full(n, base, dtype=float),
        "high": np.full(n, base + 0.5, dtype=float),
        "low": np.full(n, base - 0.5, dtype=float),
        "close": np.full(n, base, dtype=float),
        "volume": np.full(n, 10.0, dtype=float),
        "sma_200": np.full(n, 95.0 if side == "BUY" else 105.0, dtype=float),
        "rsi_14": np.full(n, 50.0, dtype=float),
        "atr_14": np.full(n, atr_last / 3.0, dtype=float),
        "volume_zscore_20": np.full(n, 0.0, dtype=float),
        "dist_vwap_pct": np.full(n, 0.0, dtype=float),
        "liquidity_sweep_bull": np.zeros(n, dtype=int),
        "liquidity_sweep_bear": np.zeros(n, dtype=int),
        "at_bullish_poi": np.zeros(n, dtype=int),
        "at_bearish_poi": np.zeros(n, dtype=int),
    })
    i = df.index[-1]
    df.loc[i, "open"] = close_last - sgn * 2.4
    df.loc[i, "close"] = close_last
    df.loc[i, "high"] = close_last + 0.1 if side == "BUY" else close_last + 2.5
    df.loc[i, "low"] = close_last - 2.5 if side == "BUY" else close_last - 0.1
    df.loc[i, "atr_14"] = atr_last
    df.loc[i, "volume_zscore_20"] = 3.0
    df.loc[i, "rsi_14"] = float(rsi_val)
    return df


def _create_candles_db(db_path: str) -> None:
    with sqlite3.connect(db_path) as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS candles (
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                timestamp INTEGER NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume REAL NOT NULL,
                exchange TEXT DEFAULT 'binance',
                PRIMARY KEY (symbol, timeframe, timestamp, exchange)
            )
            """
        )
        con.commit()


def _insert_synthetic_1h_for_ml(db_path: str, symbol: str, n_bars: int, start_ts: int) -> None:
    rows = []
    for i in range(n_bars):
        ts = start_ts + i * HOUR_MS
        base = 100.0 + 7.0 * math.sin(i * 0.19) + 3.0 * math.cos(i * 0.43)
        step = 1.1 * math.sin(i * 0.71)
        o = base
        c = max(10.0, base + step)
        h = max(o, c) * (1.0 + 0.008 + 0.003 * ((i % 3) == 0))
        l = min(o, c) * (1.0 - 0.008 - 0.003 * ((i % 4) == 0))
        v = 1000.0 + 200.0 * (i % 7)
        rows.append((symbol, "1h", ts, o, h, l, c, v, "binance"))
    with sqlite3.connect(db_path) as con:
        con.executemany(
            "INSERT OR REPLACE INTO candles (symbol, timeframe, timestamp, open, high, low, close, volume, exchange) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        con.commit()


def _assert_metrics_equal(a: Dict[str, Any], b: Dict[str, Any]) -> None:
    assert set(a.keys()) == set(b.keys())
    for k in a:
        va, vb = a[k], b[k]
        if isinstance(va, np.ndarray) or isinstance(vb, np.ndarray):
            assert np.array_equal(np.asarray(va), np.asarray(vb)), f"Mismatch on array key {k}"
        elif isinstance(va, float) and isinstance(vb, float):
            assert va == pytest.approx(vb), f"Mismatch on float key {k}"
        else:
            assert va == vb, f"Mismatch on key {k}"


def _make_synthetic_xy(n: int = 240) -> Tuple[pd.DataFrame, pd.Series, np.ndarray]:
    rng = np.random.default_rng(12345)
    X = pd.DataFrame({
        "f1": rng.normal(0.0, 1.0, size=n),
        "f2": rng.normal(0.0, 1.0, size=n),
        "f3": rng.normal(0.0, 1.0, size=n),
        "f4": rng.normal(0.0, 1.0, size=n),
    })
    raw = X["f1"] - 0.5 * X["f2"] + 0.25 * rng.normal(0.0, 1.0, size=n)
    labels = np.where(raw > 0.4, 1, np.where(raw < -0.4, -1, 0))
    y = pd.Series(labels, name="label")
    timestamps = 1_700_000_000_000 + np.arange(n, dtype=np.int64) * HOUR_MS
    return X, y, timestamps


# ---------------------------------------------------------------------------
# P1.1: Non-blocking ML retrain in background + concurrency guard + order + cancel
# ---------------------------------------------------------------------------

def test_p1_1_ml_retrain_runs_in_background_non_blocking_with_concurrency_guard_and_order(tmp_path, monkeypatch):
    daemon = _make_daemon(tmp_path, "p1_1_bg.db")
    shifted_time = _ShiftedTime(0.0)
    monkeypatch.setattr(rps, "time", shifted_time)

    def _advance_past_warmup():
        shifted_time.shift_s = 100.0

    state = _stub_daemon_cycle_evaluations(daemon, on_first_cycle=_advance_past_warmup)

    # Seed stale check (>24h ago)
    daemon._last_ml_retrain_check_s = time.time() - 90_000.0

    events: List[str] = []
    retrain_started_ev = threading.Event()
    retrain_release_ev = threading.Event()
    retrain_finished_ev = threading.Event()
    counts = {"refresh": 0, "retrain": 0}

    async def _fake_refresh(*args, **kwargs):
        counts["refresh"] += 1
        events.append("refresh_start")
        await asyncio.sleep(0)
        events.append("refresh_end")
        return {"BTCUSDT": 200}

    def _blocking_retrain(db_path: Optional[str] = None):
        counts["retrain"] += 1
        events.append("retrain_start")
        retrain_started_ev.set()
        released = retrain_release_ev.wait(timeout=5.0)
        assert released, "Timed out waiting for test to release blocking retrain event"
        events.append("retrain_end")
        retrain_finished_ev.set()
        return {"lgbm": {"status": "RETAINED"}}

    monkeypatch.setattr(daemon, "_refresh_training_majors_1h", _fake_refresh)
    monkeypatch.setattr(daemon, "_run_daily_ml_retrain_models", _blocking_retrain)
    monkeypatch.setattr(daemon, "_run_daily_ml_retrain_15m", lambda *a, **k: {})

    async def _scenario():
        loop_task = asyncio.create_task(daemon.run_loop(max_cycles=0))
        try:
            # Wait until background retrain hits the blocking threading.Event
            deadline = time.monotonic() + 5.0
            while not retrain_started_ev.is_set():
                assert time.monotonic() < deadline, "Background retrain did not start in time"
                await asyncio.sleep(0.01)

            task_ref = daemon._ml_retrain_task
            assert task_ref is not None
            assert not task_ref.done()
            cycles_at_block = state["cycles"]

            # Prove main loop advances >= 3 cycles while retrain is still blocked,
            # AND force stale timestamp to test the in-flight concurrency guard.
            deadline = time.monotonic() + 5.0
            while state["cycles"] < cycles_at_block + 4:
                assert time.monotonic() < deadline, (
                    f"Main loop stalled at cycle {state['cycles']} while retrain blocked"
                )
                daemon._last_ml_retrain_check_s = time.time() - 90_000.0
                await asyncio.sleep(0.01)

            assert not retrain_finished_ev.is_set()
            assert daemon._ml_retrain_task is task_ref
            assert not task_ref.done()
            assert counts["refresh"] == 1
            assert counts["retrain"] == 1

            # Restore fresh check timestamp and release background retrain
            daemon._last_ml_retrain_check_s = time.time()
            retrain_release_ev.set()
            await asyncio.wait_for(task_ref, timeout=5.0)
            assert retrain_finished_ev.is_set()
            assert task_ref.done() and not task_ref.cancelled()
            assert task_ref.exception() is None
        finally:
            retrain_release_ev.set()
            daemon.is_running = False
            await asyncio.wait_for(loop_task, timeout=5.0)

    asyncio.run(_scenario())

    assert events == ["refresh_start", "refresh_end", "retrain_start", "retrain_end"]
    assert counts == {"refresh": 1, "retrain": 1}
    assert daemon._ml_retrain_task is None


def test_p1_1_shutdown_cancels_pending_ml_retrain_task_cleanly(tmp_path, monkeypatch):
    daemon = _make_daemon(tmp_path, "p1_1_cancel.db")
    shifted_time = _ShiftedTime(0.0)
    monkeypatch.setattr(rps, "time", shifted_time)

    def _advance_past_warmup():
        shifted_time.shift_s = 100.0

    _stub_daemon_cycle_evaluations(daemon, on_first_cycle=_advance_past_warmup)
    daemon._last_ml_retrain_check_s = time.time() - 90_000.0

    cancel_state = {"entered": False, "cancelled": False, "retrain_called": False}

    async def _scenario():
        bg_entered = asyncio.Event()
        never_set = asyncio.Event()

        async def _pending_refresh(*args, **kwargs):
            cancel_state["entered"] = True
            bg_entered.set()
            try:
                await never_set.wait()
            except asyncio.CancelledError:
                cancel_state["cancelled"] = True
                raise

        def _never_called_retrain(db_path: Optional[str] = None):
            cancel_state["retrain_called"] = True
            return {}

        monkeypatch.setattr(daemon, "_refresh_training_majors_1h", _pending_refresh)
        monkeypatch.setattr(daemon, "_run_daily_ml_retrain_models", _never_called_retrain)

        loop_task = asyncio.create_task(daemon.run_loop(max_cycles=0))
        await asyncio.wait_for(bg_entered.wait(), timeout=5.0)

        retrain_task = daemon._ml_retrain_task
        assert retrain_task is not None
        assert not retrain_task.done()

        # Cancel run_loop while _ml_retrain_task is pending
        loop_task.cancel()
        await asyncio.wait_for(loop_task, timeout=5.0)

        assert retrain_task.done()
        assert retrain_task.cancelled()
        assert daemon._ml_retrain_task is None
        assert daemon.is_running is False

        current = asyncio.current_task()
        dangling = [
            t for t in asyncio.all_tasks()
            if t is not current and not t.done()
        ]
        assert dangling == []

    asyncio.run(_scenario())
    assert cancel_state["entered"] is True
    assert cancel_state["cancelled"] is True
    assert cancel_state["retrain_called"] is False


def test_p1_1_request_shutdown_during_refresh_orders_teardown_and_skips_cpu_retrain(tmp_path, monkeypatch):
    daemon = _make_daemon(tmp_path, "p1_1_sig_refresh.db")
    shifted_time = _ShiftedTime(0.0)
    monkeypatch.setattr(rps, "time", shifted_time)
    _stub_daemon_cycle_evaluations(daemon, on_first_cycle=lambda: setattr(shifted_time, "shift_s", 100.0))
    daemon._last_ml_retrain_check_s = time.time() - 90_000.0

    teardown_order: List[str] = []
    retrain_called = {"count": 0}
    refresh_cancelled = {"flag": False}

    orig_flush = daemon.engine.funnel_flush
    orig_scanner_close = daemon.scanner.close
    orig_loader_close = daemon.loader.close

    def _spy_flush():
        if daemon._shutdown_requested:
            teardown_order.append("funnel_flush")
        return orig_flush()

    async def _spy_scanner_close():
        teardown_order.append("scanner_close")
        return await orig_scanner_close()

    async def _spy_loader_close():
        teardown_order.append("loader_close")
        return await orig_loader_close()

    monkeypatch.setattr(daemon.engine, "funnel_flush", _spy_flush)
    monkeypatch.setattr(daemon.scanner, "close", _spy_scanner_close)
    monkeypatch.setattr(daemon.loader, "close", _spy_loader_close)

    async def _scenario():
        bg_entered = asyncio.Event()
        never_set = asyncio.Event()

        async def _slow_refresh(*args, **kwargs):
            bg_entered.set()
            try:
                await never_set.wait()
            except asyncio.CancelledError:
                refresh_cancelled["flag"] = True
                raise

        def _never_retrain(db_path: Optional[str] = None):
            retrain_called["count"] += 1
            return {}

        monkeypatch.setattr(daemon, "_refresh_training_majors_1h", _slow_refresh)
        monkeypatch.setattr(daemon, "_run_daily_ml_retrain_models", _never_retrain)

        loop_task = asyncio.create_task(daemon.run_loop(max_cycles=0))
        await asyncio.wait_for(bg_entered.wait(), timeout=5.0)
        retrain_task = daemon._ml_retrain_task
        assert retrain_task is not None and not retrain_task.done()

        daemon.request_shutdown()
        await asyncio.wait_for(loop_task, timeout=3.0)

        assert daemon._shutdown_requested is True
        assert daemon._ml_retrain_task is None
        assert retrain_task.done() and retrain_task.cancelled()

    asyncio.run(_scenario())
    assert refresh_cancelled["flag"] is True
    assert retrain_called["count"] == 0
    assert teardown_order == ["funnel_flush", "scanner_close", "loader_close"]

    # Also verify _run_daily_ml_retrain_background skips to_thread if _shutdown_requested flips during refresh
    daemon2 = _make_daemon(tmp_path, "p1_1_skip_after_refresh.db")
    cpu_calls = {"count": 0}

    async def _refresh_sets_shutdown(*args, **kwargs):
        daemon2._shutdown_requested = True
        return {"BTCUSDT": 200}

    def _cpu_retrain_should_not_run(db_path: Optional[str] = None):
        cpu_calls["count"] += 1
        return {}

    monkeypatch.setattr(daemon2, "_refresh_training_majors_1h", _refresh_sets_shutdown)
    monkeypatch.setattr(daemon2, "_run_daily_ml_retrain_models", _cpu_retrain_should_not_run)
    monkeypatch.setattr(daemon2, "_run_daily_ml_retrain_15m", _cpu_retrain_should_not_run)
    asyncio.run(daemon2._run_daily_ml_retrain_background())
    assert cpu_calls["count"] == 0


def test_p1_1_request_shutdown_during_retrain_stops_before_rf_and_bounds_teardown(tmp_path, monkeypatch):
    # Part 1: _run_daily_ml_retrain_models stops before "rf" if _shutdown_requested is set during "lgbm"
    daemon_models = _make_daemon(tmp_path, "p1_1_stop_rf.db")
    trained_models: List[str] = []

    class _FakeEvolutionManager:
        def __init__(self, db_path: str, model_dir: str):
            self.db_path = db_path
            self.model_dir = model_dir

        def run_retraining_cycle(self, model_type: str = "lgbm", **kwargs):
            trained_models.append(model_type)
            if model_type == "lgbm":
                daemon_models._shutdown_requested = True
            return {"status": "RETAINED", "model_type": model_type, "rationale": "ok"}

    monkeypatch.setattr(lt, "ModelEvolutionManager", _FakeEvolutionManager)
    reports = daemon_models._run_daily_ml_retrain_models()
    assert trained_models == ["lgbm"]
    assert list(reports.keys()) == ["lgbm"]

    # Part 2: Bounded ~1.5s teardown & strict ordering when worker thread blocks > 1.5s
    daemon = _make_daemon(tmp_path, "p1_1_bounded_teardown.db")
    shifted_time = _ShiftedTime(0.0)
    monkeypatch.setattr(rps, "time", shifted_time)
    _stub_daemon_cycle_evaluations(daemon, on_first_cycle=lambda: setattr(shifted_time, "shift_s", 100.0))
    daemon._last_ml_retrain_check_s = time.time() - 90_000.0

    retrain_started = threading.Event()
    release_worker = threading.Event()
    worker_exited = threading.Event()
    teardown_trace: List[Tuple[str, bool]] = []

    orig_flush = daemon.engine.funnel_flush
    orig_scanner_close = daemon.scanner.close
    orig_loader_close = daemon.loader.close

    def _spy_flush():
        if daemon._shutdown_requested:
            teardown_trace.append(("funnel_flush", daemon._ml_retrain_task is not None))
        return orig_flush()

    async def _spy_scanner_close():
        teardown_trace.append(("scanner_close", daemon._ml_retrain_task is not None))
        return await orig_scanner_close()

    async def _spy_loader_close():
        teardown_trace.append(("loader_close", daemon._ml_retrain_task is not None))
        return await orig_loader_close()

    monkeypatch.setattr(daemon.engine, "funnel_flush", _spy_flush)
    monkeypatch.setattr(daemon.scanner, "close", _spy_scanner_close)
    monkeypatch.setattr(daemon.loader, "close", _spy_loader_close)

    async def _fast_refresh(*args, **kwargs):
        return {"BTCUSDT": 200}

    def _slow_blocking_retrain(db_path: Optional[str] = None):
        try:
            retrain_started.set()
            release_worker.wait(timeout=10.0)
            return {"lgbm": {"status": "RETAINED"}}
        finally:
            worker_exited.set()

    monkeypatch.setattr(daemon, "_refresh_training_majors_1h", _fast_refresh)
    monkeypatch.setattr(daemon, "_run_daily_ml_retrain_models", _slow_blocking_retrain)

    async def _scenario():
        loop_task = asyncio.create_task(daemon.run_loop(max_cycles=0))
        try:
            deadline = time.monotonic() + 5.0
            while not retrain_started.is_set():
                assert time.monotonic() < deadline, "Worker thread did not start retrain in time"
                await asyncio.sleep(0.01)

            retrain_task = daemon._ml_retrain_task
            assert retrain_task is not None and not retrain_task.done()

            t0 = time.monotonic()
            daemon.request_shutdown()
            await asyncio.wait_for(loop_task, timeout=3.5)
            elapsed = time.monotonic() - t0

            # Even while worker thread inside to_thread is still blocked on a 10s Event,
            # run_loop teardown completes cleanly in < 2.5s without hanging.
            assert not worker_exited.is_set()
            assert elapsed < 2.5, f"Expected bounded teardown while worker blocked, took {elapsed:.2f}s"
            assert daemon._ml_retrain_task is None
            assert daemon.is_running is False
        finally:
            release_worker.set()
            assert worker_exited.wait(timeout=3.0), "Background worker thread leaked"
            if not loop_task.done():
                loop_task.cancel()
                await asyncio.gather(loop_task, return_exceptions=True)

    asyncio.run(_scenario())
    # funnel_flush & scanner_close execute before _ml_retrain_task cleanup clears _ml_retrain_task;
    # loader_close executes strictly after.
    assert teardown_trace == [
        ("funnel_flush", True),
        ("scanner_close", True),
        ("loader_close", False),
    ]


# ---------------------------------------------------------------------------
# P1.2: No double walk-forward in train_full_model & run_retraining_cycle
# ---------------------------------------------------------------------------

def test_p1_2_train_full_model_reuses_precomputed_metrics_and_preserves_backcompat(tmp_path, monkeypatch):
    X, y, timestamps = _make_synthetic_xy(240)
    trainer = ModelTrainer(
        model_type="rf",
        models_dir=str(tmp_path),
        calibration_method="none",
        n_jobs=1,
    )

    wf_calls = {"count": 0}
    orig_wf = trainer.train_walk_forward

    def _spy_wf(*args, **kwargs):
        wf_calls["count"] += 1
        return orig_wf(*args, **kwargs)

    monkeypatch.setattr(trainer, "train_walk_forward", _spy_wf)

    # 1. With non-empty precomputed_eval_metrics -> train_walk_forward MUST NOT be called
    precomputed = {
        "emitted_signals_accuracy": 0.7777,
        "global_accuracy": 0.6543,
        "f1_macro": 0.6111,
        "samples_evaluated": 120,
        "probe_tag": "s6-p1-2-precomputed",
    }
    payload_pre = trainer.train_full_model(
        X,
        y,
        save_name="rf_precomputed.joblib",
        timestamps=timestamps,
        precomputed_eval_metrics=precomputed,
    )
    assert wf_calls["count"] == 0

    # Mutate caller dict afterwards to verify a defensive copy was stored
    precomputed["probe_tag"] = "mutated-by-caller"

    loaded_pre = ModelTrainer.load_model(str(tmp_path / "rf_precomputed.joblib"))
    assert loaded_pre["metrics"]["probe_tag"] == "s6-p1-2-precomputed"
    assert loaded_pre["metrics"]["emitted_signals_accuracy"] == pytest.approx(0.7777)
    assert payload_pre["metrics"]["probe_tag"] == "s6-p1-2-precomputed"

    # 2. Backwards compatibility: omitted / None precomputed_eval_metrics calls train_walk_forward once
    payload_def = trainer.train_full_model(
        X,
        y,
        save_name="rf_default.joblib",
        timestamps=timestamps,
        precomputed_eval_metrics=None,
    )
    assert wf_calls["count"] == 1
    loaded_def = ModelTrainer.load_model(str(tmp_path / "rf_default.joblib"))
    _assert_metrics_equal(loaded_def["metrics"], payload_def["metrics"])
    assert "global_accuracy" in loaded_def["metrics"]


def test_p1_2_evolution_manager_calls_walk_forward_strictly_once_on_force_promote(tmp_path, monkeypatch):
    db_path = str(tmp_path / "market_cache.db")
    model_dir = str(tmp_path / "models")
    os.makedirs(model_dir, exist_ok=True)
    _create_candles_db(db_path)

    # 580 hourly bars -> after warmup drop (210) leaves 370 bars >= 100 samples for walk-forward
    start_ts = 1_700_000_000_000
    _insert_synthetic_1h_for_ml(db_path, "SOLUSDT", n_bars=580, start_ts=start_ts)

    wf_calls: List[Dict[str, Any]] = []
    full_calls: List[Optional[Dict[str, Any]]] = []
    orig_wf = ModelTrainer.train_walk_forward
    orig_full = ModelTrainer.train_full_model

    def _spy_wf(self, *args, **kwargs):
        res = orig_wf(self, *args, **kwargs)
        wf_calls.append(dict(res))
        return res

    def _spy_full(self, *args, **kwargs):
        pre = kwargs.get("precomputed_eval_metrics")
        full_calls.append(dict(pre) if isinstance(pre, dict) else pre)
        return orig_full(self, *args, **kwargs)

    monkeypatch.setattr(ModelTrainer, "train_walk_forward", _spy_wf)
    monkeypatch.setattr(ModelTrainer, "train_full_model", _spy_full)

    mgr = lt.ModelEvolutionManager(db_path=db_path, model_dir=model_dir)
    rep = mgr.run_retraining_cycle(
        symbol="SOLUSDT",
        timeframe="1h",
        model_type="rf",
        force_promote=True,
        calibration_method="none",
    )

    assert rep["status"] == "PROMOTED"
    assert len(wf_calls) == 1, f"Expected train_walk_forward exactly once, got {len(wf_calls)}"
    assert len(full_calls) == 1
    assert full_calls[0] is not None
    _assert_metrics_equal(full_calls[0], wf_calls[0])

    saved_path = os.path.join(model_dir, "rf_model_v1.joblib")
    assert os.path.exists(saved_path)
    loaded = ModelTrainer.load_model(saved_path)
    from model_trainer import _slim_eval_metrics
    _assert_metrics_equal(loaded["metrics"], _slim_eval_metrics(wf_calls[0]))


# ---------------------------------------------------------------------------
# P1.3: Default max_candles >= 100000 for 8-major 1h history
# ---------------------------------------------------------------------------

def test_p1_3_default_max_candles_supports_8m_1h_history():
    assert lt.DEFAULT_ML_1H_MAX_CANDLES >= 100_000
    sig_mgr = inspect.signature(lt.ModelEvolutionManager.run_retraining_cycle)
    assert sig_mgr.parameters["max_candles"].default == lt.DEFAULT_ML_1H_MAX_CANDLES

    sig_tracker = inspect.signature(lt.LearningTracker.retrain_daily_models)
    assert sig_tracker.parameters["max_candles"].default == lt.DEFAULT_ML_1H_MAX_CANDLES

    sig_mod = inspect.signature(lt.retrain_daily_models)
    assert sig_mod.parameters["max_candles"].default == lt.DEFAULT_ML_1H_MAX_CANDLES


# ---------------------------------------------------------------------------
# P2.1: LGBM CUDA probe clean (no [LightGBM] [Fatal]) & cached with per-call n_jobs
# ---------------------------------------------------------------------------

def test_p2_1_resolve_compute_device_skips_cuda_when_build_unsupported_and_caches_with_n_jobs(monkeypatch, capsys):
    monkeypatch.setattr(mt, "HAS_LIGHTGBM", True)
    monkeypatch.setattr(mt, "_COMPUTE_DEVICE_CACHE", {})
    monkeypatch.setattr(mt, "_lgbm_build_supports_cuda", lambda: False)

    seen_devices: List[str] = []
    fit_calls = {"count": 0}

    class _FakeLGBMClassifier:
        def __init__(self, device: str = "cpu", **kwargs):
            self.device = device
            seen_devices.append(device)

        def fit(self, X, y):
            fit_calls["count"] += 1
            if self.device in ("cuda", "gpu"):
                raise RuntimeError(f"device={self.device} unavailable in test")
            return self

    monkeypatch.setattr(mt.lgb, "LGBMClassifier", _FakeLGBMClassifier)

    # Clear any prior captured output before probing
    capsys.readouterr()

    dev_auto, info_auto = mt.resolve_compute_device(requested_device="auto", n_jobs=6)
    assert dev_auto in ("cpu", "cuda", "gpu")
    assert dev_auto == "cpu"
    assert info_auto["n_jobs"] == 6
    assert "cuda" not in seen_devices

    dev_cuda, info_cuda = mt.resolve_compute_device(requested_device="cuda", n_jobs=6)
    assert dev_cuda in ("cpu", "cuda", "gpu")
    assert dev_cuda == "cpu"
    assert info_cuda["n_jobs"] == 6
    assert "cuda" not in seen_devices

    captured = capsys.readouterr()
    assert "[LightGBM] [Fatal]" not in captured.err
    assert "[LightGBM] [Fatal]" not in captured.out

    # Cache hit on repeated requested_device="auto" must NOT re-fit dummy classifier,
    # while still respecting new n_jobs values and returning a fresh dict copy.
    fits_before_cache_hit = fit_calls["count"]
    dev_cached, info_cached = mt.resolve_compute_device(requested_device="auto", n_jobs=12)
    assert fit_calls["count"] == fits_before_cache_hit
    assert dev_cached == dev_auto
    assert info_cached["n_jobs"] == 12
    assert info_cached is not info_auto

    info_cached["n_jobs"] = 999
    _, info_fresh = mt.resolve_compute_device(requested_device="auto", n_jobs=4)
    assert info_fresh["n_jobs"] == 4


def test_p2_1_real_lgbm_build_supports_cuda_and_resolve_device_zero_fatal_output(monkeypatch, capfd):
    """Unmocked check against the installed LightGBM binary using OS-level capfd."""
    if not mt.HAS_LIGHTGBM:
        pytest.skip("LightGBM not installed in environment")

    monkeypatch.setattr(mt, "_LGBM_CUDA_BUILD_SUPPORTED", None)
    monkeypatch.setattr(mt, "_COMPUTE_DEVICE_CACHE", {})

    # Flush any prior OS fd output before real probe
    capfd.readouterr()

    cuda_supported = mt._lgbm_build_supports_cuda()
    assert isinstance(cuda_supported, bool)
    assert cuda_supported is False

    dev, info = mt.resolve_compute_device(requested_device="auto", n_jobs=4)
    assert dev in ("cpu", "cuda", "gpu")
    assert info["n_jobs"] == 4

    captured = capfd.readouterr()
    assert "[LightGBM] [Fatal]" not in captured.err
    assert "[LightGBM] [Fatal]" not in captured.out


# ---------------------------------------------------------------------------
# P2.2: GP climax log deduplication per (symbol, bar_id, direction) & prune >500
# ---------------------------------------------------------------------------

def test_p2_2_gp_climax_log_dedup_per_bar_direction_and_memory_bound(tmp_path, caplog):
    loader = FakeLoader()
    daemon = _make_daemon(tmp_path, "p2_2_climax.db", loader=loader, symbol="SOLUSDT")
    daemon._compute_swing_features = lambda df: df.copy()

    async def _fail_if_reached(*args, **kwargs):
        raise AssertionError("Committee gate must NOT be reached when climax exhaustion blocks entry")

    daemon._committee_gate = _fail_if_reached  # type: ignore[method-assign]

    fr_calls: List[Tuple[str, str, int, str]] = []
    orig_fr = daemon._fr

    def _spy_fr(strategy: str, sym: str, bar_ts: int, reason: str) -> None:
        fr_calls.append((strategy, sym, int(bar_ts), reason))
        orig_fr(strategy, sym, bar_ts, reason)

    daemon._fr = _spy_fr  # type: ignore[method-assign]

    now_ms = int(time.time() * 1000)
    ts_bar1 = ((now_ms // GP_BAR_MS) - 4) * GP_BAR_MS
    ts_bar2 = ts_bar1 + GP_BAR_MS
    ts_bar3 = ts_bar2 + GP_BAR_MS
    bar3_id = ts_bar3 // GP_BAR_MS

    def _climax_log_count() -> int:
        return sum(
            1 for r in caplog.records
            if "GP bloqueado por exaustão de clímax" in r.getMessage()
        )

    def _climax_funnel_db_count() -> int:
        daemon.engine.funnel_flush()
        with sqlite3.connect(daemon.engine.db_path) as con:
            row = con.execute(
                "SELECT COALESCE(SUM(count), 0) FROM signal_funnel "
                "WHERE strategy = 'GOLDEN_POT' AND stage = 'reject:climax_exhaustion'"
            ).fetchone()
        return int(row[0]) if row else 0

    df_bar1_buy = _gp_climax_df(ts_bar1, side="BUY", rsi_val=82.0)
    df_bar1_sell = _gp_climax_df(ts_bar1, side="SELL", rsi_val=18.0)
    df_bar2_buy = _gp_climax_df(ts_bar2, side="BUY", rsi_val=82.0)
    df_bar3_buy = _gp_climax_df(ts_bar3, side="BUY", rsi_val=82.0)

    with caplog.at_level(logging.INFO, logger="ia_trader.paper_simulation"):
        # 1st rejection on (SOLUSDT, bar1, BUY) -> logs once + records rejection
        loader.data_by_sym = {"SOLUSDT": df_bar1_buy}
        asyncio.run(daemon.evaluate_golden_pot_opportunities())
        assert _climax_log_count() == 1
        assert len(fr_calls) == 1 and fr_calls[-1] == ("GOLDEN_POT", "SOLUSDT", ts_bar1, "climax_exhaustion")
        assert _climax_funnel_db_count() == 1

        # Repeated evaluation on SAME (SOLUSDT, bar1, BUY) -> NO duplicate log, still blocks & records rejection
        asyncio.run(daemon.evaluate_golden_pot_opportunities())
        assert _climax_log_count() == 1
        assert len(fr_calls) == 2 and fr_calls[-1] == ("GOLDEN_POT", "SOLUSDT", ts_bar1, "climax_exhaustion")
        assert len(daemon.engine.positions) == 0

        # Direction flip on SAME (SOLUSDT, bar1, SELL) -> logs again once
        loader.data_by_sym = {"SOLUSDT": df_bar1_sell}
        asyncio.run(daemon.evaluate_golden_pot_opportunities())
        assert _climax_log_count() == 2
        assert len(fr_calls) == 3 and fr_calls[-1] == ("GOLDEN_POT", "SOLUSDT", ts_bar1, "climax_exhaustion")

        # Next 5m candle (SOLUSDT, bar2, BUY) -> logs again once
        loader.data_by_sym = {"SOLUSDT": df_bar2_buy}
        asyncio.run(daemon.evaluate_golden_pot_opportunities())
        assert _climax_log_count() == 3
        assert len(fr_calls) == 4 and fr_calls[-1] == ("GOLDEN_POT", "SOLUSDT", ts_bar2, "climax_exhaustion")
        assert _climax_funnel_db_count() == 2

        # Memory bound: seed >500 stale bars (< bar3_id - 12) + 1 recent bar (>= bar3_id - 12)
        daemon._gp_climax_logged_keys = {
            ("STALEUSDT", bar3_id - 20 - idx, "BUY") for idx in range(510)
        }
        recent_key = ("RECENTUSDT", bar3_id - 5, "BUY")
        daemon._gp_climax_logged_keys.add(recent_key)
        assert len(daemon._gp_climax_logged_keys) == 511

        loader.data_by_sym = {"SOLUSDT": df_bar3_buy}
        asyncio.run(daemon.evaluate_golden_pot_opportunities())
        assert _climax_log_count() == 4
        assert len(fr_calls) == 5 and fr_calls[-1] == ("GOLDEN_POT", "SOLUSDT", ts_bar3, "climax_exhaustion")
        assert _climax_funnel_db_count() == 3
        assert len(daemon._gp_climax_logged_keys) == 2
        assert ("SOLUSDT", bar3_id, "BUY") in daemon._gp_climax_logged_keys
        assert recent_key in daemon._gp_climax_logged_keys
        assert len(daemon.engine.positions) == 0


# ---------------------------------------------------------------------------
# P2.3: .gitignore prevents archived joblib rotations from dirtying git status
# ---------------------------------------------------------------------------

def test_p2_3_gitignore_ignores_archived_joblib_models():
    gitignore_path = os.path.join(ROOT, ".gitignore")
    with open(gitignore_path, "r", encoding="utf-8") as fh:
        lines = [line.strip() for line in fh.readlines()]
    active_rules = [line for line in lines if line and not line.startswith("#")]
    assert "models/archive/*.joblib" in active_rules
