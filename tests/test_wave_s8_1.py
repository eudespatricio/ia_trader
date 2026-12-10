"""Independent clean-window behavioral TDD test suite for Wave S8-1 Contracts 1..9."""
from __future__ import annotations

import asyncio, json, logging, os, sqlite3, subprocess, sys, threading, time
from contextlib import closing
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import AsyncMock

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agents.regime_classifier import MarketRegimeClassifier  # noqa: E402
from agents.tape_reading_agent import TapeReadingAgent  # noqa: E402
from agents.technical_agent import TechnicalAgent  # noqa: E402
from data.data_loader import DataLoader  # noqa: E402
from data.db_maintenance import prune_microstructure_history, purge_exchange_candles  # noqa: E402
from data.microstructure_reader import MicrostructureReader  # noqa: E402
import flask_interface as fi  # noqa: E402
from learning_tracker import ModelEvolutionManager  # noqa: E402
from rollback_guard import RollbackGuard  # noqa: E402
from scripts import microstructure_collector as mc  # noqa: E402
from scripts import system_supervisor as ss  # noqa: E402
from signal_generator import TradeSignal  # noqa: E402
from smart_trade import PaperTradingEngine  # noqa: E402

HOUR_MS, MIN15_MS, GP_BAR_MS = 3_600_000, 900_000, 300_000


def _rps():
    from scripts import run_paper_simulation as rps
    return rps


class FakeLoader:
    """Stub loader named FakeLoader so test defaults activate without live DB."""

    def __init__(self, data_by_key: Optional[Dict[Tuple[str, str], pd.DataFrame]] = None):
        self.data_by_key = dict(data_by_key or {})

    async def get_candles(self, symbol: str, timeframe: str, limit: int = 400, exchange: str = "binance") -> pd.DataFrame:
        df = self.data_by_key.get((str(symbol), str(timeframe)))
        return df.copy() if isinstance(df, pd.DataFrame) else pd.DataFrame()


class _OneScanner:
    def __init__(self, symbol: str = "SOLUSDT"):
        self.symbol = symbol

    async def scan_market(self, force_refresh: bool = False) -> Dict[str, Any]:
        return {"top_swings": [{"symbol": self.symbol, "volume_24h_usd": 500e6}], "top_scalps": []}


def _make_daemon(tmp_path, monkeypatch, name: str, *, loader: Any = None, micro_db: Optional[str] = None, **kw: Any):
    rps = _rps()
    monkeypatch.setattr(rps.PaperTradingDaemon, "_scalp_ml15_paths", staticmethod(lambda: []))
    m_db = micro_db or str(tmp_path / f"micro_{name}.db")
    if not os.path.exists(m_db):
        with closing(sqlite3.connect(m_db)) as con:
            con.executescript(mc.SCHEMA); con.commit()
    core = SimpleNamespace(llm_assistant=None, consensus_judge=None, evaluate_multi_strategy=lambda **k: {"directional_signal": {"direction": "HOLD"}})
    eng = PaperTradingEngine(db_path=str(tmp_path / f"paper_{name}.db"), restore=False, core=core)
    return rps.PaperTradingDaemon(
        engine=eng, loader=loader if loader is not None else FakeLoader(),
        golden_pot_agent=_OneScanner(), tape_agent=TapeReadingAgent(db_path=m_db),
        enable_realtime_monitor=False, use_scalp_squeeze_ml15=False,
        enforce_gp_btc_macro=False, require_strict_tape_majors=False, **kw,
    )


def _seed_candles_db(path: str, rows: List[Tuple[str, str, str, int, float, float, float, float, float]]) -> None:
    with closing(sqlite3.connect(path)) as con:
        con.executescript(
            "CREATE TABLE IF NOT EXISTS candles (exchange TEXT, symbol TEXT, timeframe TEXT, timestamp INTEGER, open REAL, high REAL, low REAL, close REAL, volume REAL);"
            "CREATE TABLE IF NOT EXISTS funding_rates (symbol TEXT, exchange TEXT, timestamp INTEGER, funding_rate REAL);"
            "CREATE TABLE IF NOT EXISTS macro_daily_history (series_name TEXT, date_str TEXT, value REAL);"
        )
        con.executemany("INSERT INTO candles VALUES (?,?,?,?,?,?,?,?,?)", rows); con.commit()

def _ohlcv_1h(kind: str, end_ts_ms: int, n: int = 210) -> pd.DataFrame:
    start = end_ts_ms - (n - 1) * HOUR_MS
    closes = [60_000.0 + (40.0 if i % 2 == 0 else -40.0) for i in range(n)] if kind == "sideways" else [50_000.0 + i * 120.0 for i in range(n)]
    spread = 60.0 if kind == "sideways" else 80.0
    return pd.DataFrame({"timestamp": [start + i * HOUR_MS for i in range(n)], "open": closes, "high": [c + spread for c in closes], "low": [c - spread for c in closes], "close": closes, "volume": [1500.0] * n})

def _ohlcv_15m(kind: str, end_ts_ms: int, n: int = 40) -> pd.DataFrame:
    start = end_ts_ms - (n - 1) * MIN15_MS
    if kind == "bull_breakout": closes = [60_000.0] * (n - 12) + [60_000.0 + (k + 1) * 90.0 for k in range(12)]
    elif kind == "bull_mild": closes = [60_000.0] * (n - 14) + [60_000.0 + (k + 1) * 45.0 for k in range(10)] + [60_440.0, 60_420.0, 60_405.0, 60_395.0]
    else: closes = [60_000.0] * n
    return pd.DataFrame({"timestamp": [start + i * MIN15_MS for i in range(n)], "open": closes, "high": [c + 25.0 for c in closes], "low": [c - 25.0 for c in closes], "close": closes, "volume": [1000.0] * n})


def _gp_climax_df(ts_last: int, *, side: str = "BUY", rsi_val: float = 82.0, n: int = 210) -> pd.DataFrame:
    sgn, ts = (1.0 if side == "BUY" else -1.0), ts_last - GP_BAR_MS * np.arange(n)[::-1]
    base = 100.0 - sgn * 3.0
    df = pd.DataFrame({
        "timestamp": ts, "open": np.full(n, base), "high": np.full(n, base + 0.5),
        "low": np.full(n, base - 0.5), "close": np.full(n, base), "volume": np.full(n, 10.0),
        "sma_200": np.full(n, 95.0 if side == "BUY" else 105.0), "rsi_14": np.full(n, 50.0),
        "atr_14": np.full(n, 1.0 / 3.0), "volume_zscore_20": np.zeros(n), "dist_vwap_pct": np.zeros(n),
        "liquidity_sweep_bull": np.zeros(n, dtype=int), "liquidity_sweep_bear": np.zeros(n, dtype=int),
        "at_bullish_poi": np.zeros(n, dtype=int), "at_bearish_poi": np.zeros(n, dtype=int),
    })
    i = df.index[-1]
    df.loc[i, ["open", "close", "atr_14", "volume_zscore_20", "rsi_14"]] = [100.0 - sgn * 2.4, 100.0, 1.0, 3.0, float(rsi_val)]
    df.loc[i, "high"], df.loc[i, "low"] = (100.1, 97.5) if side == "BUY" else (102.5, 99.9)
    return df


# --- Contract 1: scripts/ml_retrain_worker.py CLI ---

@pytest.mark.parametrize("mode", ["1h", "15m", "all"])
def test_c1_ml_retrain_worker_cli_skipped_single_json_and_stderr(tmp_path, mode: str) -> None:
    db_path, model_dir, t0 = str(tmp_path / "small.db"), str(tmp_path / "models"), 1_760_000_000_000
    os.makedirs(model_dir, exist_ok=True)
    rows = [("binance", "BTCUSDT", "1h", t0 + i * HOUR_MS, 100.0, 101.0, 99.0, 100.5, 500.0) for i in range(30)]
    rows += [("binance", "BTCUSDT", "15m", t0 + i * MIN15_MS, 100.0, 101.0, 99.0, 100.5, 250.0) for i in range(30)]
    _seed_candles_db(db_path, rows)

    env = {k: v for k, v in os.environ.items() if k not in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "MALLOC_ARENA_MAX")}
    proc = subprocess.run(
        [sys.executable, os.path.join(ROOT, "scripts", "ml_retrain_worker.py"),
         "--mode", mode, "--db-path", db_path, "--model-dir", model_dir, "--calibration", "platt"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1, f"stdout polluted: {proc.stdout!r}"
    p = json.loads(lines[0])
    assert p["ok"] is True and p["mode"] == mode and p["promoted_1h"] is False and p["promoted_15m"] is False
    if mode in ("1h", "all"):
        assert set(p["reports_1h"]) == {"lgbm", "rf"} and all(r["status"] == "SKIPPED" for r in p["reports_1h"].values())
    else:
        assert p["reports_1h"] == {}
    if mode in ("15m", "all"):
        assert set(p["reports_15m"]) == {"lgbm", "rf"} and all(r["status"] == "SKIPPED" for r in p["reports_15m"].values())
    else:
        assert p["reports_15m"] == {}


def test_c1_ml_retrain_worker_env_caps_and_stdout_isolation(tmp_path) -> None:
    clean_env = {k: v for k, v in os.environ.items() if k not in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "MALLOC_ARENA_MAX")}
    runner = (
        "import json, logging, os, sys; sys.path.insert(0, %r); import scripts.ml_retrain_worker as w; "
        "from learning_tracker import ModelEvolutionManager as M; "
        "M.run_retraining_cycle = lambda self, model_type='lgbm', **k: (print('NOISY_STDOUT'), logging.getLogger('wtest').warning('LOG_TO_STDERR'), {'status': 'PROMOTED' if model_type == 'lgbm' else 'RETAINED', 'model_type': model_type})[2]; "
        "M.run_15m_retraining_cycle = lambda self, model_type='lgbm', **k: {'status': 'RETAINED', 'model_type': model_type}; "
        "rc = w.main(['--mode', 'all', '--db-path', %r, '--model-dir', %r, '--calibration', 'platt']); "
        "sys.stderr.write('ENV:' + json.dumps({'omp': os.environ.get('OMP_NUM_THREADS'), 'arena': os.environ.get('MALLOC_ARENA_MAX')}) + '\\n'); raise SystemExit(rc)"
    ) % (ROOT, str(tmp_path / "x.db"), str(tmp_path / "m"))
    proc = subprocess.run([sys.executable, "-c", runner], cwd=ROOT, env=clean_env, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1 and "NOISY_STDOUT" not in proc.stdout
    data = json.loads(lines[0])
    assert data["ok"] is True and data["promoted_1h"] is True and data["promoted_15m"] is False
    assert "NOISY_STDOUT" in proc.stderr and "LOG_TO_STDERR" in proc.stderr
    caps = json.loads([ln for ln in proc.stderr.splitlines() if ln.startswith("ENV:")][-1][4:])
    assert caps["omp"] in ("1", "2") and caps["arena"] == "2"


# --- Contract 2: PaperTradingDaemon Subprocess ML Retrain ---

def test_c2_daemon_subprocess_ml_retrain_defaults_cache_and_shutdown(tmp_path, monkeypatch) -> None:
    rps = _rps()
    assert _make_daemon(tmp_path, monkeypatch, "fake", loader=FakeLoader()).use_subprocess_ml_retrain is False
    assert _make_daemon(tmp_path, monkeypatch, "ns", loader=SimpleNamespace(get_candles=lambda *a, **k: pd.DataFrame())).use_subprocess_ml_retrain is False
    assert _make_daemon(tmp_path, monkeypatch, "dl", loader=DataLoader(db_path=str(tmp_path / "cache.db"))).use_subprocess_ml_retrain is True
    d_ovr = _make_daemon(tmp_path, monkeypatch, "ovr", loader=FakeLoader(), use_subprocess_ml_retrain=True)
    assert d_ovr.use_subprocess_ml_retrain is True

    monkeypatch.setattr(ModelEvolutionManager, "run_retraining_cycle", lambda *a, **k: (_ for _ in ()).throw(AssertionError("in-process 1h forbidden")))
    monkeypatch.setattr(ModelEvolutionManager, "run_15m_retraining_cycle", lambda *a, **k: (_ for _ in ()).throw(AssertionError("in-process 15m forbidden")))
    inv_1h, inv_15m = [], []
    monkeypatch.setattr(TechnicalAgent, "invalidate_default_model_cache", staticmethod(lambda: inv_1h.append(1)))
    monkeypatch.setattr(d_ovr, "invalidate_scalp_ml15_cache", lambda: inv_15m.append(1))
    real_popen, next_mode = subprocess.Popen, {"payload": None, "sleep": False}

    def _child_popen(cmd, **kw):
        if any("ml_retrain_worker.py" in str(c) for c in cmd):
            if next_mode["sleep"]:
                return real_popen([sys.executable, "-c", "import time; time.sleep(30)"], **kw)
            return real_popen([sys.executable, "-c", "import json, sys; sys.stderr.write('log\\n'); print(json.dumps(%r))" % (next_mode["payload"],)], **kw)
        return real_popen(cmd, **kw)

    monkeypatch.setattr(rps.subprocess, "Popen", _child_popen)
    for mode, key, status, exp_1h, exp_15m in (("1h", "reports_1h", "RETAINED", 0, 0), ("1h", "reports_1h", "PROMOTED", 1, 0), ("15m", "reports_15m", "RETAINED", 1, 0), ("15m", "reports_15m", "PROMOTED", 1, 1)):
        next_mode["payload"] = {"ok": True, "mode": mode, "reports_1h": {}, "reports_15m": {}, key: {"lgbm": {"status": status}, "rf": {"status": "RETAINED"}}, "promoted_1h": (mode == "1h" and status == "PROMOTED"), "promoted_15m": (mode == "15m" and status == "PROMOTED")}
        res = d_ovr._run_daily_ml_retrain_models(db_path=str(tmp_path / "cache.db")) if mode == "1h" else d_ovr._run_daily_ml_retrain_15m(db_path=str(tmp_path / "cache.db"), model_dir=str(tmp_path / "m"))
        assert res["lgbm"]["status"] == status and len(inv_1h) == exp_1h and len(inv_15m) == exp_15m

    next_mode["sleep"] = True
    t = threading.Thread(target=d_ovr._run_daily_ml_retrain_models, kwargs={"db_path": str(tmp_path / "cache.db")}, daemon=True)
    t.start()
    deadline, proc = time.monotonic() + 5.0, None
    while time.monotonic() < deadline:
        proc = getattr(d_ovr, "_ml_retrain_proc", None)
        if proc is not None and proc.poll() is None:
            break
        time.sleep(0.02)
    assert proc is not None and proc.poll() is None
    pid = proc.pid
    d_ovr.request_shutdown()
    t.join(timeout=5.0)
    assert not t.is_alive() and proc.poll() is not None and getattr(d_ovr, "_ml_retrain_proc", None) is None
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


# --- Contract 3: SystemSupervisor Env, Dual WAL Checkpoint & Log Rotation ---

def test_c3_system_supervisor_env_dual_wal_and_copytruncate(tmp_path, monkeypatch) -> None:
    removed = [h for h in ss.logger.handlers if isinstance(h, logging.FileHandler)]
    for h in removed:
        ss.logger.removeHandler(h)
    try:
        sup = ss.SystemSupervisor()
        assert sup.flask_service.log_file == ss.FLASK_LOG_FILE
        for svc in (sup.flask_service, sup.paper_service, sup.collector_service):
            assert svc.env_vars["MALLOC_ARENA_MAX"] == "2" and svc.env_vars["OMP_NUM_THREADS"] == "1"

        main_db, micro_db = tmp_path / "market.db", tmp_path / "micro.db"

        def _seed_wal(p):
            con = sqlite3.connect(str(p))
            con.execute("PRAGMA journal_mode=WAL;"); con.execute("PRAGMA wal_autocheckpoint=0;")
            con.execute("CREATE TABLE IF NOT EXISTS t (x TEXT);")
            con.executemany("INSERT INTO t VALUES (?)", [("z" * 128,)] * 500); con.commit()
            return con

        c1, c2 = _seed_wal(main_db), _seed_wal(micro_db)
        monkeypatch.setattr(ss, "DB_PATH", str(main_db)); monkeypatch.setattr(ss, "MICRO_DB_PATH", str(micro_db))
        res = sup.maybe_checkpoint_wal(interval_seconds=0.0, threshold_bytes=100, micro_threshold_bytes=100)
        c1.close(); c2.close()
        assert res is not None and res["ok"] is True and res["mode"] == "TRUNCATE" and res["wal_after"] == 0
        assert res["microstructure"]["ok"] is True and res["microstructure"]["mode"] == "TRUNCATE" and res["microstructure"]["wal_after"] == 0

        for suf in ("", "-wal", "-shm"):
            if os.path.exists(str(micro_db) + suf):
                os.remove(str(micro_db) + suf)
        c1 = _seed_wal(main_db); sup._last_wal_checkpoint = 0.0
        res2 = sup.maybe_checkpoint_wal(interval_seconds=0.0, threshold_bytes=100)
        c1.close()
        assert res2 is not None and res2["ok"] is True and not micro_db.exists()

        big, small, missing = tmp_path / "big.log", tmp_path / "small.log", tmp_path / "missing.log"
        big.write_text("A" * 80); small.write_text("tiny"); ino_big = os.stat(big).st_ino
        sup.services = [ss.ServiceManager("big", ["true"], log_file=str(big)), ss.ServiceManager("small", ["true"], log_file=str(small)), ss.ServiceManager("missing", ["true"], log_file=str(missing))]
        sup._last_log_rotation = 0.0
        sup.maybe_rotate_logs(interval_seconds=0.0, max_bytes=50, keep_backups=2)
        assert os.stat(big).st_ino == ino_big and big.stat().st_size == 0
        assert (tmp_path / "big.log.1").read_text() == "A" * 80 and small.read_text() == "tiny" and not missing.exists()

        for tag, exp2 in (("B", "A"), ("C", "B")):
            big.write_text(tag * 80); sup._last_log_rotation = 0.0
            sup.maybe_rotate_logs(interval_seconds=0.0, max_bytes=50, keep_backups=2)
            assert big.stat().st_size == 0 and (tmp_path / "big.log.1").read_text() == tag * 80 and (tmp_path / "big.log.2").read_text() == exp2 * 80
        assert not (tmp_path / "big.log.3").exists()
    finally:
        for h in removed:
            ss.logger.addHandler(h)


# --- Contract 4: Flask /api/live-tick Access Filter ---

def test_c4_flask_live_tick_filter_and_idempotency() -> None:
    flt, rec = fi._LiveTickAccessFilter(), lambda msg: logging.LogRecord("werkzeug", logging.INFO, "", 0, msg, (), None)
    assert flt.filter(rec('127.0.0.1 - - [10/Dec/2026] "GET /api/live-tick HTTP/1.1" 200 -')) is False
    assert flt.filter(rec('127.0.0.1 - - [10/Dec/2026] "GET /api/live-tick?sym=BTCUSDT HTTP/1.1" 200 -')) is False
    for line in ('"GET /api/live-tick HTTP/1.1" 500 -', '"GET /api/live-tick HTTP/1.1" 404 -', '"GET /api/status HTTP/1.1" 200 -', '"GET /api/regime HTTP/1.1" 200 -'):
        assert flt.filter(rec(f"127.0.0.1 - - [10/Dec/2026] {line}")) is True
    wlog = logging.getLogger("werkzeug"); saved = list(wlog.filters)
    try:
        wlog.filters = [f for f in saved if not isinstance(f, fi._LiveTickAccessFilter)]
        fi.configure_werkzeug_access_filter(); fi.configure_werkzeug_access_filter()
        assert sum(1 for f in wlog.filters if isinstance(f, fi._LiveTickAccessFilter)) == 1
    finally:
        wlog.filters = saved


# --- Contract 5: db_maintenance Purge & Prune ---

def test_c5_db_maintenance_purge_and_prune(tmp_path) -> None:
    with pytest.raises(ValueError):
        purge_exchange_candles(str(tmp_path / "c.db"), exchange="   ")
    c_db = str(tmp_path / "candles.db")
    _seed_candles_db(c_db, [("bitget", "BTCUSDT", "1h", 1000, 1, 1, 1, 1, 1), ("bitget", "ETHUSDT", "1h", 2000, 1, 1, 1, 1, 1), ("bitget", "SOLUSDT", "1h", 3000, 1, 1, 1, 1, 1), ("binance", "BTCUSDT", "1h", 1000, 1, 1, 1, 1, 1), ("binance", "ETHUSDT", "1h", 2000, 1, 1, 1, 1, 1)])
    dry_c = purge_exchange_candles(c_db, exchange="bitget", dry_run=True)
    assert dry_c["matched_rows"] == 3 and dry_c["deleted_rows"] == 0
    real_c = purge_exchange_candles(c_db, exchange="bitget", dry_run=False)
    assert real_c["matched_rows"] == 3 and real_c["deleted_rows"] == 3
    with closing(sqlite3.connect(c_db)) as con:
        assert dict(con.execute("SELECT exchange, COUNT(*) FROM candles GROUP BY exchange").fetchall()) == {"binance": 2}

    with pytest.raises(ValueError):
        prune_microstructure_history(str(tmp_path / "m.db"), retention_days=6)
    m_db, now_ms = str(tmp_path / "micro_prune.db"), 1_765_000_000_000
    cutoff = now_ms - 30 * 86_400_000
    with closing(sqlite3.connect(m_db)) as con:
        con.executescript(mc.SCHEMA)
        for ts in (cutoff - 1_000, cutoff, cutoff + 60_000):
            con.execute("INSERT INTO book_features VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (ts, "BTCUSDT", 100.0, *(1.0,) * 16))
            con.execute("INSERT INTO tick_agg VALUES (?,?,?,?,?,?,?,?,0)", (ts, "BTCUSDT", 1.0, 1.0, 100.0, 100.0, 5, 100.0))
            con.execute("INSERT INTO derivs VALUES (?,?,?,?,?,?,?,?)", (ts, "BTCUSDT", 0.0, 1.0, 100.0, 100.0, 100.0, 1.0))
            con.execute("INSERT INTO liquidations VALUES (?,?,?,?,?,?)", (ts, "BTCUSDT", "BUY", 100.0, 1.0, 100.0))
            con.execute("INSERT INTO binance_series VALUES (?,?,?,?,?,?)", (ts, "BTCUSDT", "taker", 1.0, 10.0, 5.0))
        con.commit()
    dry_m = prune_microstructure_history(m_db, retention_days=30, dry_run=True, now_ms=now_ms)
    assert dry_m["total_rows"] == 5 and all(v == 1 for v in dry_m["tables"].values())
    real_m = prune_microstructure_history(m_db, retention_days=30, dry_run=False, now_ms=now_ms)
    assert real_m["total_rows"] == 5
    with closing(sqlite3.connect(m_db)) as con:
        for tbl, col in (("book_features", "ts_ms"), ("tick_agg", "minute_ms"), ("derivs", "ts_ms"), ("liquidations", "ts_ms"), ("binance_series", "ts_ms")):
            assert con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0] == 2
            assert con.execute(f"SELECT COUNT(*) FROM {tbl} WHERE {col} < ?", (cutoff,)).fetchone()[0] == 0


# --- Contract 6: MicrostructureReader CVD Window Collector Flush Race ---

def test_c6_microstructure_cvd_window_collector_flush_race(tmp_path) -> None:
    m_db = str(tmp_path / "micro_race.db")
    t_1827 = int(datetime(2026, 12, 8, 18, 27, tzinfo=timezone.utc).timestamp() * 1000)
    t_1925, t_1926, t_1927 = t_1827 + 58 * 60_000, t_1827 + 59 * 60_000, t_1827 + 60 * 60_000
    with closing(sqlite3.connect(m_db)) as con:
        con.executescript(mc.SCHEMA)
        con.execute("INSERT INTO tick_agg VALUES (?,?,?,?,?,?,?,?,0)", (t_1827, "BTCUSDT", 10.0, 5.0, 2_000_000.0, 790_000.0, 50, 90000.0))
        per_min_sell = 100_000.0 + 3_810_000.0 / 58.0
        for k in range(1, 59):
            con.execute("INSERT INTO tick_agg VALUES (?,?,?,?,?,?,?,?,0)", (t_1827 + k * 60_000, "BTCUSDT", 1.0, 1.0, 100_000.0, per_min_sell, 10, 90000.0))
        con.execute("INSERT INTO tick_agg VALUES (?,?,?,?,?,?,?,?,0)", (t_1927, "BTCUSDT", 1.0, 9.0, 1.0, 999_000_000.0, 10, 90000.0))
        con.commit()

    reader = MicrostructureReader(m_db)
    r1 = reader.get_cvd_window("BTCUSDT", t_1927 + 1_000, window_ms=3_600_000, max_stale_s=120.0)
    assert r1["fresh"] is True and r1["latest_minute_ms"] == t_1925 and r1["n_minutes"] == 59 and r1["age_s"] == pytest.approx(61.0)
    assert r1["cvd_usd"] == pytest.approx(-2_600_000.0, abs=1e-3)

    with closing(sqlite3.connect(m_db)) as con:
        con.execute("INSERT INTO tick_agg VALUES (?,?,?,?,?,?,?,?,0)", (t_1926, "BTCUSDT", 10.0, 5.0, 3_890_000.0, 1_000_000.0, 50, 90000.0))
        con.commit()
    r2 = reader.get_cvd_window("BTCUSDT", t_1927 + 7_000, window_ms=3_600_000, max_stale_s=120.0)
    assert r2["fresh"] is True and r2["latest_minute_ms"] == t_1926 and r2["age_s"] == pytest.approx(7.0)
    assert r2["n_minutes"] == 59 and r2["cvd_usd"] == pytest.approx(-920_000.0, abs=1e-3)

    stale = reader.get_cvd_window("BTCUSDT", t_1927 + 200_000, window_ms=3_600_000, max_stale_s=120.0)
    assert stale["fresh"] is False and stale["reason"] == "cvd_stale"


# --- Contract 7: Regime Hysteresis Wall-Clock & Open-Position Retry Latch ---

def test_c7_regime_classifier_clears_fast_regime_when_df15m_none() -> None:
    t0 = 1_760_000_000_000
    h1_side = _ohlcv_1h("sideways", t0)
    clf = MarketRegimeClassifier(db_path=None, fast_regime_min_hold_ms=900_000)
    assert clf.classify_from_df(h1_side, df_15m=_ohlcv_15m("bull_breakout", t0), btc_cvd_60m_usd=18e6, now_ts_ms=t0).regime == "BULL_TREND"
    assert clf._fast_regime_active == "BULL_TREND"
    res = clf.classify_from_df(h1_side, df_15m=None, now_ts_ms=t0 + 1_800_001)
    assert clf._fast_regime_active is None and res.regime == "SIDEWAYS_RANGE"

    clf2 = MarketRegimeClassifier(db_path=None, fast_regime_min_hold_ms=2_400_000)
    assert clf2.classify_from_df(h1_side, df_15m=_ohlcv_15m("bull_breakout", t0), btc_cvd_60m_usd=18e6, now_ts_ms=t0).regime == "BULL_TREND"
    clf2.classify_from_df(h1_side, df_15m=None, now_ts_ms=t0 + 1_900_000)
    assert clf2._fast_regime_active == "BULL_TREND"
    clf2.classify_from_df(h1_side, df_15m=None, now_ts_ms=t0 + 2_400_001)
    assert clf2._fast_regime_active is None


def test_c7_daemon_update_btc_regime_now_ts_ms_and_open_pos_retry_latch(tmp_path, monkeypatch) -> None:
    rps = _rps()
    bar1h = ((1_760_000_000_000 // HOUR_MS) - 1) * HOUR_MS
    bar15 = ((1_760_000_000_000 // MIN15_MS) - 1) * MIN15_MS
    m_db, t0 = str(tmp_path / "micro_reg.db"), bar15 + MIN15_MS + 300_000
    with closing(sqlite3.connect(m_db)) as con:
        con.executescript(mc.SCHEMA)
        m_floor = (t0 // 60_000) * 60_000
        for k in range(1, 10):
            con.execute("INSERT INTO tick_agg VALUES (?,?,?,?,?,?,?,?,0)", (m_floor - k * 60_000, "BTCUSDT", 10.0, 2.0, 2_500_000.0, 500_000.0, 50, 60000.0))
        con.commit()

    h1_side = _ohlcv_1h("sideways", bar1h, n=260)
    d = _make_daemon(tmp_path, monkeypatch, "reg", loader=FakeLoader({("BTCUSDT", "1h"): h1_side}), micro_db=m_db)
    passed_ts, orig_clf = [], d._btc_regime_classifier.classify_from_df
    monkeypatch.setattr(d._btc_regime_classifier, "classify_from_df", lambda *a, **kw: (passed_ts.append(kw.get("now_ts_ms")), orig_clf(*a, **kw))[1])

    d._update_btc_regime(t0, df_1h=h1_side, df_15m=_ohlcv_15m("bull_breakout", bar15))
    assert passed_ts[-1] == int(t0) and d._last_btc_regime == "BULL_TREND"
    d._update_btc_regime(t0 + 300_000, df_1h=h1_side, df_15m=_ohlcv_15m("bull_mild", bar15))
    assert passed_ts[-1] == int(t0 + 300_000) and d._last_btc_regime == "BULL_TREND"
    d._update_btc_regime(t0 + 960_000, df_1h=h1_side, df_15m=_ohlcv_15m("flat", bar15))
    assert passed_ts[-1] == int(t0 + 960_000) and d._last_btc_regime == "SIDEWAYS_RANGE"

    clock_ms = bar1h + HOUR_MS + 10_000
    bar_id = clock_ms // HOUR_MS
    monkeypatch.setattr(rps.time, "time", lambda: clock_ms / 1000.0)
    d.core_symbols = ["BTCUSDT"]
    sig = TradeSignal(signal_id="btc1", timestamp=bar1h, symbol="BTCUSDT", direction="BUY", entry_price=60_000.0, stop_loss=59_000.0, take_profit=62_000.0, atr=500.0, confidence=0.9, consensus_score=0.8, position_size=100.0, risk_dollars=5.0, rationale="open")
    assert d.engine.execute_directional_signal(sig, 60_000.0, bar1h, leverage=1.0, maker_entry=False) is not None

    calls = 0

    def _flaky_upd(ts, **kw):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("transient btc fetch failure")

    d._update_btc_regime = _flaky_upd  # type: ignore[method-assign]
    asyncio.run(d.evaluate_swing_opportunities())
    assert calls == 1 and getattr(d, "_btc_regime_open_pos_bar_id", None) is None
    asyncio.run(d.evaluate_swing_opportunities())
    assert calls == 2 and getattr(d, "_btc_regime_open_pos_bar_id", None) == bar_id
    asyncio.run(d.evaluate_swing_opportunities())
    assert calls == 2


# --- Contract 8: RollbackGuard Cooldown Expiry ---

def test_c8_rollback_guard_cooldown_expiry_resets_logs_and_persists(tmp_path, caplog) -> None:
    db_path = str(tmp_path / "rg.db")
    guard = RollbackGuard(db_path=db_path, max_consecutive_losses=3, cooldown_seconds=60)
    st = guard.evaluate_telemetry({"current_drawdown_pct": 1.0, "current_streak_type": "LOSS", "current_streak_count": 3})
    assert st.state == "COOLDOWN" and st.is_trading_allowed is False and st.cooldown_until > 0

    guard.status.cooldown_until = int(time.time() * 1000) - 1_000
    with caplog.at_level(logging.INFO):
        allowed, reason = guard.can_open_new_position("BTCUSDT", "SCALP")
    assert allowed is True and reason
    assert guard.status.cooldown_until == 0 and guard.status.state == "CLEAR" and guard.status.is_trading_allowed is True
    assert any(r.levelno == logging.INFO and "cooldown" in r.getMessage().lower() for r in caplog.records)
    with closing(sqlite3.connect(db_path)) as con:
        rows = con.execute("SELECT event_type, state FROM circuit_breaker_events ORDER BY id ASC").fetchall()
    assert ("COOLDOWN_EXPIRED", "CLEAR") in rows
    reloaded = RollbackGuard(db_path=db_path)
    assert reloaded.status.state == "CLEAR" and reloaded.status.cooldown_until == 0 and reloaded.status.is_trading_allowed is True


# --- Contract 9: GOLDEN_POT Climax Exhaustion Counterfactual Dedup ---

def test_c9_golden_pot_climax_exhaustion_counterfactual_dedup(tmp_path, monkeypatch) -> None:
    rps = _rps()
    ts_bar1 = ((1_760_000_000_000 // GP_BAR_MS) - 4) * GP_BAR_MS
    ts_bar2 = ts_bar1 + GP_BAR_MS
    clock_ms = ts_bar1 + GP_BAR_MS + 20_000
    monkeypatch.setattr(rps.time, "time", lambda: clock_ms / 1000.0)

    loader = FakeLoader({("SOLUSDT", "5m"): _gp_climax_df(ts_bar1, side="BUY", rsi_val=82.0)})
    d = _make_daemon(tmp_path, monkeypatch, "gp_cf", loader=loader)
    d._compute_swing_features = lambda df: df.copy()  # type: ignore[method-assign]
    d._committee_gate = AsyncMock(side_effect=AssertionError("must not run after climax_exhaustion"))  # type: ignore[method-assign]

    asyncio.run(d.evaluate_golden_pot_opportunities())
    asyncio.run(d.evaluate_golden_pot_opportunities())
    loader.data_by_key[("SOLUSDT", "5m")] = _gp_climax_df(ts_bar1, side="SELL", rsi_val=18.0)
    asyncio.run(d.evaluate_golden_pot_opportunities())
    clock_ms = ts_bar2 + GP_BAR_MS + 20_000
    loader.data_by_key[("SOLUSDT", "5m")] = _gp_climax_df(ts_bar2, side="BUY", rsi_val=82.0)
    asyncio.run(d.evaluate_golden_pot_opportunities())

    with closing(sqlite3.connect(d.engine.db_path)) as con:
        con.row_factory = sqlite3.Row
        rows = [dict(r) for r in con.execute("SELECT strategy, symbol, side, reject_stage, sub_rule FROM counterfactual_ledger ORDER BY ts_ms, side").fetchall()]
    assert len(rows) == 3
    assert all(r["strategy"] == "GOLDEN_POT" and r["symbol"] == "SOLUSDT" for r in rows)
    assert all(r["reject_stage"] == "climax_exhaustion" and r["sub_rule"] == "climax_exhaustion" for r in rows)
    assert sorted(r["side"] for r in rows) == ["BUY", "BUY", "SELL"]
