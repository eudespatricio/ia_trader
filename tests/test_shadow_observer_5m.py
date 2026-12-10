"""Independent behavioral and static contract tests for scripts/shadow_observer_5m.py."""
from __future__ import annotations

import ast
import contextlib
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "shadow_observer_5m.py"

MARKET_SCHEMA_SQL = """
CREATE TABLE candles (exchange TEXT NOT NULL DEFAULT 'bitget', symbol TEXT NOT NULL, timeframe TEXT NOT NULL, timestamp INTEGER NOT NULL, open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL, volume REAL NOT NULL, quote_volume REAL NOT NULL, PRIMARY KEY (exchange, symbol, timeframe, timestamp));
CREATE TABLE market_regime (timestamp INTEGER PRIMARY KEY, regime TEXT NOT NULL, bias TEXT NOT NULL, confidence REAL NOT NULL, recommended_strategies TEXT NOT NULL, rationale TEXT NOT NULL, btc_price REAL, sma_50 REAL, sma_200 REAL, atr_ratio REAL, rsi_14 REAL);
CREATE TABLE paper_portfolio (timestamp INTEGER PRIMARY KEY, equity REAL NOT NULL, balance REAL NOT NULL, margin_used REAL NOT NULL, unrealized_pnl REAL NOT NULL, realized_pnl_cum REAL NOT NULL, total_fees_paid REAL NOT NULL, open_positions_count INTEGER NOT NULL);
CREATE TABLE paper_positions (position_id TEXT PRIMARY KEY, symbol TEXT NOT NULL, side TEXT NOT NULL, entry_price REAL NOT NULL, current_price REAL NOT NULL, quantity REAL NOT NULL, notional REAL NOT NULL, stop_loss REAL, take_profit REAL, unrealized_pnl REAL, realized_pnl REAL, funding_collected REAL, fees_paid REAL, entry_timestamp INTEGER, strategy_type TEXT, status TEXT NOT NULL, trailing_active INTEGER DEFAULT 0);
CREATE TABLE paper_trades (trade_id TEXT PRIMARY KEY, position_id TEXT NOT NULL, symbol TEXT NOT NULL, action TEXT NOT NULL, price REAL NOT NULL, quantity REAL NOT NULL, fee REAL NOT NULL, pnl REAL NOT NULL, timestamp INTEGER NOT NULL, rationale TEXT);
CREATE TABLE circuit_breaker_state (id INTEGER PRIMARY KEY CHECK (id = 1), state TEXT NOT NULL, is_trading_allowed INTEGER NOT NULL, reason TEXT NOT NULL, cooldown_until INTEGER NOT NULL, is_rollback_active INTEGER NOT NULL, updated_at INTEGER NOT NULL, day_start_equity REAL DEFAULT 0.0, day_str TEXT DEFAULT '', daily_drawdown_pct REAL DEFAULT 0.0, loss_streak_baseline INTEGER NOT NULL DEFAULT 0);
CREATE TABLE signal_funnel (hour_ms INTEGER NOT NULL, strategy TEXT NOT NULL, stage TEXT NOT NULL, count INTEGER NOT NULL, PRIMARY KEY (hour_ms, strategy, stage));
CREATE TABLE flow_gate_log (id INTEGER PRIMARY KEY AUTOINCREMENT, ts_ms INTEGER, symbol TEXT, strategy_type TEXT, direction TEXT, decision TEXT, tape_vote TEXT, tape_status TEXT, tape_reason TEXT);
CREATE TABLE counterfactual_ledger (cf_id TEXT PRIMARY KEY, ts_ms INTEGER NOT NULL, strategy TEXT NOT NULL, symbol TEXT NOT NULL, side TEXT NOT NULL, regime TEXT, ref_price REAL NOT NULL, sl_hyp REAL, tp_hyp REAL, reject_stage TEXT NOT NULL, sub_rule TEXT, agent_votes_json TEXT, status TEXT NOT NULL DEFAULT 'PENDING', r_15m REAL, r_1h REAL);
CREATE TABLE golden_pots (id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT NOT NULL, setup_type TEXT NOT NULL, direction TEXT NOT NULL, score REAL NOT NULL, last_price REAL NOT NULL, dist_vwap_pct REAL NOT NULL, volume_24h_usd REAL NOT NULL, price_change_pct_24h REAL NOT NULL, range_position_pct REAL NOT NULL, amplitude_pct REAL NOT NULL, suggested_timeframe TEXT NOT NULL, rationale TEXT NOT NULL, timestamp INTEGER NOT NULL);
CREATE TABLE trade_causal_attribution (trade_id TEXT PRIMARY KEY, source TEXT NOT NULL, timestamp INTEGER NOT NULL, symbol TEXT NOT NULL, strategy TEXT NOT NULL, side TEXT NOT NULL);
CREATE TABLE swing_4h_meta_telemetry (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp INTEGER NOT NULL, symbol TEXT NOT NULL, side TEXT NOT NULL, position_id TEXT, mode TEXT NOT NULL, meta_prob REAL, meta_size_mult REAL NOT NULL, vol_target_mult REAL NOT NULL, atr_risk_parity_mult REAL NOT NULL, rs_14d_mult REAL NOT NULL, combined_shadow_mult REAL NOT NULL, applied_mult REAL NOT NULL);
CREATE TABLE agent_regime_weights (regime TEXT NOT NULL, agent_name TEXT NOT NULL, weight REAL NOT NULL, accuracy REAL NOT NULL, total_samples INTEGER NOT NULL, updated_at INTEGER NOT NULL, PRIMARY KEY (regime, agent_name));
CREATE TABLE agent_regime_calibration (regime TEXT NOT NULL, agent_name TEXT NOT NULL, ece REAL DEFAULT 0.0, brier_score REAL DEFAULT 0.0, updated_at INTEGER NOT NULL, PRIMARY KEY (regime, agent_name));
CREATE TABLE agent_learning_memory (decision_id TEXT PRIMARY KEY, timestamp INTEGER NOT NULL, symbol TEXT NOT NULL, regime TEXT NOT NULL, consensus_direction TEXT NOT NULL, consensus_confidence REAL NOT NULL, agent_signals_json TEXT NOT NULL, outcome TEXT DEFAULT 'PENDING', realized_pnl REAL DEFAULT 0.0, position_id TEXT);
"""

MICRO_SCHEMA_SQL = """
CREATE TABLE active_symbols (symbol TEXT PRIMARY KEY, updated_at INTEGER);
CREATE TABLE book_features (ts_ms INTEGER, symbol TEXT, mid REAL, spread_bps REAL, microprice_dev_bps REAL, PRIMARY KEY (ts_ms, symbol));
CREATE TABLE derivs (ts_ms INTEGER, symbol TEXT, funding_rate REAL, open_interest REAL, mark_price REAL, index_price REAL, last_price REAL, quote_volume_24h REAL, PRIMARY KEY (ts_ms, symbol));
CREATE TABLE tick_agg (minute_ms INTEGER, symbol TEXT, buy_qty REAL, sell_qty REAL, buy_notional REAL, sell_notional REAL, n_trades INTEGER, vwap REAL, saturated INTEGER, PRIMARY KEY (minute_ms, symbol));
CREATE TABLE liquidations (ts_ms INTEGER, symbol TEXT, side TEXT, price REAL, qty REAL, notional_usd REAL, PRIMARY KEY (ts_ms, symbol, side, price));
CREATE TABLE binance_series (ts_ms INTEGER, symbol TEXT, kind TEXT, v1 REAL, v2 REAL, v3 REAL, PRIMARY KEY (ts_ms, symbol, kind));
"""


def load_observer():
    """Load scripts/shadow_observer_5m.py directly without relying on package init."""
    if not SCRIPT_PATH.exists():
        pytest.fail(f"Missing implementation file: {SCRIPT_PATH}")
    spec = importlib.util.spec_from_file_location("shadow_observer_5m", str(SCRIPT_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["shadow_observer_5m"] = mod
    spec.loader.exec_module(mod)
    return mod


def create_market_db(path: Path, now_ms: int, empty_optional: bool = False) -> None:
    """Create a synthetic market_cache.db matching production schema."""
    with contextlib.closing(sqlite3.connect(str(path))) as conn:
        conn.executescript(MARKET_SCHEMA_SQL)
        conn.execute("INSERT INTO paper_portfolio VALUES (?,?,?,?,?,?,?,?)", (now_ms - 5_000, 10833.46, 10833.46, 0.0, 0.0, 833.46, 12.5, 0 if empty_optional else 1))
        conn.execute("INSERT INTO circuit_breaker_state VALUES (1,'NORMAL',1,'ok',0,0,?,?,?,?,0)", (now_ms - 5_000, 10800.0, "2026-12-09", 0.0))
        if not empty_optional:
            for tf, age_ms in [("5m", 60_000), ("15m", 180_000), ("1h", 600_000), ("4h", 1_800_000)]:
                conn.execute("INSERT INTO candles VALUES ('bitget','BTCUSDT',?,?,50000,50600,49900,50500,10,500000)", (tf, now_ms - age_ms))
            conn.execute("INSERT INTO market_regime VALUES (?,?,?,?,?,?,50500,48000,49000,1.1,72.0)", (now_ms - 1_200_000, "BULL_TREND", "BULLISH", 0.75, '["DIRECTIONAL"]', "uptrend"))
            conn.execute("INSERT INTO paper_positions VALUES ('pos-0','BTCUSDT','BUY',49000,50500,0.02,1010,48000,52000,30.0,0.0,0.0,1.0,?,'DAY_TRADE','OPEN',0)", (now_ms - 3_600_000,))
            conn.execute("INSERT INTO paper_trades VALUES ('tr-0','pos-0','BTCUSDT','OPEN_BUY',49000,0.02,1.0,0.0,?,'init')", (now_ms - 3_600_000,))
            conn.execute("INSERT INTO golden_pots (symbol,setup_type,direction,score,last_price,dist_vwap_pct,volume_24h_usd,price_change_pct_24h,range_position_pct,amplitude_pct,suggested_timeframe,rationale,timestamp) VALUES ('ETHUSDT','BREAKOUT','BUY',0.8,3100,0.5,1e8,3.2,0.8,2.1,'5m','ok',?)", (now_ms - 30_000,))
            conn.execute("INSERT INTO signal_funnel VALUES (?,'DAY_TRADE','candidate',10)", (now_ms - 3_600_000,))
            conn.execute("INSERT INTO flow_gate_log (ts_ms,symbol,strategy_type,direction,decision,tape_vote,tape_status,tape_reason) VALUES (?,'BTCUSDT','DAY_TRADE','BUY','PASSED','BUY','OK','ok')", (now_ms - 120_000,))
            conn.execute("INSERT INTO agent_regime_weights VALUES ('BULL_TREND','TechnicalAgent',1.0,0.65,20,?)", (now_ms - 60_000,))
            conn.execute("INSERT INTO agent_regime_calibration VALUES ('BULL_TREND','TechnicalAgent',0.05,0.18,?)", (now_ms - 60_000,))
        conn.commit()


def create_micro_db(path: Path, now_ms: int, empty_optional: bool = False) -> None:
    """Create a synthetic microstructure.db matching production schema."""
    with contextlib.closing(sqlite3.connect(str(path))) as conn:
        conn.executescript(MICRO_SCHEMA_SQL)
        if not empty_optional:
            conn.execute("INSERT INTO active_symbols VALUES ('BTCUSDT', ?)", (now_ms - 2_000,))
            conn.execute("INSERT INTO book_features VALUES (?,'BTCUSDT',50500.0,1.2,0.5)", (now_ms - 1_000,))
            conn.execute("INSERT INTO derivs VALUES (?,'BTCUSDT',0.0001,1e9,50501,50499,50500,2e9)", (now_ms - 2_000,))
            conn.execute("INSERT INTO tick_agg VALUES (?,'BTCUSDT',5.0,3.0,250000,150000,40,50500,0)", (now_ms - 2_000,))
            conn.execute("INSERT INTO liquidations VALUES (?,'BTCUSDT','SELL',50400,0.5,25200)", (now_ms - 5_000,))
        conn.commit()


def write_supervisor_state(path: Path, pids: dict[str, int], status: str = "HEALTHY") -> None:
    """Write synthetic supervisor_state.json matching production keys."""
    services = [{"name": n, "status": status, "pid": pids[k]} for n, k in (("flask_dashboard", "flask"), ("paper_trading_daemon", "paper"), ("microstructure_collector", "coll"))]
    path.write_text(json.dumps({"supervisor_online": True, "overall_status": status, "services": services}), encoding="utf-8")


@contextlib.contextmanager
def mock_http_server(regime_payload: dict[str, Any] | None = None, status_payload: dict[str, Any] | None = None, regime_code: int = 200, status_code: int = 200):
    """Run a lightweight local HTTP server mimicking Flask /api/regime and /api/status."""
    reg = regime_payload if regime_payload is not None else {"regime": "BULL_TREND", "bias": "BULLISH", "confidence": 0.72}
    st = status_payload if status_payload is not None else {"agent_mode": "LIVE_EVALUATION_PAPER_TRADING"}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            code, body = (regime_code, reg) if self.path.startswith("/api/regime") else (status_code, st) if self.path.startswith("/api/status") else (404, {"error": "not found"})
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


def make_cfg(tmp_path: Path, flask_url: str) -> dict[str, str]:
    """Build standard cfg dict pointing to synthetic test artifacts in tmp_path."""
    return {"market_db": str(tmp_path / "market_cache.db"), "micro_db": str(tmp_path / "microstructure.db"), "log_path": str(tmp_path / "paper_daemon.log"), "supervisor_state": str(tmp_path / "supervisor_state.json"), "flask_url": flask_url, "until_str": "22:02"}


def seed_env(tmp_path: Path, now_dt: datetime, empty_optional: bool = False) -> tuple[dict[str, str], int]:
    """Populate synthetic DBs, supervisor_state, and clean log in tmp_path."""
    now_ms = int(now_dt.timestamp() * 1000)
    create_market_db(tmp_path / "market_cache.db", now_ms, empty_optional=empty_optional)
    create_micro_db(tmp_path / "microstructure.db", now_ms, empty_optional=empty_optional)
    pid = os.getpid()
    write_supervisor_state(tmp_path / "supervisor_state.json", {"flask": pid, "paper": pid, "coll": pid})
    (tmp_path / "paper_daemon.log").write_bytes(b"[2026-12-09 12:00:00,100] [INFO] boot ok\n")
    return make_cfg(tmp_path, "http://127.0.0.1:0"), now_ms


def test_static_quality_constraints() -> None:
    """Verify <=500 lines, no silent except:pass, read-only SQLite, and no heavy ML imports."""
    src = SCRIPT_PATH.read_text(encoding="utf-8")
    assert len(src.splitlines()) <= 500, f"Line count {len(src.splitlines())} exceeds 500"
    assert "mode=ro" in src and "query_only" in src, "Missing strict read-only SQLite URI/PRAGMA"
    tree, forbidden = ast.parse(src, filename=str(SCRIPT_PATH)), {"pandas", "numpy", "joblib"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden, f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden, f"Forbidden import: {node.module}"
        elif isinstance(node, ast.ExceptHandler):
            is_pass = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
            is_dots = len(node.body) == 1 and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and node.body[0].value.value is Ellipsis
            assert not (is_pass or is_dots), f"Silent except:pass at line {node.lineno}"


def test_compute_next_5m_slot() -> None:
    """Verify 5m slot alignment before :00:20, exact :00:20 (+5m), and hour/day rollover."""
    obs = load_observer()
    dt = lambda y, m, d, h, mi, s, us=0: datetime(y, m, d, h, mi, s, us, tzinfo=timezone.utc)

    assert obs.compute_next_5m_slot(dt(2026, 12, 9, 12, 0, 5, 500_000)) == dt(2026, 12, 9, 12, 0, 20)
    assert obs.compute_next_5m_slot(dt(2026, 12, 9, 12, 0, 20)) == dt(2026, 12, 9, 12, 5, 20)
    assert obs.compute_next_5m_slot(dt(2026, 12, 9, 12, 0, 20, 1)) == dt(2026, 12, 9, 12, 5, 20)
    assert obs.compute_next_5m_slot(dt(2026, 12, 9, 12, 59, 50)) == dt(2026, 12, 9, 13, 0, 20)
    assert obs.compute_next_5m_slot(dt(2026, 12, 9, 23, 59, 50)) == dt(2026, 12, 10, 0, 0, 20)
    assert obs.compute_next_5m_slot(dt(2026, 12, 9, 12, 10, 15), offset_sec=10) == dt(2026, 12, 9, 12, 15, 10)


def test_atomic_write_text(tmp_path: Path) -> None:
    """Verify atomic_write_text writes UTF-8 content without leaving temporary files."""
    obs = load_observer()
    target = tmp_path / "out" / "digest.md"
    target.parent.mkdir(parents=True)
    obs.atomic_write_text(target, "first\n")
    obs.atomic_write_text(target, "updated çãõ\n")
    assert target.read_text(encoding="utf-8") == "updated çãõ\n"
    assert [p.name for p in target.parent.iterdir()] == ["digest.md"]


def test_strict_readonly_db_invariant(tmp_path: Path) -> None:
    """Assert SQLite DB files are untouched (st_mtime_ns & st_size) and work under 0o444/0o555 perms."""
    obs = load_observer()
    now_dt = datetime(2026, 12, 9, 15, 0, 20, tzinfo=timezone.utc)
    ro_dir = tmp_path / "ro_dbs"
    ro_dir.mkdir()
    now_ms = int(now_dt.timestamp() * 1000)
    mc_path, mi_path = ro_dir / "market_cache.db", ro_dir / "microstructure.db"
    create_market_db(mc_path, now_ms)
    create_micro_db(mi_path, now_ms)

    pid = os.getpid()
    write_supervisor_state(tmp_path / "supervisor_state.json", {"flask": pid, "paper": pid, "coll": pid})
    (tmp_path / "paper_daemon.log").write_bytes(b"[INFO] ok\n")

    mc_before = (mc_path.stat().st_mtime_ns, mc_path.stat().st_size)
    mi_before = (mi_path.stat().st_mtime_ns, mi_path.stat().st_size)
    os.chmod(mc_path, 0o444); os.chmod(mi_path, 0o444); os.chmod(ro_dir, 0o555)
    try:
        with mock_http_server() as url:
            cfg = make_cfg(tmp_path, url)
            cfg["market_db"], cfg["micro_db"] = str(mc_path), str(mi_path)
            snap, _ = obs.collect_snapshot(cfg, {}, 0, now_utc=now_dt)
    finally:
        os.chmod(ro_dir, 0o755); os.chmod(mc_path, 0o644); os.chmod(mi_path, 0o644)

    assert (mc_path.stat().st_mtime_ns, mc_path.stat().st_size) == mc_before
    assert (mi_path.stat().st_mtime_ns, mi_path.stat().st_size) == mi_before
    assert "DB_LOCK_ERR" not in snap["flags"]["p0"]
    assert snap["mc"]["portfolio"]["equity"] == pytest.approx(10833.46)


def test_collect_snapshot_contract_and_baseline(tmp_path: Path) -> None:
    """Verify exact snapshot schema, HTTP payloads, DB metrics, and pure state transition."""
    obs = load_observer()
    now_dt = datetime(2026, 12, 9, 15, 0, 20, tzinfo=timezone.utc)
    cfg, _ = seed_env(tmp_path, now_dt)

    with mock_http_server() as url:
        cfg["flask_url"] = url
        snap, state = obs.collect_snapshot(cfg, {}, 0, now_utc=now_dt)

    expected = {"cycle", "ts_ms", "ts_brt", "obs_pid", "procs", "http", "mc", "micro", "sync", "agents", "shadow_eval", "logs", "flags"}
    assert expected.issubset(snap.keys())
    assert snap["cycle"] == 0 and snap["ts_brt"].endswith("-03:00")
    assert set(snap["procs"].keys()) >= {"sup", "paper", "coll", "flask"}
    assert snap["http"]["regime"]["code"] == 200 and snap["http"]["regime"]["regime"] == "BULL_TREND"
    assert snap["http"]["status"]["code"] == 200 and snap["http"]["status"]["mode"] == "LIVE_EVALUATION_PAPER_TRADING"
    assert snap["mc"]["cb"]["state"] == "NORMAL" and len(snap["mc"]["open_positions"]) == 1
    assert isinstance(state, dict) and len(state) > 0


def test_binary_log_incremental_nul_and_truncation(tmp_path: Path) -> None:
    """Test NUL bytes, error/lock/arbiter fallback counting, and truncation offset reset."""
    obs = load_observer()
    t0 = datetime(2026, 12, 9, 15, 0, 20, tzinfo=timezone.utc)
    cfg, _ = seed_env(tmp_path, t0)
    log_path = Path(cfg["log_path"])

    with mock_http_server() as url:
        cfg["flask_url"] = url
        _, state = obs.collect_snapshot(cfg, {}, 0, now_utc=t0)

        chunk1 = (
            b"[2026-12-09 12:01:00,429] [INFO] heartbeat normal ok\n\x00\x00\x00"
            b"[2026-12-09 12:01:05,100] [ERROR] [paper] sqlite3.OperationalError: database is locked\n"
            b"[2026-12-09 12:01:10,100] [CRITICAL] [paper] critical failure test\n"
            b"[2026-12-09 12:01:12,100] [INFO] \xc3\x81rbitro LLM auditou disc\xc3\xb3rdia: base=SELL -> final=HOLD\n"
            b"[2026-12-09 12:01:15,100] [WARNING] Timeout de 15.0s no \xc3\xa1rbitro LLM. Ativando fallback determin\xc3\xadstico.\n"
            b"[2026-12-09 12:01:16,100] [WARNING] \xc3\x81rbitro LLM retornou fallback (HTTP 429 RESOURCE_EXHAUSTED)\n"
            b"[2026-12-09 12:01:20,100] [INFO] [SHADOW FLOW_EARLY_CUT] [BTCUSDT] inversion\n"
        )
        with log_path.open("ab") as f:
            f.write(chunk1)

        snap1, state = obs.collect_snapshot(cfg, state, 1, now_utc=datetime(2026, 12, 9, 15, 5, 20, tzinfo=timezone.utc))
        logs1 = snap1["logs"]
        assert logs1["nul_bytes_prev"] == 3 and logs1["nul_bytes_sess"] >= 3
        assert logs1["err_prev"] >= 1 and logs1["crit_prev"] >= 1 and logs1["lock_prev"] >= 1
        assert logs1["arbiter_calls_sess"] >= 1 and logs1["arbiter_fallback_sess"] >= 1
        assert logs1["arbiter_timeout_sess"] >= 1 and logs1["arbiter_402_429_sess"] >= 1
        assert logs1["shadow_early_cut_sess"] >= 1
        assert "DB_LOCK_ERR" in snap1["flags"]["p0"]
        assert "LOG_NUL_BYTES_GROWING" in snap1["flags"]["p1"]

        # Truncate file shorter than prev offset -> offset must reset to 0
        log_path.write_bytes(b"\x00\x00[2026-12-09 12:06:00,000] [ERROR] post-rotation error\n")
        snap2, _ = obs.collect_snapshot(cfg, state, 2, now_utc=datetime(2026, 12, 9, 15, 10, 20, tzinfo=timezone.utc))
        assert snap2["logs"]["nul_bytes_prev"] == 2
        assert snap2["logs"]["err_prev"] >= 1 and snap2["logs"]["err_sess"] >= 2
        assert snap2["logs"]["lock_prev"] == 0


def test_shadow_eval_mtm_math_and_zero_div_guard(tmp_path: Path) -> None:
    """Verify counterfactual MTM math (BUY/SELL winners & losers) and ref==sl guard."""
    obs = load_observer()
    t0 = datetime(2026, 12, 9, 15, 0, 20, tzinfo=timezone.utc)
    cfg, now_ms = seed_env(tmp_path, t0)

    with mock_http_server() as url:
        cfg["flask_url"] = url
        _, state = obs.collect_snapshot(cfg, {}, 0, now_utc=t0)

        t1_ms = now_ms + 60_000
        with contextlib.closing(sqlite3.connect(cfg["market_db"])) as conn:
            for sym, close_p in [("BTCUSDT", 110.0), ("ETHUSDT", 95.0), ("SOLUSDT", 185.0), ("XRPUSDT", 205.0)]:
                conn.execute("INSERT OR REPLACE INTO candles VALUES ('bitget',?,'5m',?,100,210,90,?,1,1)", (sym, t1_ms, close_p))
            for row in [
                ("cf1", t1_ms, "DIRECTIONAL", "BTCUSDT", "BUY", "BULL_TREND", 100.0, 95.0, 115.0, "low_confidence"),
                ("cf2", t1_ms, "DIRECTIONAL", "ETHUSDT", "BUY", "BULL_TREND", 100.0, 95.0, 115.0, "low_confidence"),
                ("cf3", t1_ms, "SCALP", "SOLUSDT", "SELL", "BULL_TREND", 200.0, 210.0, 180.0, "gate_blocked"),
                ("cf4", t1_ms, "GOLDEN_POT", "XRPUSDT", "SELL", "BULL_TREND", 200.0, 210.0, 180.0, "gp_timing_guard"),
            ]:
                conn.execute("INSERT INTO counterfactual_ledger (cf_id,ts_ms,strategy,symbol,side,regime,ref_price,sl_hyp,tp_hyp,reject_stage) VALUES (?,?,?,?,?,?,?,?,?,?)", row)
            conn.commit()

        snap1, state = obs.collect_snapshot(cfg, state, 1, now_utc=datetime(2026, 12, 9, 15, 5, 20, tzinfo=timezone.utc))
        se = snap1["shadow_eval"]
        assert se["cf_mtm_count"] == 4 and se["missed_winner_count"] == 2 and se["saved_count"] == 2
        assert se["avg_hyp_r"] == pytest.approx(0.5, abs=1e-4)  # (+2.0 - 1.0 + 1.5 - 0.5) / 4
        assert isinstance(se["strategy_drought"], dict)

        with contextlib.closing(sqlite3.connect(cfg["market_db"])) as conn:
            conn.execute("INSERT INTO counterfactual_ledger (cf_id,ts_ms,strategy,symbol,side,regime,ref_price,sl_hyp,tp_hyp,reject_stage) VALUES ('cf_zero',?,'DIRECTIONAL','BTCUSDT','BUY','BULL_TREND',100.0,100.0,110.0,'veto')", (t1_ms + 10_000,))
            conn.execute("INSERT INTO counterfactual_ledger (cf_id,ts_ms,strategy,symbol,side,regime,ref_price,sl_hyp,tp_hyp,reject_stage) VALUES ('cf_none',?,'DIRECTIONAL','BTCUSDT','SELL','BULL_TREND',100.0,NULL,90.0,'veto')", (t1_ms + 11_000,))
            conn.commit()
        snap2, _ = obs.collect_snapshot(cfg, state, 2, now_utc=datetime(2026, 12, 9, 15, 10, 20, tzinfo=timezone.utc))
        assert snap2["shadow_eval"]["cf_mtm_count"] >= 4


def test_p0_flags_all_triggered(tmp_path: Path) -> None:
    """Trigger and verify PROC_DOWN, HTTP_ERR, CB_BLOCKED, DB_LOCK_ERR, and CF_UNKNOWN_REGIME."""
    obs = load_observer()
    t0 = datetime(2026, 12, 9, 15, 0, 20, tzinfo=timezone.utc)
    cfg, now_ms = seed_env(tmp_path, t0)

    with mock_http_server() as url:
        cfg["flask_url"] = url
        _, state = obs.collect_snapshot(cfg, {}, 0, now_utc=t0)

    pid = os.getpid()
    write_supervisor_state(tmp_path / "supervisor_state.json", {"flask": pid, "paper": 999999, "coll": pid})
    with contextlib.closing(sqlite3.connect(cfg["market_db"])) as conn:
        conn.execute("UPDATE circuit_breaker_state SET state='COOLDOWN', is_trading_allowed=0, reason='dd_limit' WHERE id=1")
        conn.execute("INSERT INTO counterfactual_ledger (cf_id,ts_ms,strategy,symbol,side,regime,ref_price,sl_hyp,tp_hyp,reject_stage) VALUES ('cf_unk',?,'DIRECTIONAL','BTCUSDT','BUY','UNKNOWN',100.0,95.0,110.0,'veto')", (now_ms + 30_000,))
        conn.commit()
    with Path(cfg["log_path"]).open("ab") as f:
        f.write(b"[ERROR] database is locked\n")

    with mock_http_server(regime_code=500, status_code=503) as bad_url:
        cfg["flask_url"] = bad_url
        snap, _ = obs.collect_snapshot(cfg, state, 1, now_utc=datetime(2026, 12, 9, 15, 5, 20, tzinfo=timezone.utc))

    p0 = snap["flags"]["p0"]
    assert any(f.startswith("PROC_DOWN:") for f in p0), p0
    assert any(f.startswith("HTTP_ERR:") for f in p0), p0
    assert any(f.startswith("CB_BLOCKED:") for f in p0), p0
    assert "DB_LOCK_ERR" in p0 and "CF_UNKNOWN_REGIME" in p0


def test_p1_flags_all_triggered(tmp_path: Path) -> None:
    """Trigger CANDLE_STALE, SELL_BIAS_100PCT_IN_BULL, BOOK_LAG_HIGH, GP_SCAN_STALE, HYSTERESIS_VIOLATION, ARBITER_FALLBACK_SPIKE, LOG_NUL_BYTES_GROWING."""
    obs = load_observer()
    t0 = datetime(2026, 12, 9, 15, 0, 20, tzinfo=timezone.utc)
    cfg, now_ms = seed_env(tmp_path, t0)

    with mock_http_server() as url:
        cfg["flask_url"] = url
        _, state = obs.collect_snapshot(cfg, {}, 0, now_utc=t0)
        t1 = datetime(2026, 12, 9, 15, 5, 20, tzinfo=timezone.utc)
        t1_ms = int(t1.timestamp() * 1000)

        with contextlib.closing(sqlite3.connect(cfg["market_db"])) as conn:
            conn.execute("UPDATE candles SET timestamp = ?", (t1_ms - 86_400_000,))
            conn.execute("UPDATE golden_pots SET timestamp = ?", (t1_ms - 900_000,))
            conn.execute("INSERT INTO market_regime VALUES (?,'SIDEWAYS_RANGE','NEUTRAL',0.6,'[]','flip1',50500,48000,49000,1.0,60.0)", (now_ms + 30_000,))
            conn.execute("INSERT INTO market_regime VALUES (?,'BULL_TREND','BULLISH',0.75,'[]','flip2',50600,48000,49000,1.0,70.0)", (now_ms + 240_000,))
            for i in range(4):
                ts_i = now_ms + 60_000 + i * 1_000
                conn.execute("INSERT INTO flow_gate_log (ts_ms,symbol,strategy_type,direction,decision) VALUES (?,'BTCUSDT','DAY_TRADE','SELL','BLOCKED')", (ts_i,))
                conn.execute("INSERT INTO counterfactual_ledger (cf_id,ts_ms,strategy,symbol,side,regime,ref_price,sl_hyp,tp_hyp,reject_stage) VALUES (?,?,'DIRECTIONAL','BTCUSDT','SELL','BULL_TREND',50500,51500,48500,'committee_disagree')", (f"cf_sell_{i}", ts_i))
                conn.execute("INSERT INTO agent_learning_memory (decision_id,timestamp,symbol,regime,consensus_direction,consensus_confidence,agent_signals_json) VALUES (?,?,'BTCUSDT','BULL_TREND','SELL',0.7,'{}')", (f"alm_{i}", ts_i))
            conn.commit()

        with contextlib.closing(sqlite3.connect(cfg["micro_db"])) as conn:
            conn.execute("UPDATE book_features SET ts_ms = ?", (t1_ms - 120_000,))
            conn.commit()

        with Path(cfg["log_path"]).open("ab") as f:
            f.write(b"\x00\x00\x00")
            for i in range(8):
                f.write(f"[WARNING] Timeout no árbitro LLM #{i}. Ativando fallback determinístico.\n".encode("utf-8"))

        snap, _ = obs.collect_snapshot(cfg, state, 1, now_utc=t1)

    p1 = snap["flags"]["p1"]
    assert any(f.startswith("CANDLE_STALE:") for f in p1), p1
    for expected_flag in ("SELL_BIAS_100PCT_IN_BULL", "BOOK_LAG_HIGH", "GP_SCAN_STALE", "HYSTERESIS_VIOLATION", "ARBITER_FALLBACK_SPIKE", "LOG_NUL_BYTES_GROWING"):
        assert expected_flag in p1, p1
    assert len(snap["sync"]["hysteresis_violations"]) >= 1


def test_rss_leak_flag_p1(tmp_path: Path) -> None:
    """Verify RSS_LEAK P1 flag triggers when a tracked process grows by >= 200 MB."""
    obs = load_observer()
    t0 = datetime(2026, 12, 9, 15, 0, 20, tzinfo=timezone.utc)
    cfg, _ = seed_env(tmp_path, t0)

    child = subprocess.Popen([sys.executable, "-c", "import sys; print('READY', flush=True); sys.stdin.readline(); buf = bytearray(215*1024*1024); buf[:] = b'x'*(215*1024*1024); print('ALLOCATED', flush=True); sys.stdin.readline()"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout is not None and child.stdin is not None and child.stdout.readline().strip() == "READY"
        pid = os.getpid()
        write_supervisor_state(tmp_path / "supervisor_state.json", {"flask": pid, "paper": child.pid, "coll": pid})
        with mock_http_server() as url:
            cfg["flask_url"] = url
            snap0, state = obs.collect_snapshot(cfg, {}, 0, now_utc=t0)
            assert snap0["procs"]["paper"]["rss_delta_sess_mb"] == pytest.approx(0.0, abs=0.5)
            child.stdin.write("go\n"); child.stdin.flush()
            assert child.stdout.readline().strip() == "ALLOCATED"
            snap1, _ = obs.collect_snapshot(cfg, state, 1, now_utc=datetime(2026, 12, 9, 15, 5, 20, tzinfo=timezone.utc))
    finally:
        child.kill(); child.wait(timeout=5)

    assert snap1["procs"]["paper"]["rss_delta_sess_mb"] >= 200.0
    assert any(f.startswith("RSS_LEAK:") for f in snap1["flags"]["p1"]), snap1["flags"]["p1"]


def test_graceful_degradation_http_down_and_empty_tables(tmp_path: Path) -> None:
    """Verify no crash when HTTP server is unreachable, optional tables are empty, and log is missing."""
    obs = load_observer()
    t0 = datetime(2026, 12, 9, 15, 0, 20, tzinfo=timezone.utc)
    cfg, _ = seed_env(tmp_path, t0, empty_optional=True)
    Path(cfg["log_path"]).unlink()

    with mock_http_server() as dead_url:
        pass
    cfg["flask_url"] = dead_url
    snap, _ = obs.collect_snapshot(cfg, {}, 0, now_utc=t0)

    assert snap["http"]["regime"]["code"] != 200
    assert any(f.startswith("HTTP_ERR:") for f in snap["flags"]["p0"])
    assert snap["shadow_eval"]["cf_mtm_count"] == 0 and snap["shadow_eval"]["avg_hyp_r"] is None
    assert snap["mc"]["open_positions"] == []


def test_render_hourly_digest_completeness(tmp_path: Path) -> None:
    """Verify render_hourly_digest produces structured Markdown with metrics, flags, and cycle table."""
    obs = load_observer()
    t0 = datetime(2026, 12, 9, 15, 0, 20, tzinfo=timezone.utc)
    cfg, _ = seed_env(tmp_path, t0)

    with mock_http_server() as url:
        cfg["flask_url"] = url
        s0, state = obs.collect_snapshot(cfg, {}, 0, now_utc=t0)
        s1, state = obs.collect_snapshot(cfg, state, 1, now_utc=datetime(2026, 12, 9, 15, 5, 20, tzinfo=timezone.utc))
        s2, _ = obs.collect_snapshot(cfg, state, 2, now_utc=datetime(2026, 12, 9, 15, 10, 20, tzinfo=timezone.utc))

    md = obs.render_hourly_digest("12:00 BRT", [s0, s1, s2], s0, s2)
    assert isinstance(md, str) and len(md) > 200
    assert "12:00 BRT" in md and ("10833" in md or "10,833" in md) and "BULL_TREND" in md
    for cycle_str in ("0", "1", "2"):
        assert cycle_str in md


def test_build_final_summary_verdicts(tmp_path: Path) -> None:
    """Verify build_final_summary aggregation and GO/WARN/NO_GO verdict logic."""
    obs = load_observer()
    t0 = datetime(2026, 12, 9, 15, 0, 20, tzinfo=timezone.utc)
    cfg, _ = seed_env(tmp_path, t0)

    with mock_http_server() as url:
        cfg["flask_url"] = url
        s0, state = obs.collect_snapshot(cfg, {}, 0, now_utc=t0)
        s1, _ = obs.collect_snapshot(cfg, state, 1, now_utc=datetime(2026, 12, 9, 15, 5, 20, tzinfo=timezone.utc))

    s0_clean, s1_clean = json.loads(json.dumps(s0)), json.loads(json.dumps(s1))
    s0_clean["flags"], s1_clean["flags"] = {"p0": [], "p1": []}, {"p0": [], "p1": []}
    s1_clean["mc"]["portfolio"]["equity"] = 10900.0
    go_sum = obs.build_final_summary([s0_clean, s1_clean])
    for key in ("cycles_count", "eq_min", "eq_max", "eq_delta", "trades_sess", "funnel_sess", "cf_mtm_summary", "max_lags", "max_rss_delta", "all_p0_flags", "all_p1_flags", "verdict"):
        assert key in go_sum
    assert go_sum["cycles_count"] == 2 and go_sum["verdict"] == "GO"
    assert go_sum["eq_min"] == pytest.approx(10833.46) and go_sum["eq_max"] == pytest.approx(10900.0) and go_sum["eq_delta"] == pytest.approx(10900.0 - 10833.46)
    s1_warn = json.loads(json.dumps(s1_clean)); s1_warn["flags"] = {"p0": [], "p1": ["BOOK_LAG_HIGH"]}
    warn_sum = obs.build_final_summary([s0_clean, s1_warn])
    assert warn_sum["verdict"] == "WARN" and "BOOK_LAG_HIGH" in warn_sum["all_p1_flags"]
    s1_nogo = json.loads(json.dumps(s1_warn)); s1_nogo["flags"] = {"p0": ["CB_BLOCKED:COOLDOWN"], "p1": ["BOOK_LAG_HIGH"]}
    nogo_sum = obs.build_final_summary([s0_clean, s1_nogo])
    assert nogo_sum["verdict"] == "NO_GO" and "CB_BLOCKED:COOLDOWN" in nogo_sum["all_p0_flags"]
    assert obs.build_final_summary([])["cycles_count"] == 0


def test_cli_once_end_to_end(tmp_path: Path) -> None:
    """Verify CLI flags, --once execution, JSONL snapshot output, and latest hourly Markdown."""
    help_res = subprocess.run([sys.executable, str(SCRIPT_PATH), "--help"], capture_output=True, text=True, check=False, timeout=15)
    assert help_res.returncode == 0, help_res.stderr
    for flag in ("--out-dir", "--interval-sec", "--until", "--market-db", "--micro-db", "--log-path", "--supervisor-state", "--flask-url", "--once", "--align-5m", "--no-align-5m"):
        assert flag in help_res.stdout, f"Missing CLI flag {flag}"

    cfg, _ = seed_env(tmp_path, datetime.now(timezone.utc))
    out_dir = tmp_path / "cli_out"
    with mock_http_server() as url:
        cmd = [sys.executable, str(SCRIPT_PATH), "--once", "--no-align-5m", "--out-dir", str(out_dir), "--interval-sec", "300", "--until", "22:02", "--market-db", cfg["market_db"], "--micro-db", cfg["micro_db"], "--log-path", cfg["log_path"], "--supervisor-state", cfg["supervisor_state"], "--flask-url", url]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=20)
    assert res.returncode == 0, f"CLI failed: stdout={res.stdout}\nstderr={res.stderr}"

    jsonl_path, md_path = out_dir / "shadow_5m_snapshots.jsonl", out_dir / "shadow_hourly_latest.md"
    assert jsonl_path.exists() and md_path.exists() and len(md_path.read_text(encoding="utf-8").strip()) > 0
    lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1 and json.loads(lines[0])["cycle"] == 0
