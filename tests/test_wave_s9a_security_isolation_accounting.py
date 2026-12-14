"""Independent Wave S9-A verification suite (SEC-01, TST-01, OBS-01, ACC-01, OPS-01, RO DDL)."""
from __future__ import annotations

import builtins, contextlib, glob, hashlib, io, json, logging, math, os, signal, sqlite3, subprocess, sys
from pathlib import Path
from typing import Any
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

REAL_ENV_PATH = (REPO_ROOT / ".env").resolve()
REAL_DB_PATH = (REPO_ROOT / "datasets" / "market_cache.db").resolve()


def _env_fingerprint(path: Path) -> tuple[bool, str | None, int | None]:
    if not path.exists():
        return (False, None, None)
    return (True, hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)


def _protected_route_specs() -> list[tuple[str, str, dict[str, Any] | None]]:
    return [
        ("POST", "/api/telemetry/circuit-breaker/reset", {"note": "s9a_probe"}),
        ("POST", "/api/telemetry/emergency-stop", {"reason": "s9a_probe"}),
        ("POST", "/api/voice/command", {"command": "parada de emergencia"}),
        ("POST", "/api/simulation/settings", {"operation_mode": "DEMO", "paper_lot_usd": 250.0}),
        ("GET", "/api/refresh-symbol/BTCUSDT/15m", None),
        ("POST", "/api/refresh-symbol/BTCUSDT/15m", None),
    ]


# 1. SEC-01: Flask mutating route protection & Supervisor tunnel deduplication


def test_sec01_proxy_headers_contract() -> None:
    import flask_interface

    expected = ("X-Forwarded-For", "X-Real-IP", "Forwarded", "CF-Connecting-IP", "True-Client-IP", "CF-Ray")
    assert tuple(flask_interface._PROXY_HEADERS) == expected


def test_sec01_protected_routes_block_proxy_and_non_loopback_without_side_effects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import data.data_loader as dl_mod
    import flask_interface
    import rollback_guard as rg_mod
    import voice_commands as vc_mod

    db_path = tmp_path / "sec01_deny.db"
    monkeypatch.setattr(flask_interface, "DB_PATH", str(db_path))
    monkeypatch.setenv("IA_TRADER_ADMIN_PASSWORD", "s9a_admin_test_pw")
    monkeypatch.setitem(flask_interface.app.config, "JWT_SECRET_KEY", "s9a_jwt_test_secret_key_32_bytes_ok!")

    init_guard = rg_mod.RollbackGuard(db_path=str(db_path))
    init_guard.set_day_baseline(10000.0)
    init_state = init_guard.status.state
    with contextlib.closing(sqlite3.connect(str(db_path), timeout=5.0)) as con:
        before_events = con.execute("SELECT COUNT(*) FROM circuit_breaker_events").fetchone()[0]

    calls = {"dl_init": 0, "dl_candles": 0, "cb_reset": 0, "cb_stop": 0, "voice": 0}

    class SpyDataLoader:
        def __init__(self, db_path: str | None = None) -> None:
            calls["dl_init"] += 1
            self.db_path = db_path
        async def get_candles(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
            calls["dl_candles"] += 1
            return [{"timestamp": 1, "close": 100.0}]
        async def close(self) -> None:
            return None

    def _forbid(key: str, msg: str) -> Any:
        def _fn(self: Any, *args: Any, **kwargs: Any) -> Any:
            calls[key] += 1
            raise AssertionError(msg)
        return _fn

    monkeypatch.setattr(dl_mod, "DataLoader", SpyDataLoader)
    monkeypatch.setattr(rg_mod.RollbackGuard, "reset_circuit_breaker", _forbid("cb_reset", "reset ran on 403"))
    monkeypatch.setattr(rg_mod.RollbackGuard, "trigger_emergency_stop", _forbid("cb_stop", "stop ran on 403"))
    monkeypatch.setattr(vc_mod.VoiceCommandDispatcher, "process_command", _forbid("voice", "voice ran on 403"))
    client = flask_interface.app.test_client()

    for hdr in flask_interface._PROXY_HEADERS:
        for method, url, body in _protected_route_specs():
            kw: dict[str, Any] = {"headers": {hdr: "203.0.113.44"}, "environ_base": {"REMOTE_ADDR": "127.0.0.1"}}
            if body is not None:
                kw["json"] = body
            resp = client.open(url, method=method, **kw)
            assert resp.status_code == 403 and resp.is_json and isinstance(resp.get_json(), dict)

    for method, url, body in _protected_route_specs():
        kw = {"environ_base": {"REMOTE_ADDR": "198.51.100.77"}}
        if body is not None:
            kw["json"] = body
        resp = client.open(url, method=method, **kw)
        assert resp.status_code == 403 and resp.is_json and isinstance(resp.get_json(), dict)

    for method, url, body in _protected_route_specs():
        kw = {
            "headers": {"CF-Connecting-IP": "203.0.113.99", "Authorization": "Bearer malformed.forged.jwt"},
            "environ_base": {"REMOTE_ADDR": "127.0.0.1"},
        }
        if body is not None:
            kw["json"] = body
        resp = client.open(url, method=method, **kw)
        assert resp.status_code == 403 and resp.is_json

    assert calls == {"dl_init": 0, "dl_candles": 0, "cb_reset": 0, "cb_stop": 0, "voice": 0}
    with contextlib.closing(sqlite3.connect(str(db_path), timeout=5.0)) as con:
        after_events = con.execute("SELECT COUNT(*) FROM circuit_breaker_events").fetchone()[0]
        state_row = con.execute("SELECT state FROM circuit_breaker_state WHERE id=1").fetchone()
        has_sim_tbl = con.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='simulation_settings'"
        ).fetchone()[0]
        sim_rows = con.execute("SELECT COUNT(*) FROM simulation_settings").fetchone()[0] if has_sim_tbl else 0
    assert after_events == before_events and state_row is not None and state_row[0] == init_state and sim_rows == 0


def test_sec01_protected_routes_allow_direct_loopback_and_proxied_valid_jwt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import data.data_loader as dl_mod
    import flask_interface

    db_path = tmp_path / "sec01_allow.db"
    monkeypatch.setattr(flask_interface, "DB_PATH", str(db_path))
    monkeypatch.setenv("IA_TRADER_ADMIN_PASSWORD", "s9a_jwt_login_pw")
    monkeypatch.setitem(flask_interface.app.config, "JWT_SECRET_KEY", "s9a_jwt_test_secret_key_32_bytes_ok!")
    refresh_calls: list[tuple[str, str]] = []

    class MockDataLoader:
        def __init__(self, db_path: str | None = None) -> None: self.db_path = db_path
        async def get_candles(self, symbol: str, timeframe: str, **kwargs: Any) -> list[dict[str, Any]]:
            refresh_calls.append((symbol, timeframe))
            return [{"timestamp": 1_700_000_000_000, "close": 50000.0}]
        async def close(self) -> None: return None

    monkeypatch.setattr(dl_mod, "DataLoader", MockDataLoader)
    client = flask_interface.app.test_client()
    allowed_sequence: list[tuple[str, str, dict[str, Any] | None]] = [
        ("POST", "/api/telemetry/emergency-stop", {"reason": "ok_stop"}),
        ("POST", "/api/telemetry/circuit-breaker/reset", {"note": "ok_reset"}),
        ("POST", "/api/voice/command", {"command": "status do sistema"}),
        ("POST", "/api/simulation/settings", {"operation_mode": "INSTITUTIONAL", "paper_lot_usd": 100.0}),
        ("GET", "/api/refresh-symbol/BTCUSDT/15m", None),
        ("POST", "/api/refresh-symbol/ETHUSDT/1h", None),
    ]
    for remote_ip in ("127.0.0.1", "::1"):
        for method, url, body in allowed_sequence:
            kw: dict[str, Any] = {"environ_base": {"REMOTE_ADDR": remote_ip}, **({"json": body} if body is not None else {})}
            resp = client.open(url, method=method, **kw)
            assert resp.status_code == 200, f"Loopback {remote_ip} failed on {method} {url}: {resp.data!r}"

    login_resp = client.post("/login", json={"username": "admin", "password": "s9a_jwt_login_pw"})
    assert login_resp.status_code == 200
    token = login_resp.get_json()["access_token"]
    assert isinstance(token, str) and len(token) > 16

    before_refresh = len(refresh_calls)
    proxy_headers = {"CF-Connecting-IP": "203.0.113.88", "X-Forwarded-For": "203.0.113.88", "Authorization": f"Bearer {token}"}
    for method, url, body in allowed_sequence:
        kw = {"headers": proxy_headers, "environ_base": {"REMOTE_ADDR": "127.0.0.1"}, **({"json": body} if body is not None else {})}
        resp = client.open(url, method=method, **kw)
        assert resp.status_code == 200, f"Proxied valid JWT failed on {method} {url}: {resp.data!r}"
    assert len(refresh_calls) >= before_refresh + 2


def test_sec01_supervisor_tunnel_pid_matching_and_duplicate_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.system_supervisor as sup_mod

    assert sup_mod.TUNNEL_TARGET_URL == "http://127.0.0.1:5000"
    fake_proc = tmp_path / "proc"
    fake_proc.mkdir()
    proc_entries: dict[str, bytes] = {
        "1101": b"/usr/local/bin/cloudflared\x00tunnel\x00--url\x00http://127.0.0.1:5000\x00",
        "1102": b"cloudflared\x00tunnel\x00--no-autoupdate\x00--url\x00http://127.0.0.1:5000\x00",
        "1103": b"/usr/bin/cloudflared\x00tunnel\x00--metrics\x00127.0.0.1:45555\x00--url\x00http://127.0.0.1:5000\x00",
        "2201": b"/usr/local/bin/cloudflared\x00tunnel\x00--url\x00http://127.0.0.1:8000\x00",
        "2202": b"/usr/local/bin/cloudflared\x00tunnel\x00--url\x00http://127.0.0.1:8010\x00",
        "2203": b"/usr/local/bin/cloudflared\x00tunnel\x00--url\x00http://127.0.0.1:50000\x00",
        "2204": b"/usr/local/bin/cloudflared\x00tunnel\x00--url\x00http://127.0.0.1:5000/sub\x00",
        "3301": b"/usr/bin/python3\x00probe.py\x00--url\x00http://127.0.0.1:5000\x00",
    }
    for pid_str, raw_cmd in proc_entries.items():
        pdir = fake_proc / pid_str
        pdir.mkdir()
        (pdir / "cmdline").write_bytes(raw_cmd)
    (fake_proc / "self").mkdir()

    def _remap(p: Any) -> Any:
        s = os.fspath(p) if isinstance(p, (str, os.PathLike)) else None
        if isinstance(s, str) and (s == "/proc" or s.startswith("/proc/")):
            mapped = str(fake_proc) + s[len("/proc"):]
            return Path(mapped) if isinstance(p, Path) else mapped
        return p

    real_listdir, real_scandir, real_open, real_glob = os.listdir, os.scandir, builtins.open, glob.glob
    real_iterdir, real_read_bytes, real_read_text = Path.iterdir, Path.read_bytes, Path.read_text
    monkeypatch.setattr(os, "listdir", lambda p=".": real_listdir(_remap(p)))
    monkeypatch.setattr(os, "scandir", lambda p=".": real_scandir(_remap(p)))
    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: real_open(_remap(f), *a, **k))
    monkeypatch.setattr(glob, "glob", lambda pat, *a, **k: real_glob(str(_remap(pat)), *a, **k))
    monkeypatch.setattr(Path, "iterdir", lambda self: real_iterdir(_remap(self)))
    monkeypatch.setattr(Path, "read_bytes", lambda self: real_read_bytes(_remap(self)))
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: real_read_text(_remap(self), *a, **k))

    terminated: set[int] = set()
    sent_signals: list[tuple[int, int]] = []
    probed_pids: set[int] = set()

    def _fake_kill(pid: int, sig: int) -> None:
        p, s = int(pid), int(sig)
        probed_pids.add(p)
        if s == 0:
            if p in terminated:
                raise ProcessLookupError(3, "No such process")
            return
        sent_signals.append((p, s))
        if s == int(signal.SIGTERM):
            terminated.add(p)

    monkeypatch.setattr(os, "kill", _fake_kill)
    assert sorted(sup_mod.find_tunnel_pids(target_url="http://127.0.0.1:5000")) == [1101, 1102, 1103]
    sup_mod.SystemSupervisor().cleanup_duplicate_tunnels(keep_pid=1101)
    assert sorted(sent_signals) == [(1102, int(signal.SIGTERM)), (1103, int(signal.SIGTERM))]
    assert probed_pids <= {1102, 1103}


# 2. TST-01: Isolation Proof (runtime tmp_path check + subprocess .env proof)


def test_tst01_runtime_isolation_paths_resolve_to_tmp(tmp_path: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    from agents.golden_pot_agent import GoldenPotAgent
    from data.data_loader import DataLoader
    import flask_interface
    from scripts.run_paper_simulation import PaperTradingDaemon
    from smart_trade import PaperTradingEngine

    basetemp, tmp_resolved = tmp_path_factory.getbasetemp().resolve(), tmp_path.resolve()
    eng = PaperTradingEngine(db_path=str(tmp_path / "daemon_engine.db"), restore=False)
    daemon = PaperTradingDaemon(engine=eng, enable_realtime_monitor=False)
    checks = [
        ("DataLoader().db_path", Path(DataLoader().db_path).resolve()),
        ("GoldenPotAgent().db_path", Path(GoldenPotAgent().db_path).resolve()),
        ("flask_interface.DB_PATH", Path(flask_interface.DB_PATH).resolve()),
        ("flask_interface.ENV_FILE_PATH", Path(flask_interface.ENV_FILE_PATH).resolve()),
        ("PaperTradingDaemon.loader.db_path", Path(daemon.loader.db_path).resolve()),
        ("PaperTradingDaemon.scanner.db_path", Path(daemon.scanner.db_path).resolve()),
    ]
    for label, candidate in checks:
        assert candidate != REAL_DB_PATH and candidate != REAL_ENV_PATH, f"{label} leaked to real prod file"
        assert candidate.is_relative_to(tmp_resolved) or candidate.is_relative_to(basetemp), f"{label}={candidate}"


def test_tst01_subprocess_suite_preserves_real_env_file() -> None:
    before = _env_fingerprint(REAL_ENV_PATH)
    cmd = [
        sys.executable, "-m", "pytest", "-q",
        "tests/test_flask_interface.py", "tests/test_patch_s5_p1b.py",
        "tests/test_golden_pot_v2.py", "tests/test_exit_ladder_e7.py",
        "tests/test_performance_and_rollback.py",
    ]
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=240, check=False)
    after = _env_fingerprint(REAL_ENV_PATH)
    assert res.returncode == 0, f"Subprocess pytest failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}"
    assert after == before, f".env mutated during test run: before={before}, after={after}"


# 3. OBS-01 + ACC-01 + OPS-01 Regressions


def test_obs01_pilot_report_ro_load_funding_zero_stress_and_multiday_utc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import datetime, timezone
    import scripts.pilot_report as pr

    missing_db = tmp_path / "nonexistent_ro_probe.db"
    monkeypatch.setattr(pr, "DB", str(missing_db))
    with pytest.raises(sqlite3.OperationalError):
        pr.load()
    assert not missing_db.exists()

    synth_db = tmp_path / "pilot_obs01.db"
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    day_ms = 86_400_000
    start_ms = now_ms - 62 * day_ms
    with contextlib.closing(sqlite3.connect(str(synth_db), timeout=5.0)) as con:
        con.executescript(
            """
            CREATE TABLE paper_trades (trade_id TEXT PRIMARY KEY, position_id TEXT, symbol TEXT, action TEXT,
                price REAL, quantity REAL, fee REAL, pnl REAL, timestamp INTEGER, rationale TEXT);
            CREATE TABLE paper_positions (position_id TEXT PRIMARY KEY, symbol TEXT, side TEXT, status TEXT,
                strategy_type TEXT, realized_pnl REAL);
            CREATE TABLE paper_portfolio (timestamp INTEGER, equity REAL, balance REAL, unrealized_pnl REAL);
            CREATE TABLE circuit_breaker_events (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp INTEGER, event_type TEXT);
            CREATE TABLE simulation_settings (key TEXT PRIMARY KEY, value TEXT, updated_at TEXT);
            """
        )
        running_realized = 0.0
        con.execute("INSERT INTO paper_portfolio VALUES (?, ?, ?, 0.0)", (start_ms, pr.INITIAL_CAPITAL, pr.INITIAL_CAPITAL))
        for d_idx in range(60):
            pid, t_open = f"pos_{d_idx:03d}", start_ms + d_idx * day_ms + 3_600_000
            close_price = 50500.0 if (d_idx % 5) != 4 else 49750.0
            exit_fee = close_price * 0.1 * 0.0002
            close_pnl = (close_price - 50000.0) * 0.1 - exit_fee
            pos_realized = close_pnl + 2.0 - 1.0
            running_realized += pos_realized
            con.execute("INSERT INTO paper_trades VALUES (?, ?, 'BTCUSDT', 'OPEN_LONG', 50000.0, 0.1, 1.0, 0.0, ?, 'open')", (f"tr_{d_idx}_o", pid, t_open))
            con.execute("INSERT INTO paper_trades VALUES (?, ?, 'BTCUSDT', 'FUNDING', 50000.0, 0.1, 0.0, 2.0, ?, 'funding')", (f"tr_{d_idx}_f", pid, t_open + 7_200_000))
            con.execute("INSERT INTO paper_trades VALUES (?, ?, 'BTCUSDT', 'TAKE_PROFIT', ?, 0.1, ?, ?, ?, 'close')", (f"tr_{d_idx}_c", pid, close_price, exit_fee, close_pnl, t_open + 14_400_000))
            con.execute("INSERT INTO paper_positions VALUES (?, 'BTCUSDT', 'LONG', 'CLOSED', 'SWING_4H', ?)", (pid, pos_realized))
            eq_val = pr.INITIAL_CAPITAL + running_realized
            con.execute("INSERT INTO paper_portfolio VALUES (?, ?, ?, 0.0)", (t_open + 14_460_000, eq_val, eq_val))
        con.commit()

    orig_connect = sqlite3.connect
    ro_verified = {"checked": False}

    def _spy_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = orig_connect(*args, **kwargs)
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("CREATE TABLE _ro_illegal_write (id INTEGER)")
        ro_verified["checked"] = True
        return conn

    monkeypatch.setattr(pr, "DB", str(synth_db))
    monkeypatch.setattr(pr.sqlite3, "connect", _spy_connect)
    data = pr.load()
    monkeypatch.setattr(pr.sqlite3, "connect", orig_connect)
    assert ro_verified["checked"] is True

    t_df, p_df = pr.build_positions(data)
    funding_rows = t_df[t_df["action"] == "FUNDING"]
    assert len(funding_rows) == 60 and (funding_rows["cost"] == 0.0).all()
    assert float(p_df.sort_values("pid").iloc[0]["cost_stress"]) == pytest.approx((5000.0 + 5050.0) * pr.COST_SIDE, rel=1e-6)
    eq_series, _ = pr.stress_equity(data, t_df)
    assert float(eq_series.iloc[-1]) == pytest.approx(pr.INITIAL_CAPITAL + float(p_df["net_stress"].sum()), rel=1e-6)

    trial_csv = tmp_path / "trial_log.csv"
    trial_csv.write_text("trial_id,sharpe_ratio\n1,0.4\n2,0.8\n3,1.1\n", encoding="utf-8")
    out_json = tmp_path / "pilot_report.json"
    monkeypatch.setattr(pr, "TRIAL_LOG", str(trial_csv))
    monkeypatch.setattr(pr, "OUT_JSON", str(out_json))
    monkeypatch.setattr(pr, "SUP_STATE", str(tmp_path / "no_sup.json"))
    monkeypatch.setattr(pr, "SUP_LOG", str(tmp_path / "no_sup.log"))
    monkeypatch.setattr(sys, "argv", ["pilot_report.py", "--json"])
    assert pr.main() in (0, 1, 2)
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["daily_obs"] >= 56
    assert math.isfinite(report["sharpe_net_ann"]) and report["sharpe_net_ann"] > 0.0
    assert math.isfinite(report["weeks_positive_frac"]) and report["weeks_positive_frac"] > 0.0
    assert float(report["net_pnl_stress_usd"]) == pytest.approx(float(p_df["net_stress"].sum()), rel=1e-6)


def test_acc01_performance_tracker_deducts_open_fees_and_feeds_rollback_guard(tmp_path: Path) -> None:
    from performance_tracker import PerformanceTracker
    from rollback_guard import RollbackGuard

    db_path = tmp_path / "acc01_pf.db"
    with contextlib.closing(sqlite3.connect(str(db_path), timeout=5.0)) as con:
        con.executescript(
            """
            CREATE TABLE paper_trades (trade_id TEXT PRIMARY KEY, position_id TEXT, symbol TEXT, action TEXT,
                price REAL, quantity REAL, fee REAL, pnl REAL, timestamp INTEGER, rationale TEXT);
            CREATE TABLE paper_positions (position_id TEXT PRIMARY KEY, symbol TEXT, side TEXT, status TEXT, strategy_type TEXT);
            CREATE TABLE paper_portfolio (timestamp INTEGER, equity REAL, balance REAL, margin_used REAL,
                unrealized_pnl REAL, realized_pnl_cum REAL, total_fees_paid REAL, open_positions_count INTEGER);
            """
        )
        specs = [("OPEN_LONG", 1.50, 1.00)] * 5 + [("OPEN_LONG", 2.00, 5.00)] * 4 + [("OPEN_SHORT", 1.00, -7.00)] * 3
        base_ts = 1_710_000_000_000
        for idx, (open_act, entry_fee, close_pnl) in enumerate(specs):
            pid, t_o = f"p_{idx:02d}", base_ts + idx * 60_000
            con.execute("INSERT INTO paper_positions VALUES (?, 'BTCUSDT', 'LONG', 'CLOSED', 'SCALP')", (pid,))
            con.execute("INSERT INTO paper_trades VALUES (?, ?, 'BTCUSDT', ?, 50000.0, 0.05, ?, 0.0, ?, 'entry')", (f"to_{idx}", pid, open_act, entry_fee, t_o))
            close_act = "TAKE_PROFIT" if close_pnl > 0 else "STOP_LOSS"
            con.execute("INSERT INTO paper_trades VALUES (?, ?, 'BTCUSDT', ?, 50100.0, 0.05, 0.50, ?, ?, 'exit')", (f"tc_{idx}", pid, close_act, close_pnl, t_o + 30_000))
        con.execute("INSERT INTO paper_portfolio VALUES (?, 9985.5, 9985.5, 0.0, 0.0, -14.5, 22.5, 0)", (base_ts + 900_000,))
        con.commit()

    metrics = PerformanceTracker(db_path=str(db_path), initial_capital=10000.0).compute_metrics_from_db()
    expected_pf = 12.0 / 26.5
    assert (metrics.total_trades, metrics.winning_trades, metrics.losing_trades) == (12, 4, 8)
    assert metrics.profit_factor == pytest.approx(expected_pf, rel=1e-4)
    assert metrics.rolling_profit_factor == pytest.approx(expected_pf, rel=1e-4)

    status = RollbackGuard(db_path=str(db_path)).evaluate_telemetry(metrics)
    assert status.is_rollback_active is True and "ROLLBACK_TO_DEFENSIVE_MODE" in status.actions_taken


def test_ops01_model_trainer_thread_caps_and_retrain_subprocess_logging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from model_trainer import ModelTrainer
    import scripts.run_paper_simulation as rps
    from smart_trade import PaperTradingEngine

    for omp_val, ml_val in [("2", None), (None, "2"), ("2", "2")]:
        monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
        monkeypatch.delenv("ML_RETRAIN_MAX_THREADS", raising=False)
        if omp_val: monkeypatch.setenv("OMP_NUM_THREADS", omp_val)
        if ml_val: monkeypatch.setenv("ML_RETRAIN_MAX_THREADS", ml_val)
        for mt in ("lgbm", "rf", "et"):
            trainer = ModelTrainer(model_type=mt, models_dir=str(tmp_path / f"m_{mt}"))
            est = trainer._build_estimator()
            assert trainer.n_jobs == 2 and est.n_jobs is not None and 1 <= int(est.n_jobs) <= 2

    stderr_lines = (
        "[2026-12-14 12:00:00] [INFO] [ia_trader.ml_retrain_worker] Starting walk-forward...\n"
        "[2026-12-14 12:00:05] [INFO] [ia_trader.model_trainer] "
        "Resultados Walk-Forward [LGBM|cal=platt]: Global Acc=57.10%, Sinais Emitidos Acc=62.50%, "
        "LogLoss=0.6610, AUC=0.5940, ECE=0.0285, Cobertura=19.00% (152/800 trades).\n"
    )
    stdout_json = json.dumps({
        "ok": True, "mode": "1h", "promoted_1h": True, "promoted_15m": False,
        "reports_1h": {"lgbm": {
            "status": "PROMOTED", "model_type": "lgbm", "timeframe": "1h", "samples_evaluated": 800,
            "challenger_f1_macro": 0.5512, "challenger_ece": 0.0285,
            "predicted_class_shares": {"0": 0.30, "1": 0.36, "2": 0.34}, "rationale": "Challenger superou Champion OOS.",
        }},
        "reports_15m": {},
    }) + "\n"

    class FakePopen:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.pid, self.returncode, self.stdout = 88888, 0, io.StringIO(stdout_json)
            err_target = kwargs.get("stderr")
            if hasattr(err_target, "write"):
                err_target.write(stderr_lines)
                err_target.flush()
                self.stderr = None
            else:
                self.stderr = io.StringIO(stderr_lines)

        def poll(self) -> int: return 0
        def wait(self, timeout: float | None = None) -> int: return 0
        def communicate(self, timeout: float | None = None) -> tuple[str, str]: return stdout_json, stderr_lines

    captured_records: list[str] = []
    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None: captured_records.append(record.getMessage())

    handler = _ListHandler(level=logging.INFO)
    rps.logger.addHandler(handler)
    try:
        monkeypatch.setattr(rps.subprocess, "Popen", FakePopen)
        eng = PaperTradingEngine(db_path=str(tmp_path / "ops_daemon.db"), restore=False)
        daemon = rps.PaperTradingDaemon(engine=eng, enable_realtime_monitor=False)
        reports = daemon._run_ml_retrain_subprocess("1h", str(tmp_path / "ops_daemon.db"), str(tmp_path / "models"))
    finally:
        rps.logger.removeHandler(handler)

    assert reports["lgbm"]["status"] == "PROMOTED"
    joined = "\n".join(captured_records)
    assert "800" in joined and "F1" in joined.upper() and "0.5512" in joined
    assert "ECE" in joined.upper() and "0.0285" in joined
    assert ("predicted_class_shares" in joined or "class_shares" in joined) and "0.36" in joined
    assert "Resultados Walk-Forward [LGBM|cal=platt]" in joined


# 4. Real RO DDL Contract on datasets/market_cache.db


def test_real_ro_ddl_market_cache_schema() -> None:
    if not REAL_DB_PATH.exists():
        pytest.skip("datasets/market_cache.db is absent in this workspace")

    expected_columns: dict[str, set[str]] = {
        "candles": {"exchange", "symbol", "timeframe", "timestamp", "open", "high", "low", "close", "volume"},
        "paper_trades": {"trade_id", "position_id", "symbol", "action", "price", "quantity", "fee", "pnl", "timestamp", "rationale"},
        "paper_positions": {
            "position_id", "symbol", "side", "entry_price", "current_price", "quantity", "notional", "stop_loss",
            "take_profit", "unrealized_pnl", "realized_pnl", "funding_collected", "fees_paid", "entry_timestamp", "strategy_type", "status",
        },
        "paper_portfolio": {"timestamp", "equity", "balance", "margin_used", "unrealized_pnl", "realized_pnl_cum", "total_fees_paid", "open_positions_count"},
        "simulation_settings": {"key", "value", "updated_at"},
        "circuit_breaker_state": {"id", "state", "is_trading_allowed", "reason", "cooldown_until", "is_rollback_active", "updated_at"},
        "circuit_breaker_events": {"id", "timestamp", "event_type", "state", "reason", "drawdown_pct", "consecutive_losses", "cooldown_until", "actions_json"},
        "macro_daily_history": {"series_name", "date_str", "timestamp_ms", "value"},
        "macro_events_calendar": {"event_name", "date_str", "timestamp_ms"},
        "funding_rates": {"exchange", "symbol", "timestamp", "funding_rate", "mark_price"},
    }
    ro_uri = f"file:{REAL_DB_PATH.as_posix()}?mode=ro"
    with contextlib.closing(sqlite3.connect(ro_uri, uri=True, timeout=5.0)) as con:
        for table_name, req_cols in expected_columns.items():
            actual_cols = {str(row[1]) for row in con.execute(f"PRAGMA table_info({table_name})").fetchall()}
            assert not (req_cols - actual_cols), f"Table {table_name} missing: {sorted(req_cols - actual_cols)}"
        assert con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='golden_pots'").fetchone() is not None
        gp_cols = {str(row[1]) for row in con.execute("PRAGMA table_info(golden_pots)").fetchall()}
        assert {"symbol", "setup_type", "direction", "score", "timestamp"}.issubset(gp_cols)
