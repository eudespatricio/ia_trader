"""Clean-window independent verification suite for Wave S10-A (Blocks 1, 2, 3)."""
from __future__ import annotations

import asyncio, glob, hashlib, json, logging, os, sqlite3, sys, time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib, numpy as np, pandas as pd, pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agents.base_agent import AgentSignal
from agents.tape_reading_agent import TapeReadingAgent
from agents.technical_agent import TechnicalAgent
import antigravity_cli_arbiter as aca, chatgpt_assistant as ca, flask_interface as fi
from consensus_judge import ConsensusJudge
from core import TradingCore
from data.data_loader import DataLoader
from learning_tracker import LearningTracker
from model_trainer import DEAD_ML_FEATURES, check_multiclass_anti_collapse_gate
from pair_scanner import PairScanner
from performance_tracker import PerformanceTracker
from rollback_guard import DefensiveRiskPolicy, RollbackGuard
from scripts import microstructure_collector as mc, pilot_report as pr, reset_paper_trading as rpt
from scripts.run_paper_simulation import PaperTradingDaemon
from smart_trade import PaperTradingEngine
from voice_commands import VoiceCommandDispatcher

SWING_BAR_MS, MIN15_BAR_MS = 3_600_000, 900_000
MODEL_PREFIXES: Tuple[str, ...] = ("lgbm_model_v1", "rf_model_v1", "lgbm_15m_v1", "rf_15m_v1")


class FakeLoader:
    """Named FakeLoader so PaperTradingDaemon skips live DB enrichment and network sync."""

    def __init__(self, frames: Optional[Dict[Tuple[str, str], pd.DataFrame]] = None) -> None:
        self.frames: Dict[Tuple[str, str], pd.DataFrame] = dict(frames or {})

    async def get_candles(self, symbol: str, timeframe: str, limit: int = 400, exchange: str = "binance") -> pd.DataFrame:
        _ = exchange
        df = self.frames.get((symbol, timeframe))
        return df.tail(limit).copy() if df is not None else pd.DataFrame()


def _sha256(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot_live_models() -> Dict[str, str]:
    return {p: _sha256(REPO_ROOT / "models" / f"{p}.joblib") for p in MODEL_PREFIXES}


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


def _make_daemon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, mode: str, loader: FakeLoader,
                 core: Optional[TradingCore] = None, suffix: str = "") -> PaperTradingDaemon:
    monkeypatch.setenv("LLM_ARBITER_MODE", mode)
    monkeypatch.setenv("LLM_ARBITER_AUDIT_HOLD", "1")
    monkeypatch.setenv("LLM_ARBITER_LOOP_BUDGET_S", "5.0")
    micro = tmp_path / f"micro{suffix}.db"
    with closing(sqlite3.connect(str(micro), timeout=10.0)) as con:
        con.executescript(mc.SCHEMA); con.commit()
    engine = PaperTradingEngine(db_path=str(tmp_path / f"market{suffix}.db"), restore=False, core=core)
    daemon = PaperTradingDaemon(poll_interval_seconds=15, engine=engine, loader=loader, tape_agent=TapeReadingAgent(db_path=str(micro)))
    daemon.core_symbols = ["BTCUSDT"]
    return daemon


# --- Block 1A: Shadow Arbiter, P0 Guard, Cooldown & Field Report ---

def test_block1a_shadow_arbiter_nonblocking_dedup_guard_and_cooldown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fake_agy = tmp_path / "agy"
    fake_agy.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8"); fake_agy.chmod(0o755)
    monkeypatch.setattr(ca, "resolve_agy_binary", lambda cli_path=None: str(fake_agy))
    agy_calls: List[str] = []

    async def _slow_agy(binary: str, model_name: str, sys_inst: str, prompt: str, schema: Dict[str, Any], timeout_s: float, cwd: Optional[str] = None) -> Dict[str, Any]:
        _ = (binary, sys_inst, prompt, schema, timeout_s, cwd); agy_calls.append(model_name); await asyncio.sleep(0.20)
        return {"direction": "HOLD", "confidence": 0.65, "rationale": "shadow_hold"}

    monkeypatch.setattr(ca, "run_agy_arbiter_async", _slow_agy)
    df_1h = _make_closed_ohlcv(n=300, tf_ms=SWING_BAR_MS)
    bar_ts = int(df_1h["timestamp"].iloc[-1]); bar_id = bar_ts // SWING_BAR_MS
    assistant = ca.ChatGPTAssistant(enabled=True, provider="antigravity", model="gemini-4-hydrogen-low", fallback_models=(), timeout=5.0, rate_limit_cooldown_s=60.0)
    core = TradingCore(llm_assistant=assistant)
    core.consensus_judge = ConsensusJudge(min_consensus_threshold=0.30, llm_arbiter_mode="shadow", audit_hold_discordance=True, allow_hold_tiebreak=False)
    eval_calls: List[int] = []

    async def _eval_async(symbol: str, current_price: float, context: Dict[str, Any], **kw: Any) -> Dict[str, Any]:
        _ = (symbol, context); ts_val = int(kw.get("timestamp") or bar_ts); eval_calls.append(ts_val)
        return {"symbol": "BTCUSDT", "timestamp": ts_val, "current_price": current_price, "regime": "SIDEWAYS_RANGE",
                "directional_signal": {"direction": "HOLD", "confidence": 0.5, "is_vetoed": False, "contributing_agents": _discordant_votes(), "metrics": {"regime": "SIDEWAYS_RANGE"}}}

    core.evaluate_multi_strategy_async = _eval_async  # type: ignore[method-assign]
    daemon = _make_daemon(tmp_path, monkeypatch, mode="shadow", loader=FakeLoader({("BTCUSDT", "1h"): df_1h}), core=core)
    caplog.set_level(logging.INFO, logger="ia_trader.paper_simulation")

    async def _run_daemon_checks() -> Tuple[float, float]:
        try:
            t0 = time.monotonic(); await daemon.evaluate_swing_opportunities(); dt1 = time.monotonic() - t0
            assert daemon._arbiter_shadow_tasks
            await asyncio.gather(*list(daemon._arbiter_shadow_tasks))
            daemon._directional_rejected_bars.pop(("BTCUSDT", bar_id), None)
            t1 = time.monotonic(); await daemon.evaluate_swing_opportunities(); dt2 = time.monotonic() - t1
            if daemon._arbiter_shadow_tasks:
                await asyncio.gather(*list(daemon._arbiter_shadow_tasks))
            return dt1, dt2
        finally:
            daemon.request_shutdown()

    dt1, dt2 = asyncio.run(_run_daemon_checks())
    assert dt1 < 1.0 and dt2 < 1.0 and len(eval_calls) == 2 and len(agy_calls) == 1
    assert any("[SHADOW ARBITER 1H]" in r.getMessage() for r in caplog.records if r.name == "ia_trader.paper_simulation")
    assert not [r for r in caplog.records if r.name == "ia_trader.paper_simulation" and r.levelno >= logging.ERROR]

    class _SuggestLLM:
        enabled = True
        def __init__(self, d: str) -> None: self._d = d
        async def analyze_async(self, prompt: str) -> Dict[str, Any]:
            _ = prompt; return {"direction": self._d, "confidence": 0.95, "rationale": "force", "model": "stub", "fallback": False}

    hold_sigs = [AgentSignal("TechnicalAgent", "BUY", 0.85, 1.0, "b"), AgentSignal("OrderFlowAgent", "SELL", 0.85, 1.0, "s")]
    for mode in ("shadow", "active"):
        judge = ConsensusJudge(min_consensus_threshold=0.30, llm_arbiter_mode=mode, audit_hold_discordance=True, allow_hold_tiebreak=False)
        for sugg in ("BUY", "SELL"):
            dec = asyncio.run(judge.judge_async(hold_sigs, llm_assistant=_SuggestLLM(sugg), use_llm=True, regime="SIDEWAYS_RANGE"))
            assert dec.direction == "HOLD" and dec.llm_arbitrated is False

    clock, rl_calls, should_rl = [2000.0], [], [True]
    monkeypatch.setattr(ca.time, "monotonic", lambda: clock[0])

    async def _rl_agy(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        _ = kwargs; rl_calls.append(str(args[1]))
        if should_rl[0]:
            return aca.parse_agy_json_envelope(json.dumps({"status": "ERROR", "error": "429 RESOURCE_EXHAUSTED"}), "", 1, str(args[1]))
        return {"direction": "HOLD", "confidence": 0.72, "rationale": "recovered"}

    monkeypatch.setattr(ca, "run_agy_arbiter_async", _rl_agy)
    rl_asst = ca.ChatGPTAssistant(enabled=True, provider="antigravity", model="gemini-4-hydrogen-low", fallback_models=(), timeout=5.0, rate_limit_cooldown_s=60.0)
    r1 = asyncio.run(rl_asst.analyze_async("p1"))
    assert r1["fallback"] is True and r1.get("error_kind") == "rate_limit" and len(rl_calls) == 1
    r2 = asyncio.run(rl_asst.analyze_async("p2"))
    assert r2["fallback"] is True and r2.get("error_kind") == "rate_limit" and len(rl_calls) == 1
    should_rl[0] = False; clock[0] += 61.0
    r3 = asyncio.run(rl_asst.analyze_async("p3"))
    assert r3["fallback"] is False and r3.get("error_kind") is None and len(rl_calls) == 2 and rl_asst._last_antigravity_rate_limit_mono is None


def test_block1a_field_report_contract() -> None:
    report_path = REPO_ROOT / "datasets" / "reports" / "s10a_field_probes_20261214.json"
    assert report_path.is_file()
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    assert rep["all_passed"] is True and rep["live_models_byte_identical"] is True
    p1a = rep["probe_1a_shadow_arbiter"]
    assert p1a["real_agy_subprocess_calls"] >= 3 and p1a["max_loop_s"] < 15.0
    assert set(rep["probe_1b_joblib_rollback"]["rolled_back_prefixes"]) == set(MODEL_PREFIXES)


# --- Block 1B: Isolated .joblib Rollback E2E ---

def test_block1b_isolated_joblib_rollback_e2e(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    live_before = _snapshot_live_models()
    live_dir, tmp_models, tmp_arch = REPO_ROOT / "models", tmp_path / "models", tmp_path / "models" / "archive"
    tmp_arch.mkdir(parents=True)
    pre_sha, arch_sha, feat_names, past_ts = {}, {}, [], time.time() - 30.0

    for prefix in MODEL_PREFIXES:
        dst_live = tmp_models / f"{prefix}.joblib"
        dst_live.write_bytes((live_dir / f"{prefix}.joblib").read_bytes())
        os.utime(dst_live, (past_ts, past_ts)); pre_sha[prefix] = _sha256(dst_live)
        bundle = joblib.load(dst_live)
        feats = list(bundle.get("feature_names") or bundle.get("features") or []); feat_names.extend(feats)
        live_clean = DEAD_ML_FEATURES.isdisjoint(str(x) for x in feats)
        live_mt = str(bundle.get("model_type")).lower() if bundle.get("model_type") is not None else None
        chosen = next((Path(c) for c in sorted(glob.glob(str(live_dir / "archive" / f"{prefix}_*.joblib")), reverse=True)
                       if RollbackGuard._validate_archive_candidate(
                           c, prefix=prefix, live_sha=pre_sha[prefix], live_valid=True, live_clean=live_clean,
                           live_model_type=live_mt, require_schema_match=True, expected_calibration_schema=None,
                           dead_features=DEAD_ML_FEATURES, anti_collapse_fn=check_multiclass_anti_collapse_gate)[0]), None)
        dst_arch = tmp_arch / (chosen.name if chosen else f"{prefix}_20261214T183000Z.joblib")
        if chosen is not None:
            dst_arch.write_bytes(chosen.read_bytes())
        else:
            joblib.dump({**dict(bundle), "archive_probe_tag": f"s10a_test_{prefix}"}, dst_arch)
        arch_sha[prefix] = _sha256(dst_arch); assert arch_sha[prefix] != pre_sha[prefix]

    monkeypatch.setattr(TechnicalAgent, "_get_model_dir_paths", classmethod(lambda cls: [str(tmp_models / "lgbm_model_v1.joblib"), str(tmp_models / "rf_model_v1.joblib")]))
    monkeypatch.setattr(PaperTradingDaemon, "_scalp_ml15_paths", staticmethod(lambda: [str(tmp_models / "lgbm_15m_v1.joblib"), str(tmp_models / "rf_15m_v1.joblib")]))
    orig_os_replace, replace_targets = os.replace, []
    monkeypatch.setattr(os, "replace", lambda s, d, *a, **kw: (replace_targets.append(os.fspath(d)) if str(tmp_models) in os.fspath(d) else None, orig_os_replace(s, d, *a, **kw))[1])

    TechnicalAgent.invalidate_default_model_cache()
    daemon: Optional[PaperTradingDaemon] = None
    try:
        sample_feats = {str(c): 0.15 for c in feat_names}
        tech = TechnicalAgent(confidence_threshold=0.55); tech.evaluate({"features": sample_feats})
        sig_1h_before = TechnicalAgent._cached_model_signature; assert sig_1h_before is not None

        daemon = _make_daemon(tmp_path, monkeypatch, mode="shadow", loader=FakeLoader(), suffix="_1b")
        probs_15m_before, sig_15m_before = daemon._predict_scalp_ml15_probs(sample_feats), daemon._scalp_ml15_signature
        assert probs_15m_before is not None

        inv_15m_calls, rb_capture = [], []
        guard = RollbackGuard(
            db_path=str(tmp_path / "rb_1b.db"), rolling_window_min_trades=10, model_dir=str(tmp_models),
            on_model_rollback=lambda prefs: (inv_15m_calls.append(list(prefs)), daemon.invalidate_scalp_ml15_cache() if daemon else None),
        )
        orig_rb = guard.rollback_model_artifacts
        guard.rollback_model_artifacts = lambda *a, **k: (rb_capture.append(orig_rb(*a, **k)), rb_capture[-1])[1]  # type: ignore[method-assign]

        status = guard.evaluate_telemetry({
            "current_streak_type": "LOSS", "current_streak_count": 2, "rolling_trades_count": 15,
            "rolling_win_rate": 20.0, "rolling_profit_factor": 0.40, "total_trades": 15,
            "win_rate": 20.0, "profit_factor": 0.40, "current_drawdown_pct": 6.0, "current_equity": 9400.0,
        })
        assert TechnicalAgent._cached_model_signature is None
        tech.evaluate({"features": sample_feats}); sig_1h_after = TechnicalAgent._cached_model_signature
        probs_15m_after, sig_15m_after = daemon._predict_scalp_ml15_probs(sample_feats), daemon._scalp_ml15_signature

        assert status.is_rollback_active is True and isinstance(guard.get_risk_policy(), DefensiveRiskPolicy)
        assert "MODEL_ARTIFACT_ROLLBACK" in status.actions_taken
        rb = rb_capture[0]
        assert set(rb["rolled_back"]) == set(MODEL_PREFIXES) and len(replace_targets) >= 4
        for prefix in MODEL_PREFIXES:
            assert _sha256(Path(rb["quarantined"][prefix])) == pre_sha[prefix]
            restored_sha = _sha256(tmp_models / f"{prefix}.joblib")
            assert restored_sha == arch_sha[prefix] and restored_sha != pre_sha[prefix]
        assert sig_1h_after is not None and sig_1h_after != sig_1h_before
        assert len(inv_15m_calls) == 1 and sig_15m_after != sig_15m_before and probs_15m_after is not None
        with closing(sqlite3.connect(str(tmp_path / "rb_1b.db"), timeout=10.0)) as con:
            assert "MODEL_ARTIFACT_ROLLBACK" in {r[0] for r in con.execute("SELECT event_type FROM circuit_breaker_events").fetchall()}
    finally:
        if daemon is not None:
            daemon.request_shutdown()
        monkeypatch.undo(); TechnicalAgent.invalidate_default_model_cache()
    assert _snapshot_live_models() == live_before


# --- Block 2.1: antigravity_cli_arbiter ---

def test_block21_rate_limit_word_boundary_and_timeout_precedence() -> None:
    assert aca._looks_like_rate_limit_error("HTTP 429") and aca._looks_like_rate_limit_error("429 Too Many Requests")
    for non_match in ("14290", "bar_4291", "0.4295"):
        assert not aca._looks_like_rate_limit_error(non_match)
    with pytest.raises(TimeoutError):
        aca.parse_agy_json_envelope(json.dumps({"status": "ERROR", "finished_reason": "print_timeout", "error": "429", "response": "429"}), "", 1, "m1")
    with pytest.raises(TimeoutError):
        aca.parse_agy_json_envelope(json.dumps({"status": "ERROR", "finished_reason": "timeout", "response": "HTTP 429"}), "", 3, "m1")
    with pytest.raises(aca.AntigravityRateLimitError):
        aca.parse_agy_json_envelope(json.dumps({"status": "ERROR", "error": "HTTP 429"}), "", 1, "m1")
    with pytest.raises(aca.AntigravityRateLimitError):
        aca.parse_agy_json_envelope("", "429 Too Many Requests", 1, "m1")


# --- Block 2.2: PaperTradingDaemon active arbiter marking ---

@pytest.mark.parametrize("gate_kind", ["near_sr", "flow_gate"])
def test_block22_active_arbiter_transient_gate_does_not_mark_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gate_kind: str
) -> None:
    df_1h = _make_closed_ohlcv(n=300, tf_ms=SWING_BAR_MS); bar_ts = int(df_1h["timestamp"].iloc[-1])
    core = TradingCore(llm_assistant=None); pass_idx, use_llm_seen = [0], []

    async def _eval_active(symbol: str, current_price: float, context: Dict[str, Any], **kw: Any) -> Dict[str, Any]:
        _ = (symbol, context); use_llm_seen.append(bool(kw.get("use_llm"))); pass_idx[0] += 1
        votes = [{"agent_name": "TechnicalAgent", "direction": "BUY", "confidence": 0.90}, {"agent_name": "OrderFlowAgent", "direction": "BUY", "confidence": 0.85}] if pass_idx[0] == 1 else _discordant_votes()
        return {"symbol": "BTCUSDT", "timestamp": bar_ts, "current_price": current_price, "regime": "SIDEWAYS_RANGE",
                "directional_signal": {"direction": "BUY", "confidence": 0.85, "stop_loss": current_price * 0.98, "take_profit": current_price * 1.04,
                                       "position_size": 1.0, "is_vetoed": False, "contributing_agents": votes, "metrics": {"regime": "SIDEWAYS_RANGE"}}}

    core.evaluate_multi_strategy_async = _eval_active  # type: ignore[method-assign]
    daemon = _make_daemon(tmp_path, monkeypatch, mode="active", loader=FakeLoader({("BTCUSDT", "1h"): df_1h}), core=core, suffix=f"_{gate_kind}")
    daemon.enforce_directional_sr_filter = True
    monkeypatch.setattr(daemon.engine, "execute_directional_signal", lambda *a, **kw: None)
    if gate_kind == "near_sr":
        monkeypatch.setattr(daemon, "_directional_near_sr_blocked", lambda *a, **kw: "near_res" if pass_idx[0] == 1 else None)
        monkeypatch.setattr(daemon, "_flow_gate", lambda *a, **kw: True)
    else:
        monkeypatch.setattr(daemon, "_directional_near_sr_blocked", lambda *a, **kw: None)
        monkeypatch.setattr(daemon, "_flow_gate", lambda *a, **kw: pass_idx[0] > 1)

    async def _run() -> None:
        try:
            for _ in range(3):
                await daemon.evaluate_swing_opportunities()
        finally:
            daemon.request_shutdown()

    asyncio.run(_run())
    assert use_llm_seen == [True, True, False]


# --- Block 2.3: scripts/pilot_report.py finite reference guards ---

def test_block23_pilot_report_finite_reference_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "pilot.db"; PaperTradingEngine(db_path=str(db_path), restore=False)
    now = datetime.now(timezone.utc); reset_dt = now - timedelta(days=60)
    with closing(sqlite3.connect(str(db_path), timeout=10.0)) as con:
        con.execute("INSERT INTO simulation_settings (key, value, updated_at) VALUES (?, ?, ?)",
                    ("pilot_start_utc", reset_dt.strftime("%Y-%m-%d %H:%M:%S"), reset_dt.strftime("%Y-%m-%d %H:%M:%S")))
        trades_spec = [("pre0", reset_dt - timedelta(days=2), reset_dt - timedelta(days=2, minutes=-10), -1.0)] + [
            (f"p{i}", reset_dt + timedelta(days=i, minutes=5), reset_dt + timedelta(days=i, minutes=15), -0.5 if i % 5 == 0 else 2.5)
            for i in range(60)
        ]
        for pid, dt_o, dt_c, pnl in trades_spec:
            t_o, t_c = int(dt_o.timestamp() * 1000), int(dt_c.timestamp() * 1000)
            con.execute("INSERT INTO paper_positions (position_id, symbol, side, entry_price, current_price, quantity, notional, realized_pnl, entry_timestamp, strategy_type, status) VALUES (?,?,?,?,?,?,?,?,?,?,?)", (pid, "BTCUSDT", "BUY", 100.0, 102.0, 1.0, 100.0, pnl, t_o, "SWING_4H", "CLOSED"))
            con.execute("INSERT INTO paper_trades (trade_id, position_id, symbol, action, price, quantity, fee, pnl, timestamp, rationale) VALUES (?,?,?,?,?,?,?,?,?,?)", (f"{pid}_o", pid, "BTCUSDT", "OPEN_LONG", 100.0, 1.0, 0.05, 0.0, t_o, "o"))
            con.execute("INSERT INTO paper_trades (trade_id, position_id, symbol, action, price, quantity, fee, pnl, timestamp, rationale) VALUES (?,?,?,?,?,?,?,?,?,?)", (f"{pid}_c", pid, "BTCUSDT", "CLOSE_LONG", 102.0, 1.0, 0.05, pnl, t_c, "c"))
        con.execute("INSERT INTO paper_portfolio (timestamp, equity, balance, margin_used, unrealized_pnl, realized_pnl_cum, total_fees_paid, open_positions_count) VALUES (?,?,?,?,?,?,?,?)", (int(now.timestamp() * 1000) - 60_000, 10100.0, 10100.0, 0.0, 0.0, 100.0, 5.0, 0)); con.commit()

    trial_csv, sup_state, sup_log, out_json, hyp_doc = tmp_path / "trial.csv", tmp_path / "sup.json", tmp_path / "sup.log", tmp_path / "out.json", tmp_path / "hyp.md"
    trial_csv.write_text("trial_id,sharpe_ratio\n1,1.2\n2,0.8\n", encoding="utf-8")
    sup_state.write_text(json.dumps({"overall_status": "HEALTHY", "database": {"status": "HEALTHY"}, "services": [{"name": "paper_trading_daemon", "status": "HEALTHY", "restart_count": 0, "uptime_seconds": 3600}]}), encoding="utf-8")
    sup_log.write_text("", encoding="utf-8"); hyp_doc.write_text("SWING_4H", encoding="utf-8")
    for attr, val in (("DB", str(db_path)), ("SUP_STATE", str(sup_state)), ("SUP_LOG", str(sup_log)),
                      ("TRIAL_LOG", str(trial_csv)), ("OUT_JSON", str(out_json)), ("HYP_DOC", str(hyp_doc))):
        monkeypatch.setattr(pr, attr, val)

    def _reject_nonfinite(tok: str) -> Any: raise ValueError(f"Non-finite JSON constant: {tok}")

    for idx, raw_ref in enumerate((
        '{"strategy": "SWING_4H", "max_dd_pct": 10.0}',
        '{"strategy": "SWING_4H", "expectancy_net_pct": NaN, "sharpe_net": Infinity, "trades_per_day": true, "max_dd_pct": -Infinity}',
    )):
        ref_file = tmp_path / f"ref_{idx}.json"; ref_file.write_text(raw_ref, encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["pilot_report.py", "--json", "--ref", str(ref_file)]); pr.main()
        div = json.loads(capsys.readouterr().out, parse_constant=_reject_nonfinite)["divergence"]
        assert div["reference_positive_alpha"] is False and div["expectancy_ok"] is False
        assert div["sharpe_ok"] is False and div["freq_ok"] is False and div["reference_trades_per_day"] is None


# --- Block 2.4: rollback_guard.py & run_paper_simulation.py logging/recovery ---

def test_block24_rollback_logging_recovery_and_malformed_agents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    models_dir = tmp_path / "models_24"; (models_dir / "archive").mkdir(parents=True)
    (models_dir / "lgbm_model_v1.joblib").write_bytes(b"corrupt-not-joblib")
    guard = RollbackGuard(db_path=str(tmp_path / "rb24.db"), rolling_window_min_trades=10, model_dir=str(models_dir))
    caplog.set_level(logging.WARNING, logger="ia_trader.rollback_guard")
    assert guard.rollback_model_artifacts(model_prefixes=("lgbm_model_v1",))["skipped"]["lgbm_model_v1"] == "no_archive_candidates"
    assert any(r.name == "ia_trader.rollback_guard" and r.levelno == logging.WARNING and "Falha ao carregar artefato live" in r.getMessage() for r in caplog.records)

    guard.status.is_rollback_active, guard.active_policy = True, DefensiveRiskPolicy()
    guard.status.actions_taken = ["ROLLBACK_TO_DEFENSIVE_MODE", "MODEL_ARTIFACT_ROLLBACK", "MODEL_ROLLBACK_SKIPPED", "KEEP_TAG"]
    status = guard.evaluate_telemetry({
        "current_streak_type": "WIN", "current_streak_count": 3, "rolling_trades_count": 15,
        "rolling_win_rate": 60.0, "rolling_profit_factor": 1.60, "total_trades": 15,
        "win_rate": 60.0, "profit_factor": 1.60, "current_drawdown_pct": 1.0, "current_equity": 10200.0,
    })
    assert status.is_rollback_active is False and "KEEP_TAG" in status.actions_taken
    assert not ({"ROLLBACK_TO_DEFENSIVE_MODE", "MODEL_ARTIFACT_ROLLBACK", "MODEL_ROLLBACK_SKIPPED"} & set(status.actions_taken))

    class _MinAssistant:
        enabled = True
        async def analyze_async(self, prompt: str) -> Dict[str, Any]:
            _ = prompt; return {"direction": "HOLD", "confidence": 0.60, "rationale": "ok", "model": "stub", "fallback": False}

    core = TradingCore(llm_assistant=_MinAssistant())
    core.consensus_judge = ConsensusJudge(min_consensus_threshold=0.30, llm_arbiter_mode="shadow", audit_hold_discordance=True, allow_hold_tiebreak=False)
    daemon = _make_daemon(tmp_path, monkeypatch, mode="shadow", loader=FakeLoader(), core=core, suffix="_24")
    caplog.set_level(logging.DEBUG, logger="ia_trader.paper_simulation")
    malformed_votes = [{"agent_name": "BadAgent", "direction": "BUY", "confidence": "not-a-number"}] + _discordant_votes()

    async def _sched() -> None:
        try:
            daemon._schedule_shadow_arbiter_audit(
                sym="BTCUSDT", bar_id=42, ts=1_760_000_400_000,
                eval_res={"regime": "SIDEWAYS_RANGE", "directional_signal": {"direction": "HOLD", "is_vetoed": False, "contributing_agents": malformed_votes}},
                context={},
            )
            if daemon._arbiter_shadow_tasks:
                await asyncio.gather(*list(daemon._arbiter_shadow_tasks))
        finally:
            daemon.request_shutdown()

    asyncio.run(_sched())
    assert any(r.name == "ia_trader.paper_simulation" and r.levelno == logging.DEBUG and "malformada" in r.getMessage() for r in caplog.records)


# --- Block 3.1: scripts/reset_paper_trading.py ---

def _seed_full_sim_db(db_path: Path) -> None:
    DataLoader(db_path=str(db_path)); PaperTradingEngine(db_path=str(db_path), restore=False)
    LearningTracker(db_path=str(db_path)); PerformanceTracker(db_path=str(db_path))
    RollbackGuard(db_path=str(db_path)).trigger_emergency_stop(reason="pre-reset tripped")
    with closing(sqlite3.connect(str(db_path), timeout=10.0)) as con:
        con.execute("INSERT INTO candles (symbol, timeframe, exchange, timestamp, open, high, low, close, volume, quote_volume) VALUES (?,?,?,?,?,?,?,?,?,?)", ("BTCUSDT", "1h", "binance", 1_760_000_000_000, 90000.0, 90500.0, 89500.0, 90200.0, 120.0, 10824000.0))
        con.execute("INSERT INTO paper_positions (position_id, symbol, side, entry_price, current_price, quantity, notional, status) VALUES (?,?,?,?,?,?,?,?)", ("p1", "BTCUSDT", "BUY", 90000.0, 90100.0, 0.1, 9000.0, "OPEN"))
        con.execute("INSERT INTO paper_trades (trade_id, position_id, symbol, action, price, quantity, fee, pnl, timestamp) VALUES (?,?,?,?,?,?,?,?,?)", ("t1", "p1", "BTCUSDT", "OPEN_LONG", 90000.0, 0.1, 1.0, -1.0, 1_760_000_000_000))
        con.execute("INSERT INTO paper_portfolio (timestamp, equity, balance, margin_used, unrealized_pnl, realized_pnl_cum, total_fees_paid, open_positions_count) VALUES (?,?,?,?,?,?,?,?)", (1_760_000_000_000, 9500.0, 9500.0, 100.0, 0.0, -500.0, 1.0, 1))
        con.execute("INSERT INTO performance_snapshots (timestamp, equity, balance, net_pnl, net_pnl_pct, max_drawdown_pct, win_rate, profit_factor, total_trades, open_positions, total_fees) VALUES (?,?,?,?,?,?,?,?,?,?,?)", (1_760_000_000_000, 9500.0, 9500.0, -500.0, -5.0, 5.0, 0.0, 0.0, 1, 1, 1.0))
        con.execute("INSERT INTO agent_learning_memory (decision_id, timestamp, symbol, regime, consensus_direction, consensus_confidence, agent_signals_json, outcome) VALUES (?,?,?,?,?,?,?,?)", ("d1", 1_760_000_000_000, "BTCUSDT", "SIDEWAYS_RANGE", "BUY", 0.75, "[]", "LOSS"))
        con.commit()


def test_block31_reset_paper_trading_isolated_and_real_db_untouched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db1, db2 = tmp_path / "reset_arg.db", tmp_path / "reset_monkey.db"
    _seed_full_sim_db(db1); _seed_full_sim_db(db2)

    rpt.reset_simulation(initial_capital=12345.0, db_path=str(db1))
    monkeypatch.setattr(rpt, "DB_PATH", str(db2))
    rpt.reset_simulation(initial_capital=7777.0)

    for dbp, cap in ((db1, 12345.0), (db2, 7777.0)):
        with closing(sqlite3.connect(str(dbp), timeout=10.0)) as con:
            for tbl in ("paper_positions", "paper_trades", "performance_snapshots", "agent_learning_memory"):
                assert con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0] == 0
            assert con.execute("SELECT equity, balance FROM paper_portfolio").fetchall() == [(cap, cap)]
            assert [r[0] for r in con.execute("SELECT event_type FROM circuit_breaker_events").fetchall()] == ["MANUAL_RESET"]
            assert con.execute("SELECT state, is_rollback_active FROM circuit_breaker_state WHERE id=1").fetchone() == ("CLEAR", 0)
            assert con.execute("SELECT COUNT(*) FROM candles").fetchone()[0] == 1

    real_db_abs = os.path.abspath(str(REPO_ROOT / "datasets" / "market_cache.db"))
    with closing(sqlite3.connect(f"file:{real_db_abs}?mode=ro", uri=True, timeout=10.0)) as con:
        assert con.execute("SELECT state FROM circuit_breaker_state LIMIT 1").fetchone()[0] == "TRIPPED"
        assert con.execute("SELECT value FROM simulation_settings WHERE key='pilot_start_utc'").fetchone()[0] == "2026-11-20 13:15:34"


# --- Block 3.3: voice_commands.py, pair_scanner.py & flask_interface.py ---

def test_block33_voice_scanner_and_flask_opportunities(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert "63400" not in (REPO_ROOT / "voice_commands.py").read_text(encoding="utf-8")

    missing_db = tmp_path / "does_not_exist.db"
    res_missing = VoiceCommandDispatcher(db_path=str(missing_db))._handle_explain_latest()
    assert res_missing["status"] == "ERROR" and res_missing["data"] is None and not missing_db.exists()

    empty_db = tmp_path / "empty_voice.db"
    PaperTradingEngine(db_path=str(empty_db), restore=False); DataLoader(db_path=str(empty_db))
    res_empty = VoiceCommandDispatcher(db_path=str(empty_db))._handle_explain_latest()
    assert res_empty["status"] == "ERROR" and res_empty["data"] is None

    v_db = tmp_path / "voice_priority.db"
    DataLoader(db_path=str(v_db)); PaperTradingEngine(db_path=str(v_db), restore=False)
    with closing(sqlite3.connect(str(v_db), timeout=10.0)) as con:
        con.execute("INSERT INTO candles (symbol, timeframe, exchange, timestamp, open, high, low, close, volume, quote_volume) VALUES (?,?,?,?,?,?,?,?,?,?)", ("BTCUSDT", "1h", "binance", 1_760_000_000_000, 91000.0, 91500.0, 90500.0, 91234.0, 50.0, 4561700.0)); con.commit()
    res_c = VoiceCommandDispatcher(db_path=str(v_db))._handle_explain_latest()
    assert res_c["status"] == "SUCCESS" and res_c["data"]["direction"] == "HOLD" and "91,234.00" in res_c["response"]
    with closing(sqlite3.connect(str(v_db), timeout=10.0)) as con:
        con.execute("INSERT INTO paper_trades (trade_id, position_id, symbol, action, price, quantity, fee, pnl, timestamp, rationale) VALUES (?,?,?,?,?,?,?,?,?,?)", ("vt1", "vp1", "ETHUSDT", "OPEN_SHORT", 3210.0, 1.0, 0.5, 0.0, 1_760_000_050_000, "trade fallback")); con.commit()
    res_t = VoiceCommandDispatcher(db_path=str(v_db))._handle_explain_latest()
    assert res_t["status"] == "SUCCESS" and "ETHUSDT" in res_t["response"] and "3,210.00" in res_t["response"]
    with closing(sqlite3.connect(str(v_db), timeout=10.0)) as con:
        con.execute("INSERT INTO paper_positions (position_id, symbol, side, entry_price, current_price, quantity, notional, entry_timestamp, status) VALUES (?,?,?,?,?,?,?,?,?)", ("vp2", "SOLUSDT", "BUY", 222.5, 224.0, 2.0, 445.0, 1_760_000_100_000, "OPEN")); con.commit()
    res_p = VoiceCommandDispatcher(db_path=str(v_db))._handle_explain_latest()
    assert res_p["status"] == "SUCCESS" and "SOLUSDT" in res_p["response"] and "222.50" in res_p["response"]
    scan_db = tmp_path / "scanner.db"; DataLoader(db_path=str(scan_db))
    df_anom = _make_closed_ohlcv(n=96, tf_ms=MIN15_BAR_MS, base_px=100.0)
    df_anom.iloc[-15:, df_anom.columns.get_loc("high")] = df_anom.iloc[-15:]["close"] + 12.0
    df_anom.iloc[-15:, df_anom.columns.get_loc("low")] = df_anom.iloc[-15:]["close"] - 12.0
    df_anom.iloc[-1, df_anom.columns.get_loc("volume")] = 20_000.0
    with closing(sqlite3.connect(str(scan_db), timeout=10.0)) as con:
        con.executemany("INSERT INTO candles (symbol, timeframe, exchange, timestamp, open, high, low, close, volume, quote_volume) VALUES (?,?,?,?,?,?,?,?,?,?)", [("BTCUSDT", "15m", "binance", int(r.timestamp), float(r.open), float(r.high), float(r.low), float(r.close), float(r.volume), float(r.close * r.volume)) for r in df_anom.itertuples(index=False)]); con.commit()

    opps = PairScanner(db_path=str(scan_db)).scan_watchlist(["BTCUSDT"])
    assert len(opps) == 1 and opps[0].symbol == "BTCUSDT" and opps[0].relative_volatility >= 2.0

    fi._SCANNER_OPPS_CACHE.clear(); monkeypatch.setattr(fi, "DB_PATH", str(scan_db))
    client = fi.app.test_client()
    r_ok = client.get("/api/scanner/opportunities")
    assert r_ok.status_code == 200
    body_ok = r_ok.get_json()
    assert isinstance(body_ok, list) and len(body_ok) == 1 and body_ok[0]["symbol"] == "BTCUSDT"

    fi._SCANNER_OPPS_CACHE.clear()
    monkeypatch.setattr(PairScanner, "scan_watchlist", lambda self, *a, **kw: (_ for _ in ()).throw(RuntimeError("scanner_boom")))
    r_err = client.get("/api/scanner/opportunities")
    assert r_err.status_code == 500 and "scanner_boom" in (r_err.get_json() or {}).get("error", "")
