"""Wave S10-A Block 1 field validation probes (real agy shadow arbiter + .joblib rollback)."""
from __future__ import annotations

import argparse, asyncio, glob, hashlib, json, logging, math, os, shutil, sqlite3, sys, tempfile, time
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
import joblib, pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agents.base_agent import AgentSignal
from agents.tape_reading_agent import TapeReadingAgent
from agents.technical_agent import TechnicalAgent
import antigravity_cli_arbiter as aca, chatgpt_assistant as ca
from consensus_judge import ConsensusJudge
from core import TradingCore
from model_trainer import DEAD_ML_FEATURES, check_multiclass_anti_collapse_gate
from rollback_guard import DefensiveRiskPolicy, RollbackGuard
from scripts import microstructure_collector as mc
from scripts.run_paper_simulation import PaperTradingDaemon
from smart_trade import PaperTradingEngine

SWING_BAR_MS, TARGET_ARBITER_MODEL = 3_600_000, "gemini-4-hydrogen-low"
MODEL_PREFIXES: Tuple[str, ...] = ("lgbm_model_v1", "rf_model_v1", "lgbm_15m_v1", "rf_15m_v1")
DEFAULT_REPORT_PATH = REPO_ROOT / "datasets" / "reports" / "s10a_field_probes_20261214.json"


class FakeLoader:
    """Named FakeLoader so PaperTradingDaemon skips live DB enrichment and network sync."""
    def __init__(self, frames: Optional[Dict[Tuple[str, str], pd.DataFrame]] = None) -> None:
        self.frames: Dict[Tuple[str, str], pd.DataFrame] = dict(frames or {})

    async def get_candles(self, symbol: str, timeframe: str, limit: int = 400, exchange: str = "binance") -> pd.DataFrame:
        _ = exchange
        df = self.frames.get((symbol, timeframe))
        return df.tail(limit).copy() if df is not None else pd.DataFrame()


class _ListLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: List[Dict[str, Any]] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append({"logger": record.name, "level": record.levelname, "levelno": int(record.levelno), "message": record.getMessage()})


class _StubArbiterLLM:
    def __init__(self, direction: str, confidence: float = 0.91) -> None:
        self.enabled, self.direction, self.confidence = True, direction, confidence

    async def analyze_async(self, prompt: str) -> Dict[str, Any]:
        _ = prompt
        return {"direction": self.direction, "confidence": self.confidence, "rationale": f"stub_{self.direction.lower()}", "model": "stub-hold-guard", "fallback": False}


def _sha256_file(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot_live_model_hashes(models_dir: Optional[Path] = None) -> Dict[str, str]:
    mdir = models_dir or (REPO_ROOT / "models")
    return {prefix: _sha256_file(mdir / f"{prefix}.joblib") for prefix in MODEL_PREFIXES}


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{os.path.abspath(str(db_path))}?mode=ro", uri=True, timeout=10.0)
    con.row_factory = sqlite3.Row
    return con


@contextmanager
def _scoped_environ(overrides: Dict[str, str]) -> Iterator[None]:
    prev = {k: os.environ.get(k) for k in overrides}
    try:
        os.environ.update(overrides)
        yield
    finally:
        for k, old_v in prev.items():
            os.environ.pop(k, None) if old_v is None else os.environ.__setitem__(k, old_v)


def _votes_to_signals(raw_votes: Sequence[Any]) -> List[AgentSignal]:
    return [AgentSignal(str(it["agent_name"]), str(it.get("direction", "HOLD")).upper(), float(it.get("confidence", 0.5) or 0.5), float(it.get("weight", 1.0) or 1.0), str(it.get("rationale", "")), bool(it.get("is_veto", False)), dict(it.get("metrics") or {})) for it in raw_votes if isinstance(it, dict) and it.get("agent_name")]


def _load_real_discordant_bars(market_db_path: Path, target_count: int = 4, min_candles: int = 260) -> List[Dict[str, Any]]:
    now_ms = int(time.time() * 1000)
    judge = ConsensusJudge(min_consensus_threshold=0.30, llm_arbiter_mode="shadow", audit_hold_discordance=True, allow_hold_tiebreak=False)
    candidates: List[Dict[str, Any]] = []
    seen_bars: set[Tuple[str, int]] = set()

    with closing(_connect_ro(market_db_path)) as con:
        rows = con.execute(
            "SELECT cf_id, ts_ms, symbol, side, regime, reject_stage, agent_votes_json FROM counterfactual_ledger "
            "WHERE strategy = 'DIRECTIONAL' AND agent_votes_json IS NOT NULL AND agent_votes_json != '' ORDER BY ts_ms DESC LIMIT 2500"
        ).fetchall()
        for row in rows:
            try:
                votes = json.loads(str(row["agent_votes_json"]))
            except json.JSONDecodeError:
                continue
            if not isinstance(votes, list):
                continue
            signals = _votes_to_signals(votes)
            if len({s.direction for s in signals if s.direction in ("BUY", "SELL") and s.confidence >= 0.60}) < 2:
                continue
            sym, candle_ts = str(row["symbol"]), int(row["ts_ms"]) - SWING_BAR_MS
            bar_id = candle_ts // SWING_BAR_MS
            if candle_ts + SWING_BAR_MS > now_ms or (sym, bar_id) in seen_bars:
                continue
            base_dec = judge.judge_deterministic(signals, regime=row["regime"])
            if base_dec.is_vetoed:
                continue
            c_rows = con.execute(
                "SELECT timestamp, open, high, low, close, volume FROM candles "
                "WHERE symbol = ? AND timeframe = '1h' AND exchange = 'binance' AND timestamp <= ? ORDER BY timestamp DESC LIMIT 320",
                (sym, candle_ts),
            ).fetchall()
            if len(c_rows) < min_candles or int(c_rows[0]["timestamp"]) != candle_ts:
                continue
            seen_bars.add((sym, bar_id))
            df = pd.DataFrame([{"timestamp": int(r[0]), "open": float(r[1]), "high": float(r[2]), "low": float(r[3]), "close": float(r[4]), "volume": float(r[5])} for r in reversed(c_rows)])
            candidates.append({"cf_id": str(row["cf_id"]), "symbol": sym, "bar_id": int(bar_id), "candle_ts": int(candle_ts), "cf_ts_ms": int(row["ts_ms"]), "regime": str(row["regime"] or "SIDEWAYS_RANGE"), "reject_stage": str(row["reject_stage"] or ""), "base_direction": base_dec.direction, "base_confidence": float(base_dec.confidence), "candles_count": len(df), "votes": [s.to_dict() for s in signals], "signals": signals, "candles_df": df})
            if len(candidates) >= 24:
                break

    selected, used_keys, seen_syms = [], set(), set()
    for first_pass in (True, False):
        for item in candidates:
            key = (item["symbol"], item["bar_id"])
            if len(selected) < target_count and key not in used_keys and (not first_pass or item["symbol"] not in seen_syms):
                selected.append(item); used_keys.add(key); seen_syms.add(item["symbol"])
    if len(selected) < 3:
        raise RuntimeError(f"Expected >= 3 discordant DIRECTIONAL bars, found {len(selected)}")
    return selected


async def _verify_hold_non_invention_guard(hold_signals: List[AgentSignal], regime: str) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    for mode in ("shadow", "active"):
        judge = ConsensusJudge(min_consensus_threshold=0.30, llm_arbiter_mode=mode, audit_hold_discordance=True, allow_hold_tiebreak=False)
        for suggested in ("BUY", "SELL"):
            dec = await judge.judge_async(hold_signals, llm_assistant=_StubArbiterLLM(suggested), use_llm=True, regime=regime)
            ok = dec.direction == "HOLD" and dec.llm_arbitrated is False
            assert ok, f"HOLD tiebreak P0 guard violated for mode={mode}, llm={suggested}: {dec}"
            checks.append({"mode": mode, "llm_suggested": suggested, "final_direction": dec.direction, "llm_arbitrated": bool(dec.llm_arbitrated), "passed": ok})
    return {"passed": True, "cases": checks}


async def _verify_rate_limit_cooldown_60s() -> Dict[str, Any]:
    orig_run_async, orig_resolve, real_monotonic = ca.run_agy_arbiter_async, ca.resolve_agy_binary, time.monotonic
    offset, subproc_calls, should_fail = [0.0], [], [True]

    async def _sim_agy_async(binary: str, model_name: str, system_instruction: str, prompt: str, schema: Dict[str, Any], timeout_s: float, cwd: Optional[str] = None) -> Dict[str, Any]:
        _ = (binary, system_instruction, prompt, schema, timeout_s, cwd)
        subproc_calls.append(model_name)
        if should_fail[0]:
            return aca.parse_agy_json_envelope(json.dumps({"status": "ERROR", "error": "429 RESOURCE_EXHAUSTED"}), "", 1, model_name)
        return {"direction": "HOLD", "confidence": 0.73, "rationale": "Recuperado apos expirar cooldown de 60s."}

    try:
        ca.resolve_agy_binary = lambda cli_path=None: (cli_path or "/usr/bin/true")
        ca.run_agy_arbiter_async = _sim_agy_async
        time.monotonic = lambda: real_monotonic() + offset[0]
        assistant = ca.ChatGPTAssistant(enabled=True, provider="antigravity", model=TARGET_ARBITER_MODEL, fallback_models=(), timeout=25.0, rate_limit_cooldown_s=60.0)

        r1 = await assistant.analyze_async("probe rate limit trigger")
        assert r1 is not None and r1.get("fallback") is True and r1.get("error_kind") == "rate_limit"
        assert assistant._last_antigravity_rate_limit_mono is not None and len(subproc_calls) == 1

        r2 = await assistant.analyze_async("probe immediate retry during cooldown")
        immediate_extra = len(subproc_calls) - 1
        assert r2 is not None and r2.get("fallback") is True and r2.get("error_kind") == "rate_limit" and immediate_extra == 0

        should_fail[0] = False
        offset[0] += 61.0
        r3 = await assistant.analyze_async("probe post-cooldown resume")
        resumed_extra = len(subproc_calls) - 1
        assert r3 is not None and r3.get("fallback") is False and r3.get("error_kind") is None
        assert resumed_extra == 1 and assistant._last_antigravity_rate_limit_mono is None
        return {"passed": True, "cooldown_s": 60.0, "initial_error_kind": r1.get("error_kind"), "rate_limit_mono_recorded": True, "immediate_retry_extra_subproc_calls": immediate_extra, "post_61s_resumed_subproc_calls": resumed_extra, "post_61s_fallback": False, "rate_limit_mono_cleared_after_resume": True}
    finally:
        time.monotonic, ca.run_agy_arbiter_async, ca.resolve_agy_binary = real_monotonic, orig_run_async, orig_resolve


def run_shadow_arbiter_field_probe() -> Dict[str, Any]:
    """Probe 1A: Real agy CLI inside PaperTradingDaemon (LLM_ARBITER_MODE=shadow)."""
    bars = _load_real_discordant_bars(REPO_ROOT / "datasets" / "market_cache.db", target_count=4, min_candles=260)
    agy_bin = aca.resolve_agy_binary()
    if not agy_bin:
        raise RuntimeError("Antigravity CLI ('agy') binary not found in environment")

    async def _run_async() -> Dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="s10a_probe1a_") as tmp_str:
            tmp_dir = Path(tmp_str)
            tmp_market, tmp_micro = tmp_dir / "paper_market.db", tmp_dir / "microstructure.db"
            with closing(sqlite3.connect(str(tmp_micro), timeout=10.0)) as con:
                con.executescript(mc.SCHEMA)
                con.commit()

            captured_audits, agy_spy_calls, wrapper_calls = [], [], []
            active_case: Dict[str, Any] = {"bar": bars[0]}
            log_handler = _ListLogHandler()
            sim_logger, cons_logger = logging.getLogger("ia_trader.paper_simulation"), logging.getLogger("ia_trader.consensus")
            orig_run_agy_async = ca.run_agy_arbiter_async

            async def _spy_run_agy_async(*args: Any, **kwargs: Any) -> Dict[str, Any]:
                t_call = time.monotonic()
                res = await orig_run_agy_async(*args, **kwargs)
                agy_spy_calls.append({"model": str(args[1]) if len(args) > 1 else TARGET_ARBITER_MODEL, "duration_s": round(time.monotonic() - t_call, 4)})
                return res

            daemon: Optional[PaperTradingDaemon] = None
            sim_logger.addHandler(log_handler); cons_logger.addHandler(log_handler)
            ca.run_agy_arbiter_async = _spy_run_agy_async
            try:
                with _scoped_environ({"LLM_ARBITER_MODE": "shadow", "LLM_ARBITER_AUDIT_HOLD": "1", "LLM_ARBITER_LOOP_BUDGET_S": "30.0"}):
                    assistant = ca.ChatGPTAssistant(enabled=True, provider="antigravity", model=TARGET_ARBITER_MODEL, fallback_models=(), timeout=25.0, rate_limit_cooldown_s=60.0)
                    judge = ConsensusJudge(min_consensus_threshold=0.30, llm_arbiter_mode="shadow", audit_hold_discordance=True, allow_hold_tiebreak=False, shadow_callback=captured_audits.append)
                    core = TradingCore(llm_assistant=assistant)
                    core.consensus_judge = judge

                    async def _eval_wrapper(symbol: str, current_price: float, context: Dict[str, Any], **kw: Any) -> Dict[str, Any]:
                        _ = context
                        cur = active_case["bar"]
                        ts_val = int(kw.get("timestamp") or cur["candle_ts"])
                        wrapper_calls.append((symbol, ts_val // SWING_BAR_MS))
                        b_dir = str(cur["base_direction"])
                        b_conf = float(cur["base_confidence"]) if b_dir == "HOLD" else min(float(cur["base_confidence"]), 0.52)
                        return {"symbol": symbol, "timestamp": ts_val, "current_price": current_price, "regime": cur["regime"], "directional_signal": {"direction": b_dir, "confidence": b_conf, "is_vetoed": False, "contributing_agents": list(cur["votes"]), "metrics": {"regime": cur["regime"]}}}

                    core.evaluate_multi_strategy_async = _eval_wrapper  # type: ignore[method-assign]
                    fake_loader = FakeLoader()
                    daemon = PaperTradingDaemon(poll_interval_seconds=15, engine=PaperTradingEngine(db_path=str(tmp_market), restore=False, core=core), loader=fake_loader, tape_agent=TapeReadingAgent(db_path=str(tmp_micro)))

                    loop_timings: List[Dict[str, Any]] = []
                    t_wall_start = time.monotonic()
                    for item in bars:
                        active_case["bar"] = item
                        fake_loader.frames[(item["symbol"], "1h")] = item["candles_df"]
                        daemon.core_symbols = [item["symbol"]]
                        t0 = time.monotonic()
                        await daemon.evaluate_swing_opportunities()
                        dt = time.monotonic() - t0
                        assert dt < 2.5, f"Swing loop blocked for {dt:.3f}s on {item['symbol']}"
                        loop_timings.append({"symbol": item["symbol"], "bar_id": item["bar_id"], "candle_ts": item["candle_ts"], "loop_duration_s": round(dt, 4)})

                    if daemon._arbiter_shadow_tasks:
                        await asyncio.gather(*list(daemon._arbiter_shadow_tasks))
                    async_agy_wall_s = round(time.monotonic() - t_wall_start, 4)
                    assert len(agy_spy_calls) == len(bars) and 3 <= len(agy_spy_calls) <= 5

                    dedup_bar = bars[-1]
                    active_case["bar"] = dedup_bar
                    fake_loader.frames[(dedup_bar["symbol"], "1h")] = dedup_bar["candles_df"]
                    daemon.core_symbols = [dedup_bar["symbol"]]
                    daemon._directional_rejected_bars.pop((dedup_bar["symbol"], dedup_bar["bar_id"]), None)
                    before_subproc, before_wrap = len(agy_spy_calls), len(wrapper_calls)
                    t_dedup = time.monotonic()
                    await daemon.evaluate_swing_opportunities()
                    dedup_loop_s = round(time.monotonic() - t_dedup, 4)
                    if daemon._arbiter_shadow_tasks:
                        await asyncio.gather(*list(daemon._arbiter_shadow_tasks))
                    extra_subproc, extra_wrap = len(agy_spy_calls) - before_subproc, len(wrapper_calls) - before_wrap
                    assert extra_wrap == 1 and extra_subproc == 0

                    shadow_1h_logs = [r["message"] for r in log_handler.records if r["logger"] == "ia_trader.paper_simulation" and "[SHADOW ARBITER 1H]" in r["message"]]
                    consensus_shadow_logs = [r["message"] for r in log_handler.records if r["logger"] == "ia_trader.consensus" and "[SHADOW ARBITER]" in r["message"]]
                    err_logs = [r for r in log_handler.records if r["levelno"] >= logging.ERROR]
                    assert len(shadow_1h_logs) == len(bars) and len(consensus_shadow_logs) == len(bars)
                    assert len(err_logs) == 0 and len(captured_audits) == len(bars)
                    for aud in captured_audits:
                        conf = aud.get("llm_confidence")
                        assert aud.get("fallback") is False and aud.get("error_kind") is None
                        assert aud.get("llm_model") == TARGET_ARBITER_MODEL and aud.get("llm_direction") in ("BUY", "SELL", "HOLD")
                        assert isinstance(conf, float) and math.isfinite(conf) and 0.0 <= conf <= 1.0

                    hold_bar = next((b for b in bars if b["base_direction"] == "HOLD"), bars[0])
                    hold_guard_report = await _verify_hold_non_invention_guard(hold_bar["signals"], hold_bar["regime"])

                rate_limit_report = await _verify_rate_limit_cooldown_60s()
                max_loop_s = max(item["loop_duration_s"] for item in loop_timings)
                bar_keys = ("cf_id", "symbol", "bar_id", "candle_ts", "candles_count", "regime", "reject_stage", "base_direction")
                return {
                    "passed": True, "agy_binary": agy_bin, "target_model": TARGET_ARBITER_MODEL,
                    "loop_budget_note": "Scoped LLM_ARBITER_LOOP_BUDGET_S=30.0 (default 9.75s < ~10-12s real agy latency; main loop stays non-blocking in shadow).",
                    "bars_evaluated": [{k: b[k] for k in bar_keys} for b in bars],
                    "loop_timings": loop_timings, "max_loop_s": max_loop_s, "loop_non_blocking_under_15s": max_loop_s < 15.0,
                    "real_agy_subprocess_calls": len(agy_spy_calls), "agy_call_metrics": agy_spy_calls, "async_agy_total_wall_s": async_agy_wall_s,
                    "dedup_check": {"passed": True, "symbol": dedup_bar["symbol"], "bar_id": dedup_bar["bar_id"], "re_evaluated_by_daemon": True, "extra_agy_subprocess_calls": extra_subproc, "dedup_loop_duration_s": dedup_loop_s},
                    "telemetry_and_logs": {"passed": True, "shadow_arbiter_1h_log_count": len(shadow_1h_logs), "consensus_shadow_log_count": len(consensus_shadow_logs), "error_or_critical_log_count": len(err_logs), "shadow_1h_log_samples": shadow_1h_logs, "audits": captured_audits},
                    "p0_hold_non_invention_guard": hold_guard_report, "rate_limit_60s_cooldown": rate_limit_report,
                }
            finally:
                if daemon is not None:
                    daemon.request_shutdown()
                ca.run_agy_arbiter_async = orig_run_agy_async
                sim_logger.removeHandler(log_handler); cons_logger.removeHandler(log_handler)

    return asyncio.run(_run_async())


def _audit_real_archives_readonly(models_dir: Path, live_shas: Dict[str, str]) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Optional[Path]], Dict[str, Dict[str, Any]]]:
    audit_by_prefix, best_valid_path, live_meta = {}, {}, {}
    for prefix in MODEL_PREFIXES:
        bundle = joblib.load(models_dir / f"{prefix}.joblib")
        feats = list(bundle.get("feature_names") or bundle.get("features") or [])
        live_clean = DEAD_ML_FEATURES.isdisjoint(str(x) for x in feats)
        raw_mt = bundle.get("model_type")
        live_mt = str(raw_mt).lower() if raw_mt is not None else None
        live_meta[prefix] = {"feature_names": feats, "clean": live_clean, "model_type": live_mt}

        cands = sorted(glob.glob(str(models_dir / "archive" / f"{prefix}_*.joblib")), key=lambda p: (os.stat(p).st_mtime_ns, os.path.basename(p)), reverse=True)
        entries, chosen = [], None
        for cand_str in cands:
            ok, reason, c_sha = RollbackGuard._validate_archive_candidate(cand_str, prefix=prefix, live_sha=live_shas[prefix], live_valid=True, live_clean=live_clean, live_model_type=live_mt, require_schema_match=True, expected_calibration_schema=None, dead_features=DEAD_ML_FEATURES, anti_collapse_fn=check_multiclass_anti_collapse_gate)
            entries.append({"file": os.path.basename(cand_str), "valid": bool(ok), "reason": reason, "sha256": c_sha})
            if ok and chosen is None:
                chosen = Path(cand_str)
        audit_by_prefix[prefix], best_valid_path[prefix] = entries, chosen
    return audit_by_prefix, best_valid_path, live_meta


def run_joblib_rollback_field_probe() -> Dict[str, Any]:
    """Probe 1B: End-to-end .joblib rollback in isolated tmp_dir without touching live models."""
    live_models_dir = REPO_ROOT / "models"
    live_sha_before = _snapshot_live_model_hashes(live_models_dir)
    real_archive_audit, best_real_arch, live_meta = _audit_real_archives_readonly(live_models_dir, live_sha_before)

    with tempfile.TemporaryDirectory(prefix="s10a_probe1b_") as tmp_str:
        tmp_root = Path(tmp_str)
        tmp_models, tmp_arch = tmp_root / "models", tmp_root / "models" / "archive"
        tmp_arch.mkdir(parents=True, exist_ok=True)
        tmp_db, tmp_micro = tmp_root / "rollback_probe.db", tmp_root / "rollback_micro.db"
        with closing(sqlite3.connect(str(tmp_micro), timeout=10.0)) as con:
            con.executescript(mc.SCHEMA); con.commit()

        pre_rollback_sha, candidate_sources, expected_archive_sha, past_ts = {}, {}, {}, time.time() - 30.0
        for prefix in MODEL_PREFIXES:
            dst_live = tmp_models / f"{prefix}.joblib"
            shutil.copy2(live_models_dir / f"{prefix}.joblib", dst_live)
            os.utime(dst_live, (past_ts, past_ts))
            pre_sha = _sha256_file(dst_live)
            assert pre_sha == live_sha_before[prefix]
            pre_rollback_sha[prefix] = pre_sha

            real_cand = best_real_arch[prefix]
            if real_cand is not None:
                dst_cand = tmp_arch / real_cand.name
                shutil.copy2(real_cand, dst_cand)
                src_kind, note = "real_archive", f"Copied valid real archive {real_cand.name}"
            else:
                cloned = {**dict(joblib.load(dst_live)), "archive_probe_tag": f"s10a_valid_clone_{prefix}_20261214"}
                dst_cand = tmp_arch / f"{prefix}_20261214T183000Z.joblib"
                joblib.dump(cloned, dst_cand)
                src_kind = "cloned_live_bundle_with_archive_metadata"
                note = f"All real archives rejected ({sorted({e['reason'] for e in real_archive_audit[prefix]})}); saved valid cloned bundle with distinct archive_probe_tag."

            ok, reason, cand_sha = RollbackGuard._validate_archive_candidate(str(dst_cand), prefix=prefix, live_sha=pre_sha, live_valid=True, live_clean=bool(live_meta[prefix]["clean"]), live_model_type=live_meta[prefix]["model_type"], require_schema_match=True, expected_calibration_schema=None, dead_features=DEAD_ML_FEATURES, anti_collapse_fn=check_multiclass_anti_collapse_gate)
            assert ok and cand_sha != pre_sha, f"Archive candidate invalid for {prefix}: {reason}"
            expected_archive_sha[prefix] = cand_sha
            candidate_sources[prefix] = {"source": src_kind, "archive_file": dst_cand.name, "archive_sha256": cand_sha, "note": note}

        orig_1h_paths, orig_1h_inv = TechnicalAgent.__dict__["_get_model_dir_paths"], TechnicalAgent.__dict__["invalidate_default_model_cache"]
        orig_15m_paths, orig_os_replace = PaperTradingDaemon.__dict__["_scalp_ml15_paths"], os.replace
        inv_1h_count, on_rb_prefixes, os_replace_calls, rb_results = [0], [], [], []
        daemon: Optional[PaperTradingDaemon] = None

        def _spy_os_replace(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
            src_s, dst_s = os.fspath(src), os.fspath(dst)
            if str(tmp_models) in str(dst_s):
                os_replace_calls.append({"src": str(src_s), "dst": str(dst_s)})
            orig_os_replace(src, dst, *args, **kwargs)

        try:
            TechnicalAgent._get_model_dir_paths = classmethod(lambda cls: [str(tmp_models / "lgbm_model_v1.joblib"), str(tmp_models / "rf_model_v1.joblib")])  # type: ignore[method-assign]
            TechnicalAgent.invalidate_default_model_cache()
            TechnicalAgent.invalidate_default_model_cache = classmethod(lambda cls: (inv_1h_count.__setitem__(0, inv_1h_count[0] + 1), orig_1h_inv.__func__(cls))[1])  # type: ignore[method-assign]
            PaperTradingDaemon._scalp_ml15_paths = staticmethod(lambda: [str(tmp_models / "lgbm_15m_v1.joblib"), str(tmp_models / "rf_15m_v1.joblib")])  # type: ignore[method-assign]

            sample_feats = {str(c): 0.15 for c in (live_meta["lgbm_model_v1"]["feature_names"] + live_meta["lgbm_15m_v1"]["feature_names"])}
            tech_agent = TechnicalAgent(confidence_threshold=0.55)
            warm_sig_1h = tech_agent.evaluate({"features": sample_feats})
            sig_1h_before = TechnicalAgent._cached_model_signature
            assert TechnicalAgent._cached_default_model is not None and sig_1h_before is not None

            daemon = PaperTradingDaemon(
                engine=PaperTradingEngine(db_path=str(tmp_root / "daemon_15m.db"), restore=False),
                loader=FakeLoader(), tape_agent=TapeReadingAgent(db_path=str(tmp_micro)),
            )
            probs_15m_before, sig_15m_before = daemon._predict_scalp_ml15_probs(sample_feats), daemon._scalp_ml15_signature
            assert len(daemon._scalp_ml15_models) == 2 and probs_15m_before is not None

            def _on_rollback(prefixes: List[str]) -> None:
                on_rb_prefixes.append(list(prefixes))
                if daemon is not None and any("15m" in p for p in prefixes):
                    daemon.invalidate_scalp_ml15_cache()

            guard = RollbackGuard(db_path=str(tmp_db), rolling_window_min_trades=10, model_dir=str(tmp_models), on_model_rollback=_on_rollback)
            orig_rb_fn = guard.rollback_model_artifacts
            guard.rollback_model_artifacts = lambda *a, **k: (rb_results.append(orig_rb_fn(*a, **k)), rb_results[-1])[1]  # type: ignore[method-assign]
            os.replace = _spy_os_replace  # type: ignore[assignment]
            inv_1h_count[0] = 0

            status = guard.evaluate_telemetry({
                "current_streak_type": "LOSS", "current_streak_count": 2, "rolling_trades_count": 15, "rolling_win_rate": 20.0,
                "rolling_profit_factor": 0.40, "total_trades": 15, "win_rate": 20.0, "profit_factor": 0.40,
                "current_drawdown_pct": 6.0, "current_equity": 9400.0,
            })
            sig_1h_cleared = TechnicalAgent._cached_model_signature is None
            reloaded_sig_1h = tech_agent.evaluate({"features": sample_feats})
            sig_1h_after = TechnicalAgent._cached_model_signature
            probs_15m_after, sig_15m_after = daemon._predict_scalp_ml15_probs(sample_feats), daemon._scalp_ml15_signature

            assert status.is_rollback_active is True and isinstance(guard.get_risk_policy(), DefensiveRiskPolicy)
            assert "MODEL_ARTIFACT_ROLLBACK" in status.actions_taken and len(rb_results) == 1
            rb = rb_results[0]
            assert set(rb["rolled_back"]) == set(MODEL_PREFIXES) and len(os_replace_calls) >= 4

            post_rollback_sha: Dict[str, str] = {}
            quarantine_verification: Dict[str, Dict[str, Any]] = {}
            for prefix in MODEL_PREFIXES:
                post_sha = _sha256_file(tmp_models / f"{prefix}.joblib")
                q_path = Path(rb["quarantined"][prefix])
                q_sha = _sha256_file(q_path)
                assert q_sha == pre_rollback_sha[prefix] and post_sha == expected_archive_sha[prefix] and post_sha != pre_rollback_sha[prefix]
                post_rollback_sha[prefix] = post_sha
                quarantine_verification[prefix] = {"quarantine_file": q_path.name, "quarantine_sha256": q_sha, "matches_pre_rollback": True}

            assert inv_1h_count[0] >= 1 and sig_1h_cleared and sig_1h_after is not None and sig_1h_after != sig_1h_before
            assert len(on_rb_prefixes) == 1 and set(on_rb_prefixes[0]) == set(MODEL_PREFIXES)
            assert sig_15m_after != sig_15m_before and probs_15m_after is not None

            with closing(sqlite3.connect(str(tmp_db), timeout=10.0)) as con:
                con.row_factory = sqlite3.Row
                ev_rows = [dict(r) for r in con.execute("SELECT event_type, state, reason, actions_json FROM circuit_breaker_events ORDER BY id ASC").fetchall()]
            assert "MODEL_ARTIFACT_ROLLBACK" in {str(e["event_type"]) for e in ev_rows}
        finally:
            os.replace = orig_os_replace  # type: ignore[assignment]
            if daemon is not None:
                daemon.request_shutdown()
            TechnicalAgent._get_model_dir_paths = orig_1h_paths  # type: ignore[method-assign]
            TechnicalAgent.invalidate_default_model_cache = orig_1h_inv  # type: ignore[method-assign]
            PaperTradingDaemon._scalp_ml15_paths = orig_15m_paths  # type: ignore[method-assign]
            TechnicalAgent.invalidate_default_model_cache()

    live_sha_after = _snapshot_live_model_hashes(live_models_dir)
    assert live_sha_after == live_sha_before, "CRITICAL: Live models/*.joblib SHA-256 changed!"
    return {
        "passed": True, "rolled_back_prefixes": list(rb["rolled_back"]), "skipped": dict(rb["skipped"]),
        "os_replace_count": len(os_replace_calls), "os_replace_targets": [os.path.basename(c["dst"]) for c in os_replace_calls],
        "real_archive_audit": real_archive_audit, "tmp_archive_candidates": candidate_sources,
        "sha256_pre_rollback": pre_rollback_sha, "sha256_post_rollback": post_rollback_sha,
        "quarantine_verification": quarantine_verification,
        "cache_invalidation": {
            "technical_agent_1h_invalidate_calls": inv_1h_count[0], "technical_agent_1h_cleared_on_rollback": sig_1h_cleared,
            "technical_agent_1h_signature_updated": sig_1h_after != sig_1h_before,
            "technical_agent_1h_eval_directions": [warm_sig_1h.direction, reloaded_sig_1h.direction],
            "daemon_15m_callback_prefixes": on_rb_prefixes[0], "daemon_15m_signature_updated": sig_15m_after != sig_15m_before,
            "daemon_15m_probs_before": [round(probs_15m_before[0], 4), round(probs_15m_before[1], 4)],
            "daemon_15m_probs_after": [round(probs_15m_after[0], 4), round(probs_15m_after[1], 4)],
        },
        "sqlite_events": ev_rows, "live_models_sha256_before": live_sha_before,
        "live_models_sha256_after": live_sha_after, "live_models_byte_identical": True,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Wave S10-A Block 1 field validation probes.")
    parser.add_argument("--output", default=str(DEFAULT_REPORT_PATH), help="Output JSON report path.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    live_before = _snapshot_live_model_hashes()
    t0 = time.monotonic()
    probe_1a = run_shadow_arbiter_field_probe()
    probe_1b = run_joblib_rollback_field_probe()
    live_after = _snapshot_live_model_hashes()
    live_identical = live_before == live_after
    all_passed = bool(probe_1a.get("passed") and probe_1b.get("passed") and live_identical)

    report = {
        "wave": "S10-A", "block": "Block 1 — Field Probes (Shadow Arbiter agy CLI + .joblib Rollback)",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "total_duration_s": round(time.monotonic() - t0, 3),
        "all_passed": all_passed, "live_models_sha256_before": live_before, "live_models_sha256_after": live_after,
        "live_models_byte_identical": live_identical, "probe_1a_shadow_arbiter": probe_1a, "probe_1b_joblib_rollback": probe_1b,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"all_passed": all_passed, "report_path": str(out_path), "total_duration_s": report["total_duration_s"], "real_agy_calls": probe_1a["real_agy_subprocess_calls"], "max_loop_s": probe_1a["max_loop_s"], "rolled_back": probe_1b["rolled_back_prefixes"], "live_models_byte_identical": live_identical}))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
