"""Independent clean-room E2E & contract test suite for Wave S9-B (ML 1h, Rollback, Async Arbiter, WAL)."""
from __future__ import annotations

import asyncio, hashlib, json, os, sqlite3, subprocess, sys, threading, time
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib, numpy as np, pandas as pd, pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agents.active_position_manager import FLOW_INVERSION_REASON, FlowEarlyCutConfig, FlowThesisInversionManager
from agents.base_agent import AgentSignal
from agents.tape_reading_agent import TapeReadingAgent
from agents.technical_agent import TechnicalAgent
import antigravity_cli_arbiter as aca, chatgpt_assistant as ca, model_trainer as mt
from consensus_judge import ConsensusJudge
from core import TradingCore
from data.data_loader import DataLoader
from data.feature_engineering import FeatureEngineer
from data.live_context_enricher import LiveContextEnricher
from learning_tracker import LearningTracker, ModelEvolutionManager
from rollback_guard import DefensiveRiskPolicy, RollbackGuard
from scripts import microstructure_collector as mc
from scripts.run_paper_simulation import PaperTradingDaemon
from signal_generator import TradeSignal
from smart_trade import PaperTradingEngine

HOUR_MS, MIN15_MS, BASE_TS = 3_600_000, 900_000, 1_760_000_400_000
RAW_OOS_KEYS = frozenset({"y_true", "y_pred", "y_proba", "test_indices"})
EXPECTED_F0_33 = frozenset({
    "macd_line", "macd_signal", "macd_hist", "macd_diff", "dist_sma_20", "dist_ema_9",
    "dist_ema_21", "rsi_14", "stoch_k", "stoch_d", "rsi_overbought", "rsi_oversold",
    "atr_pct", "natr_14", "bb_width", "bb_pband", "vol_sma_ratio", "volume_zscore_20",
    "dist_vwap_pct", "returns", "log_returns", "volatility_20", "hl_spread",
    "liquidity_sweep_bull", "liquidity_sweep_bear", "dist_resistance_pct", "dist_support_pct",
    "inside_bullish_fvg", "inside_bearish_fvg", "inside_bullish_ob", "inside_bearish_ob",
    "at_bullish_poi", "at_bearish_poi",
})


class _DirectionalEstimator:
    """Picklable multiclass estimator with configurable directional sign."""

    def __init__(self, gain: float = 3.0, sign: float = 1.0, bias_buy: float = 0.0, bias_sell: float = 0.0):
        self.gain, self.sign, self.bias_buy, self.bias_sell = float(gain), float(sign), float(bias_buy), float(bias_sell)
        self.classes_ = np.array([0, 1, 2], dtype=int)

    def predict_proba(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        s = self.sign * self.gain * (arr[:, 0] if arr.ndim == 2 else arr)
        logits = np.column_stack([np.zeros_like(s), s + self.bias_buy, -s + self.bias_sell])
        exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return exp_l / np.sum(exp_l, axis=1, keepdims=True)


class FakeLoader:
    """Named FakeLoader so PaperTradingDaemon isolates from live DB enrichment & network."""

    def __init__(self, frames: Optional[Dict[Tuple[str, str], pd.DataFrame]] = None):
        self.frames = dict(frames or {})

    async def get_candles(self, symbol: str, timeframe: str, limit: int = 400, exchange: str = "binance") -> pd.DataFrame:
        df = self.frames.get((symbol, timeframe))
        return df.tail(limit).copy() if df is not None else pd.DataFrame()


def _sha256(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_ohlcv(n: int = 720, seed: int = 19, base_px: float = 100.0, tf_ms: int = HOUR_MS) -> pd.DataFrame:
    rng, ts = np.random.default_rng(seed), BASE_TS + np.arange(n, dtype=np.int64) * tf_ms
    o_a, h_a, l_a, c_a, v_a = (np.empty(n, dtype=np.float64) for _ in range(5))
    px = float(base_px)
    for i in range(n):
        ph, o = i % 72, px
        if ph < 24: c, wk, v = o * np.exp(0.0042 + float(rng.normal(0.0, 0.0005))), 0.0012, 2600.0 + float(rng.uniform(0, 400))
        elif ph < 48: c, wk, v = o * (1.0 + (0.0006 if ph % 2 == 0 else -0.0006) + float(rng.normal(0.0, 0.00015))), 0.0016, 900.0 + float(rng.uniform(0, 150))
        else: c, wk, v = o * np.exp(-0.0042 + float(rng.normal(0.0, 0.0005))), 0.0012, 2600.0 + float(rng.uniform(0, 400))
        o_a[i], c_a[i], h_a[i], l_a[i], v_a[i], px = o, c, max(o, c) * (1 + wk), min(o, c) * (1 - wk), v, c
    return pd.DataFrame({"timestamp": ts, "open": o_a, "high": h_a, "low": l_a, "close": c_a, "volume": v_a})


def _seed_market_db(db_path: Path, symbols: Tuple[str, ...], timeframes: Tuple[str, ...] = ("1h",), n: int = 720) -> Dict[Tuple[str, str], pd.DataFrame]:
    DataLoader(db_path=str(db_path))
    dfs: Dict[Tuple[str, str], pd.DataFrame] = {}
    with closing(sqlite3.connect(str(db_path), timeout=5.0)) as con:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("CREATE TABLE IF NOT EXISTS macro_daily_history (series_name TEXT, date_str TEXT, timestamp_ms INTEGER, value REAL, extra_info TEXT, PRIMARY KEY (series_name, date_str))")
        for tf in timeframes:
            tf_ms = HOUR_MS if tf == "1h" else MIN15_MS
            for idx, sym in enumerate(symbols):
                df = _make_ohlcv(n=n, seed=19 + idx * 17 + (0 if tf == "1h" else 3), base_px=100.0 * (idx + 1), tf_ms=tf_ms)
                dfs[(sym, tf)] = df
                con.executemany(
                    "INSERT OR REPLACE INTO candles (symbol, timeframe, exchange, timestamp, open, high, low, close, volume, quote_volume) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    [(sym, tf, "binance", int(r.timestamp), float(r.open), float(r.high), float(r.low), float(r.close), float(r.volume), float(r.close * r.volume)) for r in df.itertuples(index=False)],
                )
                con.execute("INSERT OR REPLACE INTO funding_rates (symbol, exchange, timestamp, funding_rate) VALUES (?,?,?,?)", (sym, "binance", int(df["timestamp"].iloc[-1]), 0.0001))
        con.commit()
    return dfs


def _seed_micro_db(micro_path: Path, symbol: str = "BTCUSDT", now_ms: Optional[int] = None, *, adverse_for_long: bool = True) -> None:
    with closing(sqlite3.connect(str(micro_path), timeout=5.0)) as con:
        con.executescript(mc.SCHEMA)
        if now_ms is not None:
            buy_n, sell_n = (10_000.0, 90_000.0) if adverse_for_long else (90_000.0, 10_000.0)
            bid_n, ask_n = (15_000.0, 85_000.0) if adverse_for_long else (85_000.0, 15_000.0)
            for m in range(1, 16):
                con.execute("INSERT OR REPLACE INTO tick_agg (minute_ms, symbol, buy_qty, sell_qty, buy_notional, sell_notional, n_trades, vwap, saturated) VALUES (?,?,?,?,?,?,?,?,0)",
                            (((now_ms // 60_000) - m) * 60_000, symbol, buy_n / 100.0, sell_n / 100.0, buy_n, sell_n, 120, 100.0))
            con.execute("INSERT OR REPLACE INTO book_features (ts_ms, symbol, mid, spread_bps, microprice_dev_bps, bid_sz1, ask_sz1, bid_n2, ask_n2, bid_n5, ask_n5, bid_n10, ask_n10, bid_n25, ask_n25, bid_n50, ask_n50, bid_n100, ask_n100) VALUES (?,?,100.0,1.2,0.1,50.0,50.0,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (now_ms - 5_000, symbol, bid_n, ask_n, bid_n, ask_n, bid_n, ask_n, bid_n, ask_n, bid_n, ask_n, bid_n, ask_n))
        con.commit()


def _discordant_sigs(*, base_hold: bool) -> List[AgentSignal]:
    if base_hold:
        return [AgentSignal("TechnicalAgent", "BUY", 0.85, 1.0, "bull"), AgentSignal("OrderFlowAgent", "SELL", 0.85, 1.0, "bear")]
    return [AgentSignal("TechnicalAgent", "BUY", 0.92, 1.5, "bull"), AgentSignal("OrderFlowAgent", "BUY", 0.85, 1.0, "flow"),
            AgentSignal("SentimentAgent", "SELL", 0.72, 0.7, "counter")]


def _make_bundle(model_type: str = "lgbm", sign: float = 1.0, features: Optional[List[str]] = None,
                 cal_schema: Optional[str] = "dir_eq_platt_v1", metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    fnames, b = (list(features) if features is not None else sorted(EXPECTED_F0_33)), (1.5 if sign > 0 else -1.5)
    return {
        "model": _DirectionalEstimator(gain=4.0, sign=sign, bias_buy=b, bias_sell=-b), "model_type": model_type,
        "feature_names": fnames, "features": fnames, "horizon": 5, "multiple_tp": 1.2, "multiple_sl": 1.2,
        "calibration_method": "platt" if cal_schema == "dir_eq_platt_v1" else "none", "calibration_schema": cal_schema,
        "metrics": metrics or {"log_loss": 0.92, "roc_auc_ovr": 0.64, "emitted_signals_accuracy": 0.58, "f1_macro": 0.54,
                               "class_precisions": {"class_1_precision": 0.56, "class_2_precision": 0.55}, "predicted_class_shares": {0: 0.40, 1: 0.30, 2: 0.30}},
    }


def _degraded_telemetry() -> Dict[str, Any]:
    return {"current_streak_type": "LOSS", "current_streak_count": 2, "rolling_trades_count": 15, "rolling_win_rate": 20.0, "rolling_profit_factor": 0.40, "total_trades": 15, "win_rate": 20.0, "profit_factor": 0.40, "current_drawdown_pct": 6.0, "current_equity": 9400.0}


# --- Contract 1: Arbiter Cascade, Shadow/Active HOLD Audit & Multi-Bar E2E ---


def test_c1_arbiter_failure_cascade_rate_limit_timeout_invalid_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert issubclass(aca.AntigravityRateLimitError, RuntimeError)
    assert "429" not in aca.ANTIGRAVITY_RATE_LIMIT_MARKERS
    assert all(
        m in aca.ANTIGRAVITY_RATE_LIMIT_MARKERS
        for m in ("resource_exhausted", "rate limit", "quota exceeded", "too many requests")
    )
    assert aca._looks_like_rate_limit_error("HTTP 429") and not aca._looks_like_rate_limit_error("ts=14290")
    for args, exc_cls in (
        (("", "Authentication required: unauthenticated", 1, "m1"), aca.AntigravityAuthError),
        ((json.dumps({"status": "ERROR", "error": "429 RESOURCE_EXHAUSTED"}), "", 1, "m1"), aca.AntigravityRateLimitError),
        (("", "quota exceeded: too many requests", 1, "m1"), aca.AntigravityRateLimitError),
        ((json.dumps({"status": "ERROR", "finished_reason": "print_timeout"}), "", 0, "m1"), TimeoutError),
        ((json.dumps({"status": "ERROR", "finished_reason": "timeout"}), "", 3, "m1"), TimeoutError),
        (("plain non-json garbage", "", 0, "m1"), ValueError),
    ):
        with pytest.raises(exc_cls):
            aca.parse_agy_json_envelope(*args)

    fake_bin = tmp_path / "agy"; fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8"); fake_bin.chmod(0o755)
    monkeypatch.setattr(ca, "resolve_agy_binary", lambda cli_path=None: str(fake_bin))
    clock, calls = [1000.0], []; monkeypatch.setattr(ca.time, "monotonic", lambda: clock[0])

    async def _rate_limited(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        calls.append(args[1])
        raise aca.AntigravityRateLimitError("HTTP 429 RESOURCE_EXHAUSTED")

    monkeypatch.setattr(ca, "run_agy_arbiter_async", _rate_limited)
    asst = ca.ChatGPTAssistant(enabled=True, provider="antigravity", cli_path=str(fake_bin), rate_limit_cooldown_s=60.0)
    r1 = asyncio.run(asst.analyze_async("conflict prompt"))
    assert r1 is not None and r1["fallback"] is True and r1.get("error_kind") == "rate_limit"
    assert len(calls) >= 2 and asst._last_antigravity_rate_limit_mono == pytest.approx(1000.0)

    before_cd, clock[0] = len(calls), 1015.0
    r2 = asyncio.run(asst.analyze_async("during cooldown"))
    assert r2 is not None and r2["fallback"] is True and r2.get("error_kind") == "rate_limit" and len(calls) == before_cd

    judge, sigs = ConsensusJudge(min_consensus_threshold=0.30, llm_arbiter_mode="active"), _discordant_sigs(base_hold=False)
    for err, expected_kind in ((TimeoutError("agy stalled"), "timeout"), (ValueError("non-json stdout"), "invalid_json")):
        clock[0] += 120.0

        async def _fail(*args: Any, _exc: Exception = err, **kwargs: Any) -> Dict[str, Any]:
            raise _exc

        monkeypatch.setattr(ca, "run_agy_arbiter_async", _fail)
        res = asyncio.run(asst.analyze_async("cascade probe"))
        assert res is not None and res["fallback"] is True and res.get("error_kind") == expected_kind
        dec = asyncio.run(judge.judge_async(sigs, llm_assistant=asst, use_llm=True))
        assert dec.direction == "BUY" and dec.llm_arbitrated is False


def test_c1_hold_discordance_shadow_active_and_daemon_15s_nonblocking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    llm_calls: List[str] = []

    class _StubLLM:
        def __init__(self, direction: str = "BUY", delay_s: float = 0.0):
            self.enabled, self.direction, self.delay_s = True, direction, delay_s

        async def analyze_async(self, prompt: str) -> Dict[str, Any]:
            llm_calls.append(prompt)
            if self.delay_s > 0:
                await asyncio.sleep(self.delay_s)
            return {"direction": self.direction, "confidence": 0.88, "rationale": "stub", "fallback": False}

    hold_sigs, buy_sigs = _discordant_sigs(base_hold=True), _discordant_sigs(base_hold=False)
    j_def = ConsensusJudge(min_consensus_threshold=0.30)
    assert j_def.audit_hold_discordance is False
    d0 = asyncio.run(j_def.judge_async(hold_sigs, llm_assistant=_StubLLM("BUY"), use_llm=True))
    assert d0.direction == "HOLD" and d0.llm_arbitrated is False and len(llm_calls) == 0

    sh_ev: List[Dict[str, Any]] = []
    j_sh = ConsensusJudge(min_consensus_threshold=0.30, llm_arbiter_mode="shadow", audit_hold_discordance=True, shadow_callback=sh_ev.append)
    assert asyncio.run(j_sh.judge_async(hold_sigs, llm_assistant=_StubLLM("BUY"), use_llm=True)).direction == "HOLD"
    d_bsh = asyncio.run(j_sh.judge_async(buy_sigs, llm_assistant=_StubLLM("SELL"), use_llm=True))
    assert d_bsh.direction == "BUY" and d_bsh.llm_arbitrated is False and len(sh_ev) == 2

    j_ac = ConsensusJudge(min_consensus_threshold=0.30, llm_arbiter_mode="active", audit_hold_discordance=True, allow_hold_tiebreak=False)
    d_ni = asyncio.run(j_ac.judge_async(hold_sigs, llm_assistant=_StubLLM("BUY"), use_llm=True))
    d_cf = asyncio.run(j_ac.judge_async(hold_sigs, llm_assistant=_StubLLM("HOLD"), use_llm=True))
    assert d_ni.direction == "HOLD" and d_ni.llm_arbitrated is False and d_cf.direction == "HOLD" and d_cf.llm_arbitrated is True

    db_path, micro_db = tmp_path / "daemon_arb.db", tmp_path / "daemon_micro.db"
    dfs = _seed_market_db(db_path, ("BTCUSDT",), timeframes=("1h",), n=260)
    _seed_micro_db(micro_db)
    df_1h = dfs[("BTCUSDT", "1h")].copy()
    df_1h["timestamp"] = df_1h["timestamp"] + ((int(time.time() * 1000) - 2 * HOUR_MS) - int(df_1h["timestamp"].iloc[-1]))
    active_calls: List[Dict[str, Any]] = []

    def _make_daemon(mode: str, llm: Any) -> PaperTradingDaemon:
        monkeypatch.setenv("LLM_ARBITER_MODE", mode); monkeypatch.setenv("LLM_ARBITER_AUDIT_HOLD", "1")
        core = TradingCore(llm_assistant=llm)
        core.consensus_judge = ConsensusJudge(min_consensus_threshold=0.30, llm_arbiter_mode=mode, audit_hold_discordance=True)

        async def _eval_multi(symbol: str, current_price: float, context: Dict[str, Any], **kw: Any) -> Dict[str, Any]:
            active_calls.append(dict(kw))
            return {"symbol": symbol, "timestamp": kw.get("timestamp", 0), "current_price": current_price,
                    "directional_signal": {"direction": "HOLD", "confidence": 0.50, "is_vetoed": False,
                                           "contributing_agents": [s.to_dict() for s in hold_sigs], "metrics": {"regime": "SIDEWAYS_RANGE"}}}

        core.evaluate_multi_strategy_async = _eval_multi  # type: ignore[method-assign]
        d = PaperTradingDaemon(engine=PaperTradingEngine(db_path=str(tmp_path / f"eng_{mode}.db"), restore=False, core=core),
                               loader=FakeLoader({("BTCUSDT", "1h"): df_1h}), tape_agent=TapeReadingAgent(db_path=str(micro_db)), poll_interval_seconds=15)
        d.core_symbols = ["BTCUSDT"]; return d

    async def _run_modes() -> Tuple[float, Optional[Dict[str, Any]], int]:
        llm_calls.clear(); d_sh = _make_daemon("shadow", _StubLLM("BUY", delay_s=0.35))
        t0 = time.monotonic(); await d_sh.evaluate_swing_opportunities(); elapsed = time.monotonic() - t0
        await d_sh.evaluate_swing_opportunities(); await asyncio.sleep(0.45)
        audit, dedup_n = getattr(d_sh, "_last_arbiter_shadow_audit", None), len(llm_calls); d_sh.request_shutdown()
        active_calls.clear(); d_ac = _make_daemon("active", _StubLLM("HOLD", delay_s=0.0))
        await d_ac.evaluate_swing_opportunities(); await d_ac.evaluate_swing_opportunities(); d_ac.request_shutdown()
        return elapsed, audit, dedup_n

    elapsed_s, shadow_audit, dedup_calls = asyncio.run(_run_modes())
    assert elapsed_s < 0.25 and dedup_calls == 1 and shadow_audit is not None
    assert len(active_calls) >= 1 and active_calls[0].get("use_llm") is True and active_calls[0].get("arbiter_mode") == "active"
    if len(active_calls) >= 2:
        assert active_calls[1].get("use_llm") is False


def test_c1_e2e_multibar_loop_enricher_core_engine_flow_cut_learning(tmp_path: Path) -> None:
    db_path, micro_db = tmp_path / "e2e_market.db", tmp_path / "e2e_micro.db"
    dfs = _seed_market_db(db_path, ("BTCUSDT",), timeframes=("1h",), n=320)
    df_feat = FeatureEngineer().compute_all_features(dfs[("BTCUSDT", "1h")], drop_na=True).reset_index(drop=True)
    b_idx = next(i for i in range(len(df_feat) - 40, len(df_feat) - 2) if abs(float(df_feat.iloc[i]["dist_vwap_pct"])) < 1.5)
    bar0, bar1 = df_feat.iloc[b_idx], df_feat.iloc[b_idx + 1]
    decision_ts0 = int(bar0["timestamp"]) + HOUR_MS
    _seed_micro_db(micro_db, "BTCUSDT", decision_ts0, adverse_for_long=False)

    engine, tracker = PaperTradingEngine(db_path=str(db_path), restore=False), LearningTracker(db_path=str(db_path))
    RollbackGuard(db_path=str(db_path)).set_day_baseline(engine.equity)
    enricher = LiveContextEnricher(str(db_path), str(micro_db))
    ctx0 = enricher.enrich("BTCUSDT", bar0, df_feat.iloc[:b_idx + 1], decision_ts0, timeframe="1h")
    assert enricher._enrich_error_count == 0 and "regime" in ctx0 and "close" in ctx0

    core = TradingCore(technical_agent=TechnicalAgent(model=_DirectionalEstimator(gain=0.0, bias_buy=4.0, bias_sell=-4.0), confidence_threshold=0.50), min_consensus_threshold=0.15)
    core.learning_tracker = tracker
    ctx0["features"], ctx0["regime"] = np.ones((1, 33), dtype=np.float64), "BULL_TREND"
    sig_dict = asyncio.run(core.evaluate_multi_strategy_async(
        symbol="BTCUSDT", current_price=float(bar0["close"]), context=ctx0, timestamp=decision_ts0, use_llm=False
    ))["directional_signal"]
    assert sig_dict["direction"] == "BUY" and not sig_dict["is_vetoed"]

    entry_px = float(bar0["close"])
    atr = max(float(bar0.get("atr_14", 0.0) or 0.0), entry_px * 0.015)
    sig = TradeSignal(symbol="BTCUSDT", direction="BUY", entry_price=entry_px, stop_loss=entry_px - 2.0 * atr, take_profit=entry_px + 3.0 * atr,
                      atr=atr, position_size=engine.paper_lot_usd, confidence=float(sig_dict["confidence"]), timestamp=decision_ts0, rationale="e2e_s9b", metrics={"regime": "BULL_TREND", "atr": atr})
    pos = engine.execute_directional_signal(sig, current_price=entry_px, timestamp=decision_ts0)
    assert pos is not None and pos.status == "OPEN"
    tracker.record_decision(f"dec_{pos.position_id}", "BTCUSDT", "BULL_TREND", "BUY", sig.confidence, sig_dict.get("contributing_agents", []), position_id=pos.position_id, timestamp=decision_ts0)

    mid_px = pos.entry_price - 0.35 * (pos.entry_price - pos.stop_loss)
    engine.update_market_tick("BTCUSDT", high=pos.entry_price * 1.001, low=mid_px, close=mid_px, timestamp=int(bar1["timestamp"]))
    assert engine.positions[pos.position_id].status == "OPEN"

    flow_mgr, t1, t2 = FlowThesisInversionManager(config=FlowEarlyCutConfig(), micro_db_path=str(micro_db)), pos.entry_timestamp + 360_000, pos.entry_timestamp + 425_000
    _seed_micro_db(micro_db, "BTCUSDT", t1, adverse_for_long=True)
    d1 = flow_mgr.evaluate_position(pos.position_id, "BTCUSDT", "LONG", pos.entry_price, pos.stop_loss, mid_px, pos.entry_timestamp, t1, strategy_type="DIRECTIONAL")
    _seed_micro_db(micro_db, "BTCUSDT", t2, adverse_for_long=True)
    d2 = flow_mgr.evaluate_position(pos.position_id, "BTCUSDT", "LONG", pos.entry_price, pos.stop_loss, mid_px, pos.entry_timestamp, t2, strategy_type="DIRECTIONAL")
    assert d1.should_cut is False and d1.reason == "confirming_adverse_flow" and d2.should_cut is True and d2.reason == FLOW_INVERSION_REASON

    trade = engine.close_position(pos.position_id, exit_price=mid_px, timestamp=t2, reason=FLOW_INVERSION_REASON)
    assert trade is not None and trade.fee > 0.0 and trade.pnl < 0.0
    tracker.update_trade_outcome(pos.position_id, pnl=float(trade.pnl))
    with closing(sqlite3.connect(str(db_path), timeout=5.0)) as con:
        mem = con.execute("SELECT outcome, realized_pnl FROM agent_learning_memory WHERE position_id = ?", (pos.position_id,)).fetchone()
        t_cnt = con.execute("SELECT COUNT(*) FROM paper_trades WHERE position_id = ?", (pos.position_id,)).fetchone()[0]
    assert mem is not None and mem[0] == "LOSS" and float(mem[1]) == pytest.approx(float(trade.pnl)) and t_cnt >= 2


# --- Contract 2: Real Retrain Subprocess (1h & 15m), Hot-Reload & RollbackGuard ---


@pytest.mark.parametrize("mode,suffix", [("1h", "model_v1"), ("15m", "15m_v1")])
def test_c2_real_retrain_subprocess_1h_and_15m_clean_json_and_bundles(tmp_path: Path, mode: str, suffix: str) -> None:
    db_path, model_dir = tmp_path / f"retrain_{mode}.db", tmp_path / f"models_{mode}"
    model_dir.mkdir(parents=True, exist_ok=True)
    _seed_market_db(db_path, ("BTCUSDT", "ETHUSDT"), timeframes=(mode,), n=680)
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "ml_retrain_worker.py"), "--mode", mode,
         "--db-path", str(db_path), "--model-dir", str(model_dir), "--calibration", "platt", "--models", "lgbm,rf"],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1, f"Expected 1-line JSON stdout, got: {proc.stdout!r}"
    payload = json.loads(lines[0])
    assert payload["ok"] is True and payload["mode"] == mode and payload[f"promoted_{mode}"] is True
    for mtype in ("lgbm", "rf"):
        bpath = model_dir / f"{mtype}_{suffix}.joblib"
        assert bpath.is_file()
        bundle = mt.ModelTrainer.load_model(str(bpath))
        fnames = list(bundle["feature_names"])
        assert len(fnames) == 33 and set(fnames) == EXPECTED_F0_33 and mt.DEAD_ML_FEATURES.isdisjoint(fnames)
        assert "funding_rate" not in fnames and "funding_zscore" not in fnames and bundle.get("calibration_schema") == "dir_eq_platt_v1"
        assert RAW_OOS_KEYS.isdisjoint(bundle.keys()) and RAW_OOS_KEYS.isdisjoint((bundle.get("metrics") or {}).keys())


def test_c2_hot_reload_technical_agent_1h_and_daemon_15m(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p_1h, p_15m, micro_db = tmp_path / "lgbm_model_v1.joblib", tmp_path / "lgbm_15m_v1.joblib", tmp_path / "hr_micro.db"
    for target in (p_1h, p_15m):
        joblib.dump(_make_bundle("lgbm", sign=1.0), target)
    _seed_micro_db(micro_db)
    monkeypatch.setattr(TechnicalAgent, "_get_model_dir_paths", classmethod(lambda cls: [str(p_1h)]))
    monkeypatch.setattr(PaperTradingDaemon, "_scalp_ml15_paths", staticmethod(lambda: [str(p_15m)]))
    TechnicalAgent.invalidate_default_model_cache()
    try:
        agent = TechnicalAgent(confidence_threshold=0.50)
        daemon = PaperTradingDaemon(engine=PaperTradingEngine(db_path=str(tmp_path / "hr_paper.db"), restore=False),
                                    loader=FakeLoader(), tape_agent=TapeReadingAgent(db_path=str(micro_db)))
        row = {k: 1.0 for k in sorted(EXPECTED_F0_33)}
        sig_v1, probs_v1 = agent.evaluate({"features": row}), daemon._predict_scalp_ml15_probs(row)
        assert sig_v1.direction == "BUY" and probs_v1 is not None and probs_v1[0] > probs_v1[1]
        for target in (p_1h, p_15m):
            tmp_f = target.with_suffix(".tmp"); joblib.dump(_make_bundle("lgbm", sign=-1.0), tmp_f); os.replace(tmp_f, target)
            st = os.stat(target); os.utime(target, (st.st_atime + 5.0, st.st_mtime + 5.0))
        sig_v2, probs_v2 = agent.evaluate({"features": row}), daemon._predict_scalp_ml15_probs(row)
        assert sig_v2.direction == "SELL" and probs_v2 is not None and probs_v2[1] > probs_v2[0]
    finally:
        TechnicalAgent.invalidate_default_model_cache()


def test_c2_rollback_guard_joblib_rollback_quarantine_validation_and_default_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    guard_plain = RollbackGuard(db_path=str(tmp_path / "plain_rg.db"), rolling_window_min_trades=10)
    st_plain = guard_plain.evaluate_telemetry(_degraded_telemetry())
    assert guard_plain.model_rollback_enabled is False and st_plain.is_rollback_active is True
    assert isinstance(guard_plain.get_risk_policy(), DefensiveRiskPolicy) and "MODEL_ARTIFACT_ROLLBACK" not in st_plain.actions_taken

    mdir, adir = tmp_path / "rg_models", tmp_path / "rg_models" / "archive"
    adir.mkdir(parents=True, exist_ok=True)
    live_1h, live_15m = mdir / "lgbm_model_v1.joblib", mdir / "lgbm_15m_v1.joblib"
    joblib.dump(_make_bundle("lgbm", sign=-1.0), live_1h); joblib.dump(_make_bundle("lgbm", sign=-1.0), live_15m)
    sha_live_1h, sha_live_15m = _sha256(live_1h), _sha256(live_15m)
    valid_1h, valid_15m = adir / "lgbm_model_v1_20261214T100000Z.joblib", adir / "lgbm_15m_v1_20261214T100000Z.joblib"
    joblib.dump(_make_bundle("lgbm", sign=1.0), valid_1h); joblib.dump(_make_bundle("lgbm", sign=1.0), valid_15m)
    joblib.dump(_make_bundle("rf", sign=1.0, features=sorted(EXPECTED_F0_33) + ["macro_cpi"]), adir / "lgbm_model_v1_20261214T103000Z.joblib")
    (adir / "lgbm_model_v1_20261214T110000Z.joblib").write_bytes(b"corrupted-not-a-joblib")
    sha_arc_1h, sha_arc_15m = _sha256(valid_1h), _sha256(valid_15m)

    inv_calls, cb_prefixes, orig_inv = [], [], TechnicalAgent.invalidate_default_model_cache
    monkeypatch.setattr(TechnicalAgent, "invalidate_default_model_cache", classmethod(lambda cls: (inv_calls.append(1), orig_inv())[1]))
    db_rb = tmp_path / "rb_models.db"
    guard = RollbackGuard(db_path=str(db_rb), rolling_window_min_trades=10, model_dir=str(mdir), on_model_rollback=cb_prefixes.append)
    status = guard.evaluate_telemetry(_degraded_telemetry())
    assert status.is_rollback_active is True and "MODEL_ARTIFACT_ROLLBACK" in status.actions_taken
    assert _sha256(live_1h) == sha_arc_1h and _sha256(live_15m) == sha_arc_15m
    q_1h, q_15m = list((adir / "quarantine").glob("lgbm_model_v1_degraded_*.joblib")), list((adir / "quarantine").glob("lgbm_15m_v1_degraded_*.joblib"))
    assert len(q_1h) == 1 and _sha256(q_1h[0]) == sha_live_1h and len(q_15m) == 1 and _sha256(q_15m[0]) == sha_live_15m
    assert len(inv_calls) >= 1 and cb_prefixes and set(cb_prefixes[0]) == {"lgbm_model_v1", "lgbm_15m_v1"}
    with closing(sqlite3.connect(str(db_rb), timeout=5.0)) as con:
        assert "MODEL_ARTIFACT_ROLLBACK" in {r[0] for r in con.execute("SELECT event_type FROM circuit_breaker_events").fetchall()}

    mdir2 = tmp_path / "rg_reject"
    (mdir2 / "archive").mkdir(parents=True, exist_ok=True)
    joblib.dump(_make_bundle("lgbm", sign=-1.0), mdir2 / "lgbm_model_v1.joblib")
    joblib.dump(_make_bundle("lgbm", sign=1.0, metrics={"predicted_class_shares": {0: 0.99, 1: 0.01, 2: 0.0}}), mdir2 / "archive" / "lgbm_model_v1_20261214T120000Z.joblib")
    joblib.dump(_make_bundle("lgbm", sign=1.0, cal_schema="legacy_none"), mdir2 / "archive" / "lgbm_model_v1_20261214T115900Z.joblib")
    res_rej = guard.rollback_model_artifacts(model_dir=str(mdir2), expected_calibration_schema="dir_eq_platt_v1")
    assert res_rej["rolled_back"] == [] and "lgbm_model_v1" in res_rej["skipped"]


# --- Contract 3: 1h Anti-Collapse, champ_incompatible Recovery & SKIPPED_V2_GUARD ---


def test_c3_1h_anti_collapse_champ_incompatible_and_v2_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path, mdir = tmp_path / "evo_1h.db", tmp_path / "evo_models"
    mdir.mkdir(parents=True, exist_ok=True)
    _seed_market_db(db_path, ("BTCUSDT", "ETHUSDT"), timeframes=("1h",), n=720)
    legacy_45 = sorted(EXPECTED_F0_33) + sorted(mt.DEAD_ML_FEATURES) + sorted(mt.F0_TECH_NON_STATIONARY_EXTRA)
    assert len(legacy_45) == 45
    champ_path = mdir / "lgbm_model_v1.joblib"
    joblib.dump(_make_bundle("lgbm", sign=1.0, features=legacy_45, cal_schema=None), champ_path)
    legacy_sha, mgr, real_wf = _sha256(champ_path), ModelEvolutionManager(db_path=str(db_path), model_dir=str(mdir)), mt.ModelTrainer.train_walk_forward

    monkeypatch.setattr(mt.ModelTrainer, "train_walk_forward", lambda self, *a, **k: {
        "log_loss": 0.40, "roc_auc_ovr": 0.85, "emitted_signals_accuracy": 0.90, "global_accuracy": 0.90,
        "predicted_class_shares": {0: 0.99, 1: 0.01, 2: 0.0}, "y_true": [0], "y_pred": [0], "y_proba": [[0.9, 0.05, 0.05]], "test_indices": [0],
    })
    r_col = mgr.run_retraining_cycle(symbol="BTCUSDT", symbols=("BTCUSDT", "ETHUSDT"), timeframe="1h", model_type="lgbm")
    assert r_col["status"] == "RETAINED" and r_col.get("anti_collapse_passed") is False
    assert "ANTI-COLLAPSE" in str(r_col.get("rationale", "")).upper() and _sha256(champ_path) == legacy_sha

    monkeypatch.setattr(mt.ModelTrainer, "train_walk_forward", real_wf)
    r_rec = mgr.run_retraining_cycle(symbol="BTCUSDT", symbols=("BTCUSDT", "ETHUSDT"), timeframe="1h", model_type="lgbm", calibration_method="platt")
    assert r_rec["status"] == "PROMOTED" and r_rec.get("anti_collapse_passed") is True
    assert r_rec.get("recovery_reason") and r_rec.get("features_count") == 33 and len(list((mdir / "archive").glob("lgbm_model_v1_*.joblib"))) >= 1
    new_b = mt.ModelTrainer.load_model(str(champ_path))
    assert len(new_b["feature_names"]) == 33 and set(new_b["feature_names"]) == EXPECTED_F0_33 and new_b.get("calibration_schema") == "dir_eq_platt_v1"
    assert RAW_OOS_KEYS.isdisjoint(new_b.keys()) and RAW_OOS_KEYS.isdisjoint((new_b.get("metrics") or {}).keys())

    for pipe in ("ml_features_v2", "ml_features_v3"):
        joblib.dump({**_make_bundle("lgbm", sign=1.0), "feature_pipeline": pipe}, champ_path)
        v_sha = _sha256(champ_path)
        assert mgr.run_retraining_cycle(symbol="BTCUSDT", symbols=("BTCUSDT",), timeframe="1h", model_type="lgbm")["status"] == "SKIPPED_V2_GUARD"
        assert _sha256(champ_path) == v_sha


# --- Contract 4: Concurrent WAL SQLite Busy Stress ---


def test_c4_concurrent_wal_writers_readers_under_begin_immediate_lock(tmp_path: Path) -> None:
    db_path, micro_db = tmp_path / "wal_stress.db", tmp_path / "wal_micro.db"
    dfs = _seed_market_db(db_path, ("BTCUSDT",), timeframes=("1h",), n=240)
    df_feat = FeatureEngineer().compute_all_features(dfs[("BTCUSDT", "1h")], drop_na=True).reset_index(drop=True)
    latest, now_ms = df_feat.iloc[-1], int(df_feat.iloc[-1]["timestamp"]) + HOUR_MS
    _seed_micro_db(micro_db, "BTCUSDT", now_ms, adverse_for_long=False)

    engine, tracker = PaperTradingEngine(db_path=str(db_path), restore=False), LearningTracker(db_path=str(db_path))
    guard, enricher = RollbackGuard(db_path=str(db_path)), LiveContextEnricher(str(db_path), str(micro_db))
    guard.set_day_baseline(engine.equity)
    barrier, errors, err_lock = threading.Barrier(5), [], threading.Lock()

    def _run_worker(name: str, fn: Any) -> None:
        try: barrier.wait(timeout=5.0); fn()
        except Exception as exc:
            with err_lock: errors.append((name, exc))

    def _lock_holder() -> None:
        for i in range(2):
            with closing(sqlite3.connect(str(db_path), timeout=5.0, isolation_level=None)) as con:
                con.execute("PRAGMA busy_timeout=5000"); con.execute("BEGIN IMMEDIATE")
                try:
                    con.execute("INSERT OR REPLACE INTO funding_rates (symbol, exchange, timestamp, funding_rate) VALUES (?,?,?,?)", ("BTCUSDT", "binance", now_ms + i * 1000, 0.0001))
                    time.sleep(0.15); con.execute("COMMIT")
                except Exception:
                    con.execute("ROLLBACK"); raise
            time.sleep(0.03)

    def _engine_writer() -> None:
        px = float(latest["close"])
        for i in range(4):
            ts = now_ms + i * HOUR_MS
            pos = engine.execute_directional_signal(TradeSignal(symbol="BTCUSDT", direction="BUY", entry_price=px, stop_loss=px * 0.97, take_profit=px * 1.05, atr=px * 0.015, position_size=100.0, confidence=0.80, timestamp=ts, rationale="wal"), current_price=px, timestamp=ts)
            if pos is not None:
                engine.update_market_tick("BTCUSDT", high=px * 1.005, low=px * 0.995, close=px * 1.002, timestamp=ts + 60_000)
                engine.close_position(pos.position_id, exit_price=px * 1.002, timestamp=ts + 120_000, reason="MANUAL_CLOSE")

    def _tracker_writer() -> None:
        for i in range(6):
            tracker.record_decision(f"wal_dec_{i}", "BTCUSDT", "BULL_TREND", "BUY", 0.78, [], position_id=f"wal_pos_{i}", timestamp=now_ms + i)
            tracker.update_trade_outcome(f"wal_pos_{i}", pnl=12.5 if i % 2 == 0 else -5.0)

    def _guard_writer() -> None:
        for i in range(6):
            guard.set_day_baseline(10000.0 - i * 10.0)
            guard.evaluate_telemetry({"current_streak_type": "WIN", "current_streak_count": 1, "rolling_trades_count": 5, "current_drawdown_pct": 1.0, "current_equity": 10000.0})

    def _enricher_reader() -> None:
        for i in range(10): assert "close" in enricher.enrich("BTCUSDT", latest, df_feat, now_ms + i * 1000, timeframe="1h")

    threads = [threading.Thread(target=_run_worker, args=a) for a in (("lock_holder", _lock_holder), ("engine", _engine_writer), ("tracker", _tracker_writer), ("guard", _guard_writer), ("enricher", _enricher_reader))]
    for t in threads: t.start()
    for t in threads:
        t.join(timeout=20.0); assert not t.is_alive(), "Concurrent WAL worker hung"
    assert errors == [] and enricher._enrich_error_count == 0
    for check_db in (db_path, micro_db):
        with closing(sqlite3.connect(str(check_db), timeout=5.0)) as con: assert con.execute("PRAGMA quick_check").fetchall() == [("ok",)]
