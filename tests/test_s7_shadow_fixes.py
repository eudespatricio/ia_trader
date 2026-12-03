"""Independent behavioral pytest suite for Patch S7 shadow fixes (GP dedup, CF regime, flow-cut lock snapshot)."""
from __future__ import annotations

import asyncio, json, logging, math, os, sqlite3, sys, threading, uuid
from contextlib import closing
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agents.regime_classifier import MarketRegimeClassifier  # noqa: E402
from agents.tape_reading_agent import TapeReadingAgent  # noqa: E402
from scripts import microstructure_collector as mc  # noqa: E402
from scripts import run_paper_simulation as rps  # noqa: E402
from scripts.run_paper_simulation import PaperTradingDaemon  # noqa: E402
from signal_generator import TradeSignal  # noqa: E402
from smart_trade import PaperTradingEngine  # noqa: E402

GP_BAR_MS, HOUR_MS = rps.GP_BAR_MS, 3_600_000
NOM_MS = 1_760_000_100_000
EXPECTED_CLOSED_BAR_ID = (NOM_MS // GP_BAR_MS) - 1
CLOSED_BAR_TS = EXPECTED_CLOSED_BAR_ID * GP_BAR_MS
def _run(coro): return asyncio.run(coro)
def _pot(sym: str = "ALTUSDT", direction: str = "BUY", **kw: Any) -> Dict[str, Any]:
    return {"symbol": sym, "setup_type": "SWING_BREAKOUT", "direction": direction, "volume_24h_usd": 80e6, **kw}

class _StubLoader:
    """Non-'FakeLoader' loader so `stale_bar_max_age_ms` defaults to `GP_STALE_BAR_MAX_AGE_MS` (120_000)."""
    def __init__(self, data_by_key: Optional[Dict[Tuple[str, str], pd.DataFrame]] = None):
        self.data_by_key: Dict[Tuple[str, str], pd.DataFrame] = dict(data_by_key or {})
        self.calls: List[Tuple[str, str, str]] = []

    async def get_candles(self, symbol: str, timeframe: str, limit: int = 400, exchange: str = "binance") -> pd.DataFrame:
        self.calls.append((str(symbol), str(timeframe), str(exchange)))
        df = self.data_by_key.get((str(symbol), str(timeframe)))
        return df.copy() if df is not None else pd.DataFrame()

    def count_calls(self, symbol: str, timeframe: str = "5m") -> int:
        return sum(1 for sym, tf, _ in self.calls if sym == symbol and tf == timeframe)

class FakeLoader(_StubLoader):
    """Named 'FakeLoader' to exercise legacy `stale_bar_max_age_ms == 0` default."""

class _StubScanner:
    def __init__(self, pots: Optional[List[Dict[str, Any]]] = None): self.pots = list(pots or [])
    async def scan_market(self, force_refresh: bool = False) -> Dict[str, Any]:
        return {"top_swings": list(self.pots), "top_scalps": [], "all_pots": list(self.pots)}

def _init_micro_db(path: str) -> str:
    with closing(sqlite3.connect(path)) as con:
        con.executescript(mc.SCHEMA); con.commit()
    return path

def _seed_btc_bullish_cvd_micro_db(path: str, now_ms: int, *, alt_symbol: str = "ALTUSDT", btc_buy: float = 20_000_000.0, btc_sell: float = 1_700_000.0) -> str:
    _init_micro_db(path)
    m_floor = (int(now_ms) // 60_000) * 60_000
    with closing(sqlite3.connect(path)) as con:
        for k in range(1, 5):
            con.execute("INSERT INTO tick_agg VALUES (?,?,?,?,?,?,?,?,0)", (m_floor - k * 60_000, "BTCUSDT", 10.0, 5.0, btc_buy / 4.0, btc_sell / 4.0, 50, 60000.0))
            con.execute("INSERT INTO tick_agg VALUES (?,?,?,?,?,?,?,?,0)", (m_floor - k * 60_000, alt_symbol, 20.0, 80.0, 200_000.0, 800_000.0, 50, 97.8))
        con.execute("INSERT INTO book_features VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (now_ms - 5_000, alt_symbol, 97.8, 1.5, 0.0, 10.0, 10.0, *(50.0,) * 12))
        con.execute("INSERT INTO derivs VALUES (?,?,?,?,?,?,?,?)", (now_ms - 10_000, alt_symbol, -0.0005, 1e6, 97.8, 97.8, 97.8, 1e8))
        con.commit()
    return path

def _gp_trigger_df(ts_last: int, *, side: str = "BUY", n_bars: int = 210, rsi: Optional[float] = None, trigger: bool = True) -> pd.DataFrame:
    start = ts_last - (n_bars - 1) * GP_BAR_MS
    rows = [{"timestamp": start + i * GP_BAR_MS, "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0, "volume": 500.0,
             "atr_14": 1.0, "sma_200": 98.0, "volume_zscore_20": 0.1, "rsi_14": 52.0 if rsi is None else float(rsi), "dist_vwap_pct": 0.0} for i in range(n_bars)]
    if trigger:
        b = (side == "BUY")
        rows[-1].update(high=102.5 if b else 100.5, low=99.5 if b else 97.5, close=102.2 if b else 97.8, volume=2500.0, atr_14=2.0,
                        sma_200=98.0 if b else 102.0, volume_zscore_20=2.0, rsi_14=(58.0 if b else 42.0) if rsi is None else float(rsi), dist_vwap_pct=3.5 if b else -3.5)
    return pd.DataFrame(rows)

def _btc_1h_macro_df(ts_ref: int, *, bullish: bool, n_bars: int = 210) -> pd.DataFrame:
    end_1h = ((ts_ref // HOUR_MS) - 1) * HOUR_MS
    start = end_1h - (n_bars - 1) * HOUR_MS
    closes = [100.0] * (n_bars - 1) + ([105.0] if bullish else [95.0])
    return pd.DataFrame({"timestamp": [start + i * HOUR_MS for i in range(n_bars)], "open": closes,
                         "high": [c + 0.5 for c in closes], "low": [c - 0.5 for c in closes], "close": closes, "volume": [1000.0] * n_bars})

def _make_daemon(
    workdir, monkeypatch, *, loader: Optional[_StubLoader] = None, pots: Optional[List[Dict[str, Any]]] = None,
    micro_db: Optional[str] = None, enforce_gp_timing_guards: bool = False, enforce_gp_btc_macro: bool = False,
    enable_flow_early_cut: bool = False, pass_through_features: bool = True,
) -> PaperTradingDaemon:
    monkeypatch.setattr(PaperTradingDaemon, "_scalp_ml15_paths", staticmethod(lambda: []))
    os.makedirs(workdir, exist_ok=True)
    eff_micro = micro_db or _init_micro_db(str(workdir / "micro.db"))
    eng = PaperTradingEngine(db_path=str(workdir / "paper.db"), restore=False, core=SimpleNamespace(llm_assistant=None, consensus_judge=None))
    d = PaperTradingDaemon(
        engine=eng, loader=loader if loader is not None else _StubLoader(), golden_pot_agent=_StubScanner(pots),
        tape_agent=TapeReadingAgent(db_path=eff_micro), enable_realtime_monitor=False, use_scalp_squeeze_ml15=False,
        enforce_gp_btc_macro=enforce_gp_btc_macro, enforce_gp_timing_guards=enforce_gp_timing_guards,
        require_strict_tape_majors=False, allow_gp_unavailable_fallback=True, enable_flow_early_cut=enable_flow_early_cut,
    )
    d.enable_live_context_enrichment = False
    if pass_through_features: d._compute_swing_features = lambda df: df.copy()  # type: ignore[method-assign]
    return d

def _dummy_sig(sym: str, direction: str, close: float, atr: float, ts: int) -> TradeSignal:
    sgn = 1.0 if direction == "BUY" else -1.0
    return TradeSignal(
        signal_id=f"sig_{sym}_{ts}_{direction}_{uuid.uuid4().hex[:6]}", timestamp=ts, symbol=sym, direction=direction,
        entry_price=close, stop_loss=close - sgn * 1.5 * atr, take_profit=close + sgn * 3.0 * atr, atr=atr,
        confidence=0.86, consensus_score=sgn * 0.80, position_size=1000.0, risk_dollars=40.0, rationale="mock_agree", is_vetoed=False,
    )

def _open_scalp(daemon: PaperTradingDaemon, sym: str, direction: str, px: float, sl: float, tp: float, atr: float) -> Any:
    sig = TradeSignal(
        signal_id=f"s_{sym}_{uuid.uuid4().hex[:6]}", timestamp=NOM_MS, symbol=sym, direction=direction, entry_price=px, stop_loss=sl,
        take_profit=tp, atr=atr, confidence=0.90, consensus_score=0.80 if direction == "BUY" else -0.80, position_size=1e9, risk_dollars=1.0, rationale="lock_test",
    )
    pos = daemon.engine.execute_scalp_signal(sig, px, NOM_MS, sl_atr_mult=2.0, tp1_atr_mult=1.5, tp2_atr_mult=2.5, tp3_atr_mult=3.5, trail_atr_mult=0.8)
    assert pos is not None and pos.status == "OPEN"
    return pos

def _funnel_db_count(daemon: PaperTradingDaemon, strategy: str, stage: str) -> int:
    daemon.engine.funnel_flush()
    with closing(sqlite3.connect(daemon.engine.db_path)) as con:
        row = con.execute("SELECT COALESCE(SUM(count), 0) FROM signal_funnel WHERE strategy=? AND stage=?", (strategy, stage)).fetchone()
    return int(row[0] if row else 0)

def _cf_rows(daemon: PaperTradingDaemon) -> List[Dict[str, Any]]:
    with closing(sqlite3.connect(daemon.engine.db_path)) as con:
        con.row_factory = sqlite3.Row
        if not con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='counterfactual_ledger'").fetchone(): return []
        return [dict(r) for r in con.execute("SELECT * FROM counterfactual_ledger ORDER BY ts_ms ASC").fetchall()]

# --- Contract 1: GP Terminal-Bar Dedup & Stale Candle Behavior ---

@pytest.mark.parametrize("outcome", ["no_trigger", "gp_timing_guard", "climax_exhaustion", "gp_btc_macro"])
def test_gp_terminal_bar_dedup_skips_refetch_reeval_and_relog_within_fresh_bar(tmp_path, monkeypatch, caplog, outcome: str) -> None:
    clock_ms = NOM_MS + 20_000
    monkeypatch.setattr(rps.time, "time", lambda: clock_ms / 1000.0)
    micro_db = _init_micro_db(str(tmp_path / "micro.db"))
    data_by_key: Dict[Tuple[str, str], pd.DataFrame] = {}

    if outcome == "no_trigger":
        pot, exp_stage, exp_log, enforce_tg, enforce_macro = _pot("ALTUSDT", "BUY"), "reject:no_trigger", None, False, False
        data_by_key[("ALTUSDT", "5m")] = _gp_trigger_df(CLOSED_BAR_TS, side="BUY", trigger=False)
    elif outcome == "gp_timing_guard":
        pot = _pot("ALTUSDT", "SELL", dist_vwap_pct=-3.5)
        data_by_key[("ALTUSDT", "5m")] = _gp_trigger_df(CLOSED_BAR_TS, side="SELL", trigger=True)
        _seed_btc_bullish_cvd_micro_db(micro_db, clock_ms, alt_symbol="ALTUSDT")
        exp_stage, exp_log, enforce_tg, enforce_macro = "reject:gp_timing_guard", "bloqueado por gp_timing_guard", True, False
    elif outcome == "climax_exhaustion":
        pot, exp_stage, exp_log, enforce_tg, enforce_macro = _pot("ALTUSDT", "BUY"), "reject:climax_exhaustion", "bloqueado por exaustão de clímax", False, False
        data_by_key[("ALTUSDT", "5m")] = _gp_trigger_df(CLOSED_BAR_TS, side="BUY", rsi=82.0, trigger=True)
    else:
        pot, exp_stage, exp_log, enforce_tg, enforce_macro = _pot("ALTUSDT", "BUY"), "reject:gate_blocked", "bloqueado por Macro BTC", False, True
        data_by_key[("ALTUSDT", "5m")] = _gp_trigger_df(CLOSED_BAR_TS, side="BUY", trigger=True)
        data_by_key[("BTCUSDT", "1h")] = _btc_1h_macro_df(clock_ms, bullish=False)

    loader, scanner = _StubLoader(data_by_key), _StubScanner([pot])
    daemon = _make_daemon(tmp_path, monkeypatch, loader=loader, micro_db=micro_db,
                          enforce_gp_timing_guards=enforce_tg, enforce_gp_btc_macro=enforce_macro, pass_through_features=False)
    daemon.scanner = scanner  # type: ignore[assignment]
    assert daemon.stale_bar_max_age_ms == 120_000

    feat_calls, fr_calls, tg_calls, committee_calls = 0, [], 0, 0
    orig_fr, orig_tg = daemon._fr, rps.evaluate_gp_timing_guards
    def _spy_feat(df): nonlocal feat_calls; feat_calls += 1; return df.copy()
    def _spy_fr(strategy, sym, bar_ts, reason): fr_calls.append((sym, int(bar_ts), reason)); orig_fr(strategy, sym, bar_ts, reason)
    def _spy_tg(*args, **kwargs): nonlocal tg_calls; tg_calls += 1; return orig_tg(*args, **kwargs)
    async def _fail_comm(*args, **kwargs): nonlocal committee_calls; committee_calls += 1; raise AssertionError("_committee_gate must not run")
    daemon._compute_swing_features, daemon._fr, daemon._committee_gate = _spy_feat, _spy_fr, _fail_comm  # type: ignore[method-assign]
    monkeypatch.setattr(rps, "evaluate_gp_timing_guards", _spy_tg)

    with caplog.at_level(logging.INFO, logger="ia_trader.paper_simulation"):
        _run(daemon.evaluate_golden_pot_opportunities())
        assert loader.count_calls("ALTUSDT", "5m") == 1 and feat_calls == 1 and len(fr_calls) == 1 and committee_calls == 0
        assert ("ALTUSDT", EXPECTED_CLOSED_BAR_ID) in daemon._gp_terminal_bars
        assert _funnel_db_count(daemon, "GOLDEN_POT", exp_stage) == 1
        if outcome == "gp_timing_guard": assert tg_calls == 1
        if exp_log: assert sum(1 for r in caplog.records if exp_log in r.getMessage()) == 1

        # Subsequent call within SAME 5m bar while still fresh (60s <= 120s) -> must NOT re-fetch/re-eval/re-log
        clock_ms = NOM_MS + 60_000
        _run(daemon.evaluate_golden_pot_opportunities())
        assert loader.count_calls("ALTUSDT", "5m") == 1 and feat_calls == 1 and len(fr_calls) == 1 and committee_calls == 0
        assert _funnel_db_count(daemon, "GOLDEN_POT", exp_stage) == 1
        if outcome == "gp_timing_guard": assert tg_calls == 1
        if exp_log: assert sum(1 for r in caplog.records if exp_log in r.getMessage()) == 1

        # Different symbol in the SAME 5m bar still fetches independently
        clock_ms = NOM_MS + 80_000
        loader.data_by_key[("SUIUSDT", "5m")] = _gp_trigger_df(CLOSED_BAR_TS, side="BUY", trigger=False)
        scanner.pots = [pot, _pot("SUIUSDT", "BUY")]
        _run(daemon.evaluate_golden_pot_opportunities())
        assert loader.count_calls("ALTUSDT", "5m") == 1 and loader.count_calls("SUIUSDT", "5m") == 1 and feat_calls == 2

        # Next closed 5m bar (bar_id + 1) evaluates ALTUSDT again
        clock_ms = NOM_MS + GP_BAR_MS + 20_000
        if outcome == "gp_timing_guard": _seed_btc_bullish_cvd_micro_db(micro_db, clock_ms, alt_symbol="ALTUSDT")
        if outcome == "gp_btc_macro": data_by_key[("BTCUSDT", "1h")] = _btc_1h_macro_df(clock_ms, bullish=False)
        loader.data_by_key[("ALTUSDT", "5m")] = _gp_trigger_df(
            CLOSED_BAR_TS + GP_BAR_MS, side=pot["direction"], rsi=(82.0 if outcome == "climax_exhaustion" else None), trigger=(outcome != "no_trigger")
        )
        scanner.pots = [pot]
        _run(daemon.evaluate_golden_pot_opportunities())
        assert loader.count_calls("ALTUSDT", "5m") == 2 and ("ALTUSDT", EXPECTED_CLOSED_BAR_ID + 1) in daemon._gp_terminal_bars
        assert _funnel_db_count(daemon, "GOLDEN_POT", exp_stage) == (3 if outcome == "no_trigger" else 2)
        if exp_log: assert sum(1 for r in caplog.records if exp_log in r.getMessage()) == 2

def test_gp_transient_flow_gate_reject_allows_same_bar_retry_within_120s(tmp_path, monkeypatch) -> None:
    clock_ms = NOM_MS + 25_000
    monkeypatch.setattr(rps.time, "time", lambda: clock_ms / 1000.0)
    loader = _StubLoader({("ALTUSDT", "5m"): _gp_trigger_df(CLOSED_BAR_TS, side="BUY", trigger=True)})
    daemon = _make_daemon(tmp_path, monkeypatch, loader=loader, pots=[_pot("ALTUSDT", "BUY")])
    committee_calls, flow_calls, flow_outcomes = 0, 0, [False, True]

    async def ok_comm(label, sym, direction, latest, close, atr, ts, min_conf, df_feat=None, bar_ms=0):
        nonlocal committee_calls; committee_calls += 1; return _dummy_sig(sym, direction, close, atr, ts)
    def transient_flow(*args, **kwargs):
        nonlocal flow_calls; res = flow_outcomes[flow_calls]; flow_calls += 1; return res
    daemon._committee_gate, daemon._flow_gate = ok_comm, transient_flow  # type: ignore[method-assign]

    _run(daemon.evaluate_golden_pot_opportunities())
    assert loader.count_calls("ALTUSDT", "5m") == 1 and committee_calls == 1 and flow_calls == 1 and len(daemon.engine.positions) == 0
    assert ("ALTUSDT", EXPECTED_CLOSED_BAR_ID) in daemon._gp_evaluated_bars
    assert ("ALTUSDT", EXPECTED_CLOSED_BAR_ID) not in daemon._gp_terminal_bars
    assert _funnel_db_count(daemon, "GOLDEN_POT", "reject:gate_blocked") == 1

    clock_ms = NOM_MS + 80_000  # still <= 120s within same bar -> re-evaluates and executes
    _run(daemon.evaluate_golden_pot_opportunities())
    assert loader.count_calls("ALTUSDT", "5m") == 2 and committee_calls == 2 and flow_calls == 2 and len(daemon.engine.positions) == 1
    assert ("ALTUSDT", EXPECTED_CLOSED_BAR_ID) in daemon._gp_terminal_bars
    assert _funnel_db_count(daemon, "GOLDEN_POT", "executed") == 1

def test_gp_transient_flow_gate_reject_skips_fetch_once_bar_exceeds_120s(tmp_path, monkeypatch) -> None:
    clock_ms = NOM_MS + 25_000
    monkeypatch.setattr(rps.time, "time", lambda: clock_ms / 1000.0)
    loader = _StubLoader({("ALTUSDT", "5m"): _gp_trigger_df(CLOSED_BAR_TS, side="BUY", trigger=True)})
    daemon = _make_daemon(tmp_path, monkeypatch, loader=loader, pots=[_pot("ALTUSDT", "BUY")])
    daemon._committee_gate = lambda *a, **k: asyncio.sleep(0, result=_dummy_sig(a[1], a[2], a[4], a[5], a[6]))  # type: ignore[method-assign]
    daemon._flow_gate = lambda *a, **k: False  # type: ignore[method-assign]

    _run(daemon.evaluate_golden_pot_opportunities())
    assert loader.count_calls("ALTUSDT", "5m") == 1 and ("ALTUSDT", EXPECTED_CLOSED_BAR_ID) in daemon._gp_evaluated_bars
    assert ("ALTUSDT", EXPECTED_CLOSED_BAR_ID) not in daemon._gp_terminal_bars

    clock_ms = NOM_MS + 135_000
    _run(daemon.evaluate_golden_pot_opportunities())
    assert loader.count_calls("ALTUSDT", "5m") == 1

def test_gp_stale_candle_current_bar_marks_terminal_and_skips_subsequent_fetches(tmp_path, monkeypatch, caplog) -> None:
    clock_ms = NOM_MS + 150_000  # > 120_000ms
    monkeypatch.setattr(rps.time, "time", lambda: clock_ms / 1000.0)
    loader = _StubLoader({("ALTUSDT", "5m"): _gp_trigger_df(CLOSED_BAR_TS, side="BUY", trigger=True)})
    daemon = _make_daemon(tmp_path, monkeypatch, loader=loader, pots=[_pot("ALTUSDT", "BUY")])
    fr_reasons, orig_fr = [], daemon._fr
    daemon._fr = lambda st, sym, bts, rsn: (fr_reasons.append(rsn), orig_fr(st, sym, bts, rsn))[-1]  # type: ignore[method-assign]

    with caplog.at_level(logging.DEBUG, logger="ia_trader.paper_simulation"):
        _run(daemon.evaluate_golden_pot_opportunities())
        assert loader.count_calls("ALTUSDT", "5m") == 1 and fr_reasons == ["stale_candle"]
        assert ("ALTUSDT", EXPECTED_CLOSED_BAR_ID) in daemon._gp_terminal_bars
        assert _funnel_db_count(daemon, "GOLDEN_POT", "reject:stale_candle") == 1
        assert sum(1 for r in caplog.records if "stale candle" in r.getMessage()) == 1

        clock_ms = NOM_MS + 200_000
        _run(daemon.evaluate_golden_pot_opportunities())
        assert loader.count_calls("ALTUSDT", "5m") == 1 and fr_reasons == ["stale_candle"]
        assert _funnel_db_count(daemon, "GOLDEN_POT", "reject:stale_candle") == 1
        assert sum(1 for r in caplog.records if "stale candle" in r.getMessage()) == 1

def test_gp_genuinely_old_candle_does_not_mark_terminal_and_recovers_when_fresh_arrives(tmp_path, monkeypatch) -> None:
    clock_ms = NOM_MS + 20_000
    monkeypatch.setattr(rps.time, "time", lambda: clock_ms / 1000.0)
    loader = _StubLoader({("ALTUSDT", "5m"): _gp_trigger_df(CLOSED_BAR_TS - GP_BAR_MS, side="BUY", trigger=True)})
    daemon = _make_daemon(tmp_path, monkeypatch, loader=loader, pots=[_pot("ALTUSDT", "BUY")])
    daemon._committee_gate = lambda *a, **k: asyncio.sleep(0, result=_dummy_sig(a[1], a[2], a[4], a[5], a[6]))  # type: ignore[method-assign]
    daemon._flow_gate = lambda *a, **k: True  # type: ignore[method-assign]

    _run(daemon.evaluate_golden_pot_opportunities())
    # Patch S7 (03e1f46): stale Binance 5m bar triggers a single Bitget fallback attempt before rejecting.
    assert loader.calls == [("ALTUSDT", "5m", "binance"), ("ALTUSDT", "5m", "bitget")]
    assert len(daemon.engine.positions) == 0
    assert ("ALTUSDT", EXPECTED_CLOSED_BAR_ID) not in daemon._gp_terminal_bars
    assert ("ALTUSDT", EXPECTED_CLOSED_BAR_ID - 1) not in daemon._gp_terminal_bars
    assert _funnel_db_count(daemon, "GOLDEN_POT", "reject:stale_candle") == 1

    clock_ms = NOM_MS + 45_000
    loader.data_by_key[("ALTUSDT", "5m")] = _gp_trigger_df(CLOSED_BAR_TS, side="BUY", trigger=True)
    _run(daemon.evaluate_golden_pot_opportunities())
    assert loader.calls == [
        ("ALTUSDT", "5m", "binance"),
        ("ALTUSDT", "5m", "bitget"),
        ("ALTUSDT", "5m", "binance"),
    ]
    assert len(daemon.engine.positions) == 1
    assert ("ALTUSDT", EXPECTED_CLOSED_BAR_ID) in daemon._gp_terminal_bars

def test_gp_legacy_multi_call_same_bar_behavior_preserved_when_stale_bar_max_age_ms_zero(tmp_path, monkeypatch) -> None:
    clock_ms = NOM_MS + 30_000
    monkeypatch.setattr(rps.time, "time", lambda: clock_ms / 1000.0)
    loader = FakeLoader({("ALTUSDT", "5m"): _gp_trigger_df(CLOSED_BAR_TS, side="BUY", trigger=False)})
    daemon = _make_daemon(tmp_path, monkeypatch, loader=loader, pots=[_pot("ALTUSDT", "BUY")])
    assert daemon.stale_bar_max_age_ms == 0

    fr_reasons, orig_fr = [], daemon._fr
    daemon._fr = lambda st, sym, bts, rsn: (fr_reasons.append(rsn), orig_fr(st, sym, bts, rsn))[-1]  # type: ignore[method-assign]
    daemon._committee_gate = lambda *a, **k: asyncio.sleep(0, result=_dummy_sig(a[1], a[2], a[4], a[5], a[6]))  # type: ignore[method-assign]
    daemon._flow_gate = lambda *a, **k: True  # type: ignore[method-assign]

    _run(daemon.evaluate_golden_pot_opportunities())
    assert loader.count_calls("ALTUSDT", "5m") == 1 and fr_reasons == ["no_trigger"]

    clock_ms = NOM_MS + 60_000
    _run(daemon.evaluate_golden_pot_opportunities())
    assert loader.count_calls("ALTUSDT", "5m") == 2 and fr_reasons == ["no_trigger", "no_trigger"]

    clock_ms = NOM_MS + 180_000
    loader.data_by_key[("ALTUSDT", "5m")] = _gp_trigger_df(CLOSED_BAR_TS, side="BUY", trigger=True)
    _run(daemon.evaluate_golden_pot_opportunities())
    assert loader.count_calls("ALTUSDT", "5m") == 3 and len(daemon.engine.positions) == 1

# --- Contract 2: Counterfactual Regime Resolution & Sub-Rule Persistence ---

def test_record_counterfactual_reject_regime_resolution_and_explicit_override(tmp_path, monkeypatch) -> None:
    daemon = _make_daemon(tmp_path, monkeypatch, loader=FakeLoader())

    daemon._btc_regime_classifier = SimpleNamespace(_last_classification=SimpleNamespace(regime="BULL_TREND"), _last_persisted_regime=None)
    daemon._last_btc_regime = None
    daemon._record_counterfactual_reject(NOM_MS, "GOLDEN_POT", "ALTUSDT", "BUY", 100.0, "gp_timing_guard")
    daemon._record_counterfactual_reject(NOM_MS + 1, "GOLDEN_POT", "ALTUSDT", "BUY", 100.0, "gp_timing_guard", regime="UNKNOWN")
    daemon._record_counterfactual_reject(NOM_MS + 2, "GOLDEN_POT", "ALTUSDT", "BUY", 100.0, "gp_timing_guard", regime="  unknown  ")

    daemon._btc_regime_classifier = SimpleNamespace(_last_classification=None, _last_persisted_regime="BEAR_TREND")
    daemon._record_counterfactual_reject(NOM_MS + 3, "GOLDEN_POT", "ALTUSDT", "SELL", 100.0, "gate_blocked")

    daemon._btc_regime_classifier = SimpleNamespace(last_regime="UNKNOWN", _last_classification=SimpleNamespace(regime="UNKNOWN"), _last_persisted_regime="")
    daemon._last_btc_regime = "SIDEWAYS"
    daemon._record_counterfactual_reject(NOM_MS + 4, "GOLDEN_POT", "ALTUSDT", "SELL", 100.0, "gate_blocked", regime="UNKNOWN")

    daemon._btc_regime_classifier = SimpleNamespace(last_regime="HIGH_VOL_PANIC", _last_classification=SimpleNamespace(regime="BULL_TREND"), _last_persisted_regime="SIDEWAYS")
    daemon._last_btc_regime = "BEAR_TREND"
    daemon._record_counterfactual_reject(NOM_MS + 5, "GOLDEN_POT", "ALTUSDT", "BUY", 100.0, "veto")
    daemon._record_counterfactual_reject(NOM_MS + 6, "GOLDEN_POT", "ALTUSDT", "BUY", 100.0, "veto", regime="BULL_TREND")

    daemon._btc_regime_classifier, daemon._last_btc_regime = None, None
    daemon._record_counterfactual_reject(NOM_MS + 7, "GOLDEN_POT", "ALTUSDT", "BUY", 100.0, "veto")

    assert [r["regime"] for r in _cf_rows(daemon)] == [
        "BULL_TREND", "BULL_TREND", "BULL_TREND", "BEAR_TREND", "SIDEWAYS", "HIGH_VOL_PANIC", "BULL_TREND", "UNKNOWN",
    ]

def test_record_counterfactual_reject_uses_real_market_regime_classifier_state(tmp_path, monkeypatch) -> None:
    daemon = _make_daemon(tmp_path, monkeypatch, loader=_StubLoader())
    assert isinstance(daemon._btc_regime_classifier, MarketRegimeClassifier)
    cls_res = daemon._btc_regime_classifier.classify_from_df(_btc_1h_macro_df(NOM_MS, bullish=False), symbol="BTCUSDT")
    assert cls_res.regime != "UNKNOWN"

    cf_id = daemon._record_counterfactual_reject(NOM_MS, "GOLDEN_POT", "ALTUSDT", "BUY", 50.0, "gate_blocked", sub_rule="gp_btc_macro_bearish")
    rows = _cf_rows(daemon)
    assert cf_id is not None and len(rows) == 1
    assert rows[0]["regime"] == cls_res.regime and rows[0]["regime"] != "UNKNOWN" and rows[0]["sub_rule"] == "gp_btc_macro_bearish"

def test_gp_timing_guard_reject_persists_resolved_regime_and_btc_cvd_sub_rule(tmp_path, monkeypatch) -> None:
    clock_ms = NOM_MS + 20_000
    monkeypatch.setattr(rps.time, "time", lambda: clock_ms / 1000.0)
    micro_db = _seed_btc_bullish_cvd_micro_db(str(tmp_path / "micro_tg.db"), clock_ms, alt_symbol="ALTUSDT")
    loader = _StubLoader({("ALTUSDT", "5m"): _gp_trigger_df(CLOSED_BAR_TS, side="SELL", trigger=True)})
    daemon = _make_daemon(tmp_path, monkeypatch, loader=loader, pots=[_pot("ALTUSDT", "SELL", dist_vwap_pct=-3.5)],
                          micro_db=micro_db, enforce_gp_timing_guards=True)
    daemon._btc_regime_classifier._last_classification = SimpleNamespace(regime="BULL_TREND")  # type: ignore[assignment]
    daemon._committee_gate = lambda *a, **k: (_ for _ in ()).throw(AssertionError("_committee_gate must not run"))  # type: ignore[method-assign]

    _run(daemon.evaluate_golden_pot_opportunities())
    rows = _cf_rows(daemon)
    assert len(rows) == 1
    row = rows[0]
    assert (row["strategy"], row["symbol"], row["side"], row["reject_stage"]) == ("GOLDEN_POT", "ALTUSDT", "SELL", "gp_timing_guard")
    assert row["regime"] == "BULL_TREND" and row["sub_rule"] == "btc_cvd_15m_bullish"
    assert float(row["sl_hyp"]) > float(row["ref_price"]) > float(row["tp_hyp"]) > 0.0
    assert json.loads(row["micro_snapshot_json"])["btc_cvd_15m"]["cvd_usd"] == pytest.approx(18_300_000.0, rel=1e-6)

@pytest.mark.parametrize(
    ("direction", "btc_bullish", "expected_sub_rule", "expected_regime"),
    [("BUY", False, "gp_btc_macro_bearish", "BEAR_TREND"), ("SELL", True, "gp_btc_macro_bullish", "BULL_TREND")],
)
def test_gp_btc_macro_reject_persists_resolved_regime_and_sub_rule(
    tmp_path, monkeypatch, direction: str, btc_bullish: bool, expected_sub_rule: str, expected_regime: str
) -> None:
    clock_ms = NOM_MS + 20_000
    monkeypatch.setattr(rps.time, "time", lambda: clock_ms / 1000.0)
    loader = _StubLoader({("ALTUSDT", "5m"): _gp_trigger_df(CLOSED_BAR_TS, side=direction, trigger=True),
                          ("BTCUSDT", "1h"): _btc_1h_macro_df(clock_ms, bullish=btc_bullish)})
    daemon = _make_daemon(tmp_path, monkeypatch, loader=loader, enforce_gp_btc_macro=True, pots=[_pot("ALTUSDT", direction)])
    daemon._btc_regime_classifier._last_persisted_regime = expected_regime
    daemon._committee_gate = lambda *a, **k: (_ for _ in ()).throw(AssertionError("_committee_gate must not run"))  # type: ignore[method-assign]

    _run(daemon.evaluate_golden_pot_opportunities())
    assert ("ALTUSDT", EXPECTED_CLOSED_BAR_ID) in daemon._gp_terminal_bars
    rows = _cf_rows(daemon)
    assert len(rows) == 1
    row = rows[0]
    assert (row["strategy"], row["symbol"], row["side"], row["reject_stage"]) == ("GOLDEN_POT", "ALTUSDT", direction, "gate_blocked")
    assert row["sub_rule"] == expected_sub_rule and row["regime"] == expected_regime

# --- Contract 3: check_flow_early_cuts Lock Snapshot Isolation ---

class _LockSpy:
    def __init__(self, real_lock: Any) -> None:
        self._real, self.enter_count, self.exit_count, self._depth = real_lock, 0, 0, {}

    def __enter__(self):
        self._real.__enter__(); tid = threading.get_ident()
        self._depth[tid] = self._depth.get(tid, 0) + 1; self.enter_count += 1; return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        tid = threading.get_ident()
        self._depth[tid] = max(0, self._depth.get(tid, 0) - 1); self.exit_count += 1
        return self._real.__exit__(exc_type, exc_val, exc_tb)

    @property
    def is_held(self) -> bool: return self._depth.get(threading.get_ident(), 0) > 0

def test_check_flow_early_cuts_snapshots_inside_lock_and_ignores_post_lock_mutations(tmp_path, monkeypatch) -> None:
    daemon = _make_daemon(tmp_path, monkeypatch, loader=FakeLoader(), enable_flow_early_cut=True)
    pos = _open_scalp(daemon, "ETHUSDT", "BUY", 100.0, 98.0, 106.0, 1.0)
    pos.current_price, pos.highest_price, pos.lowest_price, pos.tp1_hit = 99.4, 101.0, 99.4, False
    exp_entry, exp_sl = float(pos.entry_price), float(pos.stop_loss)
    exp_mfe_r = (101.0 - exp_entry) / abs(exp_entry - exp_sl)

    lock_spy = _LockSpy(daemon.engine._lock)
    daemon.engine._lock = lock_spy  # type: ignore[assignment]

    class _PositionsDictSpy(dict):
        def values(self):
            assert lock_spy.is_held is True, "engine._lock must be held while snapshotting positions"
            return super().values()

    daemon.engine.positions = _PositionsDictSpy(daemon.engine.positions)  # type: ignore[assignment]
    peek_calls, eval_args = [], []

    def mutating_peek(sym: str, max_age_s: float = 60.0):
        peek_calls.append(sym); assert lock_spy.is_held is False
        pos.tp1_hit, pos.status = True, "CLOSED"
        pos.stop_loss = pos.highest_price = pos.current_price = pos.entry_atr = float("nan")
        pos.lowest_price = pos.entry_price = 0.0
        return None  # forces fallback to snapshotted cur_price (99.4), NOT mutated NaN

    def spy_eval(**kwargs):
        assert lock_spy.is_held is False; eval_args.append(dict(kwargs))
        return SimpleNamespace(should_cut=False, reason="OK", r_cur=-0.3, consecutive_ticks=1)

    daemon.rt_tracker.peek = mutating_peek  # type: ignore[method-assign]
    daemon.flow_early_cut_mgr.evaluate_position = spy_eval  # type: ignore[method-assign]

    assert daemon.check_flow_early_cuts(now_ms=NOM_MS + 420_000, prices=None) == []
    assert peek_calls == ["ETHUSDT"] and lock_spy.enter_count >= 2 and lock_spy.enter_count == lock_spy.exit_count
    assert len(eval_args) == 1
    c = eval_args[0]
    assert c["position_id"] == pos.position_id and c["symbol"] == "ETHUSDT" and c["side"] == "LONG" and c["tp1_hit"] is False
    assert c["entry_price"] == pytest.approx(exp_entry, abs=1e-9) and c["current_price"] == pytest.approx(99.4, abs=1e-9)
    assert math.isfinite(c["initial_stop_loss"]) and c["initial_stop_loss"] == pytest.approx(exp_sl, abs=1e-9)
    assert math.isfinite(c["mfe_r"]) and c["mfe_r"] == pytest.approx(exp_mfe_r, abs=1e-9)

def test_check_flow_early_cuts_multi_position_mutation_inside_evaluate_position_and_concurrent_close(tmp_path, monkeypatch) -> None:
    daemon = _make_daemon(tmp_path, monkeypatch, loader=FakeLoader(), enable_flow_early_cut=True)
    p1 = _open_scalp(daemon, "ETHUSDT", "BUY", 100.0, 98.0, 106.0, 1.0)
    p2 = _open_scalp(daemon, "SOLUSDT", "SELL", 200.0, 204.0, 192.0, 2.0)
    p1.highest_price, p1.tp1_hit = 100.6, False
    p2.lowest_price, p2.tp1_hit = 198.0, False
    exp_p2_entry, exp_p2_sl = float(p2.entry_price), float(p2.stop_loss)
    exp_p2_mfe_r = (exp_p2_entry - 198.0) / abs(exp_p2_entry - exp_p2_sl)

    lock_spy = _LockSpy(daemon.engine._lock)
    daemon.engine._lock = lock_spy  # type: ignore[assignment]
    eval_by_pid: Dict[str, Dict[str, Any]] = {}

    def mutating_eval(**kwargs):
        assert lock_spy.is_held is False
        pid = kwargs["position_id"]; eval_by_pid[pid] = dict(kwargs)
        if pid == p1.position_id:
            p1.status, p1.stop_loss = "CLOSED", 0.0
            daemon.engine.positions.pop(p1.position_id, None)
            p2.tp1_hit, p2.status = True, "CLOSED"
            p2.stop_loss = p2.lowest_price = p2.entry_atr = float("nan")
            p2.highest_price = p2.current_price = 0.0
            return SimpleNamespace(should_cut=True, reason="FLOW_THESIS_INVERSION", r_cur=-0.3, consecutive_ticks=2)
        return SimpleNamespace(should_cut=False, reason="OK", r_cur=-0.25, consecutive_ticks=1)

    daemon.flow_early_cut_mgr.evaluate_position = mutating_eval  # type: ignore[method-assign]

    assert daemon.check_flow_early_cuts(now_ms=NOM_MS + 420_000, prices={"ETHUSDT": 99.4, "SOLUSDT": 201.0}) == []
    assert set(eval_by_pid) == {p1.position_id, p2.position_id}
    c2 = eval_by_pid[p2.position_id]
    assert c2["symbol"] == "SOLUSDT" and c2["side"] == "SHORT" and c2["tp1_hit"] is False
    assert c2["entry_price"] == pytest.approx(exp_p2_entry, abs=1e-9) and c2["current_price"] == pytest.approx(201.0, abs=1e-9)
    assert math.isfinite(c2["initial_stop_loss"]) and c2["initial_stop_loss"] == pytest.approx(exp_p2_sl, abs=1e-9)
    assert math.isfinite(c2["mfe_r"]) and c2["mfe_r"] == pytest.approx(exp_p2_mfe_r, abs=1e-9)
