"""Independent behavioral QA tests for Patch S7 hygiene & Wave T5 attribution."""

from __future__ import annotations

import io, json, sqlite3, threading, urllib.error
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest
from scripts import microstructure_collector as mc
from signal_generator import TradeSignal
from smart_trade import DIRECTIONAL_BAR_MS, DIRECTIONAL_MAX_HOLDING_BARS, STRATEGY_PROFILES, PaperTradingEngine


def _http_err(code: int, url: str = "https://fapi.binance.com/futures/data/openInterestHist") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, code, f"HTTP {code}", hdrs={}, fp=io.BytesIO(b"{}"))


class _FakeResp:
    def __init__(self, payload: Any) -> None: self._raw = json.dumps(payload).encode()
    def read(self) -> bytes: return self._raw
    def __enter__(self) -> "_FakeResp": return self
    def __exit__(self, *args: Any) -> bool: return False


def _run_collector(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, symbols: List[str], kinds: Dict[str, str],
    fake_fetch: Optional[Callable[..., Tuple[int, Optional[int]]]] = None, rounds: int = 1,
    mono_box: Optional[List[float]] = None, on_round_end: Optional[Callable[[int], None]] = None,
    now_sec: float = 1_750_000_000.0, seed_rows: Optional[List[Tuple[int, str, str, float, float, Optional[float]]]] = None,
) -> Dict[Tuple[str, str], float]:
    db_path, cache, stop_ev, conns, real_connect = tmp_path / "micro_test.db", {}, threading.Event(), [], mc.connect

    def _tracked_connect() -> sqlite3.Connection:
        c = real_connect(); conns.append(c); return c

    for attr, val in [("DB_PATH", str(db_path)), ("STOP", stop_ev), ("_binance_400_cache", cache),
                      ("SYMBOLS", list(symbols)), ("BINANCE_KINDS", dict(kinds)),
                      ("BINANCE_EVERY", 0.0), ("connect", _tracked_connect)]:
        monkeypatch.setattr(mc, attr, val)
    if fake_fetch is not None:
        monkeypatch.setattr(mc, "binance_fetch", fake_fetch)
    monkeypatch.setattr(mc.time, "sleep", lambda *_a, **_k: None)
    monkeypatch.setattr(mc.time, "time", lambda: now_sec)
    if mono_box is not None:
        monkeypatch.setattr(mc.time, "monotonic", lambda: mono_box[0])
    if seed_rows:
        c0 = real_connect()
        try:
            c0.executemany("INSERT OR IGNORE INTO binance_series VALUES (?,?,?,?,?,?)", seed_rows)
            c0.commit()
        finally:
            c0.close()

    done = [0]
    def _wait(_timeout: Optional[float] = None) -> bool:
        done[0] += 1
        if on_round_end is not None:
            on_round_end(done[0])
        if done[0] >= rounds:
            stop_ev.set(); return True
        return False

    monkeypatch.setattr(stop_ev, "wait", _wait)
    try:
        mc.binance_backfill_and_update()
    finally:
        for c in conns:
            c.close()
    return cache


def _seed_regimes(db_path: Path, rows: List[Tuple[int, str]]) -> None:
    with sqlite3.connect(str(db_path)) as con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS market_regime ("
            "timestamp INTEGER PRIMARY KEY, regime TEXT NOT NULL, bias TEXT NOT NULL, "
            "confidence REAL NOT NULL, recommended_strategies TEXT NOT NULL, rationale TEXT NOT NULL, "
            "btc_price REAL, sma_50 REAL, sma_200 REAL, atr_ratio REAL, rsi_14 REAL)"
        )
        for ts_ms, reg in rows:
            con.execute(
                "INSERT OR REPLACE INTO market_regime VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (ts_ms, reg, "NEUTRAL", 0.8, "DIRECTIONAL", "qa", 100.0, 100.0, 100.0, 1.0, 50.0),
            )
        con.commit()


def _engine(db_path: Path, *, restore: bool = False) -> PaperTradingEngine:
    return PaperTradingEngine(
        initial_capital=10_000.0, db_path=str(db_path),
        taker_fee=0.0006, maker_fee=0.0002, slippage_spot=0.0002, slippage_perp=0.0002,
        simulation_mode=True, restore=restore,
    )


def _signal(
    symbol: str = "BTCUSDT", direction: str = "BUY", entry: float = 100.0, sl: float = 98.0,
    tp: float = 106.0, atr: float = 1.0, ts_ms: int = 1_750_000_000_000, metrics: Optional[Dict[str, Any]] = None,
) -> TradeSignal:
    return TradeSignal(
        signal_id=f"sig-{symbol}-{direction}", timestamp=ts_ms, symbol=symbol, direction=direction,
        entry_price=entry, stop_loss=sl, take_profit=tp, atr=atr, confidence=0.80,
        consensus_score=(0.75 if direction == "BUY" else -0.75), position_size=500.0,
        risk_dollars=50.0, rationale="QA test", metrics=metrics or {},
    )


def _attr_rows(db_path: Path) -> List[Dict[str, Any]]:
    with sqlite3.connect(str(db_path)) as con:
        con.row_factory = sqlite3.Row
        return [dict(r) for r in con.execute("SELECT * FROM trade_causal_attribution").fetchall()]


# ---- F2: scripts/microstructure_collector.py ----


def test_get_json_fast_fails_on_http_400_without_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts, sleeps = [0], []
    monkeypatch.setattr(mc.urllib.request, "urlopen", lambda _r, timeout=8: (attempts.__setitem__(0, attempts[0] + 1), (_ for _ in ()).throw(_http_err(400))))
    monkeypatch.setattr(mc.time, "sleep", lambda s: sleeps.append(s))
    with pytest.raises(urllib.error.HTTPError) as exc:
        mc.get_json("https://fapi.binance.com/futures/data/openInterestHist", {"symbol": "BADUSDT"}, retries=3)
    assert exc.value.code == 400 and attempts[0] == 1 and sleeps == []


@pytest.mark.parametrize("code", [429, 500])
def test_get_json_retries_on_429_and_500_then_raises_runtime_error(monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    attempts, sleeps = [0], []
    monkeypatch.setattr(mc.urllib.request, "urlopen", lambda _r, timeout=8: (attempts.__setitem__(0, attempts[0] + 1), (_ for _ in ()).throw(_http_err(code))))
    monkeypatch.setattr(mc.time, "sleep", lambda s: sleeps.append(s))
    with pytest.raises(RuntimeError, match="falhou"):
        mc.get_json("https://fapi.binance.com/futures/data/openInterestHist", {"symbol": "BTCUSDT"}, retries=2)
    assert attempts[0] == 3 and sleeps == [0.5, 1.0, 1.5]


def test_get_json_recovers_after_transient_429(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = [0]
    def _flaky(_req: Any, timeout: float = 8) -> Any:
        attempts[0] += 1
        if attempts[0] == 1:
            raise _http_err(429)
        return _FakeResp([{"timestamp": 123, "sumOpenInterest": "10.0"}])
    monkeypatch.setattr(mc.urllib.request, "urlopen", _flaky)
    monkeypatch.setattr(mc.time, "sleep", lambda *_a: None)
    assert mc.get_json("https://fapi.binance.com/futures/data/openInterestHist", {"symbol": "BTCUSDT"}, retries=2) == [{"timestamp": 123, "sumOpenInterest": "10.0"}]
    assert attempts[0] == 2


def test_binance_400_neg_cache_ttl_and_per_symbol_endpoint_scoping(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert mc.BINANCE_400_NEG_CACHE_TTL_S == 6 * 3600.0
    mono, calls = [1_000.0], []
    def _fake_fetch(_c: Any, sym: str, ep: str, _kind: str, **_kw: Any) -> Tuple[int, Optional[int]]:
        calls.append((sym, ep))
        if sym == "BADUSDT" and ep == "openInterestHist":
            raise _http_err(400)
        return 0, None
    def _tick(r: int) -> None:
        mono[0] += 3600.0 if r == 1 else (mc.BINANCE_400_NEG_CACHE_TTL_S if r == 2 else 0.0)
    cache = _run_collector(
        monkeypatch, tmp_path, symbols=["BADUSDT", "GOODUSDT"],
        kinds={"openInterestHist": "oi", "takerlongshortRatio": "taker"},
        fake_fetch=_fake_fetch, rounds=3, mono_box=mono, on_round_end=_tick,
    )
    assert calls.count(("BADUSDT", "openInterestHist")) == 2
    assert calls.count(("BADUSDT", "takerlongshortRatio")) == 3 and calls.count(("GOODUSDT", "openInterestHist")) == 3
    assert ("BADUSDT", "openInterestHist") in cache and ("BADUSDT", "takerlongshortRatio") not in cache and ("GOODUSDT", "openInterestHist") not in cache


@pytest.mark.parametrize("code", [400, 429, 500])
def test_binance_e2e_http_400_cached_but_429_500_not_cached(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, code: int) -> None:
    urlopen_calls = [0]
    monkeypatch.setattr(mc.urllib.request, "urlopen", lambda _r, timeout=8: (urlopen_calls.__setitem__(0, urlopen_calls[0] + 1), (_ for _ in ()).throw(_http_err(code))))
    cache = _run_collector(monkeypatch, tmp_path, symbols=["TSTUSDT"], kinds={"openInterestHist": "oi"}, fake_fetch=None, rounds=2, mono_box=[500.0])
    if code == 400:
        assert ("TSTUSDT", "openInterestHist") in cache and urlopen_calls[0] == 1
    else:
        assert cache == {} and urlopen_calls[0] == 6


def test_binance_incremental_start_ms_clamps_stale_cursor_and_preserves_fresh(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    now_sec, horizon_ms = 1_750_000_000.0, 30 * 24 * 3600 * 1000
    now_ms = int(now_sec * 1000)
    expected_floor = now_ms - horizon_ms + 300_000
    stale_mx, boundary_mx, fresh_mx = now_ms - 45 * 24 * 3600 * 1000, now_ms - horizon_ms, now_ms - 10 * 60 * 1000
    observed: Dict[str, Optional[int]] = {}
    _run_collector(
        monkeypatch, tmp_path, symbols=["STALEUSDT", "BOUNDUSDT", "FRESHUSDT"],
        kinds={"openInterestHist": "oi"},
        fake_fetch=lambda _c, sym, _ep, _k, start_ms=None, **_kw: (observed.__setitem__(sym, start_ms), (0, None))[1],
        rounds=1, now_sec=now_sec,
        seed_rows=[(stale_mx, "STALEUSDT", "oi", 1.0, 1.0, None), (boundary_mx, "BOUNDUSDT", "oi", 1.0, 1.0, None), (fresh_mx, "FRESHUSDT", "oi", 1.0, 1.0, None)],
    )
    assert observed == {"STALEUSDT": expected_floor, "BOUNDUSDT": expected_floor, "FRESHUSDT": fresh_mx + 1}


def test_binance_backfill_snapshots_symbols_safely_during_mutation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    visited: List[List[str]] = [[]]

    def _rec(_c: Any, sym: str, _ep: str, _k: str, **_kw: Any) -> Tuple[int, Optional[int]]:
        visited[-1].append(sym)
        if sym == "AAAUSDT":
            mc.SYMBOLS.clear()
            mc.SYMBOLS.append("DDDUSDT")
        return 0, None

    _run_collector(
        monkeypatch, tmp_path, symbols=["AAAUSDT", "BBBUSDT", "CCCUSDT"],
        kinds={"openInterestHist": "oi"}, fake_fetch=_rec, rounds=2,
        on_round_end=lambda r: visited.append([]) if r == 1 else None,
    )
    assert visited == [["AAAUSDT", "BBBUSDT", "CCCUSDT"], ["DDDUSDT"]]


# ---- F4: smart_trade.py Wave T5 attribution & position persistence ----


def test_long_tp1_partial_be_close_uses_initial_sl_and_initial_qty(tmp_path: Path) -> None:
    db = tmp_path / "long_attr.db"
    t0 = 1_750_000_000_000
    t_en = t0 + DIRECTIONAL_BAR_MS
    _seed_regimes(db, [(t_en, "BULL_TREND"), (t_en + 180_000, "BEAR_TREND")])

    eng = _engine(db)
    pos = eng.execute_directional_signal(_signal(entry=100.0, sl=98.0, atr=1.0, ts_ms=t0), 100.0, t0)
    assert pos is not None
    init_sl, init_qty, entry = pos.initial_stop_loss, pos.initial_quantity, pos.entry_price
    assert init_sl == pytest.approx(98.0) and pos.entry_regime == "BULL_TREND"

    assert eng.update_market_tick("BTCUSDT", high=100.5, low=99.0, close=100.2, timestamp=t_en + 60_000) == []
    tp1_tr = eng.update_market_tick("BTCUSDT", high=102.0, low=100.3, close=101.8, timestamp=t_en + 120_000, open_price=100.4)
    assert any(t.action == "TP1_PARTIAL" for t in tp1_tr)
    assert pos.stop_loss > entry and pos.initial_stop_loss == pytest.approx(init_sl) and pos.quantity < init_qty

    cl_tr = eng.update_market_tick("BTCUSDT", high=101.2, low=99.8, close=99.9, timestamp=t_en + 180_000)
    assert any(t.action == "BREAKEVEN_STOP" for t in cl_tr)
    closed = eng.closed_positions[-1]

    rows = _attr_rows(db)
    assert len(rows) == 1
    row, payload = rows[0], json.loads(rows[0]["payload_json"])
    sl_dist = abs(entry - init_sl)
    risk_usd = init_qty * sl_dist
    assert row["trade_id"] == pos.position_id and row["source"] == "EXECUTED" and row["side"] == "BUY"
    assert row["regime"] == "BULL_TREND" and row["live_regime"] == "BEAR_TREND"
    assert payload["regime_lagged"] is True
    assert row["realized_r"] == pytest.approx(closed.realized_pnl / risk_usd, rel=1e-9)
    assert row["mfe_r"] == pytest.approx((102.0 - entry) / sl_dist, rel=1e-9)
    assert row["mae_r"] == pytest.approx((99.0 - entry) / sl_dist, rel=1e-9) and row["mae_r"] < 0.0
    assert row["total_cost_r"] == pytest.approx(closed.fees_paid / risk_usd, rel=1e-9)
    assert payload["fees_r"] == pytest.approx(closed.fees_paid / risk_usd, rel=1e-9)
    assert abs(row["realized_r"]) < 2.0  # would blow up if BE stop had been used


def test_short_attribution_mfe_uses_lowest_and_mae_uses_highest(tmp_path: Path) -> None:
    db = tmp_path / "short_attr.db"
    t0 = 1_750_000_000_000
    t_en = t0 + DIRECTIONAL_BAR_MS
    _seed_regimes(db, [(t_en, "BEAR_TREND")])

    eng = _engine(db)
    sig = _signal("ETHUSDT", "SELL", entry=200.0, sl=204.0, tp=190.0, atr=2.0, ts_ms=t0, metrics={"regime": "BEAR_TREND"})
    pos = eng.execute_directional_signal(sig, 200.0, t0)
    assert pos is not None
    entry, sl_dist = pos.entry_price, abs(pos.entry_price - pos.initial_stop_loss)
    risk_usd = pos.initial_quantity * sl_dist

    assert eng.update_market_tick("ETHUSDT", high=202.5, low=197.5, close=198.5, timestamp=t_en + 60_000) == []
    assert eng.close_position(pos.position_id, exit_price=198.0, timestamp=t_en + 120_000, reason="MANUAL_CLOSE") is not None
    closed = eng.closed_positions[-1]

    rows = _attr_rows(db)
    assert len(rows) == 1
    row = rows[0]
    assert row["side"] == "SELL"
    assert row["mfe_r"] == pytest.approx((entry - 197.5) / sl_dist, rel=1e-9) and row["mfe_r"] > 0.0
    assert row["mae_r"] == pytest.approx((entry - 202.5) / sl_dist, rel=1e-9) and row["mae_r"] <= 0.0
    assert row["realized_r"] == pytest.approx(closed.realized_pnl / risk_usd, rel=1e-9)
    assert row["total_cost_r"] == pytest.approx(closed.fees_paid / risk_usd, rel=1e-9)


def test_restart_durability_persists_attribution_fields_and_closes_accurately(tmp_path: Path) -> None:
    db = tmp_path / "restart_attr.db"
    t0 = 1_750_000_000_000
    t_en = t0 + DIRECTIONAL_BAR_MS
    _seed_regimes(db, [(t_en, "BULL_TREND"), (t_en + 180_000, "SIDEWAYS_RANGE")])

    eng1 = _engine(db, restore=False)
    sig = _signal("SOLUSDT", "BUY", entry=100.0, sl=97.0, tp=108.0, atr=1.0, ts_ms=t0, metrics={"regime": "BULL_TREND"})
    p1 = eng1.execute_directional_signal(sig, 100.0, t0)
    assert p1 is not None
    pid, entry, orig_sl, orig_qty = p1.position_id, p1.entry_price, p1.initial_stop_loss, p1.initial_quantity

    assert eng1.update_market_tick("SOLUSDT", high=100.6, low=98.5, close=100.3, timestamp=t_en + 60_000) == []
    assert any(t.action == "TP1_PARTIAL" for t in eng1.update_market_tick(
        "SOLUSDT", high=102.2, low=100.3, close=101.6, timestamp=t_en + 120_000, open_price=100.4
    ))
    be_sl = p1.stop_loss
    assert be_sl > entry

    eng2 = _engine(db, restore=True)
    restored = eng2.positions[pid]
    assert restored.initial_stop_loss == pytest.approx(orig_sl)
    assert restored.stop_loss == pytest.approx(be_sl)
    assert restored.highest_price == pytest.approx(102.2)
    assert restored.lowest_price == pytest.approx(98.5)
    assert restored.entry_regime == "BULL_TREND"

    assert any(t.action == "BREAKEVEN_STOP" for t in eng2.update_market_tick(
        "SOLUSDT", high=101.0, low=99.9, close=100.0, timestamp=t_en + 180_000
    ))
    closed = eng2.closed_positions[-1]
    rows = _attr_rows(db)
    assert len(rows) == 1
    sl_dist = abs(entry - orig_sl)
    risk_usd = orig_qty * sl_dist
    assert rows[0]["regime"] == "BULL_TREND" and rows[0]["live_regime"] == "SIDEWAYS_RANGE"
    assert rows[0]["mfe_r"] == pytest.approx((102.2 - entry) / sl_dist, rel=1e-9)
    assert rows[0]["mae_r"] == pytest.approx((98.5 - entry) / sl_dist, rel=1e-9)
    assert rows[0]["realized_r"] == pytest.approx(closed.realized_pnl / risk_usd, rel=1e-9)
    assert rows[0]["total_cost_r"] == pytest.approx(closed.fees_paid / risk_usd, rel=1e-9)


def test_legacy_db_schema_migration_adds_columns_and_restores_rows(tmp_path: Path) -> None:
    db = tmp_path / "legacy_schema.db"
    t_en = 1_750_000_000_000
    _seed_regimes(db, [(t_en, "SIDEWAYS_RANGE")])

    with sqlite3.connect(str(db)) as con:
        con.execute(
            "CREATE TABLE paper_positions ("
            "position_id TEXT PRIMARY KEY, symbol TEXT NOT NULL, side TEXT NOT NULL, "
            "entry_price REAL NOT NULL, current_price REAL NOT NULL, quantity REAL NOT NULL, "
            "notional REAL NOT NULL, stop_loss REAL, take_profit REAL, unrealized_pnl REAL, "
            "realized_pnl REAL, funding_collected REAL, fees_paid REAL, entry_timestamp INTEGER, "
            "strategy_type TEXT, status TEXT NOT NULL, tp1_price REAL DEFAULT 0.0, "
            "tp1_hit INTEGER DEFAULT 0, tp2_price REAL DEFAULT 0.0, initial_quantity REAL DEFAULT 0.0)"
        )
        con.execute(
            "INSERT INTO paper_positions VALUES ("
            "'legacy01','BTCUSDT','LONG',100.0,101.5,1.0,100.0,96.0,108.0,1.5,0.0,0.0,0.06,?,'DIRECTIONAL','OPEN',103.0,0,106.0,1.0)",
            (t_en,),
        )
        con.commit()
        pre_cols = {r[1] for r in con.execute("PRAGMA table_info(paper_positions)").fetchall()}
    assert not ({"initial_stop_loss", "highest_price", "lowest_price", "entry_regime"} & pre_cols)

    eng = _engine(db, restore=True)
    with sqlite3.connect(str(db)) as con:
        post_cols = {r[1] for r in con.execute("PRAGMA table_info(paper_positions)").fetchall()}
    assert {"initial_stop_loss", "highest_price", "lowest_price", "entry_regime"} <= post_cols

    pos = eng.positions["legacy01"]
    assert pos.initial_stop_loss == pytest.approx(96.0)
    assert pos.highest_price == pytest.approx(101.5) and pos.lowest_price == pytest.approx(100.0)
    assert pos.entry_regime == ""
    assert eng.close_position("legacy01", exit_price=102.0, timestamp=t_en + 60_000, reason="MANUAL_CLOSE") is not None
    rows = _attr_rows(db)
    assert len(rows) == 1 and rows[0]["trade_id"] == "legacy01" and rows[0]["regime"] == "SIDEWAYS_RANGE"


def test_delta_neutral_carry_close_skips_attribution_without_value_error(tmp_path: Path) -> None:
    db = tmp_path / "carry_attr.db"
    t0 = 1_750_000_000_000
    eng = _engine(db)
    pos = eng.execute_carry_allocation("BTCUSDT", current_price=60_000.0, timestamp=t0, allocation_usd=500.0)
    assert pos is not None and pos.side == "DELTA_NEUTRAL_CARRY"
    assert eng.close_position(pos.position_id, exit_price=60_100.0, timestamp=t0 + 3_600_000, reason="CARRY_EXIT") is not None
    assert _attr_rows(db) == []


def test_close_position_rollback_reverts_extremes_and_skips_attribution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    db = tmp_path / "rollback_attr.db"
    t0 = 1_750_000_000_000
    t_en = t0 + DIRECTIONAL_BAR_MS
    eng = _engine(db)
    pos = eng.execute_directional_signal(_signal(entry=100.0, sl=95.0, tp=110.0, atr=2.0, ts_ms=t0), 100.0, t0)
    assert pos is not None
    assert eng.update_market_tick("BTCUSDT", high=101.2, low=99.2, close=100.5, timestamp=t_en + 60_000) == []

    prev_hi, prev_lo, prev_pnl, prev_fees = pos.highest_price, pos.lowest_price, pos.realized_pnl, pos.fees_paid
    monkeypatch.setattr(eng, "_save_position_and_trade", lambda *_a, **_k: (_ for _ in ()).throw(sqlite3.OperationalError("disk err")))

    assert eng.close_position(pos.position_id, exit_price=108.0, timestamp=t_en + 120_000, reason="MANUAL_CLOSE") is None
    assert pos.position_id in eng.positions and pos.status == "OPEN"
    assert (pos.highest_price, pos.lowest_price, pos.realized_pnl, pos.fees_paid) == pytest.approx(
        (prev_hi, prev_lo, prev_pnl, prev_fees)
    )
    assert eng.close_position(pos.position_id, exit_price=92.0, timestamp=t_en + 180_000, reason="MANUAL_CLOSE") is None
    assert (pos.highest_price, pos.lowest_price) == pytest.approx((prev_hi, prev_lo))
    assert _attr_rows(db) == []


# ---- Remediation Round 1 targeted behavioral contracts ----


def test_legacy_db_tp1_hit_be_sl_uses_entry_atr_fallback(tmp_path: Path) -> None:
    db, t_en = tmp_path / "legacy_be.db", 1_750_000_000_000
    _seed_regimes(db, [(t_en, "BULL_TREND")])
    with sqlite3.connect(str(db)) as con:
        con.execute(
            "CREATE TABLE paper_positions ("
            "position_id TEXT PRIMARY KEY, symbol TEXT NOT NULL, side TEXT NOT NULL, "
            "entry_price REAL NOT NULL, current_price REAL NOT NULL, quantity REAL NOT NULL, "
            "notional REAL NOT NULL, stop_loss REAL, take_profit REAL, unrealized_pnl REAL, "
            "realized_pnl REAL, funding_collected REAL, fees_paid REAL, entry_timestamp INTEGER, "
            "strategy_type TEXT, status TEXT NOT NULL, tp1_price REAL DEFAULT 0.0, tp1_hit INTEGER DEFAULT 0, "
            "tp2_price REAL DEFAULT 0.0, initial_quantity REAL DEFAULT 0.0, leverage REAL DEFAULT 1.0, "
            "tp3_price REAL DEFAULT 0.0, tp2_hit INTEGER DEFAULT 0, tp1_fraction REAL DEFAULT 0.5, "
            "tp2_fraction REAL DEFAULT 0.0, trailing_active INTEGER DEFAULT 0, "
            "trailing_stop_price REAL DEFAULT 0.0, trailing_atr_mult REAL DEFAULT 0.0, entry_atr REAL DEFAULT 0.0)"
        )
        con.execute(
            "INSERT INTO paper_positions VALUES ("
            "'leg_be','BTCUSDT','LONG',100.0,101.0,0.6,100.0,100.12,108.0,0.6,0.8,0.0,0.10,?,'DIRECTIONAL','OPEN',"
            "103.0,1,106.0,1.0,1.0,0.0,0,0.4,0.3,0,0.0,1.2,2.0)", (t_en,),
        )
        con.commit()

    eng = _engine(db, restore=True)
    pos = eng.positions["leg_be"]
    assert pos.tp1_hit is True and pos.stop_loss == pytest.approx(100.12) and pos.initial_stop_loss == 0.0
    assert eng.close_position("leg_be", exit_price=100.12, timestamp=t_en + 60_000, reason="BREAKEVEN_STOP") is not None
    closed, rows = eng.closed_positions[-1], _attr_rows(db)
    sl_dist = 2.0 * STRATEGY_PROFILES["DIRECTIONAL"].sl_atr_mult
    risk_usd = 1.0 * sl_dist
    assert len(rows) == 1
    assert rows[0]["realized_r"] == pytest.approx(closed.realized_pnl / risk_usd, rel=1e-9) and abs(rows[0]["realized_r"]) < 1.0
    assert rows[0]["mfe_r"] == pytest.approx((101.0 - 100.0) / sl_dist, rel=1e-9)
    assert rows[0]["total_cost_r"] == pytest.approx(closed.fees_paid / risk_usd, rel=1e-9)


def test_horizon_timeout_bar_high_low_does_not_pollute_mfe_mae(tmp_path: Path) -> None:
    db, t0 = tmp_path / "timeout_mfe.db", 1_750_000_000_000
    t_en = t0 + DIRECTIONAL_BAR_MS
    eng = _engine(db)
    pos = eng.execute_directional_signal(_signal(entry=100.0, sl=98.0, atr=1.0, ts_ms=t0), 100.0, t0)
    assert pos is not None
    entry, sl_dist = pos.entry_price, abs(pos.entry_price - pos.initial_stop_loss)
    assert eng.update_market_tick("BTCUSDT", high=101.0, low=99.5, close=100.4, timestamp=t_en + 60_000) == []

    t_timeout = t_en + DIRECTIONAL_MAX_HOLDING_BARS * DIRECTIONAL_BAR_MS
    tr = eng.update_market_tick("BTCUSDT", high=105.0, low=96.0, close=104.0, timestamp=t_timeout, open_price=100.4)
    assert any(t.action == "HORIZON_TIMEOUT" for t in tr)
    closed, rows = eng.closed_positions[-1], _attr_rows(db)
    assert closed.highest_price == pytest.approx(101.0) and closed.lowest_price == pytest.approx(99.5)
    assert len(rows) == 1
    assert rows[0]["mfe_r"] == pytest.approx((101.0 - entry) / sl_dist, rel=1e-9)
    assert rows[0]["mae_r"] == pytest.approx((99.5 - entry) / sl_dist, rel=1e-9)


def test_unknown_and_whitespace_regime_falls_back_to_market_regime_table(tmp_path: Path) -> None:
    db, t0 = tmp_path / "regime_unknown.db", 1_750_000_000_000
    t_en, t_cl, t_unk = t0 + DIRECTIONAL_BAR_MS, t0 + DIRECTIONAL_BAR_MS + 60_000, t0 + DIRECTIONAL_BAR_MS + 120_000
    _seed_regimes(db, [(t_en, "BULL_TREND"), (t_cl, "BEAR_TREND"), (t_unk, "UNKNOWN")])
    eng = _engine(db)

    p1 = eng.execute_directional_signal(_signal("BTCUSDT", "BUY", ts_ms=t0, metrics={"regime": "UNKNOWN"}), 100.0, t0)
    p2 = eng.execute_directional_signal(_signal("ETHUSDT", "BUY", ts_ms=t0, metrics={"regime": "   "}), 100.0, t0)
    assert p1 is not None and p1.entry_regime == "BULL_TREND"
    assert p2 is not None and p2.entry_regime == "BULL_TREND"

    p2.entry_regime = "  unknown  "
    assert eng.close_position(p2.position_id, exit_price=101.0, timestamp=t_cl, reason="MANUAL_CLOSE") is not None
    rows = _attr_rows(db)
    assert len(rows) == 1 and rows[0]["regime"] == "BULL_TREND" and rows[0]["live_regime"] == "BEAR_TREND"
    assert eng._resolve_regime_for_ts(t_unk) == "SIDEWAYS_RANGE"


def test_binance_backfill_moving_30d_edge_recomputes_and_closes_conn_on_stop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    horizon_ms, margin_ms = 30 * 24 * 3600 * 1000, 300_000
    now_s = [1_750_000_000.0]
    db_path, stop_ev, created = tmp_path / "moving_edge.db", threading.Event(), []
    real_connect = mc.connect

    def _rec_connect() -> sqlite3.Connection:
        c = real_connect(); created.append(c); return c

    inc_starts: Dict[str, Optional[int]] = {}
    bf_ends: List[Optional[int]] = []

    def _fake_fetch(_c: Any, sym: str, _ep: str, _k: str, start_ms: Optional[int] = None, end_ms: Optional[int] = None, **_kw: Any) -> Tuple[int, Optional[int]]:
        if sym == "BFUSDT":
            bf_ends.append(end_ms)
            edge_before = int(now_s[0] * 1000) - horizon_ms + margin_ms
            now_s[0] += 600.0  # advance clock 10m -> moving 30d edge passes oldest-1
            return 10, edge_before + 100_000
        inc_starts[sym] = start_ms
        now_s[0] += 600.0  # advance clock 10m between symbols
        return 0, None

    monkeypatch.setattr(mc, "DB_PATH", str(db_path))
    monkeypatch.setattr(mc, "STOP", stop_ev)
    monkeypatch.setattr(mc, "_binance_400_cache", {})
    monkeypatch.setattr(mc, "SYMBOLS", ["INC1USDT", "INC2USDT", "BFUSDT"])
    monkeypatch.setattr(mc, "BINANCE_KINDS", {"openInterestHist": "oi"})
    monkeypatch.setattr(mc, "connect", _rec_connect)
    monkeypatch.setattr(mc, "binance_fetch", _fake_fetch)
    monkeypatch.setattr(mc.time, "sleep", lambda *_a: None)
    monkeypatch.setattr(mc.time, "time", lambda: now_s[0])
    monkeypatch.setattr(stop_ev, "wait", lambda *_a: (stop_ev.set(), True)[1])

    c0 = real_connect()
    stale = int(now_s[0] * 1000) - 45 * 24 * 3600 * 1000
    c0.executemany("INSERT INTO binance_series VALUES (?,?,?,?,?,?)", [(stale, "INC1USDT", "oi", 1.0, 1.0, None), (stale, "INC2USDT", "oi", 1.0, 1.0, None)])
    c0.commit(); c0.close()

    mc.binance_backfill_and_update()
    assert inc_starts["INC2USDT"] == (inc_starts["INC1USDT"] or 0) + 600_000
    assert len(bf_ends) == 1  # stopped cleanly at moving 30d+5m edge without out-of-window page 2
    assert len(created) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        created[0].execute("SELECT 1")
