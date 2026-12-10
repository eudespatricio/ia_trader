"""
data/microstructure_reader.py — Read-only SQLite reader & frozen-index guard for microstructure.db.

Invariants:
- Strictly read-only (`file:<abspath>?mode=ro`, `uri=True`, `PRAGMA busy_timeout=5000`), always closed in `finally:`.
- Zero lookahead (`ts_ms <= now_ms`) and explicit freshness bounds (`BOOK_MAX_AGE_S`, `DERIVS_MAX_AGE_S`).
- Detects frozen `index_price` feeds (`IndexPriceStaleGuard`) while `mark_price` moves, without false-positive
  rejection when the market itself is completely flat (`mark_price` unchanged).
"""
from __future__ import annotations

import math
import os
import sqlite3
from typing import Any, Dict, List, Optional, Sequence, Tuple

from data.book_imbalance import compute_row_vol_weighted_imbalance
from db_conn import connect as _db_connect

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MICRO_DB = os.path.join(BASE_DIR, "datasets", "microstructure.db")

BOOK_MAX_AGE_S: float = 120.0
DERIVS_MAX_AGE_S: float = 180.0
INDEX_PRICE_STALE_TICKS: int = 3


def _finite_float(v: Any) -> Optional[float]:
    if v is None or isinstance(v, bool):
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _finite_pos(v: Any) -> Optional[float]:
    fv = _finite_float(v)
    return fv if (fv is not None and fv > 0.0) else None


class IndexPriceStaleGuard:
    """Tracks per-symbol `(mark_price, index_price)` ticks to detect frozen index feeds."""

    def __init__(self, stale_ticks_threshold: int = INDEX_PRICE_STALE_TICKS):
        self.stale_ticks_threshold: int = max(1, int(stale_ticks_threshold))
        self._state: Dict[str, Dict[str, Any]] = {}

    def observe(
        self,
        symbol: str,
        mark_price: Optional[float],
        index_price: Optional[float],
        ts_ms: Optional[int] = None,
    ) -> Tuple[bool, int]:
        sym = str(symbol or "").upper().strip()
        idx = _finite_pos(index_price)
        mk = _finite_float(mark_price)
        if idx is None:
            return (True, self.stale_ticks_threshold)

        st = self._state.get(sym)
        if st is None:
            self._state[sym] = {
                "last_index": idx,
                "last_mark": mk,
                "stale_ticks": 0,
                "mark_moved": False,
                "last_ts": ts_ms,
            }
            return (False, 0)

        if idx != st["last_index"]:
            st["last_index"] = idx
            st["last_mark"] = mk
            st["stale_ticks"] = 0
            st["mark_moved"] = False
            st["last_ts"] = ts_ms
            return (False, 0)

        if mk is not None and st["last_mark"] is not None and mk != st["last_mark"]:
            st["mark_moved"] = True
        if mk is not None:
            st["last_mark"] = mk
        st["last_ts"] = ts_ms

        if st["mark_moved"]:
            st["stale_ticks"] += 1
        n_ticks = int(st["stale_ticks"]) if st["mark_moved"] else 0
        return (bool(st["mark_moved"] and n_ticks >= self.stale_ticks_threshold), n_ticks)

    def reset(self, symbol: Optional[str] = None) -> None:
        if symbol is None:
            self._state.clear()
        else:
            self._state.pop(str(symbol).upper().strip(), None)


def is_index_series_stale(
    rows: Sequence[Tuple[Any, ...]],
    stale_ticks_threshold: int = INDEX_PRICE_STALE_TICKS,
) -> Tuple[bool, int]:
    """Replays 2-tuples `(mark, index)` or 3-tuples `(ts_ms, mark, index)` chronologically."""
    if not rows:
        return (False, 0)
    guard = IndexPriceStaleGuard(stale_ticks_threshold=stale_ticks_threshold)
    ordered: List[Tuple[Any, ...]] = list(rows)
    if all(len(r) >= 3 and r[0] is not None for r in ordered):
        ordered.sort(key=lambda r: float(r[0]))
    res: Tuple[bool, int] = (False, 0)
    for r in ordered:
        if len(r) >= 3:
            ts_val = int(r[0]) if r[0] is not None else None
            res = guard.observe("_SERIES_", r[1], r[2], ts_ms=ts_val)
        elif len(r) == 2:
            res = guard.observe("_SERIES_", r[0], r[1])
    return res


class MicrostructureReader:
    """Strictly read-only SQLite accessor for `book_features` and `derivs`."""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path: str = db_path or DEFAULT_MICRO_DB

    def _connect_ro(self) -> Optional[sqlite3.Connection]:
        if not self.db_path or not os.path.exists(self.db_path):
            return None
        abs_path = os.path.abspath(self.db_path)
        con = _db_connect(f"file:{abs_path}?mode=ro", uri=True, timeout=5.0)
        con.execute("PRAGMA query_only=ON")
        con.execute("PRAGMA busy_timeout=5000")
        return con

    def get_fresh_book(
        self,
        symbol: str,
        now_ms: int,
        max_age_s: float = BOOK_MAX_AGE_S,
    ) -> Optional[Dict[str, Any]]:
        sym = str(symbol or "").upper().strip()
        con: Optional[sqlite3.Connection] = None
        try:
            con = self._connect_ro()
            if con is None:
                return None
            cur = con.execute(
                "SELECT * FROM book_features WHERE symbol=? AND ts_ms<=? ORDER BY ts_ms DESC LIMIT 1",
                (sym, int(now_ms)),
            )
            row = cur.fetchone()
            if not row or cur.description is None:
                return None
            cols = [d[0] for d in cur.description]
            data = dict(zip(cols, row))
            ts_ms = int(data["ts_ms"])
            age_ms = int(now_ms) - ts_ms
            if age_ms < 0 or age_ms > float(max_age_s) * 1000.0:
                return None
            data["ts_ms"] = ts_ms
            data["age_s"] = age_ms / 1000.0
            imb_vw, meta_vw = compute_row_vol_weighted_imbalance(data)
            data["book_imb_vw"] = float(imb_vw)
            data["book_imb_saturated"] = bool(meta_vw["saturated"])
            return data
        except sqlite3.Error:
            return None
        finally:
            if con is not None:
                con.close()

    def get_fresh_derivs_and_basis(
        self,
        symbol: str,
        now_ms: int,
        max_age_s: float = DERIVS_MAX_AGE_S,
        stale_index_ticks: int = INDEX_PRICE_STALE_TICKS,
    ) -> Dict[str, Any]:
        sym = str(symbol or "").upper().strip()
        out: Dict[str, Any] = {
            "ts_ms": None,
            "age_s": None,
            "fresh": False,
            "basis_valid": False,
            "basis_bps": None,
            "funding_rate": None,
            "mark_price": None,
            "index_price": None,
            "index_stale_ticks": 0,
            "reason": "no_derivs",
        }
        con: Optional[sqlite3.Connection] = None
        try:
            con = self._connect_ro()
            if con is None:
                out["reason"] = "db_unavailable"
                return out
            limit_n = max(int(stale_index_ticks) + 2, 5)
            rows = con.execute(
                "SELECT ts_ms, funding_rate, mark_price, index_price FROM derivs "
                "WHERE symbol=? AND ts_ms<=? ORDER BY ts_ms DESC LIMIT ?",
                (sym, int(now_ms), limit_n),
            ).fetchall()
            if not rows:
                return out

            latest = rows[0]
            ts_ms = int(latest[0])
            age_ms = int(now_ms) - ts_ms
            age_s = age_ms / 1000.0
            mk = _finite_pos(latest[2])
            ix = _finite_pos(latest[3])
            out["ts_ms"] = ts_ms
            out["age_s"] = age_s
            out["funding_rate"] = _finite_float(latest[1])
            out["mark_price"] = mk
            out["index_price"] = ix

            chrono = [(int(r[0]), r[2], r[3]) for r in reversed(rows)]
            idx_stale, n_stale = is_index_series_stale(chrono, stale_ticks_threshold=stale_index_ticks)
            out["index_stale_ticks"] = int(n_stale)

            if age_ms < 0 or age_s > float(max_age_s):
                out["reason"] = "derivs_stale"
                return out

            out["fresh"] = True
            if idx_stale or n_stale >= int(stale_index_ticks) or ix is None:
                out["reason"] = "stale_index_price"
                return out
            if mk is None:
                out["reason"] = "invalid_mark_price"
                return out

            basis_bps = ((mk - ix) / ix) * 10_000.0
            if not math.isfinite(basis_bps):
                out["reason"] = "invalid_basis"
                return out
            out["basis_valid"] = True
            out["basis_bps"] = float(basis_bps)
            out["reason"] = "ok"
            return out
        except sqlite3.Error:
            out["reason"] = "db_error"
            return out
        finally:
            if con is not None:
                con.close()

    def get_cvd_window(
        self,
        symbol: str,
        now_ms: int,
        window_ms: int = 300_000,
        max_stale_s: float = BOOK_MAX_AGE_S,
    ) -> Dict[str, Any]:
        """Aggregates causal `(now_ms - window_ms, now_ms]` buy/sell notional & CVD from `tick_agg`."""
        sym = str(symbol or "").upper().strip()
        out: Dict[str, Any] = {
            "fresh": False,
            "cvd_usd": 0.0,
            "buy_notional": 0.0,
            "sell_notional": 0.0,
            "total_notional": 0.0,
            "buy_ratio": None,
            "n_minutes": 0,
            "latest_minute_ms": None,
            "age_s": None,
            "reason": "no_ticks",
        }
        if not sym or int(window_ms) <= 0:
            out["reason"] = "invalid_args"
            return out

        con: Optional[sqlite3.Connection] = None
        try:
            con = self._connect_ro()
            if con is None:
                out["reason"] = "db_unavailable"
                return out
            now_i = int(now_ms)
            start_i = now_i - int(window_ms)
            max_closed_minute_ms = now_i - 60_000
            latest_row = con.execute(
                "SELECT MAX(minute_ms) FROM tick_agg WHERE symbol=? AND minute_ms<=? AND minute_ms>?",
                (sym, max_closed_minute_ms, start_i),
            ).fetchone()
            if not latest_row or latest_row[0] is None:
                return out

            latest_minute_ms = int(latest_row[0])
            anchor_end_ms = latest_minute_ms + 60_000
            anchor_start_ms = anchor_end_ms - int(window_ms)
            row = con.execute(
                "SELECT COUNT(*), COALESCE(SUM(buy_notional), 0.0), COALESCE(SUM(sell_notional), 0.0) "
                "FROM tick_agg WHERE symbol=? AND minute_ms<=? AND minute_ms>?",
                (sym, latest_minute_ms, anchor_start_ms),
            ).fetchone()
            if not row or int(row[0] or 0) == 0:
                return out

            n_minutes = int(row[0])
            buy_notional = _finite_float(row[1]) or 0.0
            sell_notional = _finite_float(row[2]) or 0.0
            total_notional = buy_notional + sell_notional
            cvd_usd = buy_notional - sell_notional
            age_s = max(0.0, (now_i - anchor_end_ms) / 1000.0)

            out["n_minutes"] = n_minutes
            out["buy_notional"] = float(buy_notional)
            out["sell_notional"] = float(sell_notional)
            out["total_notional"] = float(total_notional)
            out["cvd_usd"] = float(cvd_usd)
            out["buy_ratio"] = float(buy_notional / total_notional) if total_notional > 0.0 else None
            out["latest_minute_ms"] = latest_minute_ms
            out["age_s"] = float(age_s)

            if latest_minute_ms + 60_000 > now_i:
                out["reason"] = "future_tick"
                return out
            if total_notional <= 0.0:
                out["reason"] = "zero_notional"
                return out
            if age_s > float(max_stale_s):
                out["reason"] = "cvd_stale"
                return out

            out["fresh"] = True
            out["reason"] = "ok"
            return out
        except sqlite3.Error:
            out["reason"] = "db_error"
            return out
        finally:
            if con is not None:
                con.close()
