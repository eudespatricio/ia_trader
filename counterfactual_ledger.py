"""
counterfactual_ledger.py - Zero-lookahead counterfactual shadow ledger & scorer.

Tracks rejected candidate signals across strategies and scores multi-horizon
(15m/1h/2h/4h) R-multiples plus path excursion metrics (MFE, MAE, MAE before +0.5R,
and conservative SL-before-TP tie-break) strictly from read-only microstructure data.
"""

from __future__ import annotations

from contextlib import closing
import json
import logging
import math
import os
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple

from db_conn import connect as _db_connect

logger = logging.getLogger("ia_trader.counterfactual_ledger")

COUNTERFACTUAL_MAX_TICK_AGE_MS: int = 60_000
COUNTERFACTUAL_HORIZONS_MS: Dict[str, int] = {
    "15m": 900_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
}
COUNTERFACTUAL_SCORE_INTERVAL_S: float = 900.0
_EXPIRE_GRACE_MS: int = 900_000


def _clean_positive_optional(val: Optional[float]) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if (math.isfinite(fval) and fval > 0.0) else None


def _serialize_votes(agent_votes: Optional[List[Any]]) -> str:
    if not agent_votes:
        return "[]"
    out: List[Dict[str, Any]] = []
    for item in agent_votes:
        if hasattr(item, "to_dict"):
            out.append(item.to_dict())
        elif isinstance(item, dict):
            out.append(item)
    return json.dumps(out)


class CounterfactualLedger:
    """Persistent counterfactual shadow ledger with strict zero-lookahead RO scoring."""

    def __init__(
        self,
        db_path: str = "datasets/market_cache.db",
        micro_db_path: Optional[str] = None,
        max_tick_age_ms: int = COUNTERFACTUAL_MAX_TICK_AGE_MS,
    ) -> None:
        self.db_path = str(db_path)
        self.micro_db_path = str(micro_db_path) if micro_db_path is not None else None
        self.max_tick_age_ms = int(max_tick_age_ms)

    def _get_connection(self) -> sqlite3.Connection:
        parent = os.path.dirname(os.path.abspath(self.db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        conn = _db_connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        return conn

    def ensure_table(self) -> None:
        """Creates `counterfactual_ledger` table and indexes idempotently."""
        with closing(self._get_connection()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS counterfactual_ledger (
                    cf_id TEXT PRIMARY KEY,
                    ts_ms INTEGER NOT NULL,
                    strategy TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    regime TEXT,
                    ref_price REAL NOT NULL,
                    sl_hyp REAL,
                    tp_hyp REAL,
                    reject_stage TEXT NOT NULL,
                    sub_rule TEXT,
                    agent_votes_json TEXT,
                    micro_snapshot_json TEXT,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    r_15m REAL, r_1h REAL, r_2h REAL, r_4h REAL,
                    mfe_r REAL, mae_r REAL, mae_before_05r REAL,
                    hit_tp1_first INTEGER, tick_age_ms INTEGER, scored_at INTEGER
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_cf_status_ts ON counterfactual_ledger(status, ts_ms)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_cf_sub_rule ON counterfactual_ledger(sub_rule)")
            conn.commit()

    def record_counterfactual(
        self,
        ts_ms: int,
        strategy: str,
        symbol: str,
        side: str,
        ref_price: float,
        reject_stage: str,
        *,
        sl_hyp: Optional[float] = None,
        tp_hyp: Optional[float] = None,
        regime: str = "UNKNOWN",
        sub_rule: str = "",
        agent_votes: Optional[List[Any]] = None,
        micro_snapshot: Optional[Dict[str, Any]] = None,
        cf_id: Optional[str] = None,
    ) -> str:
        """Validates and inserts a rejected signal (`INSERT OR IGNORE` preserves scored rows)."""
        side_raw = str(side or "").strip().upper()
        if side_raw in ("BUY", "LONG"):
            norm_side = "BUY"
        elif side_raw in ("SELL", "SHORT"):
            norm_side = "SELL"
        else:
            raise ValueError(f"Invalid counterfactual side: {side!r}")

        if isinstance(ref_price, bool) or ref_price is None:
            raise ValueError(f"Invalid counterfactual ref_price: {ref_price!r}")
        try:
            px = float(ref_price)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid counterfactual ref_price: {ref_price!r}") from exc
        if not math.isfinite(px) or px <= 0.0:
            raise ValueError(f"Non-positive or non-finite ref_price: {ref_price!r}")

        norm_sym = str(symbol or "").strip().upper()
        if not norm_sym:
            raise ValueError("Counterfactual symbol cannot be empty")

        ts_int = int(ts_ms)
        norm_strat = str(strategy or "").strip().upper() or "UNKNOWN"
        norm_stage = str(reject_stage or "").strip() or "UNKNOWN"
        eff_cf_id = (
            str(cf_id).strip()
            if (cf_id is not None and str(cf_id).strip())
            else f"{norm_strat}:{norm_sym}:{norm_side}:{ts_int}:{norm_stage}"
        )
        clean_sl = _clean_positive_optional(sl_hyp)
        clean_tp = _clean_positive_optional(tp_hyp)
        votes_json = _serialize_votes(agent_votes)
        micro_json = json.dumps(micro_snapshot if isinstance(micro_snapshot, dict) else {})

        self.ensure_table()
        with closing(self._get_connection()) as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO counterfactual_ledger (
                    cf_id, ts_ms, strategy, symbol, side, regime,
                    ref_price, sl_hyp, tp_hyp, reject_stage, sub_rule,
                    agent_votes_json, micro_snapshot_json, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING')
                """,
                (
                    eff_cf_id, ts_int, norm_strat, norm_sym, norm_side,
                    str(regime or "UNKNOWN").strip(), px, clean_sl, clean_tp,
                    norm_stage, str(sub_rule or "").strip(), votes_json, micro_json,
                ),
            )
            conn.commit()
        return eff_cf_id

    @staticmethod
    def _resolve_horizon_tick(
        micro_conn: sqlite3.Connection,
        has_book: bool,
        has_tick: bool,
        symbol: str,
        target_ms: int,
        cap_ms: int,
        eff_age_ms: int,
    ) -> Optional[Tuple[int, float]]:
        min_ts = target_ms - eff_age_ms
        if has_book:
            row = micro_conn.execute(
                "SELECT ts_ms, mid FROM book_features "
                "WHERE symbol = ? AND ts_ms <= ? AND ts_ms >= ? AND mid > 0 ORDER BY ts_ms DESC LIMIT 1",
                (symbol, cap_ms, min_ts),
            ).fetchone()
            if row is not None and row[1] is not None:
                return int(row[0]), float(row[1])
        if has_tick:
            row = micro_conn.execute(
                "SELECT minute_ms + 60000, vwap FROM tick_agg "
                "WHERE symbol = ? AND (minute_ms + 60000) <= ? AND (minute_ms + 60000) >= ? AND vwap > 0 "
                "ORDER BY minute_ms DESC LIMIT 1",
                (symbol, cap_ms, min_ts),
            ).fetchone()
            if row is not None and row[1] is not None:
                return int(row[0]), float(row[1])
        return None

    @staticmethod
    def _load_causal_path(
        micro_conn: sqlite3.Connection,
        has_book: bool,
        has_tick: bool,
        symbol: str,
        start_exclusive_ms: int,
        end_inclusive_ms: int,
    ) -> List[Tuple[int, float]]:
        if end_inclusive_ms <= start_exclusive_ms:
            return []
        book_pts: List[Tuple[int, float]] = []
        if has_book:
            rows = micro_conn.execute(
                "SELECT ts_ms, mid FROM book_features "
                "WHERE symbol = ? AND ts_ms > ? AND ts_ms <= ? AND mid > 0 ORDER BY ts_ms ASC",
                (symbol, start_exclusive_ms, end_inclusive_ms),
            ).fetchall()
            book_pts = [(int(r[0]), float(r[1])) for r in rows if r[1] is not None]
        if not has_tick:
            return book_pts
        t_rows = micro_conn.execute(
            "SELECT minute_ms + 60000, vwap FROM tick_agg "
            "WHERE symbol = ? AND (minute_ms + 60000) > ? AND (minute_ms + 60000) <= ? AND vwap > 0 "
            "ORDER BY minute_ms ASC",
            (symbol, start_exclusive_ms, end_inclusive_ms),
        ).fetchall()
        tick_pts = [(int(r[0]), float(r[1])) for r in t_rows if r[1] is not None]
        if not book_pts or not tick_pts:
            return book_pts or tick_pts
        covered_minutes = {(ts - 1) // 60_000 for ts, _ in book_pts}
        extra = [(c_ms, vwap) for c_ms, vwap in tick_pts if ((c_ms - 60_000) // 60_000) not in covered_minutes]
        return sorted(book_pts + extra, key=lambda x: x[0]) if extra else book_pts

    def score_pending(
        self,
        now_ms: Optional[int] = None,
        *,
        limit: int = 200,
        max_tick_age_ms: Optional[int] = None,
    ) -> Dict[str, int]:
        """Scores pending/partial counterfactuals strictly without lookahead via RO micro DB."""
        counts = {"checked": 0, "scored": 0, "partial": 0, "skipped_stale": 0, "expired": 0}
        if not self.micro_db_path or not os.path.exists(self.micro_db_path) or not os.path.exists(self.db_path):
            return counts

        eff_now = int(time.time() * 1000) if now_ms is None else int(now_ms)
        eff_age = int(self.max_tick_age_ms if max_tick_age_ms is None else max_tick_age_ms)
        with closing(self._get_connection()) as conn:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='counterfactual_ledger'").fetchone() is None:
                return counts
            pending_rows = conn.execute(
                "SELECT * FROM counterfactual_ledger WHERE status IN ('PENDING', 'PARTIAL') AND ts_ms <= ? "
                "ORDER BY ts_ms ASC LIMIT ?",
                (eff_now, max(1, int(limit))),
            ).fetchall()
        if not pending_rows:
            return counts

        updates: List[Tuple[Any, ...]] = []
        micro_conn = sqlite3.connect(f"file:{os.path.abspath(self.micro_db_path)}?mode=ro", uri=True, timeout=5.0)
        try:
            micro_conn.execute("PRAGMA query_only = ON")
            micro_conn.execute("PRAGMA busy_timeout = 5000")
            m_tables = {str(r[0]) for r in micro_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            has_book, has_tick = ("book_features" in m_tables), ("tick_agg" in m_tables)
            h4h_ms = COUNTERFACTUAL_HORIZONS_MS["4h"]

            for row in pending_rows:
                counts["checked"] += 1
                cf_id, ts_ms = str(row["cf_id"]), int(row["ts_ms"])
                sym, side = str(row["symbol"]).upper(), str(row["side"]).upper()
                sgn = 1.0 if side == "BUY" else -1.0
                ref_px = float(row["ref_price"])
                sl_hyp = _clean_positive_optional(row["sl_hyp"])
                tp_hyp = _clean_positive_optional(row["tp_hyp"])
                denom = max(abs(ref_px - sl_hyp), ref_px * 0.002) if (sl_hyp is not None and sl_hyp != ref_px) else ref_px * 0.01

                h_vals: Dict[str, Optional[float]] = {}
                latest_age_ms: Optional[int] = int(row["tick_age_ms"]) if row["tick_age_ms"] is not None else None
                for h_name, h_ms in COUNTERFACTUAL_HORIZONS_MS.items():
                    col, target_ms = f"r_{h_name}", ts_ms + h_ms
                    if eff_now < target_ms:
                        h_vals[col] = None
                    elif row[col] is not None:
                        h_vals[col] = float(row[col])
                    else:
                        resolved = self._resolve_horizon_tick(micro_conn, has_book, has_tick, sym, target_ms, min(eff_now, target_ms), eff_age)
                        if resolved is not None:
                            px_ts, px = resolved
                            h_vals[col] = float(sgn * (px - ref_px) / denom)
                            latest_age_ms = int(target_ms - px_ts)
                        else:
                            h_vals[col] = None
                            counts["skipped_stale"] += 1

                any_scored = any(v is not None for v in h_vals.values())
                if not any_scored:
                    if eff_now >= (ts_ms + h4h_ms + _EXPIRE_GRACE_MS):
                        counts["expired"] += 1
                        updates.append(("EXPIRED_STALE", None, None, None, None, row["mfe_r"], row["mae_r"], row["mae_before_05r"], row["hit_tp1_first"], latest_age_ms, eff_now, cf_id))
                    continue

                path_pts = self._load_causal_path(micro_conn, has_book, has_tick, sym, ts_ms, min(eff_now, ts_ms + h4h_ms))
                mfe_r, mae_r, mae_before_05r = 0.0, 0.0, 0.0
                reached_05r = False
                has_sl_tp = sl_hyp is not None and tp_hyp is not None
                hit_tp1_first: Optional[int] = None

                for _, px in path_pts:
                    r_pt = sgn * (px - ref_px) / denom
                    mfe_r = max(mfe_r, r_pt)
                    mae_r = min(mae_r, r_pt)
                    if not reached_05r:
                        if r_pt >= 0.5:
                            reached_05r = True
                        else:
                            mae_before_05r = min(mae_before_05r, r_pt)
                    if has_sl_tp and hit_tp1_first is None:
                        sl_hit = (px <= sl_hyp) if side == "BUY" else (px >= sl_hyp)
                        tp_hit = (px >= tp_hyp) if side == "BUY" else (px <= tp_hyp)
                        if sl_hit:
                            hit_tp1_first = 0
                        elif tp_hit:
                            hit_tp1_first = 1

                if h_vals["r_4h"] is not None or eff_now >= (ts_ms + h4h_ms + eff_age):
                    new_status = "SCORED"
                    counts["scored"] += 1
                else:
                    new_status = "PARTIAL"
                    counts["partial"] += 1
                updates.append((
                    new_status, h_vals["r_15m"], h_vals["r_1h"], h_vals["r_2h"], h_vals["r_4h"],
                    float(mfe_r), float(mae_r), float(mae_before_05r), hit_tp1_first, latest_age_ms, eff_now, cf_id,
                ))
        finally:
            micro_conn.close()

        if updates:
            with closing(self._get_connection()) as conn:
                conn.executemany(
                    "UPDATE counterfactual_ledger SET status=?, r_15m=?, r_1h=?, r_2h=?, r_4h=?, "
                    "mfe_r=?, mae_r=?, mae_before_05r=?, hit_tp1_first=?, tick_age_ms=?, scored_at=? WHERE cf_id=?",
                    updates,
                )
                conn.commit()
        return counts

    def fetch_scored(
        self,
        limit: int = 200,
        *,
        sub_rule: Optional[str] = None,
        strategy: Optional[str] = None,
        regime: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Returns scored/partial counterfactual rows matching optional filters."""
        if not os.path.exists(self.db_path):
            return []
        clauses, params = ["status IN ('SCORED', 'PARTIAL')"], []
        if sub_rule is not None:
            clauses.append("sub_rule = ?")
            params.append(str(sub_rule).strip())
        if strategy is not None:
            clauses.append("UPPER(strategy) = ?")
            params.append(str(strategy).strip().upper())
        if regime is not None:
            clauses.append("UPPER(regime) = ?")
            params.append(str(regime).strip().upper())
        params.append(max(1, int(limit)))
        sql = f"SELECT * FROM counterfactual_ledger WHERE {' AND '.join(clauses)} ORDER BY ts_ms DESC LIMIT ?"
        with closing(self._get_connection()) as conn:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='counterfactual_ledger'").fetchone() is None:
                return []
            return [dict(r) for r in conn.execute(sql, params).fetchall()]
