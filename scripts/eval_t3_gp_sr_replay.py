"""
scripts/eval_t3_gp_sr_replay.py — Strictly read-only OOS replay for Wave T3 (T3a S/R Gate, T3b Fast Regime, T3c GP Guards).

Invariants:
- Opens `market_cache.db`, `microstructure.db`, and `frontier_shadow.db` ONLY with `file:<abspath>?mode=ro` (`uri=True`),
  always closed in `finally:`. Zero writes, zero model mutations, zero lookahead (`ts <= decision_ts`).
"""
from __future__ import annotations

import math
import os
import sqlite3
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agents.gp_timing_guard import evaluate_gp_timing_guards  # noqa: E402
from agents.regime_classifier import MarketRegimeClassifier  # noqa: E402
from data.feature_engineering import FeatureEngineer  # noqa: E402
from data.microstructure_reader import MicrostructureReader  # noqa: E402
from scripts.run_paper_simulation import (  # noqa: E402
    DIRECTIONAL_MIN_DIST_SR_PCT,
    DIRECTIONAL_SR_BREAKOUT_CLEAR_PCT,
    PaperTradingDaemon,
)

MARKET_DB = os.path.join(ROOT, "datasets", "market_cache.db")
MICRO_DB = os.path.join(ROOT, "datasets", "microstructure.db")
SHADOW_DB = (
    "/home/eudespatricio/.gemini/antigravity/brain/"
    "780ed039-cb7b-48bb-9679-b74c7c9186b9/scratch/frontier_shadow/frontier_shadow.db"
)


def _ro_connect(path: str) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{os.path.abspath(path)}?mode=ro", uri=True, timeout=5.0)
    con.execute("PRAGMA busy_timeout=5000")
    return con


def _iso_to_ms(iso_str: str) -> int:
    return int(datetime.fromisoformat(iso_str).timestamp() * 1000)


def _ms_to_utc(ts_ms: Optional[int]) -> str:
    return "N/A" if ts_ms is None else datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _norm_side(side: str) -> str:
    s = str(side or "").strip().upper()
    return "BUY" if s in ("BUY", "LONG") else ("SELL" if s in ("SELL", "SHORT") else s)


def _load_candles_df(con: sqlite3.Connection, symbol: str, tf: str, end_ms: int, limit: int = 500) -> pd.DataFrame:
    for ex in ("binance", "bitget"):
        rows = con.execute(
            "SELECT timestamp, open, high, low, close, volume, quote_volume FROM candles "
            "WHERE exchange=? AND symbol=? AND timeframe=? AND timestamp<=? ORDER BY timestamp DESC LIMIT ?",
            (ex, symbol, tf, int(end_ms), int(limit)),
        ).fetchall()
        if rows:
            rows.reverse()
            return pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume", "quote_volume"])
    return pd.DataFrame()


def _attach_rsi_atr_5m(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True).copy()
    c, h, lo = out["close"].astype(float), out["high"].astype(float), out["low"].astype(float)
    delta = c.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rsi = 100.0 - (100.0 / (1.0 + gain / loss.replace(0.0, np.nan)))
    out["rsi_14"] = np.where(loss == 0.0, np.where(gain > 0.0, 100.0, 50.0), rsi).astype(float)
    prev_c = c.shift(1)
    tr = pd.concat([(h - lo), (h - prev_c).abs(), (lo - prev_c).abs()], axis=1).max(axis=1)
    out["atr_14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    return out


def _book_to_5m_df(b_ts: np.ndarray, b_px: np.ndarray) -> pd.DataFrame:
    if len(b_ts) == 0:
        return pd.DataFrame()
    bdf = pd.DataFrame({"timestamp": (b_ts.astype(np.int64) // 300_000) * 300_000, "px": b_px})
    agg = bdf.groupby("timestamp", as_index=False).agg(open=("px", "first"), high=("px", "max"), low=("px", "min"), close=("px", "last"))
    return _attach_rsi_atr_5m(agg)


def _summarize_r_metrics(records: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    n = len(records)
    if n == 0:
        return {"n_signals": 0, "win_rate": 0.0, "profit_factor": 0.0, "expectancy_r": 0.0, "avg_mae_r": 0.0, "avg_mfe_r": 0.0}
    rs = [float(r["r_net"]) for r in records]
    wins, losses = [x for x in rs if x > 0.0], [-x for x in rs if x < 0.0]
    gw, gl = float(sum(wins)), float(sum(losses))
    pf = (gw / gl) if gl > 1e-9 else (99.0 if gw > 0.0 else 0.0)
    return {
        "n_signals": n,
        "win_rate": (len(wins) / n) * 100.0,
        "profit_factor": pf,
        "expectancy_r": float(np.mean(rs)),
        "avg_mae_r": float(np.mean([float(r["mae_r"]) for r in records])),
        "avg_mfe_r": float(np.mean([float(r["mfe_r"]) for r in records])),
    }


def _score_bracket_path(direction: str, entry_px: float, risk_px: float, highs: np.ndarray, lows: np.ndarray, last_px: float) -> Tuple[float, float, float]:
    d = _norm_side(direction)
    r_unit = max(float(risk_px), entry_px * 0.005, 1e-9)
    if d == "BUY":
        mfe_r = max(0.0, float((np.max(highs) - entry_px) / r_unit))
        mae_r = max(0.0, float((entry_px - np.min(lows)) / r_unit))
        for hi, lo in zip(highs, lows):
            if (entry_px - lo) >= r_unit:
                return (-1.0, mae_r, mfe_r)
            if (hi - entry_px) >= 2.0 * r_unit:
                return (2.0, mae_r, mfe_r)
        return (float((last_px - entry_px) / r_unit), mae_r, mfe_r)
    mfe_r = max(0.0, float((entry_px - np.min(lows)) / r_unit))
    mae_r = max(0.0, float((np.max(highs) - entry_px) / r_unit))
    for hi, lo in zip(highs, lows):
        if (hi - entry_px) >= r_unit:
            return (-1.0, mae_r, mfe_r)
        if (entry_px - lo) >= 2.0 * r_unit:
            return (2.0, mae_r, mfe_r)
    return (float((entry_px - last_px) / r_unit), mae_r, mfe_r)


def run_check1_btc_sr_gate(con_mc: sqlite3.Connection, con_mi: sqlite3.Connection) -> Dict[str, Any]:
    t_start, t_end = _iso_to_ms("2026-12-01T09:00:00+00:00"), _iso_to_ms("2026-12-01T10:00:00+00:00")
    df_1h = _load_candles_df(con_mc, "BTCUSDT", "1h", end_ms=t_start - 3_600_000, limit=350)
    latest = FeatureEngineer().compute_all_features(df_1h.copy(), drop_na=True).iloc[-1].to_dict()
    ticks = con_mi.execute(
        "SELECT (ts_ms / 60000) * 60000 AS m_ms, AVG(mid) FROM book_features "
        "WHERE symbol='BTCUSDT' AND ts_ms>=? AND ts_ms<=? GROUP BY m_ms ORDER BY m_ms",
        (t_start, t_end),
    ).fetchall() or con_mc.execute(
        "SELECT timestamp, close FROM candles WHERE symbol='BTCUSDT' AND timeframe='5m' AND timestamp>=? AND timestamp<=? ORDER BY timestamp",
        (t_start, t_end),
    ).fetchall()
    bsl = float(latest.get("nearest_bsl") or 0.0)
    clear_px = bsl * (1.0 + DIRECTIONAL_SR_BREAKOUT_CLEAR_PCT / 100.0) if bsl > 0 else float("inf")
    old_b = sum(1 for _, px in ticks if PaperTradingDaemon._directional_near_sr_blocked("BUY", latest, live_price=None) is not None)
    new_b = sum(1 for _, px in ticks if PaperTradingDaemon._directional_near_sr_blocked("BUY", latest, live_price=float(px)) is not None)
    rel = sum(1 for _, px in ticks if bsl > 0 and float(px) > clear_px and PaperTradingDaemon._directional_near_sr_blocked("BUY", latest, live_price=float(px)) is None)
    return {
        "n_steps": len(ticks), "closed_1h_close": float(latest["close"]), "nearest_bsl": bsl,
        "static_dist_res_pct": float(latest.get("dist_resistance_pct") or 0.0),
        "min_px": float(min(r[1] for r in ticks)) if ticks else 0.0, "max_px": float(max(r[1] for r in ticks)) if ticks else 0.0,
        "old_blocks_buy": old_b, "new_blocks_buy": new_b, "released_post_bo": rel,
    }


def run_check2_btc_regime_lag(con_mc: sqlite3.Connection, reader: MicrostructureReader) -> Dict[str, Any]:
    t_start, t_end = _iso_to_ms("2026-12-01T01:30:00+00:00"), _iso_to_ms("2026-12-01T08:00:00+00:00")
    rec_row = con_mc.execute(
        "SELECT timestamp, btc_price FROM market_regime WHERE timestamp>=? AND timestamp<=? AND regime='BULL_TREND' ORDER BY timestamp LIMIT 1",
        (t_start, t_end),
    ).fetchone()
    rec_ts, rec_px = (int(rec_row[0]), float(rec_row[1] or 0.0)) if rec_row else (None, None)
    df_1h_all = _load_candles_df(con_mc, "BTCUSDT", "1h", end_ms=t_end, limit=400)
    df_15m_all = _load_candles_df(con_mc, "BTCUSDT", "15m", end_ms=t_end, limit=400)
    clf_fast = MarketRegimeClassifier(db_path=None)
    fast_ts: Optional[int] = None
    fast_px: Optional[float] = None
    for step_ts in range(t_start, t_end + 1, 900_000):
        h1_c = df_1h_all[df_1h_all["timestamp"] + 3_600_000 <= step_ts]
        m15_c = df_15m_all[df_15m_all["timestamp"] + 900_000 <= step_ts]
        if len(h1_c) < 50 or len(m15_c) < 25:
            continue
        cvd_60m = reader.get_cvd_window("BTCUSDT", step_ts, window_ms=3_600_000)
        cvd_usd = float(cvd_60m["cvd_usd"]) if cvd_60m.get("fresh") else None
        if clf_fast.classify_from_df(h1_c, symbol="BTCUSDT", df_15m=m15_c, btc_cvd_60m_usd=cvd_usd).regime == "BULL_TREND":
            fast_ts, fast_px = step_ts, float(m15_c["close"].iloc[-1])
            break
    lead_min = ((rec_ts - fast_ts) / 60_000.0) if (rec_ts and fast_ts) else 0.0
    return {"recorded_bull_ts": rec_ts, "recorded_bull_px": rec_px, "fast_bull_ts": fast_ts, "fast_bull_px": fast_px, "lead_minutes": lead_min}


def run_check3_gp_oos_replay(con_mc: sqlite3.Connection, con_mi: sqlite3.Connection, con_sh: sqlite3.Connection, reader: MicrostructureReader) -> Dict[str, Any]:
    cf_rows = con_sh.execute(
        "SELECT id, ts_ms, symbol, candidate_side, strategy, ref_price, sl_hyp, scored_1h_r, scored_2h_r FROM counterfactuals ORDER BY id"
    ).fetchall()
    sym_5m: Dict[str, pd.DataFrame] = {}
    sym_bk: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def _get_bk(sym: str) -> Tuple[np.ndarray, np.ndarray]:
        if sym not in sym_bk:
            rows = con_mi.execute("SELECT ts_ms, mid FROM book_features WHERE symbol=? AND mid>0 ORDER BY ts_ms", (sym,)).fetchall()
            arr = np.asarray(rows, dtype=float) if rows else np.empty((0, 2), dtype=float)
            sym_bk[sym] = (arr[:, 0], arr[:, 1]) if len(arr) else (np.empty(0), np.empty(0))
        return sym_bk[sym]

    def _get_5m(sym: str) -> pd.DataFrame:
        if sym not in sym_5m:
            raw = _load_candles_df(con_mc, sym, "5m", end_ms=9_999_999_999_999, limit=15_000)
            sym_5m[sym] = _attach_rsi_atr_5m(raw) if not raw.empty else _book_to_5m_df(*_get_bk(sym))
        return sym_5m[sym]

    cf_base, cf_t3, cf_details = [], [], []
    for cid, ts_ms, sym, c_side, strat, ref_px, sl_hyp, r1h, r2h in cf_rows:
        if str(strat) != "GOLDEN_POT":
            continue
        ts_i, d, entry = int(ts_ms), _norm_side(c_side), float(ref_px)
        risk = abs(entry - float(sl_hyp)) if float(sl_hyp or 0.0) > 0.0 else entry * 0.02
        pot_row = con_mc.execute(
            "SELECT setup_type, direction, dist_vwap_pct FROM golden_pots WHERE symbol=? AND timestamp<=? AND timestamp>=? ORDER BY timestamp DESC LIMIT 1",
            (sym, ts_i, ts_i - 1_800_000),
        ).fetchone()
        pot = {"symbol": sym, "setup_type": pot_row[0], "direction": pot_row[1], "dist_vwap_pct": float(pot_row[2])} if pot_row else {"symbol": sym, "setup_type": "SWING_BREAKOUT", "direction": d}
        df5 = _get_5m(sym)
        df5_c = df5[df5["timestamp"] + 300_000 <= ts_i] if not df5.empty else df5
        ok_t3, why_t3, _ = evaluate_gp_timing_guards(sym, d, df5_c, ts_i, pot=pot, reader=reader, live_price=entry)
        b_ts, b_px = _get_bk(sym)
        i0, i1 = int(np.searchsorted(b_ts, ts_i, side="right")), int(np.searchsorted(b_ts, ts_i + 7_200_000, side="right"))
        _, mae_r, mfe_r = _score_bracket_path(d, entry, risk, b_px[i0:i1], b_px[i0:i1], float(b_px[i1 - 1])) if i1 > i0 else (0.0, abs(min(0.0, float(r1h or 0.0))), max(0.0, float(r1h or 0.0)))
        r_net = float(r2h) if r2h is not None else float(r1h or 0.0)
        rec = {"r_net": r_net, "mae_r": mae_r, "mfe_r": mfe_r}
        cf_base.append(rec)
        if ok_t3:
            cf_t3.append(rec)
        cf_details.append((int(cid), sym, d, r_net, ok_t3, why_t3))

    gp_rows = con_mc.execute(
        "SELECT symbol, setup_type, direction, timestamp, last_price, dist_vwap_pct, amplitude_pct FROM ("
        "  SELECT symbol, setup_type, direction, timestamp, last_price, dist_vwap_pct, amplitude_pct, "
        "         ROW_NUMBER() OVER (PARTITION BY symbol, setup_type, direction, (timestamp / 900000) ORDER BY timestamp ASC, id ASC) AS rn "
        "  FROM golden_pots"
        ") WHERE rn = 1 ORDER BY timestamp ASC"
    ).fetchall()
    hist_base, hist_t3 = [], []
    for sym, setup_type, direction, ts_ms, last_px, dist_vwap, amp_pct in gp_rows:
        ts_i, entry = int(ts_ms), float(last_px)
        if entry <= 0.0 or not math.isfinite(entry):
            continue
        b_ts, b_px = _get_bk(sym)
        df5 = _get_5m(sym)
        i0, i1 = int(np.searchsorted(b_ts, ts_i, side="right")), int(np.searchsorted(b_ts, ts_i + 7_200_000, side="right"))
        highs = lows = np.empty(0, dtype=float)
        exit_px: Optional[float] = None
        if i1 > i0 and (b_ts[i1 - 1] - ts_i) >= 3_300_000:
            seg = b_px[i0:i1]
            highs, lows, exit_px = seg, seg, float(seg[-1])
        elif not df5.empty:
            fwd = df5[(df5["timestamp"] > ts_i) & (df5["timestamp"] <= ts_i + 7_200_000)]
            if len(fwd) >= 11:
                highs, lows, exit_px = fwd["high"].to_numpy(dtype=float), fwd["low"].to_numpy(dtype=float), float(fwd["close"].iloc[-1])
        if exit_px is None or len(highs) == 0:
            continue
        df5_c = df5[df5["timestamp"] + 300_000 <= ts_i] if not df5.empty else df5
        atr_v = float(df5_c["atr_14"].iloc[-1]) if (not df5_c.empty and math.isfinite(float(df5_c["atr_14"].iloc[-1]))) else entry * max(0.01, min(0.03, float(amp_pct or 6.0) / 400.0))
        r_net, mae_r, mfe_r = _score_bracket_path(direction, entry, max(1.5 * atr_v, entry * 0.008), highs, lows, exit_px)
        pot_d = {"symbol": sym, "setup_type": setup_type, "direction": direction, "dist_vwap_pct": float(dist_vwap)}
        ok_t3, _, _ = evaluate_gp_timing_guards(sym, direction, df5_c, ts_i, pot=pot_d, reader=reader, live_price=entry)
        rec = {"r_net": r_net, "mae_r": mae_r, "mfe_r": mfe_r}
        hist_base.append(rec)
        if ok_t3:
            hist_t3.append(rec)

    return {
        "n_cf_total": len(cf_rows), "cf_gp_base": _summarize_r_metrics(cf_base), "cf_gp_t3": _summarize_r_metrics(cf_t3),
        "cf_details": cf_details, "n_gp_dedup": len(gp_rows), "hist_base": _summarize_r_metrics(hist_base), "hist_t3": _summarize_r_metrics(hist_t3),
    }


def _fmt_row(label: str, m: Dict[str, float]) -> str:
    return f"| {label} | {int(m['n_signals'])} | {m['win_rate']:.1f}% | {m['profit_factor']:.2f} | {m['expectancy_r']:+.3f}R | {m['avg_mae_r']:.3f}R | {m['avg_mfe_r']:.3f}R |"


def main() -> int:
    for p in (MARKET_DB, MICRO_DB, SHADOW_DB):
        if not os.path.exists(p):
            print(f"[ERROR] Missing required DB: {p}", file=sys.stderr)
            return 1
    con_mc = con_mi = con_sh = None
    try:
        con_mc = _ro_connect(MARKET_DB)
        con_mi = _ro_connect(MICRO_DB)
        con_sh = _ro_connect(SHADOW_DB)
        reader = MicrostructureReader(MICRO_DB)
        c1, c2, c3 = run_check1_btc_sr_gate(con_mc, con_mi), run_check2_btc_regime_lag(con_mc, reader), run_check3_gp_oos_replay(con_mc, con_mi, con_sh, reader)
    finally:
        for c in (con_mc, con_mi, con_sh):
            if c is not None:
                c.close()

    print("# Wave T3 Read-Only OOS Replay Summary\n\n## 1. BTC S/R Gate Replay (2026-12-01 06:00-07:00 BRT / 09:00-10:00 UTC)\n| Metric | Value |\n|---|---|")
    print(f"| Minute steps evaluated | {c1['n_steps']} |")
    print(f"| Closed 08:00-09:00 UTC 1h Close / Nearest BSL | ${c1['closed_1h_close']:,.2f} / ${c1['nearest_bsl']:,.2f} (static dist={c1['static_dist_res_pct']:.2f}%, min={DIRECTIONAL_MIN_DIST_SR_PCT:.2f}%) |")
    print(f"| Live BTC Mid Range (09:00-10:00 UTC) | ${c1['min_px']:,.2f} -> ${c1['max_px']:,.2f} |")
    print(f"| Legacy Static S/R BUY Blocks | {c1['old_blocks_buy']} / {c1['n_steps']} |")
    print(f"| T3a Live S/R BUY Blocks (clear > +{DIRECTIONAL_SR_BREAKOUT_CLEAR_PCT:.2f}%) | {c1['new_blocks_buy']} / {c1['n_steps']} (released post-breakout={c1['released_post_bo']}) |\n")

    print("## 2. BTC Regime Lag Replay (2026-11-30 22:30 -> 2026-12-01 05:00 BRT / 01:30 -> 08:00 UTC)\n| Classifier | First `BULL_TREND` Transition | BTC Price | Lead Gained |\n|---|---|---|---|")
    print(f"| Recorded 1h `market_regime` | {_ms_to_utc(c2['recorded_bull_ts'])} | ${c2['recorded_bull_px']:,.2f} | baseline |")
    print(f"| T3b `classify_from_df` (1h + 15m + 60m CVD) | {_ms_to_utc(c2['fast_bull_ts'])} | ${c2['fast_bull_px']:,.2f} | +{c2['lead_minutes']:.0f} min |\n")

    print(f"## 3. GP Timing & Hygiene OOS Replay (Counterfactuals total={c3['n_cf_total']}, Deduped GP={c3['n_gp_dedup']})")
    print("| Cohort | n_signals | win_rate | profit_factor | expectancy_r | avg_mae_r | avg_mfe_r |\n|---|---:|---:|---:|---:|---:|---:|")
    print(_fmt_row("Counterfactuals GP — Baseline", c3["cf_gp_base"]))
    print(_fmt_row("Counterfactuals GP — T3-Guarded", c3["cf_gp_t3"]))
    print(_fmt_row("Historical `golden_pots` — Baseline", c3["hist_base"]))
    print(_fmt_row("Historical `golden_pots` — T3-Guarded", c3["hist_t3"]))
    print("\n### Counterfactuals GP Per-Signal Audit")
    for cid, sym, d, r_net, ok_t3, why in c3["cf_details"]:
        print(f"- CF#{cid:02d} `{sym}` `{d}`: outcome={r_net:+.2f}R -> `{'ALLOW' if ok_t3 else f'BLOCK({why})'}`")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
