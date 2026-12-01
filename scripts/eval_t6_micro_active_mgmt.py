"""
scripts/eval_t6_micro_active_mgmt.py — Read-only Wave T6 P2 diagnostic & active management replay.

Part A: Audits last 500 `book_features` rows/symbol comparing legacy `imb_5`/`imb_10` saturation
        vs `compute_row_vol_weighted_imbalance`, plus synthetic Bitget wide-tick cascade check.
Part B: Causal minute-by-minute active management replay (Static SL vs `FLOW_THESIS_INVERSION`
        2-tick early-cut) across micro-covered closed `paper_positions` and all 8 Frontier positions.

Safety: Strictly read-only SQLite (`?mode=ro`, `uri=True`, `PRAGMA query_only=ON`,
        `PRAGMA busy_timeout=5000`, closed in `finally:`). Zero DB mutations.
"""
from __future__ import annotations

import bisect
import os
import sqlite3
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from agents.active_position_manager import FLOW_INVERSION_REASON, FlowEarlyCutConfig, FlowSnapshot, FlowThesisInversionManager  # noqa: E402
from data.book_imbalance import compute_cascaded_depth_notionals, compute_row_vol_weighted_imbalance  # noqa: E402
from db_conn import connect as _db_connect  # noqa: E402
from smart_trade import STRATEGY_PROFILES  # noqa: E402

MICRO_DB = os.path.join(ROOT, "datasets", "microstructure.db")
CACHE_DB = os.path.join(ROOT, "datasets", "market_cache.db")
FRONTIER_DB = "/home/eudespatricio/.gemini/antigravity/brain/780ed039-cb7b-48bb-9679-b74c7c9186b9/scratch/frontier_shadow/frontier_shadow.db"
AUDIT_SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "LINKUSDT", "FIGHTUSDT")
AUDIT_ROWS, FEE_SLIP_TOTAL_PCT = 500, 0.0013  # 2x5 bps taker + 3 bps exit slippage


def _connect_ro(path: str) -> sqlite3.Connection:
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"RO SQLite DB not found: {path}")
    con = _db_connect(f"file:{os.path.abspath(path)}?mode=ro", uri=True, timeout=5.0)
    con.execute("PRAGMA query_only=ON")
    con.execute("PRAGMA busy_timeout=5000")
    return con


def _query_ro(path: str, sql: str, params: Tuple[Any, ...] = ()) -> List[Tuple[Any, ...]]:
    con: Optional[sqlite3.Connection] = None
    try:
        con = _connect_ro(path)
        return con.execute(sql, params).fetchall()
    finally:
        if con is not None:
            con.close()


def _legacy_imb(b: Any, a: Any) -> Optional[float]:
    return None if (b is None or a is None or (float(b) + float(a)) <= 0.0) else (float(b) - float(a)) / (float(b) + float(a))


def run_part_a(micro_db: str = MICRO_DB) -> Dict[str, Any]:
    print("=== PART A: Book Imbalance Saturation Audit (Last 500 rows/symbol) ===")
    print(f"{'Symbol':<10} {'N':>5} {'Leg5_Sat%':>10} {'Leg10_Sat%':>11} {'VW_Sat%':>9} {'VW_|imb|>=.999':>15} {'Mean|VW|':>9}")
    con: Optional[sqlite3.Connection] = None
    audit: Dict[str, Any] = {}
    try:
        con = _connect_ro(micro_db)
        for sym in AUDIT_SYMBOLS:
            cur = con.execute("SELECT * FROM book_features WHERE symbol=? ORDER BY ts_ms DESC LIMIT ?", (sym, AUDIT_ROWS))
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
            n = len(rows)
            if n == 0:
                print(f"{sym:<10} {0:>5} {'N/A':>10} {'N/A':>11} {'N/A':>9} {'N/A':>15} {'N/A':>9}")
                continue
            leg5_sat = leg10_sat = vw_sat = vw_ext = 0
            vw_abs_sum = 0.0
            for raw in rows:
                d = dict(zip(cols, raw))
                i5, i10 = _legacy_imb(d.get("bid_n5"), d.get("ask_n5")), _legacy_imb(d.get("bid_n10"), d.get("ask_n10"))
                leg5_sat += int(i5 is None or abs(i5) >= 0.999)
                leg10_sat += int(i10 is None or abs(i10) >= 0.999)
                ivw, meta = compute_row_vol_weighted_imbalance(d)
                vw_sat += int(meta["saturated"])
                vw_ext += int(abs(ivw) >= 0.999)
                vw_abs_sum += abs(ivw)
            p5, p10, pvw, pext, m_abs = 100.0 * leg5_sat / n, 100.0 * leg10_sat / n, 100.0 * vw_sat / n, 100.0 * vw_ext / n, vw_abs_sum / n
            audit[sym] = {"n": n, "leg5_sat_pct": p5, "leg10_sat_pct": p10, "vw_sat_pct": pvw, "vw_ext_pct": pext, "mean_abs_vw": m_abs}
            print(f"{sym:<10} {n:>5} {p5:>9.1f}% {p10:>10.1f}% {pvw:>8.1f}% {pext:>14.1f}% {m_abs:>9.3f}")
    finally:
        if con is not None:
            con.close()

    mid = 9.999
    s0_b, s0_a = [(9.996, 100.0), (9.995, 120.0), (9.991, 150.0), (9.985, 200.0)], [(10.002, 90.0), (10.003, 110.0), (10.007, 140.0), (10.015, 200.0)]
    s1_b, s1_a = [(9.99, 220.0), (9.98, 200.0), (9.97, 200.0), (9.93, 500.0)], [(10.00, 200.0), (10.01, 200.0), (10.02, 200.0), (10.07, 500.0)]
    s2_b, s2_a = [(9.98, 400.0), (9.96, 400.0), (9.94, 400.0), (9.84, 800.0)], [(10.02, 400.0), (10.04, 400.0), (10.06, 400.0), (10.16, 800.0)]
    leg_b5 = sum(p * q for p, q in s1_b if abs(p - mid) / mid * 1e4 <= 5.0)
    leg_a5 = sum(p * q for p, q in s1_a if abs(p - mid) / mid * 1e4 <= 5.0)
    cb = compute_cascaded_depth_notionals([s0_b, s1_b, s2_b], mid, (2, 5, 10, 25, 50, 100))
    ca = compute_cascaded_depth_notionals([s0_a, s1_a, s2_a], mid, (2, 5, 10, 25, 50, 100))
    print(
        f"\nSynthetic Bitget wide-tick check (mid={mid}): "
        f"scale1-only n5=(bid={leg_b5:.1f}, ask={leg_a5:.1f}, imb={(leg_b5 - leg_a5) / (leg_b5 + leg_a5):+.3f}) -> "
        f"cascaded n5=(bid={cb[5]:.1f}, ask={ca[5]:.1f}, imb={(cb[5] - ca[5]) / (cb[5] + ca[5]):+.3f}), "
        f"n10=(bid={cb[10]:.1f}, ask={ca[10]:.1f}), n100=(bid={cb[100]:.1f}, ask={ca[100]:.1f})"
    )
    return audit


class _SymbolMicroTimeline:
    """In-memory causal mirror of `MicrostructureReader` loaded strictly RO for fast replay."""

    def __init__(self, micro_db: str, symbol: str, start_ms: int, end_ms: int) -> None:
        self.t_ms: List[int] = []
        self.pref_b: List[float] = [0.0]
        self.pref_s: List[float] = [0.0]
        self.t_vwap: List[float] = []
        self.b_ts: List[int] = []
        self.b_mid: List[float] = []
        self.b_imb: List[float] = []
        con: Optional[sqlite3.Connection] = None
        try:
            con = _connect_ro(micro_db)
            for m, bn, sn, vw in con.execute(
                "SELECT minute_ms, COALESCE(buy_notional,0.0), COALESCE(sell_notional,0.0), COALESCE(vwap,0.0) "
                "FROM tick_agg WHERE symbol=? AND minute_ms>=? AND minute_ms<=? ORDER BY minute_ms ASC",
                (symbol, int(start_ms) - 1_020_000, int(end_ms)),
            ).fetchall():
                self.t_ms.append(int(m))
                self.pref_b.append(self.pref_b[-1] + float(bn))
                self.pref_s.append(self.pref_s[-1] + float(sn))
                self.t_vwap.append(float(vw))
            cur = con.execute(
                "SELECT * FROM book_features WHERE symbol=? AND ts_ms>=? AND ts_ms<=? ORDER BY ts_ms ASC",
                (symbol, int(start_ms) - 180_000, int(end_ms)),
            )
            cols = [d[0] for d in cur.description]
            for raw in cur.fetchall():
                d = dict(zip(cols, raw))
                ivw, _ = compute_row_vol_weighted_imbalance(d)
                self.b_ts.append(int(d["ts_ms"]))
                self.b_mid.append(float(d.get("mid") or 0.0))
                self.b_imb.append(float(ivw))
        finally:
            if con is not None:
                con.close()

    def price_at(self, now_ms: int) -> Optional[float]:
        bi = bisect.bisect_right(self.b_ts, now_ms) - 1
        if bi >= 0 and (now_ms - self.b_ts[bi]) <= 180_000 and self.b_mid[bi] > 0.0:
            return self.b_mid[bi]
        ti = bisect.bisect_right(self.t_ms, now_ms - 60_000) - 1
        if ti >= 0 and (now_ms - (self.t_ms[ti] + 60_000)) <= 180_000 and self.t_vwap[ti] > 0.0:
            return self.t_vwap[ti]
        return None

    def snapshot_at(self, now_ms: int, max_age_s: float = 120.0) -> FlowSnapshot:
        hi = bisect.bisect_right(self.t_ms, now_ms - 60_000)
        lo5, lo15 = bisect.bisect_right(self.t_ms, now_ms - 300_000), bisect.bisect_right(self.t_ms, now_ms - 900_000)
        if hi <= lo5 or hi <= lo15:
            return FlowSnapshot(now_ms, 0.0, 0.0, 0.0, 0.0, max_age_s + 1.0, False, "no_ticks")
        b5, s5 = self.pref_b[hi] - self.pref_b[lo5], self.pref_s[hi] - self.pref_s[lo5]
        b15, s15 = self.pref_b[hi] - self.pref_b[lo15], self.pref_s[hi] - self.pref_s[lo15]
        tot5, tot15 = b5 + s5, b15 + s15
        if tot5 <= 0.0 or tot15 <= 0.0:
            return FlowSnapshot(now_ms, 0.0, 0.0, 0.0, tot5, max_age_s + 1.0, False, "zero_notional")
        t_age = max(0.0, (now_ms - (self.t_ms[hi - 1] + 60_000)) / 1000.0)
        bi = bisect.bisect_right(self.b_ts, now_ms) - 1
        if bi < 0:
            return FlowSnapshot(now_ms, 0.0, 0.0, 0.0, tot5, max_age_s + 1.0, False, "no_book")
        b_age = (now_ms - self.b_ts[bi]) / 1000.0
        age_s = max(t_age, b_age)
        if b_age < 0.0 or age_s > max_age_s:
            return FlowSnapshot(now_ms, 0.0, 0.0, 0.0, tot5, age_s, False, "stale")
        return FlowSnapshot(now_ms, (b5 - s5) / tot5, (b15 - s15) / tot15, self.b_imb[bi], tot5, age_s, True, "ok")


def _summarize(label: str, policies: Sequence[Tuple[str, Sequence[float], int]]) -> None:
    def _m(rs: Sequence[float]) -> Dict[str, float]:
        if not rs:
            return {"wr": 0.0, "tot": 0.0, "avg_loss": 0.0, "pf": 0.0}
        wins, losses = [r for r in rs if r > 0.0], [r for r in rs if r < 0.0]
        gp, gl = sum(wins), abs(sum(losses))
        return {
            "wr": 100.0 * len(wins) / len(rs), "tot": sum(rs),
            "avg_loss": (sum(losses) / len(losses)) if losses else 0.0,
            "pf": (gp / gl) if gl > 1e-9 else (float("inf") if gp > 0.0 else 0.0),
        }

    base_tot = sum(policies[0][1]) if policies else 0.0
    n_trades = len(policies[0][1]) if policies else 0
    print(f"\n--- {label} (n_trades={n_trades}) ---")
    print(f"{'Policy':<34} {'Cuts':>5} {'WinRate':>8} {'Total_R':>9} {'NetSaved':>9} {'Avg_R_Loss':>11} {'PF':>7}")
    for name, rs, n_cuts in policies:
        m = _m(rs)
        print(f"{name:<34} {n_cuts:>5} {m['wr']:>7.1f}% {m['tot']:>+9.3f} {m['tot'] - base_tot:>+9.3f} {m['avg_loss']:>+11.3f} {m['pf']:>7.2f}")


def replay_paper_positions(cache_db: str = CACHE_DB, micro_db: str = MICRO_DB) -> None:
    pos_rows = _query_ro(
        cache_db,
        "SELECT position_id, symbol, side, strategy_type, entry_price, stop_loss, entry_atr, "
        "tp1_hit, initial_quantity, realized_pnl, entry_timestamp "
        "FROM paper_positions WHERE status='CLOSED' AND side IN ('LONG','SHORT') ORDER BY entry_timestamp ASC",
    )
    tr_rows = _query_ro(cache_db, "SELECT position_id, action, timestamp FROM paper_trades WHERE action!='FUNDING' ORDER BY timestamp ASC")

    close_ts_map: Dict[str, int] = {}
    tp1_ts_map: Dict[str, int] = {}
    for pid, act, ts in tr_rows:
        ts_i = int(ts)
        if act == "TP1_PARTIAL" and pid not in tp1_ts_map:
            tp1_ts_map[pid] = ts_i
        close_ts_map[pid] = max(close_ts_map.get(pid, ts_i), ts_i)

    micro_bounds = {r[0]: (int(r[1]), int(r[2])) for r in _query_ro(micro_db, "SELECT symbol, MIN(minute_ms), MAX(minute_ms) FROM tick_agg GROUP BY symbol")}

    by_sym: Dict[str, List[Tuple[Any, ...]]] = {}
    for r in pos_rows:
        cts = close_ts_map.get(r[0])
        if cts is not None and cts > int(r[10]) and r[1] in micro_bounds and cts >= micro_bounds[r[1]][0] and int(r[10]) <= micro_bounds[r[1]][1]:
            by_sym.setdefault(r[1], []).append(r)

    cfg_def, cfg_con = FlowEarlyCutConfig(), FlowEarlyCutConfig.conservative()
    static_rs: List[float] = []
    def_rs: List[float] = []
    con_rs: List[float] = []
    n_def = n_con = 0

    for sym, items in sorted(by_sym.items()):
        tl = _SymbolMicroTimeline(micro_db, sym, min(int(x[10]) for x in items), max(int(close_ts_map[x[0]]) for x in items))
        if not tl.t_ms or not tl.b_ts:
            continue
        for pid, _, side, strat, ep, sl, atr, tp1_h, iqty, rpnl, ets in items:
            ep_f, sl_f, atr_f, cts = float(ep), float(sl), float(atr or 0.0), close_ts_map[pid]
            if ep_f <= 0.0 or float(iqty or 0.0) <= 0.0:
                continue
            # Reconstruct initial_sl from entry_atr*sl_atr_mult when TP1 hit or SL moved near BE
            init_sl = sl_f
            if atr_f > 0.0 and (int(tp1_h or 0) == 1 or abs(sl_f - ep_f) / ep_f < 0.002):
                prof = STRATEGY_PROFILES.get(str(strat or "DIRECTIONAL"))
                sl_mult = float(prof.sl_atr_mult) if prof is not None else 1.5
                init_sl = (ep_f - sl_mult * atr_f) if side == "LONG" else (ep_f + sl_mult * atr_f)
            risk_dist = abs(ep_f - init_sl)
            risk_usd = risk_dist * float(iqty)
            if risk_usd <= 0.0 or (not tl.snapshot_at(min(cts, int(ets) + 300_000), cfg_def.max_micro_age_s).fresh and tl.price_at(int(ets) + 60_000) is None):
                continue

            static_r = float(rpnl) / risk_usd
            sign, tp1_ts, strat_s, mfe_r = (1.0 if side == "LONG" else -1.0), tp1_ts_map.get(pid), str(strat or ""), 0.0
            m_def, m_con = FlowThesisInversionManager(config=cfg_def), FlowThesisInversionManager(config=cfg_con)
            cut_def: Optional[float] = None
            cut_con: Optional[float] = None
            cost_r = (ep_f * FEE_SLIP_TOTAL_PCT) / risk_dist
            t = ((int(ets) // 60_000) + 1) * 60_000
            while t < cts and (cut_def is None or cut_con is None):
                px = tl.price_at(t)
                if px is not None:
                    r_now = sign * (px - ep_f) / risk_dist
                    mfe_r = max(mfe_r, r_now)
                    snap = tl.snapshot_at(t, cfg_def.max_micro_age_s)
                    tp1_done = (tp1_ts is not None and t >= tp1_ts)
                    if cut_def is None and m_def.evaluate_position(pid, sym, side, ep_f, init_sl, px, int(ets), t, tp1_hit=tp1_done, mfe_r=mfe_r, snapshot=snap, strategy_type=strat_s).should_cut:
                        cut_def, n_def = r_now - cost_r, n_def + 1
                    if cut_con is None and m_con.evaluate_position(pid, sym, side, ep_f, init_sl, px, int(ets), t, tp1_hit=tp1_done, mfe_r=mfe_r, snapshot=snap, strategy_type=strat_s).should_cut:
                        cut_con, n_con = r_now - cost_r, n_con + 1
                t += 60_000
            static_rs.append(static_r)
            def_rs.append(cut_def if cut_def is not None else static_r)
            con_rs.append(cut_con if cut_con is not None else static_r)

    _summarize("PART B1: Historical Paper Positions (micro-covered)", [
        ("Static SL (baseline)", static_rs, 0),
        ("Early-Cut Default (2t, -0.25R)", def_rs, n_def),
        ("Early-Cut Conservative (3t, -0.50R)", con_rs, n_con),
    ])


def replay_frontier_positions(frontier_db: str = FRONTIER_DB, micro_db: str = MICRO_DB) -> None:
    if not os.path.exists(frontier_db):
        print(f"\n[WARN] Frontier DB not found: {frontier_db}")
        return
    rows = _query_ro(
        frontier_db,
        "SELECT id, symbol, side, status, strategy, entry_ts_ms, fill_price, initial_sl, tp1, tp2, close_reason "
        "FROM positions ORDER BY id ASC",
    )
    max_micro_ts = int(_query_ro(micro_db, "SELECT MAX(ts_ms) FROM book_features")[0][0])

    cfg_def, cfg_con = FlowEarlyCutConfig(), FlowEarlyCutConfig.conservative()
    static_rs, def_rs, con_rs = [], [], []
    n_def = n_con = 0
    print("\n--- PART B2: Frontier Shadow Per-Trade Replay (8 positions) ---")
    print(f"{'ID':>2} {'Sym':<9} {'Side':<5} {'Strat':<11} {'PilotExit':<22} {'StaticR':>8} {'DefR':>8} {'ConsR':>8} {'DefOut / ConsOut'}")
    for pid, sym, side, status, strat, ets, ep, init_sl, tp1, tp2, close_rsn in rows:
        ep_f, sl_f, strat_s = float(ep), float(init_sl), str(strat or "")
        tp1_f, tp2_f = (float(tp1) if tp1 else None), (float(tp2) if tp2 else None)
        risk_dist, sign = abs(ep_f - sl_f), (1.0 if side == "LONG" else -1.0)
        cost_r = (ep_f * FEE_SLIP_TOTAL_PCT) / risk_dist
        tl = _SymbolMicroTimeline(micro_db, sym, int(ets), max_micro_ts)

        def _sim(cfg: Optional[FlowEarlyCutConfig]) -> Tuple[float, str]:
            mgr = FlowThesisInversionManager(config=cfg) if cfg is not None else None
            mfe_r, tp1_hit, cur_sl, realized_r, rem, last_r = 0.0, False, sl_f, 0.0, 1.0, 0.0
            t = ((int(ets) // 60_000) + 1) * 60_000
            while t <= max_micro_ts:
                px = tl.price_at(t)
                if px is not None:
                    r_now = sign * (px - ep_f) / risk_dist
                    last_r, mfe_r = r_now, max(mfe_r, r_now)
                    if (side == "LONG" and px <= cur_sl) or (side == "SHORT" and px >= cur_sl):
                        return realized_r + rem * (sign * (cur_sl - ep_f) / risk_dist - cost_r), ("BE_STOP" if tp1_hit else "STATIC_SL")
                    if not tp1_hit and tp1_f is not None and ((side == "LONG" and px >= tp1_f) or (side == "SHORT" and px <= tp1_f)):
                        tp1_hit, realized_r, rem, cur_sl = True, realized_r + 0.50 * (sign * (tp1_f - ep_f) / risk_dist), 0.50, ep_f
                    if tp1_hit and tp2_f is not None and ((side == "LONG" and px >= tp2_f) or (side == "SHORT" and px <= tp2_f)):
                        return realized_r + rem * (sign * (tp2_f - ep_f) / risk_dist), "TP2_HIT"
                    if mgr is not None and cfg is not None:
                        dec = mgr.evaluate_position(
                            f"fr_{pid}", sym, side, ep_f, sl_f, px, int(ets), t,
                            tp1_hit=tp1_hit, mfe_r=mfe_r, snapshot=tl.snapshot_at(t, cfg.max_micro_age_s), strategy_type=strat_s,
                        )
                        if dec.should_cut:
                            return realized_r + rem * (r_now - cost_r), f"{FLOW_INVERSION_REASON}@{r_now:+.2f}R"
                t += 60_000
            return realized_r + rem * (last_r - cost_r * 0.5), "MTM_OPEN"

        st_r, _ = _sim(None)
        df_r, df_out = _sim(cfg_def)
        cn_r, cn_out = _sim(cfg_con)
        n_def += int(df_out.startswith(FLOW_INVERSION_REASON))
        n_con += int(cn_out.startswith(FLOW_INVERSION_REASON))
        static_rs.append(st_r)
        def_rs.append(df_r)
        con_rs.append(cn_r)
        print(f"{pid:>2} {sym:<9} {side:<5} {strat_s:<11} {str(close_rsn or status):<22} {st_r:>+8.3f} {df_r:>+8.3f} {cn_r:>+8.3f} {df_out} / {cn_out}")

    _summarize("PART B2: Frontier Shadow Positions (n=8)", [
        ("Static SL (baseline)", static_rs, 0),
        ("Early-Cut Default (2t, -0.25R)", def_rs, n_def),
        ("Early-Cut Conservative (3t, -0.50R)", con_rs, n_con),
    ])


def main() -> None:
    run_part_a()
    replay_paper_positions()
    replay_frontier_positions()


if __name__ == "__main__":
    main()
