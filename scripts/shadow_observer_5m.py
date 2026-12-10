#!/usr/bin/env python3
"""Read-only 5m shadow observer for ia_trader (stdlib-only, <=500 lines)."""
from __future__ import annotations

import argparse, contextlib, copy, json, os, re, signal, sqlite3, subprocess, sys, tempfile, time
import urllib.error, urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

BRT = timezone(timedelta(hours=-3))
STRATEGIES = ("DIRECTIONAL", "SCALP", "SWING_4H", "GOLDEN_POT")
TF_SPECS = (("5m_gp", "5m", 300), ("15m", "15m", 900), ("1h", "1h", 3600), ("4h", "4h", 14400))
PROCS = ("sup", "paper", "coll", "flask")
PROC_ALIASES = {"sup": ("supervisor", "system_supervisor", "sup"), "paper": ("paper_trading_daemon", "paper_daemon", "paper"), "coll": ("microstructure_collector", "collector", "coll"), "flask": ("flask_dashboard", "flask")}
LOG_PATS = (
    ("err", re.compile(r"(?:\[ERROR\]|\bERROR\b(?!\s*=\s*(?:None|0|null|false)))")),
    ("crit", re.compile(r"(?:\[CRITICAL\]|\bCRITICAL\b)")),
    ("lock", re.compile(r"(?:database is locked|sqlite3\.OperationalError.*locked|DB_LOCK)", re.I)),
    ("arb_calls", re.compile(r"^(?!.*(?:árbitro|arbiter)\s+llm\s+configurado).*(?:\[ARBITER\]|falha\s+na\s+arbitragem|timeout[^\n]*(?:arbiter|árbitro)|(?:arbiter|árbitro)[^\n]*(?:auditou|retornou|sugeriu|call|invok|request|consult|decision|verdict|prompt|exec|resolv|fallback|timeout|fail))", re.I)),
    ("arb_fb", re.compile(r"^(?!.*(?:árbitro|arbiter)\s+llm\s+configurado).*(?:fallback\s+determin[ií]stico|(?:arbiter|árbitro)[^\n]*fallback|fallback[^\n]*(?:arbiter|árbitro))", re.I)),
    ("arb_to", re.compile(r"^(?!.*(?:árbitro|arbiter)\s+llm\s+configurado).*(?:timeout[^\n]*(?:arbiter|árbitro)|(?:arbiter|árbitro)[^\n]*timeout)", re.I)),
    ("arb_4xx", re.compile(r"(?:(?:HTTP|status|code|error|err|resp(?:onse)?)\s*[:=]?\s*(?:402|429)\b|RESOURCE_EXHAUSTED|rate[_\s-]?limit|payment required)", re.I)),
    ("early_cut", re.compile(r"(?:shadow[^\n]*early[_\s-]?cut|early[_\s-]?cut[^\n]*shadow)", re.I)),
)

def _flag(bucket: list[str], name: str) -> None:
    if name not in bucket: bucket.append(name)

def _dir_inc(counts: dict[str, int], raw: object) -> None:
    d = str(raw or "").upper()
    if d in ("BUY", "LONG"): counts["BUY"] += 1
    elif d in ("SELL", "SHORT"): counts["SELL"] += 1

def _db_err(exc: Exception, tag: str, flags: dict) -> None:
    if isinstance(exc, sqlite3.OperationalError) and any(w in str(exc).lower() for w in ("locked", "busy")):
        _flag(flags["p0"], "DB_LOCK_ERR")
    else:
        _flag(flags["p1"], f"{tag}:{type(exc).__name__}")

def compute_next_5m_slot(now_utc: datetime, offset_sec: int = 20) -> datetime:
    dt = now_utc.replace(tzinfo=timezone.utc) if now_utc.tzinfo is None else now_utc.astimezone(timezone.utc)
    slot = dt.replace(minute=(dt.minute // 5) * 5, second=offset_sec, microsecond=0)
    return slot + timedelta(minutes=5) if slot <= dt else slot

def atomic_write_text(path: Path, text: str) -> None:
    target, tmp_path = Path(path), None
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False) as fh:
            tmp_path = fh.name
            fh.write(text); fh.flush(); os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path and os.path.exists(tmp_path): os.unlink(tmp_path)
        raise

@contextlib.contextmanager
def _ro_db(path: str | Path):
    p = Path(path)
    if not p.exists(): raise FileNotFoundError(str(p))
    with contextlib.closing(sqlite3.connect(f"file:{p.resolve()}?mode=ro", uri=True, timeout=3.0)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        yield conn

def _file_sizes(path: str | Path) -> tuple[int, int]:
    p, wal = Path(path), Path(f"{path}-wal")
    return (p.stat().st_size if p.exists() else 0), (wal.stat().st_size if wal.exists() else 0)

def _read_rss_mb(pid: int | None) -> float | None:
    if not pid or pid <= 0: return None
    sp = Path(f"/proc/{pid}/status")
    try:
        if sp.exists():
            for line in sp.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("VmRSS:") and len(toks := line.split()) >= 2 and toks[1].isdigit():
                    return round(int(toks[1]) / 1024.0, 2)
    except OSError:
        return None
    try:
        out = subprocess.check_output(["ps", "-p", str(pid), "-o", "rss="], text=True, timeout=2.0).strip()
        return round(int(out) / 1024.0, 2) if out.isdigit() else None
    except (subprocess.SubprocessError, OSError, ValueError):
        return None

def _find_supervisor_pid() -> int | None:
    try:
        for line in subprocess.check_output(["ps", "-eo", "pid=,args="], text=True, timeout=2.0).splitlines():
            if "system_supervisor.py" in line and (tok := line.strip().split(None, 1)[0]).isdigit():
                return int(tok)
    except (subprocess.SubprocessError, OSError):
        return None
    return None

def _collect_procs(sup_path: str, state: dict, flags: dict) -> dict:
    pids: dict[str, int | None] = {k: None for k in PROCS}
    statuses: dict[str, str | None] = {k: None for k in PROCS}
    p = Path(sup_path)
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            if isinstance(data.get("supervisor_pid"), int): pids["sup"] = data["supervisor_pid"]
            svcs = data.get("services") or []
            if isinstance(svcs, dict): svcs = [{"name": k, **(v if isinstance(v, dict) else {"pid": v})} for k, v in svcs.items()]
            for item in svcs:
                if isinstance(item, dict):
                    nm = str(item.get("name", "")).lower()
                    for key, aliases in PROC_ALIASES.items():
                        if nm in aliases:
                            pids[key], statuses[key] = (int(item["pid"]) if isinstance(item.get("pid"), int) else None), item.get("status")
            if pids["sup"] is None and data.get("supervisor_online") is True: pids["sup"] = _find_supervisor_pid()
        except Exception as exc:
            _flag(flags["p1"], f"SUP_STATE_ERR:{type(exc).__name__}")
    else:
        _flag(flags["p1"], "SUP_STATE_MISSING")
    init_rss, out = state.setdefault("init_rss", {}), {}
    for key in PROCS:
        pid, st, rss = pids[key], statuses[key], _read_rss_mb(pids[key])
        if rss is None or (st is not None and str(st).upper() not in ("HEALTHY", "RUNNING", "OK")): _flag(flags["p0"], f"PROC_DOWN:{key}")
        delta = round(rss - init_rss.setdefault(key, rss), 2) if rss is not None else None
        if delta is not None and delta >= 200.0: _flag(flags["p1"], f"RSS_LEAK:+{delta:.1f}MB")
        out[key] = {"pid": pid, "rss_mb": rss, "rss_delta_sess_mb": delta}
    return out

def _collect_http(flask_url: str, flags: dict) -> dict:
    base = flask_url.rstrip("/")
    res = {"regime": {"code": 0, "lat_ms": 0.0, "regime": None, "bias": None, "conf": None}, "status": {"code": 0, "lat_ms": 0.0, "mode": None}}
    for ep, path in (("regime", "/api/regime"), ("status", "/api/status")):
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(f"{base}{path}", timeout=2.0) as resp:
                code, body = int(resp.status), json.loads(resp.read().decode("utf-8", errors="replace"))
            res[ep].update(code=code, lat_ms=round((time.monotonic() - t0) * 1000.0, 1))
            if ep == "regime" and isinstance(body, dict): res[ep].update(regime=body.get("regime"), bias=body.get("bias"), conf=body.get("confidence", body.get("conf")))
            elif ep == "status" and isinstance(body, dict): res[ep]["mode"] = body.get("agent_mode") or body.get("mode")
            if code != 200: _flag(flags["p0"], f"HTTP_ERR:{ep}")
        except urllib.error.HTTPError as exc:
            res[ep].update(code=int(exc.code), lat_ms=round((time.monotonic() - t0) * 1000.0, 1)); _flag(flags["p0"], f"HTTP_ERR:{ep}")
        except Exception:
            res[ep].update(code=0, lat_ms=round((time.monotonic() - t0) * 1000.0, 1)); _flag(flags["p0"], f"HTTP_ERR:{ep}")
    return res

def _collect_micro(micro_db: str, ts_ms: int, flags: dict) -> tuple[dict, set[str]]:
    db_b, wal_b = _file_sizes(micro_db)
    out = {"book_lag_s": None, "derivs_lag_s": None, "tick_lag_s": None, "tick_sat_pct": 0.0, "liq_lag_s": None, "active_count": 0, "active_lag_s": None, "ix_null": 0, "frz": 0, "db_bytes": db_b, "wal_bytes": wal_b}
    active_syms: set[str] = set()
    try:
        with _ro_db(micro_db) as conn:
            cur = conn.cursor()
            tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            cols = lambda t: {r[1] for r in cur.execute(f'PRAGMA table_info("{t}")')}
            lag = lambda mx: round(max(0.0, (ts_ms - mx) / 1000.0), 1) if mx is not None else None
            pick = lambda cs, *ns: next((n for n in ns if n in cs), None)
            if "book_features" in tables and (c := pick(cols("book_features"), "ts_ms", "timestamp")):
                out["book_lag_s"] = lag(cur.execute(f'SELECT MAX("{c}") FROM book_features').fetchone()[0])
                if out["book_lag_s"] is not None and out["book_lag_s"] > 30.0:
                    _flag(flags["p1"], "BOOK_LAG_HIGH")
            if "derivs" in tables and (dc := cols("derivs")) and (c := pick(dc, "ts_ms", "timestamp")):
                mx = cur.execute(f'SELECT MAX("{c}") FROM derivs').fetchone()[0]
                out["derivs_lag_s"] = lag(mx)
                if mx is not None and {"index_price", "funding_rate"} <= dc:
                    r = cur.execute(f'SELECT SUM(index_price IS NULL), SUM(funding_rate IS NULL OR funding_rate=0) FROM derivs WHERE "{c}" >= ?', (mx - 600_000,)).fetchone()
                    out["ix_null"], out["frz"] = int(r[0] or 0), int(r[1] or 0)
            if "tick_agg" in tables and (tc := cols("tick_agg")) and (c := pick(tc, "minute_ms", "ts_ms", "timestamp")):
                mx = cur.execute(f'SELECT MAX("{c}") FROM tick_agg').fetchone()[0]
                out["tick_lag_s"] = lag(mx)
                if mx is not None and "saturated" in tc:
                    r = cur.execute(f'SELECT SUM(saturated > 0), COUNT(*) FROM tick_agg WHERE "{c}" >= ?', (mx - 600_000,)).fetchone()
                    out["tick_sat_pct"] = round(100.0 * (r[0] or 0) / r[1], 2) if r and r[1] else 0.0
            if "liquidations" in tables and (c := pick(cols("liquidations"), "ts_ms", "timestamp")):
                out["liq_lag_s"] = lag(cur.execute(f'SELECT MAX("{c}") FROM liquidations').fetchone()[0])
            if "active_symbols" in tables and (ac := cols("active_symbols")):
                if c := pick(ac, "updated_at", "ts_ms"):
                    r = cur.execute(f'SELECT COUNT(*), MAX("{c}") FROM active_symbols').fetchone()
                    out["active_count"], out["active_lag_s"] = int(r[0] or 0), lag(r[1])
                else:
                    out["active_count"] = int(cur.execute("SELECT COUNT(*) FROM active_symbols").fetchone()[0] or 0)
                if "symbol" in ac:
                    active_syms = {r[0] for r in cur.execute("SELECT symbol FROM active_symbols") if r[0]}
    except Exception as exc:
        _db_err(exc, "MICRO_DB_ERR", flags)
    return out, active_syms

def _collect_logs(log_path: str, state: dict, flags: dict) -> dict:
    keys = ("err", "crit", "lock", "nul", "arb_calls", "arb_fb", "arb_to", "arb_4xx", "early_cut")
    sess, prev, p = state.setdefault("log_sess", {k: 0 for k in keys}), {k: 0 for k in keys}, Path(log_path)
    if p.exists():
        try:
            size, last_off = p.stat().st_size, state.get("log_offset")
            start = size if last_off is None else (0 if size < int(last_off) else int(last_off))
            with p.open("rb") as fh:
                fh.seek(start); chunk = fh.read(max(0, size - start))
            state["log_offset"], prev["nul"] = start + len(chunk), chunk.count(b"\x00")
            for line in chunk.replace(b"\x00", b"").decode("utf-8", errors="replace").splitlines():
                for k, pat in LOG_PATS:
                    if pat.search(line): prev[k] += 1
            for k in keys: sess[k] += prev[k]
        except Exception as exc:
            _flag(flags["p1"], f"LOG_READ_ERR:{type(exc).__name__}")
    else:
        _flag(flags["p1"], "LOG_MISSING")
    if prev["lock"] > 0: _flag(flags["p0"], "DB_LOCK_ERR")
    if prev["nul"] > 0: _flag(flags["p1"], "LOG_NUL_BYTES_GROWING")
    if sess["arb_fb"] >= 3 or prev["arb_fb"] >= 2: _flag(flags["p1"], "ARBITER_FALLBACK_SPIKE")
    return {"err_prev": prev["err"], "err_sess": sess["err"], "crit_prev": prev["crit"], "crit_sess": sess["crit"], "lock_prev": prev["lock"], "lock_sess": sess["lock"], "nul_bytes_prev": prev["nul"], "nul_bytes_sess": sess["nul"], "arbiter_calls_sess": sess["arb_calls"], "arbiter_fallback_sess": sess["arb_fb"], "arbiter_timeout_sess": sess["arb_to"], "arbiter_402_429_sess": sess["arb_4xx"], "shadow_early_cut_sess": sess["early_cut"]}

def _collect_market(market_db: str, ts_ms: int, state: dict, active_syms: set[str], http_regime: str | None, flags: dict) -> tuple[dict, dict, dict, dict]:
    db_b, wal_b = _file_sizes(market_db)
    mc = {
        "portfolio": {k: (0 if k == "open_positions_count" else None) for k in ("equity", "balance", "margin_used", "unrealized_pnl", "realized_pnl_cum", "open_positions_count")},
        "cb": {k: None for k in ("state", "is_trading_allowed", "reason", "cooldown_until", "daily_drawdown_pct")},
        "open_positions": [], "funnel_d_prev": {}, "funnel_d_sess": {}, "tca_d_sess": 0, "swing_meta_d_sess": 0, "db_bytes": db_b, "wal_bytes": wal_b,
        "trades_pos": {"closed_d_prev": 0, "closed_d_sess": 0, "trades_d_prev": 0, "trades_d_sess": 0, "realized_pnl_sess": 0.0, "new_trades": []},
        "flow_gate": {"pbu_prev": [0, 0, 0], "pbu_sess": [0, 0, 0], "by_dir_sess": {"BUY": 0, "SELL": 0}},
        "cf": {"d_prev": 0, "d_sess": 0, "unknown_new": 0, "by_key_sess": {}}, "gp": {"lag_s": None, "count": 0, "last_ts_ms": None},
    }
    sync = {"candles": {k: {"missed_bars": 0, "close_age_s": None, "worst_symbol": None} for k, _, _ in TF_SPECS}, "regime_transitions_sess": 0, "hysteresis_violations": []}
    agents = {"weights": {}, "calibration": {}, "weights_changed": False, "buy_sell_sess": {"BUY": 0, "SELL": 0}}
    shadow_eval = {"cf_mtm_count": 0, "saved_count": 0, "missed_winner_count": 0, "avg_hyp_r": None, "items": [], "strategy_drought": {s: None for s in STRATEGIES}}
    db_regime, cf_dir_sess, sess_ms = None, {"BUY": 0, "SELL": 0}, int(state.setdefault("sess_start_ms", ts_ms))
    try:
        with _ro_db(market_db) as conn:
            cur = conn.cursor()
            tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            cols = lambda t: {r[1] for r in cur.execute(f'PRAGMA table_info("{t}")')}
            if "paper_portfolio" in tables and (r := cur.execute("SELECT equity, balance, margin_used, unrealized_pnl, realized_pnl_cum, open_positions_count FROM paper_portfolio ORDER BY timestamp DESC LIMIT 1").fetchone()):
                mc["portfolio"] = {k: r[k] for k in mc["portfolio"]}
            if "circuit_breaker_state" in tables:
                dd = "daily_drawdown_pct" if "daily_drawdown_pct" in cols("circuit_breaker_state") else "NULL AS daily_drawdown_pct"
                if r := cur.execute(f"SELECT state, is_trading_allowed, reason, cooldown_until, {dd} FROM circuit_breaker_state ORDER BY id DESC LIMIT 1").fetchone():
                    mc["cb"] = {k: r[k] for k in mc["cb"]}
                    if r["is_trading_allowed"] == 0 or (str(r["state"] or "").upper() not in ("", "CLEAR", "OK", "NORMAL", "ACTIVE")):
                        _flag(flags["p0"], f"CB_BLOCKED:{r['state'] or 'BLOCKED'}")
            if "paper_positions" in tables:
                pc = cols("paper_positions")
                tr, st = ("trailing_active" if "trailing_active" in pc else "0 AS trailing_active"), ("strategy_type" if "strategy_type" in pc else "NULL AS strategy_type")
                mc["open_positions"] = [dict(r) for r in cur.execute(f"SELECT position_id, symbol, side, {st}, entry_price, unrealized_pnl, {tr} FROM paper_positions WHERE UPPER(COALESCE(status,''))='OPEN'")]
                c_tot = int(cur.execute("SELECT COUNT(*) FROM paper_positions WHERE UPPER(COALESCE(status,''))='CLOSED'").fetchone()[0] or 0)
                mc["trades_pos"].update(closed_d_prev=max(0, c_tot - state.get("prev_closed", c_tot)), closed_d_sess=max(0, c_tot - state.setdefault("base_closed", c_tot)))
                state["prev_closed"] = c_tot
            if "paper_trades" in tables:
                t_tot, max_rid = [int(x or 0) for x in cur.execute("SELECT COUNT(*), COALESCE(MAX(rowid), 0) FROM paper_trades").fetchone()]
                base_rid, prev_rid = state.setdefault("base_trade_rid", max_rid), state.get("prev_trade_rid", max_rid)
                new_t = [dict(x) for x in cur.execute("SELECT trade_id, position_id, symbol, action, price, quantity, fee, pnl, timestamp FROM paper_trades WHERE rowid > ? ORDER BY rowid ASC", (prev_rid,))]
                rpnl = float(cur.execute("SELECT COALESCE(SUM(pnl), 0.0) FROM paper_trades WHERE rowid > ?", (base_rid,)).fetchone()[0] or 0.0)
                mc["trades_pos"].update(trades_d_prev=max(0, t_tot - state.get("prev_trades", t_tot)), trades_d_sess=max(0, t_tot - state.setdefault("base_trades", t_tot)), realized_pnl_sess=round(rpnl, 4), new_trades=new_t)
                state["prev_trades"], state["prev_trade_rid"] = t_tot, max_rid
            if "signal_funnel" in tables:
                cur_f = {f"{r[0]}:{r[1]}": int(r[2] or 0) for r in cur.execute("SELECT strategy, stage, SUM(count) FROM signal_funnel GROUP BY strategy, stage")}
                base_f, prev_f = state.setdefault("base_funnel", copy.deepcopy(cur_f)), state.get("prev_funnel", cur_f)
                mc["funnel_d_prev"] = {k: v - prev_f.get(k, 0) for k, v in cur_f.items() if v - prev_f.get(k, 0) > 0}
                mc["funnel_d_sess"] = {k: v - base_f.get(k, 0) for k, v in cur_f.items() if v - base_f.get(k, 0) > 0}
                state["prev_funnel"] = cur_f
            if "flow_gate_log" in tables:
                cur_max_fg = int(cur.execute("SELECT COALESCE(MAX(id), 0) FROM flow_gate_log").fetchone()[0] or 0)
                prev_fg = state.get("prev_fg_id")
                pbu_s, pbu_p, max_fg = [0, 0, 0], [0, 0, 0], max(prev_fg or 0, cur_max_fg)
                for r in cur.execute("SELECT id, direction, decision FROM flow_gate_log WHERE ts_ms >= ? ORDER BY id ASC", (sess_ms,)).fetchall():
                    rid, dec = int(r["id"]), str(r["decision"] or "").upper()
                    idx = 0 if dec == "PASSED" else (1 if dec == "BLOCKED" else 2)
                    pbu_s[idx] += 1
                    pbu_p[idx] += int(prev_fg is None or rid > prev_fg)
                    _dir_inc(mc["flow_gate"]["by_dir_sess"], r["direction"])
                mc["flow_gate"]["pbu_prev"], mc["flow_gate"]["pbu_sess"], state["prev_fg_id"] = pbu_p, pbu_s, max_fg
            gp_syms: set[str] = set()
            if "golden_pots" in tables and (mx_gp := cur.execute("SELECT MAX(timestamp) FROM golden_pots").fetchone()[0]) is not None:
                mc["gp"]["last_ts_ms"], mc["gp"]["lag_s"] = int(mx_gp), round(max(0.0, (ts_ms - int(mx_gp)) / 1000.0), 1)
                gp_rows = cur.execute("SELECT symbol FROM golden_pots WHERE timestamp >= ?", (int(mx_gp) - 300_000,)).fetchall()
                mc["gp"]["count"], gp_syms = len(gp_rows), {r[0] for r in gp_rows if r[0]}
                if mc["gp"]["lag_s"] > 360.0:
                    _flag(flags["p1"], "GP_SCAN_STALE")
            has_candles, c_ts = "candles" in tables, "timestamp"
            if has_candles:
                cc = cols("candles")
                c_ts = "timestamp" if "timestamp" in cc else ("ts_ms" if "ts_ms" in cc else "timestamp")
                for key, tf, tf_s in TF_SPECS:
                    sym_ts = {r[0]: int(r[1]) for r in cur.execute(f'SELECT symbol, MAX("{c_ts}") FROM candles WHERE timeframe=? GROUP BY symbol', (tf,)) if r[0] and r[1] is not None}
                    if not sym_ts:
                        continue
                    gmax = max(sym_ts.values())
                    cand = ((gp_syms & active_syms & sym_ts.keys()) or (gp_syms & sym_ts.keys()) or {s for s, t in sym_ts.items() if t >= gmax - 86_400_000}) if key == "5m_gp" else ({s for s in (active_syms & sym_ts.keys()) if sym_ts[s] >= gmax - 86_400_000} or {s for s, t in sym_ts.items() if t >= gmax - 172_800_000})
                    worst = min(cand or sym_ts.keys(), key=lambda s: sym_ts[s])
                    age = round((ts_ms - (sym_ts[worst] + tf_s * 1000)) / 1000.0, 1)
                    missed = max(0, int(age // tf_s))
                    sync["candles"][key] = {"missed_bars": missed, "close_age_s": age, "worst_symbol": worst}
                    if missed >= 1:
                        _flag(flags["p1"], f"CANDLE_STALE:{key}")
            if "market_regime" in tables:
                pre_mr = cur.execute("SELECT timestamp, regime FROM market_regime WHERE timestamp < ? ORDER BY timestamp DESC LIMIT 1", (sess_ms,)).fetchone()
                mrows = cur.execute("SELECT timestamp, regime FROM market_regime WHERE timestamp >= ? ORDER BY timestamp ASC", (sess_ms,)).fetchall()
                all_mr = ([pre_mr] if pre_mr else []) + list(mrows)
                if all_mr:
                    db_regime, run_reg, run_start = all_mr[-1]["regime"], all_mr[0]["regime"], int(all_mr[0]["timestamp"])
                    for r in all_mr[1:]:
                        if r["regime"] != run_reg:
                            if int(r["timestamp"]) >= sess_ms:
                                sync["regime_transitions_sess"] += 1
                                if (dur := round((int(r["timestamp"]) - run_start) / 1000.0, 1)) < 900.0:
                                    sync["hysteresis_violations"].append({"from": run_reg, "to": r["regime"], "duration_s": dur, "ts_ms": int(r["timestamp"])})
                            run_reg, run_start = r["regime"], int(r["timestamp"])
                    if sync["hysteresis_violations"]:
                        _flag(flags["p1"], "HYSTERESIS_VIOLATION")
            if "agent_regime_weights" in tables:
                w = {f"{r['regime']}:{r['agent_name']}": {"weight": r["weight"], "accuracy": r["accuracy"], "total_samples": r["total_samples"]} for r in cur.execute("SELECT regime, agent_name, weight, accuracy, total_samples FROM agent_regime_weights")}
                agents["weights"], agents["weights_changed"], state["prev_weights"] = w, (state.get("prev_weights") is not None and state["prev_weights"] != w), w
            if "agent_regime_calibration" in tables:
                agents["calibration"] = {f"{r['regime']}:{r['agent_name']}": {"ece": r["ece"], "brier_score": r["brier_score"]} for r in cur.execute("SELECT regime, agent_name, ece, brier_score FROM agent_regime_calibration")}
            if "agent_learning_memory" in tables:
                for r in cur.execute("SELECT consensus_direction FROM agent_learning_memory WHERE timestamp >= ?", (sess_ms,)).fetchall():
                    _dir_inc(agents["buy_sell_sess"], r[0])
            cf_blk: dict[str, dict[str, int]] = {s: {} for s in STRATEGIES}
            if "counterfactual_ledger" in tables:
                cur_max_cf = int(cur.execute("SELECT COALESCE(MAX(rowid), 0) FROM counterfactual_ledger").fetchone()[0] or 0)
                prev_cf = state.get("prev_cf_rid")
                close_cache, r_vals, max_cf = {}, [], max(prev_cf or 0, cur_max_cf)
                for r in cur.execute("SELECT rowid, cf_id, ts_ms, strategy, symbol, side, regime, ref_price, sl_hyp, reject_stage FROM counterfactual_ledger WHERE ts_ms >= ? ORDER BY rowid ASC", (sess_ms,)).fetchall():
                    rid = int(r["rowid"])
                    mc["cf"]["d_sess"] += 1
                    mc["cf"]["d_prev"] += int(prev_cf is None or rid > prev_cf)
                    mc["cf"]["unknown_new"] += int(str(r["regime"] or "").upper() == "UNKNOWN")
                    strat, stage, side = str(r["strategy"] or "UNKNOWN").upper(), str(r["reject_stage"] or "unknown"), str(r["side"] or "").upper()
                    mc["cf"]["by_key_sess"][f"{strat}:{stage}"] = mc["cf"]["by_key_sess"].get(f"{strat}:{stage}", 0) + 1
                    if strat in cf_blk:
                        cf_blk[strat][stage] = cf_blk[strat].get(stage, 0) + 1
                    _dir_inc(cf_dir_sess, side)
                    sym, ref, sl = r["symbol"], r["ref_price"], r["sl_hyp"]
                    if has_candles and sym and ref is not None and sl is not None:
                        if sym not in close_cache:
                            cr = cur.execute(f'SELECT close FROM candles WHERE symbol=? ORDER BY "{c_ts}" DESC LIMIT 1', (sym,)).fetchone()
                            close_cache[sym] = float(cr[0]) if cr and cr[0] is not None else None
                        px, risk = close_cache[sym], abs(float(ref) - float(sl))
                        if px is not None and risk > 1e-12 and side in ("BUY", "LONG", "SELL", "SHORT"):
                            hyp_r = round(((px - float(ref)) if side in ("BUY", "LONG") else (float(ref) - px)) / risk, 4)
                            r_vals.append(hyp_r)
                            shadow_eval["cf_mtm_count"] += 1
                            shadow_eval["missed_winner_count" if hyp_r > 0 else "saved_count"] += 1
                            if len(shadow_eval["items"]) < 50:
                                shadow_eval["items"].append({"cf_id": r["cf_id"], "symbol": sym, "strategy": strat, "side": side, "reject_stage": stage, "ref_price": float(ref), "sl_hyp": float(sl), "mark_close": px, "hyp_r": hyp_r, "verdict": "MISSED_WINNER" if hyp_r > 0 else "SAVED"})
                shadow_eval["avg_hyp_r"], state["prev_cf_rid"] = (round(sum(r_vals) / len(r_vals), 4) if r_vals else None), max_cf
                if mc["cf"]["unknown_new"] > 0:
                    _flag(flags["p0"], "CF_UNKNOWN_REGIME")
            for k, cnt in mc["funnel_d_sess"].items():
                s_raw, _, stg = k.partition(":")
                s_norm = "DIRECTIONAL" if s_raw.upper() == "DAY_TRADE" else s_raw.upper()
                if s_norm in cf_blk and not stg.lower().startswith(("pass", "exec", "open", "fill")):
                    cf_blk[s_norm][stg] = cf_blk[s_norm].get(stg, 0) + cnt
            for strat in STRATEGIES:
                if cf_blk[strat]:
                    stg, cnt = max(cf_blk[strat].items(), key=lambda kv: kv[1])
                    shadow_eval["strategy_drought"][strat] = {"stage": stg, "count": cnt}
            for tbl, dst in (("trade_causal_attribution", "tca_d_sess"), ("swing_4h_meta_telemetry", "swing_meta_d_sess")):
                if tbl in tables:
                    mc[dst] = int(cur.execute(f'SELECT COUNT(*) FROM "{tbl}" WHERE timestamp >= ?', (sess_ms,)).fetchone()[0] or 0)
    except Exception as exc:
        _db_err(exc, "MARKET_DB_ERR", flags)
    cur_reg = (http_regime or db_regime or "").upper()
    tot_b = agents["buy_sell_sess"]["BUY"] + mc["flow_gate"]["by_dir_sess"]["BUY"]
    tot_s = agents["buy_sell_sess"]["SELL"] + mc["flow_gate"]["by_dir_sess"]["SELL"]
    if tot_b == 0 and tot_s == 0:
        tot_b, tot_s = cf_dir_sess["BUY"], cf_dir_sess["SELL"]
    if cur_reg == "BULL_TREND" and tot_s >= 3 and tot_b == 0:
        _flag(flags["p1"], "SELL_BIAS_100PCT_IN_BULL")
    return mc, sync, agents, shadow_eval

def collect_snapshot(cfg: dict, state: dict, cycle: int, now_utc: datetime | None = None) -> tuple[dict, dict]:
    next_state = copy.deepcopy(state) if state else {}
    dt = datetime.now(timezone.utc) if now_utc is None else (now_utc.replace(tzinfo=timezone.utc) if now_utc.tzinfo is None else now_utc.astimezone(timezone.utc))
    ts_ms, ts_brt, flags = int(dt.timestamp() * 1000), dt.astimezone(BRT).isoformat(timespec="seconds"), {"p0": [], "p1": []}
    procs = _collect_procs(str(cfg.get("supervisor_state", "")), next_state, flags)
    http = _collect_http(str(cfg.get("flask_url", "http://127.0.0.1:5000")), flags)
    micro, active_syms = _collect_micro(str(cfg.get("micro_db", "")), ts_ms, flags)
    mc, sync, agents, shadow_eval = _collect_market(str(cfg.get("market_db", "")), ts_ms, next_state, active_syms, http["regime"]["regime"], flags)
    logs = _collect_logs(str(cfg.get("log_path", "")), next_state, flags)
    return {"cycle": int(cycle), "ts_ms": ts_ms, "ts_brt": ts_brt, "obs_pid": os.getpid(), "procs": procs, "http": http, "mc": mc, "micro": micro, "sync": sync, "agents": agents, "shadow_eval": shadow_eval, "logs": logs, "flags": flags}, next_state

def render_hourly_digest(hour_label: str, hour_snapshots: list[dict], session_first: dict, latest: dict) -> str:
    p0, p1 = latest.get("flags", {}).get("p0", []), latest.get("flags", {}).get("p1", [])
    pf0, pf = session_first.get("mc", {}).get("portfolio", {}), latest.get("mc", {}).get("portfolio", {})
    eq0, eq1 = pf0.get("equity"), pf.get("equity")
    eq_d = f"{eq1 - eq0:+.2f}" if eq0 is not None and eq1 is not None else "n/a"
    cb, tp, fg = latest.get("mc", {}).get("cb", {}), latest.get("mc", {}).get("trades_pos", {}), latest.get("mc", {}).get("flow_gate", {})
    cf, gp, se = latest.get("mc", {}).get("cf", {}), latest.get("mc", {}).get("gp", {}), latest.get("shadow_eval", {})
    mi, sy, ag, lg = latest.get("micro", {}), latest.get("sync", {}), latest.get("agents", {}), latest.get("logs", {})
    hr, hs = latest.get("http", {}).get("regime", {}), latest.get("http", {}).get("status", {})
    lines = [
        f"# Shadow Observer 5m — Hourly Digest ({hour_label})",
        f"- **Janela**: `{session_first.get('ts_brt')}` -> `{latest.get('ts_brt')}` | **Ciclos**: `{len(hour_snapshots)}` | **Ultimo**: `{latest.get('cycle')}` | **PID**: `{latest.get('obs_pid')}`",
        f"- **Flags P0**: `{', '.join(p0) if p0 else 'NONE'}` | **Flags P1**: `{', '.join(p1) if p1 else 'NONE'}`",
        "\n## 1. Processos & RSS Delta\n| Proc | PID | RSS (MB) | Delta Sess (MB) |\n|---|---:|---:|---:|",
        *[f"| {k} | {latest.get('procs', {}).get(k, {}).get('pid')} | {latest.get('procs', {}).get(k, {}).get('rss_mb')} | {latest.get('procs', {}).get(k, {}).get('rss_delta_sess_mb')} |" for k in PROCS],
        "\n## 2. HTTP Health, Portfolio & Circuit Breaker",
        f"- `/api/regime`: HTTP `{hr.get('code')}` ({hr.get('lat_ms')}ms) `{hr.get('regime')}` / `{hr.get('bias')}` conf `{hr.get('conf')}` | `/api/status`: HTTP `{hs.get('code')}` ({hs.get('lat_ms')}ms) mode `{hs.get('mode')}`",
        f"- **Portfolio**: Equity `{eq1}` (Δ `{eq_d}`) | Bal `{pf.get('balance')}` | Margin `{pf.get('margin_used')}` | uPnL `{pf.get('unrealized_pnl')}` | rPnL cum `{pf.get('realized_pnl_cum')}` | Open `{pf.get('open_positions_count')}`",
        f"- **CB**: `{cb.get('state')}` allowed=`{cb.get('is_trading_allowed')}` dd=`{cb.get('daily_drawdown_pct')}` reason=`{cb.get('reason')}`",
        "\n## 3. Trades, Funnel, Flow Gate & Counterfactuals",
        f"- **Trades/Pos**: closed `{tp.get('closed_d_prev')}/{tp.get('closed_d_sess')}` | trades `{tp.get('trades_d_prev')}/{tp.get('trades_d_sess')}` | rPnL sess `{tp.get('realized_pnl_sess')}`",
        f"- **Flow Gate**: P/B/U prev `{fg.get('pbu_prev')}` sess `{fg.get('pbu_sess')}` | dir `{fg.get('by_dir_sess')}` | **CF**: Δ `{cf.get('d_prev')}/{cf.get('d_sess')}` unk=`{cf.get('unknown_new')}` | **GP**: lag `{gp.get('lag_s')}s` n=`{gp.get('count')}` | TCA `{latest.get('mc', {}).get('tca_d_sess')}` | SwingMeta `{latest.get('mc', {}).get('swing_meta_d_sess')}`",
        f"- **Funnel Δ Sess**: `{json.dumps(latest.get('mc', {}).get('funnel_d_sess', {}), ensure_ascii=False)}`",
        "\n## 4. Shadow MTM Validation & Strategy Drought",
        f"- **CF MTM**: count `{se.get('cf_mtm_count')}` | saved `{se.get('saved_count')}` | missed_winners `{se.get('missed_winner_count')}` | avg_hyp_r `{se.get('avg_hyp_r')}` | **Drought**: `{json.dumps(se.get('strategy_drought', {}), ensure_ascii=False)}`",
        "\n## 5. Sync Candles, Micro Lags & Hysteresis\n| TF | Missed | Close Age (s) | Worst Symbol |\n|---|---:|---:|---|",
        *[f"| {k} | {sy.get('candles', {}).get(k, {}).get('missed_bars')} | {sy.get('candles', {}).get(k, {}).get('close_age_s')} | {sy.get('candles', {}).get(k, {}).get('worst_symbol')} |" for k, _, _ in TF_SPECS],
        f"- **Micro**: book `{mi.get('book_lag_s')}s` | derivs `{mi.get('derivs_lag_s')}s` | tick `{mi.get('tick_lag_s')}s` (sat `{mi.get('tick_sat_pct')}%`) | liq `{mi.get('liq_lag_s')}s` | active `{mi.get('active_count')}` (`{mi.get('active_lag_s')}s`) | ix_null `{mi.get('ix_null')}` | frz `{mi.get('frz')}` | **Hysteresis**: tr=`{sy.get('regime_transitions_sess')}` viol=`{len(sy.get('hysteresis_violations', []))}`",
        "\n## 6. Agents & Arbiter / Logs",
        f"- **Agents**: weights `{len(ag.get('weights', {}))}` (changed `{ag.get('weights_changed')}`) | cal `{len(ag.get('calibration', {}))}` | buy/sell `{ag.get('buy_sell_sess')}`",
        f"- **Logs**: err `{lg.get('err_prev')}/{lg.get('err_sess')}` | crit `{lg.get('crit_prev')}/{lg.get('crit_sess')}` | lock `{lg.get('lock_prev')}/{lg.get('lock_sess')}` | nul `{lg.get('nul_bytes_prev')}/{lg.get('nul_bytes_sess')}` | arbiter `{lg.get('arbiter_calls_sess')}/{lg.get('arbiter_fallback_sess')}/{lg.get('arbiter_timeout_sess')}/{lg.get('arbiter_402_429_sess')}` | early_cut `{lg.get('shadow_early_cut_sess')}`",
        "\n## 7. Tabela de Ciclos\n| Cycle | TS BRT | Equity | Regime | Book Lag (s) | CF MTM | P0 | P1 |\n|---:|---|---:|---|---:|---:|---|---|",
        *[f"| {s.get('cycle')} | {s.get('ts_brt')} | {s.get('mc', {}).get('portfolio', {}).get('equity')} | {s.get('http', {}).get('regime', {}).get('regime')} | {s.get('micro', {}).get('book_lag_s')} | {s.get('shadow_eval', {}).get('cf_mtm_count')} | {','.join(s.get('flags', {}).get('p0', [])) or '-'} | {','.join(s.get('flags', {}).get('p1', [])) or '-'} |" for s in hour_snapshots],
    ]
    return "\n".join(lines) + "\n"

def build_final_summary(snapshots: list[dict]) -> dict:
    if not snapshots:
        return {"cycles_count": 0, "eq_min": None, "eq_max": None, "eq_delta": None, "trades_sess": {}, "funnel_sess": {}, "cf_mtm_summary": {}, "max_lags": {}, "max_rss_delta": {}, "all_p0_flags": [], "all_p1_flags": [], "verdict": "NO_GO"}
    eqs = [float(x) for s in snapshots if (x := s.get("mc", {}).get("portfolio", {}).get("equity")) is not None]
    last, p0_set, p1_set = snapshots[-1], set(), set()
    max_lags: dict[str, float | int | None] = {k: None for k in ("book_lag_s", "derivs_lag_s", "tick_lag_s", "liq_lag_s", "gp_lag_s")}
    max_rss: dict[str, float | None] = {k: None for k in PROCS}
    upd = lambda d, k, v: d.__setitem__(k, v) if (v is not None and (d.get(k) is None or v > d[k])) else None
    for s in snapshots:
        p0_set.update(s.get("flags", {}).get("p0", []))
        p1_set.update(s.get("flags", {}).get("p1", []))
        for lk in ("book_lag_s", "derivs_lag_s", "tick_lag_s", "liq_lag_s"):
            upd(max_lags, lk, s.get("micro", {}).get(lk))
        upd(max_lags, "gp_lag_s", s.get("mc", {}).get("gp", {}).get("lag_s"))
        for k, _, _ in TF_SPECS:
            upd(max_lags, f"candle_missed_{k}", s.get("sync", {}).get("candles", {}).get(k, {}).get("missed_bars"))
        for pk in PROCS:
            upd(max_rss, pk, s.get("procs", {}).get(pk, {}).get("rss_delta_sess_mb"))
    all_p0, all_p1 = sorted(p0_set), sorted(p1_set)
    tp, se = last.get("mc", {}).get("trades_pos", {}), last.get("shadow_eval", {})
    return {
        "cycles_count": len(snapshots), "eq_min": round(min(eqs), 4) if eqs else None, "eq_max": round(max(eqs), 4) if eqs else None,
        "eq_delta": round(eqs[-1] - eqs[0], 4) if len(eqs) >= 2 else (0.0 if len(eqs) == 1 else None),
        "trades_sess": {k: tp.get(k) for k in ("closed_d_sess", "trades_d_sess", "realized_pnl_sess")},
        "funnel_sess": last.get("mc", {}).get("funnel_d_sess", {}),
        "cf_mtm_summary": {k: se.get(k) for k in ("cf_mtm_count", "saved_count", "missed_winner_count", "avg_hyp_r", "strategy_drought")},
        "max_lags": max_lags, "max_rss_delta": max_rss, "all_p0_flags": all_p0, "all_p1_flags": all_p1,
        "verdict": "NO_GO" if all_p0 else ("WARN" if all_p1 else "GO"),
    }

def _parse_until_utc(until_str: str, now_utc: datetime) -> datetime:
    hh, mm = [int(x) for x in until_str.strip().split(":", 1)]
    now_brt = now_utc.astimezone(BRT)
    tgt = now_brt.replace(hour=hh, minute=mm, second=0, microsecond=0)
    return (tgt + timedelta(days=1) if tgt < now_brt - timedelta(hours=12) else tgt).astimezone(timezone.utc)

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Read-only 5m shadow observer for ia_trader.")
    for opt, kw in (("--out-dir", {"default": "datasets/reports/audit_20261209"}), ("--interval-sec", {"type": int, "default": 300}), ("--until", {"default": "22:02"}), ("--market-db", {"default": "datasets/market_cache.db"}), ("--micro-db", {"default": "datasets/microstructure.db"}), ("--log-path", {"default": "logs/paper_daemon.log"}), ("--supervisor-state", {"default": "datasets/supervisor_state.json"}), ("--flask-url", {"default": "http://127.0.0.1:5000"}), ("--once", {"action": "store_true"}), ("--align-5m", {"action": argparse.BooleanOptionalAction, "default": True})):
        p.add_argument(opt, **kw)
    return p

def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cfg = {"market_db": args.market_db, "micro_db": args.micro_db, "log_path": args.log_path, "supervisor_state": args.supervisor_state, "flask_url": args.flask_url, "until_str": args.until}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path, stop = out_dir / "shadow_5m_snapshots.jsonl", {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("flag", True))
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("flag", True))
    until_utc = _parse_until_utc(args.until, datetime.now(timezone.utc))
    state, snapshots, hour_snaps, prev_hr, cycle = {}, [], [], None, 0

    def _flush_hour(hr: str, snaps: list[dict], latest_only: bool = False) -> None:
        md = render_hourly_digest(f"{hr}:00 BRT", snaps, snapshots[0], snaps[-1])
        if not latest_only: atomic_write_text(out_dir / f"shadow_hourly_{hr}.md", md)
        atomic_write_text(out_dir / "shadow_hourly_latest.md", md)

    while True:
        snap, state = collect_snapshot(cfg, state, cycle)
        snapshots.append(snap)
        with jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(snap, ensure_ascii=False) + "\n"); fh.flush()
        dt_brt = datetime.fromisoformat(snap["ts_brt"])
        cur_hr = f"{dt_brt.hour:02d}"
        if prev_hr is not None and cur_hr != prev_hr and hour_snaps:
            _flush_hour(prev_hr, hour_snaps); hour_snaps = []
        hour_snaps.append(snap); prev_hr = cur_hr
        if cycle == 0: _flush_hour(cur_hr, hour_snaps, latest_only=True)
        if args.once: return 0
        if dt_brt.minute >= 55: _flush_hour(cur_hr, hour_snaps)
        now_utc = datetime.now(timezone.utc)
        if stop["flag"] or now_utc >= until_utc:
            _flush_hour(cur_hr, hour_snaps)
            summary, tag = build_final_summary(snapshots), dt_brt.strftime("%Y%m%d")
            atomic_write_text(out_dir / f"shadow_final_summary_{tag}.json", json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
            atomic_write_text(out_dir / f"shadow_final_summary_{tag}.md", f"# Shadow Final Summary — Verdict: **{summary['verdict']}**\n- Session: `{snapshots[0]['ts_brt']}` -> `{snap['ts_brt']}` | Cycles: `{summary['cycles_count']}`\n- Equity: min `{summary['eq_min']}` max `{summary['eq_max']}` delta `{summary['eq_delta']}`\n- P0: `{summary['all_p0_flags']}` | P1: `{summary['all_p1_flags']}`\n- Summary: `{json.dumps(summary, ensure_ascii=False)}`\n")
            return 0
        wake = min(compute_next_5m_slot(now_utc, 20) if args.align_5m else now_utc + timedelta(seconds=max(1, args.interval_sec)), until_utc)
        while not stop["flag"] and datetime.now(timezone.utc) < wake:
            time.sleep(min(1.0, max(0.05, (wake - datetime.now(timezone.utc)).total_seconds())))
        cycle += 1

if __name__ == "__main__":
    sys.exit(main())
