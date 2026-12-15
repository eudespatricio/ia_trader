"""Independent behavioral verification suite for Wave S12-B (Core-2 + TapeReading ablation)."""
from __future__ import annotations

import csv
import json
import math
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from agents import (
    AgentSignal,
    MacroAgent,
    OnChainAgent,
    OrderFlowAgent,
    RiskSentinelAgent,
    SentimentAgent,
    TechnicalAgent,
)
from agents.tape_reading_agent import TapeReadingAgent
from consensus_judge import ConsensusJudge
from scripts.eval_s8_wave1_oos import compute_btc_1h_regimes
from scripts.eval_s12b_dir1h_core_tape_ablation import (
    ALL_VARIANTS,
    COST_REGIMES,
    MICRO_START_MS,
    MICRO_SYMS_3,
    MICRO_SYMS_6,
    PRE_2048_SPLIT_MS,
    decide_variant_signal,
    replay_live_flow_gate_log,
    run_side_stratified_permutation_test,
)
from scripts.majors_s6_sim import B1H, FastCachedEnricher, SD, build_sd

ROOT = Path(__file__).resolve().parents[1]
CACHE_DB = ROOT / "datasets" / "market_cache.db"
MICRO_DB = ROOT / "datasets" / "microstructure.db"
S12_REPORT = ROOT / "datasets" / "reports" / "s12_directional_1h_oos_20261214.json"
S12B_REPORT = ROOT / "datasets" / "reports" / "s12b_dir1h_core_tape_ablation_20261215.json"
TRIAL_LOG = ROOT / "datasets" / "reports" / "trial_log.csv"


def _ro_sqlite(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=5.0)


def _sig(name: str, direction: str, conf: float = 0.80, veto: bool = False) -> AgentSignal:
    return AgentSignal(name, direction, conf, 1.0, f"test_{name}_{direction}", is_veto=veto)


def _assert_all_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj!r}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


def _make_synth_sd(sym: str, ts: np.ndarray, o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, atr: np.ndarray) -> SD:
    sd = SD()
    sd.sym, sd.ts, sd.o, sd.h, sd.l, sd.c, sd.atr, sd.n = sym, ts, o, h, l, c, atr, len(ts)
    sd.df = pd.DataFrame({"timestamp": ts, "open": o, "high": h, "low": l, "close": c, "atr_14": atr})
    sd.kc_mid = c.copy()
    return sd


def test_zero_lookahead_future_perturbation() -> None:
    """Mutating OHLCV strictly after index t causes exact 0.0 delta across features, agents, and variants at t and t-5."""
    with _ro_sqlite(CACHE_DB) as con:
        df = pd.read_sql_query(
            "SELECT timestamp, open, high, low, close, volume FROM candles "
            "WHERE symbol='BTCUSDT' AND timeframe='1h' AND timestamp <= 1797300000000 "
            "ORDER BY timestamp DESC LIMIT 400",
            con,
        )
    df = df.sort_values("timestamp").reset_index(drop=True)
    assert len(df) == 400

    raw_t = len(df) - 50
    raw_t5 = raw_t - 5
    df_mut = df.copy()
    df_mut.loc[raw_t + 1 :, ["high", "close", "volume"]] *= 2.0

    sd_orig = build_sd("BTCUSDT", df)
    sd_mut = build_sd("BTCUSDT", df_mut)
    reg_orig, _ = compute_btc_1h_regimes(df)
    reg_mut, _ = compute_btc_1h_regimes(df_mut)
    assert np.array_equal(reg_orig[: raw_t + 1], reg_mut[: raw_t + 1])

    ts_t, ts_t5 = int(df["timestamp"].iloc[raw_t]), int(df["timestamp"].iloc[raw_t5])
    sd_idx_t = int(np.searchsorted(sd_orig.ts, ts_t))
    sd_idx_t5 = int(np.searchsorted(sd_orig.ts, ts_t5))
    assert int(sd_orig.ts[sd_idx_t]) == ts_t and int(sd_mut.ts[sd_idx_t]) == ts_t
    assert int(sd_orig.ts[sd_idx_t5]) == ts_t5 and int(sd_mut.ts[sd_idx_t5]) == ts_t5

    for col in sd_orig.df.select_dtypes(include=[np.number]).columns:
        a = sd_orig.df[col].to_numpy(dtype=float)[: sd_idx_t + 1]
        b = sd_mut.df[col].to_numpy(dtype=float)[: sd_idx_t + 1]
        assert np.array_equal(a, b, equal_nan=True), f"Lookahead drift in feature {col}"

    judge = ConsensusJudge(min_consensus_threshold=0.30)
    agents_list = [
        TechnicalAgent(model=None),
        OrderFlowAgent(),
        MacroAgent(),
        OnChainAgent(),
        SentimentAgent(),
        RiskSentinelAgent(),
    ]
    tape = TapeReadingAgent(db_path=str(MICRO_DB))
    enr_orig = FastCachedEnricher(str(CACHE_DB), str(MICRO_DB))
    enr_mut = FastCachedEnricher(str(CACHE_DB), str(MICRO_DB))
    try:
        for sd_idx, r_idx in ((sd_idx_t, raw_t), (sd_idx_t5, raw_t5)):
            row_o = {**sd_orig.df.iloc[sd_idx].to_dict(), "regime": str(reg_orig[r_idx])}
            row_m = {**sd_mut.df.iloc[sd_idx].to_dict(), "regime": str(reg_mut[r_idx])}
            close_ts = int(sd_orig.ts[sd_idx]) + B1H
            ctx_o = enr_orig.enrich("BTCUSDT", row_o, sd_orig.df.iloc[max(0, sd_idx - 199) : sd_idx + 1], close_ts, timeframe="1h")
            ctx_m = enr_mut.enrich("BTCUSDT", row_m, sd_mut.df.iloc[max(0, sd_idx - 199) : sd_idx + 1], close_ts, timeframe="1h")
            for k, val in ctx_o.items():
                if isinstance(val, (int, float)) and not (isinstance(val, float) and math.isnan(val)):
                    assert ctx_m[k] == val, f"Context drift in {k}"

            sigs_o = [ag.evaluate(ctx_o) for ag in agents_list]
            sigs_m = [ag.evaluate(ctx_m) for ag in agents_list]
            for so, sm in zip(sigs_o, sigs_m):
                assert (so.direction, so.confidence, so.is_veto) == (sm.direction, sm.confidence, sm.is_veto)

            tr_o = tape.evaluate("BTCUSDT", direction="BUY", now_ms=close_ts, allow_live_fallback=False)
            tr_m = tape.evaluate("BTCUSDT", direction="BUY", now_ms=close_ts, allow_live_fallback=False)
            assert (tr_o["status"], tr_o["vote"], tr_o["confidence"]) == (tr_m["status"], tr_m["vote"], tr_m["confidence"])

            tr_ok_o, tr_ok_m = tr_o["status"] == "OK", tr_m["status"] == "OK"
            tr_v_o = 1 if tr_o["vote"] == "BUY" else (-1 if tr_o["vote"] == "SELL" else 0)
            tr_v_m = 1 if tr_m["vote"] == "BUY" else (-1 if tr_m["vote"] == "SELL" else 0)
            ta_o, of_o, mac_o, onc_o, snt_o, rs_o = sigs_o
            ta_m, of_m, mac_m, onc_m, snt_m, rs_m = sigs_m
            for v in ALL_VARIANTS:
                out_o = decide_variant_signal(v, judge, ta_o, ta_o, of_o, snt_o, mac_o, onc_o, str(reg_orig[r_idx]), rs_o.is_veto, False, False, False, False, tr_ok_o, tr_v_o)
                out_m = decide_variant_signal(v, judge, ta_m, ta_m, of_m, snt_m, mac_m, onc_m, str(reg_mut[r_idx]), rs_m.is_veto, False, False, False, False, tr_ok_m, tr_v_m)
                assert out_o == out_m, f"Lookahead signal delta in {v} at raw_idx={r_idx}"
    finally:
        enr_orig.close()
        enr_mut.close()


def test_side_stratified_permutation_rigor_and_edge_cases() -> None:
    """Bear-drift random 90% SHORT gets ~0 alpha & high p; true-timing top-tail gets p<0.01; edge cases safe."""
    rng = np.random.default_rng(1234)
    pool: Dict[Any, np.ndarray] = {
        ("BTCUSDT", -1): rng.normal(0.45, 0.50, size=800),
        ("ETHUSDT", -1): rng.normal(0.45, 0.50, size=800),
        ("BTCUSDT", 1): rng.normal(-0.50, 0.50, size=800),
        ("ETHUSDT", 1): rng.normal(-0.50, 0.50, size=800),
    }

    rand_trades = [
        {"sym": sym, "d": d, "r_net": float(pool[(sym, d)][idx])}
        for sym in ("BTCUSDT", "ETHUSDT")
        for d, cnt in ((-1, 90), (1, 10))
        for idx in rng.choice(len(pool[(sym, d)]), size=cnt, replace=False)
    ]
    bear_res = run_side_stratified_permutation_test(rand_trades, pool, n_perm=1000, seed=42)
    assert bear_res["null_mean_avg_r"] > 0.25
    assert abs(bear_res["alpha_over_side_null_r"]) < 0.20
    assert bear_res["p_perm_side_stratified"] > 0.15

    top_trades = [
        {"sym": sym, "d": d, "r_net": float(val)}
        for sym in ("BTCUSDT", "ETHUSDT")
        for d, cnt in ((-1, 90), (1, 10))
        for val in np.sort(pool[(sym, d)])[::-1][:cnt]
    ]
    timing_res = run_side_stratified_permutation_test(top_trades, pool, n_perm=1000, seed=42)
    assert timing_res["alpha_over_side_null_r"] > 0.0
    assert timing_res["p_perm_side_stratified"] < 0.01

    empty_res = run_side_stratified_permutation_test([], pool, n_perm=200, seed=42)
    assert empty_res["n_trades"] == 0 and empty_res["p_perm_side_stratified"] == 1.0
    assert empty_res["alpha_over_side_null_r"] == 0.0 and empty_res["by_side"] == {}

    short_only = [t for t in rand_trades if t["d"] == -1]
    single_res = run_side_stratified_permutation_test(short_only, pool, n_perm=500, seed=42)
    assert single_res["n_trades"] == len(short_only)
    assert single_res["by_side"]["SHORT"]["n"] == len(short_only)
    assert single_res["by_side"]["LONG"]["n"] == 0
    assert 0.0 <= single_res["p_perm_side_stratified"] <= 1.0


def test_decide_variant_signal_semantics_and_tape_isolation() -> None:
    """Verify V0..V7 isolation of contextual agents, TapeReading fail-open/closed, single-primary bypass, and vetoes."""
    assert len(ALL_VARIANTS) == 8
    judge = ConsensusJudge(min_consensus_threshold=0.30)
    ta_b, ta_mod, ta_h = _sig("TechnicalAgent", "BUY", 0.85), _sig("TechnicalAgent", "BUY", 0.72), _sig("TechnicalAgent", "HOLD", 0.50)
    of_b, of_mod, of_h = _sig("OrderFlowAgent", "BUY", 0.85), _sig("OrderFlowAgent", "BUY", 0.72), _sig("OrderFlowAgent", "HOLD", 0.50)
    snt_h, mac_h, onc_h = _sig("SentimentAgent", "HOLD", 0.50), _sig("MacroAgent", "HOLD", 0.50), _sig("OnChainAgent", "HOLD", 0.50)
    snt_s, mac_s, onc_s = _sig("SentimentAgent", "SELL", 0.95), _sig("MacroAgent", "SELL", 0.95), _sig("OnChainAgent", "SELL", 0.95)

    # a) Contextual SELL lock dilutes/blocks BUY in V0/V1 while Core-2 V2/V3/V4 ignore contextual agents
    for v in ("V0_PROD_6AG_NO_TAPE", "V1_PROD_6AG_WITH_TAPE"):
        d, _ = decide_variant_signal(v, judge, ta_mod, ta_mod, of_mod, snt_s, mac_s, onc_s, "SIDEWAYS_RANGE", False, False, False, False, False, True, 1)
        assert d <= 0, f"{v} failed to block/flip BUY under contextual SELL lock"
    for v in ("V2_CORE2_NO_TAPE", "V3_CORE2_WITH_TAPE", "V4_CORE2_WITH_TAPE_STRICT_MICRO"):
        d, conf = decide_variant_signal(v, judge, ta_mod, ta_mod, of_mod, snt_s, mac_s, onc_s, "SIDEWAYS_RANGE", False, False, False, False, False, True, 1)
        assert d == 1 and conf >= 0.70, f"{v} should ignore contextual SELL lock"

    # b) TapeReading UNAVAILABLE (tr_ok=False): V3 fail-open enters; V4/V5/V6/V7 fail-closed block
    d3, conf3 = decide_variant_signal("V3_CORE2_WITH_TAPE", judge, ta_b, ta_b, of_b, snt_h, mac_h, onc_h, "BULL_TREND", False, False, False, False, False, False, 0)
    assert d3 == 1 and conf3 >= 0.70
    for v in ("V4_CORE2_WITH_TAPE_STRICT_MICRO", "V5_TECH_ONLY_WITH_TAPE", "V6_D3_ML_WITH_TAPE", "V7_D3_ML_CORE2_TAPE"):
        d, _ = decide_variant_signal(v, judge, ta_b, ta_b, of_b, snt_h, mac_h, onc_h, "BULL_TREND", False, False, False, False, False, False, 0)
        assert d == 0, f"{v} must fail-closed when tr_ok=False"

    # c) TapeReading OK & opposing (tr_v=-1 vs BUY consensus): V1/V3/V4/V5/V6/V7 block; V0/V2 ignore tape
    for v in ("V0_PROD_6AG_NO_TAPE", "V2_CORE2_NO_TAPE"):
        d, conf = decide_variant_signal(v, judge, ta_b, ta_b, of_b, snt_h, mac_h, onc_h, "BULL_TREND", False, False, False, False, False, True, -1)
        assert d == 1 and conf >= 0.70
    for v in ("V1_PROD_6AG_WITH_TAPE", "V3_CORE2_WITH_TAPE", "V4_CORE2_WITH_TAPE_STRICT_MICRO", "V5_TECH_ONLY_WITH_TAPE", "V6_D3_ML_WITH_TAPE", "V7_D3_ML_CORE2_TAPE"):
        d, _ = decide_variant_signal(v, judge, ta_b, ta_b, of_b, snt_h, mac_h, onc_h, "BULL_TREND", False, False, False, False, False, True, -1)
        assert d == 0, f"{v} must block on opposing TapeReading"

    # d) Single-primary bypass (V5/V6), vetoes (P1, P2, near-S/R), and unknown variant
    for v in ("V2_CORE2_NO_TAPE", "V3_CORE2_WITH_TAPE", "V4_CORE2_WITH_TAPE_STRICT_MICRO", "V7_D3_ML_CORE2_TAPE"):
        d, _ = decide_variant_signal(v, judge, ta_b, ta_b, of_h, snt_h, mac_h, onc_h, "BULL_TREND", False, False, False, False, False, True, 1)
        assert d == 0, f"{v} requires min_directional_agents=2 when OF=HOLD"
    for v in ("V5_TECH_ONLY_WITH_TAPE", "V6_D3_ML_WITH_TAPE"):
        d, conf = decide_variant_signal(v, judge, ta_b, ta_b, of_h, snt_h, mac_h, onc_h, "BULL_TREND", False, False, False, False, False, True, 1)
        assert d == 1 and conf >= 0.70
    assert decide_variant_signal("V5_TECH_ONLY_WITH_TAPE", judge, ta_h, ta_b, of_h, snt_h, mac_h, onc_h, "BULL_TREND", False, False, False, False, False, True, 1)[0] == 0
    assert decide_variant_signal("V6_D3_ML_WITH_TAPE", judge, ta_h, ta_b, of_h, snt_h, mac_h, onc_h, "BULL_TREND", False, False, False, False, False, True, 1)[0] == 1

    ta_s, of_s = _sig("TechnicalAgent", "SELL", 0.85), _sig("OrderFlowAgent", "SELL", 0.85)
    for p1, vp2_b, vp2_s, sr_b, sr_s, tr_v in (
        (True, False, False, False, False, 1),
        (False, True, False, False, False, 1),
        (False, False, False, True, False, 1),
        (False, False, True, False, False, -1),
        (False, False, False, False, True, -1),
    ):
        ta_sig, of_sig = (ta_b, of_b) if tr_v > 0 else (ta_s, of_s)
        for v in ALL_VARIANTS:
            d, _ = decide_variant_signal(v, judge, ta_sig, ta_sig, of_sig, snt_h, mac_h, onc_h, "BULL_TREND", p1, vp2_b, vp2_s, sr_b, sr_s, True, tr_v)
            assert d == 0, f"{v} bypassed veto ({p1=}, {vp2_b=}, {vp2_s=}, {sr_b=}, {sr_s=})"

    with pytest.raises(ValueError):
        decide_variant_signal("V99_UNKNOWN", judge, ta_b, ta_b, of_b, snt_h, mac_h, onc_h, "BULL_TREND", False, False, False, False, False, True, 1)


def test_replay_live_flow_gate_log_alignment_and_perm(tmp_path: Path) -> None:
    """Verify causal floor_hour(ts_ms) - 3600000 alignment and PASSED vs BLOCKED side-stratified permutation."""
    n = 40
    ts = MICRO_START_MS + np.arange(n, dtype=np.int64) * B1H
    o, h, l, c, atr = np.full(n, 100.0), np.full(n, 100.2), np.full(n, 99.8), np.full(n, 100.0), np.full(n, 2.0)
    h[6:10], l[6:10], c[6:10] = 108.0, 99.6, 107.0   # Bar 5: BUY TP win, SELL SL loss
    h[16:20], l[16:20], c[16:20] = 100.4, 92.0, 93.0  # Bar 15: SELL TP win, BUY SL loss
    sd1h = {"BTCUSDT": _make_synth_sd("BTCUSDT", ts, o, h, l, c, atr)}

    rows: List[tuple[int, str, str, str, str]] = []
    for k in range(6):
        ts_buy_5 = int(ts[6] + B1H - 1) if k == 5 else int(ts[5] + B1H + k * 1000)
        rows.append((ts_buy_5, "BTCUSDT", "DIRECTIONAL", "BUY", "PASSED"))
        rows.append((int(ts[15] + B1H + k * 1000), "BTCUSDT", "DIRECTIONAL", "SELL", "PASSED"))
        rows.append((int(ts[5] + B1H + 50_000 + k * 1000), "BTCUSDT", "DIRECTIONAL", "SELL", "BLOCKED"))
        rows.append((int(ts[15] + B1H + 50_000 + k * 1000), "BTCUSDT", "DIRECTIONAL", "BUY", "BLOCKED"))
    rows.append((int(ts[0] + B1H - 1), "BTCUSDT", "DIRECTIONAL", "BUY", "PASSED"))   # floor_hour - B1H < ts[0] -> skipped
    rows.append((int(ts[-1] + B1H + 1000), "BTCUSDT", "DIRECTIONAL", "BUY", "PASSED"))  # last bar -> skipped
    rows.append((int(ts[5] + B1H + 100), "BTCUSDT", "SCALP", "BUY", "PASSED"))

    db_file = tmp_path / "flow_gate.db"
    with sqlite3.connect(db_file, timeout=5.0) as con_w:
        con_w.execute("CREATE TABLE flow_gate_log (ts_ms INTEGER, symbol TEXT, strategy_type TEXT, direction TEXT, decision TEXT)")
        con_w.executemany("INSERT INTO flow_gate_log VALUES (?, ?, ?, ?, ?)", rows)
        con_w.commit()

    with _ro_sqlite(db_file) as con_ro:
        res = replay_live_flow_gate_log(con_ro, sd1h, {}, cost_side=COST_REGIMES["16bps"], n_perm=500, seed=42)

    assert res["total_db_rows"] == 26 and res["evaluated_rows"] == 24 and res["skipped_rows"] == 2
    assert res["groups"]["PASSED"]["ALL"]["n"] == 12 and res["groups"]["BLOCKED"]["ALL"]["n"] == 12
    assert res["groups"]["PASSED"]["ALL"]["avg_r"] > 0.5 and res["groups"]["BLOCKED"]["ALL"]["avg_r"] < -0.5
    assert res["permutation_test"]["side_stratified"]["diff_avg_r"] > 1.0
    assert res["permutation_test"]["side_stratified"]["p_perm"] < 0.01


def test_s12b_report_contract_parity_trial_log_and_pilot_ro() -> None:
    """Validate S12-B JSON schema, finite numbers, S12 parity, trial_log monotonicity, and RO pilot DB."""
    def _reject_bad_const(val: str) -> Any:
        raise ValueError(f"Invalid JSON constant {val!r}")

    assert S12B_REPORT.is_file() and S12_REPORT.is_file() and TRIAL_LOG.is_file()
    rep = json.loads(S12B_REPORT.read_text(encoding="utf-8"), parse_constant=_reject_bad_const)
    s12 = json.loads(S12_REPORT.read_text(encoding="utf-8"), parse_constant=_reject_bad_const)
    _assert_all_finite(rep)

    assert MICRO_SYMS_3 == ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    assert len(MICRO_SYMS_6) == 6 and set(MICRO_SYMS_3).issubset(MICRO_SYMS_6)
    assert MICRO_START_MS < PRE_2048_SPLIT_MS
    assert COST_REGIMES == {"10bps": 0.0005, "16bps": 0.0008, "24bps": 0.0012}

    meta, par = rep["metadata"], rep["parity_check"]
    assert meta["read_only_db"] is True and meta["live_models_unchanged_sha256"] is True
    assert par["passed"] is True and par["delta_n"] == 0 and par["delta_pf"] == 0.0
    assert par["s12_d0_n"] == s12["controls"]["D0_PROD"]["OOS_REF"]["trades_count"]
    assert par["v0_matched_n"] == par["s12_d0_n"]

    lh = rep["long_horizon_3majors_16bps"]
    assert {"V0_PROD_6AG_NO_TAPE", "V2_CORE2_NO_TAPE", "V3_CORE2_WITH_TAPE"}.issubset(lh.keys())
    for v_res in lh.values():
        assert {"WF_2024", "WF_2025", "WF_2026", "OOS_REF"}.issubset(v_res.keys())

    for sec in ("micro_60d_3majors", "micro_60d_6majors"):
        assert {"10bps", "16bps", "24bps"}.issubset(rep[sec].keys())
        for reg in ("10bps", "16bps", "24bps"):
            assert set(ALL_VARIANTS).issubset(rep[sec][reg].keys())
            if reg in ("10bps", "16bps"):
                for v in ALL_VARIANTS:
                    assert "side_stratified_permutation" in rep[sec][reg][v]

    lfg = rep["live_flow_gate_counterfactual"]
    for reg in ("10bps", "16bps"):
        assert {"PASSED", "BLOCKED"}.issubset(lfg[reg]["groups"].keys()) and "permutation_test" in lfg[reg]

    with TRIAL_LOG.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["trial_id"] == "LEGACY_F3_01"
    trial_nums = [int(m.group(1)) for r in rows if (m := re.fullmatch(r"TRIAL_(\d+)", r["trial_id"]))]
    assert len(trial_nums) >= 220 and all(trial_nums[i] < trial_nums[i + 1] for i in range(len(trial_nums) - 1))
    s12b_idx = [i for i, r in enumerate(rows) if r["experiment"].startswith("E_S12B_")]
    assert len(s12b_idx) >= 10 and s12b_idx == list(range(len(rows) - len(s12b_idx), len(rows)))

    with _ro_sqlite(CACHE_DB) as con:
        pilot_row = con.execute("SELECT value FROM simulation_settings WHERE key='pilot_start_utc'").fetchone()
        cb_row = con.execute("SELECT state FROM circuit_breaker_state LIMIT 1").fetchone()
    assert pilot_row is not None and pilot_row[0] == "2026-12-14 23:34:24"
    assert cb_row is not None and cb_row[0] == "CLEAR"
