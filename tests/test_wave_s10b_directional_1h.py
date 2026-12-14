"""Independent verification suite for Wave S10-B DIRECTIONAL 1h autopsy & causal redesign."""
from __future__ import annotations

import ast, copy, csv, glob, hashlib, json, math, os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np, pandas as pd, pytest

from data.swing_4h_strategy import SWING_4H_BAR_MS
from ml_two_stage import _BinaryMetaCalibrator
from model_trainer import DEAD_ML_FEATURES, F0_TECH_NON_STATIONARY_EXTRA
from scripts.eval_s10b_directional_1h_redesign import BinaryMetaEnsemble, evaluate_s10b_go_gate, fit_causal_binary_meta_ensemble, generate_d1_primary_signals, generate_d2_signals, run_monte_carlo_dd
from scripts.eval_s9b_portfolio_reference import _simulate_unified_ledger, _uniform_ladder_outcome
from scripts.majors_s6_sim import B15, B1H, DAY, SD, build_sd, ro_connect
from scripts.run_paper_simulation import PaperTradingDaemon
from scripts.s10b_directional_1h_autopsy import B5M, F0_COLS_COUNT, _CENTER_F0_COLS, _SIGNED_F0_COLS, _SWAP_F0_PAIRS, align_4h_to_1h_causal, classify_technical_trigger_source, compute_calendar_uniqueness_weights, side_align_f0_features, simulate_ladder_with_anatomy, simulate_unified_ledger_ext

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "datasets" / "reports" / "s10b_directional_1h_oos_20261214.json"
TRIAL_LOG_PATH, CACHE_DB_PATH = ROOT / "datasets" / "reports" / "trial_log.csv", ROOT / "datasets" / "market_cache.db"
AUTOPSY_SCRIPT, REDESIGN_SCRIPT = ROOT / "scripts" / "s10b_directional_1h_autopsy.py", ROOT / "scripts" / "eval_s10b_directional_1h_redesign.py"
FCOLS_33: Tuple[str, ...] = (
    "macd_line", "macd_signal", "macd_hist", "macd_diff", "dist_sma_20", "dist_ema_9", "dist_ema_21", "rsi_14",
    "stoch_k", "stoch_d", "rsi_overbought", "rsi_oversold", "atr_pct", "natr_14", "bb_width", "bb_pband",
    "vol_sma_ratio", "volume_zscore_20", "dist_vwap_pct", "returns", "log_returns", "volatility_20", "hl_spread",
    "liquidity_sweep_bull", "liquidity_sweep_bear", "dist_resistance_pct", "dist_support_pct",
    "inside_bullish_fvg", "inside_bearish_fvg", "inside_bullish_ob", "inside_bearish_ob", "at_bullish_poi", "at_bearish_poi",
)

def _make_synthetic_1h_ohlcv(n: int = 2200, seed: int = 23) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = 1_704_067_200_000 + np.arange(n, dtype=np.int64) * B1H
    phase = np.sin(np.linspace(0.0, 6.0 * np.pi, n))
    close = 40_000.0 * np.exp(np.cumsum(0.0024 * phase + rng.normal(0.0, 0.0045, n)))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0038, 0.0015, n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0038, 0.0015, n)))
    vol = 1_200.0 * (1.0 + 2.2 * np.abs(phase) + rng.uniform(0.0, 0.9, n))
    return pd.DataFrame({"timestamp": ts, "open": open_, "high": high, "low": low, "close": close, "volume": vol})

def _make_synthetic_meta_dataset(n: int = 380, seed: int = 31) -> Tuple[Dict[str, pd.DataFrame], Dict[str, np.ndarray], int]:
    ts = 1_704_067_200_000 + np.arange(n, dtype=np.int64) * B1H
    cutoff_ms, per_sym, sides_by_sym = int(ts[int(n * 0.78)]), {}, {}
    swap_flat = {c for pair in _SWAP_F0_PAIRS for c in pair}
    for s_idx, sym in enumerate(("BTCUSDT", "ETHUSDT")):
        srng = np.random.default_rng(seed + s_idx * 17)
        close = (30_000.0 if s_idx == 0 else 2_000.0) * np.exp(np.cumsum(srng.normal(0.0, 0.009, n)))
        atr = close * 0.012
        data: Dict[str, Any] = {"timestamp": ts, "open": close, "high": close + atr * srng.uniform(0.3, 1.9, n), "low": close - atr * srng.uniform(0.3, 1.9, n), "close": close, "atr_14": atr}
        for col in FCOLS_33:
            if col in _CENTER_F0_COLS:
                ctr = _CENTER_F0_COLS[col]
                span = 0.45 if ctr == 0.5 else 35.0
                data[col] = ctr + srng.uniform(-span, span, n)
            elif col in ("dist_resistance_pct", "dist_support_pct"):
                vals = srng.uniform(0.2, 4.5, n)
                vals[srng.random(n) < 0.12] = np.nan
                data[col] = vals
            elif col in swap_flat:
                data[col] = srng.integers(0, 2, n).astype(float)
            else:
                data[col] = srng.normal(0.0, 1.0, n)
        per_sym[sym] = pd.DataFrame(data)
        sides = np.zeros(n, dtype=np.float64)
        active_ix = np.arange(5, n - 2, 3)
        sides[active_ix] = np.where((active_ix + s_idx) % 2 == 0, 1.0, -1.0)
        sides_by_sym[sym] = sides
    return per_sym, sides_by_sym, cutoff_ms

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

@pytest.mark.parametrize("eval_raw_idx", [1901, 1903])  # 1901 is mid-4h-candle; 1903 closes 4h bar
def test_future_perturbation_preserves_4h_alignment_d1_and_d2_bit_identical(eval_raw_idx: int) -> None:
    raw_a = _make_synthetic_1h_ohlcv(n=2200, seed=23)
    t_eval = int(raw_a["timestamp"].iloc[eval_raw_idx])
    raw_b = raw_a.copy()
    fut_mask = raw_b["timestamp"] > t_eval
    assert int(fut_mask.sum()) > 200
    raw_b.loc[fut_mask, ["open", "high", "low", "close"]] *= 4.75
    raw_b.loc[fut_mask, "volume"] *= 11.0
    sd_a, sd_b = build_sd("BTCUSDT", raw_a), build_sd("BTCUSDT", raw_b)
    htf_a, htf_b = align_4h_to_1h_causal(raw_a, sd_a), align_4h_to_1h_causal(raw_b, sd_b)
    for sd_x, htf_x in ((sd_a, htf_a), (sd_b, htf_b)):
        c4_ts = htf_x["bar4h_close_ts"].to_numpy(dtype=np.float64)
        fin = np.isfinite(c4_ts)
        assert np.any(fin) and np.all(c4_ts[fin] <= (sd_x.ts + B1H)[fin]) and np.all((c4_ts[fin].astype(np.int64) % SWING_4H_BAR_MS) == 0)
    sr_fn = PaperTradingDaemon._directional_near_sr_blocked
    reg_a = np.where(sd_a.c >= sd_a.df["sma_200"].to_numpy(float), "BULL_TREND", "BEAR_TREND")
    reg_b = np.where(sd_b.c >= sd_b.df["sma_200"].to_numpy(float), "BULL_TREND", "BEAR_TREND")
    d1_a, d1_b = generate_d1_primary_signals(sd_a, sr_fn), generate_d1_primary_signals(sd_b, sr_fn)
    d2_a, d2_b = generate_d2_signals(sd_a, htf_a, reg_a, sr_fn), generate_d2_signals(sd_b, htf_b, reg_b, sr_fn)
    ma, mb = sd_a.ts <= t_eval, sd_b.ts <= t_eval
    assert int(ma.sum()) == int(mb.sum()) > 1500 and np.array_equal(sd_a.ts[ma], sd_b.ts[mb])
    assert np.array_equal(htf_a.loc[ma].to_numpy(float), htf_b.loc[mb].to_numpy(float), equal_nan=True)
    assert np.array_equal(d1_a[ma], d1_b[mb]) and np.array_equal(d2_a[ma], d2_b[mb])
    assert int((d1_a[ma] == 1).sum()) >= 5 and int((d1_a[ma] == -1).sum()) >= 5
    assert int((d2_a[ma] == 1).sum()) >= 2 and int((d2_a[ma] == -1).sum()) >= 2
    assert not np.array_equal(htf_a.loc[~ma, "c_4h"].to_numpy(float), htf_b.loc[~mb, "c_4h"].to_numpy(float), equal_nan=True)
    tiny_sd = SD()
    tiny_sd.df, tiny_sd.ts, tiny_sd.n = raw_a.iloc[:2].copy(), raw_a["timestamp"].iloc[:2].to_numpy(np.int64), 2
    empty_htf = align_4h_to_1h_causal(raw_a.iloc[:2], tiny_sd)
    assert empty_htf.shape == (2, 6) and bool(empty_htf.isna().all().all())

def test_fit_causal_binary_meta_ensemble_strict_embargo_and_future_invariance() -> None:
    per_sym_a, sides_by_sym, cutoff_ms = _make_synthetic_meta_dataset()
    horizon = 24
    ens_a, man_a = fit_causal_binary_meta_ensemble(per_sym_a, sides_by_sym, FCOLS_33, cutoff_ms, horizon, 2.5, 2.0)
    assert isinstance(ens_a, BinaryMetaEnsemble)
    assert man_a["n_features"] == F0_COLS_COUNT == 33 and man_a["cutoff_ts_ms"] == cutoff_ms
    assert man_a["max_label_end_ts"] == man_a["max_train_ts"] + horizon * B1H < cutoff_ms and man_a["zero_lookahead_asserted"] is True
    eval_df = per_sym_a["BTCUSDT"].iloc[300:340].reset_index(drop=True)
    eval_sides = np.where(np.arange(len(eval_df)) % 2 == 0, 1.0, -1.0)
    probs_a = ens_a.predict_meta(eval_df, eval_sides)
    assert probs_a.shape == (len(eval_df),) and np.all(np.isfinite(probs_a)) and np.all((probs_a >= 0.0) & (probs_a <= 1.0))
    per_sym_b = {s: df.copy() for s, df in per_sym_a.items()}
    for df_b in per_sym_b.values():
        post = df_b["timestamp"] >= cutoff_ms
        df_b.loc[post, ["open", "high", "low", "close", "atr_14"]] *= 9.0
        for col in FCOLS_33:
            df_b.loc[post, col] = -77.0
    ens_b, man_b = fit_causal_binary_meta_ensemble(per_sym_b, sides_by_sym, FCOLS_33, cutoff_ms, horizon, 2.5, 2.0)
    assert man_a == man_b
    np.testing.assert_allclose(probs_a, ens_b.predict_meta(eval_df, eval_sides), rtol=0.0, atol=1e-12)

def test_fit_causal_binary_meta_ensemble_rejects_feature_contract_violations() -> None:
    per_sym, sides_by_sym, cutoff_ms = _make_synthetic_meta_dataset(n=180)
    dead_col, f0_ns_col = sorted(DEAD_ML_FEATURES)[0], sorted(F0_TECH_NON_STATIONARY_EXTRA)[0]
    for df in per_sym.values():
        for extra in ("funding_rate", "funding_zscore", dead_col, f0_ns_col, "extra_dummy"):
            df[extra] = 0.01
    invalid_fcols: Sequence[Tuple[Sequence[str], str]] = (
        (FCOLS_33[:-1], "Feature contract violation"), ((*FCOLS_33, "extra_dummy"), "Feature contract violation"),
        ((*FCOLS_33[:-1], dead_col), "Feature contract violation"), ((*FCOLS_33[:-1], f0_ns_col), "Feature contract violation"),
        ((*FCOLS_33[:-1], "funding_rate"), "Feature contract violation|Non-stationary or funding column leaked"),
        ((*FCOLS_33[:-1], "funding_zscore"), "Feature contract violation|Non-stationary or funding column leaked"),
        ((*FCOLS_33[:-1], "close"), "Non-stationary or funding column leaked"),
    )
    for bad_cols, err_match in invalid_fcols:
        with pytest.raises(RuntimeError, match=err_match):
            fit_causal_binary_meta_ensemble(per_sym, sides_by_sym, bad_cols, cutoff_ms=cutoff_ms, horizon=12)
    zero_sides = {s: np.zeros(len(df), dtype=np.float64) for s, df in per_sym.items()}
    with pytest.raises(ValueError, match="Zero primary-trigger samples"):
        fit_causal_binary_meta_ensemble(per_sym, zero_sides, FCOLS_33, cutoff_ms=cutoff_ms, horizon=12)

def test_side_align_f0_features_symmetry_and_exact_33_contract() -> None:
    rng, n = np.random.default_rng(99), 12
    raw = pd.DataFrame({c: rng.uniform(0.2, 4.0, n) for c in FCOLS_33})
    raw.loc[0, "dist_resistance_pct"], raw.loc[1, "dist_support_pct"] = np.nan, np.nan
    for c, ctr in _CENTER_F0_COLS.items():
        raw[c] = ctr + rng.uniform(-0.3 if ctr == 0.5 else -25.0, 0.3 if ctr == 0.5 else 25.0, n)
    pos, neg = side_align_f0_features(raw, np.ones(n), FCOLS_33), side_align_f0_features(raw, -np.ones(n), FCOLS_33)
    assert list(pos.columns) == list(FCOLS_33) == list(neg.columns) and pos.shape == (n, 33) == neg.shape
    swapped_cols = {c for pair in _SWAP_F0_PAIRS for c in pair}
    unsigned_cols = set(FCOLS_33) - set(_SIGNED_F0_COLS) - set(_CENTER_F0_COLS) - swapped_cols
    assert len(_SIGNED_F0_COLS) + len(_CENTER_F0_COLS) + len(swapped_cols) + len(unsigned_cols) == 33
    for c in _SIGNED_F0_COLS:
        np.testing.assert_allclose(pos[c], raw[c], rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(neg[c], -raw[c], rtol=0.0, atol=1e-15)
    for c, ctr in _CENTER_F0_COLS.items():
        np.testing.assert_allclose(pos[c], raw[c] - ctr, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(neg[c], -(raw[c] - ctr), rtol=0.0, atol=1e-15)
    for b_col, s_col in _SWAP_F0_PAIRS:
        np.testing.assert_allclose(pos[b_col], raw[b_col], equal_nan=True, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(neg[b_col], raw[s_col], equal_nan=True, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(neg[s_col], raw[b_col], equal_nan=True, rtol=0.0, atol=1e-15)
    for c in unsigned_cols:
        np.testing.assert_allclose(pos[c], raw[c], rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(neg[c], raw[c], rtol=0.0, atol=1e-15)
    mirrored = raw.copy()
    for c in _SIGNED_F0_COLS:
        mirrored[c] = -raw[c]
    for c, ctr in _CENTER_F0_COLS.items():
        mirrored[c] = 2.0 * ctr - raw[c]
    for b_col, s_col in _SWAP_F0_PAIRS:
        mirrored[b_col], mirrored[s_col] = raw[s_col].copy(), raw[b_col].copy()
    np.testing.assert_allclose(pos.to_numpy(), side_align_f0_features(mirrored, -np.ones(n), FCOLS_33).to_numpy(), equal_nan=True, rtol=0.0, atol=1e-14)
    with pytest.raises(ValueError, match="Expected exactly 33"):
        side_align_f0_features(raw, np.ones(n), FCOLS_33[:-1])
    with pytest.raises(ValueError, match="sides length"):
        side_align_f0_features(raw, np.ones(n - 1), FCOLS_33)

def test_binary_meta_ensemble_predict_meta_sr_nan_parity_and_short_swap() -> None:
    class _NaNSensitiveEst:
        classes_ = np.array([0, 1])
        def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
            r_nan, s_nan = np.isnan(X["dist_resistance_pct"].to_numpy(float)), np.isnan(X["dist_support_pct"].to_numpy(float))
            p1 = np.clip(0.25 + 0.35 * r_nan + 0.18 * s_nan + 0.02 * np.nan_to_num(X["dist_resistance_pct"].to_numpy(float), nan=0.0), 0.05, 0.95)
            return np.column_stack([1.0 - p1, p1])

    ens = BinaryMetaEnsemble(_NaNSensitiveEst(), _BinaryMetaCalibrator("none"), _NaNSensitiveEst(), _BinaryMetaCalibrator("none"), FCOLS_33)
    base = pd.DataFrame({c: np.full(4, 0.5) for c in FCOLS_33})
    base["dist_resistance_pct"], base["dist_support_pct"] = [0.0, 1.4, 0.0, 2.2], [1.9, 0.0, 0.0, 1.1]
    unmasked = base.assign(nearest_bsl=[0.0, 105.0, -1.0, 110.0], nearest_ssl=[95.0, 0.0, np.nan, 90.0])
    pre_masked = base.copy()
    pre_masked.loc[[0, 2], "dist_resistance_pct"], pre_masked.loc[[1, 2], "dist_support_pct"] = np.nan, np.nan
    for sides in (np.array([1.0, 1.0, 1.0, 1.0]), np.array([-1.0, -1.0, -1.0, -1.0]), np.array([1.0, -1.0, -1.0, 1.0])):
        np.testing.assert_allclose(ens.predict_meta(unmasked, sides), ens.predict_meta(pre_masked, sides), rtol=0.0, atol=1e-15)
    valid_zero = unmasked.assign(nearest_bsl=100.0, nearest_ssl=100.0)
    assert not np.allclose(ens.predict_meta(unmasked, np.array([1.0, -1.0, -1.0, 1.0])), ens.predict_meta(valid_zero, np.array([1.0, -1.0, -1.0, 1.0])))

def test_compute_calendar_uniqueness_weights_sparse_and_grouped() -> None:
    np.testing.assert_allclose(compute_calendar_uniqueness_weights([0, 72 * B1H, 150 * B1H], [48, 48, 48], bar_ms=B1H), [1.0, 1.0, 1.0], rtol=0.0, atol=1e-12)
    w_ov = compute_calendar_uniqueness_weights([0, 0, 50 * B1H], [10, 10, 10], bar_ms=B1H)
    np.testing.assert_allclose(w_ov, [0.75, 0.75, 1.5], rtol=0.0, atol=1e-12)
    assert abs(float(w_ov.mean()) - 1.0) <= 1e-12 and w_ov[0] == w_ov[1] < w_ov[2]
    np.testing.assert_allclose(compute_calendar_uniqueness_weights([0, 0], [24, 24], group_ids=["BTCUSDT", "ETHUSDT"], bar_ms=B1H), [1.0, 1.0], rtol=0.0, atol=1e-12)
    assert len(compute_calendar_uniqueness_weights([], [])) == 0
    with pytest.raises(ValueError, match="length"):
        compute_calendar_uniqueness_weights([0, B1H], [10])

def _build_ladder_scenario_bars(d_int: int, scenario: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    n, t0, entry, atr = 20, 1_735_689_600_000, 100.0, 2.0
    ts = t0 + np.arange(n, dtype=np.int64) * B1H
    c, h, l, atr_a = np.full(n, entry), np.full(n, entry + 0.4), np.full(n, entry - 0.4), np.full(n, atr)
    def _sb(j: int, fav: float, adv: float, cm: float = 0.0) -> None:
        if d_int > 0: h[j], l[j], c[j] = entry + fav, entry - adv, entry + cm
        else: l[j], h[j], c[j] = entry - fav, entry + adv, entry - cm
    if scenario == "SL": _sb(3, 1.2, 0.8); _sb(9, 0.3, 2.3, -2.1)
    elif scenario == "BE":
        _sb(4, 3.2, 0.3, 2.6)
        for k in range(5, 10): _sb(k, 1.8, -0.6, 1.2)
        _sb(10, 1.0, 0.2, -0.1)
    elif scenario == "TRAIL":
        _sb(3, 3.3, 0.5, 3.0)
        for k in range(4, 9): _sb(k, 3.6, -2.0, 3.2)
        _sb(9, 6.5, -3.5, 6.0); _sb(11, 5.5, -4.2, 4.4)
    elif scenario == "TIMEOUT":
        for k in range(1, 18): _sb(k, 1.6, 0.9, 0.7)
    return ts, h, l, c, atr_a, (np.array([ts[8] + B1H, ts[16] + B1H], dtype=np.int64), np.array([0.00025, -0.00015], dtype=np.float64))

@pytest.mark.parametrize("d_int", [1, -1])
@pytest.mark.parametrize("scenario", ["SL", "BE", "TRAIL", "TIMEOUT"])
def test_simulate_ladder_with_anatomy_parity_across_all_scenarios(d_int: int, scenario: str) -> None:
    ts, h, l, c, atr_a, ftuple = _build_ladder_scenario_bars(d_int, scenario)
    out = simulate_ladder_with_anatomy(ts, h, l, c, atr_a, 0, d_int, 1.0, 1.5, 2.5, 0.40, 0.30, 1.0, 16, ftuple)
    ref = _uniform_ladder_outcome(ts, h, l, c, atr_a, 0, d_int, B1H, 1.0, 1.5, 2.5, 0.0, 0.40, 0.30, 1.0, 16, ftuple)
    assert out is not None and ref is not None and out["fund_f"] != 0.0
    assert out["reason"] == scenario == ref["reason"] and out["open_t"] == ref["open_t"] and out["close_t"] == ref["close_t"]
    for k in ("net_f", "cost_f", "fund_f", "gross_f", "sl_pct"):
        assert abs(out[k] - ref[k]) <= 1e-12
    assert abs(out["net_f"] - (out["gross_ex_funding_f"] + out["fund_f"] - out["cost_f"])) <= 1e-12
    assert abs(out["gross_f"] - (out["gross_ex_funding_f"] + out["fund_f"])) <= 1e-12
    assert out["mfe_r"] >= 0.0 and out["mae_r"] >= 0.0 and out["mfe_pct"] >= 0.0 and out["mae_pct"] >= 0.0
    assert out["duration_bars"] >= 1 and (out["close_t"] - out["open_t"]) == out["duration_bars"] * B1H
    assert out["tp1_hit"] is (scenario in ("BE", "TRAIL")) and out["tp2_hit"] is (scenario == "TRAIL")

def test_simulate_ladder_with_anatomy_guardrails() -> None:
    ts, px, atr = np.array([0, B1H], dtype=np.int64), np.array([100.0, 101.0]), np.array([1.0, 1.0])
    assert simulate_ladder_with_anatomy(ts, px, px, px, atr, 1, 1, 1.0, 1.5, 2.5, 0.4, 0.3, 1.0, 12, None) is None
    assert simulate_ladder_with_anatomy(ts, px, px, px, np.zeros(2), 0, 1, 1.0, 1.5, 2.5, 0.4, 0.3, 1.0, 12, None) is None
    assert simulate_ladder_with_anatomy(ts, px, px, np.zeros(2), atr, 0, 1, 1.0, 1.5, 2.5, 0.4, 0.3, 1.0, 12, None) is None

def test_simulate_unified_ledger_ext_parity_with_reference() -> None:
    t0, t1 = 1_735_689_600_000, 1_735_689_600_000 + 5 * DAY
    def _ev(st: str, sym: str, d: int, ot: int, ct: int, sl: float, lev: float, rs: float, cap: float, nf: float, rank: float = 0.0) -> Dict[str, Any]:
        return {"strategy": st, "sym": sym, "d": d, "open_t": ot, "close_t": ct, "sl_pct": sl, "lev": lev, "risk_scale": rs, "cap_pct": cap, "net_f": nf, "rank": rank}
    evs = [
        _ev("DIRECTIONAL", "ETHUSDT", 1, t0, t0 + 4 * B1H, 0.01, 3.0, 1.0, 0.25, -0.012),
        _ev("DIRECTIONAL", "SOLUSDT", 1, t0, t0 + 3 * B1H, 0.015, 2.0, 1.0, 0.25, 0.025),
        _ev("DIRECTIONAL", "BTCUSDT", 1, t0, t0 + 3 * B1H, 0.01, 3.0, 1.0, 0.25, 0.030),  # blocked by CORR_CAP=2
        _ev("SCALP", "ETHUSDT", -1, t0 + B15, t0 + 3 * B15, 0.008, 3.0, 0.5, 0.20, 0.015),  # blocked by open ETH DIRECTIONAL
        _ev("DIRECTIONAL", "ETHUSDT", -1, t0 + 5 * B1H, t0 + 8 * B1H, 0.01, 2.5, 1.0, 0.25, -0.010),  # 2nd loss -> 2h streak cooldown
        _ev("DIRECTIONAL", "ETHUSDT", -1, t0 + 9 * B1H, t0 + 12 * B1H, 0.01, 2.5, 1.0, 0.25, 0.040),  # blocked by 2h cooldown
        _ev("SWING_4H", "BTCUSDT", -1, t0 + DAY, t0 + 2 * DAY, 0.02, 2.0, 1.0, 0.30, 0.032),
        _ev("GOLDEN_POT", "AVAXUSDT", 1, t0 + DAY + B5M, t0 + DAY + 6 * B5M, 0.012, 2.0, 0.3, 0.15, 0.018, 1.5),
        _ev("GOLDEN_POT", "ADAUSDT", 1, t0 + DAY + B5M, t0 + DAY + 6 * B5M, 0.012, 2.0, 0.3, 0.15, 0.018, 0.8),  # blocked by 5m bar cap
    ]
    ext, ref = simulate_unified_ledger_ext(evs, t0, t1), _simulate_unified_ledger(evs, t0, t1)
    for k, v in ref.items():
        assert ext["metrics"][k] == v, f"Ledger mismatch on {k}: {ext['metrics'][k]} vs {v}"
    assert ext["metrics"]["trades_count"] == 5 and (ext["metrics"]["n_long"] + ext["metrics"]["n_short"]) == 5

def test_run_monte_carlo_dd_determinism_and_bounds() -> None:
    r_vals = np.array([-1.2, 2.1, -1.0, -1.1, 1.6, -1.0, 0.8, -1.3, np.nan, np.inf, -1.0, 1.9] * 6, dtype=np.float64)
    mc1, mc2 = run_monte_carlo_dd(r_vals, n_iters=600, risk_pct=0.02, seed=77), run_monte_carlo_dd(r_vals, n_iters=600, risk_pct=0.02, seed=77)
    assert mc1 == mc2 and 0.0 <= mc1["median_max_dd_pct"] <= mc1["p95_max_dd_pct"] <= 100.0 and 0.0 <= mc1["prob_dd_gt_20pct"] <= 1.0
    zero_dd = {"median_max_dd_pct": 0.0, "p95_max_dd_pct": 0.0, "prob_dd_gt_20pct": 0.0}
    assert run_monte_carlo_dd(np.array([]), n_iters=100) == zero_dd and run_monte_carlo_dd(np.array([1.0, 2.0]), n_iters=0) == zero_dd
    assert run_monte_carlo_dd(np.full(40, 1.5), n_iters=200, risk_pct=0.01, seed=1) == zero_dd
    lose_mc = run_monte_carlo_dd(np.full(50, -1.0), n_iters=200, risk_pct=0.02, seed=1)
    assert lose_mc["prob_dd_gt_20pct"] == 1.0 and 0.0 < lose_mc["median_max_dd_pct"] <= 100.0

def test_classify_technical_trigger_source_distinguishes_all_categories() -> None:
    cases = (
        ({"direction": "BUY", "rationale": "Ensemble ML confirmou alta (p=0.63)", "metrics": {}}, "ML_ENSEMBLE"),
        ({"direction": "SELL", "rationale": "Modelo ML direcional acionado", "metrics": {}}, "ML_ENSEMBLE"),
        ({"direction": "BUY", "rationale": "Pullback institucional na EMA21", "metrics": {}}, "RSI_PULLBACK_REPIQUE"),
        ({"direction": "SELL", "rationale": "Repique corretivo em tendência de baixa", "metrics": {}}, "RSI_PULLBACK_REPIQUE"),
        ({"direction": "BUY", "rationale": "Neurônio de Momentum Ativo (RSI=61)", "metrics": {}}, "RSI_MOMENTUM_FALLBACK"),
        ({"direction": "BUY", "rationale": "Sinal técnico", "metrics": {"structural_sub_rule": "sweep_trigger"}}, "SWEEP_TRIGGER"),
        ({"direction": "SELL", "rationale": "Gatilho Estrutural de liquidez BSL", "metrics": {}}, "SWEEP_TRIGGER"),
        ({"direction": "HOLD", "rationale": "Sinal neutralizado perto de resistência", "metrics": {}}, "HOLD_NEAR_SR_PENALTY"),
        ({"direction": "HOLD", "rationale": "Exaustão de RSI detectada", "metrics": {}}, "HOLD_RSI_EXHAUSTION"),
        ({"direction": "HOLD", "rationale": "Sem confluência", "metrics": {}}, "HOLD_NEUTRAL"),
        ({"direction": "BUY", "rationale": "Custom experimental rule", "metrics": {}}, "OTHER"),
    )
    for payload, expected in cases:
        assert classify_technical_trigger_source(payload) == expected == classify_technical_trigger_source(SimpleNamespace(**payload))

def _passing_gate_fixtures() -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    cand = {
        "OOS_REF": {"profit_factor": 1.32, "expectancy_net_pct": 0.18, "net_pnl_usd": 1_450.0, "sharpe_net": 1.15, "max_dd_pct": 11.5, "trades_count": 140, "n_long": 75, "n_short": 65, "trade_skew": 75 / 65, "dsr": 0.96, "pbo_family": 0.22, "pbo_vs_d0": 0.18},
        "WF_2024": {"profit_factor": 1.25, "net_pnl_usd": 900.0, "max_dd_pct": 14.0},
        "WF_2025": {"profit_factor": 1.20, "net_pnl_usd": 820.0, "max_dd_pct": 13.0},
        "WF_2026": {"profit_factor": 1.18, "net_pnl_usd": 640.0, "max_dd_pct": 12.0},
        "pbo_family": 0.22, "pbo_vs_d0": 0.18, "dsr": 0.96,
    }
    return cand, {"net_pnl_usd": 2_650.0, "profit_factor": 1.31, "sharpe_net": 1.22}, {"net_pnl_usd": 1_900.0, "profit_factor": 1.27, "sharpe_net": 1.04}

def test_evaluate_s10b_go_gate_baseline_passes_and_each_of_11_checks_fails_individually() -> None:
    base_cand, base_p4, base_p0 = _passing_gate_fixtures()
    res_go = evaluate_s10b_go_gate(base_cand, base_p4, base_p0)
    assert res_go["verdict"] == "GO" and res_go["failed_checks"] == [] and len(res_go["checks"]) == 11
    mutations: List[Tuple[str, Any]] = [
        ("pf_ge_1_15", lambda c, p4, p0: c["OOS_REF"].update(profit_factor=1.149)),
        ("expectancy_and_pnl_gt_0", lambda c, p4, p0: c["OOS_REF"].update(expectancy_net_pct=0.0)),
        ("expectancy_and_pnl_gt_0", lambda c, p4, p0: c["OOS_REF"].update(net_pnl_usd=0.0)),
        ("sharpe_ge_0_50", lambda c, p4, p0: c["OOS_REF"].update(sharpe_net=0.499)),
        ("max_dd_le_20", lambda c, p4, p0: c["OOS_REF"].update(max_dd_pct=20.01)),
        ("n_ge_100", lambda c, p4, p0: c["OOS_REF"].update(trades_count=99)),
        ("wf_positive_ge_2of3", lambda c, p4, p0: (c["WF_2024"].update(profit_factor=0.95, net_pnl_usd=-50.0), c["WF_2025"].update(profit_factor=0.98, net_pnl_usd=-20.0))),
        ("wf_2026_no_collapse", lambda c, p4, p0: c["WF_2026"].update(profit_factor=0.89, net_pnl_usd=-40.0)),
        ("wf_2026_no_collapse", lambda c, p4, p0: c["WF_2026"].update(max_dd_pct=25.01)),
        ("pbo_lt_0_50", lambda c, p4, p0: (c.update(pbo_family=0.50), c["OOS_REF"].update(pbo_family=0.50))),
        ("pbo_lt_0_50", lambda c, p4, p0: (c.update(pbo_vs_d0=0.50), c["OOS_REF"].update(pbo_vs_d0=0.50))),
        ("dsr_ge_0_90", lambda c, p4, p0: (c.update(dsr=0.899), c["OOS_REF"].update(dsr=0.899))),
        ("skew_le_2_5x", lambda c, p4, p0: c["OOS_REF"].update(trade_skew=2.51)),
        ("skew_le_2_5x", lambda c, p4, p0: c["OOS_REF"].update(n_short=0, trade_skew=1.0)),
        ("skew_le_2_5x", lambda c, p4, p0: c["OOS_REF"].update(n_long=0, trade_skew=1.0)),
        ("portfolio_4strat_beats_p0_positive", lambda c, p4, p0: p4.update(net_pnl_usd=1_899.0)),
        ("portfolio_4strat_beats_p0_positive", lambda c, p4, p0: p4.update(sharpe_net=1.03)),
        ("portfolio_4strat_beats_p0_positive", lambda c, p4, p0: (p0.update(net_pnl_usd=100.0, sharpe_net=0.2), p4.update(profit_factor=1.0, net_pnl_usd=200.0, sharpe_net=0.5))),
    ]
    covered_keys = set()
    for expected_key, mutate_fn in mutations:
        c_copy, p4_copy, p0_copy = copy.deepcopy(base_cand), copy.deepcopy(base_p4), copy.deepcopy(base_p0)
        mutate_fn(c_copy, p4_copy, p0_copy)
        res = evaluate_s10b_go_gate(c_copy, p4_copy, p0_copy)
        assert res["verdict"] == "NO-GO" and res["failed_checks"] == [expected_key]
        covered_keys.add(expected_key)
    assert covered_keys == set(res_go["checks"].keys())

def _assert_no_nan_or_inf(obj: Any) -> None:
    if isinstance(obj, float): assert math.isfinite(obj), f"Non-finite float in report: {obj}"
    elif isinstance(obj, dict):
        for v in obj.values(): _assert_no_nan_or_inf(v)
    elif isinstance(obj, list):
        for item in obj: _assert_no_nan_or_inf(item)

def test_s10b_report_strict_json_schema_gates_and_causal_manifests() -> None:
    assert REPORT_PATH.is_file()
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"), parse_constant=lambda tok: (_ for _ in ()).throw(ValueError(f"Forbidden JSON token: {tok}")))
    _assert_no_nan_or_inf(report)
    meta = report["metadata"]
    assert meta["read_only_db"] is True and meta["live_models_unchanged_sha256"] is True
    assert meta["n_features"] == 33 and tuple(meta["features_33"]) == FCOLS_33 and meta["d0_reference_parity"]["within_tolerance"] is True
    assert meta["n_trials_total"] == 228 and len(meta["logged_trial_ids"]) == 6 and meta["logged_trial_ids"] == [f"TRIAL_0{i}" for i in range(223, 229)]

    fa = report["forensic_autopsy"]
    assert set(fa.keys()) >= {"trigger_source_breakdown", "regime_symbol_side_matrix", "committee_and_threshold_audit", "economic_anatomy"}
    cd_sens, d0_oos = fa["economic_anatomy"]["cooldown_sensitivity_oos"], report["candidates"]["D0_PROD"]["OOS_REF"]
    assert set(cd_sens.keys()) == {"1h", "4h", "12h", "24h"}
    for k in ("trades_count", "net_pnl_usd", "days", "trades_per_day"):
        assert cd_sens["1h"][k] == d0_oos[k]

    controls = report["controls"]
    assert set(controls.keys()) >= {"D0_PROD", "P0_3STRAT", "P0_3STRAT_OOS_REF"}
    assert set(controls["P0_3STRAT"].keys()) == {"OOS_REF", "OOS_5M_OVERLAP_60D", "PILOT_WINDOW"} and controls["P0_3STRAT"]["OOS_REF"] == controls["P0_3STRAT_OOS_REF"]
    expected_cands = {"D0_PROD", "D1_PRIMARY_ONLY", "D1_META_LABEL", "D2_TREND_REGIME_CLEAN", "D3_DECOUPLED_ML_COMMITTEE", "D4_HYBRID_WINNER"}
    assert set(report["candidates"].keys()) == expected_cands and set(report["consolidated_portfolio_comparison"].keys()) == {"P0_3STRAT", *expected_cands}
    for ck in expected_cands:
        assert "bootstrap_95ci" in report["candidates"][ck]["OOS_REF"] and "monte_carlo_dd" in report["candidates"][ck]["OOS_REF"]

    main_cands = ("D1_META_LABEL", "D2_TREND_REGIME_CLEAN", "D3_DECOUPLED_ML_COMMITTEE", "D4_HYBRID_WINNER")
    assert set(report["gates"].keys()) == set(main_cands)
    for ck in main_cands:
        g = report["gates"][ck]
        assert g["verdict"] == "NO-GO" and len(g["failed_checks"]) >= 1
        assert g == evaluate_s10b_go_gate(report["candidates"][ck], report["portfolio_4strat_oos_ref"][ck], controls["P0_3STRAT_OOS_REF"])

    for fam, by_cut in report["causal_manifests"].items():
        assert set(by_cut.keys()) == {"pre2024", "pre2025", "pre2025_1120", "pre2026"}
        for cut_val in by_cut.values():
            for m in (cut_val.values() if "lgbm" in cut_val else (cut_val,)):
                assert m["n_features"] == 33 and m["zero_lookahead_asserted"] is True and m["max_label_end_ts"] < m["cutoff_ts_ms"], f"{fam} manifest broken"

def test_s10b_scripts_ast_read_only_cli_defaults_and_line_limits() -> None:
    sql_write_tokens = ("INSERT ", "UPDATE ", "DELETE ", "DROP ", "ALTER ", "CREATE TABLE", "REPLACE INTO")
    for script_path in (AUTOPSY_SCRIPT, REDESIGN_SCRIPT):
        src = script_path.read_text(encoding="utf-8")
        assert len(src.splitlines()) <= 500, f"{script_path.name} exceeds 500 lines"
        tree = ast.parse(src, filename=str(script_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "connect":
                has_ro = any(isinstance(sub, ast.Constant) and isinstance(sub.value, str) and "mode=ro" in sub.value for arg in [*node.args, *(kw.value for kw in node.keywords)] for sub in ast.walk(arg))
                assert has_ro, f"Write-capable connect() call in {script_path.name}:{node.lineno}"
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert not any(tok in node.value.upper() for tok in sql_write_tokens), f"SQL mutation literal in {script_path.name}"
    redesign_tree, found_log_trials = ast.parse(REDESIGN_SCRIPT.read_text(encoding="utf-8")), False
    for node in ast.walk(redesign_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            if "--log-trials" in [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]:
                found_log_trials = True
                kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
                assert isinstance(kw_map.get("action"), ast.Constant) and kw_map["action"].value == "store_true"
                if "default" in kw_map:
                    assert isinstance(kw_map["default"], ast.Constant) and kw_map["default"].value is False
    assert found_log_trials

def test_protected_files_sha256_ro_db_state_and_trial_log_entries() -> None:
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    live_snap: Dict[str, str] = {".env": _sha256_file(ROOT / ".env")}
    for p in sorted(glob.glob(str(ROOT / "models" / "*.joblib"))):
        live_snap[f"models/{os.path.basename(p)}"] = _sha256_file(Path(p))
    assert live_snap == report["metadata"]["sha256_snapshot"]

    con = ro_connect(str(CACHE_DB_PATH))
    try:
        pilot_row = con.execute("SELECT value FROM simulation_settings WHERE key='pilot_start_utc'").fetchone()
        cb_row = con.execute("SELECT state, is_trading_allowed FROM circuit_breaker_state WHERE id=1").fetchone()
    finally:
        con.close()
    assert pilot_row is not None and pilot_row[0] == "2026-11-20 13:15:34"
    assert cb_row is not None and cb_row[0] == "TRIPPED" and int(cb_row[1]) == 0

    assert TRIAL_LOG_PATH.is_file()
    with TRIAL_LOG_PATH.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    id_key = "trial_id" if rows and "trial_id" in rows[0] else next(iter(rows[0].keys()))
    by_id: Dict[str, List[Dict[str, str]]] = {}
    for r in rows:
        by_id.setdefault(r[id_key], []).append(r)
    expected_trials = {"TRIAL_0223": "E_S10B_D0_PROD", "TRIAL_0224": "E_S10B_P0_3STRAT", "TRIAL_0225": "E_S10B_D1_META_LABEL", "TRIAL_0226": "E_S10B_D2_TREND_REGIME_CLEAN", "TRIAL_0227": "E_S10B_D3_DECOUPLED_ML_COMMITTEE", "TRIAL_0228": "E_S10B_D4_HYBRID_WINNER"}
    for tid, exp_name in expected_trials.items():
        assert tid in by_id and len(by_id[tid]) == 1 and {"S10B", exp_name} <= set(by_id[tid][0].values())
