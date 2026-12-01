"""
agents/gp_timing_guard.py — Pre-committee timing, VWAP coherence, squeeze & 5m flow-turn guards for GOLDEN_POT.

Invariants:
- Zero lookahead (`ts <= now_ms`) and strictly read-only SQLite access via `MicrostructureReader`.
- Fail-closed on stale/future/non-finite 5m RSI, frozen 5m feed diverging >= 1.5% from live price,
  VWAP-direction incoherence, extreme negative funding (< -50 bps) on SHORT, bullish 15m BTC CVD on SHORT,
  and missing/stale or counter-directional 5m symbol order-flow (`tick_agg`).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from data.microstructure_reader import MicrostructureReader

GP_5M_RSI_MAX_AGE_S: float = 300.0
GP_SHORT_MIN_FUNDING_RATE_BPS: float = -50.0
GP_SHORT_MAX_BTC_CVD_15M_USD: float = 5_000_000.0
GP_SHORT_MAX_BTC_BUY_RATIO_15M: float = 0.58
GP_FLOW_TURN_BUY_MIN_RATIO: float = 0.52
GP_FLOW_TURN_SELL_MAX_RATIO: float = 0.48
GP_BREAKOUT_MAX_VWAP_DIST_PCT: float = 10.0

_GP_BAR_MS: int = 300_000
_FROZEN_LIVE_DIV_MIN_PCT: float = 0.015


def _opt_finite(v: Any) -> Optional[float]:
    if v is None or isinstance(v, bool):
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _norm_dir(direction: str) -> str:
    d = str(direction or "").strip().upper()
    return "BUY" if d == "LONG" else ("SELL" if d == "SHORT" else d)


def _pot_get(pot: Any, key: str) -> Any:
    if isinstance(pot, dict):
        return pot.get(key)
    return getattr(pot, key, None) if pot is not None else None


def _pot_has(pot: Any, key: str) -> bool:
    return (key in pot) if isinstance(pot, dict) else (pot is not None and hasattr(pot, key))


def check_5m_rsi_freshness(
    df_5m: Optional[pd.DataFrame],
    now_ms: int,
    live_price: Optional[float] = None,
    max_age_s: float = GP_5M_RSI_MAX_AGE_S,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Validates closed 5m candle freshness, finite RSI-14, and detects frozen 5m feeds vs live price."""
    meta: Dict[str, Any] = {"age_s": None, "last_ts": None, "rsi_14": None, "last_close": None}
    if df_5m is None or df_5m.empty or not {"timestamp", "close", "rsi_14"}.issubset(df_5m.columns):
        return (False, "missing_5m_rsi_columns", meta)

    ts_val = _opt_finite(df_5m["timestamp"].iloc[-1])
    close_val = _opt_finite(df_5m["close"].iloc[-1])
    rsi_val = _opt_finite(df_5m["rsi_14"].iloc[-1])
    if ts_val is None or close_val is None or close_val <= 0.0 or rsi_val is None:
        return (False, "non_finite_5m_rsi_or_close", meta)

    last_ts = int(ts_val)
    age_s = (int(now_ms) - (last_ts + _GP_BAR_MS)) / 1000.0
    meta.update(age_s=float(age_s), last_ts=last_ts, rsi_14=float(rsi_val), last_close=float(close_val))

    if last_ts > int(now_ms) or age_s < 0.0:
        return (False, f"future_or_unclosed_5m_bar(age_s={age_s:.1f})", meta)
    if age_s > float(max_age_s):
        return (False, f"stale_5m_rsi(age_s={age_s:.1f}>{float(max_age_s):.1f})", meta)

    live_px = _opt_finite(live_price)
    if len(df_5m) >= 3 and live_px is not None and live_px > 0.0:
        tail_rsi = [_opt_finite(v) for v in df_5m["rsi_14"].iloc[-3:]]
        tail_close = [_opt_finite(v) for v in df_5m["close"].iloc[-3:]]
        frozen_rsi = all(v is not None for v in tail_rsi) and len({round(float(v), 4) for v in tail_rsi if v is not None}) == 1
        frozen_close = all(v is not None for v in tail_close) and len({round(float(v), 8) for v in tail_close if v is not None}) == 1
        live_div = abs(live_px - close_val) / close_val
        meta["live_div_pct"] = float(live_div * 100.0)
        if (frozen_rsi or frozen_close) and live_div >= _FROZEN_LIVE_DIV_MIN_PCT:
            return (False, f"frozen_5m_feed_live_div({live_div:.2%})", meta)

    return (True, "ok", meta)


def check_vwap_direction_coherence(
    direction: str,
    setup_type: Optional[str],
    dist_vwap_pct: Optional[float],
    max_breakout_vwap_pct: float = GP_BREAKOUT_MAX_VWAP_DIST_PCT,
) -> Tuple[bool, str]:
    """Enforces VWAP sign coherence and +/-10% overextension cap on SWING_BREAKOUT."""
    d = _norm_dir(direction)
    dist = _opt_finite(dist_vwap_pct)
    if d not in ("BUY", "SELL") or dist is None:
        return (False, "invalid_direction_or_vwap")

    setup = str(setup_type or "SWING_BREAKOUT").strip().upper()
    cap = float(max_breakout_vwap_pct)
    if setup == "SCALP_REVERSION":
        ok = (dist < 0.0) if d == "BUY" else (dist > 0.0)
        return (True, "ok") if ok else (False, f"vwap_reversion_incoherent({d},vwap={dist:+.2f}%)")

    ok = (0.0 <= dist <= cap) if d == "BUY" else (-cap <= dist <= 0.0)
    return (True, "ok") if ok else (False, f"vwap_breakout_incoherent({d},vwap={dist:+.2f}%,cap={cap:.1f}%)")


def check_short_funding_squeeze_guard(
    direction: str,
    funding_rate_bps: Optional[float],
    min_short_funding_bps: float = GP_SHORT_MIN_FUNDING_RATE_BPS,
) -> Tuple[bool, str]:
    """Blocks SHORT GP entries when perpetual funding is deeply negative (< -50 bps squeeze zone)."""
    if _norm_dir(direction) != "SELL":
        return (True, "not_short")
    fr = _opt_finite(funding_rate_bps)
    if fr is None:
        return (True, "funding_unavailable")
    if fr < float(min_short_funding_bps):
        return (False, f"short_funding_squeeze({fr:.1f}bps<{float(min_short_funding_bps):.1f}bps)")
    return (True, "ok")


def check_btc_cvd_15m_short_guard(
    direction: str,
    btc_cvd_15m: Optional[Dict[str, Any]],
    max_btc_cvd_usd: float = GP_SHORT_MAX_BTC_CVD_15M_USD,
    max_btc_buy_ratio: float = GP_SHORT_MAX_BTC_BUY_RATIO_15M,
) -> Tuple[bool, str]:
    """Blocks altcoin SHORT GP entries when BTC 15m aggressive taker flow is strongly bullish."""
    if _norm_dir(direction) != "SELL":
        return (True, "not_short")
    if not isinstance(btc_cvd_15m, dict) or not btc_cvd_15m.get("fresh"):
        return (True, "btc_cvd_15m_unavailable")
    cvd = _opt_finite(btc_cvd_15m.get("cvd_usd")) or 0.0
    br = _opt_finite(btc_cvd_15m.get("buy_ratio"))
    if cvd > float(max_btc_cvd_usd):
        return (False, f"btc_cvd_15m_bullish(${cvd/1e6:+.2f}M>${float(max_btc_cvd_usd)/1e6:.2f}M)")
    if br is not None and br > float(max_btc_buy_ratio):
        return (False, f"btc_buy_ratio_15m_bullish({br:.2f}>{float(max_btc_buy_ratio):.2f})")
    return (True, "ok")


def check_5m_flow_turn_confirmation(
    direction: str,
    sym_cvd_5m: Optional[Dict[str, Any]],
    prior_cvd_5m: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, str]:
    """Fails closed when 5m symbol tape is unavailable/stale or order flow opposes entry direction."""
    d = _norm_dir(direction)
    if d not in ("BUY", "SELL"):
        return (False, "invalid_direction")
    if not isinstance(sym_cvd_5m, dict) or not sym_cvd_5m.get("fresh"):
        return (False, "sym_5m_flow_unavailable")

    cvd = _opt_finite(sym_cvd_5m.get("cvd_usd"))
    br = _opt_finite(sym_cvd_5m.get("buy_ratio"))
    if cvd is None or br is None:
        return (False, "sym_5m_flow_invalid")

    prior_cvd = (
        _opt_finite(prior_cvd_5m.get("cvd_usd"))
        if isinstance(prior_cvd_5m, dict) and prior_cvd_5m.get("fresh")
        else None
    )
    if d == "BUY":
        if cvd > 0.0 and br >= GP_FLOW_TURN_BUY_MIN_RATIO:
            return (True, "buy_flow_turn_confirmed" if (prior_cvd is not None and prior_cvd <= 0.0) else "buy_flow_confirmed")
        return (False, f"buy_flow_unconfirmed(cvd={cvd:+.0f},br={br:.2f})")

    if cvd < 0.0 and br <= GP_FLOW_TURN_SELL_MAX_RATIO:
        return (True, "sell_flow_turn_confirmed" if (prior_cvd is not None and prior_cvd >= 0.0) else "sell_flow_confirmed")
    return (False, f"sell_flow_unconfirmed(cvd={cvd:+.0f},br={br:.2f})")


def evaluate_gp_timing_guards(
    symbol: str,
    direction: str,
    df_5m: Optional[pd.DataFrame],
    now_ms: int,
    *,
    pot: Optional[Dict[str, Any]] = None,
    micro_db_path: Optional[str] = None,
    reader: Optional[MicrostructureReader] = None,
    live_price: Optional[float] = None,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Runs all 5 GP timing/hygiene guards causally at `now_ms`."""
    sym = str(symbol or "").strip().upper()
    d = _norm_dir(direction)
    now_i = int(now_ms)
    rdr = reader or MicrostructureReader(micro_db_path)

    eff_live_px = _opt_finite(live_price)
    if eff_live_px is None or eff_live_px <= 0.0:
        book = rdr.get_fresh_book(sym, now_i)
        eff_live_px = _opt_finite(book.get("mid")) if isinstance(book, dict) else None

    ok_rsi, why_rsi, meta = check_5m_rsi_freshness(df_5m, now_i, live_price=eff_live_px)
    if not ok_rsi:
        return (False, why_rsi, meta)

    dist_vwap = _opt_finite(_pot_get(pot, "dist_vwap_pct"))
    if dist_vwap is None and df_5m is not None and "dist_vwap_pct" in df_5m.columns:
        dist_vwap = _opt_finite(df_5m["dist_vwap_pct"].iloc[-1])
    if dist_vwap is not None or _pot_has(pot, "dist_vwap_pct"):
        ok_vwap, why_vwap = check_vwap_direction_coherence(d, _pot_get(pot, "setup_type"), dist_vwap)
        meta["dist_vwap_pct"] = dist_vwap
        if not ok_vwap:
            return (False, why_vwap, meta)

    derivs = rdr.get_fresh_derivs_and_basis(sym, now_i)
    fr_raw = _opt_finite(derivs.get("funding_rate")) if derivs.get("fresh") else None
    fr_bps = (fr_raw * 10_000.0) if fr_raw is not None else None
    meta["funding_rate_bps"] = fr_bps
    ok_fr, why_fr = check_short_funding_squeeze_guard(d, fr_bps)
    if not ok_fr:
        return (False, why_fr, meta)

    if d == "SELL":
        btc_cvd_15m = rdr.get_cvd_window("BTCUSDT", now_i, window_ms=900_000)
        meta["btc_cvd_15m"] = btc_cvd_15m
        ok_btc, why_btc = check_btc_cvd_15m_short_guard(d, btc_cvd_15m)
        if not ok_btc:
            return (False, why_btc, meta)

    sym_cvd_5m = rdr.get_cvd_window(sym, now_i, window_ms=_GP_BAR_MS)
    prior_cvd_5m = rdr.get_cvd_window(sym, now_i - _GP_BAR_MS, window_ms=_GP_BAR_MS, max_stale_s=360.0)
    meta.update(sym_cvd_5m=sym_cvd_5m, prior_cvd_5m=prior_cvd_5m)
    ok_flow, why_flow = check_5m_flow_turn_confirmation(d, sym_cvd_5m, prior_cvd_5m=prior_cvd_5m)
    if not ok_flow:
        return (False, why_flow, meta)

    meta["flow_tag"] = why_flow
    return (True, "ok", meta)
