"""
agents/gp_timing_guard.py — Pre-committee timing, VWAP coherence, squeeze & 5m flow-turn guards for GOLDEN_POT.

Invariants:
- Zero lookahead (`ts <= now_ms`) and strictly read-only SQLite access via `MicrostructureReader`.
- Fail-closed on stale/future/non-finite 5m RSI, frozen 5m feed diverging >= 1.5% from live price,
  VWAP-direction incoherence, extreme negative funding (< -50 bps) on SHORT, bullish 15m BTC CVD on SHORT,
  and missing/stale or counter-directional 5m symbol order-flow (`tick_agg`).
"""
from __future__ import annotations

import json
import math
import threading
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from data.microstructure_reader import BOOK_MAX_AGE_S, MicrostructureReader

GP_5M_RSI_MAX_AGE_S: float = 300.0
GP_SHORT_MIN_FUNDING_RATE_BPS: float = -50.0
GP_SHORT_MAX_BTC_CVD_15M_USD: float = 5_000_000.0
GP_SHORT_MAX_BTC_BUY_RATIO_15M: float = 0.58
GP_FLOW_TURN_BUY_MIN_RATIO: float = 0.52
GP_FLOW_TURN_SELL_MAX_RATIO: float = 0.48
GP_BREAKOUT_MAX_VWAP_DIST_PCT: float = 10.0
GP_REST_CVD_TIMEOUT_S: float = 2.5
GP_REST_CVD_CACHE_TTL_MS: int = 10_000
GP_REST_CVD_ERR_COOLDOWN_MS: int = 15_000

_GP_BAR_MS: int = 300_000
_FROZEN_LIVE_DIV_MIN_PCT: float = 0.015
_BINANCE_FAPI_KLINES_URL: str = "https://fapi.binance.com/fapi/v1/klines"

_REST_CVD_CACHE: Dict[str, Tuple[int, List[Any], bool]] = {}
_REST_CVD_CACHE_LOCK = threading.Lock()


def clear_rest_cvd_cache() -> None:
    """Limpa o cache in-memory do fallback REST de klines 1m."""
    with _REST_CVD_CACHE_LOCK:
        _REST_CVD_CACHE.clear()


def _unavailable_cvd(reason: str, source: str = "binance_klines_1m_rest") -> Dict[str, Any]:
    return {
        "fresh": False,
        "cvd_usd": 0.0,
        "buy_notional": 0.0,
        "sell_notional": 0.0,
        "total_notional": 0.0,
        "buy_ratio": None,
        "n_minutes": 0,
        "latest_minute_ms": None,
        "age_s": None,
        "reason": reason,
        "source": source,
    }


def aggregate_klines_1m_cvd_window(
    klines: Sequence[Sequence[Any]],
    now_ms: int,
    window_ms: int = _GP_BAR_MS,
    max_stale_s: float = BOOK_MAX_AGE_S,
) -> Dict[str, Any]:
    """Agrega CVD causal `(now_ms - window_ms, now_ms]` a partir de klines 1m fechadas (sem lookahead)."""
    win_i = int(window_ms)
    if win_i <= 0:
        return _unavailable_cvd("invalid_args")

    now_i = int(now_ms)
    start_i = now_i - win_i
    max_closed_minute_ms = now_i - 60_000
    by_min: Dict[int, Tuple[float, float]] = {}

    for k in klines or ():
        if not isinstance(k, (list, tuple)) or len(k) < 11:
            continue
        open_f = _opt_finite(k[0])
        close_f = _opt_finite(k[6])
        quote_vol = _opt_finite(k[7])
        taker_buy = _opt_finite(k[10])
        if open_f is None or close_f is None or quote_vol is None or taker_buy is None:
            continue
        if quote_vol < 0.0 or taker_buy < 0.0:
            continue
        open_ts = int(open_f)
        close_ts = int(close_f)
        if close_ts >= now_i or open_ts <= start_i or open_ts > max_closed_minute_ms:
            continue
        by_min[open_ts] = (float(quote_vol), min(float(taker_buy), float(quote_vol)))

    if not by_min:
        return _unavailable_cvd("no_klines")

    total_notional = sum(v[0] for v in by_min.values())
    buy_notional = sum(v[1] for v in by_min.values())
    sell_notional = max(0.0, total_notional - buy_notional)
    cvd_usd = buy_notional - sell_notional
    latest_minute_ms = max(by_min)
    age_s = max(0.0, (now_i - (latest_minute_ms + 60_000)) / 1000.0)

    out = _unavailable_cvd("no_klines")
    out["n_minutes"] = len(by_min)
    out["buy_notional"] = float(buy_notional)
    out["sell_notional"] = float(sell_notional)
    out["total_notional"] = float(total_notional)
    out["cvd_usd"] = float(cvd_usd)
    out["buy_ratio"] = float(buy_notional / total_notional) if total_notional > 0.0 else None
    out["latest_minute_ms"] = latest_minute_ms
    out["age_s"] = float(age_s)

    if latest_minute_ms + 60_000 > now_i:
        out["reason"] = "future_kline"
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


def fetch_binance_1m_klines_cvd_pair(
    symbol: str,
    now_ms: int,
    *,
    window_ms: int = _GP_BAR_MS,
    max_stale_s: float = BOOK_MAX_AGE_S,
    prior_max_stale_s: float = 360.0,
    timeout_s: float = GP_REST_CVD_TIMEOUT_S,
    http_get_json: Optional[Callable[[str, float], Any]] = None,
    use_cache: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Busca klines 1m públicas Binance Futures em 1 requisição e retorna `(curr_5m, prior_5m)`."""
    sym = str(symbol or "").upper().strip()
    win_i = int(window_ms)
    if not sym or win_i <= 0:
        return (_unavailable_cvd("invalid_args"), _unavailable_cvd("invalid_args"))

    now_i = int(now_ms)
    cache_key = f"{sym}:{win_i}"
    if use_cache:
        with _REST_CVD_CACHE_LOCK:
            cached = _REST_CVD_CACHE.get(cache_key)
            if cached is not None:
                c_ts, c_klines, is_err = cached
                ttl = GP_REST_CVD_ERR_COOLDOWN_MS if is_err else GP_REST_CVD_CACHE_TTL_MS
                same_min = True if is_err else ((now_i // 60_000) == (c_ts // 60_000))
                if 0 <= (now_i - c_ts) < ttl and same_min:
                    if is_err:
                        return (_unavailable_cvd("rest_error"), _unavailable_cvd("rest_error"))
                    curr = aggregate_klines_1m_cvd_window(c_klines, now_i, window_ms=win_i, max_stale_s=max_stale_s)
                    prior = aggregate_klines_1m_cvd_window(
                        c_klines, now_i - win_i, window_ms=win_i, max_stale_s=prior_max_stale_s
                    )
                    return (curr, prior)

    url = f"{_BINANCE_FAPI_KLINES_URL}?" + urllib.parse.urlencode(
        {
            "symbol": sym,
            "interval": "1m",
            "startTime": now_i - 2 * win_i - 60_000,
            "endTime": now_i,
            "limit": 15,
        }
    )

    try:
        if http_get_json is not None:
            payload = http_get_json(url, float(timeout_s))
        else:
            req = urllib.request.Request(url, headers={"User-Agent": "ia-trader-gp-guard/1.0"})
            with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
                payload = json.loads(resp.read().decode())
        if not isinstance(payload, list):
            raise ValueError("invalid_klines_payload")
    except Exception:
        if use_cache:
            with _REST_CVD_CACHE_LOCK:
                if len(_REST_CVD_CACHE) >= 256 and cache_key not in _REST_CVD_CACHE:
                    _REST_CVD_CACHE.clear()
                _REST_CVD_CACHE[cache_key] = (now_i, [], True)
        return (_unavailable_cvd("rest_error"), _unavailable_cvd("rest_error"))

    klines = list(payload)
    if use_cache:
        with _REST_CVD_CACHE_LOCK:
            if len(_REST_CVD_CACHE) >= 256 and cache_key not in _REST_CVD_CACHE:
                _REST_CVD_CACHE.clear()
            _REST_CVD_CACHE[cache_key] = (now_i, klines, False)

    curr = aggregate_klines_1m_cvd_window(klines, now_i, window_ms=win_i, max_stale_s=max_stale_s)
    prior = aggregate_klines_1m_cvd_window(klines, now_i - win_i, window_ms=win_i, max_stale_s=prior_max_stale_s)
    return (curr, prior)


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
    allow_live_fallback: bool = False,
    rest_cvd_fetcher: Optional[Callable[[str, int], Tuple[Dict[str, Any], Dict[str, Any]]]] = None,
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
    if isinstance(sym_cvd_5m, dict):
        sym_cvd_5m = dict(sym_cvd_5m, source="tick_agg")
    if (not isinstance(sym_cvd_5m, dict) or not sym_cvd_5m.get("fresh")) and (
        allow_live_fallback or rest_cvd_fetcher is not None
    ):
        try:
            fb_curr, fb_prior = (
                rest_cvd_fetcher(sym, now_i)
                if rest_cvd_fetcher is not None
                else fetch_binance_1m_klines_cvd_pair(sym, now_i)
            )
            if isinstance(fb_curr, dict) and fb_curr.get("fresh"):
                sym_cvd_5m = dict(fb_curr)
                sym_cvd_5m.setdefault("source", "binance_klines_1m_rest")
                if (not isinstance(prior_cvd_5m, dict) or not prior_cvd_5m.get("fresh")) and (
                    isinstance(fb_prior, dict) and fb_prior.get("fresh")
                ):
                    prior_cvd_5m = dict(fb_prior)
            else:
                meta["rest_fallback_reason"] = (
                    fb_curr.get("reason") if isinstance(fb_curr, dict) else "invalid_fallback"
                )
        except Exception:
            meta["rest_fallback_reason"] = "fetcher_error"
    meta["sym_5m_flow_source"] = (
        sym_cvd_5m.get("source", "tick_agg") if isinstance(sym_cvd_5m, dict) else "none"
    )
    meta.update(sym_cvd_5m=sym_cvd_5m, prior_cvd_5m=prior_cvd_5m)
    ok_flow, why_flow = check_5m_flow_turn_confirmation(d, sym_cvd_5m, prior_cvd_5m=prior_cvd_5m)
    if not ok_flow:
        return (False, why_flow, meta)

    meta["flow_tag"] = why_flow
    return (True, "ok", meta)
