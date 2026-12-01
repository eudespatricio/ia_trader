"""
data/book_imbalance.py — Distance-decayed volume-weighted orderbook imbalance and
multi-scale Bitget cascaded depth notional aggregation.

Why: Bitget's coarse merge-depth scales (`scale1`/`scale2`) snap wide-tick altcoins
onto coarse price grids, creating false one-sided zeros in `bid_n5`/`bid_n10` and
saturating legacy imbalance to +/-1.0. Cascading `scale0->scale1->scale2` with a
step-size guard (`step_bps <= w * 0.5`) and aggregating two-sided bands + L1 with
exponential distance decay eliminates false saturation while preserving true 1-sided flags.
"""
from __future__ import annotations

import math
from statistics import median
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

DEFAULT_BPS_BANDS: Tuple[float, ...] = (2.0, 5.0, 10.0, 25.0, 50.0, 100.0)
DEFAULT_DECAY_BPS: float = 20.0


def _finite_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _parse_levels(levels: Optional[Sequence[Sequence[Any]]], *, require_pos_qty: bool = False) -> List[Tuple[float, float]]:
    if not levels:
        return []
    parsed: List[Tuple[float, float]] = []
    for item in levels:
        if item is None or len(item) < 2:
            continue
        p, q = _finite_float(item[0]), _finite_float(item[1])
        if p is None or q is None or p <= 0.0:
            continue
        if (q <= 0.0) if require_pos_qty else (q < 0.0):
            continue
        parsed.append((p, q))
    return parsed


def estimate_level_step_bps(levels: Optional[Sequence[Sequence[Any]]], mid: float) -> Optional[float]:
    """Return median positive adjacent price increment in bps relative to `mid`."""
    mid_f = _finite_float(mid)
    if mid_f is None or mid_f <= 0.0:
        return None
    parsed = _parse_levels(levels, require_pos_qty=False)
    if len(parsed) < 2:
        return None
    diffs = [
        step for i in range(1, len(parsed))
        if (step := abs(parsed[i][0] - parsed[i - 1][0]) / mid_f * 1e4) > 0.0 and math.isfinite(step)
    ]
    return float(median(diffs)) if diffs else None


def compute_cascaded_depth_notionals(
    levels_by_scale: Sequence[Optional[Sequence[Sequence[Any]]]],
    mid: float,
    windows: Iterable[float],
) -> Dict[Any, Optional[float]]:
    """
    Cascade finest-to-coarsest orderbook scales (`scale0, scale1, scale2`).
    For each window `w` (bps), pick the finest scale covering `far_bps >= w` where
    `idx == 0` OR (`step_bps is not None and step_bps <= w * 0.5`), then sum `p * q` inside `w` bps.
    """
    win_list = list(windows)
    mid_f = _finite_float(mid)
    if mid_f is None or mid_f <= 0.0:
        return {w: None for w in win_list}

    prepared: List[Tuple[int, List[Tuple[float, float]], float, Optional[float]]] = []
    for idx, raw_levels in enumerate(levels_by_scale):
        parsed = _parse_levels(raw_levels, require_pos_qty=False)
        if not parsed:
            continue
        far_bps = max(abs(p - mid_f) / mid_f * 1e4 for p, _ in parsed)
        step_bps = None if idx == 0 else estimate_level_step_bps(parsed, mid_f)
        prepared.append((idx, parsed, far_bps, step_bps))

    out: Dict[Any, Optional[float]] = {}
    for w in win_list:
        wf = _finite_float(w)
        if wf is None or wf < 0.0:
            out[w] = None
            continue
        chosen: Optional[List[Tuple[float, float]]] = None
        for idx, parsed, far_bps, step_bps in prepared:
            if far_bps >= wf and (idx == 0 or (step_bps is not None and step_bps <= wf * 0.5)):
                chosen = parsed
                break
        out[w] = None if chosen is None else float(
            sum(p * q for p, q in chosen if abs(p - mid_f) / mid_f * 1e4 <= wf)
        )
    return out


def compute_bps_band_imbalance_from_levels(
    bids: Optional[Sequence[Sequence[Any]]],
    asks: Optional[Sequence[Sequence[Any]]],
    mid: float,
    *,
    max_bps: float = 50.0,
    decay_bps: float = DEFAULT_DECAY_BPS,
) -> Tuple[float, Dict[str, Any]]:
    """
    Distance-decayed volume-weighted orderbook imbalance directly from raw levels.
    Always includes L1 (`bids[0]`, `asks[0]`) even when spread exceeds `max_bps`.
    """
    mid_f, max_f, dec_f = _finite_float(mid), _finite_float(max_bps), _finite_float(decay_bps)
    if mid_f is None or mid_f <= 0.0 or dec_f is None or dec_f <= 0.0:
        return 0.0, {"saturated": True, "bid_weighted": 0.0, "ask_weighted": 0.0, "levels_used": 0}
    eff_max = max(0.0, max_f if max_f is not None else 50.0)

    def _accum(raw: Optional[Sequence[Sequence[Any]]]) -> Tuple[float, int]:
        w_sum, used = 0.0, 0
        for i, (p, q) in enumerate(_parse_levels(raw, require_pos_qty=True)):
            dist_bps = abs(p - mid_f) / mid_f * 1e4
            if i == 0 or dist_bps <= eff_max:
                w_sum += (p * q) * math.exp(-dist_bps / dec_f)
                used += 1
        return w_sum, used

    bid_w, bid_used = _accum(bids)
    ask_w, ask_used = _accum(asks)
    if bid_w > 0.0 and ask_w > 0.0:
        imb, saturated = max(-1.0, min(1.0, (bid_w - ask_w) / (bid_w + ask_w))), False
    elif bid_w > 0.0:
        imb, saturated = 1.0, True
    elif ask_w > 0.0:
        imb, saturated = -1.0, True
    else:
        imb, saturated = 0.0, True

    return float(imb), {
        "saturated": saturated,
        "bid_weighted": float(bid_w),
        "ask_weighted": float(ask_w),
        "levels_used": int(bid_used + ask_used),
    }


def _row_get(row: Any, key: str) -> Any:
    if isinstance(row, Mapping) or hasattr(row, "get"):
        return row.get(key)
    if hasattr(row, "keys"):
        return row[key] if key in row.keys() else None
    return getattr(row, key, None)


def _band_suffix(w: float) -> str:
    return str(int(round(w))) if abs(w - round(w)) < 1e-9 else str(w)


def compute_row_vol_weighted_imbalance(
    row: Any,
    *,
    bands_bps: Sequence[float] = DEFAULT_BPS_BANDS,
    decay_bps: float = DEFAULT_DECAY_BPS,
    l1_fallback: bool = True,
) -> Tuple[float, Dict[str, Any]]:
    """
    Schema-aware distance-decayed volume-weighted imbalance from a `book_features` row.
    Accumulates two-sided bands (`b > 0 and a > 0`) weighted by `exp(-w / decay_bps)`
    plus two-sided L1 `(bid_sz1*mid, ask_sz1*mid)` at `d = max(spread_bps / 2.0, 0.5)`
    when `l1_fallback=True`. Marks `saturated=True` only when no two-sided band or L1 exists.
    """
    dec_f = _finite_float(decay_bps)
    if row is None or dec_f is None or dec_f <= 0.0:
        return 0.0, {"saturated": True, "bands_used": 0, "used_l1": False, "bid_weighted": 0.0, "ask_weighted": 0.0}

    bid_w = ask_w = one_bid_w = one_ask_w = 0.0
    bands_used = 0
    used_l1 = False

    for raw_w in bands_bps:
        wf = _finite_float(raw_w)
        if wf is None or wf <= 0.0:
            continue
        suf = _band_suffix(wf)
        bv, av = _finite_float(_row_get(row, f"bid_n{suf}")), _finite_float(_row_get(row, f"ask_n{suf}"))
        b = bv if (bv is not None and bv > 0.0) else 0.0
        a = av if (av is not None and av > 0.0) else 0.0
        wt = math.exp(-wf / dec_f)
        if b > 0.0 and a > 0.0:
            bid_w += b * wt
            ask_w += a * wt
            bands_used += 1
        elif b > 0.0:
            one_bid_w += b * wt
        elif a > 0.0:
            one_ask_w += a * wt

    if l1_fallback:
        mid = _finite_float(_row_get(row, "mid"))
        b_sz, a_sz = _finite_float(_row_get(row, "bid_sz1")), _finite_float(_row_get(row, "ask_sz1"))
        spread = _finite_float(_row_get(row, "spread_bps"))
        if mid is not None and mid > 0.0:
            l1_b = (b_sz * mid) if (b_sz is not None and b_sz > 0.0) else 0.0
            l1_a = (a_sz * mid) if (a_sz is not None and a_sz > 0.0) else 0.0
            wt_l1 = math.exp(-max((spread / 2.0) if (spread is not None and spread > 0.0) else 0.5, 0.5) / dec_f)
            if l1_b > 0.0 and l1_a > 0.0:
                bid_w += l1_b * wt_l1
                ask_w += l1_a * wt_l1
                used_l1 = True
            elif l1_b > 0.0:
                one_bid_w += l1_b * wt_l1
            elif l1_a > 0.0:
                one_ask_w += l1_a * wt_l1

    if (bands_used > 0 or used_l1) and bid_w > 0.0 and ask_w > 0.0:
        imb, saturated = max(-1.0, min(1.0, (bid_w - ask_w) / (bid_w + ask_w))), False
    else:
        saturated = True
        if one_bid_w > 0.0 and one_ask_w <= 0.0:
            imb = 1.0
        elif one_ask_w > 0.0 and one_bid_w <= 0.0:
            imb = -1.0
        elif one_bid_w > 0.0 and one_ask_w > 0.0:
            imb = max(-1.0, min(1.0, (one_bid_w - one_ask_w) / (one_bid_w + one_ask_w)))
        else:
            imb = 0.0

    return float(imb), {
        "saturated": saturated,
        "bands_used": int(bands_used),
        "used_l1": bool(used_l1),
        "bid_weighted": float(bid_w),
        "ask_weighted": float(ask_w),
    }
