"""
regime_classifier.py - Classificador de Regime Macroeconômico de Mercado do IA Trader.
Fase 4 & Governança Macroeconômica.

Missão:
Classificar de forma 100% autônoma, matemática e sem lookahead bias o regime atual do mercado cripto:
1. BULL_TREND: Tendência de alta consolidada (Preço > SMA50 > SMA200, RSI > 50, MACD > 0).
   -> Favorece Swing Long e Breakouts de Momentum.
2. BEAR_TREND: Tendência de baixa consolidada (Preço < SMA50 < SMA200, RSI < 50, MACD < 0).
   -> Favorece Scalps na ponta vendedora e operações defensivas.
3. SIDEWAYS_RANGE: Consolidação e mercado lateral (Preço oscilando próximo à SMA50, Bollinger Width baixo).
   -> Regime ótimo para Scalper Cirúrgico (15m) e Reversões de Golden Pots.
4. HIGH_VOLATILITY_PANIC: Expansão anômala de volatilidade (ATR > 2x média de 30 períodos ou quedas bruscas).
   -> Alerta de Risco Máximo: Redução automática de lote e stops defensivos.
"""

from __future__ import annotations

import logging
import math
import os
import sqlite3
from db_conn import connect as _db_connect
import sys
import time
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional, List

import numpy as np
import pandas as pd

logger = logging.getLogger("ia_trader.regime_classifier")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] [regime] %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


@dataclass
class RegimeClassification:
    regime: str                     # "BULL_TREND", "BEAR_TREND", "SIDEWAYS_RANGE", "HIGH_VOLATILITY_PANIC"
    bias: str                       # "BULLISH", "BEARISH", "NEUTRAL", "RISK_OFF"
    confidence: float               # [0.0, 1.0]
    recommended_strategies: List[str]
    rationale: str
    metrics: Dict[str, float]
    timestamp: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_UNSET = object()
DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets", "market_cache.db"
)


def _opt_finite(v: Optional[float]) -> Optional[float]:
    if v is None or isinstance(v, bool):
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _extract_latest_ts_ms(df: Optional[pd.DataFrame]) -> Optional[int]:
    if df is None or df.empty or "timestamp" not in df.columns:
        return None
    try:
        raw = df["timestamp"].iloc[-1]
    except Exception:
        return None
    if raw is None or isinstance(raw, bool):
        return None
    if hasattr(raw, "timestamp"):
        try:
            fv = float(raw.timestamp()) * 1000.0
            return int(fv) if math.isfinite(fv) else None
        except Exception:
            return None
    fv = _opt_finite(raw)
    if fv is None:
        return None
    if 0.0 < fv < 1e11:
        fv *= 1000.0
    return int(fv)


def detect_fast_regime_transition(
    df_15m: Optional[pd.DataFrame],
    btc_cvd_60m_usd: Optional[float] = None,
    btc_cvd_60m_z: Optional[float] = None,
) -> Dict[str, Any]:
    """Causal 15m EMA9/EMA21 + Wilder ADX(14) + 60m BTC CVD detector for fast macro regime shifts."""
    cvd_usd = _opt_finite(btc_cvd_60m_usd)
    cvd_z = _opt_finite(btc_cvd_60m_z)
    base_out: Dict[str, Any] = {
        "triggered": False,
        "regime": None,
        "bias": None,
        "transition_state": "insufficient_data",
        "adx_14": 0.0,
        "ema_spread_pct": 0.0,
        "ema_slope_pct": 0.0,
        "ret_1h_pct": 0.0,
        "btc_cvd_60m_usd": cvd_usd,
        "btc_cvd_60m_z": cvd_z,
    }
    if df_15m is None or df_15m.empty or len(df_15m) < 25:
        return base_out
    if not {"high", "low", "close"}.issubset(df_15m.columns):
        return base_out

    high = df_15m["high"].astype(float).reset_index(drop=True)
    low = df_15m["low"].astype(float).reset_index(drop=True)
    close = df_15m["close"].astype(float).reset_index(drop=True)
    c_last = float(close.iloc[-1])
    if not math.isfinite(c_last) or c_last <= 0.0:
        return base_out

    ema_9 = close.ewm(span=9, adjust=False).mean()
    ema_21 = close.ewm(span=21, adjust=False).mean()
    e9_last = float(ema_9.iloc[-1])
    e21_last = float(ema_21.iloc[-1])
    e9_prev2 = float(ema_9.iloc[-3])
    c_prev4 = float(close.iloc[-5])

    ema_spread_pct = ((e9_last - e21_last) / e21_last) * 100.0 if e21_last > 0.0 else 0.0
    ema_slope_pct = ((e9_last - e9_prev2) / e9_prev2) * 100.0 if e9_prev2 > 0.0 else 0.0
    ret_1h_pct = ((c_last - c_prev4) / c_prev4) * 100.0 if c_prev4 > 0.0 else 0.0

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0), index=close.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0), index=close.index)
    prev_c = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1).fillna(0.0)
    atr_s = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    denom_atr = atr_s.replace(0.0, np.nan)
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / denom_atr
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / denom_atr
    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = (100.0 * (plus_di - minus_di).abs() / di_sum).fillna(0.0)
    adx_raw = float(dx.ewm(alpha=1.0 / 14.0, adjust=False).mean().iloc[-1])
    adx_14 = adx_raw if math.isfinite(adx_raw) else 0.0

    ema_spread_pct = ema_spread_pct if math.isfinite(ema_spread_pct) else 0.0
    ema_slope_pct = ema_slope_pct if math.isfinite(ema_slope_pct) else 0.0
    ret_1h_pct = ret_1h_pct if math.isfinite(ret_1h_pct) else 0.0

    bull_flow_ok = (
        (cvd_z is not None and cvd_z >= 1.5)
        or (cvd_z is None and cvd_usd is not None and cvd_usd >= 15_000_000.0)
        or (cvd_z is None and cvd_usd is None and adx_14 >= 25.0 and ret_1h_pct >= 0.80)
    )
    bear_flow_ok = (
        (cvd_z is not None and cvd_z <= -1.5)
        or (cvd_z is None and cvd_usd is not None and cvd_usd <= -15_000_000.0)
        or (cvd_z is None and cvd_usd is None and adx_14 >= 25.0 and ret_1h_pct <= -0.80)
    )

    out = dict(
        base_out,
        transition_state="NONE",
        adx_14=float(adx_14),
        ema_spread_pct=float(ema_spread_pct),
        ema_slope_pct=float(ema_slope_pct),
        ret_1h_pct=float(ret_1h_pct),
    )
    if c_last > e9_last > e21_last and ema_spread_pct >= 0.15 and ema_slope_pct > 0.0 and adx_14 >= 20.0 and bull_flow_ok:
        out.update(triggered=True, regime="BULL_TREND", bias="BULLISH", transition_state="FAST_BULL_BREAKOUT")
    elif c_last < e9_last < e21_last and ema_spread_pct <= -0.15 and ema_slope_pct < 0.0 and adx_14 >= 20.0 and bear_flow_ok:
        out.update(triggered=True, regime="BEAR_TREND", bias="BEARISH", transition_state="FAST_BEAR_BREAKDOWN")
    return out


def should_hold_fast_regime(
    active_fast_regime: Optional[str],
    entered_ts_ms: int,
    now_ts_ms: int,
    fast_result: Dict[str, Any],
    min_hold_ms: int = 900_000,
    exit_cvd_usd: float = 0.0,
) -> bool:
    """Asymmetric hysteresis guard preventing 1m flip-flops on rolling 60m BTC CVD boundary."""
    if active_fast_regime not in ("BULL_TREND", "BEAR_TREND"):
        return False
    if not isinstance(fast_result, dict) or fast_result.get("transition_state") == "insufficient_data":
        return False

    triggered = bool(fast_result.get("triggered"))
    trig_regime = fast_result.get("regime")
    if triggered:
        if trig_regime == active_fast_regime:
            return True
        if trig_regime in ("BULL_TREND", "BEAR_TREND") and trig_regime != active_fast_regime:
            return False

    ret_1h = _opt_finite(fast_result.get("ret_1h_pct"))
    ema_spread = _opt_finite(fast_result.get("ema_spread_pct"))
    cvd_usd = _opt_finite(fast_result.get("btc_cvd_60m_usd"))
    ret_1h_pct = ret_1h if ret_1h is not None else 0.0
    ema_spread_pct = ema_spread if ema_spread is not None else 0.0
    elapsed_ms = int(now_ts_ms) - int(entered_ts_ms)
    eff_min_hold = max(0, int(min_hold_ms))
    eff_exit_cvd = float(exit_cvd_usd)

    if active_fast_regime == "BULL_TREND":
        in_min_hold = (
            0 <= elapsed_ms < eff_min_hold
            and ret_1h_pct > -0.25
            and (cvd_usd is None or cvd_usd > -5_000_000.0)
        )
        momentum_intact = (
            ema_spread_pct > 0.0
            and ret_1h_pct > 0.0
            and (cvd_usd is None or cvd_usd >= eff_exit_cvd)
        )
        return bool(in_min_hold or momentum_intact)

    in_min_hold = (
        0 <= elapsed_ms < eff_min_hold
        and ret_1h_pct < 0.25
        and (cvd_usd is None or cvd_usd < 5_000_000.0)
    )
    momentum_intact = (
        ema_spread_pct < 0.0
        and ret_1h_pct < 0.0
        and (cvd_usd is None or cvd_usd <= -eff_exit_cvd)
    )
    return bool(in_min_hold or momentum_intact)


class MarketRegimeClassifier:
    """
    Classificador Quantitativo de Regimes de Mercado.
    Avalia a estrutura do BTC e ETH para ditar o contexto macro para todos os agentes.
    """

    detect_fast_regime_transition = staticmethod(detect_fast_regime_transition)
    should_hold_fast_regime = staticmethod(should_hold_fast_regime)

    def __init__(
        self,
        db_path: Any = _UNSET,
        min_persist_interval_s: float = 300.0,
        fast_regime_min_hold_ms: int = 900_000,
        fast_regime_exit_cvd_usd: float = 0.0,
    ):
        # None ou "" desativa explicitamente a persistência em banco (evita poluição em testes/enricher).
        if db_path is _UNSET:
            self.db_path: Optional[str] = DEFAULT_DB_PATH
        elif not db_path:
            self.db_path = None
        else:
            self.db_path = str(db_path)
        self.min_persist_interval_s = max(0.0, float(min_persist_interval_s))
        self.fast_regime_min_hold_ms: int = max(0, int(fast_regime_min_hold_ms))
        self.fast_regime_exit_cvd_usd: float = float(fast_regime_exit_cvd_usd)
        self._fast_regime_active: Optional[str] = None
        self._fast_regime_entered_ts_ms: int = 0
        self._last_persisted_regime: Optional[str] = None
        self._last_persisted_mono: float = 0.0
        self._last_persisted_wall: float = 0.0
        self._last_classification: Optional[RegimeClassification] = None
        self._last_classified_time: float = 0.0
        self._init_database_table()

    def _init_database_table(self) -> None:
        """Cria tabela SQLite para histórico de regimes."""
        if not self.db_path:
            return
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        try:
            with _db_connect(self.db_path, timeout=10.0) as con:
                con.execute("PRAGMA journal_mode=WAL")
                con.execute("""
                    CREATE TABLE IF NOT EXISTS market_regime (
                        timestamp INTEGER PRIMARY KEY,
                        regime TEXT NOT NULL,
                        bias TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        recommended_strategies TEXT NOT NULL,
                        rationale TEXT NOT NULL,
                        btc_price REAL,
                        sma_50 REAL,
                        sma_200 REAL,
                        atr_ratio REAL,
                        rsi_14 REAL
                    )
                """)
                con.commit()
        except Exception as e:
            logger.warning(f"Erro ao inicializar tabela market_regime: {e}")

    def classify_from_df(
        self,
        df: pd.DataFrame,
        symbol: str = "BTCUSDT",
        *,
        df_15m: Optional[pd.DataFrame] = None,
        btc_cvd_60m_usd: Optional[float] = None,
        btc_cvd_60m_z: Optional[float] = None,
        now_ts_ms: Optional[int] = None,
    ) -> RegimeClassification:
        """
        Classifica o regime a partir de um DataFrame de velas (mínimo 50 períodos, ideal 100+).
        """
        wall_now_ts = int(now_ts_ms) if now_ts_ms is not None else int(time.time() * 1000)
        if now_ts_ms is not None:
            fast_eval_ts_ms = int(now_ts_ms)
        else:
            candle_ts_ms = _extract_latest_ts_ms(df_15m)
            if candle_ts_ms is None:
                candle_ts_ms = _extract_latest_ts_ms(df)
            fast_eval_ts_ms = candle_ts_ms if candle_ts_ms is not None else wall_now_ts
        if df.empty or len(df) < 20:
            return RegimeClassification(
                regime="SIDEWAYS_RANGE",
                bias="NEUTRAL",
                confidence=0.50,
                recommended_strategies=["SCALP_REVERSION"],
                rationale="Dados insuficientes para classificação macro detalhada; assumindo consolidação neutra.",
                metrics={},
                timestamp=wall_now_ts,
            )

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)

        last_price = float(close.iloc[-1])
        sma20 = float(close.rolling(20, min_periods=5).mean().iloc[-1])
        sma50 = float(close.rolling(50, min_periods=10).mean().iloc[-1])
        
        # P0: Exigir histórico completo de 200 barras para SMA200 real
        has_real_sma200 = len(close) >= 200
        sma200 = float(close.rolling(200, min_periods=200).mean().iloc[-1]) if has_real_sma200 else None

        # RSI 14
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14, min_periods=5).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14, min_periods=5).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = float(100 - (100 / (1 + rs)).iloc[-1])
        if np.isnan(rsi):
            g_last, l_last = float(gain.iloc[-1]), float(loss.iloc[-1])
            # loss==0: só ganhos -> RSI=100 (antes virava 50 neutro); sem variação -> 50
            if l_last == 0.0 and g_last > 0.0:
                rsi = 100.0
            else:
                rsi = 50.0

        # ATR 14 e ATR ratio de volatilidade
        tr1 = high - low
        tr2 = (high - close.shift()).abs()
        tr3 = (low - close.shift()).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr14 = tr.rolling(14, min_periods=5).mean()
        atr_baseline = tr.rolling(50, min_periods=10).mean()

        curr_atr = float(atr14.iloc[-1]) if not atr14.empty else (last_price * 0.01)
        base_atr = float(atr_baseline.iloc[-1]) if not atr_baseline.empty and atr_baseline.iloc[-1] > 0 else curr_atr
        atr_ratio = curr_atr / base_atr if base_atr > 0 else 1.0

        # Retorno de 24 períodos
        ret_24p = float(((close.iloc[-1] - close.iloc[-min(24, len(close))]) / close.iloc[-min(24, len(close))]) * 100.0)

        metrics = {
            "last_price": last_price,
            "sma_20": sma20,
            "sma_50": sma50,
            "sma_200": sma200,
            "has_real_sma200": has_real_sma200,
            "rsi_14": rsi,
            "atr_14": curr_atr,
            "atr_ratio": atr_ratio,
            "return_24p_pct": ret_24p,
        }

        # 1. Regra de Pânico / Alta Volatilidade Anômala
        if atr_ratio >= 2.2 or ret_24p <= -12.0:
            self._fast_regime_active = None
            self._fast_regime_entered_ts_ms = 0
            regime = "HIGH_VOLATILITY_PANIC"
            bias = "RISK_OFF"
            confidence = min(0.95, 0.60 + (atr_ratio - 2.0) * 0.2)
            recs = ["RISK_VETO", "DEFENSIVE_SCALP"]
            rationale = f"Volatilidade extrema detectada (ATR ratio {atr_ratio:.2f}x). Pânico ou choque de liquidez no mercado."

        # 2. Tendência de Alta Consolidada (Bull Trend)
        elif (
            (last_price > sma50 and (sma20 > sma50 or (sma200 is not None and last_price > sma200)) and rsi >= 50.0 and ret_24p >= 1.5)
            or (has_real_sma200 and sma200 is not None and sma200 > 0 and last_price > sma50 > sma200 and ((last_price - sma200) / sma200) >= 0.015 and rsi >= 48.0 and ret_24p >= -1.0)
        ):
            self._fast_regime_active = None
            self._fast_regime_entered_ts_ms = 0
            regime = "BULL_TREND"
            bias = "BULLISH"
            confidence = 0.85 if (sma200 is not None and last_price > sma200 and sma50 > sma200) else 0.70
            recs = ["SWING_BREAKOUT", "MOMENTUM_TREND", "SCALP_LONG"]
            rationale = f"Estrutura altista dominante: Preço acima das médias (SMA50: ${sma50:,.2f}), RSI em {rsi:.1f} e retorno de {ret_24p:+.2f}%."

        # 3. Tendência de Baixa Consolidada (Bear Trend)
        elif (
            (last_price < sma50 and (sma20 < sma50 or (sma200 is not None and last_price < sma200)) and rsi <= 50.0 and ret_24p <= -1.5)
            or (has_real_sma200 and sma200 is not None and sma200 > 0 and last_price < sma50 < sma200 and ((last_price - sma200) / sma200) <= -0.015 and rsi <= 52.0 and ret_24p <= 1.0)
        ):
            self._fast_regime_active = None
            self._fast_regime_entered_ts_ms = 0
            regime = "BEAR_TREND"
            bias = "BEARISH"
            confidence = 0.85 if (sma200 is not None and last_price < sma200 and sma50 < sma200) else 0.70
            recs = ["SWING_SHORT", "SCALP_SHORT", "DEFENSIVE_REDUCE_SIZE"]
            rationale = f"Pressão vendedora macro: Preço abaixo da SMA50 (${sma50:,.2f}), RSI fraco ({rsi:.1f}) e retorno de {ret_24p:+.2f}%."

        # 4. Mercado Lateral / Consolidação (Sideways Range)
        else:
            regime = "SIDEWAYS_RANGE"
            bias = "NEUTRAL"
            confidence = 0.75
            recs = ["SCALP_REVERSION", "GOLDEN_POT_REVERSION"]
            rationale = f"Mercado oscilando em faixa lateral (RSI {rsi:.1f}, ret 24p {ret_24p:+.2f}%). Regime excelente para reversão à média e scalps cirúrgicos."
            if df_15m is None or len(df_15m) < 20:
                if self._fast_regime_active and (
                    self._fast_regime_entered_ts_ms <= 0
                    or (fast_eval_ts_ms - self._fast_regime_entered_ts_ms)
                    >= max(self.fast_regime_min_hold_ms, 1_800_000)
                ):
                    self._fast_regime_active = None
                    self._fast_regime_entered_ts_ms = 0
            else:
                fast = detect_fast_regime_transition(
                    df_15m,
                    btc_cvd_60m_usd=btc_cvd_60m_usd,
                    btc_cvd_60m_z=btc_cvd_60m_z,
                )
                if fast.get("triggered"):
                    if self._fast_regime_active != fast["regime"]:
                        self._fast_regime_entered_ts_ms = fast_eval_ts_ms
                    self._fast_regime_active = fast["regime"]
                    confidence = 0.72
                    if fast["regime"] == "BULL_TREND":
                        regime = "BULL_TREND"
                        bias = "BULLISH"
                        recs = ["SWING_BREAKOUT", "MOMENTUM_TREND", "SCALP_LONG"]
                    else:
                        regime = "BEAR_TREND"
                        bias = "BEARISH"
                        recs = ["SWING_SHORT", "SCALP_SHORT", "DEFENSIVE_REDUCE_SIZE"]
                    rationale = (
                        f"[FAST_15M_TRANSITION] Transição rápida 15m ({fast['transition_state']}): "
                        f"ADX15m {fast['adx_14']:.1f}, EMA9/21 {fast['ema_spread_pct']:+.2f}%, ret1h {fast['ret_1h_pct']:+.2f}%."
                    )
                    metrics["fast_transition"] = 1.0
                    metrics["fast_adx_15m"] = float(fast["adx_14"])
                    metrics["fast_ema_spread_15m_pct"] = float(fast["ema_spread_pct"])
                elif should_hold_fast_regime(
                    self._fast_regime_active,
                    self._fast_regime_entered_ts_ms,
                    fast_eval_ts_ms,
                    fast,
                    self.fast_regime_min_hold_ms,
                    self.fast_regime_exit_cvd_usd,
                ):
                    regime = str(self._fast_regime_active)
                    confidence = 0.70
                    if regime == "BULL_TREND":
                        bias = "BULLISH"
                        recs = ["SWING_BREAKOUT", "MOMENTUM_TREND", "SCALP_LONG"]
                    else:
                        bias = "BEARISH"
                        recs = ["SWING_SHORT", "SCALP_SHORT", "DEFENSIVE_REDUCE_SIZE"]
                    rationale = (
                        f"[FAST_15M_HYSTERESIS_HOLD] Mantendo transição rápida 15m ({regime}): "
                        f"ADX15m {fast['adx_14']:.1f}, EMA9/21 {fast['ema_spread_pct']:+.2f}%, ret1h {fast['ret_1h_pct']:+.2f}%."
                    )
                    metrics["fast_transition"] = 1.0
                    metrics["fast_hysteresis_hold"] = 1.0
                    metrics["fast_adx_15m"] = float(fast["adx_14"])
                    metrics["fast_ema_spread_15m_pct"] = float(fast["ema_spread_pct"])
                else:
                    self._fast_regime_active = None
                    self._fast_regime_entered_ts_ms = 0

        classification = RegimeClassification(
            regime=regime,
            bias=bias,
            confidence=round(confidence, 2),
            recommended_strategies=recs,
            rationale=rationale,
            metrics=metrics,
            timestamp=wall_now_ts,
        )

        self._last_classification = classification
        self._last_classified_time = time.time()
        self._save_regime(classification, symbol=symbol)

        return classification

    def _save_regime(self, reg: RegimeClassification, symbol: str = "BTCUSDT") -> None:
        """Salva snapshot canônico do regime (apenas BTCUSDT) no SQLite com throttle temporal."""
        if not self.db_path or str(symbol or "").upper() != "BTCUSDT":
            return
        now_mono = time.monotonic()
        now_wall = time.time()
        if self._last_persisted_regime is not None and reg.regime == self._last_persisted_regime:
            elapsed = max(now_mono - self._last_persisted_mono, abs(now_wall - self._last_persisted_wall))
            if elapsed < self.min_persist_interval_s:
                return
        try:
            with _db_connect(self.db_path, timeout=5.0) as con:
                con.execute("""
                    INSERT OR REPLACE INTO market_regime (
                        timestamp, regime, bias, confidence, recommended_strategies,
                        rationale, btc_price, sma_50, sma_200, atr_ratio, rsi_14
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    reg.timestamp,
                    reg.regime,
                    reg.bias,
                    reg.confidence,
                    ",".join(reg.recommended_strategies),
                    reg.rationale,
                    reg.metrics.get("last_price", 0.0),
                    reg.metrics.get("sma_50", 0.0),
                    reg.metrics.get("sma_200", 0.0),
                    reg.metrics.get("atr_ratio", 1.0),
                    reg.metrics.get("rsi_14", 50.0),
                ))
                con.commit()
            self._last_persisted_regime = reg.regime
            self._last_persisted_mono = now_mono
            self._last_persisted_wall = now_wall
        except Exception as e:
            logger.debug(f"Aviso ao persistir market_regime: {e}")
