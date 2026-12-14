"""
scripts/run_paper_simulation.py - Daemon Autônomo de Simulação em Tempo Real (Paper Trading).
Executa o ciclo contínuo de trading simulado com microestrutura institucional:
1. Carry Arbitrage em STANDBY (conforme diretriz estratégica).
2. Foco Total em:
   - Scalper Cirúrgico Intradiário (15m): candidato VWAP/RSI/volume + APROVAÇÃO OBRIGATÓRIA do comitê,
     execução Maker (0.02%) e cota diária rigorosa (máximo 5 scalps/dia).
   - SCALP, GOLDEN POT (momentum + volatilidade extraordinária) e DAY TRADE 1h passam pelo comitê e
     compartilham a Smart Trade Exit Ladder (TP1/TP2/TP3 + BE + trailing; ADDENDUM E7).
   - Swing Trade de Momentum (1h/4h): rompimentos com surto de volume e tendência macro.
   - Radar Golden Pots integrado para descoberta dinâmica dos melhores pares do mercado.
3. Persistência contínua em SQLite (market_cache.db) refletida no Dashboard Web em tempo real.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import warnings
from logging.handlers import RotatingFileHandler

_pw = os.environ.get("PYTHONWARNINGS", "")
if "sklearn.utils.parallel" not in _pw:
    os.environ["PYTHONWARNINGS"] = (
        f"{_pw},ignore::UserWarning:sklearn.utils.parallel"
        if _pw
        else "ignore::UserWarning:sklearn.utils.parallel"
    )
warnings.filterwarnings("ignore", message=r".*sklearn\.utils\.parallel.*", category=UserWarning)
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(BASE_DIR, ".env"), override=False)
except ImportError:
    pass

import joblib
import numpy as np
import pandas as pd

from db_conn import connect as _db_connect
from counterfactual_ledger import COUNTERFACTUAL_SCORE_INTERVAL_S
from data.data_loader import DataLoader
from data.feature_engineering import FeatureEngineer
from data.live_context_enricher import LiveContextEnricher
from data.microstructure_reader import BOOK_MAX_AGE_S, MicrostructureReader
from data.ml_features_v2 import enrich_v2_features_live, is_v2_feature_bundle
from data.ml_features_v3 import enrich_v3_features_live, is_v3_feature_bundle
from data.swing_4h_meta_sizer import Swing4HMetaSizer
from data.swing_4h_strategy import (
    SWING_4H_BAR_MS,
    SWING_4H_COOLDOWN_BARS,
    SWING_4H_SL_ATR_MULT,
    compute_swing_4h_indicators,
    evaluate_swing_4h_entry,
    resample_1h_to_closed_4h,
    should_exit_swing_4h_channel,
)
from agents.active_position_manager import FLOW_INVERSION_REASON, FlowEarlyCutConfig, FlowThesisInversionManager
from agents.base_agent import AgentSignal
from agents.golden_pot_agent import GoldenPotAgent, GP_QUOTE_SUFFIXES, NON_CRYPTO_BASE_EXCLUSIONS
from agents.gp_timing_guard import evaluate_gp_timing_guards
from agents.regime_classifier import MarketRegimeClassifier
import agents.tape_reading_agent as _tra
from agents.tape_reading_agent import MICROSTRUCTURE_DB, TapeReadingAgent
from agents.technical_agent import TechnicalAgent, _DefaultMLEnsemble, _disable_estimator_parallelism
from signal_generator import TradeSignal
from chatgpt_assistant import ChatGPTAssistant, DEFAULT_GEMINI_MODEL
from antigravity_cli_arbiter import (
    DEFAULT_ANTIGRAVITY_FALLBACK_MODELS,
    DEFAULT_ANTIGRAVITY_MODEL,
    resolve_agy_binary,
)
from smart_trade import (PaperTradingEngine, NON_CLOSING_TRADE_ACTIONS, STRATEGY_PROFILES,
                         FUNDING_INTERVAL_MS, DIRECTIONAL_BAR_MS, INTRADAY_BAR_MS,
                         SCALP_BAR_MS, GOLDEN_POT_BAR_MS)
from leverage_policy import decide_leverage, MAX_LEVERAGE
try:
    from scripts.binance_ws_collector import BinanceFuturesWSCollector
except ImportError:
    from binance_ws_collector import BinanceFuturesWSCollector

logger = logging.getLogger("ia_trader.paper_simulation")
if not logger.handlers:
    formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] [paper_daemon] %(message)s")
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    log_file = os.getenv("PAPER_DAEMON_LOG_FILE")
    if log_file:
        file_handler = RotatingFileHandler(
            log_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    logger.setLevel(logging.INFO)


SWING_BAR_MS = DIRECTIONAL_BAR_MS     # vela de decisão do day trade/swing (1h)
POLL_BAR_MS = SCALP_BAR_MS            # vela do poll de posições (3m): só barras FECHADAS alimentam SL/TP/trailing
FUNDING_REFRESH_LIMIT = 10            # nº de registros de funding pedidos quando a liquidação ainda não está no cache
SWING_CANDLE_LIMIT = 400          # velas 1h buscadas (sma_200 + folga após dropna)
SWING_MIN_WARMUP_CANDLES = 250    # mínimo bruto para sma_200 válida em ao menos 50 linhas
BTC_1D_SYNC_INTERVAL_MS = 3_600_000
BTC_1D_CANDLE_LIMIT = 400
DEFAULT_ARBITER_SHADOW_TIMEOUT_S: float = 30.0


def _parse_positive_timeout(raw: Optional[str]) -> Optional[float]:
    """Parseia timeout positivo e finito de variável de ambiente, logando warning se inválido."""
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        val = float(stripped)
    except ValueError:
        logger.warning("Timeout de arbiter inválido (%r); ignorando override.", raw)
        return None
    if not math.isfinite(val) or val <= 0.0:
        logger.warning("Timeout de arbiter não-positivo/não-finito (%r); ignorando override.", raw)
        return None
    return val

# --- GOLDEN_POT v3 (5m Momentum Radar de Altcoins) -------------------------------------------
GP_TIMEFRAME = "5m"
GP_BAR_MS = GOLDEN_POT_BAR_MS        # duração da vela 5m (chave de "1 entrada por vela" e cooldown)
GP_CANDLE_LIMIT = 400               # velas 5m buscadas (binance -> fallback bitget)
GP_MIN_WARMUP_CANDLES = 200         # mínimo bruto; além disso exige sma_200 válida (exclui listagens novas)
GP_MAX_CANDIDATES = 6               # candidatos do scanner avaliados por ciclo (swings + scalps)
GP_COOLDOWN_BARS = 12               # sem reentrada no símbolo por N barras 5m (1h) após qualquer fechamento
GP_MAX_ENTRIES_PER_BAR = 1          # no máximo 1 nova entrada GP por vela 5m (qualquer símbolo)
GP_MIN_COMMITTEE_CONFIDENCE = STRATEGY_PROFILES["GOLDEN_POT"].min_committee_confidence   # 0.70 (perfil)
# Alvos/stop/trailing por estratégia: ÚNICA fonte = smart_trade.STRATEGY_PROFILES (ladder comum, ADDENDUM E7).
GP_TP1_ATR_MULT = STRATEGY_PROFILES["GOLDEN_POT"].tp1_atr_mult
GP_TP2_ATR_MULT = STRATEGY_PROFILES["GOLDEN_POT"].tp2_atr_mult
GP_TP3_ATR_MULT = STRATEGY_PROFILES["GOLDEN_POT"].tp3_atr_mult
GP_SL_ATR_MULT = STRATEGY_PROFILES["GOLDEN_POT"].sl_atr_mult
GP_TRAIL_ATR_MULT = STRATEGY_PROFILES["GOLDEN_POT"].trail_atr_mult
# --- GATILHO GP v3: MOMENTUM com VOLATILIDADE EXTRAORDINÁRIA (5m Real-Time) ---
GP_ATR_MEDIAN_BARS = 48             # janela (4h de 5m) da mediana de ATR, EXCLUINDO a barra atual
GP_VOL_EXPANSION_MIN = 1.3          # ATR atual / mediana(ATR janela) >= limiar (calibrado)
GP_RANGE_ATR_MIN = 1.1              # (high-low) da vela de sinal >= k x ATR
GP_VOLUME_Z_MIN = 1.0               # volume_zscore_20 da vela de sinal >= limiar
GP_CLOSE_EXTREME_MIN = 0.70         # fechamento no topo (BUY) / fundo (SELL) da vela: posição >= 0.70 / <= 0.30
GP_BREAKOUT_BARS = 12               # fecha acima da máxima / abaixo da mínima das N barras ANTERIORES (1h)
# --- PROTEÇÕES FORENSES GP (Audit Forense & ADDENDUM E9) ---
GP_STALE_BAR_MAX_AGE_MS = 120_000       # descarta sinal se vela fechou há > 120s (ajustado para ciclo de scan)
GP_CLOCK_SYNC_DELAY_MS = 5_000          # buffer pós-close 5m para garantir vela fechada persistida antes do scan sync
GP_CLIMAX_MAX_ATR_MOVE = 2.0            # bloqueia se variação em 3-4 barras > 2.0x ATR (exaustão de clímax)
GP_CLIMAX_RSI_OVERSOLD = 25.0           # bloqueia SELL se RSI < 25.0
GP_CLIMAX_RSI_OVERBOUGHT = 75.0         # bloqueia BUY se RSI > 75.0
GP_MAX_LEVERAGE = 2.0                   # teto de alavancagem 2x para altcoins voláteis 5m
GP_ADAPTIVE_SL_MARGIN = 1.15            # multiplicador sobre a maior amplitude das últimas 3 velas
# --- SCALP via comitê (15m Squeeze + ML15m): M3_SUBSET validado OOS (exclui AAVE/XRP no standalone) ---
SCALP_SYMBOLS: Tuple[str, ...] = ("ETHUSDT", "SOLUSDT", "BTCUSDT", "LINKUSDT", "NEARUSDT", "DOGEUSDT")
SCALP_TIMEFRAME = "15m"
SCALP_BAR_MS = SCALP_BAR_MS         # duração da vela 15m
SCALP_STALE_BAR_MAX_AGE_MS = 180_000 # descarta sinal se vela 15m fechou há > 3min (proporcional ao timeframe)
SCALP_MIN_COMMITTEE_CONFIDENCE = STRATEGY_PROFILES["SCALP"].min_committee_confidence     # 0.70 (perfil)
SCALP_COOLDOWN_BARS = 4             # sem reentrada do símbolo por N barras 15m (60m) após qualquer fechamento
SCALP_STREAK_STOP_COOLDOWN_BARS = 8 # cooldown estendido (120m) após 2 STOP_LOSS consecutivos no símbolo
SCALP_MIN_ATR_PCT = 0.0025          # piso de ATR (25 bps) no modo S1 para evitar SL < taxas round-trip
SCALP_MAX_LEVERAGE = 3.0            # teto de alavancagem 3x no modo S1 (elimina faixa 4x de PF negativo)
SCALP_MAX_ENTRIES_PER_BAR = 1       # no máximo 1 nova entrada SCALP por vela 15m (qualquer símbolo)
SCALP_BREAKOUT_BARS = 20            # rompimento de 20 barras 15m (5h)
SCALP_VOLUME_Z_MIN = 0.8            # volume_zscore_20 no 15m >= 0.8
SCALP_RANGE_ATR_MIN = 1.0           # range >= 1.0 ATR
SCALP_CLOSE_EXTREME_MIN = 0.70      # fechamento no terço extremo
SCALP_CANDLE_LIMIT = 400
SCALP_MIN_WARMUP_CANDLES = 200
# --- DAY TRADE / DIRECTIONAL 1h ---
SWING_MIN_COMMITTEE_CONFIDENCE = STRATEGY_PROFILES["DIRECTIONAL"].min_committee_confidence   # 0.70 (perfil)
DIRECTIONAL_MIN_DIST_SR_PCT = 0.50    # Patch S7 (v1.0.20): bloqueia SELL colado em suporte / BUY colado em resistência (<0.50%, OOS PF 0.80->0.85, MaxDD -16pp)
DIRECTIONAL_SR_BREAKOUT_CLEAR_PCT: float = 0.15  # Wave T3a: libera S/R após rompimento real (> +0.15% no preço live)
SWING_STREAK_STOP_COOLDOWN_BARS = 2   # cooldown estendido (2h) após 2 STOP_LOSS consecutivos no símbolo
SWING_MAX_LEVERAGE = 3.0              # teto de alavancagem 3x no modo S1 para day trade
# --- SWING_4H (4h Trend-Following Donchian40 / ExitCh10) ---
SWING_4H_CANDLE_LIMIT = 1000
SWING_4H_MIN_CLOSED_4H = 205
SWING_4H_STALE_BAR_MAX_AGE_MS = 900_000
SWING_4H_MAX_LEVERAGE = 2.0
TRAINING_MAJORS_REFRESH_INTERVAL_S = 14400.0  # refresh periódico (4h) de candles 1h p/ majors fora do SCALP (XRP/AAVE)
# --- PATCH S4.2 (v1.0.7): Blindagem Multi-Estratégia & SCALP Squeeze+ML15m Universal ---
MAX_SAME_DIR_MAJORS = 2               # trava de correlação direcional nos majors (BTC/ETH/SOL)
GP_BTC_MACRO_MAX_COUNTER_DIST = 0.015 # bloqueia GP contra tendência macro do BTC (> ±1.5% SMA200 1h)
GP_UNAVAILABLE_TAPE_RISK_MULT = 0.50  # sizing defensivo 0.50x no GP quando altcoin está sem cobertura L2
SCALP_SQUEEZE_VOL_Z_MIN = 1.0         # volume_zscore_20 mínimo no rompimento de Squeeze BB/Keltner 15m (gate zero-leakage P1-B)
SCALP_SQUEEZE_NATR_BPS_MIN = 35.0     # ATR normalizado mínimo (bps) no Squeeze 15m (p25=25 deu PF OOS 1.24 < 1.25; manter 35 até Wave P2)
SCALP_ML15_MIN_PROB = 0.45            # probabilidade mínima do ensemble dedicado 15m (LGBM+RF)
# Filtro faca-caindo (legado do GP v2 de fade; mantido como utilitário, NÃO aplicado no gatilho de momentum v3)
GP_KNIFE_RSI_LOW = 20.0             # RSI abaixo => "faca caindo" (LONG) se close < sma_200
GP_KNIFE_RSI_HIGH = 80.0            # simétrico (SHORT) se close > sma_200
GP_KNIFE_ATR_MOVE = 3.0             # movimento > X ATR na última hora também caracteriza tendência forte
GP_KNIFE_LOOKBACK_BARS = 4          # 4 barras de 15m = 1h
GP_LOW_LIQUIDITY_USD = 50_000_000.0  # volume 24h abaixo disso => alavancagem forçada a 1x
# Lista de exclusão canônica: ações/ETFs/índices/commodities tokenizados (perps TradFi) - fora do universo GP,
# pois não seguem a dinâmica cripto 24/7 (gaps de sessão, liquidez fina fora do pregão).
# Casamento por ativo-base exato (após remover o sufixo da cotação). Fonte única em golden_pot_agent.py.
GP_EXCLUDED_BASE_ASSETS = NON_CRYPTO_BASE_EXCLUSIONS


class RealtimePriceTracker:
    """Rastreador real-time auto-contido para posições abertas via BinanceFuturesWSCollector + fallback REST."""

    WS_BASE_URL = "wss://fstream.binance.com/market/stream"

    def __init__(self, ws_base_url: str = WS_BASE_URL):
        self.ws_base_url = ws_base_url
        self._lock = threading.Lock()
        self._collector: Optional[BinanceFuturesWSCollector] = None
        self._active_symbols: Set[str] = set()
        self._ticks: Dict[str, Dict[str, Any]] = {}

    def _on_trade(self, sym: str, ts_ms: int, price: float, qty: float, is_buyer_maker: bool) -> None:
        if price <= 0.0:
            return
        symbol = str(sym).upper()
        now_mono = time.monotonic()
        with self._lock:
            entry = self._ticks.get(symbol)
            if entry is None or not entry.get("has_unconsumed", False):
                self._ticks[symbol] = {
                    "last_px": float(price),
                    "high_px": float(price),
                    "low_px": float(price),
                    "ts_ms": int(ts_ms),
                    "mono_ts": now_mono,
                    "has_unconsumed": True,
                }
            else:
                px = float(price)
                entry["last_px"] = px
                if px > entry["high_px"]:
                    entry["high_px"] = px
                if px < entry["low_px"]:
                    entry["low_px"] = px
                entry["ts_ms"] = max(int(entry["ts_ms"]), int(ts_ms))
                entry["mono_ts"] = now_mono

    def sync_symbols(self, symbols: Iterable[str]) -> None:
        wanted = {str(s).upper() for s in symbols if s}
        to_stop: Optional[BinanceFuturesWSCollector] = None
        with self._lock:
            for k in list(self._ticks):
                if k not in wanted:
                    self._ticks.pop(k, None)
            if not wanted:
                if self._collector is not None:
                    to_stop = self._collector
                    self._collector = None
                self._active_symbols = set()
            else:
                if self._collector is None or self._collector.stop_event.is_set():
                    self._collector = BinanceFuturesWSCollector(
                        symbols=wanted,
                        on_trade=self._on_trade,
                        ws_base_url=self.ws_base_url,
                    )
                    self._active_symbols = set(wanted)
                    self._collector.start()
                elif wanted != self._active_symbols:
                    self._collector.update_symbols(wanted)
                    self._active_symbols = set(wanted)
        if to_stop is not None:
            to_stop.stop(timeout=2.0)

    def drain(self, symbol: str, max_age_s: float = 5.0) -> Optional[Tuple[float, float, float, int]]:
        sym = str(symbol).upper()
        now_mono = time.monotonic()
        with self._lock:
            entry = self._ticks.get(sym)
            if entry is None or (now_mono - float(entry["mono_ts"])) > max_age_s:
                return None
            last_px = float(entry["last_px"])
            high_px = float(entry["high_px"])
            low_px = float(entry["low_px"])
            ts_ms = int(entry["ts_ms"])
            entry["high_px"] = last_px
            entry["low_px"] = last_px
            entry["has_unconsumed"] = False
            return (last_px, high_px, low_px, ts_ms)

    drain_symbol = drain

    def peek(self, symbol: str, max_age_s: float = 60.0) -> Optional[float]:
        """Non-destructive read of fresh `last_px` without resetting high/low/has_unconsumed."""
        sym = str(symbol or "").upper()
        now_mono = time.monotonic()
        with self._lock:
            entry = self._ticks.get(sym)
            if entry is None or (now_mono - float(entry["mono_ts"])) > float(max_age_s):
                return None
            px = float(entry["last_px"])
        return px if (math.isfinite(px) and px > 0.0) else None

    @staticmethod
    def fetch_rest_price(symbol: str, timeout: float = 2.0) -> Optional[Tuple[float, int]]:
        sym = str(symbol).upper()
        headers = {"User-Agent": "ia-trader/1.0"}
        # 1) Binance Futures REST leve
        try:
            req = urllib.request.Request(
                f"https://fapi.binance.com/fapi/v1/ticker/price?symbol={sym}",
                headers=headers,
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, dict):
                px = float(data.get("price") or 0.0)
                if px > 0.0:
                    ts = int(data.get("time") or (time.time() * 1000))
                    return (px, ts)
        except Exception as exc:
            logger.debug(f"REST ticker Binance falhou para {sym}: {exc}")

        # 2) Fallback Bitget v2 USDT-FUTURES
        try:
            req = urllib.request.Request(
                f"https://api.bitget.com/api/v2/mix/market/ticker?productType=USDT-FUTURES&symbol={sym}",
                headers=headers,
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, dict) and data.get("code") == "00000":
                rows = data.get("data")
                row = rows[0] if isinstance(rows, list) and rows else (rows if isinstance(rows, dict) else None)
                if isinstance(row, dict):
                    px = float(row.get("lastPr") or row.get("close") or 0.0)
                    if px > 0.0:
                        ts = int(row.get("ts") or (time.time() * 1000))
                        return (px, ts)
        except Exception as exc:
            logger.debug(f"REST ticker Bitget falhou para {sym}: {exc}")
        return None

    def stop(self) -> None:
        to_stop: Optional[BinanceFuturesWSCollector] = None
        with self._lock:
            if self._collector is not None:
                to_stop = self._collector
                self._collector = None
            self._active_symbols = set()
            self._ticks.clear()
        if to_stop is not None:
            to_stop.stop(timeout=2.0)


class PaperTradingDaemon:
    """
    Daemon de execução contínua em Paper Trading.
    Supervisiona posições abertas, varre o mercado e despacha ordens simuladas.
    """

    def __init__(
        self,
        poll_interval_seconds: int = 15,
        engine: Optional[PaperTradingEngine] = None,
        loader: Optional[DataLoader] = None,
        fe: Optional[FeatureEngineer] = None,
        golden_pot_agent: Optional[GoldenPotAgent] = None,
        tape_agent: Optional[TapeReadingAgent] = None,
        risk_per_trade_pct: Optional[float] = None,
        require_strict_tape_majors: Optional[bool] = None,
        use_scalp_squeeze_ml15: Optional[bool] = None,
        enforce_gp_btc_macro: Optional[bool] = None,
        directional_maker_entry: Optional[bool] = None,
        enable_realtime_monitor: bool = True,
        swing_4h_meta_mode: Optional[str] = None,
        enforce_directional_sr_filter: bool = True,
        directional_min_dist_sr_pct: float = DIRECTIONAL_MIN_DIST_SR_PCT,
        allow_gp_unavailable_fallback: Optional[bool] = None,
        enforce_gp_timing_guards: Optional[bool] = None,
        enable_flow_early_cut: bool = False,
        enable_flow_early_cut_shadow_log: Optional[bool] = None,
        enable_gp_cvd_rest_fallback: bool = True,
        use_subprocess_ml_retrain: Optional[bool] = None,
    ):
        self.poll_interval = poll_interval_seconds
        self.engine = engine or PaperTradingEngine()
        if risk_per_trade_pct is not None:
            self.engine.risk_per_trade_pct = risk_per_trade_pct
        if hasattr(self.engine, "core") and self.engine.core:
            arbiter_provider = (os.getenv("LLM_ARBITER_PROVIDER") or "antigravity").strip().lower()
            judge = getattr(self.engine.core, "consensus_judge", None)
            if arbiter_provider in ("gemini", "google"):
                # Modo legado opcional via Google AI Studio (requer LLM_ARBITER_PROVIDER=gemini)
                if judge is not None:
                    judge.llm_timeout_seconds = max(float(getattr(judge, "llm_timeout_seconds", 16.5) or 16.5), 16.5)
                if hasattr(self.engine.core, "llm_assistant") and not getattr(self.engine.core.llm_assistant, "enabled", False):
                    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
                    arbiter_model = (os.getenv("GEMINI_ARBITER_MODEL") or DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
                    env_fallbacks = os.getenv("GEMINI_ARBITER_FALLBACK_MODELS")
                    arbiter_fallbacks = (
                        tuple(m.strip() for m in env_fallbacks.split(",") if m.strip())
                        if env_fallbacks is not None
                        else ("gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-decision-1")
                    )
                    self.engine.core.llm_assistant = ChatGPTAssistant(
                        enabled=True,
                        provider="gemini",
                        model=arbiter_model,
                        fallback_models=arbiter_fallbacks,
                        api_key=gemini_key,
                        timeout=8.0,
                    )
                    chain_str = " -> ".join(self.engine.core.llm_assistant._resolve_gemini_model_chain())
                    if gemini_key:
                        logger.info(f"🤖 Árbitro LLM configurado via Gemini API ({chain_str}, timeout_primario=8.0s).")
                    else:
                        logger.info(
                            f"🤖 Árbitro LLM configurado em modo Gemini ({chain_str}, timeout_primario=8.0s) — "
                            "aguardando GEMINI_API_KEY no .env (fallback determinístico ativo)."
                        )
            elif arbiter_provider == "ollama":
                if judge is not None:
                    judge.llm_timeout_seconds = max(float(getattr(judge, "llm_timeout_seconds", 8.0) or 8.0), 8.0)
                if hasattr(self.engine.core, "llm_assistant") and not getattr(self.engine.core.llm_assistant, "enabled", False):
                    ollama_model = (os.getenv("OLLAMA_ARBITER_MODEL") or "llama3.1:latest").strip() or "llama3.1:latest"
                    self.engine.core.llm_assistant = ChatGPTAssistant(
                        enabled=True,
                        provider="ollama",
                        model=ollama_model,
                        timeout=5.0,
                    )
                    logger.info(f"🤖 Árbitro LLM configurado via Ollama local ({ollama_model}, timeout=5.0s).")
            else:
                if arbiter_provider not in ("antigravity", "agy", "antigravity-cli"):
                    logger.warning(
                        "LLM_ARBITER_PROVIDER=%r desconhecido; usando padrão 'antigravity'.",
                        arbiter_provider,
                    )
                # Padrão oficial: Antigravity CLI (`agy`) usando sessão autenticada do usuário
                if hasattr(self.engine.core, "llm_assistant") and not getattr(self.engine.core.llm_assistant, "enabled", False):
                    arbiter_model = (os.getenv("ANTIGRAVITY_ARBITER_MODEL") or DEFAULT_ANTIGRAVITY_MODEL).strip() or DEFAULT_ANTIGRAVITY_MODEL
                    env_fallbacks = os.getenv("ANTIGRAVITY_ARBITER_FALLBACK_MODELS")
                    arbiter_fallbacks = (
                        tuple(m.strip() for m in env_fallbacks.split(",") if m.strip())
                        if env_fallbacks is not None
                        else DEFAULT_ANTIGRAVITY_FALLBACK_MODELS
                    )
                    assistant = ChatGPTAssistant(
                        enabled=True,
                        provider="antigravity",
                        model=arbiter_model,
                        fallback_models=arbiter_fallbacks,
                        timeout=15.0,
                    )
                    self.engine.core.llm_assistant = assistant
                    chain = assistant._resolve_antigravity_model_chain()
                    cascade_budget = sum(assistant._timeout_for_attempt(i, m) + 2.0 for i, m in enumerate(chain)) + 2.0
                    if judge is not None:
                        judge.llm_timeout_seconds = max(
                            float(getattr(judge, "llm_timeout_seconds", 0.0) or 0.0),
                            cascade_budget,
                            24.0,
                        )
                    chain_str = " -> ".join(chain)
                    agy_bin = resolve_agy_binary()
                    if agy_bin:
                        logger.info(
                            f"🤖 Árbitro LLM configurado via Antigravity CLI ({agy_bin} | {chain_str}, "
                            "timeout_primario=15.0s; fallback determinístico ativo)."
                        )
                    else:
                        logger.info(
                            f"🤖 Árbitro LLM configurado em modo Antigravity CLI ({chain_str}, timeout_primario=15.0s) — "
                            "aguardando instalação/login 'agy' (fallback determinístico ativo)."
                        )
                elif judge is not None:
                    judge.llm_timeout_seconds = max(float(getattr(judge, "llm_timeout_seconds", 24.0) or 24.0), 24.0)
        self.loader = loader or DataLoader(db_path=self.engine.db_path)
        self.fe = fe or FeatureEngineer()
        self.scanner = golden_pot_agent or GoldenPotAgent(
            min_volume_usd=20_000_000.0,
            db_path=self.engine.db_path,
            cache_ttl_seconds=300,
        )
        self.tape_agent = tape_agent or TapeReadingAgent()
        self.last_tape: Optional[Dict[str, object]] = None   # último voto do tape (telemetria)
        self.is_running = False
        self._last_tick_bar_ts: Dict[str, int] = {}        # última barra FECHADA já aplicada por símbolo
        self._flow_gate_bar_cache: Dict[Tuple[str, str, int], bool] = {}  # dedupe do _flow_gate por (strategy, sym, bar_ts)
        self._flow_gate_tape_cache: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
        self._funding_refresh_done: Dict[str, int] = {}    # liquidação de funding já consultada (evita rede repetida)
        self.stale_bar_max_age_ms: int = 0 if type(self.loader).__name__ == "FakeLoader" else GP_STALE_BAR_MAX_AGE_MS
        self._swing_entered_bars: Set[Tuple[str, int]] = set()
        self._swing_4h_entered_bars: Set[Tuple[str, int]] = set()
        self._last_breaker_log_ts: Dict[str, float] = {}
        is_fake_loader = (type(self.loader).__name__ == "FakeLoader")
        self._btc_regime_classifier = MarketRegimeClassifier(
            db_path=None if is_fake_loader else self.engine.db_path,
            min_persist_interval_s=300.0,
        )
        self._last_ml_retrain_check_s: float = self._load_last_ml_retrain_check_s()
        self._last_training_majors_refresh_s: float = 0.0
        self._ml_retrain_task: Optional[asyncio.Task] = None
        self._ml_retrain_proc: Optional[subprocess.Popen] = None
        self._ml_retrain_proc_lock = threading.Lock()
        self._last_cf_score_ms: Optional[int] = None
        self._last_committee_signal: Optional[TradeSignal] = None
        self._shutdown_requested: bool = False
        self._gp_climax_logged_keys: Set[Tuple[str, int, str]] = set()
        self._gp_committee_rejected_bars: Dict[Tuple[str, int, str], str] = {}
        self._scalp_rejected_bars: Dict[Tuple[str, int], Tuple[int, str]] = {}
        self._directional_rejected_bars: Dict[Tuple[str, int], Tuple[int, str]] = {}
        self._directional_sr_logged_bars: Set[Tuple[str, int, str]] = set()
        self._btc_regime_open_pos_bar_id: Optional[int] = None
        self._synced_4h_bars: Set[Tuple[str, int]] = set()
        self._gp_evaluated_bars: Set[Tuple[str, int]] = set()
        self._gp_terminal_bars: Set[Tuple[str, int]] = set()
        self._gp_stale_bars: Set[Tuple[str, int]] = set()
        self._gp_last_synced_bar_id: int = -1
        self._scalp_evaluated_bars: Set[Tuple[str, int]] = set()
        self._swing_4h_evaluated_bars: Set[Tuple[str, int]] = set()
        self._last_btc_regime: Optional[str] = None
        self._recent_gp_symbols: List[str] = []
        self._candle_sync_task: Optional[asyncio.Task] = None
        self.allow_gp_unavailable_fallback: bool = (
            (not isinstance(self.loader, DataLoader))
            if allow_gp_unavailable_fallback is None
            else bool(allow_gp_unavailable_fallback)
        )
        self.enable_live_context_enrichment: bool = not is_fake_loader
        micro_db = self._micro_db_path()
        self.context_enricher = LiveContextEnricher(cache_db_path=self.engine.db_path, micro_db_path=micro_db)
        eff_swing_4h_meta_mode = (
            ("shadow" if is_fake_loader else "active")
            if swing_4h_meta_mode is None
            else str(swing_4h_meta_mode).lower()
        )
        self.swing_4h_meta_sizer = Swing4HMetaSizer(cache_db_path=self.engine.db_path, mode=eff_swing_4h_meta_mode)
        self.require_strict_tape_majors: bool = (not is_fake_loader) if require_strict_tape_majors is None else bool(require_strict_tape_majors)
        self.use_scalp_squeeze_ml15: bool = (not is_fake_loader) if use_scalp_squeeze_ml15 is None else bool(use_scalp_squeeze_ml15)
        self.enforce_gp_btc_macro: bool = False if enforce_gp_btc_macro is None else bool(enforce_gp_btc_macro)
        self.enforce_gp_timing_guards: bool = (
            isinstance(self.loader, DataLoader)
            if enforce_gp_timing_guards is None
            else bool(enforce_gp_timing_guards)
        )
        self.directional_maker_entry: bool = (not is_fake_loader) if directional_maker_entry is None else bool(directional_maker_entry)
        self.enforce_directional_sr_filter: bool = bool(enforce_directional_sr_filter)
        self.directional_min_dist_sr_pct: float = float(directional_min_dist_sr_pct)
        self.enable_realtime_monitor: bool = bool(enable_realtime_monitor)
        self.enable_flow_early_cut: bool = bool(enable_flow_early_cut)
        self.enable_flow_early_cut_shadow_log: bool = (
            (not is_fake_loader)
            if enable_flow_early_cut_shadow_log is None
            else bool(enable_flow_early_cut_shadow_log)
        )
        self._flow_early_cut_shadow_logged: Set[Tuple[str, int]] = set()
        self.enable_gp_cvd_rest_fallback: bool = bool(enable_gp_cvd_rest_fallback)
        self.use_subprocess_ml_retrain: bool = (
            isinstance(self.loader, DataLoader)
            if use_subprocess_ml_retrain is None
            else bool(use_subprocess_ml_retrain)
        )
        self.flow_early_cut_mgr = FlowThesisInversionManager(
            config=FlowEarlyCutConfig.conservative(),
            micro_db_path=self._micro_db_path(),
        )
        self.rt_tracker = RealtimePriceTracker()
        self._last_btc_1h_feat_df: Optional[pd.DataFrame] = None
        self._last_btc_15m_feat_df: Optional[pd.DataFrame] = None
        self._h1_dist_cache: Dict[str, Tuple[float, int, Optional[float]]] = {}
        self._scalp_ml15_signature: Tuple[Tuple[str, int, int], ...] = self._current_scalp_ml15_signature()
        self._scalp_ml15_models: List[Dict[str, Any]] = self._load_scalp_ml15_models()

        raw_arbiter_mode = (os.getenv("LLM_ARBITER_MODE") or "shadow").strip().lower()
        if raw_arbiter_mode not in ("off", "shadow", "active"):
            logger.warning("LLM_ARBITER_MODE=%r desconhecido; usando 'shadow'.", raw_arbiter_mode)
            raw_arbiter_mode = "shadow"
        self.directional_arbiter_mode: str = raw_arbiter_mode
        raw_hold_audit = (os.getenv("LLM_ARBITER_AUDIT_HOLD") or "1").strip().lower()
        self.arbiter_audit_hold_discordance: bool = raw_hold_audit not in ("0", "false", "no", "off", "")
        default_active_budget = min(9.75, max(3.0, float(self.poll_interval) * 0.65))
        env_loop_budget = _parse_positive_timeout(os.getenv("LLM_ARBITER_LOOP_BUDGET_S"))
        env_shadow_timeout = _parse_positive_timeout(os.getenv("LLM_ARBITER_SHADOW_TIMEOUT_S"))
        self.arbiter_loop_budget_s: float = (
            env_loop_budget if env_loop_budget is not None else default_active_budget
        )
        self.arbiter_shadow_timeout_s: float = (
            env_shadow_timeout
            if env_shadow_timeout is not None
            else (env_loop_budget if env_loop_budget is not None else DEFAULT_ARBITER_SHADOW_TIMEOUT_S)
        )
        self._last_btc_1d_sync_ms: Optional[int] = None
        self._arbiter_shadow_semaphore = asyncio.Semaphore(1)
        self._arbiter_shadow_tasks: Set[asyncio.Task] = set()
        self._arbiter_audited_bars: Set[Tuple[str, int]] = set()
        self._last_arbiter_shadow_audit: Optional[Dict[str, Any]] = None

        guard = getattr(self.engine, "rollback_guard", None)
        if not is_fake_loader and guard is not None and hasattr(guard, "configure_model_rollback"):
            guard.configure_model_rollback(
                model_dir=self._default_retrain_model_dir(self.engine.db_path, None),
                enabled=True,
                on_model_rollback=lambda prefixes: (
                    self.invalidate_scalp_ml15_cache() if any("15m" in p for p in prefixes) else None
                ),
            )

        # Pares fixos monitorados continuamente (DIRECTIONAL/SWING_4H em Core 3; SCALP em M3_SUBSET)
        self.core_symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
        self.scalp_symbols: List[str] = list(SCALP_SYMBOLS)

    @staticmethod
    def _scalp_ml15_paths() -> List[str]:
        return [
            os.path.join(BASE_DIR, "models", fname)
            for fname in ("lgbm_15m_v1.joblib", "rf_15m_v1.joblib")
        ]

    @classmethod
    def _current_scalp_ml15_signature(cls) -> Tuple[Tuple[str, int, int], ...]:
        sig: List[Tuple[str, int, int]] = []
        for fpath in cls._scalp_ml15_paths():
            try:
                if os.path.exists(fpath):
                    st = os.stat(fpath)
                    sig.append((fpath, int(st.st_mtime_ns), int(st.st_size)))
                else:
                    sig.append(("missing", 0, 0))
            except OSError:
                sig.append(("missing", 0, 0))
        return tuple(sig)

    def invalidate_scalp_ml15_cache(self) -> None:
        self._scalp_ml15_signature = self._current_scalp_ml15_signature()
        self._scalp_ml15_models = self._load_scalp_ml15_models()

    @staticmethod
    def _load_scalp_ml15_models() -> List[Dict[str, Any]]:
        """Carrega os modelos dedicados de 15m (lgbm_15m_v1.joblib e rf_15m_v1.joblib) se disponíveis."""
        bundles: List[Dict[str, Any]] = []
        for fpath in PaperTradingDaemon._scalp_ml15_paths():
            fname = os.path.basename(fpath)
            if not os.path.exists(fpath):
                continue
            try:
                bundle = joblib.load(fpath)
                if isinstance(bundle, dict) and bundle.get("model") is not None and bundle.get("feature_names"):
                    _disable_estimator_parallelism(bundle["model"])
                    bundles.append(bundle)
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"Falha ao carregar modelo 15m {fname}: {exc}")
        if bundles:
            logger.info(f"Ensemble 15m SCALP carregado: {len(bundles)} modelo(s) ativo(s).")
        return bundles

    def _predict_scalp_ml15_probs(
        self,
        latest: Any,
        df_feat: Optional[pd.DataFrame] = None,
        sym: Optional[str] = None,
        decision_ts_ms: Optional[int] = None,
    ) -> Optional[Tuple[float, float]]:
        """Retorna (p_buy, p_sell) médios do ensemble dedicado 15m; recarrega se .joblib mudar em disco."""
        cur_sig = self._current_scalp_ml15_signature()
        if cur_sig != self._scalp_ml15_signature:
            self._scalp_ml15_signature = cur_sig
            self._scalp_ml15_models = self._load_scalp_ml15_models()
        if not self._scalp_ml15_models:
            return None

        feat_source: Any = latest
        has_v3_bundle = any(is_v3_feature_bundle(b) for b in self._scalp_ml15_models)
        has_v2_bundle = any(is_v2_feature_bundle(b) for b in self._scalp_ml15_models)
        if getattr(self, "enable_live_context_enrichment", False) and (has_v3_bundle or has_v2_bundle):
            if (df_feat is None or sym is None) and getattr(self, "_scalp_eval_ctx", None) is not None:
                _ctx_df, _ctx_sym, _ctx_ts = self._scalp_eval_ctx
                df_feat = _ctx_df if df_feat is None else df_feat
                sym = _ctx_sym if sym is None else sym
                decision_ts_ms = _ctx_ts if decision_ts_ms is None else decision_ts_ms
            if sym and df_feat is not None and not df_feat.empty:
                dec_ts = int(decision_ts_ms if decision_ts_ms is not None else int(latest["timestamp"]) + SCALP_BAR_MS)
                micro_db = self._micro_db_path()
                live_feats = (
                    enrich_v3_features_live(sym, df_feat, SCALP_TIMEFRAME, self.engine.db_path, dec_ts, micro_db_path=micro_db)
                    if has_v3_bundle
                    else enrich_v2_features_live(sym, df_feat, SCALP_TIMEFRAME, self.engine.db_path, dec_ts, micro_db_path=micro_db)
                )
                base_dict = latest.to_dict() if hasattr(latest, "to_dict") else dict(latest)
                base_dict.update(live_feats)
                feat_source = base_dict

        def _has_feat_key(src: Any, key: str) -> bool:
            if isinstance(src, dict):
                return key in src
            if hasattr(src, "index"):
                return key in src.index
            try:
                return key in src
            except TypeError:
                return False

        def _is_invalid_sr_level(src: Any, key: str) -> bool:
            if not _has_feat_key(src, key):
                return False
            try:
                v = float(src.get(key))
            except (TypeError, ValueError):
                return True
            return (not np.isfinite(v)) or v <= 0.0

        bsl_invalid = _is_invalid_sr_level(feat_source, "nearest_bsl")
        ssl_invalid = _is_invalid_sr_level(feat_source, "nearest_ssl")
        native_nan_feats = getattr(
            _DefaultMLEnsemble, "NATIVE_NAN_FEATURES", ("dist_resistance_pct", "dist_support_pct")
        )

        p_buys: List[float] = []
        p_sells: List[float] = []
        for bundle in self._scalp_ml15_models:
            try:
                model = bundle["model"]
                fnames = list(bundle["feature_names"])
                is_lgbm = _DefaultMLEnsemble._is_lightgbm_estimator(model)
                row: Dict[str, float] = {}
                for col in fnames:
                    if col in native_nan_feats or col in ("dist_resistance_pct", "dist_support_pct"):
                        if is_lgbm:
                            if col == "dist_resistance_pct" and bsl_invalid:
                                row[col] = np.nan
                            elif col == "dist_support_pct" and ssl_invalid:
                                row[col] = np.nan
                            else:
                                val = feat_source.get(col, np.nan)
                                try:
                                    fval = float(val)
                                except (TypeError, ValueError):
                                    fval = np.nan
                                row[col] = fval if np.isfinite(fval) else np.nan
                        else:
                            val = feat_source.get(col, 0.0)
                            try:
                                fval = float(val)
                            except (TypeError, ValueError):
                                fval = 0.0
                            row[col] = fval if np.isfinite(fval) else 0.0
                    else:
                        val = feat_source.get(col, 0.0)
                        try:
                            fval = float(val)
                        except (TypeError, ValueError):
                            fval = 0.0
                        row[col] = fval if np.isfinite(fval) else 0.0
                X_df = pd.DataFrame([row], columns=fnames)
                proba = np.asarray(model.predict_proba(X_df), dtype=float)
                if proba.ndim == 2 and proba.shape[1] >= 3:
                    p_buys.append(float(proba[0, 1]))
                    p_sells.append(float(proba[0, 2]))
            except Exception as exc:  # noqa: BLE001
                logger.debug(f"Aviso na inferência ML 15m: {exc}")
        if not p_buys:
            return None
        return float(np.mean(p_buys)), float(np.mean(p_sells))

    async def _get_symbol_1h_dist_sma200(self, sym: str, now_ts: int) -> Optional[float]:
        """Retorna (close - sma_200) / sma_200 em 1h fechado, com cache de TTL 60s por barra."""
        now_s = time.monotonic()
        cached = self._h1_dist_cache.get(sym)
        if cached is not None and (now_s - cached[0]) < 60.0 and abs(int(now_ts) - cached[1]) < 60_000:
            return cached[2]
        try:
            df = await self.loader.get_candles(sym, "1h", limit=250, exchange="binance")
            if df is None or len(df) < 200:
                df = await self.loader.get_candles(sym, "1h", limit=250, exchange="bitget")
            df = self._drop_forming_candle(df, SWING_BAR_MS, now_ts)
            if df is None or len(df) < 200:
                return None
            closes = df["close"].astype(float).iloc[-200:]
            sma200 = float(closes.mean())
            c = float(closes.iloc[-1])
            if not (np.isfinite(sma200) and np.isfinite(c)) or sma200 <= 0.0:
                return None
            dist = (c - sma200) / sma200
            self._h1_dist_cache[sym] = (now_s, int(now_ts), dist)
            return dist
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"Aviso ao calcular dist_sma_200 1h para {sym}: {exc}")
            return None

    @staticmethod
    def scalp_squeeze_keltner_trigger(
        df_feat: pd.DataFrame, h1_dist_sma200: Optional[float] = None
    ) -> Optional[Tuple[str, str]]:
        """Gatilho SCALP 15m Squeeze BB(20,2.0) dentro de Keltner(EMA20, 1.5*ATR14) nas 2 barras anteriores."""
        if df_feat is None or len(df_feat) < 25 or "atr_14" not in df_feat.columns:
            return None
        close_s = df_feat["close"].astype(float)
        atr_s = df_feat["atr_14"].astype(float)
        if "bb_high" in df_feat.columns and "bb_low" in df_feat.columns:
            bb_hi = df_feat["bb_high"].astype(float)
            bb_lo = df_feat["bb_low"].astype(float)
        else:
            sma20 = close_s.rolling(20).mean()
            std20 = close_s.rolling(20).std(ddof=0)
            bb_hi = sma20 + 2.0 * std20
            bb_lo = sma20 - 2.0 * std20

        kc_mid = close_s.ewm(span=20, adjust=False).mean()
        kc_hi = kc_mid + 1.5 * atr_s
        kc_lo = kc_mid - 1.5 * atr_s
        in_sqz = (bb_hi < kc_hi) & (bb_lo > kc_lo)
        prior_sqz_2b = bool(in_sqz.iloc[-2]) and bool(in_sqz.iloc[-3])
        if not prior_sqz_2b:
            return None

        last = df_feat.iloc[-1]
        c = float(last["close"])
        o = float(last.get("open", c))
        atr = float(last["atr_14"])
        vz = float(last.get("volume_zscore_20", 0.0))
        if not all(np.isfinite(v) for v in (c, o, atr, vz)) or c <= 0.0 or atr <= 0.0:
            return None
        natr_bps = (atr / c) * 10_000.0
        if vz < SCALP_SQUEEZE_VOL_Z_MIN or natr_bps < SCALP_SQUEEZE_NATR_BPS_MIN:
            return None

        if h1_dist_sma200 is None:
            sma200 = float(last.get("sma_200", c) or c)
            h1_d = ((c - sma200) / sma200) if sma200 > 0.0 else 0.0
        else:
            h1_d = float(h1_dist_sma200)

        kc_hi_last = float(kc_hi.iloc[-1])
        kc_lo_last = float(kc_lo.iloc[-1])
        if c > o and c > kc_hi_last and h1_d >= 0.0:
            return "BUY", f"Scalp Squeeze KC BUY 15m: NATR {natr_bps:.0f}bps | VolZ {vz:+.1f} | H1_SMA200 {h1_d:+.2%}"
        if c < o and c < kc_lo_last and h1_d <= 0.0:
            return "SELL", f"Scalp Squeeze KC SELL 15m: NATR {natr_bps:.0f}bps | VolZ {vz:+.1f} | H1_SMA200 {h1_d:+.2%}"
        return None

    @staticmethod
    def _directional_near_sr_blocked(
        direction: str,
        latest: Any,
        dir_sig: Optional[Dict[str, Any]] = None,
        min_dist_sr_pct: float = DIRECTIONAL_MIN_DIST_SR_PCT,
        live_price: Optional[float] = None,
        breakout_clear_pct: float = DIRECTIONAL_SR_BREAKOUT_CLEAR_PCT,
    ) -> Optional[str]:
        """Patch S7 (v1.0.20) + Wave T3a: bloqueia SELL colado em suporte / BUY colado em resistência (< min_dist_sr_pct),
        recalculando contra `live_price` quando disponível e liberando após rompimento real (> breakout_clear_pct).
        Fail-open quando não há nível válido (NaN/None ou nearest_ssl/bsl <= 0) para não bloquear sem dado estrutural.
        """
        if min_dist_sr_pct <= 0.0 or direction not in ("BUY", "SELL"):
            return None
        key = "dist_support_pct" if direction == "SELL" else "dist_resistance_pct"
        level_key = "nearest_ssl" if direction == "SELL" else "nearest_bsl"

        def _extract_finite(src: Any, field: str) -> Optional[float]:
            if src is None:
                return None
            raw = src.get(field) if hasattr(src, "get") else None
            if raw is None:
                return None
            try:
                val = float(raw)
            except (TypeError, ValueError):
                return None
            return val if math.isfinite(val) else None

        # Se a linha de features explicitamente informa nível estrutural ausente (<= 0), fail-open
        lvl = _extract_finite(latest, level_key)
        if lvl is not None and lvl <= 0.0:
            return None

        live_px: Optional[float] = None
        if live_price is not None and not isinstance(live_price, bool):
            try:
                fpx = float(live_price)
                if math.isfinite(fpx) and fpx > 0.0:
                    live_px = fpx
            except (TypeError, ValueError):
                live_px = None

        if live_px is not None and lvl is not None and lvl > 0.0:
            clear_pct = max(0.0, float(breakout_clear_pct))
            if direction == "BUY":
                if ((live_px - lvl) / lvl) * 100.0 > clear_pct:
                    return None
                dist: Optional[float] = max(0.0, ((lvl - live_px) / live_px) * 100.0)
            else:
                if ((lvl - live_px) / lvl) * 100.0 > clear_pct:
                    return None
                dist = max(0.0, ((live_px - lvl) / live_px) * 100.0)
        else:
            dist = _extract_finite(latest, key)
            if dist is None and isinstance(dir_sig, dict):
                for ag in dir_sig.get("contributing_agents") or ():
                    if isinstance(ag, dict) and ag.get("agent_name") == "TechnicalAgent":
                        dist = _extract_finite(ag.get("metrics"), key)
                        if dist is not None:
                            break
            if dist is None:
                return None

        if dist < min_dist_sr_pct:
            sr_label = "suporte" if direction == "SELL" else "resistência"
            return f"dist_{sr_label}={dist:.2f}% < {min_dist_sr_pct:.2f}%"
        return None

    def _micro_db_path(self) -> str:
        """Resolves microstructure SQLite path dynamically (respecting monkeypatches on `agents.tape_reading_agent`)."""
        return str(getattr(self.tape_agent, "db_path", None) or getattr(_tra, "MICROSTRUCTURE_DB", MICROSTRUCTURE_DB))

    def _resolve_live_price(self, sym: str, now_ms: int) -> Optional[float]:
        """Resolves fresh live price: 1) `book_features.mid` (<= BOOK_MAX_AGE_S), 2) `rt_tracker.peek` (<= 60s), 3) None."""
        micro_db = self._micro_db_path()
        book = MicrostructureReader(micro_db).get_fresh_book(sym, now_ms=int(now_ms), max_age_s=BOOK_MAX_AGE_S)
        if isinstance(book, dict):
            mid = book.get("mid")
            if mid is not None and not isinstance(mid, bool):
                try:
                    fmid = float(mid)
                    if math.isfinite(fmid) and fmid > 0.0:
                        return fmid
                except (TypeError, ValueError):
                    pass
        return self.rt_tracker.peek(sym, max_age_s=60.0)

    @staticmethod
    def _is_cached_tf_df_fresh(df: Optional[pd.DataFrame], now_ts: int, bar_ms: int) -> bool:
        if df is None or df.empty or "timestamp" not in df.columns:
            return False
        try:
            last_ts = int(float(df["timestamp"].iloc[-1]))
        except (TypeError, ValueError, IndexError):
            return False
        return (int(now_ts) - (last_ts + int(bar_ms))) <= 2 * int(bar_ms)

    def _update_btc_regime(
        self,
        now_ts: int,
        df_1h: Optional[pd.DataFrame] = None,
        df_15m: Optional[pd.DataFrame] = None,
    ) -> None:
        """Updates `_btc_regime_classifier` using fresh closed 1h + 15m BTC dfs and fresh 60m BTC CVD."""
        if self._btc_regime_classifier is None:
            return
        if df_1h is not None and not df_1h.empty:
            self._last_btc_1h_feat_df = df_1h
            h1_df: Optional[pd.DataFrame] = df_1h
        elif self._is_cached_tf_df_fresh(self._last_btc_1h_feat_df, int(now_ts), SWING_BAR_MS):
            h1_df = self._last_btc_1h_feat_df
        else:
            self._last_btc_1h_feat_df = None
            h1_df = None
        if h1_df is None or h1_df.empty:
            if df_15m is not None and not df_15m.empty and self._is_cached_tf_df_fresh(df_15m, int(now_ts), SCALP_BAR_MS):
                self._last_btc_15m_feat_df = df_15m
            return

        if df_15m is not None and not df_15m.empty:
            self._last_btc_15m_feat_df = df_15m
            m15_df: Optional[pd.DataFrame] = df_15m
        elif self._is_cached_tf_df_fresh(self._last_btc_15m_feat_df, int(now_ts), SCALP_BAR_MS):
            m15_df = self._last_btc_15m_feat_df
        else:
            self._last_btc_15m_feat_df = None
            m15_df = None

        cvd_usd: Optional[float] = None
        if m15_df is not None and not m15_df.empty:
            micro_db = self._micro_db_path()
            cvd_60m = MicrostructureReader(micro_db).get_cvd_window("BTCUSDT", int(now_ts), window_ms=3_600_000)
            if cvd_60m.get("fresh"):
                cvd_usd = float(cvd_60m.get("cvd_usd") or 0.0)
        try:
            cls_res = self._btc_regime_classifier.classify_from_df(
                h1_df,
                symbol="BTCUSDT",
                df_15m=m15_df,
                btc_cvd_60m_usd=cvd_usd,
                now_ts_ms=int(now_ts),
            )
            reg_val = getattr(cls_res, "regime", None)
            if isinstance(reg_val, str) and reg_val.strip():
                self._last_btc_regime = reg_val.strip()
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"Aviso ao persistir regime BTCUSDT: {exc}")

    def _count_open_same_dir_majors(
        self,
        direction: str,
        strategy_type: str = "DIRECTIONAL",
        symbols: Optional[Sequence[str]] = None,
    ) -> int:
        """Conta posições abertas na mesma direção e estratégia dentro do conjunto de símbolos (trava de correlação)."""
        target_side = "LONG" if direction == "BUY" else "SHORT"
        sym_set = set(symbols) if symbols is not None else set(self.core_symbols)
        return sum(
            1 for p in self.engine.positions.values()
            if p.status == "OPEN"
            and p.symbol in sym_set
            and p.strategy_type == strategy_type
            and p.side == target_side
        )

    def _compute_swing_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Features com warmup explícito: descarta as linhas em que sma_200 ainda não existia
        (o fillna(0.0) de drop_na=False as marca com 0.0). Evita o dropna global de
        compute_all_features(drop_na=True), que zera TODO o DataFrame em tendências
        monotônicas (colunas de estrutura nearest_ssl/bsl ficam NaN em toda a janela).
        """
        feat = self.fe.compute_all_features(df, drop_na=False)
        if feat.empty or "sma_200" not in feat.columns:
            return pd.DataFrame()
        valid = np.isfinite(feat["sma_200"].astype(float)) & (feat["sma_200"].astype(float) > 0.0)
        return feat[valid].reset_index(drop=True)

    @staticmethod
    def _has_valid_swing_context(df_feat: pd.DataFrame) -> bool:
        """True se a última linha tem sma_200 finita e > 0 (sem fallback 0.0 de séries curtas)."""
        if df_feat is None or df_feat.empty or "sma_200" not in df_feat.columns:
            return False
        v = df_feat["sma_200"].iloc[-1]
        return bool(np.isfinite(v) and float(v) > 0.0)

    async def _refresh_funding_cache(self, symbols: List[str], now_ts: int) -> None:
        """P5: garante uma taxa de funding recente (<= 8h) no cache. Só vai à rede se ela ainda não estiver
        no SQLite (no máx. 1 tentativa por símbolo/liquidação); falha de rede -> o engine usa o fallback documentado."""
        last_settle = (now_ts // FUNDING_INTERVAL_MS) * FUNDING_INTERVAL_MS
        for sym in symbols:
            if self._funding_refresh_done.get(sym) == last_settle or self.engine.has_funding_rate(sym, now_ts):
                continue
            self._funding_refresh_done[sym] = last_settle
            try:
                await self.loader.get_funding_history(sym, limit=FUNDING_REFRESH_LIMIT, exchange="binance")
            except Exception as e:
                logger.debug(f"Aviso ao atualizar funding de {sym}: {e}")

    async def update_active_positions(self) -> None:
        """Atualiza posições abertas.

        Paridade com o backtest: SL/TP/trailing/funding/timeout só avançam com barras FECHADAS (a barra em
        formação é descartada e processada quando fechar, em ordem, sem repetir barras já vistas). O preço da barra
        em formação apenas marca a mercado (`mark_to_market`, UI) - nenhum gatilho. Após reinício, só são
        reprocessadas barras posteriores à entrada (as anteriores são pré-entrada para o engine).
        """
        open_positions = list(self.engine.positions.values())
        if not open_positions:
            return

        symbols_to_update = list({p.symbol for p in open_positions if p.status == "OPEN"})
        now_ts = int(time.time() * 1000)
        await self._refresh_funding_cache(symbols_to_update, now_ts)

        async def _update_symbol(sym: str) -> None:
            try:
                open_sym_positions = [p for p in self.engine.positions.values() if p.symbol == sym and p.status == "OPEN"]
                if not open_sym_positions:
                    return
                # Usa 5m para verificação de ordens (grid comum de 5m para GP 5m, SCALP 15m e DIRECTIONAL 1h)
                pref_tf = "5m"
                tf_ms = 5 * 60 * 1000

                df = await self.loader.get_candles(sym, pref_tf, limit=10, exchange="binance")
                if df.empty:
                    df = await self.loader.get_candles(sym, pref_tf, limit=10, exchange="bitget")
                if df.empty:
                    df = await self.loader.get_candles(sym, "15m", limit=5, exchange="binance")
                    tf_ms = 15 * 60 * 1000
                if df.empty:
                    return
                closed = self._drop_forming_candle(df, tf_ms, now_ts)
                if len(closed) >= 2 and tf_ms > 0:
                    ts_vals = [int(x) for x in closed["timestamp"].tolist()]
                    on_tf_grid = (
                        (len(ts_vals) >= 3 and (ts_vals[-1] - ts_vals[-2]) <= 2 * tf_ms)
                        or abs(now_ts - ts_vals[-1]) <= 3 * tf_ms
                    )
                    if on_tf_grid:
                        cut_idx = 0
                        for idx in range(len(ts_vals) - 1, 0, -1):
                            if (ts_vals[idx] - ts_vals[idx - 1]) > 12 * tf_ms:
                                cut_idx = idx
                                break
                        if cut_idx > 0:
                            closed = closed.iloc[cut_idx:]
                min_floor_ts = min(
                    (
                        max(int(self.engine._ts_ms(p.entry_timestamp)), int(getattr(p, "last_event_ts_ms", 0.0) or 0))
                        for p in open_sym_positions
                    ),
                    default=0,
                )
                last_seen = max(self._last_tick_bar_ts.get(sym, 0), min_floor_ts - 1)
                for _, bar in closed.iterrows():
                    bts = int(bar["timestamp"])
                    if bts <= last_seen or bts < min_floor_ts:
                        continue
                    triggered = self.engine.update_market_tick(
                        symbol=sym, high=float(bar["high"]), low=float(bar["low"]), close=float(bar["close"]),
                        timestamp=bts, open_price=float(bar["open"]), allow_swing_4h_ratchet=False,
                    )
                    self._last_tick_bar_ts[sym] = last_seen = bts
                    for t in triggered:
                        logger.info(f"[{sym}] GATILHO SIMULADO: {t.action} @ ${t.price:,.2f} | PnL: ${t.pnl:+.2f}")
                # vela em formação: só marca a mercado (UI), sem gatilhos
                if len(closed) < len(df):
                    self.engine.mark_to_market(sym, float(df.iloc[-1]["close"]))
            except Exception as e:
                logger.debug(f"Aviso ao atualizar posições para {sym}: {e}")

        await asyncio.gather(*[_update_symbol(s) for s in symbols_to_update], return_exceptions=True)

    def check_flow_early_cuts(
        self,
        now_ms: Optional[int] = None,
        prices: Optional[Dict[str, float]] = None,
    ) -> List[Any]:
        """Avalia posições abertas para corte antecipado causal por inversão de fluxo (P2)."""
        if not self.enable_flow_early_cut and not self.enable_flow_early_cut_shadow_log:
            return []
        eff_now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        micro_db = self._micro_db_path()
        self.flow_early_cut_mgr.micro_db_path = micro_db

        with self.engine._lock:
            # Snapshot scalar fields inside the engine lock so worker-thread evaluation
            # never reads mutated PaperPosition attributes concurrently outside the lock.
            pos_snapshots = [
                {
                    "position_id": str(p.position_id),
                    "symbol": str(p.symbol).upper(),
                    "side": str(p.side),
                    "entry_price": float(p.entry_price),
                    "current_price": float(p.current_price or 0.0),
                    "stop_loss": float(p.stop_loss),
                    "entry_atr": float(p.entry_atr or 0.0),
                    "tp1_hit": bool(p.tp1_hit),
                    "highest_price": float(p.highest_price or 0.0),
                    "lowest_price": float(p.lowest_price or 0.0),
                    "entry_timestamp": int(p.entry_timestamp),
                    "strategy_type": str(getattr(p, "strategy_type", "") or ""),
                }
                for p in self.engine.positions.values()
                if p.status == "OPEN" and p.side in ("LONG", "SHORT")
            ]
        self.flow_early_cut_mgr.prune_closed([s["position_id"] for s in pos_snapshots])
        if not pos_snapshots:
            return []

        micro_reader = MicrostructureReader(micro_db)
        closed_trades: List[Any] = []
        price_map = {str(k).upper(): float(v) for k, v in (prices or {}).items() if v is not None}

        for snap in pos_snapshots:
            pos_id = snap["position_id"]
            sym = snap["symbol"]
            side = snap["side"]
            entry_price = snap["entry_price"]
            cur_price = snap["current_price"]
            stop_loss = snap["stop_loss"]
            entry_atr = snap["entry_atr"]
            tp1_hit = snap["tp1_hit"]
            highest_price = snap["highest_price"]
            lowest_price = snap["lowest_price"]
            entry_timestamp = snap["entry_timestamp"]
            strategy_type = snap["strategy_type"]

            px: Optional[float] = price_map.get(sym)
            if px is None or not math.isfinite(px) or px <= 0.0:
                px = self.rt_tracker.peek(sym, max_age_s=60.0)
            if px is None or not math.isfinite(px) or px <= 0.0:
                book = micro_reader.get_fresh_book(sym, now_ms=eff_now_ms, max_age_s=BOOK_MAX_AGE_S)
                if isinstance(book, dict) and book.get("mid") is not None:
                    try:
                        fmid = float(book["mid"])
                        if math.isfinite(fmid) and fmid > 0.0:
                            px = fmid
                    except (TypeError, ValueError):
                        px = None
            if px is None or not math.isfinite(px) or px <= 0.0:
                if cur_price and math.isfinite(cur_price) and cur_price > 0.0:
                    px = cur_price
                else:
                    continue

            initial_sl = stop_loss
            if (
                entry_price > 0.0
                and entry_atr > 0.0
                and (tp1_hit or abs(initial_sl - entry_price) / entry_price < 0.002)
            ):
                prof = STRATEGY_PROFILES.get(strategy_type)
                sl_mult = float(prof.sl_atr_mult) if prof is not None else 1.5
                initial_sl = (
                    entry_price - sl_mult * entry_atr
                    if side == "LONG"
                    else entry_price + sl_mult * entry_atr
                )

            risk_dist = abs(entry_price - initial_sl)
            mfe_r = 0.0
            if risk_dist > 0.0:
                if side == "LONG":
                    best_px = max(highest_price or entry_price, px, entry_price)
                    mfe_r = (best_px - entry_price) / risk_dist
                else:
                    low_ref = lowest_price if (lowest_price and lowest_price > 0.0) else entry_price
                    best_px = min(low_ref, px, entry_price)
                    mfe_r = (entry_price - best_px) / risk_dist

            decision = self.flow_early_cut_mgr.evaluate_position(
                position_id=pos_id,
                symbol=sym,
                side=side,
                entry_price=entry_price,
                initial_stop_loss=initial_sl,
                current_price=float(px),
                entry_ts_ms=entry_timestamp,
                now_ms=eff_now_ms,
                tp1_hit=tp1_hit,
                mfe_r=mfe_r,
                strategy_type=strategy_type,
            )
            if decision.should_cut:
                if self.enable_flow_early_cut:
                    trade = self.engine.close_position(
                        pos_id,
                        float(px),
                        eff_now_ms,
                        reason=FLOW_INVERSION_REASON,
                    )
                    if trade is not None:
                        self.flow_early_cut_mgr.clear_position(pos_id)
                        closed_trades.append(trade)
                        logger.info(
                            f"[ACTIVE_MGMT] [{sym}] {FLOW_INVERSION_REASON} @ ${trade.price:,.4f} | "
                            f"r={decision.r_cur:+.2f}R | ticks={decision.consecutive_ticks} | PnL: ${trade.pnl:+.2f}"
                        )
                elif self.enable_flow_early_cut_shadow_log:
                    state_map = getattr(self.flow_early_cut_mgr, "_state", None)
                    pos_state = state_map.get(pos_id) if isinstance(state_map, dict) else None
                    snap_ts_ms = (
                        int(pos_state.get("last_tick_ms", eff_now_ms))
                        if isinstance(pos_state, dict)
                        else eff_now_ms
                    )
                    shadow_key = (pos_id, snap_ts_ms)
                    if shadow_key not in self._flow_early_cut_shadow_logged:
                        if len(self._flow_early_cut_shadow_logged) > 500:
                            cutoff_ts = eff_now_ms - 86_400_000
                            self._flow_early_cut_shadow_logged = {
                                k for k in self._flow_early_cut_shadow_logged if k[1] >= cutoff_ts
                            }
                            if len(self._flow_early_cut_shadow_logged) > 500:
                                self._flow_early_cut_shadow_logged = set(
                                    sorted(self._flow_early_cut_shadow_logged, key=lambda item: item[1])[-250:]
                                )
                        self._flow_early_cut_shadow_logged.add(shadow_key)
                        logger.info(
                            f"[SHADOW FLOW_EARLY_CUT] [{sym}] {FLOW_INVERSION_REASON} (shadow only, no close) "
                            f"@ ${float(px):,.4f} | r={decision.r_cur:+.2f}R | ticks={decision.consecutive_ticks} | "
                            f"details={getattr(decision, 'details', '')}"
                        )

        with self.engine._lock:
            still_open = [p.position_id for p in self.engine.positions.values() if p.status == "OPEN"]
        self.flow_early_cut_mgr.prune_closed(still_open)
        return closed_trades

    async def _realtime_position_monitor_loop(self) -> None:
        """Monitora posições abertas em tempo real (1.0s) via WebSocket aggTrade + fallback REST leve."""
        last_funding_check_s: Dict[str, float] = {}
        last_flow_cut_check_s: float = 0.0
        try:
            while self.is_running:
                t0 = time.monotonic()
                try:
                    with self.engine._lock:
                        open_syms = sorted({
                            p.symbol.upper()
                            for p in self.engine.positions.values()
                            if p.status == "OPEN" and p.side in ("LONG", "SHORT")
                        })
                    await asyncio.to_thread(self.rt_tracker.sync_symbols, open_syms)
                    if open_syms:
                        now_mono = time.monotonic()
                        now_ms = int(time.time() * 1000)
                        due_funding = [
                            s for s in open_syms
                            if (now_mono - last_funding_check_s.get(s, 0.0)) >= 300.0
                        ]
                        if due_funding:
                            for s in due_funding:
                                last_funding_check_s[s] = now_mono
                            await self._refresh_funding_cache(due_funding, now_ms)
                        for s in list(last_funding_check_s):
                            if s not in open_syms:
                                last_funding_check_s.pop(s, None)

                        drained: Dict[str, Optional[Tuple[float, float, float, int]]] = {
                            sym: self.rt_tracker.drain(sym, max_age_s=5.0) for sym in open_syms
                        }
                        missing_syms = [sym for sym, d in drained.items() if d is None]
                        if missing_syms:
                            rest_results = await asyncio.gather(
                                *(asyncio.to_thread(self.rt_tracker.fetch_rest_price, s, 2.0) for s in missing_syms),
                                return_exceptions=True,
                            )
                            for sym, res in zip(missing_syms, rest_results):
                                if isinstance(res, tuple) and len(res) == 2 and res[0] > 0.0:
                                    px, ts = res
                                    drained[sym] = (px, px, px, ts)

                        for sym in open_syms:
                            tick = drained.get(sym)
                            if tick is None:
                                continue
                            last_px, high_px, low_px, ts_ms = tick
                            triggered = self.engine.update_realtime_price(
                                symbol=sym,
                                price=last_px,
                                timestamp=ts_ms,
                                high=high_px,
                                low=low_px,
                            )
                            for t in triggered:
                                logger.info(
                                    f"[REALTIME] GATILHO SIMULADO: [{sym}] {t.action} "
                                    f"@ ${t.price:,.4f} | PnL: ${t.pnl:+.2f}"
                                )
                        if (self.enable_flow_early_cut or self.enable_flow_early_cut_shadow_log) and (now_mono - last_flow_cut_check_s) >= 60.0:
                            last_flow_cut_check_s = now_mono
                            live_prices = {
                                s: drained[s][0]
                                for s in open_syms
                                if drained.get(s) is not None and drained[s][0] > 0.0
                            }
                            await asyncio.to_thread(self.check_flow_early_cuts, now_ms, live_prices)
                    else:
                        last_funding_check_s.clear()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.debug(f"Aviso no monitor real-time de posições: {exc}")

                elapsed = time.monotonic() - t0
                await asyncio.sleep(max(0.05, 1.0 - elapsed))
        except asyncio.CancelledError:
            pass
        finally:
            await asyncio.to_thread(self.rt_tracker.stop)

    # ------------------------------------------------------------------
    # GOLDEN_POT v2 - helpers (ADDENDUM E5)
    # ------------------------------------------------------------------
    @staticmethod
    def _gp_base_asset(symbol: str) -> str:
        return GoldenPotAgent.extract_base_asset(symbol)

    @classmethod
    def is_gp_excluded_symbol(cls, symbol: str) -> bool:
        """True para perps de ações/ETFs tokenizados (lista GP_EXCLUDED_BASE_ASSETS)."""
        return cls._gp_base_asset(symbol) in GP_EXCLUDED_BASE_ASSETS

    def _is_gp_symbol_excluded(self, symbol: str) -> bool:
        """True se o símbolo está na lista estática ou no cache dinâmico não-cripto do scanner."""
        return bool(
            self.is_gp_excluded_symbol(symbol)
            or getattr(self.scanner, "is_non_crypto_symbol", lambda _: False)(symbol)
        )

    @staticmethod
    def _regime_aligned(direction: str, latest: pd.Series) -> Optional[bool]:
        """True se a entrada é a favor da tendência (close vs sma_200); None se indisponível."""
        try:
            close, sma = float(latest["close"]), float(latest["sma_200"])
        except (KeyError, TypeError, ValueError):
            return None
        if not (np.isfinite(close) and np.isfinite(sma)) or sma <= 0.0:
            return None
        return (close >= sma) if direction == "BUY" else (close <= sma)

    def _entered_bar(self, prefix: str, bar_id: int, max_per_bar: int, bar_ms: int = GP_BAR_MS) -> bool:
        """True se já houve `max_per_bar` entradas com ação `prefix` nesta vela (delegado ao PaperTradingEngine)."""
        return self.engine.has_entered_bar(prefix, bar_id, max_per_bar, bar_ms)

    def _in_cooldown(
        self,
        symbol: str,
        bar_id: int,
        cooldown_bars: int,
        bar_ms: int = GP_BAR_MS,
        strategy_type: Optional[str] = None,
    ) -> bool:
        """True se o símbolo (na estratégia informada) teve fechamento total há < cooldown_bars velas."""
        return self.engine.is_in_cooldown(symbol, bar_id, cooldown_bars, bar_ms, strategy_type=strategy_type)

    def _gp_entered_bar(self, bar_id: int) -> bool:
        return self._entered_bar("OPEN_GOLDEN_POT_", bar_id, GP_MAX_ENTRIES_PER_BAR, GP_BAR_MS)

    def _gp_in_cooldown(self, symbol: str, bar_id: int) -> bool:
        return self._in_cooldown(symbol, bar_id, GP_COOLDOWN_BARS, GP_BAR_MS, strategy_type="GOLDEN_POT")

    def _scalp_entered_bar(self, bar_id: int) -> bool:
        return self._entered_bar("OPEN_SCALP_", bar_id, SCALP_MAX_ENTRIES_PER_BAR, SCALP_BAR_MS)

    def _has_consecutive_stops(
        self,
        symbol: str,
        min_streak: int = 2,
        strategy_type: Optional[str] = None,
    ) -> bool:
        """True se os últimos `min_streak` fechamentos totais do símbolo (da estratégia) foram STOP_LOSS."""
        closing_actions = []
        for t in self.engine.trade_history:
            if t.symbol != symbol or t.action.startswith("OPEN_") or t.action in NON_CLOSING_TRADE_ACTIONS:
                continue
            if strategy_type is not None:
                t_strat = self.engine.get_trade_strategy_type(t)
                if t_strat is not None and t_strat != strategy_type:
                    continue
            closing_actions.append(t.action)
        if len(closing_actions) < min_streak:
            return False
        return all(act == "STOP_LOSS" for act in closing_actions[-min_streak:])

    def _scalp_in_cooldown(self, symbol: str, bar_id: int) -> bool:
        bars = (
            SCALP_STREAK_STOP_COOLDOWN_BARS
            if self._has_consecutive_stops(symbol, 2, strategy_type="SCALP")
            else SCALP_COOLDOWN_BARS
        )
        return self._in_cooldown(symbol, bar_id, bars, SCALP_BAR_MS, strategy_type="SCALP")

    def _swing_entered_bar(self, symbol: str, bar_id: int) -> bool:
        """True se o símbolo já realizou entrada DIRECTIONAL nesta vela de 1h (lê ledger persistido)."""
        return any(
            t.symbol == symbol and t.action in ("OPEN_LONG", "OPEN_SHORT")
            and int(PaperTradingEngine._ts_ms(t.timestamp)) // SWING_BAR_MS - 1 == bar_id
            for t in self.engine.trade_history
        )

    def _swing_4h_entered_bar(self, symbol: str, bar_id: int) -> bool:
        """True se o símbolo já realizou entrada SWING_4H nesta vela de 4h (lê ledger persistido)."""
        return any(
            t.symbol == symbol and t.action.startswith("OPEN_SWING_4H_")
            and int(PaperTradingEngine._ts_ms(t.timestamp)) // SWING_4H_BAR_MS - 1 == bar_id
            for t in self.engine.trade_history
        )

    def _swing_in_cooldown(self, symbol: str, bar_id: int) -> bool:
        """True se o símbolo teve fechamento total DIRECTIONAL nos últimos SWING_COOLDOWN_BARS (1h, ou 2h após 2 stops)."""
        bars = (
            SWING_STREAK_STOP_COOLDOWN_BARS
            if self._has_consecutive_stops(symbol, 2, strategy_type="DIRECTIONAL")
            else 1
        )
        return self._in_cooldown(symbol, bar_id, bars, SWING_BAR_MS, strategy_type="DIRECTIONAL")

    def _update_last_tick_bar_ts_on_open(self, sym: str, pos: Any) -> None:
        """Evita pular velas fechadas de uma posição aberta mais antiga quando outra estratégia entra no mesmo par."""
        if any(
            p.symbol == sym and p.status == "OPEN" and p.position_id != pos.position_id
            for p in self.engine.positions.values()
        ):
            return
        entry_ms = int(PaperTradingEngine._ts_ms(pos.entry_timestamp))
        self._last_tick_bar_ts[sym] = max(self._last_tick_bar_ts.get(sym, 0), entry_ms - 1)

    def _load_last_ml_retrain_check_s(self) -> float:
        """Carrega o timestamp (epoch s) do último ciclo diário de verificação/retreino ML."""
        db_path = getattr(self.engine, "db_path", None)
        if not db_path or not os.path.exists(db_path):
            return 0.0
        try:
            with _db_connect(db_path, timeout=5.0) as con:
                row = con.execute(
                    "SELECT value FROM simulation_settings WHERE key = 'last_ml_retrain_check_s'"
                ).fetchone()
            if row and row[0] is not None:
                val = float(row[0])
                if np.isfinite(val) and val > 0.0:
                    return val
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"Aviso ao carregar last_ml_retrain_check_s: {exc}")
        return 0.0

    def _save_last_ml_retrain_check_s(self, ts_s: float) -> None:
        """Persiste o timestamp (epoch s) do último ciclo de ML em simulation_settings."""
        db_path = getattr(self.engine, "db_path", None)
        if not db_path:
            return
        try:
            with _db_connect(db_path, timeout=5.0) as con:
                con.execute(
                    """
                    INSERT INTO simulation_settings (key, value, updated_at)
                    VALUES ('last_ml_retrain_check_s', ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = CURRENT_TIMESTAMP
                    """,
                    (str(float(ts_s)),),
                )
                con.commit()
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"Aviso ao salvar last_ml_retrain_check_s: {exc}")

    @staticmethod
    def gp_falling_knife_blocked(direction: str, df_feat: pd.DataFrame) -> Optional[str]:
        """Filtro de regime / faca-caindo (legado do GP v2 de fade; NÃO é mais aplicado no gatilho de momentum v3).

        Tendência forte contra a entrada = (close vs sma_200) E (RSI extremo OU movimento > GP_KNIFE_ATR_MOVE
        ATRs na última hora). Nesse caso só entra com confirmação de reversão (vela fechada a favor
        e RSI virando); caso contrário bloqueia. Simétrico para SHORT.
        """
        if len(df_feat) < GP_KNIFE_LOOKBACK_BARS + 2:
            return "histórico insuficiente para filtro de regime"
        last, prev = df_feat.iloc[-1], df_feat.iloc[-2]
        close, sma = float(last["close"]), float(last["sma_200"])
        rsi, rsi_prev = float(last.get("rsi_14", 50.0)), float(prev.get("rsi_14", 50.0))
        atr = max(float(last.get("atr_14", 0.0)), 1e-12)
        move_atr = (close - float(df_feat["close"].iloc[-1 - GP_KNIFE_LOOKBACK_BARS])) / atr
        if direction == "BUY":
            strong = close < sma and (rsi < GP_KNIFE_RSI_LOW or move_atr < -GP_KNIFE_ATR_MOVE)
            confirmed = close > float(last["open"]) and rsi > rsi_prev
        else:
            strong = close > sma and (rsi > GP_KNIFE_RSI_HIGH or move_atr > GP_KNIFE_ATR_MOVE)
            confirmed = close < float(last["open"]) and rsi < rsi_prev
        if strong and not confirmed:
            return f"faca caindo: tendência forte contra {direction} (RSI {rsi:.1f}, mov {move_atr:+.1f} ATR) sem reversão"
        return None

    @staticmethod
    def gp_momentum_trigger(df_feat: pd.DataFrame) -> Optional[Tuple[str, str]]:
        """Gatilho GP v3 (ADDENDUM E7): MOMENTUM com VOLATILIDADE EXTRAORDINÁRIA na última vela FECHADA.

        Todas as condições (constantes GP_*), na direção do momentum:
          1. expansão de volatilidade: ATR atual / mediana(ATR das GP_ATR_MEDIAN_BARS barras anteriores) >= GP_VOL_EXPANSION_MIN;
          2. range da vela >= GP_RANGE_ATR_MIN x ATR;
          3. volume_zscore_20 >= GP_VOLUME_Z_MIN;
          4. fechamento perto da extrema na direção (posição na vela >= GP_CLOSE_EXTREME_MIN p/ BUY, <= 1-x p/ SELL)
             e vela na direção (close > open p/ BUY);
          5. rompimento: close > máxima (BUY) / < mínima (SELL) das GP_BREAKOUT_BARS barras ANTERIORES.
        Retorna (direção, justificativa) ou None. Usa só barras fechadas; janelas excluem a barra atual (sem lookahead).
        Mean-reversion (VWAP/RSI extremos contra o preço) NÃO dispara.
        """
        need = max(GP_ATR_MEDIAN_BARS, GP_BREAKOUT_BARS) + 1
        if df_feat is None or len(df_feat) < need or "atr_14" not in df_feat.columns:
            return None
        last = df_feat.iloc[-1]
        try:
            o, h, l, c = (float(last["open"]), float(last["high"]), float(last["low"]), float(last["close"]))
            atr = float(last["atr_14"])
            vol_z = float(last.get("volume_zscore_20", 0.0))
        except (KeyError, TypeError, ValueError):
            return None
        if not all(np.isfinite(x) for x in (o, h, l, c, atr, vol_z)) or atr <= 0.0 or h <= l:
            return None
        prev_atr = df_feat["atr_14"].astype(float).iloc[-1 - GP_ATR_MEDIAN_BARS:-1]
        med_atr = float(prev_atr[prev_atr > 0].median()) if (prev_atr > 0).any() else 0.0
        if med_atr <= 0.0 or not np.isfinite(med_atr):
            return None
        expansion = atr / med_atr
        rng_atr = (h - l) / atr
        if expansion < GP_VOL_EXPANSION_MIN or rng_atr < GP_RANGE_ATR_MIN or vol_z < GP_VOLUME_Z_MIN:
            return None
        close_pos = (c - l) / (h - l)
        prev = df_feat.iloc[-1 - GP_BREAKOUT_BARS:-1]
        prior_high, prior_low = float(prev["high"].max()), float(prev["low"].min())
        direction: Optional[str] = None
        if c > o and close_pos >= GP_CLOSE_EXTREME_MIN and c > prior_high:
            direction = "BUY"
        elif c < o and close_pos <= 1.0 - GP_CLOSE_EXTREME_MIN and c < prior_low:
            direction = "SELL"
        if direction is None:
            return None
        extra = []
        if direction == "BUY" and int(last.get("liquidity_sweep_bull", 0)) == 1:
            extra.append("confluência: sweep de fundo")
        if direction == "SELL" and int(last.get("liquidity_sweep_bear", 0)) == 1:
            extra.append("confluência: sweep de topo")
        if direction == "BUY" and int(last.get("at_bullish_poi", 0)) == 1:
            extra.append("confluência: POI de alta")
        if direction == "SELL" and int(last.get("at_bearish_poi", 0)) == 1:
            extra.append("confluência: POI de baixa")
        why = (f"momentum {direction}: ATR {expansion:.2f}x mediana | range {rng_atr:.2f} ATR | VolZ {vol_z:+.1f} | "
               f"fecha {close_pos:.0%} da vela | rompe {GP_BREAKOUT_BARS} barras")
        return direction, why + (f" | {', '.join(extra)}" if extra else "")

    @staticmethod
    def _gp_check_climax_exhaustion(df_feat: pd.DataFrame, direction: str, atr: float) -> Tuple[bool, str]:
        """
        Bloqueia entradas na exaustão de clímax (evita vender o fundo em dumps esticados ou comprar o topo).
        Critérios:
        - RSI(14) sobre-estendido extremo (< GP_CLIMAX_RSI_OVERSOLD para SELL, > GP_CLIMAX_RSI_OVERBOUGHT para BUY).
        - Ou variação acumulada das últimas 3 barras fechadas > GP_CLIMAX_MAX_ATR_MOVE e RSI em estiramento (< 30 para SELL, > 70 para BUY).
        """
        if df_feat is None or len(df_feat) < 4 or atr <= 0.0:
            return False, ""
        last = df_feat.iloc[-1]
        c = float(last["close"])
        c_3ago = float(df_feat["close"].iloc[-4])
        c_4ago = float(df_feat["close"].iloc[-5]) if len(df_feat) >= 5 else c_3ago
        cum_3 = (c - c_3ago) / atr
        cum_4 = (c - c_4ago) / atr
        cum_move_atr = cum_3 if abs(cum_3) >= abs(cum_4) else cum_4
        rsi = float(last.get("rsi_14", last.get("rsi", 50.0)))

        if direction == "SELL":
            if rsi < GP_CLIMAX_RSI_OVERSOLD:
                return True, f"RSI sobre-vendido extremo ({rsi:.1f} < {GP_CLIMAX_RSI_OVERSOLD})"
            if cum_move_atr < -GP_CLIMAX_MAX_ATR_MOVE and rsi < 32.0:
                return True, f"queda acumulada extrema em 3-4 barras ({cum_move_atr:.1f}x ATR com RSI={rsi:.1f})"
        elif direction == "BUY":
            if rsi > GP_CLIMAX_RSI_OVERBOUGHT:
                return True, f"RSI sobre-comprado extremo ({rsi:.1f} > {GP_CLIMAX_RSI_OVERBOUGHT})"
            if cum_move_atr > GP_CLIMAX_MAX_ATR_MOVE and rsi > 68.0:
                return True, f"alta acumulada extrema em 3-4 barras (+{cum_move_atr:.1f}x ATR com RSI={rsi:.1f})"
        return False, ""

    @staticmethod
    def _drop_forming_candle(df: pd.DataFrame, bar_ms: int, now_ts: int) -> pd.DataFrame:
        """Descarta a última vela se ainda em formação (timestamp = abertura; fecha em ts + bar_ms)."""
        if df is not None and len(df) > 0 and int(df["timestamp"].iloc[-1]) + bar_ms > now_ts:
            return df.iloc[:-1]
        return df

    async def _fetch_closed_candles(
        self, sym: str, tf: str, bar_ms: int, limit: int, now_ts: int, min_warmup: int = 200
    ) -> Optional[pd.DataFrame]:
        df = await self.loader.get_candles(sym, tf, limit=limit, exchange="binance")
        if len(df) < min_warmup:
            df = await self.loader.get_candles(sym, tf, limit=limit, exchange="bitget")
        if len(df) < min_warmup:
            return None
        # Somente velas FECHADAS: descarta a última se ainda em formação (timestamp = abertura)
        df = self._drop_forming_candle(df, bar_ms, now_ts)
        return df if len(df) >= min_warmup else None

    async def _fetch_closed_candles_15m(self, sym: str, now_ts: int) -> Optional[pd.DataFrame]:
        return await self._fetch_closed_candles(sym, "15m", 15 * 60 * 1000, GP_CANDLE_LIMIT, now_ts, min_warmup=GP_MIN_WARMUP_CANDLES)

    async def _gp_fetch_closed_candles(self, sym: str, now_ts: int) -> Optional[pd.DataFrame]:
        df = await self._fetch_closed_candles(sym, GP_TIMEFRAME, GP_BAR_MS, GP_CANDLE_LIMIT, now_ts, min_warmup=GP_MIN_WARMUP_CANDLES)
        if df is not None and self.stale_bar_max_age_ms > 0 and len(df) > 0:
            last_ts_bn = int(df["timestamp"].iloc[-1])
            expected_last_closed_ts = ((int(now_ts) // GP_BAR_MS) - 1) * GP_BAR_MS
            if last_ts_bn < expected_last_closed_ts and (now_ts - (last_ts_bn + GP_BAR_MS)) > self.stale_bar_max_age_ms:
                df_bg = await self.loader.get_candles(sym, GP_TIMEFRAME, limit=GP_CANDLE_LIMIT, exchange="bitget")
                if df_bg is not None and len(df_bg) >= GP_MIN_WARMUP_CANDLES:
                    df_bg = self._drop_forming_candle(df_bg, GP_BAR_MS, now_ts)
                    if len(df_bg) >= GP_MIN_WARMUP_CANDLES and int(df_bg["timestamp"].iloc[-1]) > last_ts_bn:
                        return df_bg
        return df

    async def _scalp_fetch_closed_candles(self, sym: str, now_ts: int) -> Optional[pd.DataFrame]:
        # Suporta mocks em testes que definem _fetch_closed_candles_15m
        if getattr(self, "_fetch_closed_candles_15m", None) and getattr(self._fetch_closed_candles_15m, "__func__", None) != PaperTradingDaemon._fetch_closed_candles_15m:
            return await self._fetch_closed_candles_15m(sym, now_ts)
        return await self._fetch_closed_candles(sym, SCALP_TIMEFRAME, SCALP_BAR_MS, SCALP_CANDLE_LIMIT, now_ts, min_warmup=SCALP_MIN_WARMUP_CANDLES)

    # ---- Funil de sinais (telemetria pura; falha nunca interrompe o trading) ----
    def _fi(self, strategy: str, sym: str, bar_ts: int, stage: str) -> None:
        try:
            self.engine.funnel_inc(strategy, sym, bar_ts, stage)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"funil: falha ao contar {stage}: {e}")

    def _fr(self, strategy: str, sym: str, bar_ts: int, reason: str) -> None:
        try:
            self.engine.funnel_reject(strategy, sym, bar_ts, reason)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"funil: falha ao contar reject:{reason}: {e}")

    @staticmethod
    def _nominal_bar(now_ts: int, bar_ms: int) -> int:
        """Barra nominal (abertura da vela corrente) p/ rejeições anteriores ao fetch de candles."""
        return (int(now_ts) // bar_ms) * bar_ms

    def _fr_open(self, strategy: str, sym: str, bar_ts: int) -> None:
        """Após execute_* retornar None: motivo real registrado pelo engine (quota/margin/breaker/veto/other)."""
        self._fr(strategy, sym, bar_ts, str(getattr(self.engine, "last_open_reject", "other")))

    @staticmethod
    def _hypothetical_sl_tp(
        strategy_type: str,
        direction: str,
        close: float,
        atr: float,
        *,
        sl_override: Optional[float] = None,
        tp_override: Optional[float] = None,
    ) -> Tuple[Optional[float], Optional[float]]:
        eff_atr = atr if (math.isfinite(atr) and atr > 0.0) else close * 0.008
        prof = STRATEGY_PROFILES.get(strategy_type)
        sgn = 1.0 if str(direction).upper() in ("BUY", "LONG") else -1.0
        sl_val = sl_override if (sl_override is not None and math.isfinite(sl_override) and sl_override > 0.0) else None
        tp_val = tp_override if (tp_override is not None and math.isfinite(tp_override) and tp_override > 0.0) else None
        if sl_val is None and prof is not None:
            cand_sl = close - sgn * prof.sl_atr_mult * eff_atr
            sl_val = cand_sl if cand_sl > 0.0 else None
        if tp_val is None and prof is not None and prof.tp1_atr_mult > 0.0:
            cand_tp = close + sgn * prof.tp1_atr_mult * eff_atr
            tp_val = cand_tp if cand_tp > 0.0 else None
        return sl_val, tp_val

    @staticmethod
    def _signal_cf_meta(
        obj: Any,
        fallback_regime: Optional[str] = None,
    ) -> Tuple[Optional[str], Optional[List[Any]]]:
        """Extracts `(regime, contributing_agents/agent_signals)` from a `TradeSignal` object or dict."""
        if obj is None:
            return (str(fallback_regime).strip() if fallback_regime else None), None
        if isinstance(obj, dict):
            votes = obj.get("contributing_agents") or obj.get("agent_signals")
            metrics = obj.get("metrics")
            reg = obj.get("regime") or (metrics.get("regime") if isinstance(metrics, dict) else None) or fallback_regime
        else:
            votes = getattr(obj, "contributing_agents", None) or getattr(obj, "agent_signals", None)
            metrics = getattr(obj, "metrics", None)
            reg = getattr(obj, "regime", None) or (metrics.get("regime") if isinstance(metrics, dict) else None) or fallback_regime
        votes_list = list(votes) if isinstance(votes, (list, tuple)) and len(votes) > 0 else None
        reg_str = str(reg).strip() if (reg is not None and str(reg).strip()) else None
        return reg_str, votes_list

    @staticmethod
    def _infer_candidate_side(
        dir_sig: Dict[str, Any],
        raw_votes: Optional[List[Any]],
    ) -> Optional[str]:
        """Recovers intended directional side when `SignalGenerator.generate` sets `direction='HOLD'` on veto/disagree."""
        sig_dir = str(dir_sig.get("direction") or "").strip().upper()
        if sig_dir in ("BUY", "SELL"):
            return sig_dir
        rationale = str(dir_sig.get("rationale") or "")
        if "(Fase 2 - BUY)" in rationale:
            return "BUY"
        if "(Fase 2 - SELL)" in rationale:
            return "SELL"
        votes = raw_votes or []
        n_buy, n_sell = 0, 0
        for v in votes:
            vd = v.to_dict() if hasattr(v, "to_dict") else (v if isinstance(v, dict) else {})
            ag = str(vd.get("agent_name") or "")
            v_dir = str(vd.get("direction") or "").strip().upper()
            if ag == "TechnicalAgent" and v_dir in ("BUY", "SELL"):
                return v_dir
            if ag != "RiskSentinelAgent":
                if v_dir == "BUY":
                    n_buy += 1
                elif v_dir == "SELL":
                    n_sell += 1
        if n_buy > n_sell:
            return "BUY"
        if n_sell > n_buy:
            return "SELL"
        return None

    def _matched_tape_features(self, sym: str, strategy_type: str) -> Optional[Dict[str, Any]]:
        lt = self.last_tape if isinstance(getattr(self, "last_tape", None), dict) else {}
        if lt.get("symbol") == sym and lt.get("strategy_type") == strategy_type:
            feats = lt.get("features")
            return dict(feats) if isinstance(feats, dict) else None
        return None

    def _resolve_current_regime(self, explicit_regime: Optional[str] = None) -> str:
        """Resolves current BTC market regime from explicit arg or MarketRegimeClassifier state."""
        if explicit_regime is not None:
            exp = str(explicit_regime).strip()
            if exp and exp.upper() != "UNKNOWN":
                return exp
        clf = getattr(self, "_btc_regime_classifier", None)
        candidates = (
            getattr(clf, "last_regime", None),
            getattr(getattr(clf, "_last_classification", None), "regime", None),
            getattr(clf, "_last_persisted_regime", None),
            getattr(self, "_last_btc_regime", None),
        )
        for cand in candidates:
            if cand is not None:
                val = str(cand).strip()
                if val and val.upper() != "UNKNOWN":
                    return val
        return "UNKNOWN"

    def _record_counterfactual_reject(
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
        regime: Optional[str] = None,
        sub_rule: str = "",
        agent_votes: Optional[List[Any]] = None,
        micro_snapshot: Optional[Dict[str, Any]] = None,
        cf_id: Optional[str] = None,
    ) -> Optional[str]:
        """Persists a rejected candidate signal in `CounterfactualLedger` via `engine.learning_tracker`."""
        lt = getattr(self.engine, "learning_tracker", None)
        if lt is None or not hasattr(lt, "record_counterfactual"):
            return None
        side_up = str(side or "").strip().upper()
        if side_up not in ("BUY", "SELL", "LONG", "SHORT"):
            return None
        eff_reg = self._resolve_current_regime(regime)
        eff_sr = str(sub_rule or "").strip()
        if not eff_sr and agent_votes and hasattr(lt, "extract_structural_sub_rule"):
            try:
                eff_sr = str(lt.extract_structural_sub_rule(agent_votes) or "")
            except Exception as exc:  # noqa: BLE001
                logger.debug(f"Aviso ao extrair sub_rule de contrafactual ({symbol}): {exc}")
        try:
            return str(
                lt.record_counterfactual(
                    int(ts_ms),
                    strategy,
                    symbol,
                    side_up,
                    float(ref_price),
                    reject_stage,
                    sl_hyp=sl_hyp,
                    tp_hyp=tp_hyp,
                    regime=eff_reg,
                    sub_rule=eff_sr,
                    agent_votes=agent_votes,
                    micro_snapshot=micro_snapshot,
                    cf_id=cf_id,
                )
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Aviso ao registrar contrafactual ({strategy}/{symbol}/{reject_stage}): {exc}")
            return None

    def _score_counterfactuals_if_due(self, now_ms: Optional[int] = None) -> Optional[Dict[str, int]]:
        """Runs zero-lookahead counterfactual scoring throttled by `COUNTERFACTUAL_SCORE_INTERVAL_S` (900s)."""
        lt = getattr(self.engine, "learning_tracker", None)
        if lt is None or not hasattr(lt, "score_pending_counterfactuals"):
            return None
        eff_now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        interval_ms = int(COUNTERFACTUAL_SCORE_INTERVAL_S * 1000)
        if self._last_cf_score_ms is not None and (eff_now_ms - self._last_cf_score_ms) < interval_ms:
            return None
        self._last_cf_score_ms = eff_now_ms
        try:
            return lt.score_pending_counterfactuals(
                micro_db_path=self._micro_db_path(),
                now_ms=eff_now_ms,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Aviso ao pontuar contrafactuais pendentes: {exc}")
            return None

    def _build_committee_context(
        self, sym: str, latest: pd.Series, df_feat: Optional[pd.DataFrame], decision_ts_ms: int,
        timeframe: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Contexto causal para o comitê. Em produção, enriquece com macro/on-chain/microestrutura e ML v2."""
        if self.enable_live_context_enrichment and self.context_enricher is not None:
            ctx = self.context_enricher.enrich(sym, latest, df_feat, decision_ts_ms, timeframe=timeframe)
            if df_feat is not None and not df_feat.empty:
                try:
                    default_mdl = TechnicalAgent._get_default_model()
                    if is_v3_feature_bundle(default_mdl):
                        tf = timeframe or str(ctx.get("timeframe") or "1h")
                        micro_db = self._micro_db_path()
                        v3_feats = enrich_v3_features_live(
                            sym, df_feat, tf, self.engine.db_path, decision_ts_ms, micro_db_path=micro_db
                        )
                        ctx.update(v3_feats)
                    elif is_v2_feature_bundle(default_mdl):
                        tf = timeframe or str(ctx.get("timeframe") or "1h")
                        micro_db = self._micro_db_path()
                        v2_feats = enrich_v2_features_live(
                            sym, df_feat, tf, self.engine.db_path, decision_ts_ms, micro_db_path=micro_db
                        )
                        ctx.update(v2_feats)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(f"Falha no enriquecimento ML v2/v3 em {sym}: {exc}")
            return ctx
        return latest.to_dict()

    async def _committee_gate(
        self, label: str, sym: str, direction: str, latest: pd.Series, close: float, atr: float, ts: int,
        min_confidence: float, df_feat: Optional[pd.DataFrame] = None, bar_ms: int = 0,
    ) -> Optional[TradeSignal]:
        """PORTA OBRIGATÓRIA (diretriz E7): SCALP e GOLDEN_POT só entram se o comitê completo
        (core.evaluate_market_async = agentes + consenso + veto do RiskSentinel + SignalGenerator) concordar
        na mesma direção, sem veto e com confiança >= mínimo do perfil. Retorna o TradeSignal REAL ou None."""
        self._committee_reject = "other"  # funil: motivo da última recusa do comitê
        self._last_committee_signal = None
        decision_ts = ts + int(bar_ms or 0)
        tf = "5m" if bar_ms == GP_BAR_MS else ("15m" if bar_ms == SCALP_BAR_MS else "1h")
        context = self._build_committee_context(sym, latest, df_feat, decision_ts, timeframe=tf)
        committee = await self.engine.core.evaluate_market_async(
            context=context, symbol=sym, current_price=close, atr=atr, timestamp=ts, use_llm=True,
        )
        self._last_committee_signal = committee
        if committee.is_vetoed:
            logger.info(f"[{sym}] {label} bloqueado: veto do RiskSentinel.")
            self._committee_reject = "veto"
            return None
        if committee.direction != direction:
            logger.info(f"[{sym}] {label} bloqueado: comitê diverge (gatilho {direction} x comitê {committee.direction}).")
            self._committee_reject = "committee_disagree"
            return None
        if committee.confidence < min_confidence:
            logger.info(f"[{sym}] {label} bloqueado: confiança do comitê {committee.confidence:.2f} < {min_confidence}.")
            self._committee_reject = "low_confidence"
            return None
        return committee

    def _flow_gate(
        self, strategy_type: str, sym: str, direction: str, sig: TradeSignal, lev: float, close: float, atr: float,
        bar_ts: Optional[int] = None,
    ) -> bool:
        """GATE DE FLUXO (ADDENDUM E8), aplicado DEPOIS da porta do comitê. O voto do TapeReadingAgent deve ser
        IGUAL à direção do sinal; oposto/HOLD => bloqueia (False); UNAVAILABLE => passa (fail-open) marcado.
        Quando bar_ts é informado, deduplica por (strategy_type, sym, bar_ts) para avaliar/logar no máximo 1 vez
        no fechamento da vela e impedir entradas atrasadas (stale price) minutos depois."""
        if bar_ts is not None:
            cache_key = (strategy_type, sym, int(bar_ts))
            if cache_key in self._flow_gate_bar_cache:
                cached_tape = self._flow_gate_tape_cache.get(cache_key)
                if cached_tape is not None:
                    self.last_tape = dict(cached_tape)
                return self._flow_gate_bar_cache[cache_key]

        now_ms = int(time.time() * 1000)
        try:
            if isinstance(self.tape_agent, TapeReadingAgent):
                tape = self.tape_agent.evaluate(sym, direction, now_ms=now_ms, allow_live_fallback=True)
            else:
                tape = self.tape_agent.evaluate(sym, direction, now_ms=now_ms)
        except Exception as e:  # noqa: BLE001 - falha do agente = indisponível (fail-open registrado)
            tape = {"vote": "HOLD", "status": "UNAVAILABLE", "reason": f"agent_error:{type(e).__name__}", "features": {}}
        self.last_tape = {**tape, "symbol": tape.get("symbol", sym), "strategy_type": strategy_type, "direction": direction}
        if tape.get("status") == "UNAVAILABLE":
            if (
                (self.require_strict_tape_majors and strategy_type in ("DIRECTIONAL", "SCALP"))
                or (not self.allow_gp_unavailable_fallback and strategy_type in ("GOLDEN_POT", "FUNDING_CARRY"))
            ):
                decision = "BLOCKED"
            else:
                decision = "UNAVAILABLE_PASSED"
        elif tape.get("vote") == direction:
            decision = "PASSED"
        else:
            decision = "BLOCKED"
        f = tape.get("features") or {}
        prof = STRATEGY_PROFILES.get(strategy_type)
        sgn = 1.0 if direction == "BUY" else -1.0
        if prof is not None:
            tp1_log = (close + sgn * prof.tp1_atr_mult * atr) if prof.tp1_atr_mult > 0.0 else 0.0
            tp2_log = (close + sgn * prof.tp2_atr_mult * atr) if prof.tp2_atr_mult > 0.0 else 0.0
            tp3_log = (close + sgn * prof.tp3_atr_mult * atr) if prof.tp3_atr_mult > 0.0 else 0.0
        else:
            tp1_log = tp2_log = tp3_log = 0.0
        self.engine.log_flow_gate({
            "ts_ms": now_ms, "symbol": sym, "strategy_type": strategy_type, "direction": direction,
            "decision": decision, "tape_vote": tape.get("vote"), "tape_status": tape.get("status"),
            "tape_reason": tape.get("reason"), "taker_imb_5m": f.get("taker_imb_5m"),
            "book_imb_10": f.get("book_imb_10"), "microprice_dev": f.get("microprice_dev"),
            "spread_bps": f.get("spread_bps"), "entry_price": close, "stop_loss": sig.stop_loss,
            "tp1": tp1_log, "tp2": tp2_log,
            "tp3": tp3_log, "atr": atr, "confidence": sig.confidence,
            "consensus_score": sig.consensus_score, "leverage": lev,
        })
        passed = (decision != "BLOCKED")
        if bar_ts is not None:
            if len(self._flow_gate_bar_cache) > 2048:
                self._flow_gate_bar_cache.clear()
                self._flow_gate_tape_cache.clear()
            self._flow_gate_bar_cache[(strategy_type, sym, int(bar_ts))] = passed
            self._flow_gate_tape_cache[(strategy_type, sym, int(bar_ts))] = dict(self.last_tape)
        if not passed:
            logger.info(f"[{sym}] {strategy_type} bloqueado pelo gate de fluxo: tape {tape.get('vote')} "
                        f"({tape.get('reason')}) x sinal {direction}.")
            return False
        return True

    def flow_gate_telemetry(self) -> str:
        c = self.engine.flow_gate_counts()
        lt = self.last_tape
        last = f"{lt.get('vote')}/{lt.get('status')}({lt.get('reason')})" if lt else "n/a"
        return (f"Tape: último {last} | Gate P/B/U: {c['PASSED']}/{c['BLOCKED']}/{c['UNAVAILABLE_PASSED']}")

    def _is_breaker_blocking(self, strategy_type: str) -> bool:
        """True se o RollbackGuard (P0) bloquear novas posições da estratégia."""
        guard = getattr(self.engine, "rollback_guard", None)
        if guard is None:
            return False
        allowed, _ = guard.can_open_new_position(strategy_type, strategy=strategy_type)
        return not allowed

    def _breaker_short_circuit(
        self, strategy_type: str, funnel_name: str, symbols: List[str], bar_ts: int
    ) -> bool:
        """Retorna True e registra reject:breaker (com log throttled 5m) se RollbackGuard bloquear."""
        if not self._is_breaker_blocking(strategy_type):
            return False
        for sym in symbols:
            self._fr(funnel_name, sym, bar_ts, "breaker")
        now_mono = time.monotonic()
        if now_mono - self._last_breaker_log_ts.get(strategy_type, 0.0) >= 300.0:
            logger.info(f"[BREAKER] {strategy_type} bloqueado (RollbackGuard P0).")
            self._last_breaker_log_ts[strategy_type] = now_mono
        return True

    def _build_ladder_signal(
        self, committee: TradeSignal, strategy_type: str, direction: str, close: float, atr: float,
        latest: pd.Series, margin_cap: float, rationale: str, low_liquidity: bool = False,
        sl_atr_mult: Optional[float] = None, risk_scale_mult: float = 1.0,
    ) -> Tuple[TradeSignal, float]:
        """Alavancagem via decide_leverage (confiança REAL) + sinal com SL/TP3 do perfil. Lote = margem."""
        prof = STRATEGY_PROFILES[strategy_type]
        tf_map = {"SCALP": "15m", "GOLDEN_POT": "5m", "DIRECTIONAL": "1h"}
        s1_risk_mode = bool(getattr(self.engine, "risk_per_trade_pct", None))
        if strategy_type == "GOLDEN_POT":
            max_lev = GP_MAX_LEVERAGE
        elif s1_risk_mode and strategy_type == "SCALP":
            max_lev = SCALP_MAX_LEVERAGE
        elif s1_risk_mode and strategy_type == "DIRECTIONAL":
            max_lev = SWING_MAX_LEVERAGE
        else:
            max_lev = MAX_LEVERAGE
        if s1_risk_mode and strategy_type == "SCALP" and close > 0:
            atr = max(atr, close * SCALP_MIN_ATR_PCT)
        lev = decide_leverage(
            committee.confidence,
            atr_pct=atr / close if close > 0 else 0.0,
            regime_alignment=self._regime_aligned(direction, latest),
            timeframe=tf_map.get(strategy_type),
            is_vetoed=committee.is_vetoed,
            low_history_or_liquidity=low_liquidity,
            max_leverage=max_lev,
        )
        effective_sl_mult = sl_atr_mult if sl_atr_mult is not None else prof.sl_atr_mult
        sl_dist = effective_sl_mult * atr
        sl_dist_pct = (sl_dist / close) if close > 0 else 0.01
        risk_scale = (0.30 if strategy_type == "GOLDEN_POT" else (0.50 if strategy_type == "SCALP" else 1.0)) * float(risk_scale_mult)
        cap_pct = margin_cap / self.engine.balance if self.engine.balance > 0 else 0.20
        if hasattr(self.engine, "_lot_margin"):
            est_margin, _ = self.engine._lot_margin(
                committee, lev, cap_pct, sl_distance_pct=sl_dist_pct, risk_scale=risk_scale
            )
            margin = min(est_margin, margin_cap)
        else:
            margin = min(self.engine.paper_lot_usd, self.engine.available_margin * 0.95, margin_cap)
        notional = margin * lev
        sgn = 1.0 if direction == "BUY" else -1.0
        tp_mult = prof.tp3_atr_mult if prof.tp3_atr_mult > 0.0 else prof.tp2_atr_mult
        tp_target = (close + sgn * tp_mult * atr) if tp_mult > 0.0 else 0.0
        sig = replace(
            committee,
            entry_price=close,
            stop_loss=close - sgn * sl_dist,
            take_profit=tp_target,
            atr=atr,
            position_size=notional,
            risk_dollars=(notional / close) * sl_dist if close > 0 else 0.0,
            rationale=f"{rationale} | {committee.rationale}",
        )
        return sig, lev

    @staticmethod
    def _mark_evaluated_bar(bar_set: Set[Tuple[str, int]], sym: str, bar_id: int) -> None:
        """Registra barra já avaliada com poda limitada para eliminar falsos stale_bar em polls ociosos."""
        bar_i = int(bar_id)
        if len(bar_set) > 500:
            min_keep = bar_i - 12
            for k in [item for item in bar_set if item[1] < min_keep]:
                bar_set.discard(k)
        bar_set.add((sym, bar_i))

    async def evaluate_golden_pot_opportunities(self) -> None:
        """
        GOLDEN_POT v3 (ADDENDUM E7). Oportunidade = MOMENTUM com VOLATILIDADE EXTRAORDINÁRIA (gp_momentum_trigger)
        em candidatos do scanner (volume/volatilidade). A entrada exige: símbolo fora da lista de exclusão,
        sma_200 válida (>=400 velas 5m fechadas), 1 entrada GP/vela, cooldown por símbolo, liquidez e
        concordância do comitê completo (core.evaluate_market_async) na MESMA direção do momentum, sem veto
        do RiskSentinel e com confiança >= mínimo do perfil. confidence/consensus_score/risk_dollars vêm do
        TradeSignal real. Cota diária própria (máx 3/dia). Saídas: ladder comum (perfil GOLDEN_POT).
        """
        GPN = "GOLDEN_POT"
        now_ts = int(time.time() * 1000)
        nom = self._nominal_bar(now_ts, GP_BAR_MS)
        if self._breaker_short_circuit("GOLDEN_POT", GPN, ["*"], nom):
            return

        can_exec, reason = self.engine.can_execute_golden_pot(now_ts)
        if not can_exec:
            self._fr(GPN, "*", nom, "breaker" if "Circuit Breaker" in reason else "quota")
            return  # Teto diário de Golden Pots atingido

        cur_bar_id = nom // GP_BAR_MS
        elapsed_in_bar_ms = now_ts - nom
        should_sync_refresh = (
            self.stale_bar_max_age_ms > 0
            and cur_bar_id != self._gp_last_synced_bar_id
            and GP_CLOCK_SYNC_DELAY_MS <= elapsed_in_bar_ms <= self.stale_bar_max_age_ms
        )
        scan_res = await self.scanner.scan_market(force_refresh=should_sync_refresh)
        if should_sync_refresh:
            self._gp_last_synced_bar_id = cur_bar_id
        candidates = []
        # Fix 3: prioriza top_swings (rompimentos de momentum) antes de top_scalps (exaustão de VWAP)
        scanned_pool = scan_res.get("top_swings", []) + scan_res.get("top_scalps", [])
        seen_syms = set()
        for p in scanned_pool:
            s = str(p.get("symbol", ""))
            if not s or s in seen_syms:
                continue
            seen_syms.add(s)
            if self._is_gp_symbol_excluded(s):
                self._fr(GPN, s, nom, "excluded_symbol")
            else:
                candidates.append(p)
        candidate_pool = candidates[: GP_MAX_CANDIDATES * 2]
        if not candidate_pool:
            self._fr(GPN, "*", nom, "no_data")
            return

        open_count = len([p for p in self.engine.positions.values() if p.status == "OPEN"])
        if self.engine.max_concurrent_positions is not None and open_count >= self.engine.max_concurrent_positions:
            self._fr(GPN, "*", nom, "margin")
            return  # Teto de posições simultâneas atingido

        if self.engine.available_margin < 200.0:
            self._fr(GPN, "*", nom, "margin")
            return  # Margem livre insuficiente

        fresh_slots_used = 0
        fresh_syms_seen: List[str] = []
        stale_syms_seen: Set[str] = set()
        for pot in candidate_pool:
            if fresh_slots_used >= GP_MAX_CANDIDATES:
                break
            sym = pot["symbol"]
            open_count = len([p for p in self.engine.positions.values() if p.status == "OPEN"])
            if self.engine.max_concurrent_positions is not None and open_count >= self.engine.max_concurrent_positions:
                self._fr(GPN, sym, nom, "margin")
                break

            can_exec, _reason = self.engine.can_execute_golden_pot(now_ts)
            if not can_exec:
                self._fr(GPN, sym, nom, "breaker" if "Circuit Breaker" in _reason else "quota")
                break

            # Se já há posição GOLDEN_POT aberta neste par, pula
            if any(p.symbol == sym and p.strategy_type == "GOLDEN_POT" and p.status == "OPEN" for p in self.engine.positions.values()):
                self._fr(GPN, sym, nom, "margin")
                continue

            expected_closed_bar_id = (nom // GP_BAR_MS) - 1
            if self.stale_bar_max_age_ms > 0:
                if (sym, expected_closed_bar_id) in self._gp_terminal_bars:
                    if (sym, expected_closed_bar_id) not in self._gp_stale_bars:
                        fresh_slots_used += 1
                        s_up = str(sym).upper()
                        if s_up and s_up not in fresh_syms_seen:
                            fresh_syms_seen.append(s_up)
                    else:
                        stale_syms_seen.add(str(sym).upper())
                    continue
                if (
                    (sym, expected_closed_bar_id) in self._gp_evaluated_bars
                    and (now_ts - nom) > self.stale_bar_max_age_ms
                ):
                    if (sym, expected_closed_bar_id) not in self._gp_stale_bars:
                        fresh_slots_used += 1
                        s_up = str(sym).upper()
                        if s_up and s_up not in fresh_syms_seen:
                            fresh_syms_seen.append(s_up)
                    else:
                        stale_syms_seen.add(str(sym).upper())
                    continue

            bar_ref = nom
            try:
                df = await self._gp_fetch_closed_candles(sym, now_ts)
                if df is None:
                    logger.debug(f"[{sym}] GP ignorado: < {GP_MIN_WARMUP_CANDLES} velas 5m (listagem nova/sem warmup).")
                    self._fr(GPN, sym, nom, "no_data")
                    continue

                df_feat = self._compute_swing_features(df)  # exige sma_200 válida
                if df_feat.empty or not self._has_valid_swing_context(df_feat):
                    logger.debug(f"[{sym}] GP ignorado: sma_200 sem warmup válido.")
                    self._fr(GPN, sym, nom, "no_data")
                    continue

                latest = df_feat.iloc[-1]
                ts = int(latest["timestamp"])
                bar_ref = ts
                bar_id = ts // GP_BAR_MS

                # Trava 1: Latência de Barra (Stale Execution Guard)
                candle_close_ts = ts + GP_BAR_MS
                bar_age_ms = now_ts - candle_close_ts
                if self.stale_bar_max_age_ms > 0 and bar_age_ms > self.stale_bar_max_age_ms:
                    stale_syms_seen.add(str(sym).upper())
                    if int(bar_id) >= expected_closed_bar_id and (sym, int(bar_id)) in self._gp_evaluated_bars:
                        continue
                    logger.debug(f"[{sym}] GP ignorado: vela 5m fechada há {bar_age_ms/1000:.1f}s (> {self.stale_bar_max_age_ms/1000}s, stale candle).")
                    if int(bar_id) >= expected_closed_bar_id:
                        self._mark_evaluated_bar(self._gp_evaluated_bars, sym, bar_id)
                        self._mark_evaluated_bar(self._gp_terminal_bars, sym, bar_id)
                        self._mark_evaluated_bar(self._gp_stale_bars, sym, bar_id)
                    self._fr(GPN, sym, ts, "stale_candle")
                    continue

                # Símbolo com vela 5m fresca e válida: contabiliza no teto GP_MAX_CANDIDATES
                fresh_slots_used += 1
                s_up = str(sym).upper()
                if s_up and s_up not in fresh_syms_seen:
                    fresh_syms_seen.append(s_up)

                self._fi(GPN, sym, ts, "evaluated")
                # Limite de 1 entrada GP por vela de 5m (qualquer símbolo) e cooldown por símbolo
                if self._gp_entered_bar(bar_id):
                    self._mark_evaluated_bar(self._gp_evaluated_bars, sym, bar_id)
                    self._mark_evaluated_bar(self._gp_terminal_bars, sym, bar_id)
                    self._fr(GPN, sym, ts, "bar_limit")
                    break
                if self._gp_in_cooldown(sym, bar_id):
                    logger.debug(f"[{sym}] GP em cooldown ({GP_COOLDOWN_BARS} barras).")
                    self._mark_evaluated_bar(self._gp_evaluated_bars, sym, bar_id)
                    self._mark_evaluated_bar(self._gp_terminal_bars, sym, bar_id)
                    self._fr(GPN, sym, ts, "cooldown")
                    continue

                trig = self.gp_momentum_trigger(df_feat)
                if trig is None:
                    self._mark_evaluated_bar(self._gp_evaluated_bars, sym, bar_id)
                    self._mark_evaluated_bar(self._gp_terminal_bars, sym, bar_id)
                    self._fr(GPN, sym, ts, "no_trigger")
                    continue
                direction, why = trig

                if self.enforce_gp_timing_guards:
                    micro_db = self._micro_db_path()
                    # gp_momentum_trigger é 100% rompimento de momentum; alinha setup_type da coerência VWAP (mantendo cap ±10% intacto)
                    gp_guard_pot = dict(pot, setup_type="SWING_BREAKOUT") if isinstance(pot, dict) else pot
                    tg_ok, tg_why, tg_diag = evaluate_gp_timing_guards(
                        sym,
                        direction,
                        df_feat,
                        now_ts,
                        pot=gp_guard_pot,
                        micro_db_path=micro_db,
                        live_price=self._resolve_live_price(sym, now_ts),
                        allow_live_fallback=(
                            bool(self.enable_gp_cvd_rest_fallback)
                            and type(self.loader).__name__ != "FakeLoader"
                        ),
                    )
                    if not tg_ok:
                        px_tg = float(latest["close"])
                        atr_tg = float(latest.get("atr_14", px_tg * 0.008))
                        sl_h, tp_h = self._hypothetical_sl_tp("GOLDEN_POT", direction, px_tg, atr_tg)
                        tg_sub_rule = str(tg_why or "").split("(", 1)[0].strip()
                        self._record_counterfactual_reject(
                            ts + GP_BAR_MS, "GOLDEN_POT", sym, direction, px_tg, "gp_timing_guard",
                            sl_hyp=sl_h, tp_hyp=tp_h,
                            sub_rule=tg_sub_rule,
                            micro_snapshot=tg_diag if isinstance(tg_diag, dict) else None,
                        )
                        self._mark_evaluated_bar(self._gp_evaluated_bars, sym, bar_id)
                        self._mark_evaluated_bar(self._gp_terminal_bars, sym, bar_id)
                        logger.info(f"[{sym}] GP {direction} bloqueado por gp_timing_guard: {tg_why}.")
                        self._fr(GPN, sym, ts, "gp_timing_guard")
                        continue

                # Alinhamento Macro via BTCUSDT 1h SMA200 (±1.5%, Patch S4.2)
                if self.enforce_gp_btc_macro:
                    btc_dist = await self._get_symbol_1h_dist_sma200("BTCUSDT", now_ts)
                    if btc_dist is not None:
                        if direction == "BUY" and btc_dist < -GP_BTC_MACRO_MAX_COUNTER_DIST:
                            logger.info(f"[{sym}] GP BUY bloqueado por Macro BTC ({btc_dist:+.2%} < -1.5% SMA200).")
                            px_m = float(latest["close"])
                            sl_h, tp_h = self._hypothetical_sl_tp("GOLDEN_POT", direction, px_m, float(latest.get("atr_14", px_m * 0.008)))
                            self._record_counterfactual_reject(
                                ts + GP_BAR_MS, "GOLDEN_POT", sym, direction, px_m, "gate_blocked",
                                sl_hyp=sl_h, tp_hyp=tp_h, sub_rule="gp_btc_macro_bearish",
                            )
                            self._mark_evaluated_bar(self._gp_evaluated_bars, sym, bar_id)
                            self._mark_evaluated_bar(self._gp_terminal_bars, sym, bar_id)
                            self._fr(GPN, sym, ts, "gate_blocked")
                            continue
                        if direction == "SELL" and btc_dist > GP_BTC_MACRO_MAX_COUNTER_DIST:
                            logger.info(f"[{sym}] GP SELL bloqueado por Macro BTC ({btc_dist:+.2%} > +1.5% SMA200).")
                            px_m = float(latest["close"])
                            sl_h, tp_h = self._hypothetical_sl_tp("GOLDEN_POT", direction, px_m, float(latest.get("atr_14", px_m * 0.008)))
                            self._record_counterfactual_reject(
                                ts + GP_BAR_MS, "GOLDEN_POT", sym, direction, px_m, "gate_blocked",
                                sl_hyp=sl_h, tp_hyp=tp_h, sub_rule="gp_btc_macro_bullish",
                            )
                            self._mark_evaluated_bar(self._gp_evaluated_bars, sym, bar_id)
                            self._mark_evaluated_bar(self._gp_terminal_bars, sym, bar_id)
                            self._fr(GPN, sym, ts, "gate_blocked")
                            continue

                close = float(latest["close"])
                atr = float(latest.get("atr_14", close * 0.008))

                # Trava 2: Filtro de Exaustão de Clímax (Dump/Pump Extremo)
                is_climax, climax_why = self._gp_check_climax_exhaustion(df_feat, direction, atr)
                if is_climax:
                    climax_bar_id = int(ts // GP_BAR_MS)
                    climax_key = (sym, climax_bar_id, str(direction))
                    if climax_key not in self._gp_climax_logged_keys:
                        if len(self._gp_climax_logged_keys) > 500:
                            min_keep_bar = climax_bar_id - 12
                            self._gp_climax_logged_keys = {
                                k for k in self._gp_climax_logged_keys if k[1] >= min_keep_bar
                            }
                        self._gp_climax_logged_keys.add(climax_key)
                        logger.info(f"[{sym}] GP bloqueado por exaustão de clímax ({direction}): {climax_why}.")
                        sl_h, tp_h = self._hypothetical_sl_tp("GOLDEN_POT", direction, close, atr)
                        self._record_counterfactual_reject(
                            ts + GP_BAR_MS, "GOLDEN_POT", sym, direction, close, "climax_exhaustion",
                            sl_hyp=sl_h, tp_hyp=tp_h, sub_rule="climax_exhaustion",
                        )
                    self._mark_evaluated_bar(self._gp_evaluated_bars, sym, bar_id)
                    self._mark_evaluated_bar(self._gp_terminal_bars, sym, bar_id)
                    self._fr(GPN, sym, ts, "climax_exhaustion")
                    continue

                self._fi(GPN, sym, ts, "candidate")

                gp_comm_key = (sym, int(bar_id), str(direction))
                cached_gp_reject = self._gp_committee_rejected_bars.get(gp_comm_key)
                if cached_gp_reject is not None:
                    self._mark_evaluated_bar(self._gp_evaluated_bars, sym, bar_id)
                    self._mark_evaluated_bar(self._gp_terminal_bars, sym, bar_id)
                    self._fr(GPN, sym, ts, cached_gp_reject)
                    continue

                committee = await self._committee_gate(
                    "GP", sym, direction, latest, close, atr, ts, GP_MIN_COMMITTEE_CONFIDENCE,
                    df_feat=df_feat, bar_ms=GP_BAR_MS)
                if committee is None:
                    comm_reason = getattr(self, "_committee_reject", "other")
                    if comm_reason in ("committee_disagree", "veto", "low_confidence"):
                        reg_cf, votes_cf = self._signal_cf_meta(self._last_committee_signal)
                        sl_h, tp_h = self._hypothetical_sl_tp("GOLDEN_POT", direction, close, atr)
                        self._record_counterfactual_reject(
                            ts + GP_BAR_MS, "GOLDEN_POT", sym, direction, close, comm_reason,
                            sl_hyp=sl_h, tp_hyp=tp_h,
                            regime=reg_cf,
                            agent_votes=votes_cf,
                        )
                        if len(self._gp_committee_rejected_bars) > 500:
                            min_keep = int(bar_id) - 12
                            self._gp_committee_rejected_bars = {
                                k: v for k, v in self._gp_committee_rejected_bars.items() if k[1] >= min_keep
                            }
                        self._gp_committee_rejected_bars[gp_comm_key] = comm_reason
                        self._mark_evaluated_bar(self._gp_evaluated_bars, sym, bar_id)
                        self._mark_evaluated_bar(self._gp_terminal_bars, sym, bar_id)
                    self._fr(GPN, sym, ts, comm_reason)
                    continue
                self._fi(GPN, sym, ts, "committee_agree")
                self._fi(GPN, sym, ts, "confidence_ok")
                self._fi(GPN, sym, ts, "risk_ok")

                # Trava 4: SL Dinâmico Adaptativo à Amplitude Recente
                recent_ranges = [
                    (float(df_feat["high"].iloc[i]) - float(df_feat["low"].iloc[i])) / atr
                    for i in range(-3, 0)
                    if atr > 0
                ]
                max_rng_mult = max(recent_ranges) if recent_ranges else 1.5
                prof_sl = STRATEGY_PROFILES["GOLDEN_POT"].sl_atr_mult
                sl_mult_adaptive = max(prof_sl, max_rng_mult * GP_ADAPTIVE_SL_MARGIN) if max_rng_mult > prof_sl else prof_sl

                sig, lev = self._build_ladder_signal(
                    committee, "GOLDEN_POT", direction, close, atr, latest,
                    margin_cap=self.engine.balance * 0.20,
                    rationale=f"Golden Pot v3: {why}",
                    low_liquidity=float(pot.get("volume_24h_usd", 0.0) or 0.0) < GP_LOW_LIQUIDITY_USD,
                    sl_atr_mult=sl_mult_adaptive,
                )
                if not self._flow_gate("GOLDEN_POT", sym, direction, sig, lev, close, atr, bar_ts=ts):
                    reg_cf, votes_cf = self._signal_cf_meta(committee)
                    self._record_counterfactual_reject(
                        ts + GP_BAR_MS, "GOLDEN_POT", sym, direction, close, "gate_blocked",
                        sl_hyp=sig.stop_loss, tp_hyp=sig.take_profit,
                        regime=reg_cf,
                        agent_votes=votes_cf,
                        micro_snapshot=self._matched_tape_features(sym, "GOLDEN_POT"),
                    )
                    self._mark_evaluated_bar(self._gp_evaluated_bars, sym, bar_id)
                    self._fr(GPN, sym, ts, "gate_blocked")
                    continue
                tape_st = (self.last_tape or {}).get("status")
                gp_risk_mult = GP_UNAVAILABLE_TAPE_RISK_MULT if tape_st != "OK" else 1.0
                if gp_risk_mult != 1.0:
                    sig, lev = self._build_ladder_signal(
                        committee, "GOLDEN_POT", direction, close, atr, latest,
                        margin_cap=self.engine.balance * 0.20,
                        rationale=f"Golden Pot v3: {why}",
                        low_liquidity=float(pot.get("volume_24h_usd", 0.0) or 0.0) < GP_LOW_LIQUIDITY_USD,
                        sl_atr_mult=sl_mult_adaptive,
                        risk_scale_mult=gp_risk_mult,
                    )
                self._fi(GPN, sym, ts, "gate_passed")
                pos = self.engine.execute_golden_pot_signal(
                    signal=sig, current_price=close, timestamp=ts, leverage=lev,
                    sl_atr_mult=sl_mult_adaptive, risk_scale_mult=gp_risk_mult,
                )
                if not pos:
                    self._fr_open(GPN, sym, ts)
                if pos:
                    self._mark_evaluated_bar(self._gp_evaluated_bars, sym, bar_id)
                    self._mark_evaluated_bar(self._gp_terminal_bars, sym, bar_id)
                    self._update_last_tick_bar_ts_on_open(sym, pos)
                    self._fi(GPN, sym, ts, "executed")
                    logger.info(
                        f"[{sym}] 🌟 GOLDEN POT v3 DISPARADO: {direction} @ ${close:,.2f} | "
                        f"conf {sig.confidence:.2f} cons {sig.consensus_score:+.2f} | lev {pos.leverage:g}x (sl_mult {sl_mult_adaptive:.2f}) | "
                        f"Cota Golden Pots: {self.engine.daily_golden_pots_count}/{self.engine.max_daily_golden_pots}"
                    )
                    break  # no máximo 1 entrada GP por vela
            except Exception as e:
                self._fr(GPN, sym, bar_ref, "other")
                logger.debug(f"Aviso ao avaliar golden pot para {sym}: {e}")

        merged_gp: List[str] = []
        seed_gp = fresh_syms_seen if fresh_syms_seen else [
            str(p.get("symbol", "")).upper() for p in candidate_pool[:GP_MAX_CANDIDATES]
            if str(p.get("symbol", "")).upper() not in stale_syms_seen
        ]
        for s_gp in seed_gp:
            if s_gp and s_gp not in merged_gp:
                merged_gp.append(s_gp)
        for s_prev in self._recent_gp_symbols:
            if s_prev not in merged_gp and s_prev not in stale_syms_seen:
                merged_gp.append(s_prev)
        self._recent_gp_symbols = merged_gp[:16]

    def _remember_scalp_bar_rejection(self, sym: str, bar_id: int, ts: int, reason: str) -> None:
        """Cacheia rejeição determinística da vela fechada SCALP (evita recomputar/logar 8x na janela de 3m)."""
        bar_i = int(bar_id)
        if len(self._scalp_rejected_bars) > 500:
            min_keep = bar_i - 12
            self._scalp_rejected_bars = {
                k: v for k, v in self._scalp_rejected_bars.items() if k[1] >= min_keep
            }
        self._scalp_rejected_bars[(sym, bar_i)] = (int(ts), reason)

    async def evaluate_scalp_opportunities(self) -> None:
        """
        SCALP (3m, BTC/ETH/SOL) via COMITÊ (ADDENDUM E7 / Atualização Intraday).
        Candidato = Momentum Breakout rápido 3m (ou setup VWAP/RSI dos simulation_settings). A entrada só ocorre
        se o comitê completo concordar na mesma direção, sem veto, com confiança >= SCALP_MIN_COMMITTEE_CONFIDENCE,
        usando velas fechadas com sma_200 válida. confidence/consensus/risk_dollars/rationale são do sinal REAL
        (nenhuma constante); alavancagem via decide_leverage; cooldown e 1 entrada/vela. Cota: máx scalps/dia.
        """
        SCN = "SCALP"
        scalp_syms = list(self.scalp_symbols)
        now_ts = int(time.time() * 1000)
        nom = self._nominal_bar(now_ts, SCALP_BAR_MS)
        if self._breaker_short_circuit("SCALP", SCN, scalp_syms, nom):
            return

        open_count = len([p for p in self.engine.positions.values() if p.status == "OPEN"])
        if self.engine.max_concurrent_positions is not None and open_count >= self.engine.max_concurrent_positions:
            for _s in scalp_syms:
                self._fr(SCN, _s, nom, "margin")
            return  # Teto de posições simultâneas atingido

        if self.engine.available_margin < 200.0:
            for _s in scalp_syms:
                self._fr(SCN, _s, nom, "margin")
            return  # Margem livre insuficiente

        can_exec, reason = self.engine.can_execute_scalp(now_ts)
        if not can_exec:
            for _s in scalp_syms:
                self._fr(SCN, _s, nom, "breaker" if "Circuit Breaker" in reason else "quota")
            return  # Teto diário de scalps atingido

        for sym in scalp_syms:
            open_count = len([p for p in self.engine.positions.values() if p.status == "OPEN"])
            if self.engine.max_concurrent_positions is not None and open_count >= self.engine.max_concurrent_positions:
                self._fr(SCN, sym, nom, "margin")
                break

            can_exec, _reason = self.engine.can_execute_scalp(now_ts)
            if not can_exec:
                self._fr(SCN, sym, nom, "breaker" if "Circuit Breaker" in _reason else "quota")
                break

            # Se já há posição SCALP aberta no par, pula
            if any(p.symbol == sym and p.strategy_type == "SCALP" and p.status == "OPEN" for p in self.engine.positions.values()):
                self._fr(SCN, sym, nom, "margin")
                continue

            scalp_stale_limit = 0 if type(self.loader).__name__ == "FakeLoader" else SCALP_STALE_BAR_MAX_AGE_MS
            expected_closed_bar_id = (nom // SCALP_BAR_MS) - 1
            if (
                scalp_stale_limit > 0
                and (sym, expected_closed_bar_id) in self._scalp_evaluated_bars
                and (now_ts - nom) > scalp_stale_limit
            ):
                continue
            if scalp_stale_limit > 0 and 0 <= (now_ts - nom) <= scalp_stale_limit:
                cached_pre = self._scalp_rejected_bars.get((sym, expected_closed_bar_id))
                if cached_pre is not None:
                    cached_ts, cached_reason = cached_pre
                    self._fr(SCN, sym, cached_ts, cached_reason)
                    continue

            bar_ref = nom
            try:
                df = await self._scalp_fetch_closed_candles(sym, now_ts)
                if df is None:
                    self._fr(SCN, sym, nom, "no_data")
                    continue

                df_feat = self._compute_swing_features(df)  # sma_200 válida (warmup)
                if df_feat.empty or not self._has_valid_swing_context(df_feat):
                    logger.debug(f"[{sym}] Scalp ignorado: sma_200 sem warmup válido.")
                    self._fr(SCN, sym, nom, "no_data")
                    continue

                if sym == "BTCUSDT":
                    self._update_btc_regime(now_ts, df_15m=df_feat)

                latest = df_feat.iloc[-1]
                ts = int(latest["timestamp"])
                bar_ref = ts
                bar_id = ts // SCALP_BAR_MS
                candle_close_ts = ts + SCALP_BAR_MS
                bar_age_ms = now_ts - candle_close_ts
                if scalp_stale_limit > 0 and bar_age_ms > scalp_stale_limit:
                    if int(bar_id) >= expected_closed_bar_id and (sym, int(bar_id)) in self._scalp_evaluated_bars:
                        continue
                    logger.debug(f"[{sym}] Scalp ignorado: vela 15m fechada há {bar_age_ms/1000:.1f}s (> {scalp_stale_limit/1000}s, stale candle).")
                    self._fr(SCN, sym, ts, "stale_bar")
                    continue
                cached_post = self._scalp_rejected_bars.get((sym, int(bar_id)))
                if cached_post is not None:
                    self._fr(SCN, sym, ts, cached_post[1])
                    continue
                self._fi(SCN, sym, ts, "evaluated")
                if self._scalp_entered_bar(bar_id):
                    self._mark_evaluated_bar(self._scalp_evaluated_bars, sym, bar_id)
                    self._fr(SCN, sym, ts, "bar_limit")
                    break
                if self._scalp_in_cooldown(sym, bar_id):
                    logger.debug(f"[{sym}] Scalp em cooldown ({SCALP_COOLDOWN_BARS} barras).")
                    self._mark_evaluated_bar(self._scalp_evaluated_bars, sym, bar_id)
                    self._fr(SCN, sym, ts, "cooldown")
                    continue

                close = float(latest["close"])
                open_p = float(latest.get("open", close))
                high_p = float(latest.get("high", close))
                low_p = float(latest.get("low", close))
                vwap_dist = float(latest.get("dist_vwap_pct", 0.0))
                rsi = float(latest.get("rsi_14", 50.0))
                atr = float(latest.get("atr_14", close * 0.005))
                vol_z = float(latest.get("volume_zscore_20", 0.0))

                direction = None
                why = ""

                if self.use_scalp_squeeze_ml15:
                    h1_dist = await self._get_symbol_1h_dist_sma200(sym, now_ts)
                    trig = self.scalp_squeeze_keltner_trigger(df_feat, h1_dist_sma200=h1_dist)
                    if trig is not None:
                        cand_dir, cand_why = trig
                        self._scalp_eval_ctx = (df_feat, sym, ts + SCALP_BAR_MS)
                        try:
                            probs = self._predict_scalp_ml15_probs(latest)
                        finally:
                            self._scalp_eval_ctx = None
                        if probs is not None:
                            p_buy, p_sell = probs
                            p_dir = p_buy if cand_dir == "BUY" else p_sell
                            ml_ok = (p_buy >= SCALP_ML15_MIN_PROB and p_buy > p_sell) if cand_dir == "BUY" else (p_sell >= SCALP_ML15_MIN_PROB and p_sell > p_buy)
                            if not ml_ok:
                                logger.info(f"[{sym}] Scalp Squeeze {cand_dir} bloqueado por ML 15m ({p_dir:.1%} < {SCALP_ML15_MIN_PROB:.0%}).")
                                sl_h, tp_h = self._hypothetical_sl_tp("SCALP", cand_dir, close, atr)
                                self._record_counterfactual_reject(
                                    ts + SCALP_BAR_MS, "SCALP", sym, cand_dir, close, "low_confidence",
                                    sl_hyp=sl_h, tp_hyp=tp_h,
                                )
                                self._remember_scalp_bar_rejection(sym, bar_id, ts, "low_confidence")
                                self._mark_evaluated_bar(self._scalp_evaluated_bars, sym, bar_id)
                                self._fr(SCN, sym, ts, "low_confidence")
                                continue
                            cand_why = f"{cand_why} [ML15m: {p_dir:.1%}]"
                        direction, why = cand_dir, cand_why
                else:
                    # Modo legado (FakeLoader / testes unitários E7)
                    # 1. Gatilho Primário: Momentum Breakout 3m (Rompimento ágil de 1h / 20 barras no 3m)
                    if len(df_feat) >= SCALP_BREAKOUT_BARS + 2 and atr > 0 and high_p > low_p:
                        rng_atr = (high_p - low_p) / atr
                        cpos = (close - low_p) / (high_p - low_p)
                        prev_bars = df_feat.iloc[-1 - SCALP_BREAKOUT_BARS:-1]
                        prior_high = float(prev_bars["high"].max())
                        prior_low = float(prev_bars["low"].min())

                        if vol_z >= SCALP_VOLUME_Z_MIN and rng_atr >= SCALP_RANGE_ATR_MIN:
                            if close > open_p and cpos >= SCALP_CLOSE_EXTREME_MIN and close > prior_high:
                                direction = "BUY"
                                why = (f"Scalp Momentum BUY 3m: Range {rng_atr:.2f} ATR | VolZ {vol_z:+.1f} | "
                                       f"fecha {cpos:.0%} da vela | rompe {SCALP_BREAKOUT_BARS} barras")
                            elif close < open_p and cpos <= (1.0 - SCALP_CLOSE_EXTREME_MIN) and close < prior_low:
                                direction = "SELL"
                                why = (f"Scalp Momentum SELL 3m: Range {rng_atr:.2f} ATR | VolZ {vol_z:+.1f} | "
                                       f"fecha {cpos:.0%} da vela | rompe {SCALP_BREAKOUT_BARS} barras")

                    # 2. Gatilho Secundário: Setup VWAP/RSI dos simulation_settings (Fallback)
                    if not direction:
                        settings = self.engine.get_simulation_settings()
                        vwap_dev = float(settings.get("scalp_vwap_dev_pct", 2.0))
                        rsi_os = float(settings.get("scalp_rsi_oversold", 35.0))
                        rsi_ob = float(settings.get("scalp_rsi_overbought", 65.0))
                        vol_z_min = float(settings.get("scalp_volume_z", 0.2))

                        if vwap_dist <= -vwap_dev and rsi <= rsi_os and vol_z >= vol_z_min:
                            direction = "BUY"
                            why = f"Scalp VWAP Reversion BUY: VWAP {vwap_dist:+.2f}% | RSI {rsi:.1f} | Vol Z {vol_z:+.1f}"
                        elif vwap_dist >= vwap_dev and rsi >= rsi_ob and vol_z >= vol_z_min:
                            direction = "SELL"
                            why = f"Scalp VWAP Reversion SELL: VWAP {vwap_dist:+.2f}% | RSI {rsi:.1f} | Vol Z {vol_z:+.1f}"

                if not direction:
                    self._remember_scalp_bar_rejection(sym, bar_id, ts, "no_trigger")
                    self._mark_evaluated_bar(self._scalp_evaluated_bars, sym, bar_id)
                    self._fr(SCN, sym, ts, "no_trigger")
                    continue
                if self._count_open_same_dir_majors(direction, strategy_type="SCALP", symbols=scalp_syms) >= MAX_SAME_DIR_MAJORS:
                    logger.info(f"[{sym}] Scalp bloqueado por trava de correlação ({MAX_SAME_DIR_MAJORS} SCALP {direction} já abertos).")
                    sl_h, tp_h = self._hypothetical_sl_tp("SCALP", direction, close, atr)
                    self._record_counterfactual_reject(
                        ts + SCALP_BAR_MS, "SCALP", sym, direction, close, "gate_blocked",
                        sl_hyp=sl_h, tp_hyp=tp_h,
                    )
                    self._mark_evaluated_bar(self._scalp_evaluated_bars, sym, bar_id)
                    self._fr(SCN, sym, ts, "gate_blocked")
                    continue
                self._fi(SCN, sym, ts, "candidate")

                committee = await self._committee_gate(
                    "Scalp", sym, direction, latest, close, atr, ts, SCALP_MIN_COMMITTEE_CONFIDENCE,
                    df_feat=df_feat, bar_ms=SCALP_BAR_MS)
                if committee is None:
                    comm_reason = getattr(self, "_committee_reject", "other")
                    if comm_reason in ("committee_disagree", "veto", "low_confidence"):
                        reg_cf, votes_cf = self._signal_cf_meta(self._last_committee_signal)
                        sl_h, tp_h = self._hypothetical_sl_tp("SCALP", direction, close, atr)
                        self._record_counterfactual_reject(
                            ts + SCALP_BAR_MS, "SCALP", sym, direction, close, comm_reason,
                            sl_hyp=sl_h, tp_hyp=tp_h,
                            regime=reg_cf,
                            agent_votes=votes_cf,
                        )
                        self._remember_scalp_bar_rejection(sym, bar_id, ts, comm_reason)
                        self._mark_evaluated_bar(self._scalp_evaluated_bars, sym, bar_id)
                    self._fr(SCN, sym, ts, comm_reason)
                    continue
                self._fi(SCN, sym, ts, "committee_agree")
                self._fi(SCN, sym, ts, "confidence_ok")
                self._fi(SCN, sym, ts, "risk_ok")

                sig, lev = self._build_ladder_signal(
                    committee, "SCALP", direction, close, atr, latest,
                    margin_cap=self.engine.balance * 0.25,
                    rationale=f"Scalp Core: {why}",
                )
                if not self._flow_gate("SCALP", sym, direction, sig, lev, close, atr, bar_ts=ts):
                    reg_cf, votes_cf = self._signal_cf_meta(committee)
                    self._record_counterfactual_reject(
                        ts + SCALP_BAR_MS, "SCALP", sym, direction, close, "gate_blocked",
                        sl_hyp=sig.stop_loss, tp_hyp=sig.take_profit,
                        regime=reg_cf,
                        agent_votes=votes_cf,
                        micro_snapshot=self._matched_tape_features(sym, "SCALP"),
                    )
                    self._mark_evaluated_bar(self._scalp_evaluated_bars, sym, bar_id)
                    self._fr(SCN, sym, ts, "gate_blocked")
                    continue
                self._fi(SCN, sym, ts, "gate_passed")
                pos = self.engine.execute_scalp_signal(
                    signal=sig, current_price=close, timestamp=ts, leverage=lev,
                )
                if not pos:
                    self._fr_open(SCN, sym, ts)
                if pos:
                    self._mark_evaluated_bar(self._scalp_evaluated_bars, sym, bar_id)
                    self._update_last_tick_bar_ts_on_open(sym, pos)
                    self._fi(SCN, sym, ts, "executed")
                    logger.info(
                        f"[{sym}] ⚡ SCALP (comitê) DISPARADO: {direction} @ ${close:,.2f} | "
                        f"conf {sig.confidence:.2f} cons {sig.consensus_score:+.2f} | lev {pos.leverage:g}x | "
                        f"Cota Scalps: {self.engine.daily_scalps_count}/{self.engine.max_daily_scalps}"
                    )
                    break  # no máximo 1 entrada SCALP por vela
            except Exception as e:
                self._fr(SCN, sym, bar_ref, "other")
                logger.debug(f"Aviso ao avaliar scalp padrão para {sym}: {e}")

    def _remember_directional_bar_rejection(self, sym: str, bar_id: int, ts: int, reason: str) -> None:
        """Cacheia rejeição determinística da vela 1h fechada DIRECTIONAL (evita reavaliar/logar na mesma hora)."""
        bar_i = int(bar_id)
        if len(self._directional_rejected_bars) > 500:
            min_keep = bar_i - 12
            self._directional_rejected_bars = {
                k: v for k, v in self._directional_rejected_bars.items() if k[1] >= min_keep
            }
        self._directional_rejected_bars[(sym, bar_i)] = (int(ts), reason)

    async def evaluate_swing_opportunities(self) -> None:
        """Avalia oportunidades de Swing Trade (1h/4h) com o Comitê de Decisão."""
        DTN = "DAY_TRADE"
        if self._breaker_short_circuit("DIRECTIONAL", DTN, self.core_symbols, self._nominal_bar(int(time.time() * 1000), SWING_BAR_MS)):
            return

        for sym in self.core_symbols:
            nom = self._nominal_bar(int(time.time() * 1000), SWING_BAR_MS)
            bar_ref = nom
            if any(p.symbol == sym and p.strategy_type == "DIRECTIONAL" and p.status == "OPEN" for p in self.engine.positions.values()):
                if sym == "BTCUSDT":
                    open_pos_bar_id = nom // SWING_BAR_MS
                    if self._btc_regime_open_pos_bar_id != open_pos_bar_id:
                        try:
                            now_hb_ms = int(time.time() * 1000)
                            df_hb = await self.loader.get_candles("BTCUSDT", "1h", limit=SWING_CANDLE_LIMIT, exchange="binance")
                            if df_hb is None or len(df_hb) < SWING_MIN_WARMUP_CANDLES:
                                df_hb_bg = await self.loader.get_candles("BTCUSDT", "1h", limit=SWING_CANDLE_LIMIT, exchange="bitget")
                                if df_hb_bg is not None and (df_hb is None or len(df_hb_bg) > len(df_hb)):
                                    df_hb = df_hb_bg
                            if df_hb is not None and not df_hb.empty:
                                df_hb = self._drop_forming_candle(df_hb, SWING_BAR_MS, now_hb_ms)
                            if df_hb is not None and len(df_hb) >= SWING_MIN_WARMUP_CANDLES:
                                df_hb_feat = self._compute_swing_features(df_hb)
                                if not df_hb_feat.empty and self._has_valid_swing_context(df_hb_feat):
                                    self._update_btc_regime(now_hb_ms, df_1h=df_hb_feat)
                                    self._btc_regime_open_pos_bar_id = open_pos_bar_id
                        except Exception as hb_exc:
                            logger.debug(f"[BTCUSDT] Aviso no heartbeat de regime com posição DIRECTIONAL aberta: {hb_exc}")
                self._fr(DTN, sym, nom, "margin")
                continue

            try:
                # BIAS: sma_200 exige >=200 velas válidas após o dropna -> busca 400 candles e
                # pula o símbolo se o warmup não for satisfeito (nunca opera com sma_200=0.0).
                df = await self.loader.get_candles(sym, "1h", limit=SWING_CANDLE_LIMIT, exchange="binance")
                if len(df) < SWING_MIN_WARMUP_CANDLES:
                    df = await self.loader.get_candles(sym, "1h", limit=SWING_CANDLE_LIMIT, exchange="bitget")
                # P3: decisão SOMENTE em vela FECHADA (descarta a vela 1h em formação, como GP/scalp e o backtest)
                df = self._drop_forming_candle(df, SWING_BAR_MS, int(time.time() * 1000))
                if len(df) < SWING_MIN_WARMUP_CANDLES:
                    logger.debug(f"[{sym}] Swing ignorado: {len(df)} velas < warmup {SWING_MIN_WARMUP_CANDLES}.")
                    self._fr(DTN, sym, nom, "no_data")
                    continue

                df_feat = self._compute_swing_features(df)
                if df_feat.empty or not self._has_valid_swing_context(df_feat):
                    logger.debug(f"[{sym}] Swing ignorado: features inválidas (sma_200 ausente/zero).")
                    self._fr(DTN, sym, nom, "no_data")
                    continue

                if sym == "BTCUSDT":
                    self._update_btc_regime(int(time.time() * 1000), df_1h=df_feat)

                latest = df_feat.iloc[-1]
                close = float(latest["close"])
                ts = int(latest["timestamp"])
                bar_ref = ts
                bar_id = ts // SWING_BAR_MS
                cached_dir = self._directional_rejected_bars.get((sym, int(bar_id)))
                if cached_dir is not None:
                    self._fr(DTN, sym, ts, cached_dir[1])
                    continue
                self._fi(DTN, sym, ts, "evaluated")
                self._fi(DTN, sym, ts, "candidate")  # day trade: símbolo/barra elegível ao comitê

                if (sym, bar_id) in self._swing_entered_bars or self._swing_entered_bar(sym, bar_id):
                    self._fr(DTN, sym, ts, "bar_limit")
                    continue
                if self._swing_in_cooldown(sym, bar_id):
                    self._fr(DTN, sym, ts, "cooldown")
                    continue

                context = self._build_committee_context(sym, latest, df_feat, ts + SWING_BAR_MS, timeframe="1h")
                core_obj = self.engine.core
                core_dict = getattr(core_obj, "__dict__", {})
                sync_overridden = (
                    "evaluate_multi_strategy" in core_dict
                    and "evaluate_multi_strategy_async" not in core_dict
                )
                if hasattr(core_obj, "evaluate_multi_strategy_async") and not sync_overridden:
                    if self.directional_arbiter_mode == "active":
                        already_audited = (sym, int(bar_id)) in self._arbiter_audited_bars
                        judge_obj = getattr(core_obj, "consensus_judge", None)
                        prev_audit = getattr(judge_obj, "last_audit_record", None)
                        eval_res = await core_obj.evaluate_multi_strategy_async(
                            symbol=sym,
                            current_price=close,
                            context=context,
                            annualized_funding_rate=0.0,  # Carry em standby
                            timestamp=ts,
                            use_llm=(not already_audited),
                            arbiter_mode="active",
                            audit_hold_discordance=self.arbiter_audit_hold_discordance,
                            llm_timeout_override=self.arbiter_loop_budget_s,
                        )
                        new_audit = getattr(judge_obj, "last_audit_record", None)
                        active_dir_sig = eval_res.get("directional_signal") or {}
                        if not already_audited and (
                            (new_audit is not None and new_audit is not prev_audit)
                            or bool(active_dir_sig.get("llm_arbitrated", False))
                            or (
                                "evaluate_multi_strategy_async" in core_dict
                                and self._signal_has_arbiter_discordance(active_dir_sig)
                            )
                        ):
                            self._mark_arbiter_bar_audited(sym, bar_id)
                    else:
                        eval_res = await core_obj.evaluate_multi_strategy_async(
                            symbol=sym,
                            current_price=close,
                            context=context,
                            annualized_funding_rate=0.0,  # Carry em standby
                            timestamp=ts,
                            use_llm=False,
                        )
                        if self.directional_arbiter_mode == "shadow":
                            self._schedule_shadow_arbiter_audit(
                                sym=sym,
                                bar_id=bar_id,
                                ts=ts,
                                eval_res=eval_res,
                                context=context,
                            )
                else:
                    eval_res = core_obj.evaluate_multi_strategy(
                        symbol=sym,
                        current_price=close,
                        context=context,
                        annualized_funding_rate=0.0,  # Carry em standby
                        timestamp=ts,
                    )

                dir_sig = eval_res.get("directional_signal", {})
                if dir_sig.get("direction") in ["BUY", "SELL"] and not dir_sig.get("is_vetoed", False):
                    # Exige confiança institucional (>= SWING_MIN_COMMITTEE_CONFIDENCE, perfil DIRECTIONAL)
                    if dir_sig.get("confidence", 0.0) >= SWING_MIN_COMMITTEE_CONFIDENCE:
                        if self.enforce_directional_sr_filter:
                            sr_block = self._directional_near_sr_blocked(
                                dir_sig["direction"],
                                latest,
                                dir_sig=dir_sig,
                                min_dist_sr_pct=self.directional_min_dist_sr_pct,
                                live_price=self._resolve_live_price(sym, int(time.time() * 1000)),
                            )
                            if sr_block:
                                sr_key = (sym, int(bar_id), str(dir_sig["direction"]))
                                if sr_key not in self._directional_sr_logged_bars:
                                    if len(self._directional_sr_logged_bars) > 500:
                                        min_keep = int(bar_id) - 12
                                        self._directional_sr_logged_bars = {
                                            k for k in self._directional_sr_logged_bars if k[1] >= min_keep
                                        }
                                    self._directional_sr_logged_bars.add(sr_key)
                                    logger.info(
                                        f"[{sym}] DIRECTIONAL {dir_sig['direction']} bloqueado por proximidade de S/R ({sr_block})."
                                    )
                                    reg_cf, votes_cf = self._signal_cf_meta(dir_sig, eval_res.get("regime"))
                                    sl_h, tp_h = self._hypothetical_sl_tp(
                                        "DIRECTIONAL", dir_sig["direction"], close, float(latest.get("atr_14", 0.0) or 0.0),
                                        sl_override=dir_sig.get("stop_loss"), tp_override=dir_sig.get("take_profit"),
                                    )
                                    self._record_counterfactual_reject(
                                        ts + SWING_BAR_MS, "DIRECTIONAL", sym, dir_sig["direction"], close, "gate_blocked",
                                        sl_hyp=sl_h, tp_hyp=tp_h, regime=reg_cf,
                                        sub_rule="directional_near_sr",
                                        agent_votes=votes_cf,
                                    )
                                self._fr(DTN, sym, ts, "gate_blocked")
                                continue
                        if self._count_open_same_dir_majors(dir_sig["direction"]) >= MAX_SAME_DIR_MAJORS:
                            logger.info(f"[{sym}] Swing bloqueado por trava de correlação ({MAX_SAME_DIR_MAJORS} majors {dir_sig['direction']} já abertos).")
                            self._fr(DTN, sym, ts, "margin")
                            continue
                        self._fi(DTN, sym, ts, "committee_agree")
                        self._fi(DTN, sym, ts, "confidence_ok")
                        # Contrato: TradeSignal.position_size vem do core em UNIDADES do ativo;
                        # o engine interpreta como NOTIONAL em USD -> converte aqui (senão
                        # BTC 0.55 virava $0.55 e a ordem era rejeitada por margem < $10).
                        # Lote = margem (paper_lot_usd); notional = margem x alavancagem do Smart Trader.
                        sl_dist = abs(close - float(dir_sig.get("stop_loss", close)))
                        s1_risk_mode = bool(getattr(self.engine, "risk_per_trade_pct", None))
                        lev = decide_leverage(
                            float(dir_sig.get("confidence", 0.0)),
                            atr_pct=float(latest.get("atr_14", 0.0)) / close if close > 0 else 0.0,
                            regime_alignment=self._regime_aligned(dir_sig["direction"], latest),
                            timeframe="1h",
                            is_vetoed=bool(dir_sig.get("is_vetoed", False)),
                            max_leverage=SWING_MAX_LEVERAGE if s1_risk_mode else MAX_LEVERAGE,
                        )
                        if s1_risk_mode and hasattr(self.engine, "_lot_margin"):
                            sl_dist_pct = (sl_dist / close) if close > 0 else 0.01
                            tmp_sig = TradeSignal(**{**dir_sig, "position_size": self.engine.paper_lot_usd})
                            est_margin, _ = self.engine._lot_margin(
                                tmp_sig, lev, 0.50, sl_distance_pct=sl_dist_pct, risk_scale=1.0, current_price=close
                            )
                            notional = est_margin * lev
                        else:
                            notional = min(self.engine.paper_lot_usd, self.engine.available_margin * 0.95) * lev
                        dir_sig = {**dir_sig, "position_size": notional, "risk_dollars": (notional / close) * sl_dist}
                        sig = TradeSignal(**dir_sig)
                        self._fi(DTN, sym, ts, "risk_ok")
                        if not self._flow_gate("DIRECTIONAL", sym, sig.direction, sig, lev, close,
                                               float(latest.get("atr_14", 0.0) or 0.0), bar_ts=ts):
                            reg_cf, votes_cf = self._signal_cf_meta(sig, eval_res.get("regime"))
                            self._record_counterfactual_reject(
                                ts + SWING_BAR_MS, "DIRECTIONAL", sym, sig.direction, close, "gate_blocked",
                                sl_hyp=sig.stop_loss, tp_hyp=sig.take_profit,
                                regime=reg_cf,
                                agent_votes=votes_cf,
                                micro_snapshot=self._matched_tape_features(sym, "DIRECTIONAL"),
                            )
                            self._fr(DTN, sym, ts, "gate_blocked")
                            continue
                        self._fi(DTN, sym, ts, "gate_passed")
                        lt = self.last_tape or {}
                        tape_feats = (lt.get("features") or {}) if (lt.get("symbol") == sym and lt.get("strategy_type") == "DIRECTIONAL") else {}
                        if "spread_bps" in tape_feats and tape_feats["spread_bps"] is not None:
                            sig_metrics = dict(sig.metrics or {})
                            sig_metrics["spread_bps"] = tape_feats["spread_bps"]
                            sig = replace(sig, metrics=sig_metrics)
                        pos = self.engine.execute_directional_signal(sig, current_price=close, timestamp=ts, leverage=lev, maker_entry=self.directional_maker_entry)
                        if not pos:
                            self._fr_open(DTN, sym, ts)
                        if pos:
                            self._swing_entered_bars.add((sym, bar_id))
                            self._update_last_tick_bar_ts_on_open(sym, pos)
                            self._fi(DTN, sym, ts, "executed")
                            logger.info(f"[{sym}] SWING TRADE DISPARADO: {sig.direction} @ ${close:,.2f}")
                    else:
                        reg_cf, votes_cf = self._signal_cf_meta(dir_sig, eval_res.get("regime"))
                        sl_h, tp_h = self._hypothetical_sl_tp(
                            "DIRECTIONAL", dir_sig["direction"], close, float(latest.get("atr_14", 0.0) or 0.0),
                            sl_override=dir_sig.get("stop_loss"), tp_override=dir_sig.get("take_profit"),
                        )
                        self._record_counterfactual_reject(
                            ts + SWING_BAR_MS, "DIRECTIONAL", sym, dir_sig["direction"], close, "low_confidence",
                            sl_hyp=sl_h, tp_hyp=tp_h, regime=reg_cf,
                            agent_votes=votes_cf,
                        )
                        self._remember_directional_bar_rejection(sym, bar_id, ts, "low_confidence")
                        self._fr(DTN, sym, ts, "low_confidence")
                else:
                    rej_stage = (
                        "veto"
                        if (bool(dir_sig.get("is_vetoed")) or dir_sig.get("direction") in ["BUY", "SELL"])
                        else "committee_disagree"
                    )
                    reg_cf, votes_cf = self._signal_cf_meta(dir_sig, eval_res.get("regime"))
                    cand_side = self._infer_candidate_side(dir_sig, votes_cf)
                    if cand_side in ("BUY", "SELL"):
                        sl_h, tp_h = self._hypothetical_sl_tp(
                            "DIRECTIONAL", cand_side, close, float(latest.get("atr_14", 0.0) or 0.0),
                            sl_override=dir_sig.get("stop_loss"), tp_override=dir_sig.get("take_profit"),
                        )
                        self._record_counterfactual_reject(
                            ts + SWING_BAR_MS, "DIRECTIONAL", sym, cand_side, close, rej_stage,
                            sl_hyp=sl_h, tp_hyp=tp_h, regime=reg_cf,
                            agent_votes=votes_cf,
                        )
                    self._remember_directional_bar_rejection(sym, bar_id, ts, rej_stage)
                    self._fr(DTN, sym, ts, rej_stage)
            except Exception as e:
                self._fr(DTN, sym, bar_ref, "other")
                logger.debug(f"Aviso ao avaliar swing para {sym}: {e}")

    async def evaluate_swing_4h_opportunities(self) -> None:
        """Avalia saídas Ch10 e entradas Swing 4h Donchian40/ExitCh10 em paralelo aos demais motores."""
        S4N = "SWING_4H"
        now_ts = int(time.time() * 1000)
        nom = self._nominal_bar(now_ts, SWING_4H_BAR_MS)

        async def _fetch_4h(sym: str) -> pd.DataFrame:
            df_1h = await self.loader.get_candles(sym, "1h", limit=SWING_4H_CANDLE_LIMIT, exchange="binance")
            if df_1h is None or len(df_1h) < SWING_4H_MIN_CLOSED_4H * 4:
                df_bg = await self.loader.get_candles(sym, "1h", limit=SWING_4H_CANDLE_LIMIT, exchange="bitget")
                if df_bg is not None and not df_bg.empty and (df_1h is None or len(df_bg) > len(df_1h)):
                    df_1h = df_bg
            df_4h = resample_1h_to_closed_4h(df_1h, now_ms=now_ts)
            if df_4h.empty:
                return df_4h
            if hasattr(self.loader, "persist_resampled_4h"):
                latest_4h_ts = int(df_4h["timestamp"].iloc[-1])
                if (sym, latest_4h_ts) not in self._synced_4h_bars:
                    try:
                        self.loader.persist_resampled_4h(sym, df_4h, exchange="binance", now_ms=now_ts)
                        if len(self._synced_4h_bars) > 500:
                            min_keep_ts = latest_4h_ts - 12 * SWING_4H_BAR_MS
                            self._synced_4h_bars = {k for k in self._synced_4h_bars if k[1] >= min_keep_ts}
                        self._synced_4h_bars.add((sym, latest_4h_ts))
                    except Exception as exc:  # noqa: BLE001
                        logger.debug(f"[{sym}] Aviso ao persistir 4h reamostrado: {exc}")
            return compute_swing_4h_indicators(df_4h)

        fetched_4h: Dict[str, pd.DataFrame] = {}

        # 1. Saída Ch10 avaliada primeiro (nunca bloqueada por breaker/cota/margem)
        for pos in list(self.engine.positions.values()):
            if pos.status != "OPEN" or pos.strategy_type != "SWING_4H":
                continue
            sym = pos.symbol
            try:
                df_4h = await _fetch_4h(sym)
                fetched_4h[sym] = df_4h
                if len(df_4h) >= 12:
                    latest = df_4h.iloc[-1]
                    bar_close_ts = int(latest["timestamp"]) + SWING_4H_BAR_MS
                    if bar_close_ts > pos.entry_timestamp:
                        exit_hit, exit_why = should_exit_swing_4h_channel(df_4h, pos.side)
                        if exit_hit:
                            close_px = float(latest["close"])
                            t = self.engine.close_position(
                                pos.position_id, close_px, bar_close_ts, reason="CHANNEL_EXIT_10"
                            )
                            if t:
                                self._last_tick_bar_ts[sym] = max(self._last_tick_bar_ts.get(sym, 0), bar_close_ts - 1)
                                logger.info(
                                    f"[{sym}] SWING_4H CHANNEL_EXIT_10 ({pos.side}) @ ${close_px:,.2f} | "
                                    f"PnL: ${t.pnl:+.2f} | {exit_why}"
                                )
                        else:
                            bar_h = float(latest["high"])
                            bar_l = float(latest["low"])
                            raw_atr = latest.get("atr_14")
                            live_atr = float(raw_atr) if pd.notna(raw_atr) else 0.0
                            ratcheted = self.engine.ratchet_swing_4h_closed_bar(
                                pos.position_id, bar_h, bar_l, live_atr, bar_close_ts
                            )
                            if ratcheted:
                                logger.info(
                                    f"[{sym}] SWING_4H CH1 trail atualizado ({pos.side}) -> "
                                    f"SL=${pos.stop_loss:,.2f} (live_atr4h={live_atr:.4f})"
                                )
            except Exception as e:
                logger.warning(f"Aviso ao avaliar saída Ch10 SWING_4H para {sym}: {e}")

        # 2. Curto-circuito de breaker (somente para novas entradas)
        if self._breaker_short_circuit("SWING_4H", S4N, self.core_symbols, nom):
            return

        for sym in self.core_symbols:
            bar_ref = nom
            try:
                if any(p.symbol == sym and p.strategy_type == "SWING_4H" and p.status == "OPEN" for p in self.engine.positions.values()):
                    self._fr(S4N, sym, nom, "margin")
                    continue
                open_count = len([p for p in self.engine.positions.values() if p.status == "OPEN"])
                if self.engine.max_concurrent_positions is not None and open_count >= self.engine.max_concurrent_positions:
                    self._fr(S4N, sym, nom, "margin")
                    break
                can_exec, _cb_reason = self.engine.can_execute_directional(now_ts)
                if not can_exec:
                    self._fr(S4N, sym, nom, "breaker" if "Circuit Breaker" in _cb_reason else "quota")
                    break

                swing_4h_stale_limit = 0 if type(self.loader).__name__ == "FakeLoader" else SWING_4H_STALE_BAR_MAX_AGE_MS
                expected_closed_bar_id = (nom // SWING_4H_BAR_MS) - 1
                if (
                    swing_4h_stale_limit > 0
                    and (sym, expected_closed_bar_id) in self._swing_4h_evaluated_bars
                    and (now_ts - nom) > swing_4h_stale_limit
                ):
                    continue

                df_4h = fetched_4h.get(sym)
                if df_4h is None:
                    df_4h = await _fetch_4h(sym)
                    if df_4h is not None:
                        fetched_4h[sym] = df_4h
                if df_4h is None or len(df_4h) < SWING_4H_MIN_CLOSED_4H:
                    logger.debug(
                        f"[{sym}] SWING_4H ignorado: {0 if df_4h is None else len(df_4h)} velas 4h (< {SWING_4H_MIN_CLOSED_4H})."
                    )
                    self._fr(S4N, sym, nom, "no_data")
                    continue

                latest = df_4h.iloc[-1]
                ts = int(latest["timestamp"])
                bar_ref = ts
                bar_id = ts // SWING_4H_BAR_MS
                bar_close_ts = ts + SWING_4H_BAR_MS
                bar_age_ms = now_ts - bar_close_ts
                if swing_4h_stale_limit > 0 and bar_age_ms > swing_4h_stale_limit:
                    if int(bar_id) >= expected_closed_bar_id and (sym, int(bar_id)) in self._swing_4h_evaluated_bars:
                        continue
                    logger.debug(
                        f"[{sym}] SWING_4H ignorado: vela 4h fechada há {bar_age_ms/1000:.1f}s "
                        f"(> {swing_4h_stale_limit/1000}s, stale bar)."
                    )
                    self._fr(S4N, sym, ts, "stale_bar")
                    continue

                self._fi(S4N, sym, ts, "evaluated")
                if (sym, bar_id) in self._swing_4h_entered_bars or self._swing_4h_entered_bar(sym, bar_id):
                    self._mark_evaluated_bar(self._swing_4h_evaluated_bars, sym, bar_id)
                    self._fr(S4N, sym, ts, "bar_limit")
                    continue
                if self.engine.is_in_cooldown(
                    sym, bar_id, SWING_4H_COOLDOWN_BARS, SWING_4H_BAR_MS, strategy_type="SWING_4H"
                ):
                    self._mark_evaluated_bar(self._swing_4h_evaluated_bars, sym, bar_id)
                    self._fr(S4N, sym, ts, "cooldown")
                    continue

                trig = evaluate_swing_4h_entry(df_4h)
                if trig is None:
                    self._mark_evaluated_bar(self._swing_4h_evaluated_bars, sym, bar_id)
                    self._fr(S4N, sym, ts, "no_trigger")
                    continue

                direction, why, metrics = trig
                if self._count_open_same_dir_majors(direction, strategy_type="SWING_4H", symbols=self.core_symbols) >= MAX_SAME_DIR_MAJORS:
                    logger.info(f"[{sym}] SWING_4H bloqueado por trava de correlação ({MAX_SAME_DIR_MAJORS} SWING_4H {direction} já abertos).")
                    self._mark_evaluated_bar(self._swing_4h_evaluated_bars, sym, bar_id)
                    self._fr(S4N, sym, ts, "gate_blocked")
                    continue
                close = float(metrics["close"])
                atr = float(metrics["atr_14"])
                sgn = 1.0 if direction == "BUY" else -1.0
                self._fi(S4N, sym, ts, "candidate")

                conf = 0.75
                cons_score = sgn * 0.75
                lev = min(
                    SWING_4H_MAX_LEVERAGE,
                    decide_leverage(
                        conf,
                        atr_pct=atr / close if close > 0 else 0.0,
                        regime_alignment=True,
                        timeframe="4h",
                        max_leverage=SWING_4H_MAX_LEVERAGE,
                    ),
                )
                sl_price = close - sgn * SWING_4H_SL_ATR_MULT * atr
                sl_dist = abs(close - sl_price)
                sl_dist_pct = (sl_dist / close) if close > 0 else 0.02
                sim_settings = self.engine.get_simulation_settings() if hasattr(self.engine, "get_simulation_settings") else {}
                default_meta_mode = getattr(self.swing_4h_meta_sizer, "mode", "active")
                raw_meta_mode = str((sim_settings or {}).get("swing_4h_meta_sizing_mode") or default_meta_mode).lower()
                meta_mode = raw_meta_mode if raw_meta_mode in ("shadow", "active") else default_meta_mode
                meta_ctx: Dict[str, Any] = {}
                if self.enable_live_context_enrichment and getattr(self, "context_enricher", None) is not None:
                    try:
                        meta_ctx = self.context_enricher.enrich(sym, {}, None, ts + SWING_4H_BAR_MS) or {}
                    except Exception as exc:  # noqa: BLE001
                        logger.debug(f"[{sym}] Aviso ao enriquecer contexto meta SWING_4H: {exc}")
                breadth_syms = list(
                    dict.fromkeys(
                        list(self.core_symbols)
                        + list(getattr(self.swing_4h_meta_sizer, "train_symbols", ()))
                    )
                )
                for _s in breadth_syms:
                    if fetched_4h.get(_s) is None:
                        try:
                            _s_df = await _fetch_4h(_s)
                            if _s_df is not None and not _s_df.empty:
                                fetched_4h[_s] = _s_df
                        except Exception as exc:  # noqa: BLE001
                            logger.debug(f"[{_s}] Aviso ao buscar 4h para contexto meta SWING_4H: {exc}")
                meta_res = await asyncio.to_thread(
                    self.swing_4h_meta_sizer.score_entry,
                    sym,
                    direction,
                    fetched_4h,
                    meta_ctx,
                    ts + SWING_4H_BAR_MS,
                    mode_override=meta_mode,
                )
                risk_scale = float(meta_res.get("applied_mult", 1.0))
                tmp_sig = TradeSignal(
                    signal_id=f"swing4h_{sym}_{bar_id}",
                    timestamp=ts,
                    symbol=sym,
                    direction=direction,
                    entry_price=close,
                    stop_loss=sl_price,
                    take_profit=0.0,
                    atr=atr,
                    confidence=conf,
                    consensus_score=cons_score,
                    position_size=self.engine.paper_lot_usd,
                    risk_dollars=0.0,
                    rationale=why,
                    metrics={
                        "regime_alignment": True,
                        "meta_sizing_mode": meta_res["mode"],
                        "meta_prob": meta_res["meta_prob"],
                        "meta_size_mult": meta_res["meta_size_mult"],
                        "vol_target_mult": meta_res["vol_target_mult"],
                        "atr_risk_parity_mult": meta_res["atr_risk_parity_mult"],
                        "rs_14d_mult": meta_res["rs_14d_mult"],
                        "combined_shadow_mult": meta_res["combined_shadow_mult"],
                        "applied_mult": risk_scale,
                    },
                )
                if hasattr(self.engine, "_lot_margin"):
                    est_margin, _ = self.engine._lot_margin(
                        tmp_sig, lev, 0.25, sl_distance_pct=sl_dist_pct, risk_scale=risk_scale, current_price=close
                    )
                    notional = est_margin * lev
                else:
                    notional = min(self.engine.paper_lot_usd * risk_scale, self.engine.available_margin * 0.95) * lev
                sig = replace(
                    tmp_sig,
                    position_size=notional,
                    risk_dollars=(notional / close) * sl_dist if close > 0 else 0.0,
                )
                self._fi(S4N, sym, ts, "confidence_ok")
                self._fi(S4N, sym, ts, "risk_ok")
                self._fi(S4N, sym, ts, "gate_passed")
                pos = self.engine.execute_swing_4h_signal(
                    sig, current_price=close, timestamp=ts, leverage=lev, risk_scale_mult=risk_scale,
                )
                self.swing_4h_meta_sizer.record_telemetry(
                    ts, sym, direction, meta_res, position_id=pos.position_id if pos else None
                )
                if not pos:
                    self._fr_open(S4N, sym, ts)
                else:
                    self._mark_evaluated_bar(self._swing_4h_evaluated_bars, sym, bar_id)
                    self._swing_4h_entered_bars.add((sym, bar_id))
                    self._update_last_tick_bar_ts_on_open(sym, pos)
                    self._fi(S4N, sym, ts, "executed")
                    logger.info(
                        f"[{sym}] SWING_4H DISPARADO: {direction} @ ${close:,.2f} | "
                        f"lev {pos.leverage:g}x | SL ${pos.stop_loss:,.2f} | {why}"
                    )
            except Exception as e:
                self._fr(S4N, sym, bar_ref, "other")
                logger.warning(f"Aviso ao avaliar SWING_4H para {sym}: {e}")

    TRAINING_MAJORS_REFRESH_INTERVAL_S = TRAINING_MAJORS_REFRESH_INTERVAL_S

    async def _refresh_training_majors_1h(
        self,
        symbols: Optional[Sequence[str]] = None,
        limit: int = 200,
    ) -> Dict[str, int]:
        """Atualiza candles 1h em market_cache.db para os majors de treino ML/Meta-Sizer (8M), com fallback Bitget."""
        from learning_tracker import ML_1H_TRAINING_SYMBOLS

        target_symbols = list(ML_1H_TRAINING_SYMBOLS) if symbols is None else list(symbols)
        refreshed: Dict[str, int] = {}
        for sym in target_symbols:
            try:
                df = await self.loader.get_candles(sym, "1h", limit=limit, exchange="binance")
                if df is None or df.empty:
                    df = await self.loader.get_candles(sym, "1h", limit=limit, exchange="bitget")
                refreshed[sym] = int(len(df)) if df is not None and not df.empty else 0
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"[TRAINING MAJORS 1H] Falha ao atualizar {sym}: {exc}")
                refreshed[sym] = 0
        return refreshed

    async def _maybe_refresh_non_scalp_training_majors_1h(
        self,
        now_s: Optional[float] = None,
        limit: int = 200,
    ) -> Dict[str, int]:
        """Atualiza a cada 4h apenas os majors de treino fora do SCALP live (ex.: XRPUSDT, AAVEUSDT)."""
        from learning_tracker import ML_1H_TRAINING_SYMBOLS

        now = time.time() if now_s is None else float(now_s)
        if (
            self._last_training_majors_refresh_s > 0.0
            and (now - self._last_training_majors_refresh_s) < self.TRAINING_MAJORS_REFRESH_INTERVAL_S
        ):
            return {}
        scalp_set = set(self.scalp_symbols)
        extras = [s for s in ML_1H_TRAINING_SYMBOLS if s not in scalp_set]
        self._last_training_majors_refresh_s = now
        if not extras:
            return {}
        return await self._refresh_training_majors_1h(symbols=extras, limit=limit)

    def _default_retrain_model_dir(
        self,
        db_path: Optional[str] = None,
        model_dir: Optional[str] = None,
    ) -> str:
        if model_dir:
            return model_dir
        if isinstance(self.loader, DataLoader):
            return os.path.join(BASE_DIR, "models")
        eff_db = os.path.abspath(db_path or self.engine.db_path)
        return os.path.join(os.path.dirname(eff_db), "models_test")

    def _terminate_ml_retrain_proc(self, grace_s: float = 2.0) -> None:
        """Encerra com segurança o subprocesso ativo de retreinamento ML (SIGTERM -> grace -> SIGKILL)."""
        lock = getattr(self, "_ml_retrain_proc_lock", None)
        ctx = lock if lock is not None else contextlib.nullcontext()
        with ctx:
            proc = getattr(self, "_ml_retrain_proc", None)
            if proc is None:
                return
            try:
                if proc.poll() is None:
                    sent_pg = False
                    pid = getattr(proc, "pid", None)
                    if isinstance(pid, int) and pid > 0 and hasattr(os, "killpg") and hasattr(os, "getpgid"):
                        try:
                            os.killpg(os.getpgid(pid), signal.SIGTERM)
                            sent_pg = True
                        except ProcessLookupError as exc:
                            logger.debug(f"[ML EVOLUTION 24H] Processo pid={pid} não encontrado em killpg(SIGTERM): {exc}")
                        except OSError as exc:
                            logger.debug(f"[ML EVOLUTION 24H] killpg(SIGTERM) indisponível para pid={pid}: {exc}")
                    if not sent_pg and proc.poll() is None:
                        try:
                            proc.terminate()
                        except OSError as exc:
                            logger.debug(f"[ML EVOLUTION 24H] proc.terminate() aviso para pid={pid}: {exc}")

                    try:
                        proc.wait(timeout=max(0.05, float(grace_s)))
                    except subprocess.TimeoutExpired:
                        if proc.poll() is None:
                            killed_pg = False
                            if isinstance(pid, int) and pid > 0 and hasattr(os, "killpg") and hasattr(os, "getpgid"):
                                try:
                                    os.killpg(os.getpgid(pid), signal.SIGKILL)
                                    killed_pg = True
                                except ProcessLookupError as exc:
                                    logger.debug(f"[ML EVOLUTION 24H] Processo pid={pid} já encerrado antes de SIGKILL: {exc}")
                                except OSError as exc:
                                    logger.debug(f"[ML EVOLUTION 24H] killpg(SIGKILL) indisponível para pid={pid}: {exc}")
                            if not killed_pg and proc.poll() is None:
                                try:
                                    proc.kill()
                                except OSError as exc:
                                    logger.debug(f"[ML EVOLUTION 24H] proc.kill() aviso para pid={pid}: {exc}")
                            try:
                                proc.wait(timeout=2.0)
                            except (subprocess.TimeoutExpired, OSError) as exc:
                                logger.debug(f"[ML EVOLUTION 24H] Aviso aguardando reap após SIGKILL (pid={pid}): {exc}")
                    except OSError as exc:
                        logger.debug(f"[ML EVOLUTION 24H] Aviso aguardando encerramento do worker (pid={pid}): {exc}")
            finally:
                if getattr(self, "_ml_retrain_proc", None) is proc:
                    self._ml_retrain_proc = None

    @staticmethod
    def _format_wf_metrics_summary(rep: Dict[str, Any]) -> str:
        """Formata métricas OOS Walk-Forward (N, F1, ECE, LogLoss, AUC, shares) quando presentes."""
        if not isinstance(rep, dict):
            return ""
        parts: List[str] = []
        n_samples = rep.get("samples_evaluated")
        if n_samples is not None:
            try:
                parts.append(f"N={int(n_samples)}")
            except (TypeError, ValueError) as exc:
                logger.debug(f"Ignorando samples_evaluated inválido no resumo WF: {exc}")
        for label, keys in (
            ("F1", ("challenger_f1_macro", "f1_macro")),
            ("ECE", ("challenger_ece", "ece")),
            ("LogLoss", ("challenger_log_loss", "log_loss")),
            ("AUC", ("challenger_roc_auc_ovr", "roc_auc_ovr")),
        ):
            for key in keys:
                val = rep.get(key)
                if val is not None:
                    try:
                        parts.append(f"{label}={float(val):.4f}")
                    except (TypeError, ValueError) as exc:
                        logger.debug(f"Ignorando métrica WF inválida ({key}): {exc}")
                    break
        shares = rep.get("predicted_class_shares")
        if isinstance(shares, dict) and shares:
            clean_shares: Dict[str, float] = {}
            for k, v in shares.items():
                try:
                    clean_shares[str(k)] = round(float(v), 4)
                except (TypeError, ValueError):
                    continue
            if clean_shares:
                parts.append(f"predicted_class_shares={clean_shares}")
        return " | ".join(parts)

    def _run_ml_retrain_subprocess(
        self,
        mode: str,
        db_path: str,
        model_dir: str,
        timeout_s: float = 1200.0,
    ) -> Dict[str, Dict[str, Any]]:
        """Executa `scripts/ml_retrain_worker.py` em subprocesso isolado sem deadlock de pipes."""
        if getattr(self, "_shutdown_requested", False):
            return {}
        worker_script = os.path.join(BASE_DIR, "scripts", "ml_retrain_worker.py")
        cmd = [
            sys.executable,
            worker_script,
            "--mode",
            str(mode),
            "--db-path",
            str(db_path),
            "--model-dir",
            str(model_dir),
            "--calibration",
            "platt",
        ]
        lock = getattr(self, "_ml_retrain_proc_lock", None)
        proc: Optional[subprocess.Popen] = None
        stdout_raw = ""
        stderr_raw = ""
        rc: Optional[int] = None
        timed_out = False
        aborted_by_shutdown = False
        stderr_file = tempfile.TemporaryFile(mode="w+t", encoding="utf-8")
        try:
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=BASE_DIR,
                    stdout=subprocess.PIPE,
                    stderr=stderr_file,
                    text=True,
                    start_new_session=True,
                )
            except OSError as exc:
                logger.warning(f"[ML EVOLUTION 24H:{mode}] Falha ao iniciar subprocesso de retreinamento: {exc}")
                return {"error": {"status": "ERROR", "mode": str(mode), "returncode": None, "error": str(exc)}}

            if lock is not None:
                with lock:
                    self._ml_retrain_proc = proc
            else:
                self._ml_retrain_proc = proc

            start_mono = time.monotonic()
            poll_sleep_s = min(0.25, max(0.01, float(timeout_s) / 4.0))
            while proc.poll() is None:
                if getattr(self, "_shutdown_requested", False):
                    aborted_by_shutdown = True
                    self._terminate_ml_retrain_proc()
                    break
                if (time.monotonic() - start_mono) >= float(timeout_s):
                    timed_out = True
                    self._terminate_ml_retrain_proc()
                    break
                time.sleep(poll_sleep_s)

            rc = proc.poll()
            if proc.stdout is not None:
                stdout_raw = proc.stdout.read() or ""
            stderr_file.seek(0)
            stderr_raw = stderr_file.read() or ""
        finally:
            if proc is not None:
                if proc.stdout is not None:
                    try:
                        proc.stdout.close()
                    except OSError as exc:
                        logger.debug(f"[ML EVOLUTION 24H:{mode}] Aviso ao fechar stdout do subprocesso: {exc}")
                if proc.poll() is None:
                    self._terminate_ml_retrain_proc()
                if lock is not None:
                    with lock:
                        if self._ml_retrain_proc is proc:
                            self._ml_retrain_proc = None
                elif getattr(self, "_ml_retrain_proc", None) is proc:
                    self._ml_retrain_proc = None
            try:
                stderr_file.close()
            except OSError as exc:
                logger.debug(f"[ML EVOLUTION 24H:{mode}] Aviso ao fechar stderr tempfile do subprocesso: {exc}")

        stderr_tail = "\n".join((stderr_raw or "").strip().splitlines()[-10:])[-800:]
        if timed_out:
            logger.warning(
                f"[ML EVOLUTION 24H:{mode}] Timeout ({timeout_s:.1f}s) no subprocesso ML (rc={rc}). "
                f"stderr_tail={stderr_tail!r}"
            )
            return {
                "error": {
                    "status": "ERROR",
                    "mode": str(mode),
                    "returncode": rc,
                    "error": f"timeout ({timeout_s}s)",
                    "stderr_tail": stderr_tail,
                }
            }
        if aborted_by_shutdown or (rc != 0 and getattr(self, "_shutdown_requested", False)):
            logger.info(f"[ML EVOLUTION 24H:{mode}] Subprocesso de retreinamento encerrado por shutdown (rc={rc}).")
            return {}

        report_key = "reports_15m" if str(mode) == "15m" else "reports_1h"
        non_empty_lines = [ln.strip() for ln in stdout_raw.splitlines() if ln.strip()]
        if rc != 0 or not non_empty_lines:
            logger.warning(
                f"[ML EVOLUTION 24H:{mode}] Subprocesso ML retornou erro (rc={rc}, lines={len(non_empty_lines)}). "
                f"stderr_tail={stderr_tail!r}"
            )
            return {
                "error": {
                    "status": "ERROR",
                    "mode": str(mode),
                    "returncode": rc,
                    "error": "nonzero_returncode_or_empty_stdout",
                    "stderr_tail": stderr_tail,
                }
            }

        try:
            payload = json.loads(non_empty_lines[-1])
        except json.JSONDecodeError as exc:
            logger.warning(
                f"[ML EVOLUTION 24H:{mode}] Falha ao decodificar JSON do worker ML ({exc}, rc={rc}). "
                f"stderr_tail={stderr_tail!r}"
            )
            return {
                "error": {
                    "status": "ERROR",
                    "mode": str(mode),
                    "returncode": rc,
                    "error": f"json_decode_error: {exc}",
                    "stderr_tail": stderr_tail,
                }
            }

        if not isinstance(payload, dict) or not isinstance(payload.get(report_key), dict):
            logger.warning(
                f"[ML EVOLUTION 24H:{mode}] Payload JSON sem chave válida '{report_key}' (rc={rc}). "
                f"stderr_tail={stderr_tail!r}"
            )
            return {
                "error": {
                    "status": "ERROR",
                    "mode": str(mode),
                    "returncode": rc,
                    "error": f"missing_key:{report_key}",
                    "stderr_tail": stderr_tail,
                }
            }

        raw_reports: Dict[str, Any] = payload[report_key]
        reports: Dict[str, Dict[str, Any]] = {}
        log_prefix = "[ML EVOLUTION 24H:15m" if str(mode) == "15m" else "[ML EVOLUTION 24H"
        wf_markers = ("Walk-Forward", "ECE=", "predicted_class_shares", "F1")
        wf_lines = [
            ln.strip()
            for ln in (stderr_raw or "").splitlines()
            if ln.strip() and any(marker in ln for marker in wf_markers)
        ]
        if wf_lines:
            wf_diag = "\n".join(wf_lines[-10:])[:1200]
            logger.info(f"{log_prefix}:{mode}] WF stderr summary:\n{wf_diag}")

        for mt, rep in raw_reports.items():
            rep_dict = rep if isinstance(rep, dict) else {"status": "ERROR", "model_type": str(mt), "error": repr(rep)}
            reports[str(mt)] = rep_dict
            detail = rep_dict.get("rationale") or rep_dict.get("reason") or rep_dict.get("error")
            wf_summary = self._format_wf_metrics_summary(rep_dict)
            suffix = f" | {wf_summary}" if wf_summary else ""
            if rep_dict.get("status") == "ERROR":
                logger.warning(f"{log_prefix}:{mt}] Falha no retreinamento: {detail}{suffix}")
            else:
                logger.info(f"{log_prefix}:{mt}] {rep_dict.get('status')}: {detail}{suffix}")
        return reports

    def _run_daily_ml_retrain_models(self, db_path: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
        """Executa ciclo Champion-Challenger (Platt, 8 Majors) para ambos modelos 1h (lgbm e rf) sem falha silenciosa."""
        if getattr(self, "_shutdown_requested", False):
            logger.info("[ML EVOLUTION 24H] Shutdown ativo; pulando retreino 1h.")
            return {}
        eff_db = db_path or self.engine.db_path
        eff_model_dir = self._default_retrain_model_dir(db_path, None)
        if getattr(self, "use_subprocess_ml_retrain", False):
            reports = self._run_ml_retrain_subprocess("1h", eff_db, eff_model_dir)
        else:
            from learning_tracker import ModelEvolutionManager

            mgr = ModelEvolutionManager(
                db_path=eff_db,
                model_dir=eff_model_dir,
            )
            reports = {}
            for mt in ("lgbm", "rf"):
                if getattr(self, "_shutdown_requested", False):
                    logger.info(f"[ML EVOLUTION 24H:{mt}] Retreinamento interrompido antes do modelo {mt} por shutdown.")
                    break
                try:
                    rep = mgr.run_retraining_cycle(model_type=mt, calibration_method="platt")
                    reports[mt] = rep
                    detail = rep.get("rationale") or rep.get("reason")
                    wf_summary = self._format_wf_metrics_summary(rep)
                    suffix = f" | {wf_summary}" if wf_summary else ""
                    logger.info(f"[ML EVOLUTION 24H:{mt}] {rep.get('status')}: {detail}{suffix}")
                except Exception as exc:  # noqa: BLE001
                    logger.warning(f"[ML EVOLUTION 24H:{mt}] Falha no retreinamento: {exc}")
                    reports[mt] = {"status": "ERROR", "model_type": mt, "error": str(exc)}
        if any(isinstance(rep, dict) and rep.get("status") == "PROMOTED" for rep in reports.values()):
            TechnicalAgent.invalidate_default_model_cache()
        return reports

    def _run_daily_ml_retrain_15m(
        self,
        db_path: Optional[str] = None,
        model_dir: Optional[str] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Executa ciclo Champion-Challenger 15m SCALP (lgbm e rf) e invalida cache se promovido."""
        if getattr(self, "_shutdown_requested", False):
            logger.info("[ML EVOLUTION 24H:15m] Shutdown ativo; pulando retreino 15m.")
            return {}
        eff_db = db_path or self.engine.db_path
        eff_model_dir = self._default_retrain_model_dir(db_path, model_dir)
        if getattr(self, "use_subprocess_ml_retrain", False):
            reports = self._run_ml_retrain_subprocess("15m", eff_db, eff_model_dir)
        else:
            from learning_tracker import ModelEvolutionManager

            mgr = ModelEvolutionManager(
                db_path=eff_db,
                model_dir=eff_model_dir,
            )
            reports = {}
            for mt in ("lgbm", "rf"):
                if getattr(self, "_shutdown_requested", False):
                    logger.info(f"[ML EVOLUTION 24H:15m:{mt}] Retreinamento 15m interrompido antes de {mt} por shutdown.")
                    break
                try:
                    rep = mgr.run_15m_retraining_cycle(model_type=mt, calibration_method="platt")
                    reports[mt] = rep
                    detail = rep.get("rationale") or rep.get("reason")
                    wf_summary = self._format_wf_metrics_summary(rep)
                    suffix = f" | {wf_summary}" if wf_summary else ""
                    logger.info(f"[ML EVOLUTION 24H:15m:{mt}] {rep.get('status')}: {detail}{suffix}")
                except Exception as exc:  # noqa: BLE001
                    logger.warning(f"[ML EVOLUTION 24H:15m:{mt}] Falha no retreinamento 15m: {exc}")
                    reports[mt] = {"status": "ERROR", "model_type": mt, "error": str(exc)}
        if any(isinstance(rep, dict) and rep.get("status") == "PROMOTED" for rep in reports.values()):
            self.invalidate_scalp_ml15_cache()
        return reports

    def _mark_arbiter_bar_audited(self, sym: str, bar_id: int) -> None:
        if len(self._arbiter_audited_bars) > 500:
            min_keep = int(bar_id) - 12
            self._arbiter_audited_bars = {
                k for k in self._arbiter_audited_bars if k[1] >= min_keep
            }
        self._arbiter_audited_bars.add((sym, int(bar_id)))

    @staticmethod
    def _extract_arbiter_signals(dir_sig: Optional[Dict[str, Any]]) -> List[AgentSignal]:
        if not isinstance(dir_sig, dict):
            return []
        raw_agents = dir_sig.get("contributing_agents") or []
        if not isinstance(raw_agents, (list, tuple)):
            return []
        signals: List[AgentSignal] = []
        for entry in raw_agents:
            if not isinstance(entry, dict) or not entry.get("agent_name"):
                continue
            try:
                signals.append(
                    AgentSignal(
                        agent_name=str(entry["agent_name"]),
                        direction=str(entry.get("direction", "HOLD")),
                        confidence=float(entry.get("confidence", 0.5)),
                        weight=float(entry.get("weight", 1.0)),
                        rationale=str(entry.get("rationale", "")),
                        is_veto=bool(entry.get("is_veto", False)),
                        metrics=dict(entry.get("metrics") or {}),
                    )
                )
            except Exception as exc:
                logger.debug(
                    "Ignorando entrada malformada em contributing_agents para árbitro: %s (%r)",
                    exc,
                    entry,
                )
                continue
        return signals

    def _signal_has_arbiter_discordance(
        self,
        dir_sig: Optional[Dict[str, Any]],
        signals: Optional[List[AgentSignal]] = None,
    ) -> bool:
        if not isinstance(dir_sig, dict) or bool(dir_sig.get("is_vetoed", False)):
            return False
        if dir_sig.get("direction") not in ("BUY", "SELL") and not self.arbiter_audit_hold_discordance:
            return False
        parsed = self._extract_arbiter_signals(dir_sig) if signals is None else signals
        dirs = {s.direction for s in parsed if s.direction in ("BUY", "SELL") and s.confidence >= 0.60}
        return len(dirs) > 1

    def _schedule_shadow_arbiter_audit(
        self,
        *,
        sym: str,
        bar_id: int,
        ts: int,
        eval_res: Dict[str, Any],
        context: Dict[str, Any],
    ) -> None:
        if self._shutdown_requested or (sym, int(bar_id)) in self._arbiter_audited_bars:
            return
        core = getattr(self.engine, "core", None)
        judge = getattr(core, "consensus_judge", None) if core is not None else None
        llm_assistant = getattr(core, "llm_assistant", None) if core is not None else None
        if judge is None or llm_assistant is None or not getattr(llm_assistant, "enabled", False):
            return
        dir_sig = eval_res.get("directional_signal") or {}
        if not isinstance(dir_sig, dict) or dir_sig.get("is_vetoed", False):
            return
        if dir_sig.get("direction") not in ("BUY", "SELL") and not self.arbiter_audit_hold_discordance:
            return

        signals = self._extract_arbiter_signals(dir_sig)
        if not self._signal_has_arbiter_discordance(dir_sig, signals=signals):
            return

        self._mark_arbiter_bar_audited(sym, bar_id)

        async def _run_shadow_audit() -> None:
            try:
                async with self._arbiter_shadow_semaphore:
                    if self._shutdown_requested:
                        return
                    eff_weights = core._resolve_regime_weights(context) if hasattr(core, "_resolve_regime_weights") else None
                    eff_calib = core._resolve_regime_calibration(context) if hasattr(core, "_resolve_regime_calibration") else None
                    regime_str = (dir_sig.get("metrics") or {}).get("regime") or eval_res.get("regime")
                    await judge.judge_async(
                        signals,
                        weights_override=eff_weights,
                        llm_assistant=llm_assistant,
                        use_llm=True,
                        regime=regime_str,
                        agent_calibration=eff_calib,
                        arbiter_mode="shadow",
                        audit_hold_discordance=True,
                        llm_timeout_override=self.arbiter_shadow_timeout_s,
                    )
                    audit = dict(getattr(judge, "last_audit_record", None) or {})
                    audit.update({"symbol": sym, "bar_id": int(bar_id), "timestamp": int(ts)})
                    self._last_arbiter_shadow_audit = audit
                    logger.info(
                        "[SHADOW ARBITER 1H] %s bar=%d base=%s llm=%s conf=%.2f model=%s fallback=%s | %s",
                        sym,
                        int(bar_id),
                        audit.get("base_direction"),
                        audit.get("llm_direction") or "NONE",
                        float(audit.get("llm_confidence") or 0.0),
                        audit.get("llm_model") or "none",
                        bool(audit.get("fallback", True)),
                        str(audit.get("llm_rationale") or "")[:120],
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("[SHADOW ARBITER 1H] Falha na auditoria em background (%s): %s", sym, exc)

        task = asyncio.create_task(_run_shadow_audit())
        self._arbiter_shadow_tasks.add(task)
        task.add_done_callback(self._arbiter_shadow_tasks.discard)

    def request_shutdown(self) -> None:
        """Sinaliza encerramento imediato (SIGINT/SIGTERM) e cancela retreino e auditorias em background."""
        self._shutdown_requested = True
        self.is_running = False
        self._terminate_ml_retrain_proc(grace_s=1.0)
        retrain_task = getattr(self, "_ml_retrain_task", None)
        if retrain_task is not None and not retrain_task.done():
            retrain_task.cancel()
        for shadow_task in list(getattr(self, "_arbiter_shadow_tasks", ())):
            if not shadow_task.done():
                shadow_task.cancel()

    async def _run_daily_ml_retrain_background(self) -> None:
        """Executa refresh 1h 8M + retreino diário (1h e 15m) em background sem bloquear o loop principal."""
        def _run_sync_retrains() -> None:
            self._run_daily_ml_retrain_models()
            if getattr(self, "_shutdown_requested", False):
                logger.info("[ML EVOLUTION 24H] Shutdown solicitado após retreino 1h; pulando retreino 15m.")
                return
            self._run_daily_ml_retrain_15m()

        try:
            await self._refresh_training_majors_1h()
            if getattr(self, "_shutdown_requested", False):
                logger.info("[ML EVOLUTION 24H] Shutdown solicitado após refresh 1h; pulando retreino CPU.")
                return
            await asyncio.to_thread(_run_sync_retrains)
        except asyncio.CancelledError:
            logger.info("[ML EVOLUTION 24H] Tarefa de retreinamento em background cancelada no shutdown.")
            raise
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Aviso no check diário de ML: {e}")

    async def sync_due_candles_once(self, now_ms: Optional[int] = None) -> Dict[str, int]:
        """Sincroniza candles fechados (5m/15m/1h/1d BTC) concorrentemente e deriva 4h a partir de 1h."""
        sem = asyncio.Semaphore(6)
        eff_now_ms = int(now_ms) if now_ms is not None else int(time.time() * 1000)
        syms_15m = list(dict.fromkeys(self.scalp_symbols))
        syms_1h = list(dict.fromkeys([*self.core_symbols, *self.scalp_symbols]))
        syms_5m = list(dict.fromkeys(["BTCUSDT", *self._recent_gp_symbols]))
        due_1d = (
            self._last_btc_1d_sync_ms is None
            or (eff_now_ms - self._last_btc_1d_sync_ms) >= BTC_1D_SYNC_INTERVAL_MS
        )

        async def _refresh_one(tf: str, sym: str, limit: int) -> Tuple[str, int, bool]:
            async with sem:
                try:
                    df = await self.loader.get_candles(
                        sym, tf, limit=limit, exchange="binance", force_refresh=False
                    )
                    return tf, (1 if (df is not None and len(df) > 0) else 0), True
                except Exception as exc:  # noqa: BLE001
                    logger.debug(f"[{sym}] Aviso no sync de candles {tf}: {exc}")
                    return tf, 0, False

        tasks = (
            [_refresh_one("15m", s, SCALP_CANDLE_LIMIT) for s in syms_15m]
            + [_refresh_one("1h", s, SWING_CANDLE_LIMIT) for s in syms_1h]
            + [_refresh_one("5m", s, GP_CANDLE_LIMIT) for s in syms_5m]
            + ([_refresh_one("1d", "BTCUSDT", BTC_1D_CANDLE_LIMIT)] if due_1d else [])
        )
        counts: Dict[str, int] = {"5m": 0, "15m": 0, "1h": 0, "4h": 0, "1d": 0}
        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for item in results:
                if isinstance(item, tuple) and len(item) == 3:
                    tf_k, inc, ok = item
                    counts[tf_k] = counts.get(tf_k, 0) + max(0, int(inc))
                    if tf_k == "1d" and ok:
                        self._last_btc_1d_sync_ms = eff_now_ms

        if hasattr(self.loader, "sync_4h_from_1h"):
            try:
                res_4h = await asyncio.to_thread(
                    self.loader.sync_4h_from_1h,
                    syms_1h,
                    "binance",
                    now_ms,
                )
                if isinstance(res_4h, dict):
                    counts["4h"] = sum(max(0, int(v)) for v in res_4h.values())
            except Exception as exc:  # noqa: BLE001
                logger.debug(f"Aviso no sync 4h a partir de 1h: {exc}")

        return counts

    async def _candle_sync_loop(self) -> None:
        """Loop desacoplado de sincronização periódica de candles no cache SQLite."""
        interval_s = max(10.0, float(self.poll_interval))
        try:
            while self.is_running:
                try:
                    await self.sync_due_candles_once()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    logger.debug(f"Aviso no loop de sync de candles: {exc}")
                await asyncio.sleep(interval_s)
        except asyncio.CancelledError:
            raise

    async def run_loop(self, max_cycles: int = 0) -> None:
        """Loop principal do daemon em tempo real."""
        self.is_running = True
        self._shutdown_requested = False
        logger.info("================================================================================")
        logger.info("🚀 MOTOR DE PAPER TRADING INICIADO EM MODO DEMO / SIMULAÇÃO CONTÍNUA")
        logger.info(f"   Saldo Inicial: ${self.engine.balance:,.2f} USD | Modo: 100% Simulação (Zero Risco)")
        logger.info(f"   Estratégias Ativas: Scalper Cirúrgico (15m, Máx 5/dia) & Swing Trade (1h/4h)")
        logger.info("   Arbitragem de Carry: STANDBY")
        logger.info(f"   Dashboard ao vivo em: http://localhost:5000")
        logger.info("================================================================================")

        want_rt = (
            max_cycles == 0
            and self.enable_realtime_monitor
            and type(self.loader).__name__ != "FakeLoader"
        )
        rt_task: Optional[asyncio.Task] = None
        loop_cancelled = False
        loop_start_mono = time.monotonic()

        cycle = 0
        try:
            if max_cycles == 0 and isinstance(self.loader, DataLoader):
                self._candle_sync_task = asyncio.create_task(self._candle_sync_loop())
            while self.is_running:
                cycle += 1
                logger.debug(f"--- Ciclo de Simulação #{cycle} ---")
                self.engine.sync_settings_from_db()

                if self.enable_live_context_enrichment and max_cycles == 0:
                    try:
                        await self.context_enricher.maybe_refresh_external_cache()
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(f"Falha ao atualizar cache externo macro/on-chain: {exc}")

                # 1. Atualiza posições abertas: no ciclo 1 roda catch-up offline ANTES de iniciar rt_task
                # para evitar corrida entre tick live e velas fechadas; nos ciclos seguintes só roda se rt_task cair.
                if rt_task is None or rt_task.done():
                    await self.update_active_positions()
                if want_rt and (rt_task is None or rt_task.done()):
                    rt_task = asyncio.create_task(self._realtime_position_monitor_loop())

                # 2. Avalia novas oportunidades de Golden Pots (Cota separada e independente: máx 3/dia)
                await self.evaluate_golden_pot_opportunities()

                # 3. Avalia novas oportunidades de Scalper Cirúrgico em pares Core (Cota padrão: 2 a 5/dia)
                await self.evaluate_scalp_opportunities()

                # 4. Avalia novas oportunidades de Swing Trade (1h Comitê + 4h Donchian40/ExitCh10)
                await self.evaluate_swing_opportunities()
                await self.evaluate_swing_4h_opportunities()

                # 5. Registra métricas e snapshot periódico (heartbeat garantido a cada 300s mesmo ocioso)
                try:
                    self.engine._record_portfolio_snapshot(int(time.time() * 1000), force=False)
                except Exception as exc:  # noqa: BLE001
                    logger.debug(f"Aviso ao gravar heartbeat de portfólio: {exc}")
                m = self.engine.get_summary_metrics()
                scalp_stat = self.engine.get_daily_scalp_status()
                logger.info(
                    f"[STATUS DEMO] Equity: ${m['current_equity']:,.2f} | "
                    f"PnL: ${m['net_profit']:+,.2f} ({m['return_pct']:+.2f}%) | "
                    f"Scalps Hoje: {scalp_stat['daily_scalps_count']}/{scalp_stat['max_daily_scalps']} ({scalp_stat['quota_status']}) | "
                    f"Golden Pots: {m['daily_golden_pots_count']}/{m['max_daily_golden_pots']} | "
                    f"Posições Abertas: {m['open_positions']} | Trades Totais: {m['total_trades_count']} | "
                    f"{self.flow_gate_telemetry()}"
                )

                if max_cycles > 0 and cycle >= max_cycles:
                    logger.info(f"Limite de {max_cycles} ciclos atingido. Encerrando execução.")
                    break

                try:
                    self.engine.funnel_flush()
                except Exception as e:  # noqa: BLE001
                    logger.debug(f"Aviso no funnel_flush de ciclo: {e}")

                if isinstance(self.loader, DataLoader):
                    try:
                        await asyncio.to_thread(self._score_counterfactuals_if_due, int(time.time() * 1000))
                    except Exception as exc:  # noqa: BLE001
                        logger.debug(f"Aviso no score assíncrono de contrafactuais: {exc}")

                # 6. Refresh 4h de majors de treino fora do SCALP (XRP/AAVE) + check diário (24h) de evolução ML
                now_s = time.time()
                last_retrain = getattr(self, "_last_ml_retrain_check_s", 0.0)
                if max_cycles == 0:
                    if type(self.loader).__name__ != "FakeLoader":
                        await self._maybe_refresh_non_scalp_training_majors_1h(now_s=now_s)
                    if last_retrain <= 0.0:
                        lgbm_path = os.path.join(BASE_DIR, "models", "lgbm_model_v1.joblib")
                        init_ts = os.path.getmtime(lgbm_path) if os.path.exists(lgbm_path) else now_s
                        self._last_ml_retrain_check_s = float(init_ts)
                        self._save_last_ml_retrain_check_s(self._last_ml_retrain_check_s)
                    elif (now_s - last_retrain) >= 86400.0 and (time.monotonic() - loop_start_mono) >= 60.0:
                        retrain_task = getattr(self, "_ml_retrain_task", None)
                        if retrain_task is None or retrain_task.done():
                            self._last_ml_retrain_check_s = now_s
                            self._save_last_ml_retrain_check_s(now_s)
                            self._ml_retrain_task = asyncio.create_task(
                                self._run_daily_ml_retrain_background()
                            )

                await asyncio.sleep(self.poll_interval)
        except asyncio.CancelledError:
            loop_cancelled = True
            logger.info("Daemon de Paper Trading recebendo sinal de interrupção...")
        finally:
            self.is_running = False
            if self._candle_sync_task is not None:
                self._candle_sync_task.cancel()
                await asyncio.gather(self._candle_sync_task, return_exceptions=True)
                self._candle_sync_task = None
            if rt_task is not None:
                rt_task.cancel()
                await asyncio.gather(rt_task, return_exceptions=True)
            await asyncio.to_thread(self.rt_tracker.stop)
            try:
                self.engine.funnel_flush()  # funil de sinais: grava o buffer pendente antes de qualquer espera de retreino
            except Exception as e:  # noqa: BLE001
                logger.warning(f"signal_funnel: falha no flush final: {e}")
            await self.scanner.close()
            retrain_task = getattr(self, "_ml_retrain_task", None)
            if retrain_task is not None:
                force_cancel = bool(loop_cancelled or getattr(self, "_shutdown_requested", False))
                if force_cancel:
                    if not retrain_task.done():
                        retrain_task.cancel()
                    try:
                        await asyncio.wait_for(
                            asyncio.gather(retrain_task, return_exceptions=True),
                            timeout=1.5,
                        )
                    except asyncio.TimeoutError:
                        logger.warning("[ML EVOLUTION 24H] Timeout (1.5s) aguardando cancelamento do retreino no shutdown.")
                else:
                    await asyncio.gather(retrain_task, return_exceptions=True)
                self._ml_retrain_task = None
            await self.loader.close()
            logger.info("Daemon de Paper Trading encerrado graciosamente.")


_format_wf_metrics_summary = PaperTradingDaemon._format_wf_metrics_summary


async def main():
    cycles = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    poll = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    # Semana 1: ativação de dimensionamento dinâmico (1% da banca em risco) no daemon de produção
    daemon = PaperTradingDaemon(
        poll_interval_seconds=poll,
        risk_per_trade_pct=0.01,
        allow_gp_unavailable_fallback=(os.getenv("ALLOW_GP_UNAVAILABLE_FALLBACK", "0").strip() == "1"),
    )

    # Tratamento de sinais POSIX para encerramento gracioso
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, daemon.request_shutdown)
        except NotImplementedError:
            pass

    await daemon.run_loop(max_cycles=cycles)


if __name__ == "__main__":
    asyncio.run(main())
