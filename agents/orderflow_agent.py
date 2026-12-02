"""
Agente de Fluxo de Ordens e Microestrutura da Fase 4.
Avalia desbalanceamento de livro (OrderBook Imbalance), volume delta e pressão compradora/vendedora.
Suporta tanto execução em tempo real (livro L2) quanto backtesting histórico (proxy de fluxo e volume).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional
import numpy as np

from agents.base_agent import BaseAgent, AgentSignal


def _safe_finite_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


class OrderFlowAgent(BaseAgent):
    """
    Agente especialista em microestrutura e dinâmica de fluxo de liquidez.
    """

    def __init__(
        self,
        name: str = "OrderFlowAgent",
        weight: float = 1.0,
        imbalance_threshold: float = 0.20,
    ):
        super().__init__(name=name, weight=weight, is_backtestable=True)
        self.imbalance_threshold = imbalance_threshold

    def evaluate(self, context: Dict[str, Any]) -> AgentSignal:
        """
        Avalia o fluxo:
        1. Se `order_book` estiver presente (modo ao vivo): calcula L2 bid-ask imbalance.
        2. Se `flow_metrics` ou velas históricas forem passadas (modo backtest):
           calcula proxy de fluxo via posição intra-vela do fechamento e volume relativo.
        """
        direction = "HOLD"
        confidence = 0.50
        rationale = "Fluxo equilibrado entre compradores e vendedores."
        metrics = {}

        # 1. Modo L2 Live: Profundidade do Livro de Ofertas
        if "order_book" in context and context["order_book"] is not None:
            ob = context["order_book"]
            bid_vol = getattr(ob, "bids_volume", None) or sum(b[1] for b in ob.get("bids", []))
            ask_vol = getattr(ob, "asks_volume", None) or sum(a[1] for a in ob.get("asks", []))
            total_vol = bid_vol + ask_vol

            if total_vol > 0:
                imbalance = (bid_vol - ask_vol) / total_vol
                metrics["imbalance"] = imbalance
                if imbalance >= self.imbalance_threshold:
                    direction = "BUY"
                    confidence = min(0.95, 0.50 + abs(imbalance))
                    rationale = f"Livro L2 com forte pressão compradora (desbalanceamento={imbalance:+.1%})."
                elif imbalance <= -self.imbalance_threshold:
                    direction = "SELL"
                    confidence = min(0.95, 0.50 + abs(imbalance))
                    rationale = f"Livro L2 com forte pressão vendedora (desbalanceamento={imbalance:+.1%})."

        # 2. Modo Histórico / Backtest: Proxy de Volume Delta Intra-Vela
        elif "close" in context and "open" in context and "high" in context and "low" in context:
            close = float(context["close"])
            open_p = float(context["open"])
            high = float(context["high"])
            low = float(context["low"])
            vol = float(context.get("volume", 1.0))
            vol_mean = float(context.get("volume_sma") or context.get("vol_sma_20") or vol)

            bar_range = max(1e-8, high - low)
            # Posição relativa do fechamento na amplitude da vela: [-1, +1]
            close_position = 2.0 * ((close - low) / bar_range) - 1.0
            vol_ratio = vol / (vol_mean + 1e-8)

            metrics["close_position"] = close_position
            metrics["vol_ratio"] = vol_ratio

            # Funding rate, Volume Z-score, VWAP dist (strictly finite parsing)
            funding = _safe_finite_float(context.get("funding_rate"))
            funding_val = funding if funding is not None else 0.0
            metrics["funding_rate"] = funding_val
            vol_z = _safe_finite_float(context.get("volume_zscore_20"))
            dist_vwap = _safe_finite_float(context.get("dist_vwap_pct"))
            funding_z = _safe_finite_float(context.get("funding_zscore"))

            if vol_z is not None:
                metrics["volume_zscore_20"] = vol_z
            if dist_vwap is not None:
                metrics["dist_vwap_pct"] = dist_vwap
            if funding_z is not None:
                metrics["funding_zscore"] = funding_z

            # Patch S8: Strategy-aligned taker clock (1h/4h -> 60m, 15m -> 15m, 5m/legacy -> 5m)
            # and isolation of 30d Funding Z-score from blocking intraday/1h primary trend votes.
            of_tf = str(context.get("orderflow_timeframe") or "").strip().lower()
            if of_tf in ("1h", "4h"):
                taker_key = "micro_taker_imb_60m"
            elif of_tf == "15m":
                taker_key = "micro_taker_imb_15m"
            else:
                taker_key = "micro_taker_imb_5m"
            raw_iso = context.get("isolate_funding_30d")
            isolate_funding = (of_tf in ("1h", "15m", "4h")) if raw_iso is None else bool(raw_iso)
            metrics["micro_taker_key"] = taker_key
            if of_tf:
                metrics["orderflow_timeframe"] = of_tf

            # Microestrutura Real (features ao vivo, prioridade sobre proxies de vela)
            m_taker = _safe_finite_float(context.get(taker_key))
            m_book = _safe_finite_float(context.get("micro_book_imb_10"))
            micro_has_both = (m_taker is not None and m_book is not None)

            flow_source = "hold"
            if micro_has_both:
                assert m_taker is not None and m_book is not None
                micro_score = 0.60 * m_taker + 0.40 * m_book
                metrics[taker_key] = m_taker
                t5_metric = _safe_finite_float(context.get("micro_taker_imb_5m"))
                if t5_metric is not None:
                    metrics["micro_taker_imb_5m"] = t5_metric
                metrics["micro_book_imb_10"] = m_book
                metrics["micro_score"] = round(micro_score, 4)
                if micro_score >= 0.18 and m_taker >= 0.10:
                    direction = "BUY"
                    confidence = min(0.88, 0.58 + abs(micro_score) * 0.50)
                    rationale = f"Microestrutura Real ({taker_key}): pressão compradora (taker={m_taker:+.3f}, book={m_book:+.3f}, score={micro_score:+.3f})."
                    flow_source = "micro"
                elif micro_score <= -0.18 and m_taker <= -0.10:
                    direction = "SELL"
                    confidence = min(0.88, 0.58 + abs(micro_score) * 0.50)
                    rationale = f"Microestrutura Real ({taker_key}): pressão vendedora (taker={m_taker:+.3f}, book={m_book:+.3f}, score={micro_score:+.3f})."
                    flow_source = "micro"

            # Telemetria não-bloqueante de Funding 30d quando isolado (Patch S8)
            if isolate_funding:
                if funding_z is not None and funding_z > 2.0:
                    metrics["funding_30d_advisory"] = "SELL"
                elif funding_z is not None and funding_z < -2.0:
                    metrics["funding_30d_advisory"] = "BUY"
                elif funding is not None and funding > 0.0003:
                    metrics["funding_30d_advisory"] = "SELL"
                elif funding is not None and funding < -0.0003:
                    metrics["funding_30d_advisory"] = "BUY"

            # Só executar anomalias se a microestrutura real não definiu direção
            if direction == "HOLD":
                # Prioridade 1: Volume Institucional Anômalo (Z-score >= 1.5)
                if vol_z is not None and vol_z >= 1.5 and close_position >= 0.35:
                    direction = "BUY"
                    confidence = min(0.92, 0.55 + min(0.25, vol_z * 0.08))
                    rationale = f"Fluxo comprador institucional confirmado (Z-Score Volume={vol_z:.2f}, fechamento={close_position:+.2f})."
                    flow_source = "vol_z"
                elif vol_z is not None and vol_z >= 1.5 and close_position <= -0.35:
                    direction = "SELL"
                    confidence = min(0.92, 0.55 + min(0.25, vol_z * 0.08))
                    rationale = f"Fluxo vendedor institucional confirmado (Z-Score Volume={vol_z:.2f}, fechamento={close_position:+.2f})."
                    flow_source = "vol_z"
                # Prioridade 2: Reversão Elástica / Exaustão em relação ao Rolling VWAP
                elif dist_vwap is not None and dist_vwap <= -2.5 and close_position >= 0.0:
                    direction = "BUY"
                    confidence = min(0.85, 0.60 + min(0.20, abs(dist_vwap) * 0.05))
                    rationale = f"Reversão elástica de VWAP (Preço {dist_vwap:.2f}% abaixo do VWAP móvel com suporte)."
                    flow_source = "vwap"
                elif dist_vwap is not None and dist_vwap >= 2.5 and close_position <= 0.0:
                    direction = "SELL"
                    confidence = min(0.85, 0.60 + min(0.20, dist_vwap * 0.05))
                    rationale = f"Exaustão sobreestendida de VWAP (Preço {dist_vwap:.2f}% acima do VWAP móvel com resistência)."
                    flow_source = "vwap"
                # Prioridade 3: Anomalias de Funding Rate Z-score (isolado em 1h/15m pelo Patch S8)
                elif (not isolate_funding) and funding_z is not None and funding_z > 2.0:
                    direction = "SELL"
                    confidence = min(0.85, 0.65 + min(0.15, (funding_z - 2.0) * 0.08))
                    rationale = f"Funding Rate anômalo (Z-Score={funding_z:.2f} > +2.0): sobrealavancagem long e risco de cascata."
                    flow_source = "funding_30d"
                elif (not isolate_funding) and funding_z is not None and funding_z < -2.0:
                    direction = "BUY"
                    confidence = min(0.85, 0.65 + min(0.15, (abs(funding_z) - 2.0) * 0.08))
                    rationale = f"Funding Rate anômalo (Z-Score={funding_z:.2f} < -2.0): pessimismo extremo e risco de short squeeze."
                    flow_source = "funding_30d"
                # Prioridade 4: Sinais Clássicos de Volume Ratio e Fechamento Extremo
                elif vol_ratio >= 1.2 and close_position >= 0.50:
                    direction = "BUY"
                    confidence = min(0.90, 0.50 + (close_position * 0.3) + min(0.15, (vol_ratio - 1.0) * 0.1))
                    rationale = f"Fluxo comprador dominante (fechamento a {close_position:+.2f} do range, volume {vol_ratio:.1f}x da média)."
                    flow_source = "vol_ratio"
                elif vol_ratio >= 1.2 and close_position <= -0.50:
                    direction = "SELL"
                    confidence = min(0.90, 0.50 + (abs(close_position) * 0.3) + min(0.15, (vol_ratio - 1.0) * 0.1))
                    rationale = f"Fluxo vendedor agressivo (fechamento a {close_position:+.2f} do range, volume {vol_ratio:.1f}x da média)."
                    flow_source = "vol_ratio"
                elif (not isolate_funding) and funding is not None and funding > 0.0003:
                    direction = "SELL"
                    confidence = 0.65
                    rationale = f"Funding rate excessivo ({funding:+.4%}), sugerindo exaustão de longs."
                    flow_source = "funding_30d"
                elif (not isolate_funding) and funding is not None and funding < -0.0003:
                    direction = "BUY"
                    confidence = 0.65
                    rationale = f"Funding rate negativo ({funding:+.4%}), propício para short squeeze."
                    flow_source = "funding_30d"

            # Prioridade 5: Neurônio de Fluxo Ativo (somente se não houver microestrutura real)
            if direction == "HOLD" and not micro_has_both:
                if (close_position >= 0.55) or (vol_ratio >= 1.2 and close_position >= 0.25):
                    direction = "BUY"
                    confidence = min(0.82, 0.58 + close_position * 0.22)
                    rationale = f"Neurônio de Fluxo Ativo: forte absorção compradora (posição={close_position:+.2f}, volume={vol_ratio:.1f}x)."
                    flow_source = "neuron"
                elif (close_position <= -0.55) or (vol_ratio >= 1.2 and close_position <= -0.25):
                    direction = "SELL"
                    confidence = min(0.82, 0.58 + abs(close_position) * 0.22)
                    rationale = f"Neurônio de Fluxo Ativo: forte rejeição vendedora (posição={close_position:+.2f}, volume={vol_ratio:.1f}x)."
                    flow_source = "neuron"

            metrics["flow_source"] = flow_source

        return AgentSignal(
            agent_name=self.name,
            direction=direction,
            confidence=confidence,
            weight=self.weight,
            rationale=rationale,
            metrics=metrics,
            timestamp=context.get("timestamp"),
        )
