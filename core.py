"""
Núcleo Orquestrador Central (Core Orchestrator) da Fase 4.
Coordena a execução concorrente dos agentes especialistas, a deliberação do Juiz de Consenso
e a geração do sinal operacional parametrizado.

Princípios de Segurança e Governança:
1. Modo SOMENTE SIMULAÇÃO ativo e estrito: Nenhuma ordem real ou chamada autenticada de trading.
2. Prioridade Absoluta do Sentinela de Risco: Veto verificado antes de qualquer arbitragem.
3. Concorrência Assíncrona via asyncio: Agentes executados em paralelo sem gargalos de I/O.
4. Fallback Determinístico: Sem dependência obrigatória de LLM ou conectividade externa não-determinística.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional

from agents.base_agent import BaseAgent, AgentSignal
from agents.technical_agent import TechnicalAgent
from agents.orderflow_agent import OrderFlowAgent
from agents.sentiment_agent import SentimentAgent
from agents.macro_agent import MacroAgent
from agents.onchain_agent import OnChainAgent
from agents.risk_sentinel_agent import RiskSentinelAgent
from consensus_judge import ConsensusJudge, ConsensusDecision
from signal_generator import SignalGenerator, TradeSignal
from chatgpt_assistant import ChatGPTAssistant

logger = logging.getLogger("ia_trader.core")


class TradingCore:
    """
    Orquestrador central do Comitê Multi-Agente do IA Trader.
    """

    def __init__(
        self,
        capital: float = 10000.0,
        risk_per_trade: float = 0.01,
        min_consensus_threshold: float = 0.30,
        simulation_mode: bool = True,
        technical_agent: Optional[TechnicalAgent] = None,
        llm_assistant: Optional[ChatGPTAssistant] = None,
    ):
        self.capital = capital
        self.risk_per_trade = risk_per_trade
        self.simulation_mode = simulation_mode

        # Inicialização do Sentinela de Risco (com poder de veto)
        self.risk_sentinel = RiskSentinelAgent()

        # Inicialização dos Agentes Especialistas
        self.technical_agent = technical_agent or TechnicalAgent()
        self.orderflow_agent = OrderFlowAgent()
        self.sentiment_agent = SentimentAgent()
        self.macro_agent = MacroAgent()
        self.onchain_agent = OnChainAgent()

        # Comitê completo
        self.agents: List[BaseAgent] = [
            self.risk_sentinel,
            self.technical_agent,
            self.orderflow_agent,
            self.sentiment_agent,
            self.macro_agent,
            self.onchain_agent,
        ]

        # Juiz de Consenso e Gerador de Sinais
        self.consensus_judge = ConsensusJudge(min_consensus_threshold=min_consensus_threshold)
        self.signal_generator = SignalGenerator(capital=capital, risk_per_trade=risk_per_trade)
        self.llm_assistant = llm_assistant or ChatGPTAssistant(enabled=False)
        self.learning_tracker: Optional[Any] = None

    def _resolve_regime(self, context: Dict[str, Any]) -> str:
        """
        Patch S4 (v1.0.6-s4): Resolve o regime de mercado efetivo da barra/contexto.
        Ordem de precedência:
        1. `context["regime"]` explícito (quando injetado pelo chamador ou testes).
        2. Tendência estrutural da barra via `dist_sma_200` (ou `close` vs `sma_200`) quando |dist| >= 0.8%,
           evitando que ativos em tendência direcional clara caiam espuriamente em SIDEWAYS_RANGE.
        3. Último regime global em `market_regime` (via LearningTracker) ou fallback `"SIDEWAYS_RANGE"`.
        """
        explicit = context.get("regime")
        if explicit:
            return str(explicit)

        try:
            dist200 = context.get("dist_sma_200")
            if dist200 is None:
                c_val = float(context.get("close") or 0.0)
                s_val = float(context.get("sma_200") or 0.0)
                if c_val > 0.0 and s_val > 0.0:
                    dist200 = (c_val - s_val) / s_val
            if dist200 is not None:
                d_flt = float(dist200)
                if d_flt == d_flt and abs(d_flt) >= 0.008:
                    return "BULL_TREND" if d_flt > 0.0 else "BEAR_TREND"
        except (TypeError, ValueError):
            pass

        lt = getattr(self, "learning_tracker", None)
        if lt is not None and hasattr(lt, "_get_connection"):
            try:
                with lt._get_connection() as con:
                    row = con.execute("SELECT regime FROM market_regime ORDER BY timestamp DESC LIMIT 1").fetchone()
                if row and row[0]:
                    return str(row[0])
            except Exception:
                pass
        return "SIDEWAYS_RANGE"

    def _resolve_regime_weights(
        self, context: Dict[str, Any], weights_override: Optional[Dict[str, float]] = None
    ) -> Optional[Dict[str, float]]:
        """Retorna pesos calibrados por regime via LearningTracker quando disponíveis (total_samples >= 5)."""
        if weights_override is not None:
            return weights_override
        lt = getattr(self, "learning_tracker", None)
        if lt is None or not hasattr(lt, "get_calibrated_weights_for_regime"):
            return None
        try:
            regime = self._resolve_regime(context)
            return lt.get_calibrated_weights_for_regime(str(regime))
        except Exception:
            return None

    def _resolve_regime_calibration(
        self, context: Dict[str, Any]
    ) -> Optional[Dict[str, Dict[str, float]]]:
        """Retorna mapa de calibração por agente via LearningTracker quando disponível."""
        lt = getattr(self, "learning_tracker", None)
        if lt is None or not hasattr(lt, "get_agent_calibration_for_regime"):
            return None
        try:
            regime = self._resolve_regime(context)
            return lt.get_agent_calibration_for_regime(str(regime))
        except Exception:
            return None

    def _resolve_sub_rule_multipliers(self) -> Optional[Dict[str, float]]:
        """Retorna multiplicadores de sub-regras estruturais via LearningTracker quando disponíveis."""
        lt = getattr(self, "learning_tracker", None)
        if lt is None or not hasattr(lt, "get_sub_rule_multipliers"):
            return None
        try:
            mults = lt.get_sub_rule_multipliers()
            return dict(mults) if isinstance(mults, dict) else mults
        except Exception as exc:
            logger.debug(f"Falha ao resolver sub_rule_multipliers: {exc}")
            return None

    def evaluate_market_deterministic(
        self,
        context: Dict[str, Any],
        symbol: str = "BTCUSDT",
        current_price: float = 0.0,
        atr: float = 0.0,
        timestamp: int = 0,
        weights_override: Optional[Dict[str, float]] = None,
    ) -> TradeSignal:
        """
        Avaliação determinística síncrona de alta performance para Backtesting Institucional.
        """
        # 1. Checagem prioritária do Sentinela de Risco
        sentinel_signal = self.risk_sentinel.evaluate(context)
        if sentinel_signal.is_veto:
            decision = ConsensusDecision(
                direction="HOLD",
                confidence=1.0,
                is_vetoed=True,
                veto_rationale=sentinel_signal.rationale,
                aggregated_score=0.0,
                agent_signals=[sentinel_signal],
                consensus_summary=f"OPERAÇÃO VETADA PELO SENTINELA: {sentinel_signal.rationale}",
            )
            sig = self.signal_generator.generate(
                decision=decision,
                symbol=symbol,
                current_price=current_price,
                atr=atr,
                timestamp=timestamp,
            )
            sig.metrics["regime"] = self._resolve_regime(context)
            return sig

        # 2. Avaliação dos demais agentes
        sub_rule_mults = (
            self._resolve_sub_rule_multipliers()
            if "sub_rule_multipliers" not in context
            else None
        )
        signals: List[AgentSignal] = [sentinel_signal]
        for agent in self.agents:
            if agent.name != self.risk_sentinel.name and agent.is_backtestable:
                agent_ctx = context
                if (
                    (agent is self.technical_agent or isinstance(agent, TechnicalAgent))
                    and "sub_rule_multipliers" not in context
                    and sub_rule_mults is not None
                ):
                    agent_ctx = dict(context)
                    agent_ctx["sub_rule_multipliers"] = sub_rule_mults
                signals.append(agent.evaluate(agent_ctx))

        # 3. Deliberação do Juiz de Consenso
        eff_weights = self._resolve_regime_weights(context, weights_override)
        eff_calib = self._resolve_regime_calibration(context)
        regime_str = self._resolve_regime(context)
        decision = self.consensus_judge.judge_deterministic(
            signals, eff_weights, regime=regime_str, agent_calibration=eff_calib
        )

        # 4. Checagem do Sentinela de Risco (Fase 2: Veto Estrutural dependente da direção candidata)
        if decision.direction in ("BUY", "SELL") and not decision.is_vetoed:
            phase2_context = dict(context)
            phase2_context["intended_direction"] = decision.direction
            sentinel_phase2 = self.risk_sentinel.evaluate(phase2_context)
            if sentinel_phase2.is_veto:
                decision = ConsensusDecision(
                    direction="HOLD",
                    confidence=1.0,
                    is_vetoed=True,
                    veto_rationale=sentinel_phase2.rationale,
                    aggregated_score=0.0,
                    agent_signals=signals + [sentinel_phase2],
                    consensus_summary=f"OPERAÇÃO VETADA PELO SENTINELA (Fase 2 - {decision.direction}): {sentinel_phase2.rationale}",
                    llm_arbitrated=decision.llm_arbitrated,
                )

        # 5. Geração do Sinal Operacional
        sig = self.signal_generator.generate(
            decision=decision,
            symbol=symbol,
            current_price=current_price,
            atr=atr,
            timestamp=timestamp,
        )
        sig.metrics["regime"] = regime_str
        return sig

    async def evaluate_market_async(
        self,
        context: Dict[str, Any],
        symbol: str = "BTCUSDT",
        current_price: float = 0.0,
        atr: float = 0.0,
        timestamp: int = 0,
        use_llm: bool = False,
        arbiter_mode: Optional[str] = None,
        audit_hold_discordance: Optional[bool] = None,
        llm_timeout_override: Optional[float] = None,
    ) -> TradeSignal:
        """
        Avaliação assíncrona concorrente para Live Trading / Daemon de simulação.
        Executa agentes em paralelo via asyncio.gather mantendo a prioridade do veto.
        """
        # 1. Executa o Sentinela primeiro
        sentinel_signal = await self.risk_sentinel.evaluate_async(context)
        if sentinel_signal.is_veto:
            decision = ConsensusDecision(
                direction="HOLD",
                confidence=1.0,
                is_vetoed=True,
                veto_rationale=sentinel_signal.rationale,
                aggregated_score=0.0,
                agent_signals=[sentinel_signal],
                consensus_summary=f"OPERAÇÃO VETADA PELO SENTINELA: {sentinel_signal.rationale}",
            )
            sig = self.signal_generator.generate(
                decision=decision,
                symbol=symbol,
                current_price=current_price,
                atr=atr,
                timestamp=timestamp,
            )
            sig.metrics["regime"] = self._resolve_regime(context)
            return sig

        # 2. Executa os demais agentes em paralelo
        sub_rule_mults = (
            self._resolve_sub_rule_multipliers()
            if "sub_rule_multipliers" not in context
            else None
        )
        other_agents = [a for a in self.agents if a.name != self.risk_sentinel.name]
        tasks = []
        for agent in other_agents:
            agent_ctx = context
            if (
                (agent is self.technical_agent or isinstance(agent, TechnicalAgent))
                and "sub_rule_multipliers" not in context
                and sub_rule_mults is not None
            ):
                agent_ctx = dict(context)
                agent_ctx["sub_rule_multipliers"] = sub_rule_mults
            tasks.append(agent.evaluate_async(agent_ctx))
        results = await asyncio.gather(*tasks, return_exceptions=True)

        signals: List[AgentSignal] = [sentinel_signal]
        for res, agent in zip(results, other_agents):
            if isinstance(res, Exception):
                logger.error(f"Erro no agente {agent.name}: {res}. Fallback neutro emitido.")
                signals.append(AgentSignal(
                    agent_name=agent.name,
                    direction="HOLD",
                    confidence=0.5,
                    weight=0.0,
                    rationale=f"Falha na execução: {res}",
                ))
            elif isinstance(res, AgentSignal):
                signals.append(res)

        # 3. Deliberação do Juiz de Consenso (com timeout LLM opcional de 1.0s)
        eff_weights = self._resolve_regime_weights(context)
        eff_calib = self._resolve_regime_calibration(context)
        regime_str = self._resolve_regime(context)
        judge_kwargs: Dict[str, Any] = {
            "signals": signals,
            "llm_assistant": self.llm_assistant,
            "weights_override": eff_weights,
            "use_llm": use_llm,
            "regime": regime_str,
            "agent_calibration": eff_calib,
        }
        if arbiter_mode is not None:
            judge_kwargs["arbiter_mode"] = arbiter_mode
        if audit_hold_discordance is not None:
            judge_kwargs["audit_hold_discordance"] = audit_hold_discordance
        if llm_timeout_override is not None:
            judge_kwargs["llm_timeout_override"] = llm_timeout_override
        decision = await self.consensus_judge.judge_async(**judge_kwargs)

        # 4. Checagem do Sentinela de Risco (Fase 2: Veto Estrutural dependente da direção candidata)
        if decision.direction in ("BUY", "SELL") and not decision.is_vetoed:
            phase2_context = dict(context)
            phase2_context["intended_direction"] = decision.direction
            sentinel_phase2 = await self.risk_sentinel.evaluate_async(phase2_context)
            if sentinel_phase2.is_veto:
                decision = ConsensusDecision(
                    direction="HOLD",
                    confidence=1.0,
                    is_vetoed=True,
                    veto_rationale=sentinel_phase2.rationale,
                    aggregated_score=0.0,
                    agent_signals=signals + [sentinel_phase2],
                    consensus_summary=f"OPERAÇÃO VETADA PELO SENTINELA (Fase 2 - {decision.direction}): {sentinel_phase2.rationale}",
                    llm_arbitrated=decision.llm_arbitrated,
                )

        # 5. Geração do Sinal Operacional
        sig = self.signal_generator.generate(
            decision=decision,
            symbol=symbol,
            current_price=current_price,
            atr=atr,
            timestamp=timestamp,
        )
        sig.metrics["regime"] = regime_str
        return sig

    @staticmethod
    def _build_multi_strategy_result(
        *,
        symbol: str,
        current_price: float,
        context: Dict[str, Any],
        directional_signal: TradeSignal,
        annualized_funding_rate: float,
        timestamp: int,
    ) -> Dict[str, Any]:
        # 2. Avalia a oportunidade de Funding Carry Delta-Neutro
        funding_ann = float(annualized_funding_rate or context.get("funding_rate_annualized", 0.0))
        funding_z = float(context.get("funding_zscore", 0.0))

        # Critérios homologados na Fase R:
        # Entra em carry se funding anualizado >= 8% a.a. e Z-score de funding >= -1.0
        carry_viable = funding_ann >= 0.08 and funding_z >= -1.0
        carry_exit_warning = funding_ann < 0.02 or funding_z < -2.0

        # Regime macro dominante (SMA 200)
        dist200 = float(context.get("dist_sma_200", 0.0) or 0.0)
        if dist200 != dist200:  # NaN >= 0 é False -> classificaria BEAR espuriamente
            dist200 = 0.0
        macro_bull = dist200 >= 0.0
        regime_str = "BULL_TREND" if macro_bull else "BEAR_TREND"

        carry_rec = (
            "DELTA_NEUTRAL_CARRY_ACTIVE" if carry_viable else
            ("CLOSE_CARRY" if carry_exit_warning else "HOLD_CARRY_NEUTRAL")
        )

        # Alocação teórica de capital (Paper Trading)
        carry_w = 0.60 if carry_viable else 0.0
        dir_w = 0.40 if directional_signal.direction in ["BUY", "SELL"] else 0.0
        cash_w = max(0.0, 1.0 - carry_w - dir_w)

        return {
            "symbol": symbol,
            "timestamp": timestamp,
            "current_price": current_price,
            "regime": regime_str,
            "directional_signal": directional_signal.to_dict(),
            "carry_opportunity": {
                "annualized_funding_pct": round(funding_ann * 100.0, 2),
                "funding_zscore": round(funding_z, 2),
                "is_carry_viable": carry_viable,
                "carry_exit_warning": carry_exit_warning,
                "strategy_recommendation": carry_rec,
            },
            "suggested_hybrid_allocation": {
                "carry_allocation_pct": round(carry_w * 100.0, 1),
                "directional_allocation_pct": round(dir_w * 100.0, 1),
                "cash_reserve_pct": round(cash_w * 100.0, 1),
            },
        }

    def evaluate_multi_strategy(
        self,
        symbol: str,
        current_price: float,
        context: Dict[str, Any],
        annualized_funding_rate: float = 0.0,
        timestamp: int = 0,
    ) -> Dict[str, Any]:
        """
        Avaliação Multiestratégia Institucional Integrada:
        1. Estratégia S1: Funding Carry Delta-Neutro (Spot Long + Perp Short).
        2. Estratégia S2: Direcional Estrutural via Comitê com features curadas e filtro de regime.
        3. Alocação Híbrida: Balanço dinâmico entre rendimento de funding e alfa direcional.
        """
        # 1. Avalia o sinal direcional do comitê com os filtros institucionais
        directional_signal = self.evaluate_market_deterministic(
            context=context,
            symbol=symbol,
            current_price=current_price,
            atr=float(context.get("atr_14", current_price * 0.02)),
            timestamp=timestamp,
        )
        return self._build_multi_strategy_result(
            symbol=symbol,
            current_price=current_price,
            context=context,
            directional_signal=directional_signal,
            annualized_funding_rate=annualized_funding_rate,
            timestamp=timestamp,
        )

    async def evaluate_multi_strategy_async(
        self,
        symbol: str,
        current_price: float,
        context: Dict[str, Any],
        annualized_funding_rate: float = 0.0,
        timestamp: int = 0,
        use_llm: bool = False,
        arbiter_mode: Optional[str] = None,
        audit_hold_discordance: Optional[bool] = None,
        llm_timeout_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Versão assíncrona de `evaluate_multi_strategy` com suporte ao árbitro LLM."""
        directional_signal = await self.evaluate_market_async(
            context=context,
            symbol=symbol,
            current_price=current_price,
            atr=float(context.get("atr_14", current_price * 0.02)),
            timestamp=timestamp,
            use_llm=use_llm,
            arbiter_mode=arbiter_mode,
            audit_hold_discordance=audit_hold_discordance,
            llm_timeout_override=llm_timeout_override,
        )
        return self._build_multi_strategy_result(
            symbol=symbol,
            current_price=current_price,
            context=context,
            directional_signal=directional_signal,
            annualized_funding_rate=annualized_funding_rate,
            timestamp=timestamp,
        )

