"""
Módulo de Juiz de Consenso (Consensus Judge) da Fase 4.
Agrega os votos ponderados dos agentes especialistas em uma decisão unificada.
Garante:
1. Precedência absoluta de VETO do RiskSentinelAgent.
2. Ponderação matemática configurada a priori ou otimizada estritamente no treino.
3. Timeout estrito de 4.5s para árbitro LLM com fallback determinístico local imediato.
4. Isolamento estrito: LLM desativada por padrão e 100% ausente no backtesting.
"""

from __future__ import annotations

import asyncio
import logging
import math
import sys
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional, Tuple

from agents.base_agent import AgentSignal

logger = logging.getLogger("ia_trader.consensus")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] [consensus] %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


@dataclass
class ConsensusDecision:
    """Decisão soberana consolidada do Comitê de Agentes."""
    direction: str                     # 'BUY', 'SELL', 'HOLD'
    confidence: float                  # [0.0, 1.0]
    is_vetoed: bool = False
    veto_rationale: Optional[str] = None
    aggregated_score: float = 0.0      # [-1.0, +1.0]
    agent_signals: List[AgentSignal] = field(default_factory=list)
    consensus_summary: str = ""
    llm_arbitrated: bool = False

    def to_dict(self) -> Dict[str, Any]:
        res = asdict(self)
        res["agent_signals"] = [s.to_dict() for s in self.agent_signals]
        return res


class ConsensusJudge:
    """
    Árbitro e sintetizador de consenso entre agentes independentes.
    """

    def __init__(
        self,
        min_consensus_threshold: float = 0.30,
        default_weights: Optional[Dict[str, float]] = None,
        llm_timeout_seconds: float = 4.5,
        allow_contextual_abstain: bool = True,
        contextual_agents: Optional[set] = None,
        min_directional_agents: int = 2,
        agent_calibration: Optional[Dict[str, Dict[str, float]]] = None,
        veto_only_agents: Optional[set] = None,
        max_contextual_weight_ratio: Optional[float] = 0.35,
        require_technical_confirmation: bool = True,
        block_primary_opposition: bool = True,
        block_onchain_tech_only: bool = True,
        llm_arbiter_mode: str = "active",
        audit_hold_discordance: bool = False,
        allow_hold_tiebreak: bool = False,
        shadow_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self.min_consensus_threshold = min_consensus_threshold
        self.default_weights = default_weights or {
            "RiskSentinelAgent": 1.0,
            "TechnicalAgent": 1.0,
            "OrderFlowAgent": 0.8,
            "SentimentAgent": 0.6,
            "MacroAgent": 0.6,
            "OnChainAgent": 0.5,
        }
        self.llm_timeout_seconds = llm_timeout_seconds
        self.allow_contextual_abstain = allow_contextual_abstain
        self.contextual_agents = (
            contextual_agents if contextual_agents is not None else {"SentimentAgent", "MacroAgent", "OnChainAgent"}
        )
        self.min_directional_agents = min_directional_agents
        self.agent_calibration = dict(agent_calibration) if agent_calibration else {}
        # Veto-only sentinels emit HOLD when clear; counting that HOLD in total_weight dilutes directional consensus.
        self.veto_only_agents = veto_only_agents if veto_only_agents is not None else {"RiskSentinelAgent"}
        # Cap active contextual agents (slow D-1 Macro/OnChain/Sentiment) relative to active primary agents so
        # persistent macro/on-chain regimes cannot mathematically block counter-trend setups.
        self.max_contextual_weight_ratio = self._validate_contextual_ratio(max_contextual_weight_ratio)
        self.require_technical_confirmation = bool(require_technical_confirmation)
        self.block_primary_opposition = bool(block_primary_opposition)
        # Patch S7 (v1.0.20 — OOS 2025-2026): TechnicalAgent + OnChainAgent sozinhos (sem OrderFlow/Macro/Sentiment)
        # formam a 2ª pior combinação do comitê (n=1193, WR=33.9%, PF=0.59, -380R); bloqueia por padrão.
        self.block_onchain_tech_only = bool(block_onchain_tech_only)
        mode_norm = str(llm_arbiter_mode or "active").strip().lower()
        if mode_norm not in ("off", "shadow", "active"):
            raise ValueError(f"llm_arbiter_mode inválido: {llm_arbiter_mode!r}")
        self.llm_arbiter_mode: str = mode_norm
        self.audit_hold_discordance: bool = bool(audit_hold_discordance)
        self.allow_hold_tiebreak: bool = bool(allow_hold_tiebreak)
        self.shadow_callback: Optional[Callable[[Dict[str, Any]], None]] = shadow_callback
        self.last_audit_record: Optional[Dict[str, Any]] = None

    @staticmethod
    def _validate_contextual_ratio(ratio: Optional[float]) -> Optional[float]:
        if ratio is None:
            return None
        val = float(ratio)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"max_contextual_weight_ratio inválido: {ratio!r} (esperado None ou float finito >= 0.0)")
        return val

    def set_agent_calibration(self, calib: Dict[str, Dict[str, float]]) -> None:
        """Define ou atualiza mapa de calibração empírica dos agentes."""
        self.agent_calibration = dict(calib)

    def _apply_confidence_calibration(
        self,
        signals: List[AgentSignal],
        regime: Optional[str] = None,
        agent_calibration: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> List[AgentSignal]:
        """
        Nível 1 & Nível 2 do Protocolo S2 (docs/S2_CALIBRACAO_AGENTES_BACKTEST.md):
        Dampening de confiança para agentes com sobreconfiança severa em qualquer regime explícito,
        incluindo SIDEWAYS_RANGE e demais regimes (ex.: TREND_FOLLOWING, BREAKOUT).
        """
        calib_map = agent_calibration if agent_calibration is not None else self.agent_calibration
        if not signals:
            return signals

        calibrated_signals = []

        for sig in signals:
            if sig.is_veto:
                calibrated_signals.append(sig)
                continue

            conf = float(sig.confidence)
            should_dampen = False
            dampen_reason = ""
            calibrated_conf = conf

            # Busca informações de calibração: primeiro no mapa, depois nas métricas do próprio sinal
            c_info = calib_map.get(sig.agent_name) if calib_map else None
            if c_info is None and getattr(sig, "metrics", None):
                c_info = sig.metrics

            if c_info:
                # Guarda de amostragem: não aplicar dampening se houver poucas amostras
                n_samples = c_info.get("total_samples")
                if n_samples is not None and int(n_samples) < 5:
                    calibrated_signals.append(sig)
                    continue

                acc = float(c_info.get("accuracy", 1.0))
                ece = float(c_info.get("ece", 0.0))

                if regime == "SIDEWAYS_RANGE":
                    # Patch S4 (v1.0.6-s4): Dampening em SIDEWAYS_RANGE só penaliza sobreconfiança
                    # improdutiva (ece > 0.15 com acurácia < 55%) ou baixa assertividade (< 45%).
                    # Agentes com acurácia empírica vencedora (>= 55%, ex.: 64.3% na S3) não são
                    # travados em 0.55 (o que causava deadlock abaixo dos mínimos de 0.65/0.70/0.75).
                    if ece > 0.15 and acc < 0.55:
                        should_dampen = True
                        dampen_reason = f"ECE {ece:.2f} > 0.15 (acc={acc:.1%}) em SIDEWAYS_RANGE"
                        calibrated_conf = min(0.55, conf)
                    elif acc < 0.45:
                        should_dampen = True
                        dampen_reason = f"Acurácia {acc:.1%} < 45% em SIDEWAYS_RANGE"
                        calibrated_conf = min(0.55, conf)
                elif regime:
                    # Demais regimes explícitos: penalizar sobreconfiança severa (ECE > 0.20 e acurácia < 50%)
                    # ou acurácia muito baixa (< 40%).
                    if (ece > 0.20 and acc < 0.50) or (acc < 0.40):
                        should_dampen = True
                        target_cap = 0.55 if acc < 0.35 else min(0.58, conf * max(0.65, acc + 0.25))
                        calibrated_conf = min(conf, target_cap)
                        dampen_reason = f"ECE {ece:.2f} e acc {acc:.1%} em {regime}"

            if should_dampen:
                from dataclasses import replace
                new_sig = replace(sig, confidence=calibrated_conf)
                new_metrics = dict(sig.metrics) if getattr(sig, "metrics", None) else {}
                new_metrics["raw_confidence"] = conf
                new_metrics["calibrated_dampened"] = True
                new_metrics["dampen_reason"] = dampen_reason
                new_sig.metrics = new_metrics
                calibrated_signals.append(new_sig)
            else:
                calibrated_signals.append(sig)

        return calibrated_signals

    def judge_deterministic(
        self,
        signals: List[AgentSignal],
        weights_override: Optional[Dict[str, float]] = None,
        regime: Optional[str] = None,
        agent_calibration: Optional[Dict[str, Dict[str, float]]] = None,
        **kwargs: Any,
    ) -> ConsensusDecision:
        """
        Julgamento matemático rápido e determinístico com calibração de confiança.
        Executado no backtest e como fallback do árbitro LLM.
        """
        signals = self._apply_confidence_calibration(signals, regime=regime, agent_calibration=agent_calibration)

        # 1. Checagem prioritária de VETO
        for sig in signals:
            if sig.is_veto:
                return ConsensusDecision(
                    direction="HOLD",
                    confidence=1.0,
                    is_vetoed=True,
                    veto_rationale=sig.rationale,
                    aggregated_score=0.0,
                    agent_signals=signals,
                    consensus_summary=f"OPERAÇÃO VETADA PELO SENTINELA: {sig.rationale}",
                    llm_arbitrated=False,
                )

        # 2. Ponderação dos Votos
        weights = weights_override or self.default_weights
        # Agentes sinalizados com weight<=0 (ex.: fallback por falha em core.evaluate_market_async)
        # não devem diluir o denominador nem receber peso default do dicionário.
        all_signals = signals
        signals = [s for s in signals if s.weight > 0.0 or s.is_veto]

        weighted_entries: List[Tuple[AgentSignal, float]] = []
        for sig in signals:
            # Abstenção não-punitiva: agentes sem sinal, contextuais neutros ou sentinelas sem veto não diluem o denominador
            if sig.direction == "ABSTAIN":
                continue
            if self.allow_contextual_abstain and sig.agent_name in self.contextual_agents and sig.direction == "HOLD":
                continue
            if sig.agent_name in self.veto_only_agents and sig.direction == "HOLD":
                continue

            w = float(weights.get(sig.agent_name, sig.weight))
            if not math.isfinite(w) or w <= 0.0:
                continue
            weighted_entries.append((sig, w))

        # Limita proporcionalmente o peso efetivo dos agentes contextuais frente aos primários ativos
        ratio = self._validate_contextual_ratio(self.max_contextual_weight_ratio)
        if ratio is not None:
            primary_weight = sum(
                w
                for s, w in weighted_entries
                if s.agent_name not in self.contextual_agents and s.agent_name not in self.veto_only_agents
            )
            contextual_weight = sum(
                w for s, w in weighted_entries if s.agent_name in self.contextual_agents
            )
            max_ctx_weight = ratio * primary_weight
            if primary_weight > 0.0 and contextual_weight > max_ctx_weight:
                scale = (max_ctx_weight / contextual_weight) if contextual_weight > 0.0 else 0.0
                weighted_entries = [
                    (s, w * scale if s.agent_name in self.contextual_agents else w)
                    for s, w in weighted_entries
                ]
                # Remove entradas cujo peso efetivo caiu para zero para não inflar quórum ou dissidentes
                weighted_entries = [(s, w) for s, w in weighted_entries if w > 0.0]

        total_weight = sum(w for _, w in weighted_entries)
        weighted_score = 0.0
        for sig, w in weighted_entries:
            if sig.direction == "BUY":
                weighted_score += w * sig.confidence
            elif sig.direction == "SELL":
                weighted_score -= w * sig.confidence
            elif sig.direction == "HOLD":
                # HOLD de agente primário ativo contribui para neutralidade (aproxima score de 0)
                pass

        norm_score = (weighted_score / total_weight) if total_weight > 0.0 else 0.0

        # 3. Classificação Direcional com Quórum Mínimo e Confirmação Primária
        buy_entries = [(s, w) for s, w in weighted_entries if s.direction == "BUY"]
        sell_entries = [(s, w) for s, w in weighted_entries if s.direction == "SELL"]
        tech_sig = next((s for s, _ in weighted_entries if s.agent_name == "TechnicalAgent"), None)
        flow_sig = next((s for s, _ in weighted_entries if s.agent_name == "OrderFlowAgent"), None)

        if norm_score >= self.min_consensus_threshold or norm_score <= -self.min_consensus_threshold:
            is_buy = norm_score >= self.min_consensus_threshold
            direction, confidence, summary = self._resolve_directional_side(
                target_dir="BUY" if is_buy else "SELL",
                opposite_dir="SELL" if is_buy else "BUY",
                maj_entries=buy_entries if is_buy else sell_entries,
                weighted_entries=weighted_entries,
                norm_score=norm_score,
                tech_sig=tech_sig,
                flow_sig=flow_sig,
            )
        else:
            direction = "HOLD"
            confidence = 0.50
            summary = f"Sem consenso mínimo unificado (Score Líquido: {norm_score:+.2f} entre limiares +/-{self.min_consensus_threshold:.2f})."

        return ConsensusDecision(
            direction=direction,
            confidence=confidence,
            is_vetoed=False,
            aggregated_score=norm_score,
            agent_signals=all_signals,
            consensus_summary=summary,
            llm_arbitrated=False,
        )

    def _resolve_directional_side(
        self,
        *,
        target_dir: str,
        opposite_dir: str,
        maj_entries: List[Tuple[AgentSignal, float]],
        weighted_entries: List[Tuple[AgentSignal, float]],
        norm_score: float,
        tech_sig: Optional[AgentSignal],
        flow_sig: Optional[AgentSignal],
    ) -> Tuple[str, float, str]:
        """Valida quórum, confirmação técnica, ausência de oposição primária e calcula confiança."""
        noun = "comprador(es)" if target_dir == "BUY" else "vendedor(es)"
        if len(maj_entries) < self.min_directional_agents:
            return "HOLD", 0.50, (
                f"Quórum direcional insuficiente: {len(maj_entries)} agente(s) {noun} "
                f"< mínimo exigido ({self.min_directional_agents}). Operação bloqueada em HOLD."
            )
        # Impede que fluxo + contextuais disparem entrada sem o sinal técnico confirmar a direção.
        if self.require_technical_confirmation and tech_sig is not None and tech_sig.direction != target_dir:
            return "HOLD", 0.50, (
                f"Confirmação técnica ausente para {target_dir} (TechnicalAgent={tech_sig.direction}). Operação bloqueada em HOLD."
            )
        if (
            self.block_primary_opposition
            and tech_sig is not None
            and flow_sig is not None
            and tech_sig.direction in ("BUY", "SELL")
            and flow_sig.direction in ("BUY", "SELL")
            and tech_sig.direction != flow_sig.direction
        ):
            return "HOLD", 0.50, (
                f"Conflito entre agentes primários (TechnicalAgent={tech_sig.direction} vs OrderFlowAgent={flow_sig.direction}). Operação bloqueada em HOLD."
            )
        if self.block_onchain_tech_only and {s.agent_name for s, _ in maj_entries} == {"TechnicalAgent", "OnChainAgent"}:
            return "HOLD", 0.50, (
                f"Consenso {target_dir} restrito a TechnicalAgent + OnChainAgent sem confirmação de OrderFlow/Macro/Sentiment. Operação bloqueada em HOLD."
            )

        maj_total_w = sum(w for _, w in maj_entries)
        maj_conf_w = sum(w * s.confidence for s, w in maj_entries)
        avg_maj_conf = maj_conf_w / maj_total_w if maj_total_w > 0.0 else abs(norm_score)

        active_weights = sum(w for s, w in weighted_entries if s.direction in ("BUY", "SELL"))
        agreement_ratio = maj_total_w / active_weights if active_weights > 0.0 else 1.0

        confidence = min(0.99, max(0.51, avg_maj_conf * (0.80 + 0.20 * agreement_ratio)))
        dissidents = [s.agent_name.replace("Agent", "") for s, _ in weighted_entries if s.direction == opposite_dir]
        dissent_txt = f" | {len(dissidents)} divergente(s): {', '.join(dissidents)}" if dissidents else " | Unânime"
        if target_dir == "BUY":
            summary = f"Consenso COMPRADOR aprovado (Score Líquido: {norm_score:+.2f} >= Limiar +{self.min_consensus_threshold:.2f}{dissent_txt})."
        else:
            summary = f"Consenso VENDEDOR aprovado (Score Líquido: {norm_score:+.2f} <= Limiar {-self.min_consensus_threshold:.2f}{dissent_txt})."
        return target_dir, confidence, summary

    def _emit_audit_record(self, record: Dict[str, Any]) -> None:
        self.last_audit_record = dict(record)
        if self.shadow_callback is not None:
            try:
                self.shadow_callback(dict(record))
            except Exception as exc:
                logger.warning("Aviso no shadow_callback do ConsensusJudge: %s", exc)

    @staticmethod
    def _arbitrated_decision(
        base: ConsensusDecision, direction: str, confidence: float, summary: str
    ) -> ConsensusDecision:
        return ConsensusDecision(
            direction=direction,
            confidence=confidence,
            is_vetoed=False,
            aggregated_score=base.aggregated_score,
            agent_signals=base.agent_signals,
            consensus_summary=summary,
            llm_arbitrated=True,
        )

    @staticmethod
    def _parse_llm_audit(
        llm_resp: Optional[Dict[str, Any]], err_kind: Optional[str], err_msg: Optional[str]
    ) -> Tuple[Optional[str], Optional[float], str, Optional[str], bool, Optional[str], Optional[str]]:
        if not isinstance(llm_resp, dict):
            return None, None, "", None, True, err_kind, err_msg
        is_fb = bool(llm_resp.get("fallback", False))
        ek = err_kind or (str(llm_resp.get("error_kind")) if llm_resp.get("error_kind") else None)
        model = str(llm_resp.get("model")) if llm_resp.get("model") else None
        rationale = str(llm_resp.get("rationale") or "")
        raw_dir = str(llm_resp.get("direction") or "").upper().strip()
        p_dir = raw_dir if raw_dir in ("BUY", "SELL", "HOLD") else None
        if p_dir is None and not is_fb and "direction" in llm_resp:
            ek, err_msg = "invalid_direction", f"direção inválida do LLM: {llm_resp.get('direction')!r}"
        try:
            cf = float(llm_resp.get("confidence", 0.50))
            p_conf = 0.0 if cf != cf else max(0.0, min(1.0, cf))
        except (TypeError, ValueError):
            p_conf = 0.50
        return p_dir, p_conf, rationale, model, is_fb, ek, err_msg

    async def judge_async(
        self,
        signals: List[AgentSignal],
        weights_override: Optional[Dict[str, float]] = None,
        llm_assistant: Optional[Any] = None,
        use_llm: bool = False,
        regime: Optional[str] = None,
        agent_calibration: Optional[Dict[str, Dict[str, float]]] = None,
        arbiter_mode: Optional[str] = None,
        audit_hold_discordance: Optional[bool] = None,
        llm_timeout_override: Optional[float] = None,
        **kwargs: Any,
    ) -> ConsensusDecision:
        """Orquestra julgamento com árbitro LLM opcional (modos off/shadow/active) em caso de discórdia."""
        base_decision = self.judge_deterministic(
            signals, weights_override=weights_override, regime=regime, agent_calibration=agent_calibration, **kwargs
        )
        eff_mode = str(self.llm_arbiter_mode if arbiter_mode is None else arbiter_mode).strip().lower()
        if eff_mode not in ("off", "shadow", "active"):
            eff_mode = "active"
        eff_audit_hold = self.audit_hold_discordance if audit_hold_discordance is None else bool(audit_hold_discordance)
        eff_timeout = float(self.llm_timeout_seconds if llm_timeout_override is None else llm_timeout_override)

        if base_decision.is_vetoed or eff_mode == "off" or not use_llm or llm_assistant is None:
            return base_decision
        if len({s.direction for s in signals if s.direction in ("BUY", "SELL") and s.confidence >= 0.60}) <= 1:
            return base_decision
        if base_decision.direction not in ("BUY", "SELL") and not eff_audit_hold:
            return base_decision

        prompt = (
            "Você é o Juiz de Consenso do Comitê IA Trader. Analise os sinais conflitantes e emita uma decisão final.\n"
            f"Base: {base_decision.direction} (score={base_decision.aggregated_score:+.3f}, "
            f"conf={base_decision.confidence:.2f}, regime={regime or 'UNKNOWN'}).\n"
            f"Sinais dos Agentes: {[s.to_dict() for s in signals]}\n"
            "Responda apenas em JSON com: direction ('BUY', 'SELL', 'HOLD'), confidence (0.0 a 1.0) e rationale."
        )
        llm_resp, err_kind, err_msg = None, None, None
        try:
            llm_resp = await asyncio.wait_for(llm_assistant.analyze_async(prompt), timeout=eff_timeout)
        except asyncio.TimeoutError:
            err_kind, err_msg = "timeout", f"timeout {eff_timeout:.2f}s"
            logger.warning("Timeout de %.2fs no árbitro LLM. Ativando fallback determinístico.", eff_timeout)
        except Exception as e:
            err_kind, err_msg = "runtime", str(e)
            logger.warning("Falha na arbitragem LLM (%s). Ativando fallback determinístico.", e)

        p_dir, p_conf, p_rat, p_mod, is_fb, err_kind, err_msg = self._parse_llm_audit(llm_resp, err_kind, err_msg)
        self._emit_audit_record({
            "mode": eff_mode, "regime": regime,
            "base_direction": base_decision.direction, "base_confidence": float(base_decision.confidence),
            "aggregated_score": float(base_decision.aggregated_score),
            "llm_direction": p_dir, "llm_confidence": p_conf,
            "llm_rationale": p_rat or err_msg or "", "llm_model": p_mod,
            "fallback": is_fb, "error_kind": err_kind,
            "would_veto": bool(not is_fb and base_decision.direction in ("BUY", "SELL") and p_dir == "HOLD"),
        })
        if eff_mode == "shadow":
            logger.info(
                "[SHADOW ARBITER] base=%s (%.2f) | llm=%s (%.2f) model=%s fallback=%s | %s",
                base_decision.direction, base_decision.confidence, p_dir or "NONE",
                p_conf if p_conf is not None else 0.0, p_mod or "none", is_fb, str(p_rat or err_msg or "")[:120],
            )
            return base_decision
        if not isinstance(llm_resp, dict) or is_fb:
            if is_fb and isinstance(llm_resp, dict):
                logger.warning("Árbitro LLM retornou fallback (%s). Mantendo '%s'.", p_rat or "sem detalhe", base_decision.direction)
            return base_decision
        if "direction" not in llm_resp or p_dir is None:
            if err_msg:
                logger.warning("Falha na arbitragem LLM (%s). Ativando fallback determinístico.", err_msg)
            return base_decision

        conf = p_conf if p_conf is not None else 0.60
        rat = p_rat or "Decisão auditada por LLM com sucesso."
        if base_decision.direction == "HOLD":
            if p_dir == "HOLD":
                logger.info("Árbitro LLM auditou HOLD com discórdia: mantido HOLD (conf=%.2f) | %s", conf, str(rat)[:140])
                return self._arbitrated_decision(base_decision, "HOLD", base_decision.confidence, f"ÁRBITRO LLM (HOLD confirmado): {rat}")
            if self.allow_hold_tiebreak and p_dir in ("BUY", "SELL"):
                logger.info("Árbitro LLM desempatou HOLD -> %s (conf=%.2f) | %s", p_dir, conf, str(rat)[:140])
                return self._arbitrated_decision(base_decision, p_dir, conf, f"ÁRBITRO LLM (tiebreak): {rat}")
            logger.warning("Árbitro LLM sugeriu '%s' sobre base HOLD (allow_hold_tiebreak=False). Mantendo HOLD.", p_dir)
            return base_decision
        if p_dir in ("BUY", "SELL") and p_dir != base_decision.direction:
            logger.warning("Árbitro LLM sugeriu '%s', divergindo de '%s'. Mantendo base.", p_dir, base_decision.direction)
            return base_decision
        logger.info("Árbitro LLM auditou discórdia: base=%s -> final=%s (conf=%.2f) | %s", base_decision.direction, p_dir, conf, str(rat)[:140])
        return self._arbitrated_decision(base_decision, p_dir, conf, f"ÁRBITRO LLM: {rat}")
