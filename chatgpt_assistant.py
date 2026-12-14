"""
Stub do Assistente LLM (ChatGPT / Claude / Local LLM) para a Fase 4.
IMPORTANTE:
- Desativado por padrão (`enabled=False`).
- NUNCA é invocado ou utilizado em backtest histórico (não-determinístico e sem série histórica).
- Utilizado estritamente como árbitro opcional em live trading com cascata de timeout controlada.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional, Sequence

from antigravity_cli_arbiter import (
    DEFAULT_ANTIGRAVITY_FALLBACK_MODELS,
    DEFAULT_ANTIGRAVITY_MODEL,
    AntigravityAuthError,
    AntigravityRateLimitError,
    resolve_agy_binary,
    resolve_antigravity_model_chain,
    run_agy_arbiter_async,
    run_agy_arbiter_sync,
)

_DEFAULT_RUN_AGY_SYNC = run_agy_arbiter_sync

logger = logging.getLogger("ia_trader.chatgpt_assistant")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] [chatgpt_assistant] %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

ANTIGRAVITY_PROVIDERS: tuple[str, ...] = ("antigravity", "agy", "antigravity-cli")
ANTIGRAVITY_AUTH_COOLDOWN_S = 300.0
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
DEFAULT_GEMINI_FALLBACK_MODELS: tuple[str, ...] = ("gemini-3.6-flash", "gemini-3.5-flash-lite")
DECISION_MODEL_NAME = "gemini-decision-1"
DECISIONS_API_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
DEPRECATED_GEMINI_PREFIXES = ("gemini-2.5", "gemini-2.0", "gemini-1.5")
LOW_ONLY_THINKING_PREFIXES = ("gemini-4-", "gemini-3.8-flash")
MINIMAL_THINKING_PREFIXES = ("gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.1-flash", "gemini-3-flash")
MISSING_KEY_WARN_INTERVAL_S = 3600.0
GEMINI_ARBITER_SYSTEM_INSTRUCTION = (
    "You are the Consensus Risk Auditor for IA Trader. "
    "Evaluate conflicting or borderline multi-agent trading signals strictly for risk sanity "
    "and return JSON matching the schema: direction ('BUY', 'SELL', 'HOLD'), confidence (0.0 to 1.0), and concise rationale."
)
ARBITER_DECISION_CRITERIA: Dict[str, str] = {
    "BUY": "Approve long entry: directional confluence and risk/reward are clearly favorable.",
    "SELL": "Approve short entry: directional confluence and risk/reward are clearly favorable.",
    "HOLD": "Veto or stand aside: signals conflict materially, risk is elevated, or edge is weak.",
}
ARBITER_RESPONSE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "direction": {"type": "string", "enum": ["BUY", "SELL", "HOLD"]},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "rationale": {"type": "string"},
    },
    "required": ["direction", "confidence", "rationale"],
    "additionalProperties": False,
}


def _get_default_ollama_url() -> str:
    """Resolve o endpoint do Ollama (variável de ambiente, localhost ou gateway WSL)."""
    env_url = os.getenv("OLLAMA_BASE_URL") or os.getenv("OLLAMA_HOST")
    if env_url:
        return env_url.rstrip("/")

    # Tenta descobrir o gateway Windows a partir do WSL2
    try:
        host_ip = (
            subprocess.check_output("ip route show default 2>/dev/null | awk '{print $3}'", shell=True)
            .decode()
            .strip()
        )
        if host_ip:
            return f"http://{host_ip}:11434"
    except Exception:
        pass

    return "http://127.0.0.1:11434"


class ChatGPTAssistant:
    """
    Interface controlada para chamadas LLM de alto nível (Antigravity CLI, Gemini API ou Ollama).
    """

    DEFAULT_ANTIGRAVITY_MODEL = DEFAULT_ANTIGRAVITY_MODEL
    DEFAULT_ANTIGRAVITY_FALLBACK_MODELS = DEFAULT_ANTIGRAVITY_FALLBACK_MODELS
    DEFAULT_GEMINI_MODEL = DEFAULT_GEMINI_MODEL
    DEFAULT_GEMINI_FALLBACK_MODELS = DEFAULT_GEMINI_FALLBACK_MODELS

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        provider: str = "ollama",
        base_url: Optional[str] = None,
        enabled: bool = False,
        timeout: float = 5.0,
        fallback_models: Optional[Sequence[str]] = None,
        cli_path: Optional[str] = None,
        auth_cooldown_s: float = ANTIGRAVITY_AUTH_COOLDOWN_S,
        rate_limit_cooldown_s: float = 60.0,
    ):
        self.api_key = api_key
        self.cli_path = cli_path
        self.auth_cooldown_s = max(0.0, float(auth_cooldown_s))
        self.rate_limit_cooldown_s = max(0.0, float(rate_limit_cooldown_s))
        self.provider = provider.lower()
        if model is None:
            if self.provider in ANTIGRAVITY_PROVIDERS:
                self.model = os.getenv("ANTIGRAVITY_ARBITER_MODEL") or DEFAULT_ANTIGRAVITY_MODEL
            elif self.provider in ("gemini", "google"):
                self.model = os.getenv("GEMINI_ARBITER_MODEL") or DEFAULT_GEMINI_MODEL
            else:
                self.model = "llama3.1:latest"
        else:
            self.model = model
        self.fallback_models: Optional[tuple[str, ...]] = (
            tuple(str(m).strip() for m in fallback_models if str(m).strip())
            if fallback_models is not None
            else None
        )
        self.base_url = (base_url.rstrip("/") if base_url else None) or _get_default_ollama_url()
        self.enabled = enabled
        self.timeout = timeout
        self._gemini_clients: Dict[str, Any] = {}
        self._last_missing_key_warn_mono: float = 0.0
        self._last_missing_cli_warn_mono: Optional[float] = None
        self._last_antigravity_auth_warn_mono: Optional[float] = None
        self._last_antigravity_auth_error_mono: Optional[float] = None
        self._last_antigravity_rate_limit_mono: Optional[float] = None

    @staticmethod
    def _fallback_dict(rationale: str, error_kind: str) -> Dict[str, Any]:
        return {
            "direction": "HOLD",
            "confidence": 0.50,
            "rationale": rationale,
            "fallback": True,
            "error_kind": error_kind,
        }

    @staticmethod
    def _upgrade_legacy_gemini_model(raw: str) -> str:
        lowered = raw.lower()
        if any(lowered.startswith(prefix) for prefix in DEPRECATED_GEMINI_PREFIXES):
            logger.warning(
                "Modelo Gemini legado '%s' substituído automaticamente por '%s'.",
                raw,
                DEFAULT_GEMINI_MODEL,
            )
            return DEFAULT_GEMINI_MODEL
        return raw

    def _resolve_gemini_model(self) -> str:
        """Resolve modelo Gemini atual, respeitando GEMINI_ARBITER_MODEL e atualizando modelos legados."""
        raw = str(self.model or "").strip()
        if not raw or "gemini" not in raw.lower():
            raw = (os.getenv("GEMINI_ARBITER_MODEL") or DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
        return self._upgrade_legacy_gemini_model(raw)

    def _resolve_gemini_model_chain(self) -> List[str]:
        """Monta a cascata ordenada (primário + fallbacks) sem duplicatas e sem modelos legados."""
        primary = self._resolve_gemini_model()
        chain: List[str] = [primary]
        if self.fallback_models is not None:
            raw_fallbacks: Sequence[str] = self.fallback_models
        else:
            env_fb = os.getenv("GEMINI_ARBITER_FALLBACK_MODELS")
            if env_fb is not None:
                raw_fallbacks = [m.strip() for m in env_fb.split(",") if m.strip()]
            else:
                raw_fallbacks = DEFAULT_GEMINI_FALLBACK_MODELS

        for candidate in raw_fallbacks:
            cand = str(candidate or "").strip()
            if not cand or "gemini" not in cand.lower():
                continue
            cand = self._upgrade_legacy_gemini_model(cand)
            if cand not in chain:
                chain.append(cand)
        return chain

    def _resolve_antigravity_model_chain(self) -> List[str]:
        """Monta a cascata ordenada do Antigravity CLI sem duplicatas."""
        return resolve_antigravity_model_chain(self.model, self.fallback_models)

    @staticmethod
    def _generation_config_for_model(model_name: str) -> Dict[str, Any]:
        """Seleciona thinking_level compatível com o modelo (qualidade no primário, baixa latência nos fallbacks)."""
        lowered = model_name.lower()
        cfg: Dict[str, Any] = {"max_output_tokens": 1024}
        if any(lowered.startswith(prefix) for prefix in LOW_ONLY_THINKING_PREFIXES):
            cfg["thinking_level"] = "low"
        elif any(lowered.startswith(prefix) for prefix in MINIMAL_THINKING_PREFIXES):
            cfg["thinking_level"] = "minimal"
        return cfg

    def _timeout_for_attempt(self, attempt_index: int, model_name: str) -> float:
        """Timeout por tentativa: primário usa self.timeout; fallbacks usam teto enxuto proporcional ao tier."""
        base = max(0.5, float(self.timeout))
        if attempt_index == 0:
            return base
        lowered = model_name.lower()
        if self.provider in ANTIGRAVITY_PROVIDERS:
            if "flash" in lowered or lowered.endswith("-low"):
                return min(base, 14.0)
            return min(base, 16.0)
        if lowered == DECISION_MODEL_NAME:
            return min(base, 2.0)
        if "flash-lite" in lowered:
            return min(base, 2.5)
        if "flash" in lowered:
            return min(base, 3.5)
        return min(base, 5.0)

    def _get_gemini_client(self, api_key: str) -> Any:
        client = self._gemini_clients.get(api_key)
        if client is None:
            from google import genai

            client = genai.Client(api_key=api_key)
            self._gemini_clients[api_key] = client
        return client

    async def analyze_async(self, prompt: str) -> Optional[Dict[str, Any]]:
        """
        Execução assíncrona com verificação de habilitação estrita.
        Se desativado, retorna None imediatamente sem realizar chamadas de rede.
        """
        if not self.enabled:
            logger.debug("Assistente LLM desativado por governança (stub ativo).")
            return None

        if self.provider in ANTIGRAVITY_PROVIDERS:
            return await self._call_antigravity(prompt)

        if self.provider in ("gemini", "google"):
            return await self._call_gemini(prompt)

        if self.provider == "openai" and not self.api_key:
            logger.warning("Assistente OpenAI habilitado mas sem chave de API.")
            return None

        if self.provider == "ollama":
            return await self._call_ollama(prompt)

        # Fallback stub para outros provedores
        return {
            "direction": "HOLD",
            "confidence": 0.50,
            "rationale": "Arbitragem LLM stub (desativada no ambiente padrão de simulação).",
        }

    async def _call_ollama(self, prompt: str) -> Dict[str, Any]:
        """Chama o Ollama local com formatação JSON forçada e timeout controlado."""
        def _request_sync() -> Dict[str, Any]:
            payload = json.dumps({
                "model": self.model,
                "prompt": (
                    f"{prompt}\n\n"
                    "Responda EXCLUSIVAMENTE em formato JSON com o seguinte schema:\n"
                    '{"direction": "BUY"|"SELL"|"HOLD", "confidence": float_entre_0_e_1, "rationale": "motivo conciso"}'
                ),
                "format": "json",
                "stream": False,
                "options": {
                    "num_predict": 80,
                    "temperature": 0.1,
                },
            }).encode("utf-8")

            url = f"{self.base_url}/api/generate"
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                parsed = json.loads(data.get("response", "{}"))
                direction = str(parsed.get("direction", "HOLD")).upper()
                if direction not in ("BUY", "SELL", "HOLD"):
                    direction = "HOLD"
                confidence = float(parsed.get("confidence", 0.50))
                confidence = max(0.0, min(1.0, confidence))
                rationale = str(parsed.get("rationale", "Inferência local Ollama."))
                return {
                    "direction": direction,
                    "confidence": confidence,
                    "rationale": rationale,
                }

        try:
            return await asyncio.to_thread(_request_sync)
        except Exception as e:
            logger.warning("Falha na chamada ao Ollama local: %s. Retornando HOLD seguro.", e)
            err_kind = "timeout" if isinstance(e, (TimeoutError, asyncio.TimeoutError)) else "runtime"
            return self._fallback_dict(f"Falha/Timeout no Ollama: {e}", err_kind)

    @staticmethod
    def _validate_arbiter_payload(
        direction_raw: Any,
        conf_raw: Any,
        rationale_raw: Any,
        model_name: str,
        provider_label: str = "Google Gemini",
    ) -> Dict[str, Any]:
        direction = str(direction_raw or "").upper().strip()
        if direction not in ("BUY", "SELL", "HOLD"):
            raise ValueError(f"Direção inválida retornada pelo {provider_label} ({model_name}): {direction_raw!r}")
        if isinstance(conf_raw, bool):
            raise ValueError(f"Confiança booleana inválida retornada pelo {provider_label} ({model_name}): {conf_raw!r}")
        confidence = float(conf_raw)
        if not math.isfinite(confidence):
            raise ValueError(f"Confiança não finita retornada pelo {provider_label} ({model_name}): {conf_raw!r}")
        confidence = max(0.0, min(1.0, confidence))
        rationale = str(rationale_raw or "").strip() or f"Inferência {provider_label} ({model_name})."
        return {
            "direction": direction,
            "confidence": confidence,
            "rationale": rationale,
            "model": model_name,
            "fallback": False,
        }

    def _call_gemini_interaction_sync(
        self,
        api_key: str,
        model_name: str,
        prompt: str,
        attempt_timeout: float,
    ) -> Dict[str, Any]:
        client = self._get_gemini_client(api_key)
        interaction = client.interactions.create(
            model=model_name,
            system_instruction=GEMINI_ARBITER_SYSTEM_INSTRUCTION,
            input=prompt,
            store=False,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": ARBITER_RESPONSE_SCHEMA,
            },
            generation_config=self._generation_config_for_model(model_name),
            timeout=attempt_timeout,
        )
        text = getattr(interaction, "output_text", None)
        if not text or not isinstance(text, str):
            raise ValueError(f"Resposta vazia da Gemini Interactions API ({model_name})")
        parsed = json.loads(text)
        if not isinstance(parsed, dict) or "direction" not in parsed:
            raise ValueError(f"JSON fora do contrato do árbitro ({model_name}): {parsed!r}")
        return self._validate_arbiter_payload(
            parsed.get("direction"),
            parsed.get("confidence", 0.50),
            parsed.get("rationale"),
            model_name,
        )

    def _call_gemini_decision_sync(
        self,
        api_key: str,
        prompt: str,
        attempt_timeout: float,
    ) -> Dict[str, Any]:
        """Chama gemini-decision-1 (Decisions API v1beta) retornando escolha e probabilidade calibrada."""
        questions = {
            "direction": {
                "type": "choice",
                "instructions": f"{GEMINI_ARBITER_SYSTEM_INSTRUCTION} Choose the final risk-audited action.",
                "criteria": ARBITER_DECISION_CRITERIA,
            }
        }
        body = json.dumps(
            {
                "model": DECISION_MODEL_NAME,
                "input": prompt,
                "questions": questions,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            DECISIONS_API_URL,
            data=body,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=attempt_timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        answers = data.get("answers") if isinstance(data, dict) else None
        ans = answers.get("direction") if isinstance(answers, dict) else None
        if not isinstance(ans, dict) or "choice" not in ans:
            raise ValueError(f"Resposta fora do contrato da Decisions API: {data!r}")
        probs = ans.get("probabilities") if isinstance(ans.get("probabilities"), dict) else {}
        prob_str = ", ".join(
            f"{k}={float(probs[k]):.2f}"
            for k in ("BUY", "SELL", "HOLD")
            if k in probs and isinstance(probs[k], (int, float))
        )
        rationale = (
            f"Gemini Decision 1 calibrated choice ({prob_str})."
            if prob_str
            else "Gemini Decision 1 calibrated choice."
        )
        return self._validate_arbiter_payload(
            ans.get("choice"),
            ans.get("confidence", 0.50),
            rationale,
            DECISION_MODEL_NAME,
        )

    async def _call_antigravity(self, prompt: str) -> Dict[str, Any]:
        """Chama a cascata do Antigravity CLI oficial (`agy -p`) com JSON schema e fallback seguro."""
        binary = resolve_agy_binary(self.cli_path)
        if not binary:
            now_mono = time.monotonic()
            if self._last_missing_cli_warn_mono is None or (now_mono - self._last_missing_cli_warn_mono) >= MISSING_KEY_WARN_INTERVAL_S:
                self._last_missing_cli_warn_mono = now_mono
                logger.warning("Antigravity CLI ('agy') não encontrado no ambiente. Fallback determinístico ativo.")
            return self._fallback_dict("Antigravity CLI ('agy') não encontrado.", "runtime")

        now_mono = time.monotonic()
        if (
            self.auth_cooldown_s > 0.0
            and self._last_antigravity_auth_error_mono is not None
            and (now_mono - self._last_antigravity_auth_error_mono) < self.auth_cooldown_s
        ):
            return self._fallback_dict(
                "Antigravity CLI aguardando login interativo ('agy'); fallback determinístico ativo.",
                "auth",
            )

        if (
            self.rate_limit_cooldown_s > 0.0
            and self._last_antigravity_rate_limit_mono is not None
            and (now_mono - self._last_antigravity_rate_limit_mono) < self.rate_limit_cooldown_s
        ):
            return self._fallback_dict(
                "Antigravity CLI em cooldown de rate limit (429); fallback determinístico ativo.",
                "rate_limit",
            )

        chain = self._resolve_antigravity_model_chain()
        errors: List[str] = []
        last_error_kind = "runtime"
        saw_rate_limit = False

        for idx, model_name in enumerate(chain):
            attempt_timeout = self._timeout_for_attempt(idx, model_name)
            is_last = idx == len(chain) - 1
            try:
                if run_agy_arbiter_sync is not _DEFAULT_RUN_AGY_SYNC:
                    raw_payload = await asyncio.wait_for(
                        asyncio.to_thread(
                            run_agy_arbiter_sync,
                            binary,
                            model_name,
                            GEMINI_ARBITER_SYSTEM_INSTRUCTION,
                            prompt,
                            ARBITER_RESPONSE_SCHEMA,
                            attempt_timeout,
                        ),
                        timeout=attempt_timeout + 2.0,
                    )
                else:
                    raw_payload = await run_agy_arbiter_async(
                        binary,
                        model_name,
                        GEMINI_ARBITER_SYSTEM_INSTRUCTION,
                        prompt,
                        ARBITER_RESPONSE_SCHEMA,
                        attempt_timeout,
                    )
                res = self._validate_arbiter_payload(
                    raw_payload.get("direction"),
                    raw_payload.get("confidence", 0.50),
                    raw_payload.get("rationale"),
                    model_name,
                    provider_label="Antigravity CLI",
                )
                self._last_antigravity_auth_error_mono = None
                self._last_antigravity_rate_limit_mono = None
                if idx > 0:
                    logger.info(
                        "Árbitro Antigravity CLI resolvido via fallback '%s' (tentativa %d/%d).",
                        model_name,
                        idx + 1,
                        len(chain),
                    )
                return res
            except AntigravityAuthError as e:
                errors.append(f"{model_name}: {e}")
                last_error_kind = "auth"
                err_mono = time.monotonic()
                self._last_antigravity_auth_error_mono = err_mono
                if self._last_antigravity_auth_warn_mono is None or (err_mono - self._last_antigravity_auth_warn_mono) >= MISSING_KEY_WARN_INTERVAL_S:
                    self._last_antigravity_auth_warn_mono = err_mono
                    logger.warning("Antigravity CLI requer login único ('agy' no terminal): %s. Fallback determinístico ativo.", e)
                break
            except AntigravityRateLimitError as e:
                errors.append(f"{model_name}: {e}")
                last_error_kind = "rate_limit"
                saw_rate_limit = True
                if not is_last:
                    logger.warning(
                        "Rate limit no Antigravity CLI '%s' (%s). Tentando fallback '%s'.",
                        model_name,
                        e,
                        chain[idx + 1],
                    )
                else:
                    logger.warning(
                        "Rate limit na chamada ao Antigravity CLI '%s': %s. Ativando cooldown e fallback determinístico.",
                        model_name,
                        e,
                    )
            except (asyncio.TimeoutError, TimeoutError):
                errors.append(f"{model_name}: timeout {attempt_timeout:.1f}s")
                last_error_kind = "timeout"
                if not is_last:
                    logger.warning(
                        "Timeout no Antigravity CLI '%s' (%.1fs). Tentando fallback '%s'.",
                        model_name,
                        attempt_timeout,
                        chain[idx + 1],
                    )
                else:
                    logger.warning(
                        "Timeout na chamada ao Antigravity CLI '%s' (%.1fs). Ativando fallback determinístico.",
                        model_name,
                        attempt_timeout,
                    )
            except ValueError as e:
                errors.append(f"{model_name}: {e}")
                last_error_kind = "invalid_json"
                if not is_last:
                    logger.warning(
                        "JSON inválido no Antigravity CLI '%s' (%s). Tentando fallback '%s'.",
                        model_name,
                        e,
                        chain[idx + 1],
                    )
                else:
                    logger.warning(
                        "JSON inválido na chamada ao Antigravity CLI '%s': %s. Ativando fallback determinístico.",
                        model_name,
                        e,
                    )
            except Exception as e:
                errors.append(f"{model_name}: {e}")
                last_error_kind = "runtime"
                if not is_last:
                    logger.warning(
                        "Falha no Antigravity CLI '%s' (%s). Tentando fallback '%s'.",
                        model_name,
                        e,
                        chain[idx + 1],
                    )
                else:
                    logger.warning(
                        "Falha na chamada ao Antigravity CLI '%s': %s. Ativando fallback determinístico.",
                        model_name,
                        e,
                    )

        if saw_rate_limit and last_error_kind != "auth":
            self._last_antigravity_rate_limit_mono = time.monotonic()

        return self._fallback_dict(
            f"Falha/Timeout na cascata Antigravity CLI ({'; '.join(errors)})",
            last_error_kind,
        )

    async def _call_gemini(self, prompt: str) -> Dict[str, Any]:
        """Chama a cascata Google Gemini (primário qualidade-primeiro + fallbacks rápidos) com store=False."""
        api_key = self.api_key if self.api_key else (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
        if not api_key:
            now_mono = time.monotonic()
            if self._last_missing_key_warn_mono == 0.0 or (now_mono - self._last_missing_key_warn_mono) >= MISSING_KEY_WARN_INTERVAL_S:
                self._last_missing_key_warn_mono = now_mono
                logger.warning("Assistente Gemini habilitado mas sem chave de API (GEMINI_API_KEY). Fallback determinístico ativo.")
            return self._fallback_dict("Gemini API Key não configurada.", "auth")

        chain = self._resolve_gemini_model_chain()
        errors: List[str] = []
        last_error_kind = "runtime"

        for idx, model_name in enumerate(chain):
            attempt_timeout = self._timeout_for_attempt(idx, model_name)
            is_last = idx == len(chain) - 1
            try:
                if model_name.lower() == DECISION_MODEL_NAME:
                    res = await asyncio.wait_for(
                        asyncio.to_thread(self._call_gemini_decision_sync, api_key, prompt, attempt_timeout),
                        timeout=attempt_timeout,
                    )
                else:
                    res = await asyncio.wait_for(
                        asyncio.to_thread(self._call_gemini_interaction_sync, api_key, model_name, prompt, attempt_timeout),
                        timeout=attempt_timeout,
                    )
                if idx > 0:
                    logger.info(
                        "Árbitro Gemini resolvido via fallback '%s' (tentativa %d/%d).",
                        model_name,
                        idx + 1,
                        len(chain),
                    )
                return res
            except asyncio.TimeoutError:
                err_msg = f"{model_name}: timeout {attempt_timeout:.1f}s"
                errors.append(err_msg)
                last_error_kind = "timeout"
                if not is_last:
                    logger.warning(
                        "Timeout no Google Gemini '%s' (%.1fs). Tentando fallback '%s'.",
                        model_name,
                        attempt_timeout,
                        chain[idx + 1],
                    )
                else:
                    logger.warning(
                        "Timeout na chamada ao Google Gemini '%s' (%.1fs). Ativando fallback determinístico.",
                        model_name,
                        attempt_timeout,
                    )
            except ValueError as e:
                err_msg = f"{model_name}: {e}"
                errors.append(err_msg)
                last_error_kind = "invalid_json"
                if not is_last:
                    logger.warning(
                        "JSON inválido no Google Gemini '%s' (%s). Tentando fallback '%s'.",
                        model_name,
                        e,
                        chain[idx + 1],
                    )
                else:
                    logger.warning(
                        "JSON inválido na chamada ao Google Gemini '%s': %s. Ativando fallback determinístico.",
                        model_name,
                        e,
                    )
            except Exception as e:
                err_msg = f"{model_name}: {e}"
                errors.append(err_msg)
                last_error_kind = "timeout" if isinstance(e, TimeoutError) else "runtime"
                if not is_last:
                    logger.warning(
                        "Falha no Google Gemini '%s' (%s). Tentando fallback '%s'.",
                        model_name,
                        e,
                        chain[idx + 1],
                    )
                else:
                    logger.warning(
                        "Falha na chamada ao Google Gemini '%s': %s. Ativando fallback determinístico.",
                        model_name,
                        e,
                    )

        return self._fallback_dict(
            f"Falha/Timeout na cascata Gemini ({'; '.join(errors)})",
            last_error_kind,
        )

