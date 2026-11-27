"""
Stub do Assistente LLM (ChatGPT / Claude / Local LLM) para a Fase 4.
IMPORTANTE:
- Desativado por padrão (`enabled=False`).
- NUNCA é invocado ou utilizado em backtest histórico (não-determinístico e sem série histórica).
- Utilizado estritamente como árbitro opcional em live trading com timeout de 2.5s.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import subprocess
import time
import urllib.request
from typing import Any, Dict, Optional

logger = logging.getLogger("ia_trader.chatgpt_assistant")

DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
DEPRECATED_GEMINI_PREFIXES = ("gemini-2.5", "gemini-2.0", "gemini-1.5")
MISSING_KEY_WARN_INTERVAL_S = 3600.0
GEMINI_ARBITER_SYSTEM_INSTRUCTION = (
    "You are the Consensus Risk Auditor for IA Trader. "
    "Evaluate conflicting or borderline multi-agent trading signals strictly for risk sanity "
    "and return JSON matching the schema: direction ('BUY', 'SELL', 'HOLD'), confidence (0.0 to 1.0), and concise rationale."
)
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
    Interface controlada para chamadas LLM de alto nível (Gemini Interactions API ou Ollama).
    """

    DEFAULT_GEMINI_MODEL = DEFAULT_GEMINI_MODEL

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        provider: str = "ollama",
        base_url: Optional[str] = None,
        enabled: bool = False,
        timeout: float = 5.0,
    ):
        self.api_key = api_key
        self.provider = provider.lower()
        if model is None:
            if self.provider in ("gemini", "google"):
                self.model = os.getenv("GEMINI_ARBITER_MODEL") or DEFAULT_GEMINI_MODEL
            else:
                self.model = "llama3.1:latest"
        else:
            self.model = model
        self.base_url = (base_url.rstrip("/") if base_url else None) or _get_default_ollama_url()
        self.enabled = enabled
        self.timeout = timeout
        self._gemini_clients: Dict[str, Any] = {}
        self._last_missing_key_warn_mono: float = 0.0

    def _resolve_gemini_model(self) -> str:
        """Resolve modelo Gemini atual, respeitando GEMINI_ARBITER_MODEL e atualizando modelos legados."""
        raw = str(self.model or "").strip()
        if not raw or "gemini" not in raw.lower():
            raw = (os.getenv("GEMINI_ARBITER_MODEL") or DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
        lowered = raw.lower()
        if any(lowered.startswith(prefix) for prefix in DEPRECATED_GEMINI_PREFIXES):
            logger.warning(
                "Modelo Gemini legado '%s' substituído automaticamente por '%s'.",
                raw,
                DEFAULT_GEMINI_MODEL,
            )
            return DEFAULT_GEMINI_MODEL
        return raw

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
            return {
                "direction": "HOLD",
                "confidence": 0.50,
                "rationale": f"Falha/Timeout no Ollama: {e}",
                "fallback": True,
            }

    async def _call_gemini(self, prompt: str) -> Dict[str, Any]:
        """Chama a Google Gemini Interactions API com schema JSON estruturado e store=False."""
        api_key = self.api_key if self.api_key else (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
        if not api_key:
            now_mono = time.monotonic()
            if self._last_missing_key_warn_mono == 0.0 or (now_mono - self._last_missing_key_warn_mono) >= MISSING_KEY_WARN_INTERVAL_S:
                self._last_missing_key_warn_mono = now_mono
                logger.warning("Assistente Gemini habilitado mas sem chave de API (GEMINI_API_KEY). Fallback determinístico ativo.")
            return {
                "direction": "HOLD",
                "confidence": 0.50,
                "rationale": "Gemini API Key não configurada.",
                "fallback": True,
            }

        def _request_sync() -> Dict[str, Any]:
            try:
                client = self._get_gemini_client(api_key)
                model_name = self._resolve_gemini_model()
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
                    generation_config={"max_output_tokens": 1024, "thinking_level": "low"},
                    timeout=self.timeout,
                )
                text = getattr(interaction, "output_text", None)
                if not text or not isinstance(text, str):
                    raise ValueError("Resposta vazia da Gemini Interactions API")
                parsed = json.loads(text)
                if not isinstance(parsed, dict) or "direction" not in parsed:
                    raise ValueError(f"JSON fora do contrato do árbitro: {parsed!r}")
                direction = str(parsed["direction"]).upper().strip()
                if direction not in ("BUY", "SELL", "HOLD"):
                    raise ValueError(f"Direção inválida retornada pelo Gemini: {direction!r}")
                raw_conf = parsed.get("confidence", 0.50)
                confidence = float(raw_conf)
                if not math.isfinite(confidence):
                    raise ValueError(f"Confiança não finita retornada pelo Gemini: {raw_conf!r}")
                confidence = max(0.0, min(1.0, confidence))
                rationale = str(parsed.get("rationale") or "").strip() or "Inferência Google Gemini."
                return {
                    "direction": direction,
                    "confidence": confidence,
                    "rationale": rationale,
                    "fallback": False,
                }
            except Exception as e:
                logger.warning("Falha na chamada ao Google Gemini: %s. Ativando fallback determinístico.", e)
                return {
                    "direction": "HOLD",
                    "confidence": 0.50,
                    "rationale": f"Falha/Timeout no Gemini: {e}",
                    "fallback": True,
                }

        try:
            return await asyncio.wait_for(asyncio.to_thread(_request_sync), timeout=self.timeout)
        except asyncio.TimeoutError:
            logger.warning("Timeout na chamada ao Google Gemini (%.1fs). Ativando fallback determinístico.", self.timeout)
            return {
                "direction": "HOLD",
                "confidence": 0.50,
                "rationale": f"Timeout de {self.timeout}s no Gemini",
                "fallback": True,
            }

