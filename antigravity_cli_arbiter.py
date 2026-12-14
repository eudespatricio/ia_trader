"""Adaptador assíncrono/síncrono para o Antigravity CLI oficial (`agy`) em modo headless."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

logger = logging.getLogger("ia_trader.antigravity_arbiter")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] [antigravity_arbiter] %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

DEFAULT_ANTIGRAVITY_MODEL = "gemini-4-hydrogen-low"
DEFAULT_ANTIGRAVITY_FALLBACK_MODELS: tuple[str, ...] = ("gemini-4-carbon-low", "gemini-4-neon-low")
ANTIGRAVITY_MODEL_ALIASES: Dict[str, str] = {
    "gemini-4-hydrogen": "gemini-4-hydrogen-low",
    "gemini-4-carbon": "gemini-4-carbon-low",
    "gemini-4-neon": "gemini-4-neon-low",
    "gemini-3.8-flash": "gemini-4-carbon-low",
    "gemini-3.8-flash-medium": "gemini-4-carbon-low",
    "gemini-3.6-flash": "gemini-4-neon-low",
    "gemini-3.6-flash-medium": "gemini-4-neon-low",
    "gemini-3.5-flash-lite": "gemini-4-neon-low",
}
SENSITIVE_EXTERNAL_ENV_KEYS: tuple[str, ...] = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "DEEPSEEK_API_KEY")
ANTIGRAVITY_AUTH_MARKERS: tuple[str, ...] = (
    "authentication required",
    "not authenticated",
    "unauthenticated",
    "please sign in",
    "signed out",
    "login required",
    "waiting for authentication",
    "authentication failed",
    "please visit the url to log in",
)
ANTIGRAVITY_RATE_LIMIT_MARKERS: tuple[str, ...] = (
    "resource_exhausted",
    "rate limit",
    "quota exceeded",
    "too many requests",
)
ANTIGRAVITY_RATE_LIMIT_REGEXES: tuple[re.Pattern[str], ...] = (re.compile(r"\b429\b"),)
TERMINAL_ABORT_REASONS: tuple[str, ...] = ("print_timeout", "interrupted", "error")
ZERO_TOOL_PROMPT_RULE = (
    "Do not invoke tools, run shell commands, or read/edit files from disk; "
    "judge ONLY from the prompt context and return strict JSON matching the schema."
)


class AntigravityAuthError(RuntimeError):
    """Indica ausência de sessão autenticada no Antigravity CLI (`agy`)."""


class AntigravityRateLimitError(RuntimeError):
    """Indica esgotamento de cota ou rate limit (429 / RESOURCE_EXHAUSTED) no Antigravity CLI (`agy`)."""


def _is_executable_file(candidate: Optional[str]) -> Optional[str]:
    if not candidate:
        return None
    expanded = os.path.expanduser(str(candidate).strip())
    return expanded if expanded and os.path.isfile(expanded) and os.access(expanded, os.X_OK) else None


def resolve_agy_binary(explicit_path: Optional[str] = None) -> Optional[str]:
    """Resolve o binário executável `agy` em ordem de prioridade determinística."""
    candidates: List[Optional[str]] = [
        explicit_path,
        os.getenv("ANTIGRAVITY_CLI_BIN"),
        shutil.which("agy"),
        str(Path.home() / ".local" / "bin" / "agy"),
        str(Path.home() / ".antigravity" / "bin" / "agy"),
        str(Path.home() / ".gemini" / "antigravity" / "bin" / "agy"),
        "/usr/local/bin/agy",
    ]
    for cand in candidates:
        valid = _is_executable_file(cand)
        if valid:
            return valid
    return None


def normalize_antigravity_model(raw: str) -> str:
    """Normaliza aliases legados para slugs válidos do Antigravity CLI."""
    cleaned = str(raw or "").strip()
    return ANTIGRAVITY_MODEL_ALIASES.get(cleaned.lower(), cleaned) if cleaned else ""


def resolve_antigravity_model_chain(
    primary: Optional[str] = None, fallback_models: Optional[Sequence[str]] = None
) -> List[str]:
    """Monta a cascata ordenada de modelos Antigravity sem duplicatas e sem `gemini-decision-1`."""
    raw_primary = str(primary or "").strip()
    if not raw_primary or raw_primary.lower() == "gemini-decision-1":
        raw_primary = (os.getenv("ANTIGRAVITY_ARBITER_MODEL") or DEFAULT_ANTIGRAVITY_MODEL).strip()
    if not raw_primary or raw_primary.lower() == "gemini-decision-1":
        raw_primary = DEFAULT_ANTIGRAVITY_MODEL

    chain: List[str] = [normalize_antigravity_model(raw_primary) or DEFAULT_ANTIGRAVITY_MODEL]
    if fallback_models is not None:
        raw_fallbacks: Sequence[str] = fallback_models
    else:
        env_fb = os.getenv("ANTIGRAVITY_ARBITER_FALLBACK_MODELS")
        raw_fallbacks = [m.strip() for m in env_fb.split(",") if m.strip()] if env_fb is not None else DEFAULT_ANTIGRAVITY_FALLBACK_MODELS

    for candidate in raw_fallbacks:
        cleaned = str(candidate or "").strip()
        if cleaned and cleaned.lower() != "gemini-decision-1":
            norm = normalize_antigravity_model(cleaned)
            if norm and norm not in chain:
                chain.append(norm)
    return chain


def build_sanitized_agy_env(base_env: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """Remove chaves externas de pagamento/API para impedir que `agy` redirecione para chaves antigas."""
    env = dict(os.environ if base_env is None else base_env)
    for key in SENSITIVE_EXTERNAL_ENV_KEYS:
        env.pop(key, None)
    return env


def build_agy_command(
    binary: str, prompt: str, model_name: str, schema: Dict[str, Any], timeout_s: float
) -> List[str]:
    """Constrói argv seguro (sem shell e sem permissões automáticas) para `agy -p`."""
    timeout_val = float(timeout_s)
    if not math.isfinite(timeout_val):
        raise ValueError(f"timeout_s deve ser finito: {timeout_s!r}")
    return [
        binary, "-p", prompt,
        "--model", model_name,
        "--output-format", "json",
        "--json-schema", json.dumps(schema, separators=(",", ":")),
        "--print-timeout", f"{max(1, int(math.ceil(timeout_val)))}s",
        "--disable-slash-commands",
        "--settings", '{"agentMode":""}',
    ]


def _looks_like_auth_error(text: str) -> bool:
    lowered = str(text or "").lower()
    return any(marker in lowered for marker in ANTIGRAVITY_AUTH_MARKERS)


def _looks_like_rate_limit_error(text: str) -> bool:
    lowered = str(text or "").lower()
    return any(marker in lowered for marker in ANTIGRAVITY_RATE_LIMIT_MARKERS) or any(
        pattern.search(lowered) is not None for pattern in ANTIGRAVITY_RATE_LIMIT_REGEXES
    )


def _decode_stream(value: Any) -> str:
    if value is None:
        return ""
    return value.decode("utf-8", errors="ignore") if isinstance(value, bytes) else str(value)


def _try_json_obj(candidate: str) -> Optional[Dict[str, Any]]:
    try:
        obj = json.loads(candidate)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _parse_json_dict(raw: str) -> Optional[Dict[str, Any]]:
    text = str(raw or "").strip()
    if not text:
        return None
    candidates: List[str] = [text]
    for block in reversed(re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.S | re.I)):
        if block.strip():
            candidates.append(block.strip())
    first_brace, last_brace = text.find("{"), text.rfind("}")
    if 0 <= first_brace < last_brace:
        candidates.append(text[first_brace : last_brace + 1])
    for cand in candidates:
        obj = _try_json_obj(cand)
        if obj is not None:
            return obj
    for line in reversed(text.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            obj = _try_json_obj(s)
            if obj is not None:
                return obj
    return None


def parse_agy_json_envelope(stdout: str, stderr: str, returncode: int, model_name: str) -> Dict[str, Any]:
    """Valida e extrai o payload estruturado retornado por `agy -p --output-format json`."""
    raw_out, raw_err = str(stdout or "").strip(), str(stderr or "").strip()
    envelope = _parse_json_dict(raw_out)
    env_err = str(envelope.get("error") or "").strip() if isinstance(envelope, dict) else ""
    status = str(envelope.get("status", "")).upper().strip() if isinstance(envelope, dict) else ""
    finished_reason = str(envelope.get("finished_reason") or "").lower().strip() if isinstance(envelope, dict) else ""
    is_success = returncode == 0 and isinstance(envelope, dict) and status == "SUCCESS" and finished_reason not in TERMINAL_ABORT_REASONS

    combined_err = "\n".join(p for p in (env_err, raw_err, raw_out) if p)
    if not is_success and _looks_like_auth_error(combined_err):
        raise AntigravityAuthError(
            f"Antigravity CLI ({model_name}) sem sessão ativa; execute 'agy' no terminal para autenticar."
        )
    explicit_err = "\n".join(p for p in (env_err, raw_err) if p)
    if not is_success and finished_reason != "print_timeout" and _looks_like_rate_limit_error(explicit_err):
        raise AntigravityRateLimitError(
            f"Rate limit/quota excedida no Antigravity CLI ({model_name}): "
            f"{env_err or raw_err or raw_out[:200]}"
        )
    if finished_reason == "print_timeout" or (returncode == 3 and finished_reason != "error"):
        raise TimeoutError(
            f"Timeout interno no Antigravity CLI ({model_name}, rc={returncode}, finished_reason={finished_reason or 'none'})"
        )
    if not is_success and _looks_like_rate_limit_error(raw_out):
        raise AntigravityRateLimitError(
            f"Rate limit/quota excedida no Antigravity CLI ({model_name}): "
            f"{env_err or raw_err or raw_out[:200]}"
        )
    if envelope is None:
        raise ValueError(f"Saída JSON inválida do Antigravity CLI ({model_name}, rc={returncode}): {raw_out[:200]!r}")
    if not is_success:
        detail = env_err or raw_err or f"status={status or 'UNKNOWN'} finished_reason={finished_reason or 'none'} rc={returncode}"
        raise RuntimeError(f"Falha no Antigravity CLI ({model_name}): {detail}")

    payload = envelope.get("structured_output")
    if isinstance(payload, dict):
        result = payload
    else:
        resp_raw = envelope.get("response")
        if isinstance(resp_raw, dict):
            result = resp_raw
        elif isinstance(resp_raw, str) and resp_raw.strip():
            result = _parse_json_dict(resp_raw)  # type: ignore[assignment]
            if result is None:
                raise ValueError(f"Campo 'response' inválido no Antigravity CLI ({model_name}): {resp_raw[:120]!r}")
        else:
            raise ValueError(f"Resposta vazia no envelope do Antigravity CLI ({model_name})")

    if not isinstance(result, dict) or "direction" not in result:
        raise ValueError(f"JSON fora do contrato do árbitro ({model_name}): {result!r}")
    return result


def _prepare_invocation(
    binary: str, model_name: str, system_instruction: str, prompt: str,
    schema: Dict[str, Any], timeout_s: float, cwd: Optional[str],
) -> tuple[str, List[str]]:
    sandbox_dir = cwd or os.path.join(tempfile.gettempdir(), "ia_trader_agy_sandbox")
    os.makedirs(sandbox_dir, mode=0o700, exist_ok=True)
    logger.debug("Invocando Antigravity CLI (%s, timeout=%.1fs)", model_name, timeout_s)
    full_prompt = f"{system_instruction.strip()}\n{ZERO_TOOL_PROMPT_RULE}\n\n{prompt}"
    return sandbox_dir, build_agy_command(binary, full_prompt, model_name, schema, timeout_s)


def run_agy_arbiter_sync(
    binary: str, model_name: str, system_instruction: str, prompt: str,
    schema: Dict[str, Any], timeout_s: float, runner: Optional[Callable[..., Any]] = None, cwd: Optional[str] = None,
) -> Dict[str, Any]:
    """Executa chamada síncrona ao `agy` em sandbox isolado e interpreta o envelope JSON."""
    sandbox_dir, cmd = _prepare_invocation(binary, model_name, system_instruction, prompt, schema, timeout_s, cwd)
    kwargs: Dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "timeout": max(0.5, float(timeout_s)) + 2.0,
        "cwd": sandbox_dir,
        "env": build_sanitized_agy_env(),
        "check": False,
    }
    if runner is None:
        kwargs["stdin"] = subprocess.DEVNULL
    try:
        proc = (runner or subprocess.run)(cmd, **kwargs)
    except subprocess.TimeoutExpired as exc:
        if _looks_like_auth_error(f"{_decode_stream(exc.stderr)}\n{_decode_stream(exc.stdout)}"):
            raise AntigravityAuthError(
                f"Antigravity CLI ({model_name}) aguardando login interativo; execute 'agy' uma vez."
            ) from exc
        raise TimeoutError(f"Timeout no Antigravity CLI ({model_name}, {timeout_s:.1f}s)") from exc

    return parse_agy_json_envelope(
        _decode_stream(getattr(proc, "stdout", "")),
        _decode_stream(getattr(proc, "stderr", "")),
        int(getattr(proc, "returncode", 0)),
        model_name,
    )


async def _terminate_subprocess(proc: Any) -> None:
    if getattr(proc, "returncode", None) is not None:
        return
    pid = getattr(proc, "pid", None)
    try:
        if pid and hasattr(os, "killpg"):
            os.killpg(pid, signal.SIGKILL)
        else:
            proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    try:
        await asyncio.wait_for(proc.wait(), timeout=1.0)
    except Exception:
        pass


async def _drain_stream(stream: Any, buf: bytearray) -> None:
    if stream is None:
        return
    while True:
        try:
            chunk = await stream.read(4096)
        except asyncio.CancelledError:
            raise
        except Exception:
            break
        if not chunk:
            break
        buf.extend(chunk)


async def run_agy_arbiter_async(
    binary: str, model_name: str, system_instruction: str, prompt: str,
    schema: Dict[str, Any], timeout_s: float, cwd: Optional[str] = None,
) -> Dict[str, Any]:
    """Executa chamada assíncrona cancelável ao `agy`, encerrando o processo filho em timeout/cancel."""
    sandbox_dir, cmd = _prepare_invocation(binary, model_name, system_instruction, prompt, schema, timeout_s, cwd)
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE, cwd=sandbox_dir, env=build_sanitized_agy_env(), start_new_session=True,
    )
    out_buf, err_buf = bytearray(), bytearray()
    proc_timeout = max(0.2, float(timeout_s)) + min(1.5, max(0.15, float(timeout_s) * 0.25))
    try:
        await asyncio.wait_for(
            asyncio.gather(_drain_stream(proc.stdout, out_buf), _drain_stream(proc.stderr, err_buf), proc.wait()),
            timeout=proc_timeout,
        )
    except asyncio.CancelledError:
        await _terminate_subprocess(proc)
        raise
    except asyncio.TimeoutError as exc:
        await _terminate_subprocess(proc)
        for stream, buf in ((proc.stderr, err_buf), (proc.stdout, out_buf)):
            if stream is not None:
                try:
                    buf.extend(await asyncio.wait_for(stream.read(), timeout=0.15))
                except Exception:
                    pass
        if _looks_like_auth_error(f"{_decode_stream(bytes(err_buf))}\n{_decode_stream(bytes(out_buf))}"):
            raise AntigravityAuthError(
                f"Antigravity CLI ({model_name}) aguardando login interativo; execute 'agy' uma vez."
            ) from exc
        raise TimeoutError(f"Timeout no Antigravity CLI ({model_name}, {timeout_s:.1f}s)") from exc

    rc = int(0 if proc.returncode is None else proc.returncode)
    return parse_agy_json_envelope(_decode_stream(bytes(out_buf)), _decode_stream(bytes(err_buf)), rc, model_name)
