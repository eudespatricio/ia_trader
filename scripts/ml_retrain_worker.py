#!/usr/bin/env python3
"""
scripts/ml_retrain_worker.py
Worker isolado de retreinamento ML (Champion-Challenger) para execução em subprocesso.

- Aplica teto de threads/arenas antes de importar NumPy/LightGBM/scikit-learn.
- Reduz prioridade de CPU com os.nice(10) quando suportado.
- Envia todo log e saída intermediária para stderr; stdout emite apenas 1 linha JSON limpa.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import signal
import sys
import threading
from typing import Any, Dict, List, Optional

# Teto de threads e arenas de memória ANTES de importar bibliotecas numéricas/ML.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")
os.environ.setdefault("ML_RETRAIN_MAX_THREADS", os.environ["OMP_NUM_THREADS"])
os.environ.setdefault("LOKY_MAX_CPU_COUNT", os.environ["OMP_NUM_THREADS"])

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

logger = logging.getLogger("ia_trader.ml_retrain_worker")


def _configure_stderr_logging() -> None:
    """Direciona logs exclusivamente para stderr para manter stdout limpo para JSON."""
    root = logging.getLogger()
    if not root.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"))
        root.addHandler(handler)
        root.setLevel(logging.INFO)
    else:
        for h in root.handlers:
            if isinstance(h, logging.StreamHandler) and getattr(h, "stream", None) is sys.stdout:
                h.stream = sys.stderr


def _lower_process_priority() -> None:
    """Reduz prioridade de CPU do worker para não competir com o loop de trading."""
    try:
        os.nice(10)
    except (AttributeError, OSError) as exc:
        logger.debug("os.nice(10) indisponível neste ambiente: %s", exc)


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Isolated ML Champion-Challenger retraining worker")
    parser.add_argument("--mode", required=True, choices=["1h", "15m", "all"])
    parser.add_argument("--db-path", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--calibration", default="platt", choices=["platt", "isotonic", "none"])
    parser.add_argument("--models", default="lgbm,rf")
    return parser.parse_args(argv)


def _parse_models(raw: str) -> List[str]:
    models = [m.strip().lower() for m in str(raw or "").split(",") if m.strip()]
    if not models:
        raise ValueError("--models deve conter ao menos um tipo de modelo")
    return models


def run_worker(args: argparse.Namespace) -> Dict[str, Any]:
    """Executa os ciclos de retreinamento solicitados e retorna o payload JSON consolidado."""
    shutdown_event = threading.Event()

    def _handle_sigterm(signum: int, _frame: Any) -> None:
        shutdown_event.set()
        logger.warning("SIGTERM (%s) recebido; encerrando worker de retreinamento.", signum)
        raise SystemExit(128 + int(signum))

    prev_handler = None
    installed_sig = False
    if threading.current_thread() is threading.main_thread():
        prev_handler = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _handle_sigterm)
        installed_sig = True

    try:
        models = _parse_models(args.models)
        reports_1h: Dict[str, Any] = {}
        reports_15m: Dict[str, Any] = {}

        with contextlib.redirect_stdout(sys.stderr):
            from learning_tracker import ModelEvolutionManager

            mgr = ModelEvolutionManager(db_path=args.db_path, model_dir=args.model_dir)

            if args.mode in ("1h", "all"):
                for mt in models:
                    if shutdown_event.is_set():
                        raise SystemExit(143)
                    try:
                        reports_1h[mt] = mgr.run_retraining_cycle(
                            model_type=mt,
                            calibration_method=args.calibration,
                        )
                    except Exception as exc:  # noqa: BLE001 - falha por modelo não aborta os demais
                        logger.warning("Erro no retreinamento 1h (%s): %s", mt, exc)
                        reports_1h[mt] = {"status": "ERROR", "model_type": mt, "error": str(exc)}

            if args.mode in ("15m", "all"):
                for mt in models:
                    if shutdown_event.is_set():
                        raise SystemExit(143)
                    try:
                        reports_15m[mt] = mgr.run_15m_retraining_cycle(
                            model_type=mt,
                            calibration_method=args.calibration,
                        )
                    except Exception as exc:  # noqa: BLE001 - falha por modelo não aborta os demais
                        logger.warning("Erro no retreinamento 15m (%s): %s", mt, exc)
                        reports_15m[mt] = {"status": "ERROR", "model_type": mt, "error": str(exc)}

        promoted_1h = any(
            isinstance(rep, dict) and rep.get("status") == "PROMOTED"
            for rep in reports_1h.values()
        )
        promoted_15m = any(
            isinstance(rep, dict) and rep.get("status") == "PROMOTED"
            for rep in reports_15m.values()
        )
        return {
            "ok": True,
            "mode": args.mode,
            "reports_1h": reports_1h,
            "reports_15m": reports_15m,
            "promoted_1h": promoted_1h,
            "promoted_15m": promoted_15m,
        }
    finally:
        if installed_sig and prev_handler is not None:
            signal.signal(signal.SIGTERM, prev_handler)


def main(argv: Optional[List[str]] = None) -> int:
    _configure_stderr_logging()
    _lower_process_priority()
    args = _parse_args(argv)
    payload = run_worker(args)
    sys.stdout.write(json.dumps(payload, default=str) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
