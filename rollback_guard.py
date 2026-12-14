"""
rollback_guard.py - Monitor de Estabilidade, Circuit Breakers e Rollback Automático.
Fase 7 do Projeto IA Trader.

Responsabilidades Principais:
1. Circuit Breakers Financeiros:
   - Trava por Drawdown Diário Máximo (padrão: 5.0%).
   - Trava por Drawdown Total Máximo (padrão: 10.0%).
   - Trava de Cooldown por Sequência de Perdas Consecutivas (padrão: 4 stops seguidos -> 2h de pausa).
2. Detecção de Degradação de Desempenho e Reversão Automática (Auto-Rollback):
   - Se o Win Rate dos últimos N trades cair criticamente (< 30%) ou o Profit Factor cair < 0.60,
     ativa automaticamente a configuração defensiva (pesos ultraconservadores no Comitê e threshold mais rígido).
3. Persistência de Estado e Auditoria:
   - Tabela SQLite `circuit_breaker_events` com histórico de disparos, motivos e resets.
4. Interface Unificada de Consulta:
   - `can_open_new_position(symbol, strategy)`: Retorna (True, "") ou (False, motivo).
"""

from __future__ import annotations

import glob
import hashlib
import logging
import os
import shutil
import sqlite3
from db_conn import connect as _db_connect
import sys
import tempfile
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("ia_trader.rollback_guard")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] [rollback_guard] %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


@dataclass
class RiskPolicy:
    """Política operacional emitida pelo Guardião de Risco."""
    min_confidence: float = 0.60
    max_leverage: float = 5.0
    lot_multiplier: float = 1.0
    allowed_strategies: List[str] = field(default_factory=lambda: ["DIRECTIONAL", "SCALP", "GOLDEN_POT", "CARRY", "SWING_4H"])
    require_tape_gate: bool = False
    is_rollback_active: bool = False
    policy_version: int = 1
    reason: str = "Política operacional normal (Fase 4/7)."

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DefensiveRiskPolicy(RiskPolicy):
    """Política defensiva calibrada para S2 (régua ajustada de 0.80 para 0.65)."""
    min_confidence: float = 0.65
    max_leverage: float = 2.0
    lot_multiplier: float = 0.50
    allowed_strategies: List[str] = field(default_factory=lambda: ["DIRECTIONAL", "SWING_4H"])
    require_tape_gate: bool = True
    is_rollback_active: bool = True
    policy_version: int = 2
    reason: str = "Modo defensivo calibrado (confiança mínima 0.65 para permitir trades na S2)."


@dataclass
class CircuitBreakerStatus:
    """Estado do Guardião de Circuit Breakers e Rollback."""
    state: str = "CLEAR"                   # "CLEAR", "COOLDOWN", "TRIPPED", "EMERGENCY_HALT"
    is_trading_allowed: bool = True
    reason: str = "Sistema operacional dentro dos limites normais de risco."
    current_drawdown_pct: float = 0.0
    daily_drawdown_pct: float = 0.0
    consecutive_losses: int = 0
    cooldown_until: int = 0               # Timestamp ms
    is_rollback_active: bool = False
    tripped_timestamp: int = 0
    actions_taken: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RollbackGuard:
    """
    Guardião de sobrevivência financeira, mitigação de ruína e controle de falhas.
    Monitora métricas em tempo real e bloqueia novas operações se anomalias forem detectadas.
    """

    def __init__(
        self,
        db_path: str = "datasets/market_cache.db",
        max_daily_drawdown_pct: float = 5.0,
        max_total_drawdown_pct: float = 10.0,
        max_consecutive_losses: int = 4,
        cooldown_seconds: int = 7200,      # 2 horas de pausa
        min_win_rate_threshold: float = 30.0,
        min_trades_for_degradation: int = 12,
        rolling_window_min_trades: int = 10,
        auto_rollback_enabled: bool = True,
        model_dir: Optional[str] = None,
        model_rollback_enabled: Optional[bool] = None,
        on_model_rollback: Optional[Callable[[List[str]], None]] = None,
    ):
        self.db_path = db_path
        self.max_daily_drawdown_pct = float(max_daily_drawdown_pct)
        self.max_total_drawdown_pct = float(max_total_drawdown_pct)
        self.max_consecutive_losses = int(max_consecutive_losses)
        self.cooldown_seconds = int(cooldown_seconds)
        self.min_win_rate_threshold = float(min_win_rate_threshold)
        self.min_trades_for_degradation = int(min_trades_for_degradation)
        self.rolling_window_min_trades = int(rolling_window_min_trades)
        self.auto_rollback_enabled = auto_rollback_enabled
        self.model_dir: Optional[str] = str(model_dir) if model_dir else None
        self.model_rollback_enabled: bool = (
            bool(self.model_dir) if model_rollback_enabled is None else bool(model_rollback_enabled)
        )
        self.on_model_rollback: Optional[Callable[[List[str]], None]] = on_model_rollback

        self.day_start_equity: Optional[float] = None
        self.high_water_equity_day: Optional[float] = None
        self.current_day_str: Optional[str] = None
        self.loss_streak_baseline: int = 0
        self._last_raw_losses: int = 0
        self.active_policy: RiskPolicy = RiskPolicy()

        self._ensure_tables()
        self._load_persisted_state()

    def configure_model_rollback(
        self,
        model_dir: str,
        *,
        enabled: bool = True,
        on_model_rollback: Optional[Callable[[List[str]], None]] = None,
    ) -> None:
        """Configure model artifact directory and optional post-rollback cache callback."""
        self.model_dir = str(model_dir) if model_dir else None
        self.model_rollback_enabled = bool(enabled) if self.model_dir else False
        self.on_model_rollback = on_model_rollback

    @staticmethod
    def _sha256_file(path: str) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _atomic_copy_file(src_path: str, dst_path: str, tmp_dir: str) -> None:
        fd, tmp_path = tempfile.mkstemp(dir=tmp_dir, prefix=".tmp_rb_", suffix=".joblib")
        try:
            with os.fdopen(fd, "wb") as dst_fh, open(src_path, "rb") as src_fh:
                shutil.copyfileobj(src_fh, dst_fh, length=65536)
                dst_fh.flush()
                os.fsync(dst_fh.fileno())
            os.replace(tmp_path, dst_path)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError as rm_exc:
                    logger.debug("Aviso ao remover temporário %s: %s", tmp_path, rm_exc)
            raise

    @staticmethod
    def _quarantine_live_file(live_path: str, model_dir: str, prefix: str) -> str:
        q_dir = os.path.join(model_dir, "archive", "quarantine")
        os.makedirs(q_dir, exist_ok=True)
        ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        q_path = os.path.join(q_dir, f"{prefix}_degraded_{ts_tag}.joblib")
        if os.path.exists(q_path):
            q_path = os.path.join(q_dir, f"{prefix}_degraded_{ts_tag}_{time.time_ns() % 1_000_000:06d}.joblib")
        shutil.copy2(live_path, q_path)
        return q_path

    @staticmethod
    def _validate_archive_candidate(
        cand_path: str,
        *,
        prefix: str,
        live_sha: Optional[str],
        live_valid: bool,
        live_clean: bool,
        live_model_type: Optional[str],
        require_schema_match: bool,
        expected_calibration_schema: Optional[str],
        dead_features: Any,
        anti_collapse_fn: Callable[[Optional[Dict[str, Any]]], Tuple[bool, str]],
    ) -> Tuple[bool, str, str]:
        import joblib

        cand_sha = RollbackGuard._sha256_file(cand_path)
        if live_sha is not None and cand_sha == live_sha:
            return False, "identical_sha256", cand_sha

        try:
            cand_payload = joblib.load(cand_path)
        except Exception as exc:
            return False, f"joblib_load_failed:{exc}", cand_sha

        if not isinstance(cand_payload, dict):
            return False, "payload_not_dict", cand_sha

        cand_model = cand_payload.get("model")
        if cand_model is None or not hasattr(cand_model, "predict_proba"):
            return False, "missing_predict_proba", cand_sha

        raw_feats = cand_payload.get("feature_names")
        if raw_feats is None:
            raw_feats = cand_payload.get("features")
        if (
            not isinstance(raw_feats, (list, tuple))
            or len(raw_feats) == 0
            or not all(isinstance(x, str) and bool(x.strip()) for x in raw_feats)
        ):
            return False, "invalid_feature_names", cand_sha
        cand_features = [str(x) for x in raw_feats]

        expected_type = "lgbm" if "lgbm" in prefix.lower() else ("rf" if "rf" in prefix.lower() else None)
        cand_type = cand_payload.get("model_type")
        if cand_type is not None:
            cand_type_norm = str(cand_type).lower()
            if expected_type and cand_type_norm != expected_type:
                return False, f"model_type_mismatch:{cand_type_norm}!={expected_type}", cand_sha
            if live_valid and live_model_type and cand_type_norm != live_model_type:
                return False, f"live_model_type_mismatch:{cand_type_norm}!={live_model_type}", cand_sha

        if require_schema_match:
            if live_valid and live_clean and not dead_features.isdisjoint(cand_features):
                return False, "dead_ml_features_present", cand_sha
            if expected_calibration_schema is not None and cand_payload.get("calibration_schema") != expected_calibration_schema:
                return False, f"calibration_schema_mismatch:{cand_payload.get('calibration_schema')!r}", cand_sha
            cand_metrics = cand_payload.get("metrics")
            if isinstance(cand_metrics, dict) and isinstance(cand_metrics.get("predicted_class_shares"), dict):
                ok_ac, why_ac = anti_collapse_fn(cand_metrics)
                if not ok_ac:
                    return False, f"anti_collapse_failed:{why_ac}", cand_sha

        return True, "ok", cand_sha

    def rollback_model_artifacts(
        self,
        model_dir: Optional[str] = None,
        *,
        model_prefixes: Tuple[str, ...] = ("lgbm_model_v1", "rf_model_v1", "lgbm_15m_v1", "rf_15m_v1"),
        require_schema_match: bool = True,
        expected_calibration_schema: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Restore valid prior .joblib model artifacts from archive/ and quarantine degraded live files."""
        import joblib
        from model_trainer import DEAD_ML_FEATURES, check_multiclass_anti_collapse_gate

        result: Dict[str, Any] = {
            "rolled_back": [],
            "skipped": {},
            "quarantined": {},
            "restored_from": {},
            "sha256_before": {},
            "sha256_after": {},
        }
        eff_dir = str(model_dir) if model_dir else self.model_dir
        if not eff_dir or not os.path.isdir(eff_dir):
            for prefix in model_prefixes:
                result["skipped"][prefix] = "model_dir_missing"
            return result

        arch_dir = os.path.join(eff_dir, "archive")
        if not os.path.isdir(arch_dir):
            for prefix in model_prefixes:
                result["skipped"][prefix] = "archive_dir_missing"
            return result

        for prefix in model_prefixes:
            live_path = os.path.join(eff_dir, f"{prefix}.joblib")
            live_sha: Optional[str] = None
            live_valid = False
            live_clean = False
            live_model_type: Optional[str] = None
            if os.path.exists(live_path):
                live_sha = self._sha256_file(live_path)
                result["sha256_before"][prefix] = live_sha
                try:
                    live_payload = joblib.load(live_path)
                    if isinstance(live_payload, dict) and hasattr(live_payload.get("model"), "predict_proba"):
                        live_valid = True
                        live_feats = live_payload.get("feature_names") or live_payload.get("features") or []
                        if isinstance(live_feats, (list, tuple)) and len(live_feats) > 0:
                            live_clean = DEAD_ML_FEATURES.isdisjoint(str(x) for x in live_feats)
                        raw_lt = live_payload.get("model_type")
                        live_model_type = str(raw_lt).lower() if raw_lt is not None else None
                except Exception as exc:
                    logger.warning(f"Falha ao carregar artefato live {live_path} durante rollback: {exc}")
                    live_valid = False

            candidates = glob.glob(os.path.join(arch_dir, f"{prefix}_*.joblib"))
            candidates.sort(key=lambda p: (os.stat(p).st_mtime_ns, os.path.basename(p)), reverse=True)
            if not candidates:
                result["skipped"][prefix] = "no_archive_candidates"
                continue

            last_reject = "no_valid_archive"
            restored = False
            for cand_path in candidates:
                ok, reason, cand_sha = self._validate_archive_candidate(
                    cand_path,
                    prefix=prefix,
                    live_sha=live_sha,
                    live_valid=live_valid,
                    live_clean=live_clean,
                    live_model_type=live_model_type,
                    require_schema_match=require_schema_match,
                    expected_calibration_schema=expected_calibration_schema,
                    dead_features=DEAD_ML_FEATURES,
                    anti_collapse_fn=check_multiclass_anti_collapse_gate,
                )
                if not ok:
                    last_reject = reason
                    continue

                if os.path.exists(live_path):
                    result["quarantined"][prefix] = self._quarantine_live_file(live_path, eff_dir, prefix)
                self._atomic_copy_file(cand_path, live_path, eff_dir)
                result["rolled_back"].append(prefix)
                result["restored_from"][prefix] = cand_path
                result["sha256_after"][prefix] = cand_sha
                restored = True
                break

            if not restored:
                result["skipped"][prefix] = last_reject

        rolled_back: List[str] = result["rolled_back"]
        if rolled_back:
            if any(p.endswith("_model_v1") for p in rolled_back):
                try:
                    from agents.technical_agent import TechnicalAgent
                    TechnicalAgent.invalidate_default_model_cache()
                except Exception as exc:
                    logger.debug(f"Aviso ao invalidar cache TechnicalAgent após rollback: {exc}")
            if self.on_model_rollback is not None:
                try:
                    self.on_model_rollback(list(rolled_back))
                except Exception as exc:
                    logger.warning(f"Aviso no callback on_model_rollback: {exc}")
            self._log_event(
                "MODEL_ARTIFACT_ROLLBACK",
                f"Artefatos ML revertidos para backup em archive/: {', '.join(rolled_back)}",
                self.status.current_drawdown_pct,
                self.status.consecutive_losses,
                actions=["MODEL_ARTIFACT_ROLLBACK", *rolled_back],
            )

        return result

    def _get_connection(self) -> sqlite3.Connection:
        conn = _db_connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        return conn

    def _ensure_tables(self):
        """Cria tabelas de circuit breaker e estado de rollback."""
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS circuit_breaker_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp INTEGER NOT NULL,
                        event_type TEXT NOT NULL,
                        state TEXT NOT NULL,
                        reason TEXT NOT NULL,
                        drawdown_pct REAL NOT NULL,
                        consecutive_losses INTEGER NOT NULL,
                        cooldown_until INTEGER,
                        actions_json TEXT
                    )
                """)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS circuit_breaker_state (
                        id INTEGER PRIMARY KEY CHECK (id = 1),
                        state TEXT NOT NULL,
                        is_trading_allowed INTEGER NOT NULL,
                        reason TEXT NOT NULL,
                        cooldown_until INTEGER NOT NULL,
                        is_rollback_active INTEGER NOT NULL,
                        updated_at INTEGER NOT NULL,
                        loss_streak_baseline INTEGER NOT NULL DEFAULT 0
                    )
                """)
                existing_cols = {
                    row[1] for row in conn.execute("PRAGMA table_info(circuit_breaker_state)").fetchall()
                }
                if "loss_streak_baseline" not in existing_cols:
                    conn.execute(
                        "ALTER TABLE circuit_breaker_state ADD COLUMN loss_streak_baseline INTEGER NOT NULL DEFAULT 0"
                    )
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS circuit_breaker_daily (
                        day_str TEXT PRIMARY KEY,
                        day_start_equity REAL NOT NULL,
                        high_water_equity REAL NOT NULL,
                        daily_drawdown_pct REAL NOT NULL,
                        updated_at INTEGER NOT NULL
                    )
                """)
                conn.commit()
        except Exception as e:
            logger.warning(f"Aviso ao inicializar tabelas do RollbackGuard: {e}")

    def _seed_legacy_loss_streak_baseline(self, conn: sqlite3.Connection, row: sqlite3.Row) -> int:
        """Recupera baseline legado de streak em DBs pré-migração sem escrita durante __init__."""
        if self.loss_streak_baseline > 0:
            return self.loss_streak_baseline
        if not (str(row["state"]) == "COOLDOWN" or str(row["reason"]).startswith("Cooldown expirado")):
            return 0
        ev = conn.execute("""
            SELECT consecutive_losses FROM circuit_breaker_events
            WHERE id > COALESCE((SELECT MAX(id) FROM circuit_breaker_events WHERE event_type = 'MANUAL_RESET'), 0)
              AND event_type IN ('CONSECUTIVE_LOSS_COOLDOWN', 'COOLDOWN_EXPIRED')
            ORDER BY id DESC LIMIT 1
        """).fetchone()
        return max(0, int(ev["consecutive_losses"])) if ev else 0

    def _load_persisted_state(self):
        """Carrega o último estado persistido do circuit breaker para evitar amnésia após reinicialização."""
        self.status = CircuitBreakerStatus()
        try:
            with self._get_connection() as conn:
                row = conn.execute("SELECT * FROM circuit_breaker_state WHERE id = 1").fetchone()
                if row:
                    now_ms = int(time.time() * 1000)
                    cd_until = int(row["cooldown_until"])
                    self.status.is_rollback_active = bool(row["is_rollback_active"])

                    # Se estava em cooldown e o tempo já expirou, restaura para CLEAR
                    if row["state"] == "COOLDOWN" and now_ms >= cd_until:
                        self.status.state = "CLEAR"
                        self.status.is_trading_allowed = True
                        self.status.reason = (
                            "Cooldown expirado. Sistema reativado em modo defensivo (Auto-Rollback ativo)."
                            if self.status.is_rollback_active
                            else "Cooldown expirado. Sistema reativado normalmente."
                        )
                        self.status.cooldown_until = 0
                    else:
                        self.status.state = str(row["state"])
                        self.status.is_trading_allowed = bool(row["is_trading_allowed"])
                        self.status.reason = str(row["reason"])
                        self.status.cooldown_until = cd_until

                    if self.status.is_rollback_active:
                        self.active_policy = DefensiveRiskPolicy()
                        if "ROLLBACK_TO_DEFENSIVE_MODE" not in self.status.actions_taken:
                            self.status.actions_taken.append("ROLLBACK_TO_DEFENSIVE_MODE")
                    if "loss_streak_baseline" in row.keys() and row["loss_streak_baseline"] is not None:
                        self.loss_streak_baseline = max(0, int(row["loss_streak_baseline"]))
                    if self.loss_streak_baseline == 0:
                        self.loss_streak_baseline = self._seed_legacy_loss_streak_baseline(conn, row)

                # Carrega baseline diário de hoje (UTC) prioritariamente; fallback para o mais recente
                day_str = time.strftime("%Y-%m-%d", time.gmtime())
                drow = conn.execute(
                    "SELECT * FROM circuit_breaker_daily WHERE day_str = ?",
                    (day_str,),
                ).fetchone()
                if drow is None:
                    drow = conn.execute("SELECT * FROM circuit_breaker_daily ORDER BY updated_at DESC LIMIT 1").fetchone()
                if drow:
                    self.current_day_str = str(drow["day_str"])
                    self.day_start_equity = float(drow["day_start_equity"])
                    self.high_water_equity_day = float(drow["high_water_equity"])
                    self.status.daily_drawdown_pct = float(drow["daily_drawdown_pct"])
        except Exception as e:
            logger.warning(f"Aviso ao carregar estado do RollbackGuard: {e}")

    def _persist_state(self):
        """Salva o estado atual no SQLite."""
        now_ms = int(time.time() * 1000)
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO circuit_breaker_state (
                        id, state, is_trading_allowed, reason, cooldown_until, is_rollback_active, updated_at, loss_streak_baseline
                    ) VALUES (1, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    self.status.state,
                    1 if self.status.is_trading_allowed else 0,
                    self.status.reason,
                    self.status.cooldown_until,
                    1 if self.status.is_rollback_active else 0,
                    now_ms,
                    int(self.loss_streak_baseline),
                ))
                if self.current_day_str and self.day_start_equity:
                    conn.execute("""
                        INSERT OR REPLACE INTO circuit_breaker_daily (
                            day_str, day_start_equity, high_water_equity, daily_drawdown_pct, updated_at
                        ) VALUES (?, ?, ?, ?, ?)
                    """, (
                        self.current_day_str,
                        self.day_start_equity,
                        self.high_water_equity_day or self.day_start_equity,
                        self.status.daily_drawdown_pct,
                        now_ms
                    ))
                conn.commit()
        except Exception as e:
            logger.warning(f"Erro ao persistir estado do circuit breaker: {e}")

    def _log_event(self, event_type: str, reason: str, dd_pct: float, losses: int, cd_until: int = 0, actions: List[str] = None):
        """Registra auditoria formal na tabela de eventos."""
        now_ms = int(time.time() * 1000)
        import json
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    INSERT INTO circuit_breaker_events (
                        timestamp, event_type, state, reason, drawdown_pct, consecutive_losses, cooldown_until, actions_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    now_ms, event_type, self.status.state, reason, dd_pct, losses, cd_until, json.dumps(actions or [])
                ))
                conn.commit()
        except Exception as e:
            logger.warning(f"Erro ao registrar log de circuit breaker: {e}")

    def _evaluate_degradation(
        self,
        *,
        total_trades: int,
        win_rate: float,
        profit_factor: float,
        rolling_count: int,
        rolling_wr: float,
        rolling_pf: float,
        current_dd: float,
        active_losses: int,
    ) -> None:
        """Avalia degradação de janela móvel/acumulada e alterna política defensiva sem mascaramento por cooldown."""
        if rolling_count >= self.rolling_window_min_trades:
            eval_wr, eval_pf, win_label = rolling_wr, rolling_pf, f"janela móvel n={rolling_count}"
        elif total_trades >= self.min_trades_for_degradation:
            eval_wr, eval_pf, win_label = win_rate, profit_factor, f"acumulado n={total_trades}"
        else:
            eval_wr, eval_pf, win_label = None, None, ""

        if self.auto_rollback_enabled and eval_wr is not None:
            is_degraded = (eval_wr < self.min_win_rate_threshold) or (0.0 < eval_pf < 0.60) or (eval_pf == 0.0 and eval_wr == 0.0)
            if is_degraded:
                if not self.status.is_rollback_active:
                    reason = f"DEGRADAÇÃO DETECTADA: Win Rate={eval_wr:.1f}% e Profit Factor={eval_pf:.2f} abaixo do limiar de segurança em {win_label}. Ativando rollback para modo defensivo ultra-conservador."
                    self.status.is_rollback_active = True
                    self.active_policy = DefensiveRiskPolicy()
                    if "ROLLBACK_TO_DEFENSIVE_MODE" not in self.status.actions_taken:
                        self.status.actions_taken.append("ROLLBACK_TO_DEFENSIVE_MODE")
                    self._log_event("DEGRADATION_ROLLBACK_ACTIVATED", reason, current_dd, active_losses, actions=["ROLLBACK_TO_DEFENSIVE_MODE"])
                    self._persist_state()
                    logger.warning(f"🛡️ {reason}")
                    if self.model_rollback_enabled and self.model_dir:
                        try:
                            rb_res = self.rollback_model_artifacts()
                            action_tag = "MODEL_ARTIFACT_ROLLBACK" if rb_res.get("rolled_back") else "MODEL_ROLLBACK_SKIPPED"
                        except Exception as exc:
                            logger.warning(f"Aviso ao executar rollback de artefatos ML: {exc}")
                            action_tag = "MODEL_ROLLBACK_SKIPPED"
                        if action_tag not in self.status.actions_taken:
                            self.status.actions_taken.append(action_tag)
                        self._persist_state()
            elif self.status.is_rollback_active and rolling_count >= self.rolling_window_min_trades and rolling_wr >= 50.0 and rolling_pf >= 1.25:
                reason = f"RECUPERAÇÃO DA DEGRADAÇÃO CONFIRMADA: Win Rate da janela móvel={rolling_wr:.1f}% e Profit Factor={rolling_pf:.2f} restauraram patamares seguros. Retornando para política de risco normal."
                self.status.is_rollback_active = False
                self.active_policy = RiskPolicy()
                rollback_action_tags = {
                    "ROLLBACK_TO_DEFENSIVE_MODE",
                    "MODEL_ARTIFACT_ROLLBACK",
                    "MODEL_ROLLBACK_SKIPPED",
                }
                self.status.actions_taken = [a for a in self.status.actions_taken if a not in rollback_action_tags]
                self._log_event("DEGRADATION_ROLLBACK_RECOVERED", reason, current_dd, active_losses, actions=["ROLLBACK_RECOVERED"])
                self._persist_state()
                logger.info(f"🟢 {reason}")

    def evaluate_telemetry(self, metrics: Any) -> CircuitBreakerStatus:
        """
        Avalia o objeto PerformanceMetrics ou dict e atualiza o estado dos circuit breakers.
        """
        now_ms = int(time.time() * 1000)
        m = metrics if isinstance(metrics, dict) else metrics.to_dict()

        current_dd = float(m.get("current_drawdown_pct", 0.0))
        max_dd = float(m.get("max_drawdown_pct", 0.0))
        consec_losses = int(m.get("max_consecutive_losses", 0))
        cur_streak_type = str(m.get("current_streak_type", "NONE"))
        cur_streak_count = int(m.get("current_streak_count", 0))
        raw_losses = cur_streak_count if cur_streak_type == "LOSS" else 0
        self._last_raw_losses = raw_losses
        prev_baseline = self.loss_streak_baseline
        # Se um WIN interrompeu a sequência antiga, limpa o baseline de reset automaticamente
        if raw_losses < self.loss_streak_baseline:
            self.loss_streak_baseline = 0
        active_losses = max(0, raw_losses - self.loss_streak_baseline)
        
        total_trades = int(m.get("total_trades", 0))
        win_rate = float(m.get("win_rate", 0.0))
        profit_factor = float(m.get("profit_factor", 0.0))
        rolling_count = int(m.get("rolling_trades_count", 0))
        rolling_wr = float(m.get("rolling_win_rate", 0.0))
        rolling_pf = float(m.get("rolling_profit_factor", 0.0))

        # -------------------------------------------------------------
        # Cálculo de Drawdown Diário com baseline persistido
        # -------------------------------------------------------------
        current_equity = float(m.get("current_equity", m.get("equity", 0.0)))
        today_str = time.strftime("%Y-%m-%d", time.gmtime(now_ms / 1000.0))
        if self.current_day_str != today_str or self.day_start_equity is None or self.day_start_equity <= 0:
            self.current_day_str = today_str
            self.day_start_equity = current_equity if current_equity > 0 else 10000.0
            self.high_water_equity_day = self.day_start_equity

        if current_equity > (self.high_water_equity_day or 0.0):
            self.high_water_equity_day = current_equity

        daily_dd = 0.0
        if self.day_start_equity and self.day_start_equity > 0 and current_equity > 0:
            daily_dd = max(0.0, ((self.day_start_equity - current_equity) / self.day_start_equity) * 100.0)

        self.status.daily_drawdown_pct = daily_dd
        self.status.current_drawdown_pct = current_dd
        self.status.consecutive_losses = active_losses

        # Se estiver em parada de emergência manual, mantém travado
        if self.status.state == "EMERGENCY_HALT":
            return self.status

        # -------------------------------------------------------------
        # 0. Detecção de Degradação & Rollback Automático (antes de retornos antecipados)
        # -------------------------------------------------------------
        self._evaluate_degradation(
            total_trades=total_trades,
            win_rate=win_rate,
            profit_factor=profit_factor,
            rolling_count=rolling_count,
            rolling_wr=rolling_wr,
            rolling_pf=rolling_pf,
            current_dd=current_dd,
            active_losses=active_losses,
        )

        # -------------------------------------------------------------
        # 1. Checagem de Cooldown Ativo
        # -------------------------------------------------------------
        if self.status.state == "COOLDOWN":
            if now_ms < self.status.cooldown_until:
                remaining_s = (self.status.cooldown_until - now_ms) / 1000.0
                self.status.reason = f"Em período de Cooldown de proteção contra perdas consecutivas ({remaining_s/60.0:.1f} minutos restantes)."
                self.status.is_trading_allowed = False
                if raw_losses > self.loss_streak_baseline:
                    self.loss_streak_baseline = raw_losses
                if self.loss_streak_baseline != prev_baseline:
                    self._persist_state()
                return self.status
            else:
                # Cooldown expirou com sucesso!
                logger.info("🟢 Período de Cooldown encerrado com sucesso. Sistema retornando ao estado CLEAR.")
                self.status.state = "CLEAR"
                self.status.is_trading_allowed = True
                self.status.reason = "Cooldown expirado. Sistema pronto para operar."
                self.status.cooldown_until = 0
                if raw_losses > self.loss_streak_baseline:
                    self.loss_streak_baseline = raw_losses
                active_losses = max(0, raw_losses - self.loss_streak_baseline)
                self.status.consecutive_losses = active_losses
                self._log_event("COOLDOWN_EXPIRED", self.status.reason, current_dd, raw_losses)
                self._persist_state()

        # -------------------------------------------------------------
        # 2a. Circuit Breaker de Drawdown Diário (ex: >= 5.0%)
        # -------------------------------------------------------------
        if daily_dd >= self.max_daily_drawdown_pct:
            reason = (
                f"CIRCUIT BREAKER DIÁRIO DISPARADO: Drawdown do dia ({daily_dd:.2f}%) "
                f"atingiu o limite crítico ({self.max_daily_drawdown_pct:.1f}%). "
                f"Baseline: ${self.day_start_equity:,.2f}, Atual: ${current_equity:,.2f}."
            )
            self.status.state = "TRIPPED"
            self.status.is_trading_allowed = False
            self.status.reason = reason
            self.status.tripped_timestamp = now_ms
            actions = ["HALT_NEW_POSITIONS", "FLATTEN_RISK", "NOTIFY_OPERATOR"]
            if self.status.is_rollback_active:
                actions.append("ROLLBACK_TO_DEFENSIVE_MODE")
            self.status.actions_taken = actions
            self._log_event("DAILY_DRAWDOWN_BREAKER", reason, daily_dd, active_losses, actions=self.status.actions_taken)
            self._persist_state()
            logger.error(f"🚨 {reason}")
            return self.status

        # -------------------------------------------------------------
        # 2b. Circuit Breaker de Drawdown Total (> 10.0%)
        # -------------------------------------------------------------
        if current_dd >= self.max_total_drawdown_pct:
            reason = f"CIRCUIT BREAKER DISPARADO: Drawdown total ({current_dd:.2f}%) atingiu o limite crítico ({self.max_total_drawdown_pct:.1f}%). Novas operações bloqueadas compulsoriamente."
            self.status.state = "TRIPPED"
            self.status.is_trading_allowed = False
            self.status.reason = reason
            self.status.tripped_timestamp = now_ms
            actions = ["HALT_NEW_POSITIONS", "NOTIFY_OPERATOR", "PRESERVE_CAPITAL"]
            if self.status.is_rollback_active:
                actions.append("ROLLBACK_TO_DEFENSIVE_MODE")
            self.status.actions_taken = actions
            self._log_event("TOTAL_DRAWDOWN_BREAKER", reason, current_dd, active_losses, actions=self.status.actions_taken)
            self._persist_state()
            logger.error(f"🚨 {reason}")
            return self.status

        # -------------------------------------------------------------
        # 3. Circuit Breaker de Perdas Consecutivas (>= 4 stops)
        # -------------------------------------------------------------
        if active_losses >= self.max_consecutive_losses:
            cooldown_until = now_ms + (self.cooldown_seconds * 1000)
            reason = f"COOLDOWN ACIONADO: {active_losses} perdas consecutivas detectadas. Bloqueio temporário de {self.cooldown_seconds/60:.0f}min para evitar overfitting a regime desfavorável."
            self.status.state = "COOLDOWN"
            self.status.is_trading_allowed = False
            self.status.reason = reason
            self.status.cooldown_until = cooldown_until
            actions = ["PAUSE_TRADING_2H", "PREVENT_REVENGE_TRADING"]
            if self.status.is_rollback_active:
                actions.append("ROLLBACK_TO_DEFENSIVE_MODE")
            self.status.actions_taken = actions
            self._log_event("CONSECUTIVE_LOSS_COOLDOWN", reason, current_dd, active_losses, cd_until=cooldown_until, actions=self.status.actions_taken)
            self.loss_streak_baseline = max(self.loss_streak_baseline, raw_losses)
            self._persist_state()
            logger.warning(f"⚠️ {reason}")
            return self.status

        # Se passou por todas as barreiras sem disparar travas
        if self.status.state != "TRIPPED" and self.status.state != "COOLDOWN":
            self.status.state = "CLEAR"
            self.status.is_trading_allowed = True
            self.status.reason = (
                "Auto-Rollback defensivo ativo (modo conservador)."
                if self.status.is_rollback_active
                else "Condições operacionais normais. Sem travas ativas."
            )
            self._persist_state()

        return self.status

    def set_day_baseline(self, equity: float, day_str: Optional[str] = None):
        """Define explicitamente o baseline diário de equity (útil para auditoria, resets e testes)."""
        self.day_start_equity = float(equity)
        self.high_water_equity_day = float(equity)
        self.current_day_str = day_str or time.strftime("%Y-%m-%d", time.gmtime())
        self._persist_state()

    def get_risk_policy(self) -> RiskPolicy:
        """Retorna o objeto versionado de política de risco ativa."""
        return self.active_policy if self.status.is_rollback_active else RiskPolicy()

    def can_open_new_position(self, symbol: str = "BTCUSDT", strategy: str = "SCALP") -> Tuple[bool, str]:
        """
        Consulta instantânea para o motor de execução antes de enviar ordens.
        Retorna (True, "") ou (False, justificativa_do_bloqueio).
        """
        # Checa se o cooldown expirou dinamicamente
        now_ms = int(time.time() * 1000)
        if self.status.state == "COOLDOWN":
            if now_ms >= self.status.cooldown_until:
                self.status.cooldown_until = 0
                self.status.state = "CLEAR"
                self.status.is_trading_allowed = True
                self.status.reason = "Cooldown expirado. Sistema liberado."
                self.loss_streak_baseline = max(
                    self.loss_streak_baseline,
                    self._last_raw_losses,
                    self.status.consecutive_losses,
                )
                self._log_event(
                    "COOLDOWN_EXPIRED",
                    self.status.reason,
                    self.status.current_drawdown_pct,
                    self.status.consecutive_losses,
                )
                logger.info("✅ Cooldown de perdas consecutivas expirado; sistema liberado (CLEAR).")
                self._persist_state()
            else:
                remaining_m = (self.status.cooldown_until - now_ms) / 60000.0
                return False, f"Trading bloqueado por Cooldown de perdas consecutivas ({remaining_m:.1f} min restantes)."

        if not self.status.is_trading_allowed or self.status.state in ("TRIPPED", "EMERGENCY_HALT"):
            return False, f"Trading bloqueado pelo Circuit Breaker: {self.status.reason}"

        # Se Auto-Rollback estiver ativo, verifica restrição de estratégias autorizadas
        if self.status.is_rollback_active:
            if strategy not in self.active_policy.allowed_strategies:
                return False, f"Estratégia {strategy} bloqueada pelo Auto-Rollback Defensivo (permitidas: {self.active_policy.allowed_strategies})."

        return True, "Trading autorizado pelo Guardião de Risco."

    def trigger_emergency_stop(self, reason: str = "Parada manual de emergência disparada pelo operador."):
        """Trava total e imediata de segurança."""
        now_ms = int(time.time() * 1000)
        self.status.state = "EMERGENCY_HALT"
        self.status.is_trading_allowed = False
        self.status.reason = reason
        self.status.tripped_timestamp = now_ms
        self.status.actions_taken = ["EMERGENCY_HALT_ALL"]
        self._log_event("EMERGENCY_STOP", reason, self.status.current_drawdown_pct, self.status.consecutive_losses)
        self._persist_state()
        logger.error(f"🛑 EMERGENCY STOP ACIONADO: {reason}")

    def reset_circuit_breaker(
        self,
        operator_note: str = "Reset manual autorizado",
        current_loss_streak: Optional[int] = None,
        current_equity: Optional[float] = None,
    ):
        """Restaura os circuit breakers manualmente e zera contagens ativas (streak e DD diário)."""
        if current_loss_streak is not None:
            self.loss_streak_baseline = max(0, int(current_loss_streak))
        else:
            self.loss_streak_baseline = max(self.loss_streak_baseline, self._last_raw_losses)
        self.status = CircuitBreakerStatus(
            state="CLEAR",
            is_trading_allowed=True,
            reason=f"Circuit Breaker resetado manualmente. Nota: {operator_note}",
            consecutive_losses=0,
            daily_drawdown_pct=0.0,
            is_rollback_active=False,
            actions_taken=["MANUAL_RESET"]
        )
        if current_equity is not None and float(current_equity) > 0.0:
            self.day_start_equity = float(current_equity)
            self.high_water_equity_day = float(current_equity)
            self.current_day_str = time.strftime("%Y-%m-%d", time.gmtime())
        else:
            self.day_start_equity = None
        self.active_policy = RiskPolicy()
        self._log_event("MANUAL_RESET", operator_note, 0.0, 0)
        self._persist_state()
        logger.info(
            f"🔄 Circuit Breaker resetado com sucesso: {operator_note} "
            f"(loss_streak_baseline={self.loss_streak_baseline}, day_start_equity={self.day_start_equity})"
        )
