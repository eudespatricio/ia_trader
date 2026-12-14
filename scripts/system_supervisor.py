#!/usr/bin/env python3
"""
scripts/system_supervisor.py
Gestor e Supervisor de Processos e Dependências do IA Trader.
Monitora continuamente os serviços críticos:
 1. Servidor Web Flask (porta 5000)
 2. Daemon de Simulação / Paper Trading (run_paper_simulation.py)
 3. Cloudflare Tunnel (cloudflared)
 4. Integridade do Banco SQLite (datasets/market_cache.db)

Realiza Auto-Healing imediato em caso de travamento, timeout HTTP ou queda de processo.
Gera telemetria em datasets/supervisor_state.json para a interface web.
"""

import os
import sys
import time
import json
import signal
import socket
import logging
from logging.handlers import RotatingFileHandler
import shutil
import sqlite3
import os as _os_dbc, sys as _sys_dbc
_sys_dbc.path.insert(0, _os_dbc.path.dirname(_os_dbc.path.dirname(_os_dbc.path.abspath(__file__))))
from db_conn import connect as _db_connect
import subprocess
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, Set

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYTHON_BIN = os.path.join(BASE_DIR, ".venv", "bin", "python")
if not os.path.exists(PYTHON_BIN):
    PYTHON_BIN = sys.executable

CLOUDFLARED_BIN = os.path.join(BASE_DIR, "bin", "cloudflared")
TUNNEL_TARGET_URL = "http://127.0.0.1:5000"
DB_PATH = os.path.join(BASE_DIR, "datasets", "market_cache.db")
MICRO_DB_PATH = os.path.join(BASE_DIR, "datasets", "microstructure.db")
DEFAULT_SERVICE_ENV = {
    "MALLOC_ARENA_MAX": "2",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}
STATE_FILE = os.path.join(BASE_DIR, "datasets", "supervisor_state.json")
LOG_FILE = os.path.join(BASE_DIR, "datasets", "supervisor.log")
FLASK_LOG_FILE = os.path.join(BASE_DIR, "logs", "flask.log")
PAPER_LOG_FILE = os.path.join(BASE_DIR, "logs", "paper_daemon.log")
SOCKET_TIMEOUT = 5.0
HEAL_FAILURE_THRESHOLD = 3

os.makedirs(os.path.join(BASE_DIR, "datasets"), exist_ok=True)

# Configuração de Logger (evita poluir datasets/supervisor.log ao importar sob pytest)
logger = logging.getLogger("system_supervisor")
logger.setLevel(logging.INFO)
_LOG_FMT = logging.Formatter("[%(asctime)s] [%(levelname)s] [supervisor] %(message)s")
file_handler: Optional[logging.FileHandler] = None
if "pytest" not in sys.modules and "PYTEST_CURRENT_TEST" not in os.environ:
    file_handler = RotatingFileHandler(
        LOG_FILE, maxBytes=20 * 1024 * 1024, backupCount=2, encoding="utf-8"
    )
    file_handler.setFormatter(_LOG_FMT)
    logger.addHandler(file_handler)
stream_handler = logging.StreamHandler(sys.stdout)
stream_handler.setFormatter(_LOG_FMT)
logger.addHandler(stream_handler)


def _pid_has_non_append_fd(pid: Optional[int], target_path: str) -> bool:
    """Detecta via /proc se `pid` mantém `target_path` aberto sem O_APPEND (evita buraco NUL em copytruncate)."""
    if not pid or pid <= 0 or not hasattr(os, "O_APPEND"):
        return False
    fd_dir = f"/proc/{int(pid)}/fd"
    fdinfo_dir = f"/proc/{int(pid)}/fdinfo"
    if not os.path.isdir(fd_dir) or not os.path.isdir(fdinfo_dir):
        return False
    abs_target = os.path.realpath(target_path)
    try:
        entries = os.listdir(fd_dir)
    except OSError:
        return False
    for fd_name in entries:
        try:
            resolved = os.path.realpath(os.path.join(fd_dir, fd_name))
            if resolved != abs_target:
                continue
            with open(os.path.join(fdinfo_dir, fd_name), "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("flags:"):
                        flags_val = int(line.split()[1], 8)
                        if not (flags_val & os.O_APPEND):
                            return True
        except (OSError, ValueError, IndexError):
            continue
    return False


def _normalized_tunnel_targets(target_url: str) -> Set[str]:
    """Normaliza a URL alvo do túnel incluindo equivalente loopback 127.0.0.1/localhost."""
    base = (target_url or "").strip().rstrip("/")
    if not base:
        return set()
    targets: Set[str] = {base}
    if "://127.0.0.1" in base:
        targets.add(base.replace("://127.0.0.1", "://localhost", 1))
    elif "://localhost" in base:
        targets.add(base.replace("://localhost", "://127.0.0.1", 1))
    return targets


def find_tunnel_pids(target_url: str = TUNNEL_TARGET_URL) -> List[int]:
    """Retorna PIDs ordenados de `cloudflared tunnel` para a URL alvo exata via /proc."""
    accepted_targets = _normalized_tunnel_targets(target_url)
    if not accepted_targets:
        return []
    self_pid = os.getpid()
    matched: List[int] = []
    try:
        entries = os.listdir("/proc")
    except OSError:
        return []
    for entry in entries:
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid <= 0 or pid == self_pid:
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as fh:
                raw = fh.read()
        except OSError:
            continue
        if not raw:
            continue
        raw_bytes = raw.encode("utf-8", errors="ignore") if isinstance(raw, str) else raw
        argv = [part.decode("utf-8", errors="ignore") for part in raw_bytes.split(b"\x00") if part]
        if not argv or os.path.basename(argv[0]) != "cloudflared":
            continue
        if "tunnel" not in argv[1:]:
            continue
        url_matched = False
        for arg in argv[1:]:
            cand = arg.split("=", 1)[1].rstrip("/") if arg.startswith("--url=") else arg.rstrip("/")
            if cand in accepted_targets:
                url_matched = True
                break
        if url_matched:
            matched.append(pid)
    return sorted(matched)


class ServiceManager:
    """Gerencia o ciclo de vida e monitoramento de um serviço individual."""

    def __init__(self, name: str, cmd: list, env_vars: Optional[dict] = None, check_type: str = "process", port: Optional[int] = None, log_file: Optional[str] = None):
        self.log_file = log_file
        self.name = name
        self.cmd = cmd
        self.env_vars = env_vars or {}
        self.check_type = check_type  # 'process', 'http_port', 'sqlite'
        self.port = port
        self.process: Optional[subprocess.Popen] = None
        self.pid: Optional[int] = None
        self.start_time: Optional[float] = None
        self.restart_count: int = 0
        self.last_restart_time: Optional[float] = None
        self.last_error: Optional[str] = None
        self.consecutive_failures: int = 0

    def start(self):
        """Inicia o processo associado ao serviço."""
        if self.is_running():
            logger.info(f"[{self.name}] Já está em execução (PID={self.pid}).")
            return

        env = os.environ.copy()
        for k, v in self.env_vars.items():
            env.setdefault(k, str(v))
        env["PYTHONPATH"] = BASE_DIR

        log_fh = None
        try:
            out_target = subprocess.DEVNULL
            if self.log_file:
                os.makedirs(os.path.dirname(self.log_file), exist_ok=True)
                if os.path.exists(self.log_file) and os.path.getsize(self.log_file) > 50 * 1024 * 1024:
                    os.replace(self.log_file, f"{self.log_file}.1")
                log_fh = open(self.log_file, "ab")
                out_target = log_fh
            self.process = subprocess.Popen(
                self.cmd,
                cwd=BASE_DIR,
                env=env,
                stdout=out_target,
                stderr=subprocess.STDOUT if log_fh else subprocess.DEVNULL,
                preexec_fn=os.setsid if hasattr(os, "setsid") else None
            )
            self.pid = self.process.pid
            self.start_time = time.time()
            self.consecutive_failures = 0
            logger.info(f"🟢 [{self.name}] Iniciado com sucesso (PID={self.pid}).")
        except Exception as e:
            self.last_error = str(e)
            logger.error(f"❌ [{self.name}] Erro fatal ao iniciar: {e}")
        finally:
            if log_fh:
                log_fh.close()

    def stop(self, timeout: float = 3.0):
        """Finaliza o processo de forma graciosa."""
        if not self.process:
            return

        try:
            if hasattr(os, "killpg") and hasattr(os, "getpgid"):
                os.killpg(os.getpgid(self.process.pid), signal.SIGTERM)
            else:
                self.process.terminate()
            
            try:
                self.process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                if hasattr(os, "killpg") and hasattr(os, "getpgid"):
                    os.killpg(os.getpgid(self.process.pid), signal.SIGKILL)
                else:
                    self.process.kill()
        except Exception as e:
            logger.debug(f"[{self.name}] Aviso ao finalizar: {e}")
        finally:
            self.process = None
            self.pid = None
            logger.info(f"🛑 [{self.name}] Processo encerrado.")

    def is_running(self) -> bool:
        """Verifica se o processo continua vivo no sistema operacional."""
        if self.process is not None:
            ret = self.process.poll()
            if ret is not None:
                self.process = None
                self.pid = None
                return False
            return True
        elif self.pid is not None:
            try:
                os.kill(self.pid, 0)
                return True
            except OSError:
                self.pid = None
                return False
        return False

    def check_health(self) -> bool:
        """Verifica a saúde funcional do serviço."""
        if not self.is_running():
            logger.warning(f"⚠️ [{self.name}] Processo não está em execução (PID={self.pid}).")
            return False

        if self.check_type == "http_port" and self.port:
            # Testa abertura e resposta rápida de socket na porta
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=SOCKET_TIMEOUT) as sock:
                    return True
            except (socket.timeout, ConnectionRefusedError, OSError) as e:
                logger.warning(f"⚠️ [{self.name}] Falha no socket porta {self.port} "
                               f"(PID={self.pid}): {type(e).__name__}: {e}")
                return False

        return True

    def find_port_pid(self) -> Optional[int]:
        """Retorna o PID que escuta na porta do serviço (lsof/ss/psutil), ou None."""
        if not self.port:
            return None
        try:
            out = subprocess.check_output(["lsof", "-t", f"-iTCP:{self.port}", "-sTCP:LISTEN"],
                                          text=True, stderr=subprocess.DEVNULL, timeout=5)
            pids = [int(p) for p in out.split() if p.isdigit()]
            if pids:
                return pids[0]
        except Exception:
            pass
        try:
            import re
            out = subprocess.check_output(["ss", "-ltnpH", f"sport = :{self.port}"],
                                          text=True, stderr=subprocess.DEVNULL, timeout=5)
            m = re.search(r"pid=(\d+)", out)
            if m:
                return int(m.group(1))
        except Exception:
            pass
        try:
            import psutil  # opcional
            for c in psutil.net_connections(kind="tcp"):
                if c.status == "LISTEN" and c.laddr and c.laddr.port == self.port and c.pid:
                    return c.pid
        except Exception:
            pass
        return None

    def auto_heal(self):
        """Reinicia o serviço caso esteja inoperante ou travado.

        Se a porta já é atendida por outro PID vivo, re-adota esse PID em vez de reiniciar.
        """
        if self.check_type == "http_port" and self.port:
            port_pid = self.find_port_pid()
            if port_pid and port_pid != self.pid:
                self.process = None
                self.pid = port_pid
                self.start_time = time.time()
                self.consecutive_failures = 0
                logger.info(f"🔗 [{self.name}] Porta {self.port} atendida por PID={port_pid}; "
                            f"re-adotado sem reiniciar.")
                return
        self.restart_count += 1
        self.last_restart_time = time.time()
        logger.warning(f"⚠️ [{self.name}] Auto-Healing acionado! Reiniciando serviço (Reinício #{self.restart_count})...")
        self.stop()
        time.sleep(1.0)
        self.start()

    def get_status_dict(self) -> Dict[str, Any]:
        """Retorna telemetria estruturada do serviço."""
        running = self.is_running()
        uptime = round(time.time() - self.start_time, 1) if (running and self.start_time) else 0.0
        return {
            "name": self.name,
            "status": "HEALTHY" if running else "STOPPED",
            "pid": self.pid,
            "uptime_seconds": uptime,
            "restart_count": self.restart_count,
            "last_restart": datetime.fromtimestamp(self.last_restart_time, tz=timezone.utc).isoformat() if self.last_restart_time else None,
            "last_error": self.last_error
        }


class SystemSupervisor:
    """Orquestrador supervisor contínuo com verificação periódica e auto-recuperação."""

    def __init__(self, check_interval: float = 8.0):
        self.check_interval = check_interval
        self.running = False
        self._last_wal_checkpoint: float = 0.0
        self._last_log_rotation: float = 0.0

        # 1. Serviço Flask
        self.flask_service = ServiceManager(
            name="flask_dashboard",
            cmd=[PYTHON_BIN, os.path.join(BASE_DIR, "flask_interface.py"), "5000"],
            env_vars=dict(DEFAULT_SERVICE_ENV),
            check_type="http_port",
            port=5000,
            log_file=FLASK_LOG_FILE
        )

        # 2. Serviço de Simulação Paper Trading
        self.paper_service = ServiceManager(
            name="paper_trading_daemon",
            cmd=[PYTHON_BIN, os.path.join(BASE_DIR, "scripts", "run_paper_simulation.py"), "0", "15"],
            env_vars=dict(DEFAULT_SERVICE_ENV),
            check_type="process",
            log_file=PAPER_LOG_FILE
        )

        # 3. Serviço Cloudflare Tunnel
        self.tunnel_service = ServiceManager(
            name="cloudflare_tunnel",
            cmd=[CLOUDFLARED_BIN, "tunnel", "--url", TUNNEL_TARGET_URL],
            check_type="process"
        )

        # 4. Coletor contínuo de microestrutura (dados públicos, sem chave de API)
        self.collector_service = ServiceManager(
            name="microstructure_collector",
            cmd=[PYTHON_BIN, os.path.join(BASE_DIR, "scripts", "microstructure_collector.py")],
            env_vars=dict(DEFAULT_SERVICE_ENV),
            check_type="process",
            log_file=os.path.join(BASE_DIR, "logs", "collector.log")
        )

        self.services = [self.flask_service, self.paper_service, self.tunnel_service, self.collector_service]

    def verify_database_integrity(self) -> Dict[str, Any]:
        """Verifica a integridade e modo de operação do SQLite."""
        res = {"status": "HEALTHY", "wal_mode": False, "size_bytes": 0, "error": None}
        try:
            if not os.path.exists(DB_PATH):
                res["status"] = "MISSING"
                return res

            res["size_bytes"] = os.path.getsize(DB_PATH)
            with _db_connect(f"file:{os.path.abspath(DB_PATH)}?mode=ro", uri=True, timeout=3.0) as con:
                mode = con.execute("PRAGMA journal_mode;").fetchone()[0]
                res["wal_mode"] = (mode.lower() == "wal")
                check = con.execute("PRAGMA quick_check;").fetchone()[0]
                if check.lower() != "ok":
                    res["status"] = "CORRUPTED"
                    res["error"] = check
        except Exception as e:
            res["status"] = "ERROR"
            res["error"] = str(e)
        return res

    def dump_state_file(self):
        """Grava o estado atual consolidado em datasets/supervisor_state.json para a interface web."""
        db_health = self.verify_database_integrity()
        services_status = [s.get_status_dict() for s in self.services]
        all_healthy = all(s["status"] == "HEALTHY" for s in services_status) and (db_health["status"] == "HEALTHY")

        payload = {
            "supervisor_online": True,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "overall_status": "HEALTHY" if all_healthy else "DEGRADED",
            "services_healthy_count": sum(1 for s in services_status if s["status"] == "HEALTHY"),
            "services_total_count": len(services_status),
            "services": services_status,
            "database": db_health,
            "check_interval_seconds": self.check_interval,
            "auto_recovery_enabled": True
        }

        try:
            tmp_path = STATE_FILE + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            os.replace(tmp_path, STATE_FILE)
        except Exception as e:
            logger.debug(f"Aviso ao persistir supervisor_state.json: {e}")

    def cleanup_duplicate_tunnels(
        self,
        keep_pid: Optional[int] = None,
        target_url: str = TUNNEL_TARGET_URL,
        grace_s: float = 2.0,
    ) -> List[int]:
        """Encerra túneis `cloudflared` duplicados para `target_url`, preservando um único PID."""
        pids = find_tunnel_pids(target_url=target_url)
        if len(pids) <= 1:
            return []
        if keep_pid is not None and keep_pid in pids:
            keeper = keep_pid
        elif self.tunnel_service.pid is not None and self.tunnel_service.pid in pids:
            keeper = self.tunnel_service.pid
        else:
            keeper = pids[0]

        duplicates = [pid for pid in pids if pid != keeper]
        sigkill_fallback = getattr(signal, "SIGKILL", signal.SIGTERM)
        terminated: List[int] = []
        pending_wait: List[int] = []

        for pid in duplicates:
            try:
                os.kill(pid, signal.SIGTERM)
                terminated.append(pid)
                pending_wait.append(pid)
            except ProcessLookupError:
                continue
            except OSError as exc:
                logger.warning(f"⚠️ [cloudflare_tunnel] Falha ao encerrar duplicado PID={pid}: {exc}")

        if pending_wait and grace_s > 0:
            deadline = time.monotonic() + float(grace_s)
            while pending_wait and time.monotonic() < deadline:
                still_alive: List[int] = []
                for pid in pending_wait:
                    try:
                        os.kill(pid, 0)
                        still_alive.append(pid)
                    except OSError:
                        continue
                if not still_alive:
                    pending_wait = []
                    break
                pending_wait = still_alive
                time.sleep(min(0.1, max(0.01, deadline - time.monotonic())))

        for pid in pending_wait:
            try:
                os.kill(pid, 0)
            except OSError:
                continue
            try:
                os.kill(pid, sigkill_fallback)
            except OSError as exc:
                logger.warning(f"⚠️ [cloudflare_tunnel] Falha ao enviar SIGKILL ao duplicado PID={pid}: {exc}")

        if terminated:
            logger.warning(
                f"🧹 [cloudflare_tunnel] Túneis duplicados encerrados={terminated}; PID preservado={keeper}."
            )
        return terminated

    def adopt_existing_processes(self):
        """Descobre processos já em execução no SO para não duplicar instâncias."""
        import subprocess
        try:
            # Procura Flask na porta 5000
            out = subprocess.check_output(["lsof", "-t", "-i:5000"], text=True, stderr=subprocess.DEVNULL)
            pids = [int(p) for p in out.strip().split() if p.isdigit()]
            if pids and not self.flask_service.is_running():
                # Adota o processo
                self.flask_service.pid = pids[0]
                self.flask_service.start_time = time.time()
                logger.info(f"🔗 [flask_dashboard] Adotou processo existente na porta 5000 (PID={pids[0]}).")
        except Exception:
            pass

        try:
            # Procura run_paper_simulation
            out = subprocess.check_output(["pgrep", "-f", "run_paper_simulation.py"], text=True, stderr=subprocess.DEVNULL)
            pids = [int(p) for p in out.strip().split() if p.isdigit()]
            if pids and not self.paper_service.is_running():
                self.paper_service.pid = pids[0]
                self.paper_service.start_time = time.time()
                logger.info(f"🔗 [paper_trading_daemon] Adotou processo existente (PID={pids[0]}).")
        except Exception:
            pass

        try:
            # Procura cloudflared apontando exclusivamente para TUNNEL_TARGET_URL
            pids = find_tunnel_pids(TUNNEL_TARGET_URL)
            if pids and not self.tunnel_service.is_running():
                self.tunnel_service.pid = pids[0]
                self.tunnel_service.start_time = time.time()
                logger.info(f"🔗 [cloudflare_tunnel] Adotou túnel existente (PID={pids[0]}).")
            self.cleanup_duplicate_tunnels(keep_pid=self.tunnel_service.pid)
        except Exception as exc:
            logger.debug(f"Aviso ao adotar cloudflared: {exc}")

        try:
            # Procura o coletor de microestrutura
            out = subprocess.check_output(["pgrep", "-f", "microstructure_collector.py"], text=True, stderr=subprocess.DEVNULL)
            pids = [int(p) for p in out.strip().split() if p.isdigit()]
            if pids and not self.collector_service.is_running():
                self.collector_service.pid = pids[0]
                self.collector_service.start_time = time.time()
                logger.info(f"🔗 [microstructure_collector] Adotou processo existente (PID={pids[0]}).")
        except Exception:
            pass

    def check_all_services(self):
        """Varredura de integridade e auto-recuperação de todos os serviços."""
        for svc in self.services:
            if not svc.check_health():
                svc.consecutive_failures += 1
                logger.warning(f"⚠️ [{svc.name}] Falha detectada (Contagem={svc.consecutive_failures}).")
                if svc.consecutive_failures >= HEAL_FAILURE_THRESHOLD:
                    svc.auto_heal()
            else:
                svc.consecutive_failures = 0

        if self.tunnel_service in self.services:
            self.cleanup_duplicate_tunnels(keep_pid=self.tunnel_service.pid)

        self.maybe_checkpoint_wal()
        self.maybe_rotate_logs()
        self.dump_state_file()

    def maybe_checkpoint_wal(
        self,
        interval_seconds: float = 300.0,
        threshold_bytes: int = 16 * 1024 * 1024,
        micro_threshold_bytes: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """Checkpoint WAL (TRUNCATE→PASSIVE, tolerante a busy) em market_cache.db e microstructure.db."""
        now = time.time()
        if now - getattr(self, "_last_wal_checkpoint", 0.0) < interval_seconds:
            return None
        self._last_wal_checkpoint = now
        try:
            if BASE_DIR not in sys.path:
                sys.path.insert(0, BASE_DIR)
            from data.db_maintenance import wal_checkpoint
            res = wal_checkpoint(DB_PATH, busy_timeout_ms=500, truncate_threshold_bytes=threshold_bytes)
            eff_micro_thresh = threshold_bytes if micro_threshold_bytes is None else micro_threshold_bytes
            if os.path.exists(MICRO_DB_PATH):
                res_micro = wal_checkpoint(
                    MICRO_DB_PATH,
                    busy_timeout_ms=500,
                    truncate_threshold_bytes=eff_micro_thresh,
                )
            else:
                res_micro = {
                    "ok": True,
                    "mode": "SKIPPED",
                    "busy": None,
                    "wal_before": 0,
                    "wal_after": 0,
                    "error": "db_missing",
                }
            res["microstructure"] = res_micro
            if res.get("mode") not in (None, "SKIPPED"):
                logger.info(f"🧹 WAL checkpoint [market_cache] {res['mode']} busy={res['busy']} "
                            f"{res['wal_before']/1e6:.1f}MB -> {res['wal_after']/1e6:.1f}MB")
            if res_micro.get("mode") not in (None, "SKIPPED"):
                logger.info(f"🧹 WAL checkpoint [microstructure] {res_micro['mode']} busy={res_micro['busy']} "
                            f"{res_micro['wal_before']/1e6:.1f}MB -> {res_micro['wal_after']/1e6:.1f}MB")
            return res
        except Exception as e:
            logger.debug(f"Aviso no checkpoint WAL: {e}")
            return None

    def maybe_rotate_logs(
        self,
        interval_seconds: float = 600.0,
        max_bytes: int = 50 * 1024 * 1024,
        keep_backups: int = 2,
    ) -> Dict[str, bool]:
        """Rotaciona logs de serviços via copytruncate quando excedem max_bytes."""
        now = time.time()
        if now - getattr(self, "_last_log_rotation", 0.0) < interval_seconds:
            return {}
        self._last_log_rotation = now

        rotated: Dict[str, bool] = {}
        keep = max(1, int(keep_backups))
        svc_entries = [
            (os.fspath(svc.log_file), getattr(svc, "pid", None))
            for svc in self.services
            if isinstance(getattr(svc, "log_file", None), (str, os.PathLike)) and str(svc.log_file)
        ]
        for path, svc_pid in svc_entries:
            rotated[path] = False
            try:
                if not os.path.exists(path):
                    continue
                if os.path.getsize(path) <= max_bytes:
                    continue
                if _pid_has_non_append_fd(svc_pid, path):
                    logger.warning(
                        f"⚠️ Log {path} mantido aberto sem O_APPEND por PID={svc_pid}; "
                        "copytruncate ignorado para evitar buraco de bytes NUL."
                    )
                    continue
                for idx in range(keep - 1, 0, -1):
                    src = f"{path}.{idx}"
                    dst = f"{path}.{idx + 1}"
                    if os.path.exists(src):
                        os.replace(src, dst)
                shutil.copy2(path, f"{path}.1")
                trunc_fd = os.open(path, os.O_WRONLY | os.O_APPEND)
                try:
                    os.ftruncate(trunc_fd, 0)
                finally:
                    os.close(trunc_fd)
                rotated[path] = True
                logger.info(f"🗂️ Log rotacionado (copytruncate): {path}")
            except Exception as e:
                logger.warning(f"⚠️ Falha ao rotacionar log {path}: {e}")
                rotated[path] = False
        return rotated

    def run_forever(self):
        """Loop contínuo de supervisão."""
        self.running = True
        logger.info("🛡️ [SystemSupervisor] Iniciando Gestor de Sistema e Dependências (Piloto Resiliente)...")

        # Tenta adotar processos já em execução primeiro
        self.adopt_existing_processes()

        # Inicia quaisquer serviços ausentes
        for svc in self.services:
            if not svc.is_running():
                svc.start()

        self.dump_state_file()

        while self.running:
            try:
                time.sleep(self.check_interval)
                self.check_all_services()
            except KeyboardInterrupt:
                logger.info("Interrupção pelo usuário recebida.")
                break
            except Exception as e:
                logger.error(f"Erro inesperado no loop do supervisor: {e}")

        logger.info("Encerrando SystemSupervisor...")
        self.dump_state_file()


def main():
    action = sys.argv[1] if len(sys.argv) > 1 else "run"

    if action == "status":
        sup = SystemSupervisor()
        sup.adopt_existing_processes()
        sup.check_all_services()
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            print(f.read())
        sys.exit(0)

    sup = SystemSupervisor()

    def handle_sig(sig, frame):
        sup.running = False

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    sup.run_forever()


if __name__ == "__main__":
    main()
