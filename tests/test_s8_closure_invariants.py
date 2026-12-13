"""S8 closure regression invariants for supervisor log safety, TSMOM L007 fix, and repo linter."""

import importlib
import inspect
import logging
import os
import sys
from pathlib import Path
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LINTER_SCRIPT = REPO_ROOT / "scripts" / "repo_linter.py"
LINTER_TESTS = REPO_ROOT / "tests" / "test_repo_linter.py"
SELF_PATH = Path(__file__).resolve()


def _import_supervisor():
    return importlib.import_module("scripts.system_supervisor")


def test_supervisor_disables_file_handler_under_pytest() -> None:
    ss = _import_supervisor()
    if not hasattr(ss, "_pid_has_non_append_fd"):
        pytest.skip("S8 supervisor log-safety patch not yet merged into this workspace")

    assert "pytest" in sys.modules
    assert ss.file_handler is None
    assert not any(isinstance(h, logging.FileHandler) for h in ss.logger.handlers)

    log_path = Path(ss.LOG_FILE)
    existed_before = log_path.exists()
    size_before = log_path.stat().st_size if existed_before else 0

    sup = ss.SystemSupervisor()
    assert sup.services
    ss.logger.info("s8_closure_pytest_no_disk_write_probe")

    if existed_before:
        assert log_path.stat().st_size == size_before
    else:
        assert not log_path.exists()


@pytest.mark.parametrize("bad_pid", [None, 0, -1, -999])
def test_pid_has_non_append_fd_invalid_pids_return_false(tmp_path: Path, bad_pid: int | None) -> None:
    ss = _import_supervisor()
    fn = getattr(ss, "_pid_has_non_append_fd", None)
    if fn is None:
        pytest.skip("S8 supervisor _pid_has_non_append_fd helper not yet merged")

    target = tmp_path / "service.log"
    target.write_text("seed\n", encoding="utf-8")
    assert fn(bad_pid, str(target)) is False


def test_pid_has_non_append_fd_detects_non_append_vs_append(tmp_path: Path) -> None:
    ss = _import_supervisor()
    fn = getattr(ss, "_pid_has_non_append_fd", None)
    if fn is None:
        pytest.skip("S8 supervisor _pid_has_non_append_fd helper not yet merged")

    target = tmp_path / "proc_probe.log"
    pid = os.getpid()

    with open(target, "wb") as non_append_fh:
        fdinfo = Path(f"/proc/{pid}/fdinfo/{non_append_fh.fileno()}").read_text(encoding="utf-8")
        assert "flags:" in fdinfo
        assert fn(pid, str(target)) is True

    with open(target, "ab") as append_fh:
        fdinfo = Path(f"/proc/{pid}/fdinfo/{append_fh.fileno()}").read_text(encoding="utf-8")
        assert "flags:" in fdinfo
        assert fn(pid, str(target)) is False

    assert fn(pid, str(target)) is False


def test_maybe_rotate_logs_skips_when_non_append_fd_and_rotates_when_safe(tmp_path: Path) -> None:
    ss = _import_supervisor()
    if not hasattr(ss, "_pid_has_non_append_fd"):
        pytest.skip("S8 supervisor copytruncate guard not yet merged")

    log_path = tmp_path / "svc.log"
    payload = b"X" * 2048
    log_path.write_bytes(payload)

    svc = ss.ServiceManager("test_svc", ["true"], log_file=str(log_path))
    svc.pid = os.getpid()
    sup = ss.SystemSupervisor()
    sup.services = [svc]

    sup._last_log_rotation = 0.0
    with mock.patch.object(ss, "_pid_has_non_append_fd", return_value=True):
        skipped = sup.maybe_rotate_logs(interval_seconds=0.0, max_bytes=100, keep_backups=2)
    assert skipped.get(str(log_path)) is False
    assert log_path.read_bytes() == payload
    assert not (tmp_path / "svc.log.1").exists()

    sup._last_log_rotation = 0.0
    with mock.patch.object(ss, "_pid_has_non_append_fd", return_value=False):
        rotated = sup.maybe_rotate_logs(interval_seconds=0.0, max_bytes=100, keep_backups=2)
    assert rotated.get(str(log_path)) is True
    assert log_path.stat().st_size == 0
    assert (tmp_path / "svc.log.1").read_bytes() == payload


def test_daily_tsmom_default_lookbacks_no_mutable_default() -> None:
    tf = importlib.import_module("trend_following")
    sig = inspect.signature(tf.DailyTSMOMStrategy.__init__)
    default = sig.parameters["lookbacks"].default
    assert not isinstance(default, (list, dict, set)), f"Mutable default detected: {default!r}"

    s1 = tf.DailyTSMOMStrategy()
    s2 = tf.DailyTSMOMStrategy()
    assert s1.lookbacks == [20, 50, 100, 200]
    assert s2.lookbacks == [20, 50, 100, 200]
    assert s1.lookbacks is not s2.lookbacks
    s1.lookbacks.append(999)
    assert s2.lookbacks == [20, 50, 100, 200]


def test_repo_linter_artifacts_under_500_lines_and_strict_clean() -> None:
    assert len(LINTER_TESTS.read_text(encoding="utf-8").splitlines()) <= 500
    assert len(SELF_PATH.read_text(encoding="utf-8").splitlines()) <= 250
    if not LINTER_SCRIPT.exists():
        pytest.skip("scripts/repo_linter.py not yet merged into this workspace")

    assert len(LINTER_SCRIPT.read_text(encoding="utf-8").splitlines()) <= 500
    linter = importlib.import_module("scripts.repo_linter")
    result = linter.lint_paths(
        [LINTER_SCRIPT, LINTER_TESTS, SELF_PATH],
        root=REPO_ROOT,
        strict=True,
        baseline_path=None,
    )
    assert result["ok"] is True, f"Strict lint findings: {result['findings']}"
    assert result["errors"] == 0 and result["warnings"] == 0 and result["findings"] == []
