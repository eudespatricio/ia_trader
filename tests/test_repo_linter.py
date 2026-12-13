"""Independent TDD contract test suite for scripts/repo_linter.py."""

import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "repo_linter.py"
EXCLUDED_DIRS = (
    ".venv", ".git", "__pycache__", "dist", "build",
    "models", "datasets", ".pytest_cache", ".agents", "node_modules",
)


def _linter():
    return importlib.import_module("scripts.repo_linter")


def _write(root: Path, rel: str, data: str | bytes) -> Path:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, bytes):
        target.write_bytes(data)
    else:
        target.write_text(data, encoding="utf-8")
    return target


def _rules(findings: list[dict]) -> list[str]:
    return [item["rule_id"] for item in findings]


def _lint(root: Path, rel: str, data: str | bytes) -> list[dict]:
    return _linter().lint_file(_write(root, rel, data), root=root)


def _assert_schema(finding: dict, expected_path: str | None = None) -> None:
    assert set(finding.keys()) >= {"rule_id", "severity", "path", "line", "col", "message"}
    assert isinstance(finding["rule_id"], str) and finding["rule_id"].startswith("L")
    assert finding["severity"] in {"ERROR", "WARNING"}
    assert isinstance(finding["path"], str) and "\\" not in finding["path"]
    assert isinstance(finding["line"], int) and finding["line"] >= 1
    assert isinstance(finding["col"], int) and finding["col"] >= 0
    assert isinstance(finding["message"], str) and bool(finding["message"].strip())
    if expected_path is not None:
        assert finding["path"] == expected_path


def _run_cli(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args],
        cwd=str(cwd), capture_output=True, text=True, check=False,
    )


def test_discover_python_files_skips_excluded_dirs(tmp_path: Path) -> None:
    kept_a = _write(tmp_path, "app.py", "x = 1\n")
    kept_b = _write(tmp_path, "pkg/mod.py", "y = 2\n")
    _write(tmp_path, "notes.txt", "not python\n")
    for dirname in EXCLUDED_DIRS:
        _write(tmp_path, f"{dirname}/ignored.py", "z = 3\n")
    found = {p.resolve() for p in _linter().discover_python_files(tmp_path)}
    assert found == {kept_a.resolve(), kept_b.resolve()}


def test_discover_python_files_include_paths(tmp_path: Path) -> None:
    wanted = _write(tmp_path, "pkg/wanted.py", "x = 1\n")
    _write(tmp_path, "other.py", "y = 2\n")
    found = {p.resolve() for p in _linter().discover_python_files(tmp_path, include_paths=["pkg"])}
    assert found == {wanted.resolve()}


def test_finding_schema_and_posix_relative_path(tmp_path: Path) -> None:
    findings = _lint(tmp_path, "pkg/sub/bad.py", "try:\n    x = 1\nexcept:\n    raise\n")
    l005 = [f for f in findings if f["rule_id"] == "L005"]
    assert len(l005) == 1 and l005[0]["severity"] == "ERROR"
    _assert_schema(l005[0], expected_path="pkg/sub/bad.py")


@pytest.mark.parametrize("payload", [
    b"def broken(:\n    pass\n",
    b"def bad_indent():\npass\n",
    b"x = '\xff\xfe'\n",
])
def test_l001_syntax_and_encoding_errors(tmp_path: Path, payload: bytes) -> None:
    l001 = [f for f in _lint(tmp_path, "broken.py", payload) if f["rule_id"] == "L001"]
    assert l001 and all(f["severity"] == "ERROR" for f in l001)
    _assert_schema(l001[0], expected_path="broken.py")


def test_l001_clean_utf8_python_passes(tmp_path: Path) -> None:
    assert "L001" not in _rules(_lint(tmp_path, "ok.py", "msg = 'olá'\n"))


@pytest.mark.parametrize("payload", [
    b"x = 1\n" + bytes([0]) + b"y = 2\n",
    ("<" * 7 + " HEAD\nx = 1\n" + "=" * 7 + "\nx = 2\n" + ">" * 7 + " branch\n").encode("utf-8"),
    ("x = 1\n" + "<" * 7 + " feature\n").encode("utf-8"),
    ("x = 1\n" + "=" * 7 + "\n").encode("utf-8"),
    ("x = 1\n" + ">" * 7 + " main\n").encode("utf-8"),
])
def test_l002_nul_and_conflict_markers(tmp_path: Path, payload: bytes) -> None:
    l002 = [f for f in _lint(tmp_path, "corrupt.py", payload) if f["rule_id"] == "L002"]
    assert l002 and all(f["severity"] == "ERROR" for f in l002)


def test_l002_inline_markers_not_at_line_start_are_clean(tmp_path: Path) -> None:
    code = f'a = "{"=" * 7}"\nb = "x {"<" * 7} y"\nc = "x {">" * 7} y"\n'
    assert "L002" not in _rules(_lint(tmp_path, "clean_sep.py", code))


@pytest.mark.parametrize("secret", [
    "sk-" + "A1b2C3d4E5" * 2 + "Xy",
    "AIza" + "SyA1B2C3D4" * 3 + "Z9",
    "-----" + "BEGIN RSA PRIVATE KEY" + "-----",
    "-----" + "BEGIN EC PRIVATE KEY" + "-----",
    "-----" + "BEGIN OPENSSH PRIVATE KEY" + "-----",
    "-----" + "BEGIN PRIVATE KEY" + "-----",
])
def test_l003_hardcoded_secrets_flagged(tmp_path: Path, secret: str) -> None:
    l003 = [f for f in _lint(tmp_path, "cfg.py", f'TOKEN = "{secret}"\n') if f["rule_id"] == "L003"]
    assert l003 and all(f["severity"] == "ERROR" for f in l003)


def test_l003_short_tokens_and_env_lookups_clean(tmp_path: Path) -> None:
    code = 'import os\nA = "sk-short123"\nB = "AIza12345"\nK = os.getenv("API_KEY", "")\n'
    assert "L003" not in _rules(_lint(tmp_path, "safe_cfg.py", code))


@pytest.mark.parametrize("snippet", [
    "breakpoint()\n", "import pdb\npdb.set_trace()\n", "import ipdb\nipdb.set_trace()\n",
])
def test_l004_debug_calls_flagged_outside_tests_and_allowed_in_tests(
    tmp_path: Path, snippet: str
) -> None:
    prod_l004 = [f for f in _lint(tmp_path, "app.py", snippet) if f["rule_id"] == "L004"]
    assert prod_l004 and all(f["severity"] == "ERROR" for f in prod_l004)
    assert "L004" not in _rules(_lint(tmp_path, "tests/test_dbg.py", snippet))
    assert "L004" not in _rules(_lint(tmp_path, "ok.py", "def my_breakpoint(): pass\nmy_breakpoint()\n"))


def test_l005_bare_except_positive_and_negative(tmp_path: Path) -> None:
    bad = [f for f in _lint(tmp_path, "bad.py", "try:\n    x = 1\nexcept:\n    raise\n") if f["rule_id"] == "L005"]
    assert len(bad) == 1 and bad[0]["severity"] == "ERROR"
    good = "try:\n    x = 1\nexcept ValueError:\n    raise\ntry:\n    y = 2\nexcept:  # lint: ignore=L005\n    raise\n"
    assert "L005" not in _rules(_lint(tmp_path, "good.py", good))


@pytest.mark.parametrize("body", ["pass", "..."])
def test_l006_silent_except_warning_and_strict_error(tmp_path: Path, body: str) -> None:
    bad = _write(tmp_path, "silent.py", f"try:\n    x = 1\nexcept Exception:\n    {body}\n")
    res_def = _linter().lint_paths([bad], root=tmp_path, strict=False, baseline_path=None)
    assert res_def["ok"] is True and res_def["warnings"] >= 1
    assert any(f["rule_id"] == "L006" and f["severity"] == "WARNING" for f in res_def["findings"])

    res_strict = _linter().lint_paths([bad], root=tmp_path, strict=True, baseline_path=None)
    assert res_strict["ok"] is False
    assert any(f["rule_id"] == "L006" and f["severity"] == "ERROR" for f in res_strict["findings"])


def test_l006_handled_and_ignored_excepts_clean(tmp_path: Path) -> None:
    code = (
        "import logging\n"
        "def f() -> int:\n"
        "    out = 0\n"
        "    try:\n        out = 1\n    except ValueError as e:\n        logging.warning('%s', e)\n"
        "    try:\n        out = 2\n    except KeyError:\n        return 0\n"
        "    try:\n        out = 3\n    except RuntimeError:\n        raise\n"
        "    try:\n        out = 4\n    except TypeError:\n        out = -1\n"
        "    try:\n        out = 5\n    except OSError:  # lint: ignore=L006\n        pass\n"
        "    return out\n"
    )
    assert "L006" not in _rules(_lint(tmp_path, "handled.py", code))


@pytest.mark.parametrize("sig", [
    "def f(a=[]): return a\n", "def f(a={}): return a\n", "def f(a={1}): return a\n",
    "def f(a=list()): return a\n", "def f(a=dict()): return a\n",
    "def f(a=set()): return a\n", "def f(*, a=[]): return a\n",
])
def test_l007_mutable_defaults_flagged(tmp_path: Path, sig: str) -> None:
    l007 = [f for f in _lint(tmp_path, "mut.py", sig) if f["rule_id"] == "L007"]
    assert l007 and all(f["severity"] == "ERROR" for f in l007)


def test_l007_immutable_and_ignored_defaults_clean(tmp_path: Path) -> None:
    code = "def ok(a=None, b=(), c=0, d='x'): return (a, b, c, d)\ndef ig(a=[]):  # lint: ignore=L007\n    return a\n"
    assert "L007" not in _rules(_lint(tmp_path, "immut.py", code))


@pytest.mark.parametrize("code", [
    'd = {"a": 1, "b": 2, "a": 3}\n',
    "def dup():\n    return 1\ndef dup():\n    return 2\n",
    "class C:\n    def m(self):\n        return 1\n    def m(self):\n        return 2\n",
])
def test_l008_duplicates_flagged(tmp_path: Path, code: str) -> None:
    l008 = [f for f in _lint(tmp_path, "dup.py", code) if f["rule_id"] == "L008"]
    assert l008 and all(f["severity"] == "ERROR" for f in l008)


def test_l008_overload_property_and_ignore_allowed(tmp_path: Path) -> None:
    code = (
        "from typing import overload\n"
        "@overload\ndef parse(x: int) -> int: ...\n"
        "@overload\ndef parse(x: str) -> str: ...\n"
        "def parse(x: int | str) -> int | str:\n    return x\n"
        "class Box:\n"
        "    def __init__(self, v: int) -> None:\n        self._v = v\n"
        "    @property\n    def val(self) -> int:\n        return self._v\n"
        "    @val.setter\n    def val(self, v: int) -> None:\n        self._v = v\n"
        "    @val.deleter\n    def val(self) -> None:\n        self._v = 0\n"
        "class Other:\n    def val(self) -> int:\n        return 1\n"
        "def ok_dup(): return 1\ndef ok_dup():  # lint: ignore=L008\n    return 2\n"
    )
    assert "L008" not in _rules(_lint(tmp_path, "valid_defs.py", code))


def test_l009_unused_imports_positive_and_strict(tmp_path: Path) -> None:
    bad = _write(tmp_path, "unused.py", "import os\nfrom pathlib import Path, PurePath\np = Path('.')\n")
    res_def = _linter().lint_paths([bad], root=tmp_path, strict=False, baseline_path=None)
    l009 = [f for f in res_def["findings"] if f["rule_id"] == "L009"]
    assert len(l009) == 2 and all(f["severity"] == "WARNING" for f in l009)
    assert res_def["ok"] is True

    res_strict = _linter().lint_paths([bad], root=tmp_path, strict=True, baseline_path=None)
    assert res_strict["ok"] is False
    assert all(f["severity"] == "ERROR" for f in res_strict["findings"] if f["rule_id"] == "L009")


def test_l009_exemptions_all_init_type_checking_noqa_and_ignore(tmp_path: Path) -> None:
    assert "L009" not in _rules(_lint(tmp_path, "pkg/__init__.py", "from math import sqrt\n"))
    mod_code = (
        "from typing import TYPE_CHECKING\n"
        "import os  # noqa\nimport sys  # noqa: F401\nimport json  # lint: ignore=L009\n"
        "from math import ceil\nif TYPE_CHECKING:\n    from pathlib import Path\n"
        "__all__ = ['ceil']\ndef label(p: 'Path') -> str:\n    return str(p)\n"
    )
    assert "L009" not in _rules(_lint(tmp_path, "pkg/mod.py", mod_code))


def test_l010_wildcard_import_positive_and_negative(tmp_path: Path) -> None:
    l010 = [f for f in _lint(tmp_path, "wild.py", "from math import *\n") if f["rule_id"] == "L010"]
    assert len(l010) == 1 and l010[0]["severity"] == "ERROR"
    clean = "from math import sqrt\nfrom os import *  # lint: ignore=L010\nx = sqrt(4)\n"
    assert "L010" not in _rules(_lint(tmp_path, "clean_wild.py", clean))


def test_l011_sqlite_connect_rules_and_exemptions(tmp_path: Path) -> None:
    bad = _write(
        tmp_path, "store.py",
        'import sqlite3\nc1 = sqlite3.connect("a.db")\nc2 = sqlite3.connect("file:a.db?mode=rw", uri=True)\n',
    )
    res_def = _linter().lint_paths([bad], root=tmp_path, strict=False, baseline_path=None)
    l011 = [f for f in res_def["findings"] if f["rule_id"] == "L011"]
    assert len(l011) == 2 and all(f["severity"] == "WARNING" for f in l011) and res_def["ok"] is True

    res_strict = _linter().lint_paths([bad], root=tmp_path, strict=True, baseline_path=None)
    assert res_strict["ok"] is False
    assert all(f["severity"] == "ERROR" for f in res_strict["findings"] if f["rule_id"] == "L011")

    safe = (
        'import sqlite3\nc1 = sqlite3.connect("a.db", timeout=15.0)\n'
        'c2 = sqlite3.connect("file:a.db?mode=ro", uri=True)\n'
        'c3 = sqlite3.connect("b.db")  # lint: ignore=L011\n'
    )
    assert "L011" not in _rules(_lint(tmp_path, "safe_store.py", safe))
    assert "L011" not in _rules(_lint(tmp_path, "db_conn.py", 'import sqlite3\nc = sqlite3.connect("a.db")\n'))
    assert "L011" not in _rules(_lint(tmp_path, "tests/test_db.py", 'import sqlite3\nc = sqlite3.connect("a.db")\n'))


@pytest.mark.parametrize("rel_path", [
    "agents/trend_agent.py", "consensus_judge.py", "signal_generator.py",
    "smart_trade.py", "scripts/run_paper_simulation.py",
])
def test_l012_negative_shift_flagged_in_live_modules(tmp_path: Path, rel_path: str) -> None:
    l012 = [f for f in _lint(tmp_path, rel_path, "def calc(df):\n    return df['close'].shift(-1)\n") if f["rule_id"] == "L012"]
    assert len(l012) == 1 and l012[0]["severity"] == "ERROR"


@pytest.mark.parametrize("rel_path", [
    "model_trainer.py", "ml_two_stage.py", "scripts/eval_s8_oos.py", "tests/test_features.py",
])
def test_l012_negative_shift_exempt_in_training_eval_and_tests(tmp_path: Path, rel_path: str) -> None:
    assert "L012" not in _rules(_lint(tmp_path, rel_path, "def label(df):\n    return df['close'].shift(-2)\n"))


def test_l012_non_negative_shift_and_inline_ignore_clean(tmp_path: Path) -> None:
    code = (
        "def calc(df):\n    a = df['close'].shift(1)\n    b = df['close'].shift(0)\n"
        "    c = df['close'].shift(-1)  # lint: ignore=L012\n    return (a, b, c)\n"
    )
    assert "L012" not in _rules(_lint(tmp_path, "agents/clean_agent.py", code))


def test_l013_file_length_boundary_tests_exempt_and_strict(tmp_path: Path) -> None:
    assert "L013" not in _rules(_lint(tmp_path, "ok500.py", "".join(f"x_{i} = {i}\n" for i in range(500))))
    assert "L013" not in _rules(_lint(tmp_path, "tests/test_long.py", "".join(f"x_{i} = {i}\n" for i in range(520))))
    over_500 = _write(tmp_path, "big501.py", "".join(f"x_{i} = {i}\n" for i in range(501)))

    res_def = _linter().lint_paths([over_500], root=tmp_path, strict=False, baseline_path=None)
    assert res_def["ok"] is True
    assert any(f["rule_id"] == "L013" and f["severity"] == "WARNING" for f in res_def["findings"])

    res_strict = _linter().lint_paths([over_500], root=tmp_path, strict=True, baseline_path=None)
    assert res_strict["ok"] is False
    assert any(f["rule_id"] == "L013" and f["severity"] == "ERROR" for f in res_strict["findings"])


def test_inline_ignore_is_per_rule_precise(tmp_path: Path) -> None:
    code = (
        "def f(a=[]):  # lint: ignore=L005\n    return a\n"
        "def g(b=[]):  # lint: ignore=L007\n    return b\n"
        "try:\n    z = 1\nexcept:  # lint: ignore=L007\n    raise\n"
    )
    rules = _rules(_lint(tmp_path, "precision.py", code))
    assert rules.count("L007") == 1 and rules.count("L005") == 1


def test_baseline_suppresses_within_count_and_fails_on_new_violations(tmp_path: Path) -> None:
    mod = _write(
        tmp_path, "legacy.py",
        "import os\ntry:\n    x = 1\nexcept Exception:\n    pass\n"
        + "".join(f"v_{i} = {i}\n" for i in range(500)),
    )
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({
        "version": 1,
        "entries": [
            {"path": "legacy.py", "rule_id": "L009", "line": 1, "count": 1},
            {"path": "legacy.py", "rule_id": "L006", "line": 4, "count": 1},
            {"path": "legacy.py", "rule_id": "L013", "line": 1, "count": 1},
        ],
    }), encoding="utf-8")

    ok_res = _linter().lint_paths([mod], root=tmp_path, strict=True, baseline_path=baseline)
    assert ok_res["ok"] is True and ok_res["suppressed"] == 3 and ok_res["findings"] == []
    assert ok_res["files_scanned"] == 1

    mod.write_text(mod.read_text(encoding="utf-8") + "try:\n    y = 2\nexcept ValueError:\n    pass\n", encoding="utf-8")
    fail_res = _linter().lint_paths([mod], root=tmp_path, strict=True, baseline_path=baseline)
    assert fail_res["ok"] is False and fail_res["suppressed"] == 3 and _rules(fail_res["findings"]) == ["L006"]


def test_baseline_never_suppresses_l001_l002_l003(tmp_path: Path) -> None:
    f1 = _write(tmp_path, "f1.py", "def broken(:\n    pass\n")
    f2 = _write(tmp_path, "f2.py", b"x = 1\n" + bytes([0]) + b"y = 2\n")
    f3 = _write(tmp_path, "f3.py", f'KEY = "{"sk-" + "A1b2C3d4E5" * 2 + "Zz"}"\n')
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({
        "version": 1,
        "entries": [
            {"path": "f1.py", "rule_id": "L001", "line": 1, "count": 10},
            {"path": "f2.py", "rule_id": "L002", "line": 1, "count": 10},
            {"path": "f3.py", "rule_id": "L003", "line": 1, "count": 10},
        ],
    }), encoding="utf-8")
    res = _linter().lint_paths([f1, f2, f3], root=tmp_path, strict=False, baseline_path=baseline)
    assert res["ok"] is False and res["suppressed"] == 0
    assert {"L001", "L002", "L003"}.issubset(set(_rules(res["findings"])))


def test_cli_check_strict_json_and_write_baseline(tmp_path: Path) -> None:
    clean = _write(tmp_path, "clean.py", "x = 1\n")
    warn = _write(tmp_path, "warn.py", "try:\n    x = 1\nexcept Exception:\n    pass\n")
    err = _write(tmp_path, "err.py", "try:\n    x = 1\nexcept:\n    raise\n")

    p_clean = _run_cli(["--check", "--json", "--no-baseline", "--paths", str(clean)], cwd=tmp_path)
    assert p_clean.returncode == 0 and json.loads(p_clean.stdout)["ok"] is True

    p_err = _run_cli(["--check", "--json", "--no-baseline", "--paths", str(err)], cwd=tmp_path)
    assert p_err.returncode == 1 and json.loads(p_err.stdout)["by_rule"].get("L005", 0) >= 1

    assert _run_cli(["--check", "--json", "--no-baseline", "--paths", str(warn)], cwd=tmp_path).returncode == 0
    assert _run_cli(["--check", "--strict", "--json", "--no-baseline", "--paths", str(warn)], cwd=tmp_path).returncode == 1

    base = tmp_path / "base.json"
    assert _run_cli(["--write-baseline", str(base), "--paths", str(warn)], cwd=tmp_path).returncode == 0
    written = json.loads(base.read_text(encoding="utf-8"))
    assert written["version"] == 1 and len(written["entries"]) >= 1

    p_gated = _run_cli(["--check", "--strict", "--json", "--baseline", str(base), "--paths", str(warn)], cwd=tmp_path)
    assert p_gated.returncode == 0 and json.loads(p_gated.stdout)["ok"] is True


def test_cli_diff_only_in_temp_git_repo(tmp_path: Path) -> None:
    def _git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=str(tmp_path), check=True, capture_output=True, text=True)

    _git("init")
    _git("config", "user.email", "tester@example.com")
    _git("config", "user.name", "Tester")
    _write(tmp_path, "old_bad.py", "try:\n    x = 1\nexcept:\n    raise\n")
    changed = _write(tmp_path, "changed.py", "x = 1\n")
    _git("add", ".")
    _git("commit", "-m", "initial")

    changed.write_text("x = 2\n", encoding="utf-8")
    p_ok = _run_cli(["--diff-only", "--no-baseline", "--json"], cwd=tmp_path)
    assert p_ok.returncode == 0 and json.loads(p_ok.stdout)["ok"] is True

    changed.write_text("try:\n    x = 2\nexcept:\n    raise\n", encoding="utf-8")
    p_fail = _run_cli(["--diff-only", "--no-baseline", "--json"], cwd=tmp_path)
    assert p_fail.returncode == 1
    payload = json.loads(p_fail.stdout)
    assert payload["ok"] is False
    assert all(f["path"].endswith("changed.py") for f in payload["findings"])
    assert not any("old_bad.py" in f["path"] for f in payload["findings"])


def test_self_lint_strict() -> None:
    targets = [REPO_ROOT / "tests" / "test_repo_linter.py"]
    if SCRIPT_PATH.exists():
        targets.insert(0, SCRIPT_PATH)
    res = _linter().lint_paths(targets, root=REPO_ROOT, strict=True, baseline_path=None)
    assert res["ok"] is True, f"Self-lint findings: {res['findings']}"
    assert res["errors"] == 0 and res["warnings"] == 0 and res["findings"] == []
