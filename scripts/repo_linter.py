"""Pure-stdlib repository linter for ia_trader (rules L001-L013)."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

SKIP_DIRS = frozenset({
    ".venv", ".git", "__pycache__", "dist", "build",
    "models", "datasets", ".pytest_cache", ".agents", "node_modules",
})
UNSUPPRESSIBLE_RULES = frozenset({"L001", "L002", "L003"})
WARNING_RULES = frozenset({"L006", "L009", "L011", "L013"})
LIVE_L012_FILES = frozenset({"consensus_judge.py", "signal_generator.py", "smart_trade.py", "scripts/run_paper_simulation.py"})
_SECRET_RE = re.compile(r"sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")
_CONFLICT_RE = re.compile(r"^(?:<<<<<<< |>>>>>>> |=======(?:\s|$))")
_INLINE_IGNORE_RE = re.compile(r"#\s*lint:\s*ignore\s*=\s*([A-Za-z0-9_,\s]+)")
_RULE_TOKEN_RE = re.compile(r"L\d{3}")
_NOQA_BARE_RE = re.compile(r"#\s*noqa\b(?!\s*:)", re.IGNORECASE)
_NOQA_CODES_RE = re.compile(r"#\s*noqa\s*:\s*([A-Za-z0-9_,\s]+)", re.IGNORECASE)
_DEFAULT_BASELINE_REL = Path("config") / "linter_baseline.json"


def _normalize_path(path: str | Path, root: str | Path | None = None) -> tuple[Path, str]:
    p = Path(path)
    r = Path(root).resolve() if root is not None else Path.cwd().resolve()
    p_abs = (r / p).resolve() if not p.is_absolute() else p.resolve()
    try:
        return p_abs, p_abs.relative_to(r).as_posix()
    except ValueError:
        return p_abs, p_abs.as_posix()


def _is_tests_path(norm_path: str, p_abs: Path) -> bool:
    return "tests" in (Path(norm_path).parent.parts if not norm_path.startswith("/") else p_abs.parent.parts)


def _is_live_l012_path(norm_path: str, p_abs: Path) -> bool:
    if _is_tests_path(norm_path, p_abs):
        return False
    if not norm_path.startswith("/"):
        parts = Path(norm_path).parts
        return (bool(parts) and parts[0] == "agents") or norm_path in LIVE_L012_FILES
    return (
        "agents" in p_abs.parent.parts
        or p_abs.name in {"consensus_judge.py", "signal_generator.py", "smart_trade.py"}
        or (p_abs.name == "run_paper_simulation.py" and p_abs.parent.name == "scripts")
    )


def _line_ignores(lines: list[str], *line_nums: int) -> set[str]:
    ignored: set[str] = set()
    for ln in line_nums:
        if 1 <= ln <= len(lines):
            for m in _INLINE_IGNORE_RE.finditer(lines[ln - 1]):
                ignored.update(_RULE_TOKEN_RE.findall(m.group(1)))
    return ignored


def _line_has_l009_noqa(lines: list[str], *line_nums: int) -> bool:
    for ln in line_nums:
        if 1 <= ln <= len(lines):
            txt = lines[ln - 1]
            if _NOQA_BARE_RE.search(txt):
                return True
            m = _NOQA_CODES_RE.search(txt)
            if m and any(c in {"F401", "L009"} for c in re.findall(r"[A-Za-z0-9_]+", m.group(1).upper())):
                return True
    return False


def _finding(rule_id: str, path_str: str, line: int, col: int, message: str) -> dict[str, Any]:
    return {"rule_id": rule_id, "severity": "WARNING" if rule_id in WARNING_RULES else "ERROR", "path": path_str, "line": max(1, int(line)), "col": max(1, int(col)), "message": message}


def _const_dict_key(node: ast.AST | None) -> tuple[bool, Any]:
    if isinstance(node, ast.Constant):
        try:
            hash(node.value)
            return True, (type(node.value), node.value) if isinstance(node.value, bool) else node.value
        except TypeError:
            return False, None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        val = node.operand.value
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return True, -val
    if isinstance(node, ast.Tuple):
        items = [_const_dict_key(e) for e in node.elts]
        if all(ok for ok, _ in items):
            return True, tuple(v for _, v in items)
    return False, None


def _negative_shift_value(call: ast.Call) -> float | int | None:
    target = call.args[0] if call.args else next((kw.value for kw in call.keywords if kw.arg == "periods"), None)
    if isinstance(target, ast.UnaryOp) and isinstance(target.op, ast.USub) and isinstance(target.operand, ast.Constant):
        val = target.operand.value
        return -val if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0 else None
    if isinstance(target, ast.Constant) and isinstance(target.value, (int, float)) and not isinstance(target.value, bool):
        return target.value if target.value < 0 else None
    return None


def _has_timeout_or_mode_ro(call: ast.Call) -> bool:
    if any(kw.arg == "timeout" for kw in call.keywords):
        return True
    return any(
        isinstance(sub, ast.Constant) and isinstance(sub.value, str) and "mode=ro" in sub.value
        for arg in [*call.args, *(kw.value for kw in call.keywords)] for sub in ast.walk(arg)
    )


def _parse_str_ann(ann: ast.AST | None, scope: dict[str, Any]) -> None:
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        try:
            sub = ast.parse(ann.value, mode="eval")
            scope["used"].update(n.id for n in ast.walk(sub) if isinstance(n, ast.Name))
        except SyntaxError:
            return


def _collect_scopes(tree: ast.Module) -> tuple[dict[str, Any], set[str]]:
    def new_scope(kind: str) -> dict[str, Any]:
        return {"kind": kind, "defined": set(), "used": set(), "imports": [], "children": []}

    root, all_exports = new_scope("module"), set()

    def walk(node: ast.AST, scope: dict[str, Any], in_tc: bool) -> None:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if not in_tc and not (isinstance(node, ast.ImportFrom) and node.module == "__future__"):
                for a in node.names:
                    b = a.asname or (a.name.split(".")[0] if isinstance(node, ast.Import) else a.name)
                    if a.name != "*" and b != "_":
                        scope["imports"].append((b, getattr(a, "lineno", node.lineno), getattr(a, "col_offset", node.col_offset) + 1, node.lineno, a.name))
            return
        if isinstance(node, ast.If):
            walk(node.test, scope, in_tc)
            is_tc = (isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING") or (isinstance(node.test, ast.Attribute) and node.test.attr == "TYPE_CHECKING")
            for s in node.body: walk(s, scope, in_tc or is_tc)
            for s in node.orelse: walk(s, scope, in_tc)
            return
        if isinstance(node, ast.Name):
            (scope["used"] if isinstance(node.ctx, ast.Load) else scope["defined"]).add(node.id)
            return
        if scope is root and isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets) and isinstance(node.value, (ast.List, ast.Tuple, ast.Set)):
                all_exports.update(e.value for e in node.value.elts if isinstance(e, ast.Constant) and isinstance(e.value, str))
        if isinstance(node, ast.AnnAssign):
            _parse_str_ann(node.annotation, scope)
        elif isinstance(node, ast.Call) and node.args and ((isinstance(node.func, ast.Name) and node.func.id == "cast") or (isinstance(node.func, ast.Attribute) and node.func.attr == "cast")):
            _parse_str_ann(node.args[0], scope)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            if not isinstance(node, ast.Lambda):
                scope["defined"].add(node.name)
                for ex in node.decorator_list: walk(ex, scope, in_tc)
            for ex in [*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)]: walk(ex, scope, in_tc)
            all_args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
            extras = [e for e in (node.args.vararg, node.args.kwarg) if e is not None]
            if not isinstance(node, ast.Lambda):
                for ann in [*(a.annotation for a in [*all_args, *extras]), node.returns]:
                    if ann is not None: _parse_str_ann(ann, scope); walk(ann, scope, in_tc)
            child = new_scope("func"); scope["children"].append(child)
            for tp in getattr(node, "type_params", []): walk(tp, child, in_tc)
            child["defined"].update(a.arg for a in [*all_args, *extras])
            for s in ([node.body] if isinstance(node, ast.Lambda) else node.body): walk(s, child, in_tc)
            return
        if isinstance(node, ast.ClassDef):
            scope["defined"].add(node.name)
            for ex in [*node.decorator_list, *node.bases, *node.keywords]: walk(ex, scope, in_tc)
            child = new_scope("class"); scope["children"].append(child)
            for s in [*getattr(node, "type_params", []), *node.body]: walk(s, child, in_tc)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            if node.generators: walk(node.generators[0].iter, scope, in_tc)
            child = new_scope("func"); scope["children"].append(child)
            for i, gen in enumerate(node.generators):
                if i > 0: walk(gen.iter, child, in_tc)
                walk(gen.target, child, in_tc)
                for cond in gen.ifs: walk(cond, child, in_tc)
            for ex in ([node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]): walk(ex, child, in_tc)
            return
        if isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar, ast.TypeVar, ast.ParamSpec, ast.TypeVarTuple)) and getattr(node, "name", None):
            scope["defined"].add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            scope["defined"].add(node.rest)
        for ch in ast.iter_child_nodes(node):
            if not isinstance(ch, ast.alias): walk(ch, scope, in_tc)

    walk(tree, root, False)
    return root, all_exports


def _check_unused_imports(tree: ast.Module, lines: list[str], norm_path: str, p_abs: Path) -> list[dict[str, Any]]:
    root, all_exports = _collect_scopes(tree)
    findings: list[dict[str, Any]] = []
    is_init = p_abs.name == "__init__.py"

    def free_uses(ch: dict[str, Any]) -> set[str]:
        u = set(ch["used"])
        for gc in ch["children"]:
            u.update(free_uses(gc))
        return u if ch["kind"] == "class" else u - ch["defined"]

    def walk_scope(scope: dict[str, Any], is_root: bool) -> None:
        if not (is_root and is_init):
            used = set(scope["used"])
            for ch in scope["children"]:
                used.update(free_uses(ch))
            if is_root:
                used.update(all_exports)
            for bound, ln, col, stmt_ln, orig in scope["imports"]:
                if bound not in used and "L009" not in _line_ignores(lines, ln, stmt_ln) and not _line_has_l009_noqa(lines, ln, stmt_ln):
                    findings.append(_finding("L009", norm_path, ln, col, f"Unused import '{orig}' (bound as '{bound}')"))
        for ch in scope["children"]:
            walk_scope(ch, False)

    walk_scope(root, True)
    return findings


def _check_ast_rules(tree: ast.Module, lines: list[str], norm_path: str, p_abs: Path) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    in_tests = _is_tests_path(norm_path, p_abs)
    is_db_conn = p_abs.name == "db_conn.py" or norm_path == "db_conn.py"
    is_live_l012 = _is_live_l012_path(norm_path, p_abs)
    sqlite_aliases = {"sqlite3"} | {
        (a.asname or "sqlite3") for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names if a.name == "sqlite3"
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            end_ln = getattr(node, "end_lineno", node.lineno) or node.lineno
            is_debug = (isinstance(node.func, ast.Name) and node.func.id == "breakpoint") or (
                isinstance(node.func, ast.Attribute) and node.func.attr == "set_trace"
                and isinstance(node.func.value, ast.Name) and node.func.value.id in {"pdb", "ipdb"}
            )
            if not in_tests and is_debug and "L004" not in _line_ignores(lines, node.lineno):
                findings.append(_finding("L004", norm_path, node.lineno, node.col_offset + 1, "Debug call in production code"))
            if (
                not in_tests and not is_db_conn and isinstance(node.func, ast.Attribute) and node.func.attr == "connect"
                and isinstance(node.func.value, ast.Name) and node.func.value.id in sqlite_aliases
                and not _has_timeout_or_mode_ro(node) and "L011" not in _line_ignores(lines, *range(node.lineno, end_ln + 1))
            ):
                findings.append(_finding("L011", norm_path, node.lineno, node.col_offset + 1, "Direct sqlite3.connect() missing timeout= and mode=ro URI"))
            if is_live_l012 and isinstance(node.func, ast.Attribute) and node.func.attr == "shift":
                neg_val = _negative_shift_value(node)
                if neg_val is not None and "L012" not in _line_ignores(lines, *range(node.lineno, end_ln + 1)):
                    findings.append(_finding("L012", norm_path, node.lineno, node.col_offset + 1, f"Negative lookahead .shift({neg_val}) in live decision module"))
        elif isinstance(node, ast.ExceptHandler):
            if node.type is None and "L005" not in _line_ignores(lines, node.lineno):
                findings.append(_finding("L005", norm_path, node.lineno, node.col_offset + 1, "Bare except: clause"))
            if node.body and all(isinstance(s, ast.Pass) or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and s.value.value is Ellipsis) for s in node.body):
                if "L006" not in _line_ignores(lines, node.lineno, getattr(node.body[0], "lineno", node.lineno)):
                    findings.append(_finding("L006", norm_path, node.lineno, node.col_offset + 1, "Silent exception swallow (pass/...)"))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in [*node.args.defaults, *(x for x in node.args.kw_defaults if x is not None)]:
                is_mut = isinstance(d, (ast.List, ast.Dict, ast.Set)) or (isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id in {"list", "dict", "set"})
                if is_mut and "L007" not in _line_ignores(lines, d.lineno, node.lineno):
                    findings.append(_finding("L007", norm_path, d.lineno, d.col_offset + 1, f"Mutable default argument in '{node.name}'"))
        elif isinstance(node, ast.Dict):
            seen_keys: set[Any] = set()
            for k in node.keys:
                ok, key_val = _const_dict_key(k)
                if ok:
                    if key_val in seen_keys and k is not None and "L008" not in _line_ignores(lines, k.lineno, node.lineno):
                        findings.append(_finding("L008", norm_path, k.lineno, k.col_offset + 1, f"Duplicate dict key {key_val!r}"))
                    seen_keys.add(key_val)
        elif isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
            if "L010" not in _line_ignores(lines, node.lineno):
                findings.append(_finding("L010", norm_path, node.lineno, node.col_offset + 1, "Wildcard import (from ... import *)"))

    for scope in [tree, *(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef))]:
        seen_defs: dict[str, int] = {}
        for stmt in scope.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and not any(
                (isinstance(d, ast.Name) and d.id in {"overload", "property"}) or (isinstance(d, ast.Attribute) and d.attr in {"overload", "property", "setter", "deleter"})
                for d in stmt.decorator_list
            ):
                if stmt.name in seen_defs and "L008" not in _line_ignores(lines, stmt.lineno):
                    findings.append(_finding("L008", norm_path, stmt.lineno, stmt.col_offset + 1, f"Duplicate definition '{stmt.name}' (first at line {seen_defs[stmt.name]})"))
                seen_defs[stmt.name] = stmt.lineno
    findings.extend(_check_unused_imports(tree, lines, norm_path, p_abs))
    return findings


def discover_python_files(root: str | Path, include_paths: list[str] | None = None) -> list[Path]:
    """Discover .py files under root while skipping ignored directories."""
    root_path = Path(root).resolve()
    found: set[Path] = set()

    def walk_dir(base: Path) -> None:
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            found.update((Path(dirpath) / fn).resolve() for fn in filenames if fn.endswith(".py"))

    if include_paths is None:
        if root_path.is_dir():
            walk_dir(root_path)
    else:
        for inc in include_paths:
            cand = (root_path / inc).resolve() if not Path(inc).is_absolute() else Path(inc).resolve()
            if not cand.exists():
                continue
            try:
                rel = cand.relative_to(root_path)
                parts = rel.parts if cand.is_dir() else rel.parent.parts
            except ValueError:
                parts = ()
            if any(part in SKIP_DIRS for part in parts):
                continue
            if cand.is_dir():
                walk_dir(cand)
            elif cand.is_file() and cand.suffix == ".py":
                found.add(cand)
    return sorted(found, key=lambda p: p.as_posix())


def lint_file(path: str | Path, root: str | Path | None = None) -> list[dict[str, Any]]:
    """Run rules L001-L013 on a single Python file."""
    p_abs, norm_path = _normalize_path(path, root)
    findings: list[dict[str, Any]] = []
    raw = p_abs.read_bytes()
    has_l002 = b"\x00" in raw
    if has_l002:
        for idx, raw_line in enumerate(raw.split(b"\n"), 1):
            pos = raw_line.find(b"\x00")
            if pos != -1:
                findings.append(_finding("L002", norm_path, idx, pos + 1, "NUL byte (\\x00) in source file"))
    utf8_failed = False
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        utf8_failed = True
        findings.append(_finding("L001", norm_path, 1, 1, f"Invalid UTF-8 encoding: {exc.reason}"))
        text = raw.decode("utf-8", errors="replace")

    lines = text.splitlines()
    for idx, line in enumerate(lines, 1):
        if _CONFLICT_RE.match(line):
            has_l002 = True
            findings.append(_finding("L002", norm_path, idx, 1, "Git merge conflict marker"))
        m = _SECRET_RE.search(line)
        if m:
            findings.append(_finding("L003", norm_path, idx, m.start() + 1, "Hardcoded secret pattern detected"))
    if not _is_tests_path(norm_path, p_abs) and len(lines) > 500:
        if "L013" not in _line_ignores(lines, *([1, 2] if lines and lines[0].startswith("#!") else [1])):
            findings.append(_finding("L013", norm_path, 1, 1, f"Production file has {len(lines)} lines (> 500)"))
    if not utf8_failed and not has_l002:
        try:
            tree = ast.parse(text, filename=norm_path)
        except SyntaxError as exc:
            findings.append(_finding("L001", norm_path, exc.lineno or 1, exc.offset or 1, f"{type(exc).__name__}: {exc.msg}"))
        else:
            findings.extend(_check_ast_rules(tree, lines, norm_path, p_abs))
    findings.sort(key=lambda f: (f["line"], f["col"], f["rule_id"]))
    return findings


def _apply_baseline(all_findings: list[dict[str, Any]], baseline_path: str | Path, root: Path) -> tuple[list[dict[str, Any]], int]:
    bp = (root / baseline_path).resolve() if not Path(baseline_path).is_absolute() else Path(baseline_path).resolve()
    data = json.loads(bp.read_text(encoding="utf-8"))
    exact: dict[tuple[str, str], dict[int, int]] = defaultdict(lambda: defaultdict(int))
    totals: dict[tuple[str, str], int] = defaultdict(int)
    for entry in data.get("entries", []):
        rule_id = str(entry.get("rule_id", ""))
        if rule_id in UNSUPPRESSIBLE_RULES:
            continue
        ep = Path(str(entry.get("path", "")))
        norm_p = _normalize_path(ep, root)[1] if ep.is_absolute() else ep.as_posix().lstrip("./")
        cnt, ln = max(0, int(entry.get("count", 1))), int(entry.get("line", 0))
        if cnt > 0:
            totals[(norm_p, rule_id)] += cnt
            if ln > 0:
                exact[(norm_p, rule_id)][ln] += cnt
    groups: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for idx, f in enumerate(all_findings):
        groups[(f["path"], f["rule_id"])].append((idx, f))
    suppressed_idx: set[int] = set()
    for key, items in groups.items():
        if key[1] in UNSUPPRESSIBLE_RULES or totals.get(key, 0) <= 0:
            continue
        quota, line_map = totals[key], dict(exact.get(key, {}))
        for idx, f in items:
            if quota > 0 and line_map.get(f["line"], 0) > 0:
                suppressed_idx.add(idx)
                line_map[f["line"]] -= 1
                quota -= 1
        for idx, _ in items:
            if quota <= 0:
                break
            if idx not in suppressed_idx:
                suppressed_idx.add(idx)
                quota -= 1
    return [f for idx, f in enumerate(all_findings) if idx not in suppressed_idx], len(suppressed_idx)


def lint_paths(paths: list[str | Path] | None = None, root: str | Path | None = None, strict: bool = False, baseline_path: str | Path | None = None) -> dict[str, Any]:
    """Lint discovered or specified Python paths and optionally apply a baseline."""
    root_path = Path(root).resolve() if root is not None else Path.cwd().resolve()
    files = discover_python_files(root_path, include_paths=[str(p) for p in paths] if paths is not None else None)
    all_findings = [f for fp in files for f in lint_file(fp, root=root_path)]
    suppressed = 0
    if baseline_path is not None:
        all_findings, suppressed = _apply_baseline(all_findings, baseline_path, root_path)
    if strict:
        all_findings = [{**f, "severity": "ERROR"} if f["severity"] == "WARNING" else f for f in all_findings]
    errors = sum(1 for f in all_findings if f["severity"] == "ERROR")
    warnings = sum(1 for f in all_findings if f["severity"] == "WARNING")
    return {"ok": errors == 0 and (not strict or warnings == 0), "files_scanned": len(files), "errors": errors, "warnings": warnings, "suppressed": suppressed, "findings": all_findings, "by_rule": dict(sorted(Counter(f["rule_id"] for f in all_findings).items()))}


def _discover_diff_python_files(root: Path) -> list[Path]:
    changed: set[Path] = set()
    st = subprocess.run(["git", "status", "--porcelain", "-uall", "-z"], cwd=str(root), capture_output=True, check=False)
    if st.returncode == 0:
        tokens, i = st.stdout.split(b"\x00"), 0
        while i < len(tokens):
            tok = tokens[i]; i += 1
            if not tok: continue
            code, rel = tok[:2].decode("utf-8", errors="replace"), tok[3:].decode("utf-8", errors="replace")
            if "R" in code or "C" in code: i += 1
            if "D" not in code and (cand := (root / rel).resolve()).suffix == ".py" and cand.is_file(): changed.add(cand)
    df = subprocess.run(["git", "diff", "--name-only", "-z"], cwd=str(root), capture_output=True, check=False)
    if df.returncode == 0:
        for tok in df.stdout.split(b"\x00"):
            if tok and (cand := (root / tok.decode("utf-8", errors="replace")).resolve()).suffix == ".py" and cand.is_file(): changed.add(cand)
    return discover_python_files(root, include_paths=[str(p) for p in sorted(changed)]) if changed else []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Repository Python linter (L001-L013)")
    for flag, kw in [
        ("--check", {"action": "store_true"}), ("--strict", {"action": "store_true"}), ("--json", {"action": "store_true"}),
        ("--paths", {"nargs": "+", "default": None}), ("--root", {"default": None}), ("--baseline", {"default": None}),
        ("--no-baseline", {"action": "store_true"}), ("--write-baseline", {"default": None}), ("--diff-only", {"action": "store_true"}),
    ]:
        parser.add_argument(flag, **kw)
    args = parser.parse_args(argv)
    root_path = Path(args.root).resolve() if args.root else Path.cwd().resolve()
    target_paths: list[str | Path] | None = list(args.paths) if args.paths else None
    if args.diff_only:
        diff_files = _discover_diff_python_files(root_path)
        target_paths = diff_files if target_paths is None else [p for p in diff_files if p in set(discover_python_files(root_path, target_paths))]
    if args.write_baseline:
        res = lint_paths(paths=target_paths, root=root_path, strict=False, baseline_path=None)
        out_p = (root_path / args.write_baseline) if not Path(args.write_baseline).is_absolute() else Path(args.write_baseline)
        grouped: dict[tuple[str, str], list[int]] = defaultdict(list)
        for f in res["findings"]:
            if f["rule_id"] not in UNSUPPRESSIBLE_RULES: grouped[(f["path"], f["rule_id"])].append(int(f["line"]))
        payload = {"version": 1, "entries": [{"path": p, "rule_id": r, "line": min(ls), "count": len(ls)} for (p, r), ls in sorted(grouped.items())]}
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        unsup = [f for f in res["findings"] if f["rule_id"] in UNSUPPRESSIBLE_RULES]
        print(json.dumps({"written": str(out_p), "entries": len(payload["entries"]), "unsuppressible_errors": len(unsup)}, indent=2) if args.json else f"Wrote {len(payload['entries'])} baseline entries to {out_p}")
        return 1 if unsup else 0
    baseline_arg = None if args.no_baseline else (Path(args.baseline) if args.baseline else (root_path / _DEFAULT_BASELINE_REL if (root_path / _DEFAULT_BASELINE_REL).exists() else None))
    result = lint_paths(paths=target_paths, root=root_path, strict=args.strict, baseline_path=baseline_arg)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for f in result["findings"]: print(f"{f['path']}:{f['line']}:{f['col']}: {f['severity']} {f['rule_id']} {f['message']}")
        print(f"files={result['files_scanned']} errors={result['errors']} warnings={result['warnings']} suppressed={result['suppressed']} ok={result['ok']}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
