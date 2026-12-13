"""Wave S8-3 independent audit: read-only invariants, fail-closed gates, report integrity.
Synthetic inputs only; no backtests, no live DB / trial_log / models access."""
import ast, copy, json, math, os, re
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_PY = os.path.join(ROOT, "scripts", "eval_s8_wave3_dir_oos.py")
RISK_PY = os.path.join(ROOT, "scripts", "eval_s8_wave3_risk_scalp_oos.py")
DIR_JSON = os.path.join(ROOT, "datasets", "reports", "s8_wave3_dir_oos_20261210.json")
RISK_JSON = os.path.join(ROOT, "datasets", "reports", "s8_wave3_risk_scalp_oos_20261210.json")

from scripts.eval_s8_wave3_dir_oos import defensive_gate, ml_gate  # noqa: E402
from scripts.eval_s8_wave3_risk_scalp_oos import gates, _imp  # noqa: E402


def _src(p):
    with open(p, encoding="utf-8") as fh:
        return fh.read()


# ---------------- 1. read-only safety ----------------
@pytest.mark.parametrize("path", [DIR_PY, RISK_PY])
def test_no_db_write_trial_log_or_models_write(path):
    src = _src(path)
    tree = ast.parse(src)
    # DB opened only through ro_connect: no direct sqlite3.connect call anywhere
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "connect":
            assert not (isinstance(n.func.value, ast.Name) and n.func.value.id == "sqlite3"), "direct sqlite3.connect"
    assert "ro_connect(" in src
    # no SQL mutation statements
    assert not re.search(r"\b(INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM|DROP\s+TABLE|CREATE\s+TABLE|ALTER\s+TABLE)\b", src, re.I)
    # no joblib dump / trial_log writes
    assert "joblib.dump" not in src and "dump(" not in src.replace("json.dump(", "")
    assert "trial_log" not in re.sub(r"(?i)trial_log_appended|no tracked file, model bundle or trial_log", "", src).replace("get_prior_trials_count", "")
    # every open() with a write/append mode must target the .tmp report output only
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "open":
            mode = n.args[1].value if len(n.args) > 1 and isinstance(n.args[1], ast.Constant) else None
            for kw in n.keywords:
                if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
                    mode = kw.value.value
            if mode and any(c in mode for c in "wax+"):
                assert ".tmp'" in ast.unparse(n.args[0]), ast.unparse(n)
    # no file written under models/
    assert not re.search(r"(?:models/|MODELS_DIR|CHAMP_DIR)[^\n]*\b(?:copy|copyfile|move|write|save)\w*\(", src.replace("shutil.copytree", "")) or "tempfile" in src


# ---------------- 2a. dir gates ----------------
def _v(pf=1.5, s=10.0, shs=5.0, lpf=1.2, lsr=3.0, dd=10.0, skew=1.0):
    return {"pf": pf, "sum_r": s, "short_sum_r": shs, "long_pf": lpf, "long_sum_r": lsr, "max_dd_pct": dd, "skew": skew}


def _var(oos, is_pf=1.4, pilot=2.0):
    return {"OOS": oos, "IS": {"pf": is_pf}, "Pilot_Recent": {"sum_r": pilot}}


D0 = _var(_v(pf=1.2, s=5.0, shs=2.0, lpf=1.1, lsr=3.0, dd=12.0), is_pf=1.3, pilot=1.0)


def test_defensive_gate_pass_and_fail_closed():
    ok = defensive_gate(_var(_v()), D0)
    assert ok["verdict"] == "GO" and ok["failed_checks"] == []
    bad_pf = defensive_gate(_var(_v(pf=1.1)), D0)
    assert bad_pf["verdict"] == "NO-GO" and "oos_pf_gt_d0" in bad_pf["failed_checks"]
    bad_long = defensive_gate(_var(_v(lsr=1.9)), D0)  # 3.0 - 1.9 = 1.1 > 1.0
    assert bad_long["verdict"] == "NO-GO" and "oos_long_sum_r_ge_d0_m1" in bad_long["failed_checks"]
    edge = defensive_gate(_var(_v(lsr=2.0)), D0)  # exactly -1.0 allowed
    assert edge["checks"]["oos_long_sum_r_ge_d0_m1"] is True
    tie = defensive_gate(_var(_v(pf=1.2)), D0)  # tie on pf is not an improvement
    assert tie["verdict"] == "NO-GO"


# ---------------- 2b. ml gate ----------------
def _pc(skew=1.5, act=0.2, ece=0.05):
    return {"ece": ece, "by_threshold": {"0.55": {"skew_ratio": skew, "active_rate": act}}}


def _pf(act=0.2):
    return {"by_threshold": {"0.55": {"skew_ratio": 1.0, "active_rate": act}}}


def _ml(v=None, pc=None, pfull=None, wf=None):
    v = v or _var(_v(pf=1.4, s=8.0, dd=9.0))
    return ml_gate(v, D0, 0.55, pc or _pc(), pfull or _pf(), wf or {"positive_folds": 3})


def test_ml_gate_pass_and_fail_closed():
    assert _ml()["verdict"] == "GO"
    z = _ml(pfull=_pf(act=0.0))
    assert z["verdict"] == "NO-GO" and "active_rate_full_bundle_in_1_45pct" in z["failed_checks"]
    w = _ml(wf={"positive_folds": 1})
    assert w["verdict"] == "NO-GO" and w["failed_checks"] == ["wf_ge_2of3_positive"]
    assert _ml(wf={"positive_folds": 2})["verdict"] == "GO"
    assert _ml(pc=_pc(skew=2.6))["verdict"] == "NO-GO"
    assert _ml(pc=_pc(ece=0.13))["verdict"] == "NO-GO"
    assert _ml(v=_var(_v(pf=1.04, s=8.0, dd=9.0)))["verdict"] == "NO-GO"
    assert _ml(v=_var(_v(pf=1.4, s=-1.0, dd=9.0)))["verdict"] == "NO-GO"
    assert _ml(v=_var(_v(pf=1.4, s=8.0, dd=13.0)))["verdict"] == "NO-GO"


# ---------------- 2c. risk/scalp gates ----------------
def _w(pf=1.0, s=0.0, dd=5.0, nv=0, vpf=0.0, nl=5, ns=5):
    base = {"n_trades": 20, "pf": pf, "sum_r": s, "max_dd_pct": dd, "n_long": nl, "n_short": ns}
    w = {k: dict(base) for k in ("RS0_CURRENT", "RS1_NO_PROXIMITY_VETO", "RS2_SCALP_BREAKOUT_EXEMPT", "RS3_ATR_SCALED_010")}
    w["VETOED_ONLY_RS0_blocked"] = {"n_trades": nv, "pf": vpf}
    return w


def _improved(nv, vpf=1.5):
    w = _w(nv=nv, vpf=vpf)
    w["RS1_NO_PROXIMITY_VETO"] = dict(w["RS0_CURRENT"], pf=1.5, sum_r=4.0)
    return w


def _c2(n=12, avg=0.3):
    sim = {"n": n, "n_scored": n, "avg_r4h": avg, "r4h_pos_share": 0.6}
    return {"simulations": {"A_guard_n_lt_12": {"unblocked": sim}, "B_scalp_exempt_technical": {"unblocked": {}}}, "by_nsamples_bucket": {}}


def _sc(s0, s1=None):
    return {"windows": {"W": {"M": {"S0": s0, "S1": s1 if s1 is not None else s0, "proba": {"skew_ratio": 1.0}}}}}


def test_imp_requires_strict_pf_and_sum_r_improvement():
    w = _improved(nv=12)
    assert _imp(w) == {"RS1_NO_PROXIMITY_VETO": True, "RS2_SCALP_BREAKOUT_EXEMPT": False, "RS3_ATR_SCALED_010": False}
    w["RS1_NO_PROXIMITY_VETO"]["max_dd_pct"] = 5.0 + 1.6  # dd blow-out rejects
    assert _imp(w)["RS1_NO_PROXIMITY_VETO"] is False


def test_track_b_scalp_needs_10_vetoed():
    dr = {"windows": {"OOS_2025_2026": _w()}}
    assert gates(dr, _sc(_improved(nv=9)), _c2())["track_b_scalp"]["verdict"] == "NO-GO"
    assert gates(dr, _sc(_w(nv=0)), _c2())["track_b_scalp"]["verdict"] == "NO-GO"
    assert gates(dr, _sc(_improved(nv=10)), _c2())["track_b_scalp"]["verdict"] == "GO"
    assert gates({"windows": {"OOS_2025_2026": _improved(nv=9)}}, _sc(_w()), _c2())["track_b_directional"]["verdict"] == "NO-GO"


def test_track_c1_rejects_identical_ties():
    dr = {"windows": {"OOS_2025_2026": _w()}}
    g = gates(dr, _sc(_improved(nv=12)), _c2())["track_c1"]
    assert g["mechanical_verdict_ge_rules"] == "GO" and g["n_windows_S1_identical_to_S0"] == 1
    assert g["verdict"] == "NO-GO"
    s1 = copy.deepcopy(_improved(nv=12)); s1["RS0_CURRENT"]["pf"] = 1.1
    g2 = gates(dr, _sc(_improved(nv=12), s1), _c2())["track_c1"]
    assert g2["verdict"] == "GO" and g2["n_windows_S1_identical_to_S0"] == 0


@pytest.mark.parametrize("n,avg,exp", [(12, 0.3, "GO"), (10, 0.3, "GO"), (9, 0.3, "NO-GO"), (12, 0.0, "NO-GO"), (12, -0.2, "NO-GO"), (12, None, "NO-GO")])
def test_track_c2(n, avg, exp):
    dr = {"windows": {"OOS_2025_2026": _w()}}
    assert gates(dr, _sc(_w()), _c2(n, avg))["track_c2"]["verdict"] == exp


# ---------------- 3. report & line-count integrity ----------------
@pytest.mark.parametrize("path", [DIR_PY, RISK_PY])
def test_script_line_cap(path):
    assert len(_src(path).splitlines()) <= 480


def _walk(o):
    if isinstance(o, dict):
        for k, v in o.items():
            yield k, v
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v)


def _load(path):
    assert os.path.isfile(path)
    bad = []
    d = json.loads(_src(path), parse_constant=lambda c: bad.append(c))
    assert not bad, f"NaN/Inf literals: {bad}"
    for _, v in _walk(d):
        assert not (isinstance(v, float) and not math.isfinite(v))
    return d


def test_reports_clean_lookahead_and_verdict_consistency():
    dd, rr = _load(DIR_JSON), _load(RISK_JSON)
    for d in (dd, rr):
        flags = [v for k, v in _walk(d) if k == "zero_lookahead_verified"]
        assert flags and all(f is True for f in flags)
    g = dd["gates"]
    for name, v in dd["summary_verdicts"].items():
        assert v == g[name]["verdict"]
    for name in ("A1_SELL_GUARD_ONLY", "A2_NO_BULLTRAP_SYMMETRIC"):
        assert (g[name]["verdict"] == "GO") == (not g[name]["failed_checks"]) == all(g[name]["checks"].values())
    ml = g["ML1H_DECOUPLED"]
    assert (ml["verdict"] == "GO") == bool(ml["passing_variants"])
    for pv in ml["per_variant"].values():
        assert (pv["verdict"] == "GO") == all(pv["checks"].values())
    rg = rr["gates"]
    assert {k: v["verdict"] for k, v in rg.items()} == {k: "NO-GO" for k in ("track_b_directional", "track_b_scalp", "track_c1", "track_c2")}
    assert rg["track_b_directional"]["vetoed_subset_ok"] is False
    assert all(not p["vetoed_subset_ok"] for p in rg["track_b_scalp"]["per_window_model"].values())
    assert rr["metadata"]["read_only_db"] is True and rr["metadata"]["trial_log_appended"] is False
