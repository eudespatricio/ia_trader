"""Independent QA & Performance test suite for IA Trader dashboard optimizations."""

from __future__ import annotations

import datetime
import json
import os
import re
import socket
import sqlite3
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List

import pytest

# Prepend Playwright local shared libs if present (mirrors tests/ui/conftest.py)
_LOCAL_LIBS = os.path.expanduser("~/.cache/pwlibs/usr/lib/x86_64-linux-gnu")
if os.path.isdir(_LOCAL_LIBS):
    os.environ["LD_LIBRARY_PATH"] = _LOCAL_LIBS + ":" + os.environ.get("LD_LIBRARY_PATH", "")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

REAL_DB_PATH = os.path.join(ROOT, "datasets", "market_cache.db")
DASHBOARD_HTML_PATH = os.path.join(ROOT, "templates", "dashboard.html")

from performance_tracker import PerformanceTracker  # noqa: E402


def _utc_ms(year: int, month: int, day: int, hour: int = 15, minute: int = 0) -> int:
    dt = datetime.datetime(year, month, day, hour, minute, tzinfo=datetime.timezone.utc)
    return int(dt.timestamp() * 1000)


def _find_free_port(preferred: int = 5095) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])


def _backup_real_db_ro(dst_path: str) -> None:
    """Create an isolated snapshot of datasets/market_cache.db using SQLite mode=ro backup."""
    src = sqlite3.connect(f"file:{os.path.abspath(REAL_DB_PATH)}?mode=ro", uri=True, timeout=15.0)
    dst = sqlite3.connect(dst_path)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()


def _extract_js_function_body(html: str, fn_name: str) -> str:
    m = re.search(rf"function\s+{re.escape(fn_name)}\s*\([^)]*\)\s*\{{", html)
    assert m is not None, f"Function {fn_name} not found in templates/dashboard.html"
    idx = m.end() - 1
    depth = 0
    in_str: str | None = None
    escaped = False
    for pos in range(idx, len(html)):
        ch = html[pos]
        if in_str is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in ("'", '"', "`"):
            in_str = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return html[m.start(): pos + 1]
    raise AssertionError(f"Unclosed brace for function {fn_name}")


@pytest.fixture(scope="session")
def real_db_snapshot(tmp_path_factory) -> str | None:
    if not os.path.exists(REAL_DB_PATH):
        return None
    tmp_dir = tmp_path_factory.mktemp("real_db_ro_snap")
    snap_path = str(tmp_dir / "market_cache_snapshot.db")
    _backup_real_db_ro(snap_path)
    return snap_path


@pytest.fixture(scope="session")
def ro_dashboard_server(tmp_path_factory, real_db_snapshot):
    if real_db_snapshot is None:
        pytest.skip("datasets/market_cache.db not present")

    tmp_dir = tmp_path_factory.mktemp("perf_srv")
    env_path = str(tmp_dir / ".env")
    with open(env_path, "w", encoding="utf-8") as f:
        f.write("DEFAULT_SYMBOL=BTCUSDT\n")

    port = _find_free_port(5095)
    base_url = f"http://127.0.0.1:{port}"
    micro_absent = str(tmp_dir / "micro_absent.db")

    server_code = (
        "import os, sys\n"
        f"sys.path.insert(0, {ROOT!r})\n"
        "import flask_interface as fi\n"
        f"fi.DB_PATH = {real_db_snapshot!r}\n"
        f"fi.ENV_FILE_PATH = {env_path!r}\n"
        f"fi.MICRO_DB_PATH = {micro_absent!r}\n"
        f"fi.app.run(host='127.0.0.1', port={port}, debug=False, threaded=True)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", server_code],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(base_url + "/health", timeout=1)
                break
            except Exception:
                time.sleep(0.3)
        else:
            out = proc.stdout.read().decode(errors="replace") if proc.stdout else ""
            proc.kill()
            raise RuntimeError(f"RO dashboard test server failed to start on {base_url}: {out}")
        yield {"url": base_url, "db": real_db_snapshot}
    finally:
        proc.terminate()
        try:
            proc.wait(5)
        except Exception:
            proc.kill()


@pytest.fixture(scope="session")
def pw_browser():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            yield browser
        finally:
            browser.close()


@pytest.fixture
def open_dashboard(pw_browser, ro_dashboard_server):
    contexts = []

    def _open(viewport=(1366, 768)):
        ctx = pw_browser.new_context(viewport={"width": viewport[0], "height": viewport[1]})
        contexts.append(ctx)
        page = ctx.new_page()
        console_errors: List[str] = []
        page_errors: List[str] = []
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: page_errors.append(str(e)))
        page.goto(ro_dashboard_server["url"] + "/", wait_until="load")
        page.wait_for_selector("#chartLoader.hidden", state="attached", timeout=25000)
        page.wait_for_function(
            "() => document.querySelectorAll('#tvChartMount canvas, #chartContainer .trace').length > 0",
            timeout=25000,
        )
        page.wait_for_timeout(400)
        return page, console_errors, page_errors

    yield _open
    for c in contexts:
        c.close()


def _measure_raf_cadence(page, duration_ms: int = 1000) -> Dict[str, float]:
    return page.evaluate(
        """async (dur) => {
            return await new Promise((resolve) => {
                const deltas = [];
                let prev = null;
                const start = performance.now();
                function step(now) {
                    if (prev !== null) deltas.push(now - prev);
                    prev = now;
                    if (now - start >= dur && deltas.length >= 25) {
                        const sorted = [...deltas].sort((a, b) => a - b);
                        const avgMs = deltas.reduce((a, b) => a + b, 0) / deltas.length;
                        const p95Idx = Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95));
                        const p95Ms = sorted[p95Idx];
                        resolve({
                            frames: deltas.length,
                            avgMs: avgMs,
                            p95Ms: p95Ms,
                            fps: 1000.0 / avgMs,
                        });
                        return;
                    }
                    requestAnimationFrame(step);
                }
                requestAnimationFrame(step);
            });
        }""",
        duration_ms,
    )


# =====================================================================
# 1. CSS & Compositing checks
# =====================================================================

def test_css_no_backdrop_filter_on_live_dashboard(open_dashboard):
    page, console_errors, page_errors = open_dashboard((1366, 768))
    styles = page.evaluate("""() => {
        const getBf = (el) => {
            if (!el) return null;
            const cs = getComputedStyle(el);
            return cs.backdropFilter || cs.webkitBackdropFilter || "none";
        };
        const glassEls = Array.from(document.querySelectorAll(".glass-panel"));
        return {
            glassCount: glassEls.length,
            glassFilters: glassEls.map(getBf),
            tvChartHud: getBf(document.getElementById("tvChartHud")),
            header: getBf(document.querySelector("header")),
        };
    }""")
    assert styles["glassCount"] > 0
    assert all(bf == "none" for bf in styles["glassFilters"]), f"Unexpected .glass-panel backdropFilter: {styles['glassFilters']}"
    assert styles["tvChartHud"] == "none", f"Unexpected #tvChartHud backdropFilter: {styles['tvChartHud']}"
    assert styles["header"] == "none", f"Unexpected <header> backdropFilter: {styles['header']}"
    assert console_errors == []
    assert page_errors == []


# =====================================================================
# 2. Chromium Live FPS & Neural Brain Animation checks
# =====================================================================

def _strip_js_comments(src: str) -> str:
    pattern = re.compile(
        r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|`(?:\\.|[^`\\])*`)|//[^\n]*|/\*[\s\S]*?\*/'
    )
    return pattern.sub(lambda m: m.group(1) if m.group(1) is not None else "", src)


def test_neural_brain_static_no_layout_thrash_or_shadow_blur():
    with open(DASHBOARD_HTML_PATH, "r", encoding="utf-8") as f:
        html = f.read()
    draw_body = _strip_js_comments(_extract_js_function_body(html, "drawBrainFrame"))
    loop_body = _strip_js_comments(_extract_js_function_body(html, "startNeuralBrainLoop"))
    for fn_name, body in (("drawBrainFrame", draw_body), ("startNeuralBrainLoop", loop_body)):
        assert "getBoundingClientRect" not in body, f"{fn_name} must not call getBoundingClientRect"
        assert "shadowBlur" not in body, f"{fn_name} must not use shadowBlur"


def test_neural_brain_fps_viewport_toggle_and_tabs(open_dashboard):
    page, console_errors, page_errors = open_dashboard((1366, 768))

    # Top of page: #neuralBrainCanvas is out of viewport -> brainAnimFrame === null
    page.evaluate("window.scrollTo(0, 0)")
    page.wait_for_function("() => brainAnimFrame === null", timeout=5000)
    top_cadence = _measure_raf_cadence(page, 1000)
    print(f"[PERF] top_cadence={top_cadence}")
    assert top_cadence["avgMs"] <= 20.5, f"Top-of-page rAF too slow: {top_cadence}"

    # Scroll #neuralBrainCanvas into view -> brainAnimFrame !== null and >= 50 FPS
    brain_canvas = page.locator("#neuralBrainCanvas")
    brain_canvas.scroll_into_view_if_needed()
    page.wait_for_function("() => brainAnimFrame !== null", timeout=5000)

    # Runtime spy: verify drawBrainFrame/startNeuralBrainLoop do not call getBoundingClientRect or set shadowBlur > 0
    page.evaluate("""() => {
        window.__qaGbrCount = 0;
        window.__qaShadowBlurCount = 0;
        const canvas = document.getElementById("neuralBrainCanvas");
        window.__origCanvasGbr = canvas.getBoundingClientRect.bind(canvas);
        canvas.getBoundingClientRect = function() {
            window.__qaGbrCount += 1;
            return window.__origCanvasGbr();
        };
        const desc = Object.getOwnPropertyDescriptor(CanvasRenderingContext2D.prototype, "shadowBlur");
        window.__origShadowDesc = desc;
        if (desc && desc.set) {
            Object.defineProperty(CanvasRenderingContext2D.prototype, "shadowBlur", {
                configurable: true,
                get: desc.get,
                set(v) {
                    if (Number(v) > 0) window.__qaShadowBlurCount += 1;
                    return desc.set.call(this, v);
                }
            });
        }
    }""")
    try:
        brain_cadence = _measure_raf_cadence(page, 1000)
        spy_counts = page.evaluate("() => ({ gbr: window.__qaGbrCount, sb: window.__qaShadowBlurCount })")
    finally:
        page.evaluate("""() => {
            const canvas = document.getElementById("neuralBrainCanvas");
            if (canvas && window.__origCanvasGbr) {
                canvas.getBoundingClientRect = window.__origCanvasGbr;
            }
            if (window.__origShadowDesc) {
                Object.defineProperty(CanvasRenderingContext2D.prototype, "shadowBlur", window.__origShadowDesc);
            }
        }""")

    print(f"[PERF] brain_cadence={brain_cadence} spy={spy_counts}")
    assert spy_counts["gbr"] == 0, f"getBoundingClientRect called {spy_counts['gbr']} times during rAF brain loop"
    assert spy_counts["sb"] == 0, f"shadowBlur > 0 set {spy_counts['sb']} times during rAF brain loop"
    assert brain_cadence["avgMs"] <= 20.5, f"Brain-in-view avgMs too high: {brain_cadence}"
    assert brain_cadence["p95Ms"] <= 26.0, f"Brain-in-view p95Ms too high: {brain_cadence}"

    # Toggle pause via #btnToggleBrainAnim
    toggle_btn = page.locator("#btnToggleBrainAnim")
    toggle_btn.click()
    page.wait_for_function("() => brainAnimFrame === null", timeout=5000)
    assert page.evaluate("() => localStorage.getItem('ia_trader_brain_anim')") == "paused"
    assert toggle_btn.inner_text().strip() == "Animar"

    # While paused: updateNeuralBrain(...) + hover updates node state & #brainTooltip
    page.evaluate("""() => {
        updateNeuralBrain(
            [{ id: "technical", bias: "BULLISH", confidence: 88, summary: "QA paused live signal" }],
            { direction: "BUY", confidence: 86, summary: "QA paused consensus" }
        );
    }""")
    node_state = page.evaluate("""() => {
        const tech = brainNodes.find(n => n.id === "technical");
        const core = brainNodes.find(n => n.id === "consensus");
        return { techBias: tech.bias, techConf: tech.conf, coreBias: core.bias, coreConf: core.conf };
    }""")
    assert node_state == {"techBias": "BULLISH", "techConf": 88, "coreBias": "BUY", "coreConf": 86}

    box = brain_canvas.bounding_box()
    assert box is not None
    # Hover over consensus core node (rx=0.50, ry=0.44)
    page.mouse.move(box["x"] + box["width"] * 0.50, box["y"] + box["height"] * 0.44)
    page.wait_for_function(
        "() => !document.getElementById('brainTooltip').classList.contains('hidden')",
        timeout=5000,
    )
    tooltip_info = page.evaluate("""() => ({
        title: document.getElementById('brainTooltipTitle').textContent,
        bias: document.getElementById('brainTooltipBias').textContent,
        desc: document.getElementById('brainTooltipDesc').textContent,
    })""")
    assert "Deliberação Soberana" in tooltip_info["title"]
    assert "BUY" in tooltip_info["bias"] and "86%" in tooltip_info["bias"]
    assert "QA paused consensus" in tooltip_info["desc"]

    # Toggle play again
    toggle_btn.click()
    page.wait_for_function("() => brainAnimFrame !== null", timeout=5000)
    assert page.evaluate("() => localStorage.getItem('ia_trader_brain_anim')") == "playing"
    assert toggle_btn.inner_text().strip() == "Pausar"

    # Switch to #tabNavEvolution -> brainAnimFrame === null
    page.locator("#tabNavEvolution").click()
    page.wait_for_function("() => brainAnimFrame === null", timeout=5000)

    # Switch back to #tabNavTrading and keep brain in view -> brainAnimFrame resumes
    page.locator("#tabNavTrading").click()
    brain_canvas.scroll_into_view_if_needed()
    page.wait_for_function("() => brainAnimFrame !== null", timeout=5000)

    assert console_errors == []
    assert page_errors == []


# =====================================================================
# 3. Chart HUD, Anti-DOM-Thrashing & Responsive Layout checks
# =====================================================================

def test_chart_hud_no_childlist_mutations_on_mousemove(open_dashboard):
    page, console_errors, page_errors = open_dashboard((1366, 768))
    has_tv = page.evaluate("() => Boolean(window._tvChartInstance)")
    assert has_tv, "Expected window._tvChartInstance to be active"

    # Trigger initial HUD render and settle rAF before attaching observer
    page.evaluate("""() => {
        const ind = document.getElementById("tvHudRowIndicators");
        window.__tvHudChildMutations = 0;
        window.__tvHudObserver = new MutationObserver((mutations) => {
            for (const m of mutations) {
                if (m.type === "childList") window.__tvHudChildMutations += 1;
            }
        });
        window.__tvHudObserver.observe(ind, { childList: true });
    }""")

    box = page.locator("#chartContainer").bounding_box()
    assert box is not None and box["width"] > 100 and box["height"] > 100

    for i in range(60):
        frac = 0.15 + (0.70 * i / 59.0)
        x = box["x"] + box["width"] * frac
        y = box["y"] + box["height"] * (0.45 + 0.05 * ((i % 3) - 1))
        page.mouse.move(x, y)

    # Flush pending rAF HUD coalescing
    page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
    mut_count = page.evaluate("""() => {
        if (window.__tvHudObserver) window.__tvHudObserver.disconnect();
        return window.__tvHudChildMutations;
    }""")
    assert mut_count == 0, f"Detected {mut_count} childList mutations on #tvHudRowIndicators during 60 mousemoves"
    assert console_errors == [], f"Console errors: {console_errors}"
    assert page_errors == [], f"Page errors: {page_errors}"


def test_evolution_charts_use_plotly_react_not_newplot(open_dashboard):
    with open(DASHBOARD_HTML_PATH, "r", encoding="utf-8") as f:
        html = f.read()

    fn_names = [
        "renderEvolutionEquityChart",
        "renderEvolutionMetricsChart",
        "renderEvolutionRollingChart",
        "renderEvolutionStrategyChart",
    ]
    for fn in fn_names:
        body = _extract_js_function_body(html, fn)
        assert "Plotly.react(" in body, f"{fn} should use Plotly.react"
        assert "Plotly.newPlot" not in body, f"{fn} must not use Plotly.newPlot"

    page, console_errors, page_errors = open_dashboard((1366, 768))
    runtime_check = page.evaluate("""(names) => {
        return names.map(n => {
            const fn = window[n];
            const src = fn ? fn.toString() : "";
            return {
                name: n,
                exists: typeof fn === "function",
                hasReact: src.includes("Plotly.react"),
                hasNewPlot: src.includes("Plotly.newPlot"),
            };
        });
    }""", fn_names)
    for item in runtime_check:
        assert item["exists"], f"{item['name']} missing on window"
        assert item["hasReact"], f"{item['name']} missing Plotly.react at runtime"
        assert not item["hasNewPlot"], f"{item['name']} still calls Plotly.newPlot at runtime"
    assert console_errors == []
    assert page_errors == []


@pytest.mark.parametrize("viewport", [(1366, 768), (390, 844)])
def test_zero_horizontal_overflow_and_toggle_visible(open_dashboard, viewport):
    page, console_errors, page_errors = open_dashboard(viewport)
    overflow = page.evaluate("""() => ({
        scrollWidth: document.documentElement.scrollWidth,
        innerWidth: window.innerWidth,
    })""")
    assert overflow["scrollWidth"] <= overflow["innerWidth"], (
        f"Horizontal overflow at {viewport}: scrollWidth={overflow['scrollWidth']} > innerWidth={overflow['innerWidth']}"
    )
    btn = page.locator("#btnToggleBrainAnim")
    btn.scroll_into_view_if_needed()
    assert btn.is_visible()
    bbox = btn.bounding_box()
    assert bbox is not None and bbox["width"] > 0 and bbox["height"] > 0
    assert bbox["x"] + bbox["width"] <= viewport[0] + 1, f"#btnToggleBrainAnim clipped horizontally at {viewport}: {bbox}"
    assert console_errors == []
    assert page_errors == []


# =====================================================================
# 4. Backend Performance & Numerical Parity
# =====================================================================

def test_stitch_portfolio_series_tuple_vs_dict_parity():
    t0 = _utc_ms(2026, 11, 10, 12, 0)
    t1 = _utc_ms(2026, 11, 10, 14, 0)
    t2 = _utc_ms(2026, 11, 10, 16, 0)
    t3 = _utc_ms(2026, 11, 12, 10, 0)  # capital reset back to ~10k
    t4 = _utc_ms(2026, 11, 12, 12, 0)

    tuple_rows = [
        (t0, 10000.0, 10000.0, 0.0),
        (t1, 10850.5, 10850.5, 850.5),
        (t2, 10400.25, 10400.25, 400.25),
        (t3, 10000.0, 10000.0, 0.0),
        (t4, 10300.0, 10300.0, 300.0),
    ]
    dict_rows = [
        {"timestamp": ts, "equity": eq, "balance": bal, "realized_pnl_cum": rcum}
        for ts, eq, bal, rcum in tuple_rows
    ]

    ser_t, res_t = PerformanceTracker._stitch_portfolio_series(tuple_rows, 10000.0)
    ser_d, res_d = PerformanceTracker._stitch_portfolio_series(dict_rows, 10000.0)

    assert ser_t == ser_d
    assert res_t == res_d
    assert len(res_t) == 1
    assert res_t[0]["ts"] == t3
    assert res_t[0]["offset_applied"] == 400.25

    expected_keys = ("ts", "dt", "date", "adj_equity", "raw_equity", "cum_pnl", "dd_pct")
    for pt_t, pt_d in zip(ser_t, ser_d):
        for k in expected_keys:
            assert pt_t[k] == pt_d[k]

    # Verify stitched continuity at reset point t3 and post-reset t4
    assert ser_t[3]["raw_equity"] == 10000.0
    assert ser_t[3]["adj_equity"] == 10400.25
    assert ser_t[3]["cum_pnl"] == 400.25
    assert ser_t[4]["adj_equity"] == 10700.25
    assert ser_t[4]["cum_pnl"] == 700.25
    # Peak was 10850.5, so dd at t4 = (10850.5 - 10700.25) / 10850.5 * 100
    assert ser_t[4]["dd_pct"] == round((10850.5 - 10700.25) / 10850.5 * 100.0, 2)


def test_compute_evolution_from_synthetic_db(tmp_path):
    db_path = str(tmp_path / "synthetic_evo.db")
    con = sqlite3.connect(db_path)
    try:
        con.executescript("""
            CREATE TABLE paper_portfolio (
                timestamp INTEGER, equity REAL, balance REAL, margin_used REAL,
                unrealized_pnl REAL, realized_pnl_cum REAL, total_fees_paid REAL, open_positions_count INTEGER
            );
            CREATE TABLE paper_positions (
                position_id TEXT PRIMARY KEY, symbol TEXT, side TEXT, entry_price REAL,
                current_price REAL, quantity REAL, notional REAL, strategy_type TEXT, status TEXT
            );
            CREATE TABLE paper_trades (
                trade_id TEXT, position_id TEXT, symbol TEXT, action TEXT, price REAL,
                quantity REAL, fee REAL, pnl REAL, timestamp INTEGER, rationale TEXT
            );
            CREATE TABLE agent_learning_memory (
                decision_id TEXT, timestamp INTEGER, symbol TEXT, regime TEXT,
                consensus_direction TEXT, consensus_confidence REAL, agent_signals_json TEXT,
                outcome TEXT, realized_pnl REAL, position_id TEXT
            );
        """)

        # Dates across multiple weeks & patches:
        # 2026-11-04 (W03, S2_PATCH), 2026-11-12 (W04, S3_PATCH), 2026-11-17 (W05, S4_2_PATCH), 2026-11-22 (W05/W06, S5_PATCH)
        t_s2 = _utc_ms(2026, 11, 4, 15, 0)
        t_s2_c = _utc_ms(2026, 11, 4, 16, 0)
        t_s3 = _utc_ms(2026, 11, 12, 15, 0)
        t_s3_c = _utc_ms(2026, 11, 12, 17, 0)
        t_reset = _utc_ms(2026, 11, 17, 14, 0)
        t_s4 = _utc_ms(2026, 11, 17, 15, 0)
        t_s4_c = _utc_ms(2026, 11, 17, 16, 0)
        t_s5 = _utc_ms(2026, 11, 22, 15, 0)
        t_s5_c = _utc_ms(2026, 11, 22, 16, 0)

        con.executemany(
            "INSERT INTO paper_portfolio VALUES (?,?,?,?,?,?,?,?)",
            [
                (t_s2, 10000.0, 10000.0, 0.0, 0.0, 0.0, 0.0, 0),
                (t_s2_c, 10200.0, 10200.0, 0.0, 0.0, 200.0, 2.0, 0),
                (t_s3_c, 10050.0, 10050.0, 0.0, 0.0, 50.0, 4.0, 0),
                (t_reset, 10000.0, 10000.0, 0.0, 0.0, 0.0, 0.0, 0),
                (t_s4_c, 10300.0, 10300.0, 0.0, 0.0, 300.0, 2.0, 0),
                (t_s5_c, 10450.0, 10450.0, 0.0, 0.0, 450.0, 4.0, 0),
            ],
        )
        con.executemany(
            "INSERT INTO paper_positions VALUES (?,?,?,?,?,?,?,?,?)",
            [
                ("p1", "BTCUSDT", "LONG", 70000.0, 71000.0, 0.2, 14000.0, "SCALP", "CLOSED"),
                ("p2", "ETHUSDT", "SHORT", 3000.0, 3050.0, 3.0, 9000.0, "DIRECTIONAL", "CLOSED"),
                ("p3", "BTCUSDT", "LONG", 71000.0, 72500.0, 0.2, 14200.0, "SCALP", "CLOSED"),
                ("p4", "SOLUSDT", "LONG", 200.0, 215.0, 10.0, 2000.0, "SWING_4H", "CLOSED"),
            ],
        )
        con.executemany(
            "INSERT INTO paper_trades VALUES (?,?,?,?,?,?,?,?,?,?)",
            [
                ("t1o", "p1", "BTCUSDT", "OPEN_SCALP_LONG", 70000.0, 0.2, 1.0, 0.0, t_s2, "open"),
                ("t1c", "p1", "BTCUSDT", "CLOSE_TAKE_PROFIT", 71000.0, 0.2, 1.0, 201.0, t_s2_c, "tp"),
                ("t2o", "p2", "ETHUSDT", "OPEN_DIRECTIONAL_SHORT", 3000.0, 3.0, 1.0, 0.0, t_s3, "open"),
                ("t2c", "p2", "ETHUSDT", "STOP_LOSS", 3050.0, 3.0, 1.0, -149.0, t_s3_c, "sl"),
                ("t3o", "p3", "BTCUSDT", "OPEN_SCALP_LONG", 71000.0, 0.2, 1.0, 0.0, t_s4, "open"),
                ("t3c", "p3", "BTCUSDT", "CLOSE_TAKE_PROFIT", 72500.0, 0.2, 1.0, 301.0, t_s4_c, "tp"),
                ("t4o", "p4", "SOLUSDT", "OPEN_SWING_4H_LONG", 200.0, 10.0, 1.0, 0.0, t_s5, "open"),
                ("t4c", "p4", "SOLUSDT", "CLOSE_TAKE_PROFIT", 215.0, 10.0, 1.0, 151.0, t_s5_c, "tp"),
            ],
        )
        sigs_buy = json.dumps([
            {"agent_name": "TechnicalAgent", "direction": "BUY"},
            {"agent_name": "MacroAgent", "direction": "SELL"},
        ])
        sigs_sell = json.dumps([
            {"agent_name": "TechnicalAgent", "direction": "SELL"},
            {"agent_name": "MacroAgent", "direction": "BUY"},
        ])
        con.executemany(
            "INSERT INTO agent_learning_memory VALUES (?,?,?,?,?,?,?,?,?,?)",
            [
                ("d1", t_s2_c, "BTCUSDT", "BULL_TREND", "BUY", 0.72, sigs_buy, "WIN", 200.0, "p1"),
                ("d2", t_s3_c, "ETHUSDT", "SIDEWAYS_RANGE", "SELL", 0.60, sigs_sell, "LOSS", -150.0, "p2"),
                ("d3", t_s4_c, "BTCUSDT", "BULL_TREND", "BUY", 0.80, sigs_buy, "WIN", 300.0, "p3"),
                ("d4", t_s5_c, "SOLUSDT", "BULL_TREND", "BUY", 0.76, sigs_buy, "WIN", 150.0, "p4"),
            ],
        )
        con.commit()
    finally:
        con.close()

    evo = PerformanceTracker(db_path=db_path, initial_capital=10000.0, read_only=True).compute_evolution_from_db()
    assert evo["has_data"] is True
    assert len(evo["resets"]) == 1
    assert len(evo["by_week"]) >= 3
    assert len(evo["by_patch"]) >= 3
    assert len(evo["by_day"]) == 4

    summary = evo["summary"]
    assert summary["total_trades"] == 4
    assert summary["winning_trades"] == 3
    assert summary["losing_trades"] == 1
    assert summary["accuracy_pct"] == 75.0
    assert summary["committee_accuracy_pct"] == 75.0
    assert summary["total_fees_usd"] == 8.0
    # Net trade sum: (201-1) + (-149-1) + (301-1) + (151-1) = 200 - 150 + 300 + 150 = 500
    assert summary["trade_sum_pnl_usd"] == 500.0
    # Stitched portfolio cum_pnl: 10050 -> reset to 10000 (+50 offset) -> 10450 + 50 - 10000 = 500
    assert summary["cum_pnl_usd"] == 500.0


def test_backend_benchmarks_real_db(real_db_snapshot, tmp_path):
    if real_db_snapshot is None:
        pytest.skip("datasets/market_cache.db not present")

    # 1. Cold compute_evolution_from_db() directly on real datasets/market_cache.db (strict mode=ro)
    t0 = time.perf_counter()
    evo_real = PerformanceTracker(db_path=REAL_DB_PATH, read_only=True).compute_evolution_from_db()
    cold_evo_ms = (time.perf_counter() - t0) * 1000.0
    assert evo_real["has_data"] is True
    assert cold_evo_ms < 1500.0, f"Cold compute_evolution_from_db took {cold_evo_ms:.1f} ms (>= 1500 ms)"

    # 2. Flask app.test_client() benchmarks against the isolated real-data snapshot
    import flask_interface as fi

    orig_db = fi.DB_PATH
    orig_env = fi.ENV_FILE_PATH
    orig_micro = fi.MICRO_DB_PATH
    tmp_env = str(tmp_path / ".env")
    with open(tmp_env, "w", encoding="utf-8") as f:
        f.write("DEFAULT_SYMBOL=BTCUSDT\n")

    try:
        fi.DB_PATH = real_db_snapshot
        fi.ENV_FILE_PATH = tmp_env
        fi.MICRO_DB_PATH = str(tmp_path / "micro_absent.db")
        with fi._PERF_CACHE_LOCK:
            fi._SQLITE_METRICS_CACHE = None
            fi._DELIB_CACHE.clear()
            fi._EVO_CACHE = None
            fi._CHART_STRUCTURE_CACHE.clear()

        client = fi.app.test_client()

        # Warm /api/status
        r1 = client.get("/api/status?symbol=BTCUSDT")
        assert r1.status_code == 200
        ts0 = time.perf_counter()
        r2 = client.get("/api/status?symbol=BTCUSDT")
        warm_status_ms = (time.perf_counter() - ts0) * 1000.0
        assert r2.status_code == 200
        assert warm_status_ms < 50.0, f"Warm /api/status took {warm_status_ms:.1f} ms (>= 50 ms)"

        # Warm /api/telemetry/evolution
        e1 = client.get("/api/telemetry/evolution")
        assert e1.status_code == 200
        te0 = time.perf_counter()
        e2 = client.get("/api/telemetry/evolution")
        warm_evo_ms = (time.perf_counter() - te0) * 1000.0
        assert e2.status_code == 200
        assert e2.get_json()["has_data"] is True
        assert warm_evo_ms < 50.0, f"Warm /api/telemetry/evolution took {warm_evo_ms:.1f} ms (>= 50 ms)"

        # Warm /api/chart/BTCUSDT/1h?limit=120
        c1 = client.get("/api/chart/BTCUSDT/1h?limit=120")
        assert c1.status_code == 200
        c1_json = c1.get_json()
        assert c1_json["count"] > 0

        # Verify _CHART_STRUCTURE_CACHE populated for BTCUSDT/1h
        with fi._PERF_CACHE_LOCK:
            has_struct_entry = any(
                k[1] == "BTCUSDT" and k[2] == "1h" for k in fi._CHART_STRUCTURE_CACHE.keys()
            )
        assert has_struct_entry, "Expected _CHART_STRUCTURE_CACHE to contain (BTCUSDT, 1h)"

        online_caches_warm = (
            "BTCUSDT" in fi._TICKER_CACHE
            and ("BTCUSDT", "1h") in fi._OPEN_CANDLE_CACHE
        )
        if not online_caches_warm:
            pytest.skip("Offline environment: external Binance/Bitget ticker & open-candle caches did not populate")

        tc0 = time.perf_counter()
        c2 = client.get("/api/chart/BTCUSDT/1h?limit=120")
        warm_chart_ms = (time.perf_counter() - tc0) * 1000.0
        assert c2.status_code == 200
        assert warm_chart_ms < 100.0, f"Warm /api/chart took {warm_chart_ms:.1f} ms (>= 100 ms)"
        print(
            f"[BENCH] cold_evo_ms={cold_evo_ms:.2f}, warm_status_ms={warm_status_ms:.2f}, "
            f"warm_evo_ms={warm_evo_ms:.2f}, warm_chart_ms={warm_chart_ms:.2f}"
        )
    finally:
        fi.DB_PATH = orig_db
        fi.ENV_FILE_PATH = orig_env
        fi.MICRO_DB_PATH = orig_micro
        with fi._PERF_CACHE_LOCK:
            fi._SQLITE_METRICS_CACHE = None
            fi._DELIB_CACHE.clear()
            fi._EVO_CACHE = None
            fi._CHART_STRUCTURE_CACHE.clear()
