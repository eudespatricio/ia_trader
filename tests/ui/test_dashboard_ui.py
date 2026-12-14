import json
import os

import pytest

from conftest import SHOT_DIR, VIEWPORTS, SEED_ENV

os.makedirs(SHOT_DIR, exist_ok=True)


def plot_data(p):
    return p.page.evaluate("""() => {
        const d = window._cachedChartData;
        if (window._tvChartInstance && d && d.tv_data && (d.tv_data.candles || []).length > 0) {
            const tv = d.tv_data;
            const ind = d.indicators || {};
            const tvInd = tv.indicators || {};
            const indSeries = window._tvIndicatorSeries || {};
            const badNums = (arr) => (arr || []).filter(v => typeof v === 'number' && !Number.isFinite(v)).length;
            const goodNums = (arr) => (arr || []).filter(v => typeof v === 'number' && Number.isFinite(v)).length;
            const candles = tv.candles || [];
            const vol = tv.volume || [];
            const out = [{
                type: 'candlestick',
                name: d.symbol || currentSymbol,
                n: candles.length,
                bad: candles.reduce((a, c) => a + [c.open, c.high, c.low, c.close].filter(v => typeof v !== 'number' || !Number.isFinite(v)).length, 0),
                numeric: candles.filter(c => typeof c.close === 'number' && Number.isFinite(c.close)).length
            }];
            if (vol.length > 0) {
                out.push({
                    type: 'bar',
                    name: 'Volume',
                    n: vol.length,
                    bad: vol.filter(c => typeof c.value !== 'number' || !Number.isFinite(c.value)).length,
                    numeric: vol.filter(c => typeof c.value === 'number' && Number.isFinite(c.value)).length
                });
            }
            const mapSpec = [
                ['sma20', 'SMA 20'],
                ['sma50', 'SMA 50'],
                ['ema9', 'EMA 9'],
                ['ema21', 'EMA 21'],
                ['bb_upper', 'BB Upper'],
                ['bb_lower', 'BB Lower']
            ];
            for (const [key, label] of mapSpec) {
                const s = indSeries[key];
                if (s && s.options().visible) {
                    const pts = tvInd[key] || [];
                    const raw = ind[key] || [];
                    out.push({
                        type: 'scatter',
                        name: label,
                        n: pts.length,
                        bad: badNums(raw) + pts.filter(c => typeof c.value !== 'number' || !Number.isFinite(c.value)).length,
                        numeric: pts.filter(c => typeof c.value === 'number' && Number.isFinite(c.value)).length
                    });
                }
            }
            if (activeIndicators && activeIndicators.rsi) {
                const rsiRaw = ind.rsi || [];
                out.push({
                    type: 'scatter',
                    name: 'RSI (14)',
                    n: rsiRaw.length,
                    bad: badNums(rsiRaw),
                    numeric: goodNums(rsiRaw)
                });
            }
            return out;
        }
        const el = document.getElementById('chartContainer');
        return (el.data || []).map(t => ({
            type: t.type, name: t.name,
            n: (t.x || []).length,
            bad: [t.y, t.open, t.high, t.low, t.close].filter(Boolean)
                  .reduce((a, arr) => a + arr.filter(v => typeof v === 'number' && !Number.isFinite(v)).length, 0),
            numeric: [t.y, t.close].filter(Boolean).reduce((a, arr) => a + arr.filter(v => typeof v === 'number' && Number.isFinite(v)).length, 0)
        }));
    }""")


def _empty_chart_payload(symbol: str, timeframe: str) -> str:
    return json.dumps({
        "symbol": symbol,
        "timeframe": timeframe,
        "count": 0,
        "message": f"Nenhum dado encontrado para {symbol} ({timeframe}) no cache.",
        "timestamps": [],
        "datetimes": [],
        "open": [],
        "high": [],
        "low": [],
        "close": [],
        "volume": [],
        "indicators": {
            "sma20": [], "sma50": [], "ema9": [], "ema21": [],
            "bb_upper": [], "bb_middle": [], "bb_lower": [], "rsi": [],
        },
        "tv_data": {"candles": [], "volume": [], "indicators": {}},
        "active_position": None,
        "summary": {
            "last_price": 0.0, "prev_price": 0.0, "change_pct": 0.0,
            "high_24h": 0.0, "low_24h": 0.0, "volume_sum": 0.0,
        },
    })


def wait_chart_reload(p, expect_fn="true"):
    p.page.wait_for_timeout(1200)
    p.page.wait_for_selector("#chartLoader.hidden", state="attached", timeout=10000)


# ----------------------------------------------------------------- saúde
def test_console_and_network_clean(make_page):
    p = make_page()
    p.page.wait_for_timeout(2500)
    assert p.page_errors == [], p.page_errors
    assert p.console_errors == [], p.console_errors
    assert p.failed == [], p.failed


def test_plotly_traces_valid(make_page):
    p = make_page()
    assert p.page.locator("#tvChartMount canvas").count() >= 1
    assert p.page.evaluate("Boolean(window._tvChartInstance)")
    traces = plot_data(p)
    by_type = {t["type"]: t for t in traces}
    assert "candlestick" in by_type and by_type["candlestick"]["n"] == 120
    assert "bar" in by_type and by_type["bar"]["n"] == 120
    names = [t["name"] for t in traces]
    assert "RSI (14)" in names and "Volume" in names
    for t in traces:
        assert t["bad"] == 0, f"NaN/Inf em {t['name']}"
    rsi = next(t for t in traces if t["name"] == "RSI (14)")
    assert rsi["numeric"] > 50
    vals = p.page.evaluate("(window._cachedChartData.indicators.rsi || []).filter(v => v !== null)")
    assert len(vals) > 50 and all(0 <= v <= 100 for v in vals)
    assert p.page.locator("#tickerLastPrice").inner_text() not in ("--", "NaN", "0.00")


def test_no_nan_text_anywhere(make_page):
    p = make_page()
    body = p.page.inner_text("body")
    assert "NaN" not in body and "undefined" not in body and "null" not in body.lower().replace("nullable", "")


def test_ticker_and_cards_populated(make_page):
    p = make_page()
    p.page.wait_for_function("document.getElementById('metricTotalCandles').innerText !== '--'")
    assert p.page.locator("#metricTotalCandles").inner_text() == "800"
    assert p.page.locator("#agentsGrid > div").count() == 7  # 6 do comitê + Tape (gate)
    assert p.page.locator("#connectorsList > div").count() in (6, 7)
    assert p.page.locator("#cacheTableBody tr").count() == 4


# ----------------------------------------------------------------- interação
def test_symbol_and_timeframe_switch(make_page):
    def empty_eth_4h(route):
        route.fulfill(status=200, content_type="application/json", body=_empty_chart_payload("ETHUSDT", "4h"))

    p = make_page(routes=[("**/api/chart/ETHUSDT/4h*", empty_eth_4h)])
    p.page.click("#btnSym_ETHUSDT")
    p.page.wait_for_function("window._cachedChartData && window._cachedChartData.symbol === 'ETHUSDT' && window._tvLastSymbolTf === 'ETHUSDT_1h'")
    assert "bg-cyan-600" in p.page.get_attribute("#btnSym_ETHUSDT", "class")
    assert "bg-cyan-600" not in p.page.get_attribute("#btnSym_BTCUSDT", "class")
    price = float(p.page.inner_text("#tickerLastPrice").replace(",", ""))
    assert 500 < price < 15000
    p.page.click("#btnTf_4h")  # ETH 4h inexistente -> estado vazio
    p.page.wait_for_function("document.getElementById('chartCandleCount').innerText.startsWith('0 ')")
    p.page.click("#btnSym_BTCUSDT")
    p.page.wait_for_function("window._cachedChartData && window._cachedChartData.symbol === 'BTCUSDT' && window._tvLastSymbolTf === 'BTCUSDT_4h'")
    assert "bg-cyan-600" in p.page.get_attribute("#btnTf_4h", "class")
    assert float(p.page.inner_text("#tickerLastPrice").replace(",", "")) > 30000
    p.page.click("#btnTf_15m")
    p.page.wait_for_function("window._cachedChartData && window._cachedChartData.timeframe === '15m' && window._tvLastSymbolTf === 'BTCUSDT_15m'")
    assert plot_data(p)[0]["n"] == 120
    assert p.console_errors == [] and p.page_errors == []


@pytest.mark.parametrize("btn,trace_names", [
    ("ema", ["EMA 9", "EMA 21"]),
    ("bb", ["BB Upper", "BB Lower"]),
])
def test_overlay_toggles_on_off(make_page, btn, trace_names):
    p = make_page()
    key = "ema9" if btn == "ema" else "bb_upper"

    def names():
        return [t["name"] for t in plot_data(p)]
    assert not set(trace_names) & set(names())
    p.page.click(f"#btnInd_{btn}")
    p.page.wait_for_function(f"window._tvIndicatorSeries && window._tvIndicatorSeries.{key}.options().visible === true")
    assert set(trace_names) <= set(names())
    assert all(t["bad"] == 0 for t in plot_data(p))
    p.page.click(f"#btnInd_{btn}")
    p.page.wait_for_function(f"window._tvIndicatorSeries && window._tvIndicatorSeries.{key}.options().visible === false")


def test_sma_and_rsi_toggle(make_page):
    p = make_page()
    p.page.click("#btnInd_rsi")
    p.page.wait_for_function("activeIndicators && activeIndicators.rsi === false")
    assert "RSI (14)" not in [t["name"] for t in plot_data(p)]
    assert plot_data(p)[0]["type"] == "candlestick"
    p.page.click("#btnInd_sma")
    p.page.wait_for_function("window._tvIndicatorSeries && window._tvIndicatorSeries.sma20.options().visible === false")
    assert "SMA 20" not in [t["name"] for t in plot_data(p)]
    p.page.click("#btnInd_rsi")
    p.page.click("#btnInd_sma")
    p.page.wait_for_function("activeIndicators.rsi === true && window._tvIndicatorSeries.sma20.options().visible === true")
    active_names = {t["name"] for t in plot_data(p)}
    assert {"RSI (14)", "SMA 20"} <= active_names
    assert p.console_errors == [] and p.page_errors == []


def test_auto_refresh_toggle(make_page):
    p = make_page()
    p.page.click("#btnAutoRefreshToggle")
    assert p.page.inner_text("#autoRefreshText") == "Pausado"
    p.page.click("#btnAutoRefreshToggle")
    assert "Auto" in p.page.inner_text("#autoRefreshText")


def test_manual_refresh_toast(make_page):
    p = make_page()
    p.page.click("#btnManualRefresh")
    p.page.wait_for_selector("#toastContainer >> text=atualizados", timeout=5000)


def test_auto_refresh_does_not_reset_zoom_or_flicker(make_page):
    """Auto-refresh periódico e reload silencioso preservam o zoom lógico do usuário no LightweightCharts."""
    p = make_page()
    p.page.evaluate("window._tvChartInstance.timeScale().setVisibleLogicalRange({ from: 10, to: 40 })")
    p.page.wait_for_timeout(6500)
    p.page.evaluate("loadChartData(true)")
    p.page.wait_for_timeout(800)
    rng = p.page.evaluate("window._tvChartInstance.timeScale().getVisibleLogicalRange()")
    assert rng and abs(rng["from"] - 10) < 1.5 and abs(rng["to"] - 40) < 1.5, f"zoom resetado pelo auto-refresh: {rng}"


# ----------------------------------------------------------------- modal
def open_modal(p):
    # espera a resposta de /api/config: evita corrida em que loadSettings sobrescreve campos preenchidos
    with p.page.expect_response(lambda r: "/api/config" in r.url and r.request.method == "GET"):
        p.page.click("text=Configurações & Chaves")
    p.page.wait_for_selector("#settingsModal.flex")
    p.page.wait_for_function("document.getElementById('hintBitgetKey').innerText.includes('Configurado')")
    p.page.wait_for_timeout(150)


def test_settings_modal_open_close_mask_save(make_page, server):
    p = make_page()
    open_modal(p)
    # mascaramento
    assert p.page.get_attribute("#inputBitgetKey", "type") == "password"
    val = p.page.input_value("#inputBitgetKey")
    assert "SECRETKEY" not in val and val.endswith("wxyz") and val.startswith("•")
    cfg = p.page.evaluate("fetch('/api/config').then(r=>r.text())")
    assert "abcd1234SECRETKEY" not in cfg and "secretvalue9876" not in cfg
    # Cancelar fecha
    p.page.click("text=Cancelar")
    p.page.wait_for_selector("#settingsModal.hidden", state="attached")
    # X fecha
    open_modal(p)
    p.page.click("#settingsModal button:has([data-lucide='x'], svg.lucide-x)")
    p.page.wait_for_selector("#settingsModal.hidden", state="attached")
    # salvar: chave nova + mantém mascarada
    open_modal(p)
    p.page.fill("#inputFredKey", "fredkey-TEST-5555")
    p.page.select_option("#selectDefaultTimeframe", "4h")
    p.page.click("#btnSaveSettings")
    p.page.wait_for_selector("#toastContainer >> text=sucesso", timeout=5000)
    p.page.wait_for_selector("#settingsModal.hidden", state="attached")
    env = open(server["env_path"], encoding="utf-8").read()
    assert "FRED_API_KEY=fredkey-TEST-5555" in env
    assert "DEFAULT_TIMEFRAME=4h" in env
    assert "BITGET_API_KEY=abcd1234SECRETKEYwxyz" in env, "chave mascarada não pode sobrescrever a real"
    assert "# comentario" in env
    assert "•" not in env
    # .env real do usuário intocado
    real = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".env")
    assert "fredkey-TEST-5555" not in open(real, encoding="utf-8").read()


def test_settings_modal_closes_with_escape(make_page):
    p = make_page()
    open_modal(p)
    p.page.keyboard.press("Escape")
    p.page.wait_for_timeout(300)
    assert "hidden" in p.page.get_attribute("#settingsModal", "class"), "Modal não fecha com ESC (acessibilidade)"


def test_settings_modal_closes_on_backdrop(make_page):
    p = make_page()
    open_modal(p)
    p.page.mouse.click(5, 5)
    p.page.wait_for_timeout(300)
    assert "hidden" in p.page.get_attribute("#settingsModal", "class"), "Modal não fecha clicando no backdrop"


def test_modal_fits_viewport_mobile(make_page):
    p = make_page(viewport=(390, 844))
    open_modal(p)
    box = p.page.evaluate("""() => { const r = document.querySelector('#settingsModal > div').getBoundingClientRect();
        return {l: r.left, r: r.right, t: r.top, b: r.bottom, w: innerWidth, h: innerHeight}; }""")
    assert box["l"] >= 0 and box["r"] <= box["w"] and box["t"] >= 0 and box["b"] <= box["h"]
    p.page.screenshot(path=os.path.join(SHOT_DIR, "modal_mobile_390x844.png"))


def test_limits_modal_lot_field_validation_and_mobile(make_page):
    p = make_page(viewport=(390, 844))
    p.page.evaluate("openLimitsModal()")
    p.page.wait_for_selector("#inputPaperLotUsd", state="visible")
    assert "máximo 5x" in p.page.inner_text("#leverageReadOnlyInfo")
    assert "A11" in p.page.inner_text("#pilotChangeWarning")
    assert p.page.locator("input[id*=everage]").count() == 0
    p.page.fill("#inputPaperLotUsd", "5")
    p.page.evaluate("document.getElementById('limitsForm').requestSubmit()")
    p.page.wait_for_timeout(300)
    assert "entre US$ 10 e US$ 1000" in p.page.inner_text("#errPaperLotUsd")
    over = p.page.evaluate("document.documentElement.scrollWidth > innerWidth")
    assert not over, "overflow horizontal com modal de limites aberto"
    box = p.page.evaluate("""() => { const r = document.querySelector('#limitsModal > div').getBoundingClientRect();
        return {l: r.left, r: r.right, w: innerWidth}; }""")
    assert box["l"] >= 0 and box["r"] <= box["w"]


def test_fmt_lev_margin_handles_missing(make_page):
    p = make_page()
    out = p.page.evaluate("[fmtLevMargin({}), fmtLevMargin({leverage: 3, margin: 100}), fmtLevMargin(null)]")
    assert out == ["— / —", "3x / $100.00", "— / —"]


# ----------------------------------------------------------------- estados vazios / erro
def test_empty_state_symbol_without_candles(make_page):
    def empty_sol(route):
        route.fulfill(status=200, content_type="application/json", body=_empty_chart_payload("SOLUSDT", "1h"))

    p = make_page(routes=[("**/api/chart/SOLUSDT/**", empty_sol)])
    p.page.click("#btnSym_SOLUSDT")
    p.page.wait_for_function("document.getElementById('chartCandleCount').innerText.startsWith('0 ')")
    p.page.wait_for_timeout(500)
    assert "hidden" in (p.page.get_attribute("#tvChartMount", "class") or "")
    title = p.page.text_content("#chartContainer .gtitle")
    assert title and "Sem velas" in title
    txt = p.page.inner_text("#tickerHigh") + p.page.inner_text("#tickerLow") + p.page.inner_text("#tickerLastPrice")
    assert "NaN" not in txt, f"Ticker mostra NaN no estado vazio: {txt!r}"
    p.page.screenshot(path=os.path.join(SHOT_DIR, "empty_state_sol.png"))
    assert p.page_errors == []


def test_api_500_handled_gracefully(make_page):
    def boom(route):
        route.fulfill(status=500, content_type="application/json", body=json.dumps({"error": "Erro de banco: x"}))
    p = make_page(wait_chart=False, routes=[("**/api/chart/**", boom)])
    p.page.wait_for_timeout(2500)
    body = p.page.inner_text("body")
    assert "undefined" not in body and "NaN" not in body, "UI mostra 'undefined'/'NaN' com API 500"
    # loader não pode ficar eterno
    assert "hidden" in p.page.get_attribute("#chartLoader", "class")
    # usuário deve ser informado do erro (toast/mensagem)
    assert any(w in body.lower() for w in ("erro", "falha", "indispon")), "Nenhuma mensagem de erro exibida ao usuário quando a API falha"


def test_api_offline_handled_gracefully(make_page):
    p = make_page(wait_chart=False, routes=[("**/api/**", lambda r: r.abort())])
    p.page.wait_for_timeout(2500)
    assert p.page_errors == [], p.page_errors
    assert "hidden" in p.page.get_attribute("#chartLoader", "class")
    body = p.page.inner_text("body")
    assert "undefined" not in body and "NaN" not in body
    assert any(w in body.lower() for w in ("erro", "falha", "indispon", "offline")), "Sem feedback visual de API fora do ar"
    p.page.screenshot(path=os.path.join(SHOT_DIR, "api_offline.png"), full_page=True)


def test_chart_api_rejects_bad_limit(server):
    import urllib.error
    import urllib.request
    try:
        urllib.request.urlopen(server["url"] + "/api/chart/BTCUSDT/1h?limit=abc")
        code = 200
    except urllib.error.HTTPError as e:
        code = e.code
    assert code == 400, f"limit inválido deveria retornar 400, retornou {code}"


def test_phase_panel_not_hardcoded_in_progress(make_page):
    """Fase 2 já foi homologada; deve constar como Homologado na tabela de fases."""
    p = make_page()
    if p.page.locator("#tabNavProject").count() > 0:
        p.page.locator("#tabNavProject").click()
    p.page.wait_for_function("document.getElementById('phasesTableBody') && document.getElementById('phasesTableBody').innerText.includes('Feature Engineering')")
    body = p.page.inner_text("body")
    assert "Feature Engineering" in body
    assert "Homologado" in body


def test_footer_port_matches_actual(make_page):
    p = make_page()
    footer = p.page.inner_text("footer")
    assert "5099" in footer or "5000" not in footer, "Rodapé exibe porta 5000 fixa (hardcoded) em vez da porta real"


# ----------------------------------------------------------------- responsividade
def overflow_info(page):
    return page.evaluate("""() => {
        const de = document.documentElement;
        const cut = [];
        document.querySelectorAll('main *, header *, footer *').forEach(e => {
            const r = e.getBoundingClientRect();
            if (r.width === 0 || r.height === 0) return;
            const cs = getComputedStyle(e);
            if (cs.display === 'none' || cs.visibility === 'hidden') return;
            if (r.right > innerWidth + 1 || r.left < -1) cut.push(e.tagName + '#' + e.id + '.' + String(e.className).slice(0, 50) + ' L' + Math.round(r.left) + ' R' + Math.round(r.right));
        });
        const btns = [...document.querySelectorAll('header button, main button')].filter(b => b.offsetWidth > 0);
        const overlaps = [];
        for (let i = 0; i < btns.length; i++) for (let j = i + 1; j < btns.length; j++) {
            const a = btns[i].getBoundingClientRect(), b = btns[j].getBoundingClientRect();
            const w = Math.min(a.right, b.right) - Math.max(a.left, b.left);
            const h = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
            if (w > 2 && h > 2) overlaps.push((btns[i].id || btns[i].innerText.trim()) + ' x ' + (btns[j].id || btns[j].innerText.trim()));
        }
        const textClipped = [...document.querySelectorAll('main span, main div, header span')].filter(e =>
            e.children.length === 0 && e.innerText && e.scrollWidth > e.clientWidth + 2 &&
            !['auto', 'scroll'].includes(getComputedStyle(e).overflowX) && getComputedStyle(e).textOverflow !== 'ellipsis' && getComputedStyle(e).overflowX === 'hidden'
        ).map(e => e.innerText.slice(0, 40));
        return {sw: de.scrollWidth, cw: de.clientWidth, cut: cut.slice(0, 10), overlaps, textClipped};
    }""")


@pytest.mark.parametrize("name", list(VIEWPORTS))
def test_responsive_viewport(make_page, name):
    w, h = VIEWPORTS[name]
    p = make_page(viewport=(w, h))
    p.page.wait_for_function("document.getElementById('agentsGrid').children.length > 0")
    p.page.wait_for_timeout(800)
    p.page.screenshot(path=os.path.join(SHOT_DIR, f"{name}.png"), full_page=True)
    p.page.screenshot(path=os.path.join(SHOT_DIR, f"{name}_fold.png"))
    info = overflow_info(p.page)
    assert info["sw"] <= info["cw"], f"overflow horizontal {info}"
    assert info["cut"] == [], f"elementos cortados fora do viewport: {info['cut']}"
    assert info["overlaps"] == [], f"botões sobrepostos: {info['overlaps']}"
    assert info["textClipped"] == [], f"texto cortado: {info['textClipped']}"
    # gráfico ocupa a largura do container e não vaza
    cw = p.page.evaluate("""(() => {
        const c = document.getElementById('chartContainer').getBoundingClientRect();
        const sEl = document.querySelector('#tvChartMount .tv-lightweight-charts') || document.querySelector('#chartContainer .main-svg');
        const s = sEl.getBoundingClientRect();
        return [c.width, s.width, document.querySelectorAll('#tvChartMount canvas').length];
    })()""")
    assert cw[1] <= cw[0] + 1 and cw[1] > cw[0] * 0.9 and cw[2] >= 1, cw
    assert p.console_errors == [] and p.page_errors == []


# ----------------------------------------------------------------- posições abertas / histórico
def _pos_routes(state):
    import time as _t
    now = int(_t.time() * 1000)

    def open_handler(route):
        route.fulfill(status=200, content_type="application/json", body=json.dumps({
            "positions": state["open"], "total": len(state["open"]), "initial_capital": 10000.0,
            "summary": {"count": len(state["open"]), "total_pnl": 12.5, "total_pnl_pct_initial": 0.125,
                        "wins": 1, "losses": 0, "win_rate_pct": 100.0}}))

    def closed_handler(route):
        route.fulfill(status=200, content_type="application/json", body=json.dumps({
            "positions": state["closed"], "total": len(state["closed"]), "initial_capital": 10000.0,
            "summary": {"count": len(state["closed"]), "total_pnl": -3.0, "total_pnl_pct_initial": -0.03,
                        "wins": 0, "losses": 1, "win_rate_pct": 0.0}}))
    return [("**/api/paper-trading/positions/open", open_handler),
            ("**/api/paper-trading/positions/closed", closed_handler)]


def _state():
    import time as _t
    now = int(_t.time() * 1000)
    base = dict(status="OPEN", entry_timestamp=now - 600_000, opened_at_ms=now - 600_000, open_for_s=600)
    return {
        "open": [
            dict(base, position_id="P1", symbol="BTCUSDT", side="LONG", strategy_type="SCALP", entry_price=65000.0,
                 current_price=65100.0, quantity=0.01, notional=650.0, stop_loss=64500.0, take_profit=66000.0,
                 tp1_price=65500.0, tp2_price=66000.0, unrealized_pnl=1.0, leverage=3, margin=216.67,
                 leverage_effective=3, margin_effective=216.67, roi_pct=0.46, price_change_pct=0.15),
            # sem leverage/margin: não pode quebrar
            dict(base, position_id="P2", symbol="ETHUSDT", side="SHORT", strategy_type="SWING", entry_price=3200.0,
                 current_price=3190.0, quantity=0.1, notional=320.0, stop_loss=3300.0, take_profit=3000.0,
                 tp1_price=3100.0, tp2_price=3000.0, unrealized_pnl=1.0),
        ],
        "closed": [dict(status="CLOSED", position_id="C1", symbol="BTCUSDT", side="LONG", strategy_type="SCALP",
                        entry_price=65000.0, exit_price=64900.0, quantity=0.01, notional=650.0, realized_pnl=-3.0,
                        opened_at_ms=now_ms_ago(7200), closed_at_ms=now_ms_ago(3600), duration_s=3600,
                        net_pnl=-3.0, net_pnl_pct_margin=-1.4, price_change_pct=-0.15,
                        leverage_effective=3, margin_effective=216.67)],
    }


def now_ms_ago(sec):
    import time as _t
    return int((_t.time() - sec) * 1000)


def test_open_list_only_open_with_datetime_and_percent(make_page):
    st = _state()
    p = make_page(routes=_pos_routes(st))
    p.page.wait_for_selector("#paperPositionsTableBody tr[data-position-id]")
    rows = p.page.locator("#paperPositionsTableBody tr[data-position-id]")
    assert rows.count() == 2
    txt = p.page.inner_text("#paperPositionsTableBody")
    import re
    assert re.search(r"\d{2}/\d{2} \d{2}:\d{2}:\d{2}", txt), "falta data/hora dd/mm HH:MM:SS"
    assert "ROI" in txt and "%" in txt and "3x" in txt
    assert "undefined" not in txt and "NaN" not in txt
    assert "Abertas" in p.page.inner_text("#positionsSummary") and "Win rate" in p.page.inner_text("#positionsSummary")
    assert p.page_errors == [], p.page_errors


def test_closed_history_has_close_time_duration_and_summary(make_page):
    st = _state()
    p = make_page(routes=_pos_routes(st))
    p.page.evaluate("switchPaperTab('trades')")
    p.page.wait_for_selector("#paperTradesTableBody tr[data-symbol]")
    txt = p.page.inner_text("#paperTradesTableBody")
    assert "FECHAMENTO" in txt.upper() and "DURAÇÃO" in txt.upper() and "1h 00m" in txt and "-1.40%" in txt
    assert "Fechadas" in p.page.inner_text("#tradesSummary")
    assert "Win rate" in p.page.inner_text("#tradesSummary")


def test_click_open_position_projects_live_lines_and_clears_on_close(make_page):
    st = _state()
    p = make_page(routes=_pos_routes(st))
    p.page.wait_for_selector("#paperPositionsTableBody tr[data-position-id='P1']")
    p.page.click("#paperPositionsTableBody tr[data-position-id='P1']")
    p.page.wait_for_function(
        "currentTimeframe === '15m' && currentSymbol === 'BTCUSDT' && window._tvNamedPriceLines && Object.keys(window._tvNamedPriceLines).length >= 4",
        timeout=15000,
    )
    info = p.page.evaluate("""() => ({tf: currentTimeframe, sym: currentSymbol,
        titles: Object.values(window._tvNamedPriceLines || {}).map(x => x.spec.title),
        count: Object.keys(window._tvNamedPriceLines || {}).length,
        hasEntry: Boolean(window._tvNamedPriceLines && window._tvNamedPriceLines.entry),
        banner: !document.getElementById('chartOrderOverlayBanner').classList.contains('hidden')})""")
    assert info["tf"] == "15m" and info["sym"] == "BTCUSDT"
    joined = " ".join(info["titles"])
    for k in ("ENTRY LONG", "SL:", "TP1:", "TP2:"):
        assert k in joined, joined
    assert info["count"] >= 4 and info["banner"] and info["hasEntry"]
    assert "ring-cyan" in p.page.get_attribute("#paperPositionsTableBody tr[data-position-id='P1']", "class")
    # posição fecha -> linhas removidas + aviso
    st["open"] = [x for x in st["open"] if x["position_id"] != "P1"]
    p.page.evaluate("loadPaperTradingData()")
    p.page.wait_for_function("Object.keys(window._tvNamedPriceLines || {}).length === 0", timeout=10000)
    assert "encerrada" in p.page.inner_text("#toastContainer")
    assert "hidden" in p.page.get_attribute("#chartOrderOverlayBanner", "class")
    assert p.page_errors == [], p.page_errors


def test_swing_position_switches_to_1h_and_clear_selection(make_page):
    st = _state()
    p = make_page(routes=_pos_routes(st))
    p.page.wait_for_selector("#paperPositionsTableBody tr[data-position-id='P2']")
    p.page.evaluate("setTimeframe('15m')")
    p.page.wait_for_timeout(800)
    p.page.click("#paperPositionsTableBody tr[data-position-id='P2']")
    p.page.wait_for_function("currentTimeframe === '1h' && currentSymbol === 'ETHUSDT'", timeout=10000)
    p.page.wait_for_function("window._tvNamedPriceLines && Object.keys(window._tvNamedPriceLines).length >= 3", timeout=15000)
    p.page.click("#chartOrderOverlayBanner button")
    p.page.wait_for_function("Object.keys(window._tvNamedPriceLines || {}).length === 0", timeout=10000)
    assert "ring-cyan" not in p.page.get_attribute("#paperPositionsTableBody tr[data-position-id='P2']", "class")


@pytest.mark.parametrize("name", ["mobile_small", "mobile"] if False else list(VIEWPORTS))
def test_position_cards_no_horizontal_overflow(make_page, name):
    w, h = VIEWPORTS[name]
    p = make_page(viewport=(w, h), routes=_pos_routes(_state()))
    p.page.wait_for_selector("#paperPositionsTableBody tr[data-position-id]")
    over = p.page.evaluate("document.documentElement.scrollWidth > innerWidth")
    assert not over, f"overflow horizontal em {name}"
    p.page.evaluate("switchPaperTab('trades')")
    p.page.wait_for_selector("#paperTradesTableBody tr[data-symbol]")
    assert not p.page.evaluate("document.documentElement.scrollWidth > innerWidth")


def _ladder_state():
    st = _state()
    st["open"][0].update(tp3_price=67000.0, tp1=65500.0, tp2=66000.0, tp3=67000.0, tp1_hit=True, tp2_hit=False,
                         tp1_fraction=0.4, tp2_fraction=0.3, runner_fraction=0.3, remaining_fraction=0.6,
                         trailing_active=True, trailing_stop_price=65300.0, exit_ladder=True, stop_loss=65000.0,
                         realized_pnl=4.50, unrealized_pnl=8.00)
    st["open"][1].update(tp1_hit=True, trailing_active=False, stop_loss=3200.0)
    st["closed"][0].update(close_action="TRAILING_STOP", close_action_label="Trailing stop", tp1_fraction=0.4,
                           tp2_fraction=0.3, runner_fraction=0.3,
                           events=[{"action": "TP1_PARTIAL", "label": "TP1 parcial"},
                                   {"action": "TAKE_PROFIT_3", "label": "TP3 (runner encerrado)"}])
    return st


def test_ladder_chart_lines_and_cards(make_page):
    p = make_page(routes=_pos_routes(_ladder_state()))
    p.page.wait_for_selector("#paperPositionsTableBody tr[data-position-id='P1']")
    txt = p.page.inner_text("#paperPositionsTableBody tr[data-position-id='P1']")
    assert "TP1 40% / TP2 30% / runner 30%" in txt and "60%" in txt and "ATIVO" in txt and "(TS)" in txt
    assert "TP1 50%" not in p.page.inner_text("#paperPositionsTableBody")
    assert "Garantido: +$4.50" in txt and "PARCIAL REALIZADA" in txt and "Total: +$12.50" in txt
    # posição com TP1 atingido e trailing inativo: exibe (BE)
    t2 = p.page.inner_text("#paperPositionsTableBody tr[data-position-id='P2']")
    assert "(BE)" in t2 and "undefined" not in t2 and "NaN" not in t2
    p.page.click("#paperPositionsTableBody tr[data-position-id='P1']")
    p.page.wait_for_function("window._tvNamedPriceLines && Object.keys(window._tvNamedPriceLines).length >= 6", timeout=15000)
    ann = " ".join(p.page.evaluate("Object.values(window._tvNamedPriceLines || {}).map(x => x.spec.title)"))
    for k in ("ENTRY LONG", "BE:", "✔ TP1:", "TP2:", "TP3:", "TRAILING:", "(ATV)"):
        assert k in ann, ann
    assert p.page_errors == [] and p.console_errors == []


def test_ledger_friendly_labels_in_history(make_page):
    p = make_page(routes=_pos_routes(_ladder_state()))
    p.page.evaluate("switchPaperTab('trades')")
    p.page.wait_for_selector("#paperTradesTableBody tr[data-symbol]")
    txt = p.page.inner_text("#paperTradesTableBody")
    assert "Trailing stop" in txt and "TP1 parcial" in txt and "TP3 (runner encerrado)" in txt
    assert p.page.evaluate("ledgerLabel('TP2_PARTIAL')").startswith("TP2 parcial")
    assert p.page.evaluate("ledgerLabel('LIQUIDATION')") == "Liquidação"
    assert p.page_errors == []


# ----------------------------------------------------------------- Tape Reading (gate)
def _tape_card(vote="BUY", ok=True):
    bias = {"BUY": "BULLISH", "SELL": "BEARISH"}.get(vote, "NEUTRAL")
    return {
        "id": "tape", "name": "Agente Tape Reading", "icon": "activity",
        "role": "Order Book, Times & Trades (tape) — gate de fluxo", "bias": bias,
        "confidence": 62 if ok else 0, "status": "OPERACIONAL (DADOS REAIS)" if ok else "SEM DADOS",
        "data_status": "OK" if ok else "UNAVAILABLE", "is_simulation": False, "is_gate": True,
        "confirms_direction": ok and vote == "BUY",
        "features": {"taker_imb_5m": 0.22, "book_imb_10": 0.14, "microprice_dev": 0.3, "spread_bps": 0.1} if ok else {},
        "gate": {"counts": {"PASSED": 6, "BLOCKED": 3, "UNAVAILABLE_PASSED": 1}, "pct": {"PASSED": 60.0, "BLOCKED": 30.0, "UNAVAILABLE_PASSED": 10.0}, "total": 10},
        "summary": "Fluxo comprador confirmado: taker +0.22, book +0.14, microprice +0.3 bps, spread 0.1 bps" if ok else "Símbolo fora da cobertura do coletor",
    }


def _status_route(card):
    def handler(route):
        resp = route.fetch()
        data = resp.json()
        data["agents"] = [a for a in data["agents"] if a["id"] != "tape"] + [card]
        route.fulfill(response=resp, body=json.dumps(data), headers={**resp.headers, "content-type": "application/json"})
    return [("**/api/status*", handler)]


def _brain_tape(page):
    return page.evaluate("(() => { const n = brainNodes.find(x => x.id === 'tape'); return n && {noData: n.noData, confirms: n.confirms, color: n.color, bias: n.bias, conf: n.conf}; })()")


def test_tape_card_with_vote_confidence_and_gate_block(make_page):
    p = make_page(routes=_status_route(_tape_card("BUY", True)))
    p.page.wait_for_selector('[data-agent-card="tape"]')
    card = p.page.locator('[data-agent-card="tape"]')
    txt = card.inner_text()
    assert "Agente Tape Reading" in txt and "DADOS REAIS" in txt and "GATE" in txt
    assert "BULLISH (62%)" in txt and "Fluxo comprador confirmado" in txt
    assert "Passou" in txt and "Bloqueou" in txt and "Sem dados" in txt and "60%" in txt
    assert "taker" in (card.locator("[data-tape-vote]").get_attribute("title") or "").lower()
    assert p.page.locator("#agentsGrid > div").count() == 7
    # consenso não inclui o Tape: score/convicção vêm do comitê (nada do tape no banner)
    assert "Tape" not in p.page.locator("#committeeConsensusBanner").inner_text()
    node = _brain_tape(p.page)
    assert node["noData"] is False and node["confirms"] is True and node["bias"] == "BULLISH" and node["color"] == "#10B981"
    assert p.console_errors == [] and p.page_errors == []


def test_tape_card_no_data_state_is_gray(make_page):
    p = make_page(routes=_status_route(_tape_card("HOLD", False)))
    p.page.wait_for_selector('[data-agent-card="tape"][data-no-data="1"]')
    card = p.page.locator('[data-agent-card="tape"]')
    assert "SEM DADOS" in card.locator("[data-agent-badge]").inner_text()
    assert "DADOS REAIS" not in card.locator("[data-agent-badge]").inner_text()
    assert "Símbolo fora da cobertura do coletor" in card.inner_text()
    node = _brain_tape(p.page)
    assert node["noData"] is True and node["color"] == "#64748B" and node["confirms"] is False


def test_tape_default_server_without_collector_db_shows_no_data(make_page):
    """Servidor de teste aponta o coletor para um banco inexistente: card presente e SEM DADOS, console limpo."""
    p = make_page()
    p.page.wait_for_selector('[data-agent-card="tape"]')
    assert "SEM DADOS" in p.page.locator('[data-agent-card="tape"] [data-agent-badge]').inner_text()
    assert _brain_tape(p.page)["noData"] is True
    p.page.wait_for_timeout(1500)
    assert p.console_errors == [] and p.page_errors == [] and p.failed == []


def test_brain_has_tape_node_wired_to_core_and_sentinel(make_page):
    p = make_page()
    info = p.page.evaluate("""() => {
        const idx = id => brainNodes.findIndex(n => n.id === id);
        const t = idx('tape'), c = idx('consensus'), r = idx('risk_guard');
        const has = (a, b) => brainEdges.some(e => (e.from === a && e.to === b) || (e.from === b && e.to === a));
        return {t, core: has(t, c), risk: has(t, r), n: brainNodes.length};
    }""")
    assert info["t"] >= 0 and info["core"] and info["risk"] and info["n"] == 8
    assert "TAP" in p.page.locator("#brainLegend").inner_text()


@pytest.mark.parametrize("name", list(VIEWPORTS))
def test_tape_card_no_overflow(make_page, name):
    w, h = VIEWPORTS[name]
    p = make_page(viewport=(w, h), routes=_status_route(_tape_card("BUY", True)))
    p.page.wait_for_selector('[data-agent-card="tape"]')
    p.page.wait_for_timeout(500)
    info = p.page.evaluate("""() => {
        const de = document.documentElement;
        const c = document.querySelector('[data-agent-card="tape"]');
        const cr = c.getBoundingClientRect();
        const wide = [...c.querySelectorAll('*')].filter(e => e.getBoundingClientRect().right > cr.right + 1).map(e => e.tagName + ':' + (e.innerText || '').slice(0, 30));
        return {sw: de.scrollWidth, cw: de.clientWidth, right: cr.right, wide};
    }""")
    assert info["sw"] <= info["cw"], info
    assert info["wide"] == [], info


# ----------------------------------------------------------------- funil de sinais (aba Governança)
def _funnel_payload(empty=False, hours=24):
    stages = ["evaluated", "candidate", "committee_agree", "confidence_ok", "risk_ok", "gate_passed", "executed"]
    vals = [0] * 7 if empty else [1000, 100, 50, 40, 10, 5, 5]
    scale = {1: 1, 6: 2, 24: 3, 72: 4, 168: 5}.get(hours, 3) if not empty else 0

    def blk(mult):
        c = [v * mult * scale for v in vals]
        conv = []
        for i, (s, n) in enumerate(zip(stages, c)):
            conv.append({"stage": s, "count": n, "step_pct": None if i == 0 else (round(n / c[i - 1] * 100, 2) if c[i - 1] else 0.0),
                         "cum_pct": round(n / c[0] * 100, 2) if c[0] else 0.0})
        rej = [] if empty else [{"reason": "no_trigger", "count": 900 * mult * scale, "pct": 90.0},
                                {"reason": "committee_disagree", "count": 50 * mult * scale, "pct": 5.0},
                                {"reason": "veto", "count": 30 * mult * scale, "pct": 3.0},
                                {"reason": "gate_blocked", "count": 20 * mult * scale, "pct": 2.0}]
        return {"counts": dict(zip(stages, c)), "conversion": conv, "rejects": rej,
                "rejects_total": sum(r["count"] for r in rej),
                "bottleneck": None if empty else {"from": "confidence_ok", "stage": "risk_ok", "lost": 30 * mult * scale, "loss_pct": 75.0},
                "no_trigger": {"count": 0 if empty else 900 * mult * scale, "loss_pct": 0.0 if empty else 90.0},
                "series": [] if empty else [{"hour_ms": 1 + i, "evaluated": 10 + i} for i in range(5)] and
                          [dict({s: 1 for s in stages}, hour_ms=i * 3600000) for i in range(5)]}
    return {"hours": hours, "stages": stages,
            "strategies": {"SCALP": blk(2), "GOLDEN_POT": blk(1), "DAY_TRADE": blk(0 if False else 1)},
            "total": blk(4),
            "meta": {"since": 1_700_000_000_000, "until": 1_700_086_400_000, "tabela_disponivel": not empty}}


def _funnel_route(requests_log, empty=False):
    def handler(route):
        from urllib.parse import urlparse, parse_qs
        h = int(parse_qs(urlparse(route.request.url).query).get("hours", ["24"])[0])
        requests_log.append(h)
        route.fulfill(status=200, content_type="application/json", body=json.dumps(_funnel_payload(empty, h)))
    return [("**/api/signal-funnel*", handler)]


def _open_project(p):
    p.page.click("#tabNavProject")
    p.page.wait_for_selector("#signalFunnelSection", state="visible")


def test_funnel_not_loaded_while_tab_hidden(make_page):
    log = []
    p = make_page(routes=_funnel_route(log))
    p.page.wait_for_timeout(1500)
    assert log == []
    _open_project(p)
    p.page.wait_for_selector("#funnelStages .funnel-row")
    assert len(log) >= 1


def test_funnel_renders_with_mock(make_page):
    p = make_page(routes=_funnel_route([]))
    _open_project(p)
    p.page.wait_for_selector("#funnelStages .funnel-row")
    assert p.page.locator("#funnelStages .funnel-row").count() == 7
    assert p.page.locator("#funnelStages .funnel-bottleneck").count() == 1
    assert p.page.get_attribute("#funnelStages .funnel-bottleneck", "data-stage") == "risk_ok"
    txt = p.page.inner_text("#signalFunnelSection")
    assert "funil de sinais do piloto" in txt.lower() and "principais motivos de rejeição" in txt.lower()
    assert "Sem gatilho" in txt and "Comitê discordou" in txt and "Veto do Sentinela" in txt
    assert "Bloqueado pelo fluxo (tape)" in txt and "Gargalo" in txt
    assert "undefined" not in txt and "NaN" not in txt
    tip = p.page.get_attribute("#funnelStages .funnel-row", "title")
    assert "únicos" in tip
    # barras decrescentes
    widths = p.page.eval_on_selector_all("#funnelStages .funnel-row .h-full", "els => els.map(e => parseFloat(e.style.width))")
    assert widths == sorted(widths, reverse=True) and widths[0] == 100
    assert p.page_errors == [] and p.console_errors == []


def test_funnel_empty_state(make_page):
    p = make_page()  # endpoint real: tabela ausente no banco temporário
    _open_project(p)
    p.page.wait_for_selector("#funnelEmpty:not(.hidden)")
    assert "Coletando... ainda sem dados desde o reinício do piloto" in p.page.inner_text("#funnelEmpty")
    assert p.page.locator("#funnelBody").is_hidden()
    assert p.page_errors == [] and p.console_errors == []


def test_funnel_empty_with_mock_zeros(make_page):
    p = make_page(routes=_funnel_route([], empty=True))
    _open_project(p)
    p.page.wait_for_selector("#funnelEmpty:not(.hidden)")
    assert p.page.locator("#funnelBody").is_hidden()


def test_funnel_window_and_strategy_switch(make_page):
    log = []
    p = make_page(routes=_funnel_route(log))
    _open_project(p)
    p.page.wait_for_selector("#funnelStages .funnel-row")
    first_total = p.page.inner_text("#funnelStages .funnel-row .funnel-count")
    p.page.click("#funnelHoursGroup [data-hours='168']")
    p.page.wait_for_function("window.funnelHours === 168 || true")
    p.page.wait_for_timeout(500)
    assert 168 in log
    new_total = p.page.inner_text("#funnelStages .funnel-row .funnel-count")
    assert new_total != first_total
    before = new_total
    p.page.click("#funnelStrategyGroup [data-strategy='SCALP']")
    assert p.page.inner_text("#funnelStages .funnel-row .funnel-count") != before
    cls = p.page.get_attribute("#funnelStrategyGroup [data-strategy='SCALP']", "class")
    assert "bg-cyan-600" in cls
    assert "bg-cyan-600" not in p.page.get_attribute("#funnelStrategyGroup [data-strategy='ALL']", "class")
    p.page.click("#funnelHoursGroup [data-hours='1']")
    p.page.wait_for_timeout(500)
    assert 1 in log
    assert p.page_errors == [] and p.console_errors == []


@pytest.mark.parametrize("vp", list(VIEWPORTS.values()), ids=list(VIEWPORTS.keys()))
def test_funnel_no_overflow(make_page, vp):
    p = make_page(viewport=vp, routes=_funnel_route([]))
    _open_project(p)
    p.page.wait_for_selector("#funnelStages .funnel-row")
    over = p.page.evaluate("""() => {
        const sec = document.getElementById('signalFunnelSection');
        const r = sec.getBoundingClientRect();
        return { doc: document.documentElement.scrollWidth - document.documentElement.clientWidth,
                 sec: sec.scrollWidth - sec.clientWidth, right: r.right - window.innerWidth };
    }""")
    assert over["doc"] <= 0 and over["sec"] <= 0 and over["right"] <= 0, over


def test_educational_card_dynamic_render(make_page):
    def edu_route(route):
        route.fulfill(status=200, content_type="application/json", body=json.dumps({
            "title": "Venda (Short) em SOLUSDT (3x) cotado a $105.58 · TP1 Atingido ✔ (Risco Zero)",
            "regime": "SIDEWAYS_RANGE",
            "is_open": True,
            "direction": "SELL",
            "summary": "Operação DIRECTIONAL em andamento. TP1 já executado (+40%) com stop em Breakeven.",
            "risk_analysis": "Risco zero (Breakeven em $105.54)."
        }))

    p = make_page(routes=[("**/api/educational/explain*", edu_route)])
    p.page.wait_for_selector("#educationalCardBody")
    p.page.wait_for_function("document.getElementById('eduTradeTitle').innerText.includes('SOLUSDT')")
    txt = p.page.inner_text("#educationalCardBody")
    assert "SOLUSDT" in txt
    assert "SIDEWAYS_RANGE" in txt
    assert "Breakeven" in txt
    assert "64200" not in txt and "64,200" not in txt
    assert p.page_errors == [] and p.console_errors == []


def test_tradingview_chart_enhancements(make_page):
    p = make_page()
    # 1. HUD superior esquerdo populado sem NaN/undefined
    hud_txt = p.page.inner_text("#tvChartHud")
    assert "BTCUSDT" in hud_txt and "SMA20" in hud_txt and "NaN" not in hud_txt
    # 2. Botões de timeframe 3m e 5m presentes
    assert p.page.locator("#btnTf_3m").count() == 1
    assert p.page.locator("#btnTf_5m").count() == 1
    # 3. Zoom In / Pan Step / Tempo Real funcionam no LightweightCharts (setVisibleLogicalRange aplica no próximo rAF)
    p.page.evaluate("() => new Promise(r => requestAnimationFrame(r))")
    before_rng = p.page.evaluate("window._tvChartInstance.timeScale().getVisibleLogicalRange()")
    assert before_rng is not None
    p.page.evaluate("chartZoomIn()")
    p.page.evaluate("() => new Promise(r => requestAnimationFrame(r))")
    rng = p.page.evaluate("window._tvChartInstance.timeScale().getVisibleLogicalRange()")
    assert rng and (rng["to"] - rng["from"]) < (before_rng["to"] - before_rng["from"])
    p.page.evaluate("chartPanStep(-1)")
    p.page.evaluate("() => new Promise(r => requestAnimationFrame(r))")
    assert "hidden" not in (p.page.locator("#btnJumpToLatest").get_attribute("class") or "")
    p.page.click("#btnJumpToLatest")
    p.page.evaluate("() => new Promise(r => requestAnimationFrame(r))")
    assert "hidden" in (p.page.locator("#btnJumpToLatest").get_attribute("class") or "")
    assert p.page_errors == [] and p.console_errors == []


# ----------------------------------------------------------------- evolução & patches
def _mock_evolution_payload():
    return {
        "has_data": True,
        "initial_capital": 10000.0,
        "summary": {
            "total_trades": 30, "winning_trades": 17, "losing_trades": 13,
            "accuracy_pct": 56.7, "cum_pnl_usd": 420.5, "cum_pnl_pct": 4.21,
            "trade_sum_pnl_usd": 420.5, "current_epoch_equity": 10650.0,
            "current_epoch_pnl_usd": 650.0, "max_drawdown_pct": 5.4,
            "profit_factor": 1.85, "expectancy_usd": 14.02, "payoff_ratio": 1.45,
            "total_fees_usd": 62.1, "latest_week_label": "Sem 4 (09/11–15/11)",
            "latest_week_accuracy_pct": 66.7, "baseline_accuracy_pct": 25.0,
            "accuracy_delta_pp": 41.7, "latest_week_pf": 3.1, "baseline_pf": 0.25,
            "committee_accuracy_pct": 60.0, "calibration_gap_pct": 12.5,
        },
        "patches": [
            {"id": "S0", "short": "S0", "label": "S0 — Piloto Limpo", "version": "v1.0.0", "start_date": "2026-10-15", "end_date": "2026-10-18", "marker_date": "2026-10-16", "summary": "Baseline inicial."},
            {"id": "S3_PATCH", "short": "Patch S3", "label": "Patch S3 — BE Intra-Barra", "version": "v1.0.5", "start_date": "2026-11-05", "end_date": None, "marker_date": "2026-11-05", "summary": "Proteção intra-barra."},
        ],
        "resets": [{"ts": 1793128470766, "dt": "2026-10-27 16:14", "date": "2026-10-27", "prev_equity": 9770.5, "new_equity": 10000.0, "offset_applied": -229.5}],
        "portfolio_series": [
            {"ts": 1, "dt": "2026-10-16 10:00", "date": "2026-10-16", "adj_equity": 10000.0, "raw_equity": 10000.0, "cum_pnl": 0.0, "dd_pct": 0.0},
            {"ts": 2, "dt": "2026-10-20 10:00", "date": "2026-10-20", "adj_equity": 9770.5, "raw_equity": 9770.5, "cum_pnl": -229.5, "dd_pct": 2.3},
            {"ts": 3, "dt": "2026-11-10 10:00", "date": "2026-11-10", "adj_equity": 10420.5, "raw_equity": 10650.0, "cum_pnl": 420.5, "dd_pct": 0.0},
        ],
        "trade_series": [
            {"idx": 1, "ts": 1, "dt": "2026-10-16 12:00", "date": "2026-10-16", "symbol": "BTCUSDT", "strategy": "SCALP", "pnl": -50.0, "cum_pnl": -50.0, "rolling_acc_pct": 0.0, "cum_acc_pct": 0.0},
            {"idx": 2, "ts": 3, "dt": "2026-11-10 12:00", "date": "2026-11-10", "symbol": "SOLUSDT", "strategy": "GOLDEN_POT", "pnl": 470.5, "cum_pnl": 420.5, "rolling_acc_pct": 50.0, "cum_acc_pct": 50.0},
        ],
        "by_week": [
            {"key": "W00", "label": "Sem 0 (16–18/Out)", "date_range": "16–18/Out", "meta": "S0", "trades": 8, "wins": 2, "losses": 6, "accuracy_pct": 25.0, "pnl_usd": -229.5, "cum_pnl_usd": -229.5, "max_drawdown_pct": 2.3, "profit_factor": 0.25, "payoff_ratio": 0.6, "expectancy_usd": -28.69, "fees_usd": 12.0, "committee_n": 0, "committee_accuracy_pct": None, "strategies": {"SCALP": {"trades": 8, "wins": 2, "accuracy_pct": 25.0, "pnl_usd": -229.5, "profit_factor": 0.25}}},
            {"key": "W04", "label": "Sem 4 (09/11–15/11)", "date_range": "09/11–15/11", "meta": "Patch S3", "trades": 22, "wins": 15, "losses": 7, "accuracy_pct": 66.7, "pnl_usd": 650.0, "cum_pnl_usd": 420.5, "max_drawdown_pct": 1.8, "profit_factor": 3.1, "payoff_ratio": 1.65, "expectancy_usd": 29.55, "fees_usd": 50.1, "committee_n": 15, "committee_accuracy_pct": 60.0, "strategies": {"GOLDEN_POT": {"trades": 10, "wins": 7, "accuracy_pct": 70.0, "pnl_usd": 450.0, "profit_factor": 3.5}, "SCALP": {"trades": 12, "wins": 8, "accuracy_pct": 66.7, "pnl_usd": 200.0, "profit_factor": 2.4}}},
        ],
        "by_patch": [
            {"key": "P00_S0", "label": "S0", "date_range": "10-15 → 10-18", "meta": "v1.0.0", "trades": 8, "wins": 2, "losses": 6, "accuracy_pct": 25.0, "pnl_usd": -229.5, "cum_pnl_usd": -229.5, "max_drawdown_pct": 2.3, "profit_factor": 0.25, "payoff_ratio": 0.6, "expectancy_usd": -28.69, "fees_usd": 12.0, "committee_n": 0, "committee_accuracy_pct": None, "strategies": {}},
            {"key": "P04_S3_PATCH", "label": "Patch S3", "date_range": "11-05 → Atual", "meta": "v1.0.5", "trades": 22, "wins": 15, "losses": 7, "accuracy_pct": 66.7, "pnl_usd": 650.0, "cum_pnl_usd": 420.5, "max_drawdown_pct": 1.8, "profit_factor": 3.1, "payoff_ratio": 1.65, "expectancy_usd": 29.55, "fees_usd": 50.1, "committee_n": 15, "committee_accuracy_pct": 60.0, "strategies": {}},
        ],
        "by_day": [],
    }


def test_evolution_not_loaded_while_tab_hidden(make_page):
    hits = []
    p = make_page(routes=[("**/api/telemetry/evolution*", lambda r: (hits.append(r.request.url), r.continue_()))])
    p.page.wait_for_timeout(1200)
    assert hits == []


def test_evolution_tab_renders_charts_and_switches_mode(make_page):
    p = make_page(routes=[
        ("**/api/telemetry/evolution*", lambda r: r.fulfill(
            status=200, content_type="application/json", body=json.dumps(_mock_evolution_payload())
        ))
    ])
    p.page.click("#tabNavEvolution")
    p.page.wait_for_selector("#evolutionBody:not(.hidden)")
    p.page.wait_for_function("document.getElementById('evoKpiAcc').innerText.includes('66.7%')")
    assert p.page.locator("#evolutionEquityChart .js-plotly-plot, #evolutionEquityChart.js-plotly-plot").count() >= 1
    assert p.page.locator("#evolutionMetricsChart.js-plotly-plot").count() == 1
    assert p.page.locator("#evolutionScorecardBody tr").count() == 2
    assert p.page.locator("#evolutionPatchesGrid > div").count() == 2

    # Switch to Por Patch mode
    p.page.click("button[data-evo-mode='patch']")
    p.page.wait_for_function("document.getElementById('evoModeSubtitle').textContent === 'Por Patch'")
    assert "Patch S3" in p.page.inner_text("#evolutionScorecardBody")

    body = p.page.inner_text("body")
    assert "NaN" not in body and "undefined" not in body and "null" not in body.lower().replace("nullable", "")
    assert p.page_errors == [] and p.console_errors == []


def test_evolution_empty_state(make_page):
    p = make_page()
    p.page.click("#tabNavEvolution")
    p.page.wait_for_selector("#evolutionEmpty:not(.hidden)")
    p.page.wait_for_function("document.getElementById('evolutionEmpty').innerText.includes('Sem histórico')")
    assert "Sem histórico" in p.page.inner_text("#evolutionEmpty")
    assert p.page_errors == [] and p.console_errors == []


@pytest.mark.parametrize("vp", ["desktop_1920x1080", "mobile_390x844"])
def test_evolution_no_overflow(make_page, vp):
    p = make_page(viewport=VIEWPORTS[vp], routes=[
        ("**/api/telemetry/evolution*", lambda r: r.fulfill(
            status=200, content_type="application/json", body=json.dumps(_mock_evolution_payload())
        ))
    ])
    p.page.click("#tabNavEvolution")
    p.page.wait_for_selector("#evolutionBody:not(.hidden)")
    over = p.page.evaluate("""() => {
        const sec = document.getElementById('mainTabEvolution');
        return {
            doc: document.documentElement.scrollWidth - document.documentElement.clientWidth,
            sec: sec.scrollWidth - sec.clientWidth,
        };
    }""")
    assert over["doc"] <= 0 and over["sec"] <= 0, over


def _mock_evolution_zero_loss_payload():
    return {
        "has_data": True,
        "initial_capital": 10000.0,
        "summary": {
            "total_trades": 30, "winning_trades": 20, "losing_trades": 10,
            "accuracy_pct": 66.7, "cum_pnl_usd": 920.5, "cum_pnl_pct": 9.21,
            "trade_sum_pnl_usd": 920.5, "current_epoch_equity": 10920.5,
            "current_epoch_pnl_usd": 920.5, "max_drawdown_pct": 3.2,
            "profit_factor": 1.85, "expectancy_usd": 30.68, "payoff_ratio": 1.45,
            "total_fees_usd": 45.0, "latest_week_label": "Sem 5 (30/11–06/12)",
            "latest_week_accuracy_pct": 100.0, "latest_week_wins": 5, "latest_week_losses": 0,
            "baseline_accuracy_pct": 25.0, "accuracy_delta_pp": 75.0,
            "latest_week_pf": None, "baseline_pf": 0.25,
            "committee_accuracy_pct": 70.0, "calibration_gap_pct": 5.0,
        },
        "patches": [
            {"id": "S0", "short": "S0", "label": "S0 — Piloto Limpo", "version": "v1.0.0", "start_date": "2026-10-15", "end_date": "2026-11-19", "marker_date": "2026-10-16", "summary": "Baseline inicial."},
            {"id": "S5_PATCH", "short": "Patch S5", "label": "Patch S5 — Zero Loss", "version": "v1.0.7", "start_date": "2026-11-20", "end_date": None, "marker_date": "2026-11-20", "summary": "Semana sem perdas."},
        ],
        "resets": [],
        "portfolio_series": [
            {"ts": 1, "dt": "2026-11-02 10:00", "date": "2026-11-02", "adj_equity": 10000.0, "raw_equity": 10000.0, "cum_pnl": 0.0, "dd_pct": 0.0},
            {"ts": 2, "dt": "2026-11-10 10:00", "date": "2026-11-10", "adj_equity": 10420.5, "raw_equity": 10420.5, "cum_pnl": 420.5, "dd_pct": 1.2},
            {"ts": 3, "dt": "2026-11-30 10:00", "date": "2026-11-30", "adj_equity": 10920.5, "raw_equity": 10920.5, "cum_pnl": 920.5, "dd_pct": 0.0},
        ],
        "trade_series": [
            {"idx": 1, "ts": 2, "dt": "2026-11-10 12:00", "date": "2026-11-10", "symbol": "BTCUSDT", "strategy": "SCALP", "pnl": 420.5, "cum_pnl": 420.5, "rolling_acc_pct": 60.0, "cum_acc_pct": 60.0},
            {"idx": 2, "ts": 3, "dt": "2026-11-30 12:00", "date": "2026-11-30", "symbol": "ETHUSDT", "strategy": "SCALP", "pnl": 500.0, "cum_pnl": 920.5, "rolling_acc_pct": 100.0, "cum_acc_pct": 66.7},
        ],
        "by_week": [
            {"key": "W00", "label": "Sem 0 (02–08/Nov)", "date_range": "02–08/Nov", "meta": "S0", "trades": 0, "wins": 0, "losses": 0, "accuracy_pct": 0.0, "pnl_usd": 0.0, "cum_pnl_usd": 0.0, "max_drawdown_pct": 0.0, "profit_factor": None, "payoff_ratio": None, "expectancy_usd": 0.0, "fees_usd": 0.0, "committee_n": 0, "committee_accuracy_pct": None, "strategies": {}},
            {"key": "W02", "label": "Sem 2 (09–15/Nov)", "date_range": "09–15/Nov", "meta": "S0", "trades": 25, "wins": 15, "losses": 10, "accuracy_pct": 60.0, "pnl_usd": 420.5, "cum_pnl_usd": 420.5, "max_drawdown_pct": 3.2, "profit_factor": 1.4, "payoff_ratio": 1.2, "expectancy_usd": 16.82, "fees_usd": 35.0, "committee_n": 15, "committee_accuracy_pct": 60.0, "strategies": {"SCALP": {"trades": 25, "wins": 15, "losses": 10, "accuracy_pct": 60.0, "pnl_usd": 420.5, "profit_factor": 1.4}}},
            {"key": "W05", "label": "Sem 5 (30/11–06/12)", "date_range": "30/11–06/12", "meta": "Patch S5", "trades": 5, "wins": 5, "losses": 0, "accuracy_pct": 100.0, "pnl_usd": 500.0, "cum_pnl_usd": 920.5, "max_drawdown_pct": 0.0, "profit_factor": None, "payoff_ratio": None, "expectancy_usd": 100.0, "fees_usd": 10.0, "committee_n": 5, "committee_accuracy_pct": 100.0, "strategies": {"SCALP": {"trades": 5, "wins": 5, "losses": 0, "accuracy_pct": 100.0, "pnl_usd": 500.0, "profit_factor": None}}},
        ],
        "by_patch": [
            {"key": "P00_S0", "label": "S0", "date_range": "10-15 → 11-19", "meta": "v1.0.0", "trades": 25, "wins": 15, "losses": 10, "accuracy_pct": 60.0, "pnl_usd": 420.5, "cum_pnl_usd": 420.5, "max_drawdown_pct": 3.2, "profit_factor": 1.4, "payoff_ratio": 1.2, "expectancy_usd": 16.82, "fees_usd": 35.0, "committee_n": 15, "committee_accuracy_pct": 60.0, "strategies": {}},
            {"key": "P05_S5_PATCH", "label": "Patch S5", "date_range": "11-20 → Atual", "meta": "v1.0.7", "trades": 5, "wins": 5, "losses": 0, "accuracy_pct": 100.0, "pnl_usd": 500.0, "cum_pnl_usd": 920.5, "max_drawdown_pct": 0.0, "profit_factor": None, "payoff_ratio": None, "expectancy_usd": 100.0, "fees_usd": 10.0, "committee_n": 5, "committee_accuracy_pct": 100.0, "strategies": {}},
        ],
        "by_day": [],
    }


def test_evolution_zero_loss_and_zero_trade_rendering(make_page):
    p = make_page(routes=[
        ("**/api/telemetry/evolution*", lambda r: r.fulfill(
            status=200, content_type="application/json", body=json.dumps(_mock_evolution_zero_loss_payload())
        ))
    ])
    p.page.click("#tabNavEvolution")
    p.page.wait_for_selector("#evolutionBody:not(.hidden)")
    p.page.wait_for_function("document.querySelectorAll('#evolutionScorecardBody tr').length === 3")

    # KPI card for latest week PF (5W / 0L -> ∞)
    kpi_pf = p.page.locator("#evoKpiPfLatest")
    kpi_text = kpi_pf.inner_text().strip()
    kpi_class = kpi_pf.get_attribute("class") or ""
    kpi_title = kpi_pf.get_attribute("title") or ""
    assert "∞" in kpi_text
    assert "99.00" not in kpi_text and "0.00" not in kpi_text
    assert "text-emerald-400" in kpi_class
    assert len(kpi_title.strip()) > 0

    # Resolve PF & Payoff column indices from table headers
    headers = p.page.evaluate("""() => {
        const tbody = document.getElementById('evolutionScorecardBody');
        const ths = tbody.closest('table').querySelectorAll('thead th');
        return Array.from(ths).map(th => th.innerText.trim().toLowerCase());
    }""")
    pf_idx = next(i for i, h in enumerate(headers) if "pf" in h or "profit factor" in h)
    payoff_idx = next(i for i, h in enumerate(headers) if "payoff" in h)

    # Scorecard row for 5W / 0L week -> PF = ∞, Payoff = --
    row_5w = p.page.locator("#evolutionScorecardBody tr", has_text="Sem 5")
    row_5w_cells = [c.strip() for c in row_5w.locator("td").all_inner_texts()]
    assert "∞" in row_5w_cells[pf_idx]
    assert "99.00" not in row_5w_cells[pf_idx] and "0.00" not in row_5w_cells[pf_idx]
    assert row_5w_cells[payoff_idx] == "--"
    assert "0.00x" not in row_5w_cells[payoff_idx] and "--x" not in row_5w_cells[payoff_idx]

    # Scorecard row for 0-trade week -> PF = --, Payoff = --
    row_0t = p.page.locator("#evolutionScorecardBody tr", has_text="Sem 0")
    row_0t_cells = [c.strip() for c in row_0t.locator("td").all_inner_texts()]
    assert row_0t_cells[pf_idx] == "--"
    assert "∞" not in row_0t_cells[pf_idx] and "0.00" not in row_0t_cells[pf_idx]
    assert row_0t_cells[payoff_idx] == "--"
    assert "∞" not in row_0t_cells[payoff_idx] and "0.00" not in row_0t_cells[payoff_idx]

    # Patch card in #evolutionPatchesGrid for 5W / 0L patch -> PF shows ∞, never 99.00 or 0.00
    patch_card = p.page.locator("#evolutionPatchesGrid > div", has_text="Patch S5")
    patch_txt = patch_card.inner_text()
    pf_lines = [line for line in patch_txt.splitlines() if "PF:" in line]
    assert len(pf_lines) == 1
    assert "∞" in pf_lines[0]
    assert "99.00" not in pf_lines[0] and "0.00" not in pf_lines[0]

    body = p.page.inner_text("body")
    assert "NaN" not in body and "undefined" not in body and "null" not in body.lower().replace("nullable", "")
    assert p.page_errors == [] and p.console_errors == []

