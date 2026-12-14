# 📈 Handover de Arquitetura & Operação — IA Trader

> **Status:** Operação em Piloto Paper Trading no WSL Nativo | **Ambiente:** `.venv` Python 3.12  
> **Escopo:** Simulação local (zero capital real), coleta contínua de microestrutura e dashboard monitorado

---

## 🏛️ 1. Local Oficial & Repositório Git

- **Diretório Oficial:** `/home/eudespatricio/ia_trader`
- **Repositório Git:** `https://github.com/eudespatricio/ia_trader.git` (branch `main`)
- **Ambiente Virtual:** `/home/eudespatricio/ia_trader/.venv`
- **Bancos de Dados SQLite (WAL):**
  - `datasets/market_cache.db`: Velas OHLCV (Binance/Bitget), Funding Rates, séries macro/on-chain (`macro_daily_history`, `macro_events_calendar`), ledger de Paper Trading (`paper_trades`, `paper_positions`, `paper_portfolio`, `simulation_settings`, `circuit_breaker_state`, `circuit_breaker_events`) e `golden_pots`.
  - `datasets/microstructure.db`: Order Book L2 (`book_features`), agressão agregada por minuto (`tick_agg`), derivativos (`derivs`) e séries da Binance (`binance_series`), alimentados por `scripts/microstructure_collector.py`.

---

## 🚀 2. Processos Operacionais e Supervisor Unificado

A operação contínua é orquestrada por [`scripts/system_supervisor.py`](file:///home/eudespatricio/ia_trader/scripts/system_supervisor.py), que adota PIDs existentes e gerencia os **4 serviços** oficiais (incluindo túnel único para a porta `5000` e deduplicação automática de túneis `cloudflared` duplicados para `http://127.0.0.1:5000`):

```bash
cd /home/eudespatricio/ia_trader
.venv/bin/python scripts/system_supervisor.py run
# Inspeção sob demanda:
.venv/bin/python scripts/system_supervisor.py status
```

| Serviço (`SystemSupervisor`) | Comando / Script | Função / Porta |
| :--- | :--- | :--- |
| **`flask_dashboard`** | `flask_interface.py 5000` | Dashboard & API REST em `http://127.0.0.1:5000` |
| **`paper_trading_daemon`** | `scripts/run_paper_simulation.py 0 15` | Motor de Paper Trading, Exit Ladder e retreino ML em subprocesso isolado |
| **`cloudflare_tunnel`** | `bin/cloudflared tunnel --url http://127.0.0.1:5000` | Túnel único dedicado à porta `5000` |
| **`microstructure_collector`** | `scripts/microstructure_collector.py` | Coleta contínua de LOB, `tick_agg`, `derivs` e `binance_series` |

Para checar os processos ativos e o estado do supervisor:
```bash
ps aux | grep -E "system_supervisor|flask_interface|run_paper_simulation|microstructure_collector|cloudflared" | grep -v grep
cat datasets/supervisor_state.json
```

---

## 🔐 3. Segurança do Dashboard & Telemetria

- **Leitura:** Consultas de mercado/telemetria no `flask_interface.py` utilizam conexões SQLite `mode=ro`.
- **Proteção Loopback / JWT em Rotas Privilegiadas e Mutáveis:** Acesso direto via loopback (`127.0.0.1` / `::1`) **sem** cabeçalhos de proxy (`X-Forwarded-For`, `X-Real-IP`, `Forwarded`, `CF-Connecting-IP`, `True-Client-IP`, `CF-Ray`) é permitido localmente; requisições vindas através de túnel/proxy ou IP remoto **exigem** `Authorization: Bearer <access_token>` válido emitido por `POST /login` (caso contrário retornam `403` antes de qualquer efeito colateral):
  - `GET/POST /api/config`
  - `POST /api/simulation/settings`
  - `POST /api/telemetry/circuit-breaker/reset`
  - `POST /api/telemetry/emergency-stop`
  - `POST /api/voice/command`
  - `GET/POST /api/refresh-symbol/<symbol>/<timeframe>`

### Endpoints de Healthcheck (Loopback)
- **Health:** `curl -s http://127.0.0.1:5000/health`
- **Status Geral:** `curl -s http://127.0.0.1:5000/api/status`
- **Paper Trading:** `curl -s http://127.0.0.1:5000/api/paper-trading/status`
- **Telemetria de Performance:** `curl -s http://127.0.0.1:5000/api/telemetry/performance`
- **Relatório do Piloto (RO):** `.venv/bin/python scripts/pilot_report.py`

---

## 🧪 4. Testes, Isolamento e Linter

A suíte é configurada via [`pytest.ini`](file:///home/eudespatricio/ia_trader/pytest.ini) (`testpaths = tests`) e isolada por [`tests/conftest.py`](file:///home/eudespatricio/ia_trader/tests/conftest.py) contra mutações no `.env` e nos bancos de produção (`datasets/market_cache.db` e `datasets/microstructure.db`).

```bash
cd /home/eudespatricio/ia_trader
./run_tests.sh
# ou diretamente:
.venv/bin/pytest -q

# Verificação estática estrita:
.venv/bin/python scripts/repo_linter.py --strict
```
