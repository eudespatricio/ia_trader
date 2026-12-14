# 🤖 IA Autônoma para Trading (IA Trader)

> **Documento Oficial de Arquitetura, Governança e Manual de Engenharia**  
> **Operação Atual:** Piloto em **Paper Trading** (zero capital real; critérios objetivos em [docs/CRITERIOS_APROVACAO_PILOTO.md](file:///home/eudespatricio/ia_trader/docs/CRITERIOS_APROVACAO_PILOTO.md))  
> **Restrição Pétrea:** Custo Zero de Dados (APIs públicas gratuitas & cache SQLite local)

---

## 📑 Sumário Executivo

O **IA Trader** é um sistema de pesquisa quantitativa e simulação autônoma em **Paper Trading** para o mercado de criptoativos, com dimensionamento dinâmico de alavancagem (`leverage_policy.py`) e controle estrito de risco (`rollback_guard.py`). Toda execução atual ocorre em ambiente simulado local ([`smart_trade.py`](file:///home/eudespatricio/ia_trader/smart_trade.py) e [`scripts/run_paper_simulation.py`](file:///home/eudespatricio/ia_trader/scripts/run_paper_simulation.py)), sem envio de ordens reais nem transferência entre carteiras de corretora.

A tomada de decisão é conduzida por um **Comitê Deliberativo Multi-Agente** composto por agentes especialistas independentes (Técnico, Fluxo/Microestrutura, Sentimento, Macroeconomia, On-Chain e Sentinela de Risco com poder de veto), orquestrados pelo [`core.py`](file:///home/eudespatricio/ia_trader/core.py) e enriquecidos causalmente via [`data/live_context_enricher.py`](file:///home/eudespatricio/ia_trader/data/live_context_enricher.py).

---

## 🛡️ A Regra de Ouro da Engenharia (Golden Rule)

Todo desenvolvimento e evolução deste ecossistema segue três invariantes:

1. **Custo Zero de Dados (Free Data Mandate):** Uso exclusivo de fontes públicas gratuitas com cache local em SQLite (`datasets/market_cache.db` e `datasets/microstructure.db`).
2. **Ausência de Lookahead Bias (Vazamento Temporal):** Enriquecimento macro/sentimento/on-chain estritamente causal (D-1 via `LiveContextEnricher`), velas abertas descartadas antes da decisão e validação walk-forward purgada com embargo (`model_trainer.py`).
3. **Isolamento de Processos, Segurança e Falsificabilidade:** O daemon de Paper Trading (`scripts/run_paper_simulation.py`) e o coletor (`scripts/microstructure_collector.py`) rodam sob supervisão do [`scripts/system_supervisor.py`](file:///home/eudespatricio/ia_trader/scripts/system_supervisor.py). O painel [`flask_interface.py`](file:///home/eudespatricio/ia_trader/flask_interface.py) lê os bancos em modo `READ-ONLY` e exige loopback direto sem cabeçalhos de proxy ou token JWT válido nas rotas mutáveis/privilegiadas (`/api/config`, `/api/simulation/settings`, `/api/telemetry/circuit-breaker/reset`, `/api/telemetry/emergency-stop`, `/api/voice/command`, `/api/refresh-symbol/...`).

---

## 🏛️ Arquitetura do Sistema: Comitê de Decisão Multi-Agente

```mermaid
flowchart TD
    subgraph DataSources["Fontes Públicas Ativas (Custo Zero)"]
        D1["Bitget API Pública (OHLCV, Order Book L2, Derivativos)"]
        D2["Binance API Pública (OHLCV, Funding, OI, Taker Buy/Sell, Long/Short)"]
        D3["Yahoo Finance (DXY, VIX, S&P 500)"]
        D4["DefiLlama API (Stablecoins & TVL)"]
        D5["Alternative.me (Fear & Greed Index)"]
    end

    subgraph DataLayer["Camada de Dados, Coleta & Enriquecimento"]
        MC["scripts/microstructure_collector.py -> datasets/microstructure.db"]
        DL["data/data_loader.py -> datasets/market_cache.db (WAL)"]
        LCE["data/live_context_enricher.py (Contexto Causal D-1 + Microestrutura)"]
        FE["data/feature_engineering.py (Indicadores Locais)"]
    end

    subgraph AgentCouncil["Comitê de Agentes Especialistas"]
        A1["TechnicalAgent (TA + ML Walk-Forward)"]
        A2["OrderFlowAgent (OI, Funding, Book, Taker Imbalance)"]
        A3["SentimentAgent (Fear & Greed Index)"]
        A4["MacroAgent (DXY, VIX, S&P 500 D-1)"]
        A5["OnChainAgent (DefiLlama Stablecoins & TVL D-1)"]
        A6["RiskSentinelAgent (VETO Determinístico)"]
    end

    subgraph Orchestrator["Orquestrador Central (core.py)"]
        CJ["consensus_judge.py (Consenso Ponderado)"]
        LLM["antigravity_cli_arbiter.py / chatgpt_assistant.py (Árbitro com Fallback)"]
        SG["signal_generator.py (SL/TP Dinâmico ATR)"]
    end

    subgraph Execution["Paper Trading, Auditoria & Monitoramento"]
        ST["smart_trade.py (PaperTradingEngine + Exit Ladder)"]
        BT["backtesting.py (Validação com Custos & Funding)"]
        PT["performance_tracker.py (Auditor PnL Único)"]
        RB["rollback_guard.py (Circuit Breakers & Rollback)"]
        UI["flask_interface.py (Painel Read-Only + Loopback/JWT)"]
    end

    D1 & D2 --> DL
    D1 & D2 --> MC
    D3 & D4 & D5 --> LCE
    DL & MC --> LCE
    DL --> FE --> LCE --> AgentCouncil
    AgentCouncil --> CJ
    A6 -->|Veto Imediato| CJ
    CJ -.->|Ambiguidade| LLM
    LLM -.-> CJ
    CJ --> SG
    SG --> ST & BT
    ST --> PT --> UI
    PT --> RB
```

---

## 👥 Especialidades do Comitê de Agentes

Cada agente implementa `BaseAgent` e retorna `AgentSignal(direction, confidence, weight, rationale)`:

1. **Agente Técnico/Quantitativo (`TechnicalAgent`):**
   - *Insumos:* Velas OHLCV locais, indicadores técnicos (`ta`, `numpy`), estrutura de mercado e modelos ML calibrados em `models/` (`model_trainer.py`).
2. **Agente de Fluxo & Microestrutura (`OrderFlowAgent`):**
   - *Insumos:* Open Interest, Funding Rates (`datasets/market_cache.db`) e profundidade de livro L2, spread, imbalance de agressão e basis coletados em tempo real por `scripts/microstructure_collector.py` em `datasets/microstructure.db` (via `LiveContextEnricher`).
3. **Agente de Sentimento (`SentimentAgent`):**
   - *Insumos:* Índice Fear & Greed (`alternative.me`) com histórico causal injetado por `LiveContextEnricher`.
4. **Agente Macroeconômico (`MacroAgent`):**
   - *Insumos:* DXY, VIX e S&P 500 via Yahoo Finance (`macro_daily_history`), aplicados estritamente com defasagem D-1 via `LiveContextEnricher`.
5. **Agente On-Chain & DeFi (`OnChainAgent`):**
   - *Insumos:* Fluxo de suprimento circulante de stablecoins e TVL via DefiLlama (`macro_daily_history`), aplicados causalmente D-1 via `LiveContextEnricher`.
6. **Agente Sentinela de Risco (`RiskSentinelAgent` - PODER DE VETO):**
   - *Insumos:* `atr_14` vs `atr_median`/`atr_sma`, `volume` vs `volume_sma`, `spread_pct` (microestrutura) e janela de eventos macro (`is_cpi_fomc_window` em `macro_events_calendar`).
   - *Responsabilidade:* Veta operações por `VOLATILITY_SPIKE`, `ILLIQUIDITY`, `WIDE_SPREAD` ou `SCHEDULED_MACRO_EVENT`, forçando `HOLD`.

---

## 📁 Estrutura Principal do Repositório

```text
/ia_trader
├── README.md                          # Guia mestre de arquitetura e governança
├── HANDOVER.md                        # Guia operacional de serviços e healthchecks
├── CRONOGRAMA_MODULAR.md              # Planejamento das fases modulares
├── EVOLUTION_LOG.md                   # Registro contínuo de auditoria e entregas
├── pytest.ini                         # Configuração oficial do pytest (testpaths=tests)
├── run_tests.sh                       # Runner da suíte (.venv/bin/pytest)
├── core.py                            # Orquestrador Central do comitê
├── backtesting.py                     # Validador histórico com custos, slippage e funding
├── smart_trade.py                     # PaperTradingEngine e Smart Trade Exit Ladder
├── consensus_judge.py                 # Deliberação ponderada + árbitro LLM opcional
├── antigravity_cli_arbiter.py         # Integração headless com Antigravity CLI (`agy`)
├── flask_interface.py                 # Dashboard Plotly (SQLite RO + guarda loopback/JWT)
├── learning_tracker.py                # Memória episódica, calibração e retreino ML
├── model_trainer.py                   # Walk-Forward purgado, calibração Platt/Isotônica
├── performance_tracker.py             # Consolidação de PnL por position_id (taxas entrada/saída)
├── rollback_guard.py                  # Circuit breakers e rollback defensivo
├── /agents                            # Agentes do comitê + GoldenPotAgent + RegimeClassifier
├── /data                              # DataLoader, integrações, FeatureEngineer e LiveContextEnricher
├── /scripts                           # Daemon paper, supervisor, coletor microestrutura, pilot_report
├── /datasets                          # market_cache.db, microstructure.db e reports/
├── /models                            # Artefatos ML (.joblib)
└── /tests                             # Suíte automatizada (inclui tests/parity/)
```

---

## 🚀 Como Executar o Sistema e Validar o Piloto

### 1. Supervisor Unificado (Produção Paper Trading)
```bash
# Inicia e monitora os 4 serviços (Flask :5000, Paper Daemon, Cloudflare Tunnel :5000, Collector):
.venv/bin/python scripts/system_supervisor.py run

# Consulta estado consolidado:
.venv/bin/python scripts/system_supervisor.py status
```

### 2. Relatório Objetivo do Piloto (Somente Leitura)
Os critérios objetivos e falsificáveis do piloto estão congelados em [docs/CRITERIOS_APROVACAO_PILOTO.md](file:///home/eudespatricio/ia_trader/docs/CRITERIOS_APROVACAO_PILOTO.md) (custo estresse de 0,08% por perna sobre fills reais, Sharpe anualizado, DSR, Wilson CI e reconciliação de ledger):
```bash
.venv/bin/python scripts/pilot_report.py
```

### 3. Execução da Suíte de Testes e Linter
```bash
# Suíte completa (herda pytest.ini, incluindo tests/parity/):
./run_tests.sh
# ou:
.venv/bin/pytest -q

# Auditoria estática estrita:
.venv/bin/python scripts/repo_linter.py --strict
```

---

## 🔍 Notas Recentes de Auditoria e Piloto

- **Critérios e Escopo do Piloto:** Avaliação contínua sob [docs/CRITERIOS_APROVACAO_PILOTO.md](file:///home/eudespatricio/ia_trader/docs/CRITERIOS_APROVACAO_PILOTO.md) e [docs/HIPOTESES_PRE_REGISTRADAS.md](file:///home/eudespatricio/ia_trader/docs/HIPOTESES_PRE_REGISTRADAS.md); `scripts/pilot_report.py` lê `datasets/market_cache.db` em modo estritamente `mode=ro`.
- **Parity & Enriquecimento Causal:** [`LiveContextEnricher`](file:///home/eudespatricio/ia_trader/data/live_context_enricher.py) alimenta baselines de risco (`volume_sma`, `atr_median`), macro D-1 (`DXY`, `VIX`, `SP500`), sentimento (`Fear & Greed`) e on-chain (`DefiLlama`) tanto em execução live quanto nos testes de paridade (`tests/parity/test_backtest_vs_paper_parity.py`).
- **Infraestrutura & Segurança:** `scripts/system_supervisor.py` faz deduplicação estrita de túneis `cloudflared` apontando para `http://127.0.0.1:5000`; `flask_interface.py` bloqueia rotas mutáveis/privilegiadas atrás de proxy sem JWT válido.
