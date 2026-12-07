# 📋 Registro de Mudanças (Changelog) - IA Trader

Todas as alterações notáveis deste projeto são documentadas neste arquivo de acordo com as diretrizes do [Keep a Changelog](https://keepachangelog.com/pt-BR/1.0.0/) e aderentes ao [Semantic Versioning](https://semver.org/lang/pt-BR/).

---

## [1.0.24] - 2026-12-07 - Patch S8 (Pré-Onda): Direcionamento de Árbitro Gemini para Antigravity CLI & Retirada do DeepSeek

### Changed
- **Árbitro LLM via Antigravity CLI Oficial (`antigravity_cli_arbiter.py`, `chatgpt_assistant.py`, `scripts/run_paper_simulation.py`):** Adicionado adaptador headless oficial (`agy -p --output-format json --json-schema --disable-slash-commands --settings '{"agentMode":""}'`) com sanitização de chaves externas (`GEMINI_API_KEY`, `GOOGLE_API_KEY`, `DEEPSEEK_API_KEY`), diretório sandbox isolado, proteção contra re-tentativas em cadeia em erro de autenticação (`AntigravityAuthError` + cooldown `300s`) e cascata `gemini-4-hydrogen-low -> gemini-4-carbon-low -> gemini-4-neon-low` (`timeout_primario=15.0s`) como provedor padrão no daemon (`LLM_ARBITER_PROVIDER=antigravity`, override legado `=gemini` preservado).
- **Política Global de Provedores:** DeepSeek desativado por padrão nas configurações/ferramentas locais (`LLM_ENABLE_DEEPSEEK=1` apenas para reativação explícita) e todo fluxo Gemini direcionado ao Antigravity.

## [1.0.23] - 2026-12-06 - Patch S7 (Fechamento Evolutivo): Histerese 15m, Heartbeat BTC, Dedup DIRECTIONAL, Shadow Conservador & Consolidação (`47c1210..896cc06`)

### Added
- **Histerese de Regime Rápido `15m` (`agents/regime_classifier.py`, `S7-AUD-01` / `IMP-01`):** Exportada função pura `should_hold_fast_regime(...)` (também exposta como `staticmethod` em `MarketRegimeClassifier`) e parâmetros opcionais `fast_regime_min_hold_ms=900_000` / `fast_regime_exit_cvd_usd=0.0` em `MarketRegimeClassifier.__init__`, mantendo transições rápidas `BULL_TREND`/`BEAR_TREND` via `[FAST_15M_HYSTERESIS_HOLD]` (`confidence=0.70`, `metrics["fast_hysteresis_hold"]=1.0`) por `min_hold` ou momentum intacto (reduz whipsaws `<=15m` de `11 -> 4`, `-63,6%` em replay 7d e elimina oscilação 4-flips-em-7m). Reset determinístico quando o base `1h` resolve para `HIGH_VOLATILITY_PANIC`/`BULL_TREND`/`BEAR_TREND`.
- **Observabilidade de Sucesso do Árbitro LLM (`consensus_judge.py`):** Log `INFO` explícito (`Árbitro LLM auditou discórdia: base=%s -> final=%s (conf=%.2f) | %s`) imediatamente antes do retorno `llm_arbitrated=True` em `judge_async()`.
- **Shadow Conservador Não-Bloqueante em `FlowThesisInversionManager` (`scripts/run_paper_simulation.py`, `S7-AUD-03`):** Instanciado `FlowThesisInversionManager(config=FlowEarlyCutConfig.conservative(), ...)` mantendo `enable_flow_early_cut=False`; adicionado `enable_flow_early_cut_shadow_log` (padrão `not is_fake_loader`) com log deduplicado `[SHADOW FLOW_EARLY_CUT]` por `(pos_id, snapshot_ts_ms)` (poda `> 500`) sem jamais chamar `engine.close_position()`.
- **Datas Macro Oficiais Mar/2027 (`scripts/fetch_phase4_aux_history.py`):** Adicionadas `FOMC 2027-03-17` e `CPI 2027-03-10` ao calendário Q1 2027.
- **Fechamento do Marco `S7_PATCH` & Abertura `S8_PATCH` (`performance_tracker.py`):** `S7_PATCH` consolidado como `v1.0.19–v1.0.23` (`2026-11-30..2026-12-06`) e adicionado marco contíguo `S8_PATCH` (`start_date="2026-12-07"`, `end_date=None`).

### Changed
- **Consolidação dos Commits Pós-`v1.0.22` na Janela S7 (`47c1210..896cc06`):**
  - `47c1210`: Alinhamento do relógio de taker por timeframe de estratégia e isolamento do veto de funding 30d em `OrderFlowAgent`.
  - `03e1f46`: Guarda anti-colapso no retreino `15m SCALP` (`f1_macro`/`emit_rate`) e higiene determinística `GOLDEN_POT 5m` (fallback Bitget único em stale).
  - `3163d48`: Persistência da atribuição causal Wave T5 (`trade_causal_attribution`), neg-cache `HTTP 400` no coletor `binance_series` e paridade de testes.
  - `927835f`: Sincronia de relógio `5m` do scanner `GOLDEN_POT` e adoção de `SWING_4H CH1` trailing Chandelier com `ATR14` vivo em barras `4h` fechadas (`OOS PF 1.167 -> 1.440`, `FULL PF 1.360 -> 1.583`, `DSR 0.998`).
  - `896cc06`: Fallback REST `5m` klines CVD para `GOLDEN_POT`, persistência de swing pots, dedup de logs no coletor e paridade `CH1` no `Swing4HMetaSizer`.
- **Retenção Conservadora de Modelos ML Staged (`2026-12-06`, `datasets/reports/s7_closure_20261206/02_ml_calibration_retrain.json`):** Todos os 4 candidatos staged (`lgbm_model_v1`, `rf_model_v1`, `lgbm_15m_v1`, `rf_15m_v1`) foram **retidos (`NO-GO / RETAIN_PRODUCTION`)** pelos gates `evaluate_challenger_joint` e econômico Wave T5; nenhum `.joblib` de produção foi alterado.

### Fixed
- **Heartbeat `BTCUSDT` `market_regime` com Posição `DIRECTIONAL` Aberta (`scripts/run_paper_simulation.py`, `S7-AUD-05`):** Adicionado `_btc_regime_open_pos_bar_id` para atualizar `_update_btc_regime(..., df_1h=df_feat)` uma vez por barra `1h` mesmo quando `BTCUSDT` já possui posição `DIRECTIONAL` aberta antes do skip por `margin`.
- **Deduplicação por Barra `DIRECTIONAL 1h` & `sub_rule='directional_near_sr'` (`scripts/run_paper_simulation.py`, `S7-AUD-04` / `IMP-02`):** Adicionado cache `_directional_rejected_bars` (poda `> 500`) para rejeições determinísticas da barra `1h` fechada (`committee_disagree`, `veto`, `low_confidence`), curto-circuitando antes de `evaluate_multi_strategy` (~105× menos reavaliações redundantes por barra). Bloqueios S/R (`_directional_near_sr_blocked`) **não** são cacheados permanentemente para preservar a liberação de rompimento intra-hora `>= 0,15%` (Wave T3a), mas deduplicam log + contrafactual por `(sym, bar_id, direction)` via `_directional_sr_logged_bars` com `sub_rule="directional_near_sr"`.

---

## [1.0.22] - 2026-12-01 - Patch S7 (Evolutivo): Hotfixes Pós-Shadow 2h (GP Dedup 5m, CF Regime/Sub-Rule & Lock Snapshot T6)

### Fixed
- **Dedup de Barra Terminal `5m` & `stale_candle` no `GOLDEN_POT` (`scripts/run_paper_simulation.py`):** Adicionado `self._gp_terminal_bars` para pular imediatamente re-fetches e re-avaliações repetidas dentro dos `120s` iniciais de uma mesma barra `5m` após desfechos determinísticos (`no_trigger`, `gp_timing_guard`, `gp_btc_macro`, `climax_exhaustion`, `cooldown`, `bar_limit`, `committee`, `executed`), preservando re-tentativas transitórias de `_flow_gate`. Em `stale_candle` para `bar_id >= expected_closed_bar_id`, marca a barra avaliada/terminal após o 1º registro (eliminando 11+ fetches redundantes por ciclo enquanto mantém recuperação imediata se o candle estiver genuinamente atrasado).
- **`regime` e `sub_rule` no `counterfactual_ledger` (`scripts/run_paper_simulation.py`):** Adicionado `_resolve_current_regime()` lendo os atributos reais de `MarketRegimeClassifier` (`_last_classification.regime`, `_last_persisted_regime`, além de `last_regime` e `_last_btc_regime`), corrigindo o fallback silencioso para `"UNKNOWN"` em rejeições `GOLDEN_POT`; propagados `sub_rule` em `gp_timing_guard` (ex.: `btc_cvd_15m_bullish`) e `gp_btc_macro_bearish`/`gp_btc_macro_bullish`.
- **Thread-Safety em `check_flow_early_cuts` (`scripts/run_paper_simulation.py`):** Captura de snapshot escalar imutável de todos os campos de `PaperPosition` dentro de `with self.engine._lock:` antes de avaliação em worker thread (`asyncio.to_thread`), fechando o gap P2 em `docs/gaps.md`.
- **Suíte Independente (`tests/test_s7_shadow_fixes.py`):** 16 testes comportamentais isolados cobrindo dedup `5m`, `_flow_gate` transitório, `stale_candle` atual vs atrasado, resolução real de regime/sub_rule no `counterfactual_ledger` e mutação concorrente pós-lock em `check_flow_early_cuts`.

---

## [1.0.21] - 2026-12-01 - Patch S7 (Evolutivo): Ondas T1–T6 (Blindagem Blue-Sky/Stale/4h/Microestrutura, Regime Rápido 15m, GP Timing Guards, ML v3 Two-Stage, Counterfactual Ledger & Book Desaturated)

### Added
- **Wave T2c — Leitores Fail-Closed de Microestrutura (`data/microstructure_reader.py`, `funding_carry.py`):** `IndexPriceStaleGuard` (detecta congelamento de `derivs.index_price` com `>= 3` ticks e aciona fallback Binance / `NULL` fail-closed em `scripts/microstructure_collector.py`), `MicrostructureReader` com TTL estrito (`BOOK_MAX_AGE_S=120s`, `DERIVS_MAX_AGE_S=180s`), fixação de símbolos com posição `OPEN` em `active_symbols` (`get_open_position_symbols`, `resolve_active_symbols`, `sync_active_symbols_table`), `validate_live_carry_snapshot()` e flag `book_stale` no `flask_interface.py`.
- **Wave T3b/T3c — Regime Rápido `15m` & Timing Guards de `GOLDEN_POT` (`agents/regime_classifier.py`, `agents/gp_timing_guard.py`, `agents/golden_pot_agent.py`):** `detect_fast_regime_transition()` (`15m` EMA/ADX + `BTC CVD 60m`) integrado ao `_update_btc_regime`, coerência de sinal VWAP no breakout GP (`GP_SWING_BREAKOUT_MAX_VWAP_DIST_PCT=10%`) e `evaluate_gp_timing_guards()` ativo em produção (`enforce_gp_timing_guards=True`) bloqueando entradas contra-squeeze/funding extremo e registrando motivo `gp_timing_guard` no `signal_funnel`.
- **Wave T4 — Features ML v3, Arquitetura Two-Stage & Retreino `15m` (`data/ml_features_v3.py`, `ml_two_stage.py`, `scripts/train_15m_scalp_models.py`, `scripts/eval_t4_two_stage_ab.py`):** Feature set `v3` com microestrutura live + RS vs BTC, `TwoStageMetaModel` (direção + meta-labeling purgado), integração de `_run_daily_ml_retrain_15m()` no ciclo de 24h do daemon e geração de challengers slim em `models/challengers/` (retidos por gate rigoroso `BSS=-0.0738 <= 0`).
- **Wave T5 — Counterfactual Ledger & Decomposição Causal (`counterfactual_ledger.py`, `learning_attribution.py`, `learning_tracker.py`):** Tabelas `counterfactual_ledger` (com registro em rejeições live e pontuação periódica `COUNTERFACTUAL_SCORE_INTERVAL_S=900s` zero-lookahead em `scripts/run_paper_simulation.py`) e `trade_causal_attribution`, além de `recalibrate_agent_weights_hierarchical()`, `evaluate_challenger_economic()` (ativo no `ModelEvolutionManager`) e `load_hard_negative_events()`.
- **Wave T6 — Imbalance Desaturado por Bandas bps & Gestão Ativa (`data/book_imbalance.py`, `agents/active_position_manager.py`):** `compute_cascaded_depth_notionals()` e `compute_bps_band_imbalance_from_levels()` ativos no coletor e `TapeReadingAgent` (eliminando saturação `±1.00` em pares de tick largo); `FlowThesisInversionManager` integrado ao daemon com `enable_flow_early_cut=False` por padrão até fechamento de shadow 24h.
- **Marco `S7_PATCH` na Evolução do Dashboard (`performance_tracker.py`) & Suítes TDD Independentes (`tests/test_wave_t1_t2_p0_hardening.py` .. `tests/test_wave_t6_micro_active_mgmt.py`):** `PATCH_MILESTONES` atualizado com `S6_PATCH` fechado em `2026-11-29` e `S7_PATCH` (`v1.0.19–v1.0.21`) a partir de `2026-11-30`; 52 testes comportamentais novos para T1–T6 e scripts de replay read-only `scripts/eval_t3..t6*.py`.

### Fixed
- **Wave T1 — Blue-Sky `NaN`-Tail Drop (`data/feature_engineering.py`):** `clean_features(drop_na=True)` isola `OPTIONAL_STRUCTURE_COLUMNS` (`nearest_bsl/ssl`, `dist_resistance/support_pct`) do `dropna()` global, removendo apenas o prefixo de warmup das colunas core e preservando 100% da vela live em rompimentos; adicionadas guardas para `stoch_k` e `bb_pband` planos.
- **Wave T2a/T2b — Self-Heal `4h` & Eliminação de `stale_bar` Crônico (`data/data_loader.py`, `scripts/run_paper_simulation.py`):** `DataLoader.get_candles()` com busca incremental e self-heal `4h` a partir de `1h` (`sync_4h_from_1h` / `persist_resampled_4h`), sync assíncrono desacoplado de velas, limiares alinhados (`GP=120s`, `SCALP=180s`, `SWING_4H=900s`), deduplicação por barra avaliada e desativação de `allow_gp_unavailable_fallback` em produção.
- **Wave T3a — Filtro S/R Direcional Live (`scripts/run_paper_simulation.py`):** `_directional_near_sr_blocked()` avalia contra o preço live (`RealtimePriceTracker.peek`) e libera rompimentos reais (`DIRECTIONAL_SR_BREAKOUT_CLEAR_PCT=0.15%`).
- **Wave T4a — Higiene ML (`model_trainer.py`):** Exclusão de `DEAD_ML_FEATURES` (`ob_spread`, `ob_imbalance`, `macro_cpi`, `macro_fedfunds`, `macro_sp500`), regularização LGBM/RF/ET (`min_samples_leaf=50`, `subsample=0.7`, `colsample_bytree=0.6`) e remoção de arrays OOS brutos dos artefatos `.joblib` (`_slim_eval_metrics`).
- **Fixture `circuit_breaker_state` (`tests/test_reset_pilot.py`):** Atualizado `INSERT` do fixture para 8 colunas (`loss_streak_baseline` introduzida em `v1.0.20`).

---

## [1.0.20] - 2026-11-30 - Patch S7 (Evolutivo): Blindagem Pós-Mortem (Ridge Shrinkage/Floor, Bloqueio OnChain+Technical, Filtro S/R Direcional & Reset Limpo de Streak)

### Added
- **Filtro `NO_NEAR_SR` na entrada `DIRECTIONAL 1h` (`scripts/run_paper_simulation.py`):** Adicionadas constante `DIRECTIONAL_MIN_DIST_SR_PCT = 0.50`, flags configuráveis `enforce_directional_sr_filter=True` / `directional_min_dist_sr_pct=0.50` e helper `_directional_near_sr_blocked()` (bloqueia `SELL` com `dist_support_pct < 0.50%` e `BUY` com `dist_resistance_pct < 0.50%`, com *fail-open* quando o nível estrutural `nearest_ssl`/`nearest_bsl` é ausente/`NaN`). Validado OOS 2025–2026 (`PF 0.80 -> 0.85`, `MaxDD -16pp` nos dois anos).
- **Persistência de `loss_streak_baseline` no `RollbackGuard` (`rollback_guard.py`, `flask_interface.py`):** Nova coluna migrada automaticamente em `circuit_breaker_state`, permitindo que `reset_circuit_breaker(current_loss_streak=..., current_equity=...)` e `/api/telemetry/circuit-breaker/reset` zerem de forma persistente a contagem de perdas consecutivas e o drawdown diário sem apagar trades históricos nem re-disparar `COOLDOWN` na leitura seguinte; o baseline limpa automaticamente assim que um `WIN` encerra a sequência antiga.
- **Relatório OOS Consolidado (`datasets/reports/postmortem_20261130_losses_ablation_oos.json`) & Suíte TDD Independente (`tests/test_patch_s7_postmortem_hardening.py`):** Registro completo das ablações 2025–2026 + 15m intrabar (incluindo hipóteses refutadas: Early BE, `CAP1`, gate rígido `SentimentAligned` com `DSR=0.002` e corte `book_imb_10>=0.05` com `p=0.1818`).

### Changed
- **Endurecimento do Ridge no Auto-Learner (`learning_tracker.py`):** `MIN_SAMPLES_FOR_WEIGHTS` elevado de `5` para `12`, `RIDGE_LAMBDA` de `0.20` para `0.50`, `MAX_CALIBRATED_WEIGHT` ajustado de `2.50` para `2.00` e piso dedicado `PRIMARY_AGENT_MIN_WEIGHT = 0.50` para agentes primários (`TechnicalAgent`, `OrderFlowAgent`) aplicado nos limites do otimizador, pós-normalização e na leitura (`get_calibrated_weights_for_regime`), eliminando o colapso observado (`TechnicalAgent -> 0.19`). Validado causalmente OOS em 2025 e 2026.
- **Bloqueio de Consenso `TechnicalAgent + OnChainAgent` Isolado (`consensus_judge.py`):** Adicionado `block_onchain_tech_only=True` em `ConsensusJudge`, retornando `HOLD` quando apenas `TechnicalAgent` e `OnChainAgent` votam a direção alvo sem confirmação de `OrderFlowAgent`, `MacroAgent` ou `SentimentAgent` (pior combinação relevante do comitê: `n=1193`, `WR 33.9%`, `PF 0.59`, `-380R` OOS).

---

## [1.0.19] - 2026-11-30 - Patch S7 (Evolutivo): Árbitro Gemini Qualidade-Primeiro com Cascata Multi-Modelo, Gate Anti-No-Op & Deduplicação de Barras Fechadas

### Added
- **Cascata Multi-Modelo no Árbitro Gemini (`chatgpt_assistant.py`, `scripts/run_paper_simulation.py`):** Adicionado suporte a `fallback_models` / `GEMINI_ARBITER_FALLBACK_MODELS` e `gemini-decision-1` (REST `v1beta/decisions`, escolha categórica com probabilidades calibradas), com seleção automática de `thinking_level` compatível por família (`low` para `gemini-4-*`/`gemini-3.8-flash`; `minimal` para `gemini-3.6-flash`/`gemini-3.5-flash-lite`/`gemini-3.1-flash-lite`).
- **Suíte TDD Independente (`tests/test_patch_s7_arbiter_and_dedup.py`):** Contratos comportamentais para cascata qualidade-primeiro (`gemini-4-hydrogen` → `gemini-3.6-flash` → `gemini-3.5-flash-lite` → `gemini-decision-1`), guarda anti-no-op de `HOLD` em `ConsensusJudge.judge_async`, e deduplicação por barra fechada em `SCALP` e `GOLDEN_POT`.

### Changed
- **Configuração Qualidade-Primeiro no Daemon (`scripts/run_paper_simulation.py`):** Timeout primário do `ChatGPTAssistant` elevado de `5.0s` para `8.0s` (`gemini-4-hydrogen` `low`, eliminando timeouts em picos medidos de `6.85s`), cascata padrão configurada para `gemini-4-hydrogen -> gemini-3.6-flash -> gemini-3.5-flash-lite -> gemini-decision-1`, e `consensus_judge.llm_timeout_seconds` ajustado para `>= 16.5s` (orçamento total seguro da cascata).

### Fixed
- **Chamadas LLM No-Op sobre `HOLD` (`consensus_judge.py`):** `ConsensusJudge.judge_async()` agora retorna imediatamente quando `base_decision.direction not in ("BUY", "SELL")`, eliminando chamadas inúteis ao Gemini cuja resposta era 100% descartada pela guarda P0 de não-criação de direção.
- **Reavaliação e Logs Repetidos por Barra Fechada (`scripts/run_paper_simulation.py`):** Adicionado cache com poda automática (`> 500` chaves) para rejeições determinísticas da mesma vela fechada em `SCALP` (`_scalp_rejected_bars`: `low_confidence` ML 15m, `no_trigger`, `committee_disagree`/`veto`, com short-circuit pré-fetch na janela `SCALP_STALE_BAR_MAX_AGE_MS` — elimina repetição de `8x` como observado em `DOGEUSDT`) e no comitê do `GOLDEN_POT` (`_gp_committee_rejected_bars` por `(symbol, bar_id, direction)` — evita re-invocar comitê/Gemini múltiplas vezes na mesma vela de `5m` como observado em `EVAAUSDT`).

---

## [1.0.18] - 2026-11-29 - Patch S6 (Final — rodando na S7): Promoções Validadas OOS (SCALP M3_SUBSET, ML 1h 8 Majors Platt, SWING_4H Meta-Sizer Ativo & GP G4 + Trail 1.2x)

### Added
- **Suíte TDD Independente (`tests/test_patch_s7_promotions.py`, `14` testes via `flash` em janela limpa):** Contratos comportamentais cobrindo `SCALP_SYMBOLS` (`M3_SUBSET`), `corr_cap` por estratégia em `SCALP` e `SWING_4H`, `ML_1H_TRAINING_SYMBOLS` (8 majors) + retreino conjunto `lgbm`/`rf`, refresh periódico 4h de `XRP/AAVE` e pré-retreino 8M (`_refresh_training_majors_1h`), `Swing4HMetaSizer` 8 majors com invariância zero-lookahead e escalonamento real de `margin`/`notional` em modo `active` (`risk_per_trade_pct=0.01`), e defaults `GOLDEN_POT` (`enforce_gp_btc_macro=False`, `trail_atr_mult=1.2`) + switches de rollback.
- **Relatórios OOS de Gate (`datasets/reports/gate_20261129_scalp_m3_s2_oos.json`, `datasets/reports/gate_20261129_swing4h_meta_oos.json`):** Validação zero-leakage com `corr_cap`, MaxDD%, PBO (CSCV-10) e DSR antes de cada promoção.

### Changed
- **P0/P1 #1 — `SCALP 15m` Expandido para `M3_SUBSET` (`scripts/run_paper_simulation.py`, `scripts/microstructure_collector.py`):** Definido `SCALP_SYMBOLS = ("ETHUSDT", "SOLUSDT", "BTCUSDT", "LINKUSDT", "NEARUSDT", "DOGEUSDT")` (excluindo `AAVEUSDT`/`XRPUSDT`), mantido `SCALP_ML15_MIN_PROB = 0.45` (`S0_PROD` superou `S2_DIR_ONLY` em IS `PF 1.29 vs 1.04`, OOS `PF 2.86 vs 1.69`, `MaxDD 2.38% vs 5.71%`, `Sharpe +3.54 vs +3.02`, `DSR 0.849 vs 0.730`, mantendo modelos 15m 3M), adicionada trava direcional `MAX_SAME_DIR_MAJORS = 2` via `_count_open_same_dir_majors(..., strategy_type="SCALP")` e expandido `BASE_SYMBOLS` do `microstructure_collector.py` para cobertura L2 nativa dos 6 pares (`6 + 6 GP = 12 <= 16`).
- **P0/P1 #2 — `ML 1h v1 (Platt)` Retreinado nas 8 Majors (`learning_tracker.py`, `scripts/run_paper_simulation.py`, `models/*.joblib`):** Exportado `ML_1H_TRAINING_SYMBOLS` (8 majors) como padrão em `ModelEvolutionManager.run_retraining_cycle`, arquivados os campeões anteriores em `models/archive/lgbm_model_v1_20261129T132059Z.joblib` e `models/archive/rf_model_v1_20261129T132254Z.joblib`, promovidos novos `lgbm_model_v1.joblib` (`ECE 0.009683 -> 0.005874`, sinais emitidos `41.69% -> 45.28%`, `n=289.144`) e `rf_model_v1.joblib` (`ECE 0.009282 -> 0.005002`, sinais emitidos `42.86% -> 44.99%`), sincronizado o check diário 24h (`_run_daily_ml_retrain_models`) para retreinar `lgbm` e `rf` sem falha silenciosa e adicionado refresh `1h` (`_refresh_training_majors_1h` pré-retreino + throttle 4h `_maybe_refresh_non_scalp_training_majors_1h` para `XRPUSDT`/`AAVEUSDT`).
- **P0/P1 #3 — `Swing4HMetaSizer` 8 Majors Promovido para `active` + `corr_cap=2` (`data/swing_4h_meta_sizer.py`, `smart_trade.py`, `scripts/run_paper_simulation.py`):** Exportado `TRAINING_SYMBOLS` (8 majors, `train_n=1.516`) mantendo execução `SWING_4H` estritamente em `BASE_3` (`BTC/ETH/SOL` — expansão de execução para 8 majors foi `NO-GO` por MaxDD `17–32%` e `PF 0.93` em 1y), promovido modo padrão para `"active"` (com rollback imediato via `simulation_settings.swing_4h_meta_sizing_mode="shadow"`), adicionada trava `MAX_SAME_DIR_MAJORS = 2` (OOS `PF 1.706–1.783`, `MaxDD <= 8.99%`, `PBO 0.083–0.103`), alinhado fetch 4h de breadth para 8 majors e descarregado `score_entry` via `asyncio.to_thread`.
- **P0/P1 #4 — `GOLDEN_POT 5m` `G4_NO_MACRO_BTC` + `trail=1.2x` (`smart_trade.py`, `scripts/run_paper_simulation.py`):** `enforce_gp_btc_macro` alterado para `False` por padrão (mantendo `True` como switch de rollback; `G4` `GO` em 242 altcoins: IS `PF 1.218`, OOS `PF 1.2705`, `ex1 1.2127`) e `STRATEGY_PROFILES["GOLDEN_POT"].trail_atr_mult` ajustado `1.5 -> 1.2` (`PF 1.298 -> 1.304`, `sumR +7.29 -> +7.44`, `MaxDD 4.48R -> 4.44R`, preservando split `40/30/30` e `tp3=0.0`).

### Fixed
- **P0 em `PaperTradingEngine.execute_swing_4h_signal` (`smart_trade.py`, `scripts/run_paper_simulation.py`):** Adicionado e repassado `risk_scale_mult: float = 1.0` até `_open_ladder_position`, corrigindo no-op silencioso no dimensionamento real de margem/notional em modo `"active"` com `risk_per_trade_pct=0.01` (detectado na revisão cruzada imparcial).
- **Complemento P1 — Retreino ML 24h Não-Bloqueante, Walk-Forward Único & Base Completa 8M (`scripts/run_paper_simulation.py`, `model_trainer.py`, `learning_tracker.py`):**
  - Agendado `_run_daily_ml_retrain_background()` via `asyncio.create_task` com guarda de concorrência (`_ml_retrain_task`), `request_shutdown()` nos handlers `SIGINT`/`SIGTERM`, checagem de shutdown entre refresh/modelos e teardown ordenado (`rt_task` → `rt_tracker` → `funnel_flush` → `scanner.close` → cancel/bounded-wait `1.5s` do retreino → `loader.close`), eliminando o travamento de `5m18s` do loop principal.
  - Adicionado `precomputed_eval_metrics` em `ModelTrainer.train_full_model` e repassado `wf_res` por `ModelEvolutionManager.run_retraining_cycle`, eliminando a execução duplicada de `train_walk_forward` em promoções (~50% menos CPU/duração).
  - Elevado `DEFAULT_ML_1H_MAX_CANDLES` de `50000` para `100000` em `learning_tracker.py` (`ModelEvolutionManager.run_retraining_cycle` e wrappers `retrain_daily_models`) para evitar truncamento da base 1h dos 8 majors (`289k -> 239k` amostras OOS) e comparações Champion-Challenger em janelas desiguais.
- **Complemento P2 — Higiene Operacional (`model_trainer.py`, `scripts/run_paper_simulation.py`, `.gitignore`):**
  - Adicionada detecção estática `_lgbm_build_supports_cuda()` + cache `_COMPUTE_DEVICE_CACHE` em `resolve_compute_device`, eliminando mensagens `[LightGBM] [Fatal] CUDA Tree Learner was not enabled` no stderr em builds CPU.
  - Deduplicado o log `GP bloqueado por exaustão de clímax` por `(symbol, bar_id, direction)` com poda automática de memória (`> 500` chaves), preservando bloqueio e registro no `signal_funnel` em todos os ciclos.
  - Adicionado `models/archive/*.joblib` ao `.gitignore` para evitar `git status` sujo a cada rotação diária de modelos (preservando archives já versionados).
  - Suíte independente adicionada: `tests/test_patch_s6_p1_p2_hardening.py` (`11` testes comportamentais).

### Verified
- Revisão cruzada imparcial (`pro`, janela limpa): **`VERDICT: APPROVE`** (`0×P0/P1/P2`). Suíte não-UI: **`1040 passed, 1 skipped, 6 xfailed`** (`tests/test_patch_s7_promotions.py`: `14 passed`); complemento P1/P2 validado com **`56 passed`** nos módulos afetados (`tests/test_patch_s6_p1_p2_hardening.py`: `11 passed`) e **`1051 passed`** na suíte completa não-UI/não-Playwright; E2E smoke RO em `datasets/market_cache.db`: **`E2E_SMOKE_OK`**.

---

## [1.0.17] - 2026-11-27 - Patch S6 (Onda 4): Solidificação Operacional, Árbitro Gemini Interactions API & Estratégias Paralelas com Cooldown Independente

### Added
- **Suíte TDD Independente (`tests/test_patch_s6_onda4.py`, `75` testes via `claude-sonnet-5-5-high`):** Contratos comportamentais cobrindo persistência canônica `BTCUSDT` com throttle em `market_regime`, `/api/regime` e `voice_commands` read-only, compressão `60s` + heartbeat `300s` em `paper_portfolio`/`performance_snapshots`, `ChatGPTAssistant` via `google-genai` Interactions API com fallback não-bloqueante em `ConsensusJudge`, posições paralelas `(symbol, strategy_type)`, `get_trade_strategy_type()`, cooldowns/stop-streaks isolados por estratégia, proteção de `_last_tick_bar_ts[sym]`, persistência de `last_ml_retrain_check_s` (`EPOCH_KEYS` em `pilot_report.py`) e calendário macro atualizado (`2026-12-09` + Q1 `2027`).

### Changed
- **Árbitro Semântico via Gemini Interactions API (`chatgpt_assistant.py`, `consensus_judge.py`, `scripts/run_paper_simulation.py`):** Migrado `_call_gemini()` para `client.interactions.create` (`model="gemini-4-hydrogen"`, `store=False`, `response_format` JSON Schema, `generation_config={"max_output_tokens": 256}`, cache de cliente por API key e upgrade automático de prefixos legados `gemini-2.5/2.0/1.5`). Timeout padrão elevado em `ConsensusJudge` (`1.0s -> 4.5s`); fallback de Ollama removido em favor do árbitro Gemini com `load_dotenv(..., override=False)`.
- **Execução Paralela & Cooldown Independente por Estratégia (`smart_trade.py`, `scripts/run_paper_simulation.py`):** Bloqueio de colisão alterado para `(symbol, strategy_type)` mantendo tetos globais de margem/posições; `is_in_cooldown(..., strategy_type=...)`, `get_trade_strategy_type()`, `_has_consecutive_stops()` e os 4 loops de estratégias agora operam isoladamente por estratégia com guarda `_update_last_tick_bar_ts_on_open()`.
- **Saneamento de Snapshots, Regime, Retreino & Calendário (`smart_trade.py`, `agents/regime_classifier.py`, `flask_interface.py`, `voice_commands.py`, `scripts/pilot_report.py`, `scripts/fetch_phase4_aux_history.py`):** Throttle de `60s` para pequenas variações de equity + heartbeat obrigatório de `300s` no `run_loop` mesmo com `0` posições; persistência exclusiva de `BTCUSDT` em `market_regime` (throttle `300s`) e sentinel `_UNSET` (`db_path=None/""` no-write em testes, `/api/regime` e voz); `last_ml_retrain_check_s` persistido e excluído do critério `A10`; FOMC `2026-12-16` corrigido para `2026-12-09` + datas oficiais Q1 `2027`.

### Fixed
- **Veto Silencioso por Falha de LLM (`chatgpt_assistant.py`, `consensus_judge.py`):** Respostas de erro/timeout/chave ausente agora carregam `fallback: True` e preservam integralmente `base_decision` (`llm_arbitrated=False`).
- **Bloat no `datasets/market_cache.db`:** Expurgo transacional + `VACUUM` (com backup online prévio) reduziu `market_regime` (`440.388 -> 35.113`) e `paper_portfolio` (`151.511 -> 6.536`), economizando **`129,33 MB`** (`415,04 MB -> 285,71 MB`) mantendo `MaxDD=19,4755%` e ledger `Δ=$0,0000`.

### Verified
- Revisão cruzada imparcial (`reviewer-s64`, `claude-opus-5-5-high`): **`VERDICT: APPROVE`** (`0×P0/P1`). Suíte não-UI: **`1026 passed, 1 skipped, 6 xfailed`**.

---

## [1.0.16] - 2026-11-27 - Correção de Viés Somente-Venda no Comitê (`consensus_judge.py`)

### Fixed
- Exclusão de `HOLD` não-veto de `veto_only_agents` (`RiskSentinelAgent`) do denominador de consenso, teto proporcional `max_contextual_weight_ratio=0.35`, confirmação técnica primária (`require_technical_confirmation=True`), bloqueio de oposição primária (`block_primary_opposition=True`) e proibição de inversão `BUY <-> SELL` pelo árbitro LLM (`tests/test_consensus_bias_fix.py`: `38 passed`).

---

## [1.0.15] - 2026-11-25 - Hotfix P0 Catch-up Pós-Restart & `close_map` / `-wal` Race (`data/data_loader.py`, `smart_trade.py`, `scripts/run_paper_simulation.py`, `flask_interface.py`)

### Fixed
- Proteção contra velas antigas pós-restart antes de `TP1` (`last_event_ts_ms` monotônico, corte de gaps desconexos e início do monitor real-time após ciclo 1), filtro de eventos parciais/funding em `close_map` e guarda `FileNotFoundError` no `-wal` (`tests/test_hotfix_restart_catchup_and_ui.py`).

---

## [1.0.14] - 2026-11-25 - Patch S6 (Onda 3): Fallback REST no `TapeReadingAgent`, Cobertura Top-6 GP & OOS Majors `T11`

### Added & Changed
- Fallback REST Binance ao vivo no `TapeReadingAgent` para majors/altcoins sem L2 recente, cobertura top-6 automática do `GOLDEN_POT` no `microstructure_collector.py`, backfill `T11` em 5 majors candidatos e validação zero-leakage (`TRIAL_0196..0202`) mantendo produção em `BTC/ETH/SOL` (`tests/test_patch_s6_onda3_*.py`).

---

## [1.0.13] - 2026-11-24 - Patch S6 (Onda 2): Anti-Deadlock de Calibração Época+`72h` & Baseline ML Multi-Symbol `Platt`

### Added
- **Isolamento por Época & Cooldown `72h` Anti-Deadlock (`S6-3` em `learning_tracker.py`):** Nova constante `CALIBRATION_STALE_TTL_MS = 72 * 3_600_000`, helpers `_get_pilot_epoch_ms()`, `_is_regime_calibration_stale_or_empty()` e `_resolve_effective_now_ms()`, e quebra de cluster por janela de silêncio `>= 72h` em `recalibrate_agent_weights(now_ms=None)` com expiração read-time em `get_calibrated_weights_for_regime()` e `get_agent_calibration_for_regime()`, preservando `S5-1` (`structural_sub_rule_calibration`) e legados sem `simulation_settings`.
- **Suíte TDD Independente (`tests/test_patch_s6_onda2.py`, `332` linhas):** Cobertura contratual em janela limpa de isolamento de época, proteção ativa `< 72h`, expiração `>= 72h` integrada ao `ConsensusJudge`, quebra de cluster pós-silêncio, imunidade `S5-1`, ausência de vazamento de FDs (`<= 2`) e compatibilidade `CalibratedMulticlassModel` + `evaluate_challenger_joint()`.

### Changed
- **Troca de Baseline ML `1h` para Multi-Symbol + `Platt` (`S6-4` em `models/lgbm_model_v1.joblib`, `models/rf_model_v1.joblib`):** Validação purgada OOS (`2025–2026`, `49.353` amostras) e pós-`18/11` (`465` amostras) confirmou ganho de `LogLoss` (`1.0837 -> 1.0752` LGBM; `1.0790 -> 1.0720` RF); promoção executada sobre `BTC+ETH+SOL` (`89.772` amostras, `LogLoss 1.0746 / AUC 0.5871` e `LogLoss 1.0751 / AUC 0.5869`) com arquivamento dos Champions legados em `models/archive/`.

### Fixed
- **Deadlock Auto-Travante em `BEAR_TREND` (`learning_tracker.py`):** Expurgada contaminação pré-`pilot_start_utc` (`19/11`, `acc=31.25%`) em `agent_regime_weights`/`agent_regime_calibration` e fechado ciclo de abertura de conexões SQLite via `with closing(...)`.

---

## [1.0.12] - 2026-11-23 - Patch S6 (Onda 1): Filtro Dinâmico TradFi no `GOLDEN_POT` & Homologação OOS de Gates `SCALP`/`1h`

### Added
- **Filtro Dinâmico TradFi / Não-Cripto (`S6-2` em `agents/golden_pot_agent.py`, `scripts/run_paper_simulation.py`):** Novo classificador `classify_non_crypto_from_exchange_info()`, normalizador único `extract_base_asset()`, atualização TTL `6h` via `/fapi/v1/exchangeInfo` (backoff `5m` em erro sem silenciar exceções) e `is_non_crypto_symbol()` filtrando Binance e fallback Bitget sem falsos positivos em tokens `COIN`/`RWA` (`PAXG`, `XAUT`, `MANTRA`, `CFG`).
- **Suíte TDD Independente (`tests/test_patch_s6_onda1.py`) & Plano S6 (`docs/PLANO_EVOLUTIVO_S6.md`):** Cobertura contratual em janela limpa + registro formal das ablações OOS `S6-1a` (`SCALP 15m`, `98k` barras) e `S6-1b` (`DAY_TRADE 1h`, `2020–2026`).

### Changed
- **Fonte Única de Exclusões Estáticas (`scripts/run_paper_simulation.py`):** `GP_EXCLUDED_BASE_ASSETS` passa a referenciar `NON_CRYPTO_BASE_EXCLUSIONS` (`85` ativos-base, cobrindo `MU`, `MUU`, `ZHONGJI`, `ZHIPU`, `NATGAS`, `DRAM`, `NBIS`, `EWY`, `MRVL`, `NVDL`, etc.), com guarda unificada `_is_gp_symbol_excluded()` em `evaluate_golden_pot_opportunities()`.
- **Preservação Comprovada em OOS (`S6-1` NO-GO):** `_committee_gate` + teto `RSI > 75 / < 25` no `SCALP 15m` (`OOS PF 1.56 vs 1.26/1.06/1.21`) e no `DAY_TRADE 1h` (`OOS extremos PF 0.730, -395.6R`) mantidos intactos após validação empírica zero-leakage.

---

## [1.0.11] - 2026-11-23 - Patch Final S5: Auto-Learner Estrutural, ML Multi-Symbol Calibrado, Reforma SentimentAgent, Fix Funding Live & SWING_4H Shadow Meta-Sizer

### Added
- **Auto-Learner por Sub-Regra Estrutural (`S5-1` em `learning_tracker.py`, `agents/technical_agent.py`, `core.py`):** Nova tabela `structural_sub_rule_calibration`, extração de sub-regra (`sweep_trigger`, `poi_confluence`, `open_air`, `normal_no_sr`), recalibração Bayesiana `Beta(4,4)` com janela `W=20` e auto-silenciamento causal (`n>=5`, `post_wr<0.44`, `cum_pnl<0`), além de injeção automática no `IA_TraderCore` respeitando overrides explícitos de `context["sub_rule_multipliers"]`.
- **Calibração Pós-Hoc & Família `ExtraTrees` (`S5-3` em `model_trainer.py`):** Novo `CalibratedMulticlassModel` (`Platt`/`Isotonic` ajustado exclusivamente em split temporal purgado com embargo e guarda de universo de classes), métrica `compute_multiclass_ece()`, regularização rasa no `LGBMClassifier` (`max_depth=4`, `num_leaves=15`, `reg_lambda=5.0`) e suporte nativo a `ExtraTreesClassifier`.
- **`SWING_4H` Shadow Meta-Sizer (`S5-5` em `data/swing_4h_meta_sizer.py`, `scripts/run_paper_simulation.py`):** Novo módulo causal (`296` linhas) combinando `LogReg-L2 (C=0.1)` em 10 features D-1 + `EWMA_VolTarget` (mais telemetria diagnóstica `atr_risk_parity_mult` e `rs_14d_mult`), rodando em `mode="shadow"` por padrão (`applied_mult = 1.0`) e persistindo decisões em `swing_4h_meta_telemetry` sem alterar regras congeladas de `data/swing_4h_strategy.py`.
- **Suíte TDD Independente (`tests/test_patch_s5_final.py`):** 24 testes comportamentais cobrindo invariantes de S5-1..S5-5, preservação nativa de `NaN` no LightGBM, calibração/ECE, fallback `micro_derivs` e ausência de lookahead por perturbação futura.

### Changed
- **Default Seguro de `TechnicalAgent` & Deprecação de `structure_context` (`S5-1` em `agents/technical_agent.py`, `signal_generator.py`):** `enable_sweep_trigger=False` por padrão; `SignalGenerator.generate()` mantém múltiplos padrão de ATR e trata `structure_context` como no-op depreciado.
- **Treino Multi-Símbolo & Gate Conjunto (`S5-2` em `learning_tracker.py`, `agents/technical_agent.py`):** `ModelEvolutionManager.run_retraining_cycle()` treina painel `BTC+ETH+SOL` com Triple-Barrier isolado por ativo e embargo por timestamp, preserva `NaN` nativo em `dist_resistance_pct`/`dist_support_pct` apenas para LightGBM e adota `evaluate_challenger_joint()` (`log_loss` + `roc_auc_ovr`).
- **Reforma do `SentimentAgent` (`S5-4` em `agents/sentiment_agent.py`):** Novo modo padrão `"trend_momentum"` (`F&G >= 55 & fng_7d_chg >= +5 -> BUY`; `<= 45 & <= -5 -> SELL`), preservando `"neutral_telemetry"` e `"legacy_contrarian"`.

### Fixed
- **Bug P0 Funding Rate Zerado ao Vivo (`data/live_context_enricher.py`):** Fallback automático e causal para `microstructure.db` (`derivs`) sempre que `funding_rates` do `market_cache.db` estiver vazio ou desatualizado (`> 12h`), com cálculo causal de `fng_7d_chg` e z-score em `rates`.

### Verified
- Revisão cruzada DeepSeek (`auto-pro`) em 4 chunks sem truncamento (`0` P0); suíte completa `./.venv/bin/pytest -q`: **`689 passed, 1 skipped, 6 xfailed`**.

---

## [1.0.10] - 2026-11-21 - Wave P3: Motor Paralelo `SWING_4H` (Donchian40/ExitCh10) & Higiene de Logs (Option B)

### Added
- **Estratégia `SWING_4H` Compartilhada (`data/swing_4h_strategy.py`):** Módulo puro (`<= 220` LOC) com reamostragem causal `1h -> 4h` (`resample_1h_to_closed_4h`, exigindo `4` velas/bucket e `ts + 4h <= now_ms`), Wilder `ATR(14)`, `SMA(200)`, canais Donchian `shift(1)` (`40` entrada / `10` saída), filtro de regime/exaustão `0 <= |dist_sma_200| <= 20%` (`evaluate_swing_4h_entry`) e gatilho de saída oposta (`should_exit_swing_4h_channel`).
- **Suporte Nativo `SWING_4H` no Engine, Guard, Dashboard & Relatório (`smart_trade.py`, `rollback_guard.py`, `flask_interface.py`, `scripts/pilot_report.py`):**
  - Perfil `STRATEGY_PROFILES["SWING_4H"]` (`SL 2.5xATR`, `TP1/2/3 = 0.0`, `trail 3.5xATR`, `bar_ms = 14_400_000`, `max_holding_bars = 120`, `tp1_fraction = tp2_fraction = 0.0`), modo trailing puro em `_open_ladder_position`, correção de prioridade em `_close_ladder_on_stop` (`TRAILING_STOP` antes de `not tp1_hit`), reconstrução de `trail_ref_extreme` em `restore_state` e `execute_swing_4h_signal()`.
  - Inclusão de `SWING_4H` em `RiskPolicy` / `DefensiveRiskPolicy`, `FUNNEL_STRATEGIES`, `LEDGER_ACTION_LABELS` (`OPEN_SWING_4H_*`, `CHANNEL_EXIT_10`) e `PREREG_ALLOW`.
- **Loop Paralelo `SWING_4H` no Daemon (`scripts/run_paper_simulation.py`):** Novo `evaluate_swing_4h_opportunities()` avaliando saídas `CHANNEL_EXIT_10` primeiro (imunes a breaker/cota/margem) e entradas Donchian40 (`max_leverage=2.0`, cooldown `2` barras `4h`, dedupe por `(sym, bar_id)` e funil `SWING_4H`).
- **Harness de Referência & Pré-Registro (`scripts/eval_swing_4h_reference.py`, `docs/pilot_backtest_reference.json`, `docs/HIPOTESES_PRE_REGISTRADAS.md`):** Simulação multi-ativo (`BTC/ETH/SOL`) com custos estresse + funding 8h real (`TRIAL_0174` FULL `+0.6263%/trade`, `PF 1.363`, `Sharpe 0.8993`; `TRIAL_0175` OOS `+0.1844%/trade`, `PF 1.178`, `Sharpe 0.4688`, `MaxDD 11.76%`).

### Changed
- **Option B — Higiene & Rotação de Logs (`scripts/run_paper_simulation.py`, `scripts/system_supervisor.py`):** Rebaixados logs repetitivos de `stale candle` em `GP` e `SCALP` de `INFO` para `DEBUG`; adicionada rotação simples limitada (`> 50 MiB -> .1` via `os.replace`) em `ServiceManager.start()`.

---

## [1.0.9] - 2026-11-20 - Wave P2: Desduplicação DB, Pipeline ML v2 Causal, Hot-Reload, Benchmark Honesto & Hardening P2-D

### Added
- **Auditoria & Desduplicação Canônica Binance + Bitget (`scripts/audit_and_dedup_candles.py`):** Novo utilitário CLI read-only (`--check`) e limpeza transacional (`--apply` com backup online prévio em `datasets/backups/pre_dedup_20261120T145807Z.db` e `PRAGMA integrity_check`). Removidas `4.512` barras redundantes da Bitget (`192` overlaps exatos em `ETHUSDT:4h` e `4.320` candles `1d` com offset UTC+8 sobre datas cobertas pela Binance), zerando duplicatas sem apagar as 21 costuras históricas não sobrepostas (`15m`/`4h`).
- **Pipeline Causal ML v2 & Paridade Serving (`data/ml_features_v2.py` & `scripts/run_paper_simulation.py`):** Novo pipeline unificado de `49` features estacionárias e finitas (`V2_FEATURE_COLUMNS`), eliminando as 10+ features mortas e duplicatas de `v1`, protegendo costuras multi-exchange (`bitget -> binance`) por segmento contínuo no volume/VWAP, calculando `funding_zscore_30d`/`funding_7d_ma_bps` na série nativa 8h antes do `merge_asof`, aplicando shift `D+1` estrito em macro/on-chain longo (sem `DEFI_TVL` de 60d), reamostrando MTF `4h`/`1d` exclusivamente de velas fechadas `1h` da Binance, cross-asset BTC e sazonalidade cíclica (`1.76ms` cacheado ao vivo, paridade batch-live `<= 1e-9`).
- **Benchmark Zero-Leakage Before × After & Promotion Gate (`scripts/eval_and_train_ml_v2.py`):** Suíte pré-registrada em `1h` (`2020-01..2026-11`, holdout 1 ano `>= 2025-11-20`) e `15m` (`2025-10..2026-11`, holdout `>= 2026-07-07`) com CSCV `PBO`, `DSR` sobre `173` trials e ablação informativa 66d de microestrutura (`datasets/reports/p2_ml_v2_benchmark.json`, `TRIAL_0166..TRIAL_0173`).
- **QA Independente (`tests/test_wave_p2_ml_and_hardening.py`):** Suíte dedicada cobrindo desduplicação, perturbação anti-lookahead, guarda de costura, paridade batch-live, split multi-ativo por timestamp, hot-reload `mtime_ns/size`, guarda v2 e endurecimento P2-D.

### Changed
- **Validação Temporal Multi-Ativo & Proteção de Schema (`model_trainer.py`, `agents/technical_agent.py`, `learning_tracker.py`, `scripts/run_paper_simulation.py`):**
  - `PurgedTimeSeriesSplit` e `ModelTrainer.train_walk_forward()` passaram a suportar `timestamps` + `embargo_ms` cronológicos reais para datasets pooled multi-ativo (mantendo compatibilidade retroativa para `timestamps=None`).
  - `_DefaultMLEnsemble` refatorado para selecionar features por sub-modelo (`v1`/`v2`), com auto hot-reload por `(path, st_mtime_ns, st_size)`, `invalidate_default_model_cache()`, `invalidate_scalp_ml15_cache()` e `SKIPPED_V2_GUARD` em `ModelEvolutionManager.run_retraining_cycle()`.
  - `PaperTradingDaemon` mantém chamada compatível de 1 argumento em `_predict_scalp_ml15_probs(latest)` e propaga contexto causal para `_build_committee_context(..., timeframe=...)`.
- **Fechamento dos 4 Itens P2-D (`scripts/binance_ws_collector.py`, `data/live_context_enricher.py`, `agents/tape_reading_agent.py`, `scripts/backtest_scalp_15m_calibration.py`):**
  - WebSocket Binance Futures atualizado para `wss://fstream.binance.com/market/stream`, logger `collector.ws` (visível em `logs/collector.log`), fila assíncrona `asyncio.Queue` desacoplando `on_trade` de `ws.recv()` e limpeza consistente de estado do loop.
  - `LiveContextEnricher` filtra barra UTC do dia corrente no Yahoo, contabiliza erros SQL inesperados (`ctx["enrich_errors"]`) e infere período dinâmico em `binance_series`.
  - `TapeReadingAgent` infere cadência real em `binance_series` e loga erros inesperados de `active_symbols` em `warning`.
  - `backtest_scalp_15m_calibration.py` ganhou `maker_fill_mode="realistic"` (toque na barra seguinte) e aviso explícito `[INFORMATIONAL ONLY]` pós-`created_at`.

### Results (Sem Oráculo Comprado)
- **Benchmark ML `v1` × `v2` (`Decision=FAIL_REFUTED` — Modelos `v1` preservados):** Feature engineering `v2` zerou features mortas (`11/10 -> 0/0` em 1h) e elevou `PF`/`E[R]` em todas as comparações diretas (`1h H5: PF 0.557 -> 2.435` com `N=9`; `1h H18: PF 1.002` com `N=38`; `15m: PF 0.302 -> 0.528`), porém sem atingir o gate rigoroso (`PBO < 0.20` e `DSR >= 0.95` sobre 173 trials); artefatos `v1` e thresholds `SCALP` (`35.0 / 1.0 / 0.45`, realista `PF=1.22 < 1.25`) foram mantidos.
- **WebSocket Coletor ao Vivo Pós-Restart:** Saturação em `BTCUSDT` caiu de `95%` (`500–700` trades/min via REST) para `0` na primeira janela completa pós-restart (`4.345` trades/min em `BTCUSDT`, `3.844` em `ETHUSDT`, `331` em `SOLUSDT`, e tabela `liquidations` ativa com 7 eventos iniciais).

---

## [1.0.8] - 2026-11-20 - Patch S5: Blindagem P0, Comitê 6-Agentes Causal, Microestrutura WS e Maker-First

### Added
- **Wave P1-A (`data/live_context_enricher.py`):** Novo `LiveContextEnricher` injetando contexto causal em tempo real nos 3 loops (`GP`, `SCALP`, `DIRECTIONAL`): `volume_sma` (fallback `vol_sma_20`), `atr_median`/`atr_sma`, regime por símbolo (`MarketRegimeClassifier(db_path="")`), série diária macro estrita `D-1` (`timestamp_ms < day_start_ms` + guard de staleness para `DXY`, `VIX`, `SP500`, `FEAR_AND_GREED`, `STABLECOINS_CIRCULATING_USD`, `DEFI_TVL`), calendário de eventos macro ±30m UTC (`US_CPI_RELEASE` 13:30 UTC, `FOMC_DECISION` 19:00 UTC -> `is_cpi_fomc_window`), `funding_zscore` (30 amostras em `funding_rates`/`derivs`), fallback de profundidade de book (`n10->n5->n2`), buckets fechados anti-lookahead (`minute_ms + 60000 <= ts_ms` em `tick_agg` e `ts_ms + 300000 <= ts_ms` em `binance_series`) e refresh periódico de cache externo a cada 6h (com backoff de 5m em falha total).
- **Wave P1-B (`scripts/binance_ws_collector.py` & `scripts/microstructure_collector.py`):** Novo `BinanceFuturesWSCollector` (`websockets 16.1.1`) em streaming de `@aggTrade` (`ingest_ws_trade` com `sat=0`) e `!forceOrder@arr` persistindo na nova tabela `liquidations`; isolamento de IDs em `TickAggregator.last_id` por `(source, sym)`; paginação em `_poll_binance` (`limit=1000`, até 3 páginas); substituição de bloqueio permanente de Bitget por TTL de 300s (`_BITGET_BACKOFF_UNTIL`); e flag `--status` estritamente read-only (`?mode=ro`) reportando liquidações e saturação 24h.
- **Wave P1-B (`scripts/backtest_scalp_15m_calibration.py`):** Harness local de calibração OOS para SCALP 15m com split Purged IS->OOS sem vazamento e embargo de 10 barras.
- **QA & Documentação (`tests/test_patch_s5_p0.py`, `tests/test_patch_s5_p1a.py`, `tests/test_patch_s5_p1b.py`, `docs/gaps.md`):** Suítes independentes cross-model cobrindo P0, P1-A (incluindo `test_microstructure_taker_closed_bucket_anti_lookahead`) e P1-B, mais registro de gaps P2/Wave P2 em `docs/gaps.md`.

### Changed
- **Wave P0 (`agents/technical_agent.py`, `scripts/run_paper_simulation.py`):** Correção do filtro de warning `sklearn.utils.parallel`, desativação segura contra ciclos de paralelismo RF (`_disable_estimator_parallelism()` com `n_jobs=1`), gate de `SWEEP_OVERRIDE` exigindo alinhamento `macro_bull` e `vol_z >= 0.8` (`conf=0.72` se `vol_z >= 1.5`, senão `0.68`, quando `vol_z` não for `None`), `RotatingFileHandler` opcional no daemon e deduplicação do curto-circuito do Circuit Breaker (`_breaker_short_circuit()` / `_is_breaker_blocking()`) antes de I/O ou ML em `GP`, `SCALP` e `DIRECTIONAL`.
- **Wave P0 (`performance_tracker.py`, `rollback_guard.py`):** Janela móvel de 15 trades (`rolling_window_size=15`, `rolling_trades_count`, `rolling_win_rate`, `rolling_profit_factor`) com ativação de `DefensiveRiskPolicy` (`DEGRADATION_ROLLBACK_ACTIVATED`) e auto-recuperação (`rolling_wr >= 50.0` e `rolling_pf >= 1.25` -> `DEGRADATION_ROLLBACK_RECOVERED`).
- **Wave P0 (`smart_trade.py`, `tests/test_signal_funnel.py`):** Expansão de `FUNNEL_REJECT_REASONS` com `"stale_bar"`, `"stale_candle"`, `"climax_exhaustion"`, `"confidence"`, `"stale_data"`, `"tape_veto"` e `"kill_switch"`.
- **Wave P1-A (`agents/orderflow_agent.py`, `consensus_judge.py`, `scripts/run_paper_simulation.py`):** `OrderFlowAgent` ganhou Prioridade 0.5 de microestrutura real (`micro_taker_imb_5m` e `micro_book_imb_10`), suprime o eco da Prioridade 5 quando há tape real e endurece a Prioridade 5 (`|close_position| >= 0.55` ou `vol_ratio >= 1.2 and |close_position| >= 0.25`); `ConsensusJudge._apply_confidence_calibration()` generalizado além de `SIDEWAYS_RANGE` para todos os regimes explícitos (`(ece > 0.20 and acc < 0.50)` ou `acc < 0.40`, guardando `total_samples < 5`).
- **Wave P1-B (`agents/tape_reading_agent.py`, `smart_trade.py`, `scripts/run_paper_simulation.py`):** `TapeReadingAgent` com schema-aware `tick_agg`, fallback de profundidade (`n10->n5->n2`), fallback para `binance_series` (`kind='taker'`) sob saturação/ausência de `tick_agg`, telemetria de liquidações 5m e `try/finally: con.close()` em `refresh_covered_symbols_from_db()`; `PaperTradingEngine` ganhou `directional_maker_entry: bool = False` opt-in (`[MAKER_POST_ONLY]` / `[TAKER_FALLBACK_WIDE_SPREAD]` com threshold `> 15.0` bps em GP e `> 5.0` bps nos demais), mantendo paridade default Taker em testes e `SCALP` preservado em `SCALP_SQUEEZE_NATR_BPS_MIN = 35.0` / `SCALP_SQUEEZE_VOL_Z_MIN = 1.0` após gate OOS (`PF 1.24 < 1.25`).

### Fixed
- **Wave P0 (`flask_interface.py`):** Garantia de fechamento de sessão async (`dl.close()`) em `try ... finally` nos endpoints `/api/chart/...` e `/api/refresh-symbol/...` antes de `loop.close()`.
- **Review Cross-Model Round 1 -> Round 2 (`APPROVE`):** Eliminação de lookahead em buckets abertos de `tick_agg`/`binance_series` no `LiveContextEnricher`, reconstrução sem vazamento (Purged IS->OOS) do calibrador SCALP 15m e fechamento determinístico de conexão SQLite em `TapeReadingAgent`.

---

## [1.0.7] - 2026-11-15 - Patch S4.2: Blindagem Multi-Estratégia, Reabilitação Universal do Scalp 15m e Paridade

### Adicionado
- **Reabilitação Universal do Scalp 15m (`smart_trade.py`, `scripts/run_paper_simulation.py`):**
  - Integração do ensemble dedicado 15m (`models/lgbm_15m_v1.joblib` e `models/rf_15m_v1.joblib`) com gatilho Squeeze Bollinger Bands / Keltner Channels e filtro de convicção `ML 15m >= 0.45` (baseado no estudo `E10.9 x ML 15m OOS`).
  - Saída estrutural com alvo único (`SL 1.4x ATR`, `TP 2.2x ATR`, `tp1_fraction=0.0`, `tp2_fraction=0.0`), eliminando a armadilha de atrito da escada `TP1 BE +4bps`.
  - Operação universal com risco defensivo de `0.50x` em todos os 3 pares principais (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`) sob gate estrito `Tape status == "OK"`.
- **Trava de Correlação no Directional 1h (`scripts/run_paper_simulation.py`):**
  - Implementada restrição `MAX_SAME_DIR_MAJORS = 2`, impedindo exposição direcional simultânea em mais de 2 majors e mitigando o risco de squeeze triplo.
- **Filtro Macro no Golden Pot 5m (`scripts/run_paper_simulation.py`):**
  - Adicionado gate de alinhamento com a SMA 200 de 1h do BTC (`BTCUSDT 1h dist_sma_200` dentro de `±1.5%`), bloqueando compras contra tendência macro baixista.
  - Implementada política L2 híbrida `M4`: lote integral (`1.00x`) quando `Tape status == "OK"` e lote defensivo (`0.50x`) sob `UNAVAILABLE`, mantendo cobertura ampla de altcoins para aprendizado.
- **Aba de Evolução & Telemetria no Dashboard (`web/routes.py`, `web/templates/index.html`):**
  - Adicionado endpoint `/api/telemetry/evolution` e interface gráfica para acompanhamento contínuo de PnL, Win Rate, acurácia por regime e calibração de modelos por versão/semana.

### Modificado
- **Gate de Microestrutura no Directional (`scripts/run_paper_simulation.py`):**
  - Endurecido `_flow_gate` para modo *fail-closed* estrito nos majors, exigindo `status == "OK"` e eliminando passagens cegas (`UNAVAILABLE_PASSED`).

### Corrigido
- **Paridade do Motor de Backtest com Produção (`backtesting.py`):**
  - Portada para o simulador de backtest a proteção intra-barra `closed_safe` (`v1.0.5`), garantindo paridade estrita na avaliação de Breakeven Stops contra pavios intra-barra.
- **Calibração e Telemetria em Produção (`learning_tracker.py`, `agents/regime_classifier.py`):**
  - Corrigida persistência do `brier_score` real em `agent_learning_memory` e ampliada janela de classificação de regime para `LIMIT 250`.
  - Deduplicadas velas não-binance em `candles` com prioridade canônica `binance`.

---

## [1.0.5] - 2026-11-05 - Sprint S3: Proteção Intra-Barra do Breakeven Stop contra Pavios Iniciais

### Corrigido
- **Smart Trade Ladder - Proteção de Breakeven Intra-Barra ([`smart_trade.py`](file:///home/eudespatricio/ia_trader/smart_trade.py#L1847)):**
  - Eliminado falso estopamento de Breakeven em barras onde o TP1 é atingido e o preço fecha a salvo (`closed_safe`).
  - Pavios anteriores da mesma barra não acionam mais o BE retroativamente quando há dados OHLC estruturados (`same_bar_safe`), preservando posições em forte expansão de momentum.
  - Adicionado teste de regressão dedicado em [`tests/test_exit_ladder_e7.py`](file:///home/eudespatricio/ia_trader/tests/test_exit_ladder_e7.py#L135).

---

## [1.0.4] - 2026-11-03 - Patch S2: Calibração Convexa de Agentes, Dampening em Range e Retreino 50k

### Adicionado
- **Otimização Convexa Restrita por Regime (`learning_tracker.py`):**
  - Implementada recalibração de pesos de voto por regime (`recalibrate_agent_weights`) via Ridge / L2 com prior bayesiano `DEFAULT_BASE_WEIGHTS`.
  - Garantida soma normalizada de pesos ativos, pesos não-negativos e preservação inegociável do veto do `RiskSentinelAgent` (`w = 1.5`).
- **Dampening de Sobreconfiança em `SIDEWAYS_RANGE` (`consensus_judge.py`, `core.py`):**
  - Calibração probabilística com cálculo de ECE (Expected Calibration Error).
  - Limitação cirúrgica da confiança máxima a 0.55 quando ECE > 0.15 ou acurácia < 45% em regime lateral, prevenindo falsos rompimentos.
- **Pipeline de Retreinamento Contínuo (`learning_tracker.py`):**
  - Adicionado método `retrain_daily_models()` delegando ao `ModelEvolutionManager` para ciclos Champion-Challenger automáticos.

### Corrigido
- **Smart Trade Exit Ladder & Funil de Sinais (`tests/test_exit_ladder_e7.py`, `tests/test_signal_funnel.py`):**
  - Corrigida asserção de trailing stop (`trail0 = 101.21`, `trail1 = 101.30`) em paridade com a lógica nativa de ratchet.
  - Sincronizado timestamp de teste de rejeição do funil com o bucket nativo de 15m (`SCALP_BAR_MS`).

---

## [1.0.3] - 2026-10-21 - Remediação Integral de Riscos P0 e Implementação do OMS Institucional

### Adicionado
- **Order Management System (OMS) Institucional (`oms.py`, `tests/test_oms.py`):**
  - Implementada State Machine de ordens estrita com 12 estados (`SIGNAL_READY -> RISK_APPROVED -> ORDER_INTENT -> SENT -> ACKED -> PARTIALLY_FILLED -> FILLED / CANCELED / REJECTED / EXPIRED -> CLOSED -> RECONCILED`).
  - Idempotência determinística via hash SHA-256 (`symbol:timestamp_ms:strategy:side:position_id`), eliminando duplicatas e double-fillings.
  - Kill switch externo local (`emergency_kill.switch`) e remoto via variável de ambiente (`IA_TRADER_KILL_SWITCH`), bloqueando imediatamente novas entradas e armando protocolo de segurança.
  - Reconciliação forense no boot com detecção de ordens e posições órfãs e transição automática de ordens pendentes não confirmadas para `EXPIRED`.
- **Política de Risco Defensiva Versionada (`RiskPolicy` e `DefensiveRiskPolicy` em `rollback_guard.py`):**
  - Objeto de governança de risco que restringe estratégias permitidas (`allowed_strategies=["DIRECTIONAL"]`), reduz alavancagem máxima para 2.0x, aplica multiplicador de lote `0.5x` e exige confiança mínima de 0.85 quando acionado.

### Corrigido
- **Quórum & Estado ABSTAIN no Comitê (`agents/base_agent.py`, `consensus_judge.py`):**
  - Adicionado estado canônico `ABSTAIN` e parâmetro `min_directional_agents=2`. Um único agente direcional (ex.: Technical BUY com todos os demais HOLD/ABSTAIN) nunca mais aprova uma operação isoladamente.
  - LLM rebaixado de autoridade executiva para auditoria quantitativa de risco com timeout de 1.0s, impossibilitado de criar ordens direcionais sem concordância da bancada.
- **Veto em Duas Fases (`core.py`, `agents/risk_sentinel_agent.py`):**
  - A checagem de proximidade de suporte/resistência e varredura de liquidez agora roda na Fase 2 com a direção real pretendida (`intended_direction`), eliminando o bypass onde ordens contrárias passavam sem veto direcional.
- **Trava de Drawdown Diário Real (`rollback_guard.py`):**
  - Rastreamento persistente de baseline diário via tabela `circuit_breaker_daily`. Se o drawdown intradiário atingir ou ultrapassar 5.0%, dispara `DAILY_DRAWDOWN_BREAKER`, bloqueando novas entradas até o reset da virada UTC.
- **Persistência Atômica de Ledger (`smart_trade.py`):**
  - Implementado método `_save_position_and_trade()` sob transação atômica única `BEGIN IMMEDIATE`, eliminando risco de posições sem trade de abertura e inconsistências no banco.
- **Freshness e Fail-Closed contra Stale Data (`smart_trade.py`, `agents/tape_reading_agent.py`):**
  - Sinais marcados com dados obsoletos (`is_stale=True`) ou com veto de fluxo (`tape_decision == "VETO"`) são rejeitados compulsoriamente no boundary final de execução. Ticks com mais de 5 minutos são descartados no Tape Reading.
- **Isolamento de Épocas de Reset no Performance Tracker (`performance_tracker.py`):**
  - As métricas do piloto passam a respeitar o marco de corte `ledger_epoch_trade_rowid` gravado na tabela `paper_settings`, expurgando trades de testes anteriores dos relatórios de performance.
- **Modelagem Quant e Paridade (`agents/regime_classifier.py`, `pair_scanner.py`, `funding_carry.py`, `trend_following.py`, `statistical_rigor.py`, `backtesting.py`):**
  - Exigência estrita de 200 barras para cálculo de SMA200 (`has_real_sma200`).
  - Varredura de 24h no scanner ajustada para 96 barras de 15m.
  - Normalização do microprice de Tape Reading pelo spread (`mdev / max(spread, 1.0)`).
  - TSMOM corrigido para registrar pernas short (`w < 0`).
  - Testes de estresse de Funding Carry calculados dinamicamente com capital e alavancagem reais.
  - Log de ensaios estatísticos (`trial_log.csv`) transformado em append-only imutável.
- **Suíte de Testes 100% Verde:**
  - 569 testes aprovados (com 1 skip e 7 xfail esperados de paridade de design).

---

## [1.0.2] - 2026-10-21 - Correções Críticas de Execução, Margem e Árbitro LLM

### Corrigido
- **Trava de Barra Única e Cooldown em Swing Trade (`scripts/run_paper_simulation.py`):**
  - Implementada deduplicação por vela fechada (`_swing_entered_bar(sym, bar_id)` e `_swing_entered_bars`) e proteção contra re-entrada no mesmo par após stop loss (`_swing_in_cooldown`).
  - Elimina o bug que provocou 4 perdas consecutivas em `ETHUSDT` na mesma vela de 1h em menos de 10 minutos (economizando até R$ 1.800 / $350+ por ciclo desfavorável).
- **Cálculo de Margem Real no Dashboard Flask (`flask_interface.py`):**
  - Corrigida a consulta SQLite nos endpoints `/api/paper-trading/status` e `/api/simulation/settings`: substituído `SUM(notional)` por `SUM(notional / COALESCE(NULLIF(leverage, 0), 1.0))`.
  - O dashboard agora reporta com precisão matemática a margem real empenhada ($6.775,82 / 72,3% de utilização) em vez de notional bruto alavancado ($20.327,47 / 216,8%), restaurando a exibição correta de margem livre ($1.194,91).
- **Timeout no Árbitro LLM & Integração Google Gemini Flash (`chatgpt_assistant.py`, `consensus_judge.py`):**
  - Adicionado suporte nativo ao **Google Gemini Flash** (`gemini-3.8-flash`) via SDK `google-genai` para arbitragem ultrarrápida (<800ms) com structured JSON output.
  - Aumento do timeout para 8.5s quando utilizando fallback do Ollama local (`llama3.1:latest` na RTX 3060), eliminando os timeouts crônicos de 4.5s no loop do daemon.
- **Governança de Testes no WSL (`pytest.ini`):**
  - Adicionada flag `addopts = --ignore=tests/ui` para garantir execução rápida e 100% verde da suíte completa de backend (556 testes aprovados) sem conflito de display headless ou porta 5000.

---

## [1.0.1] - 2026-10-20 - Desmembramento & Isolamento Definitivo no WSL

### Adicionado
- **Handover Operacional e Arquitetural (`HANDOVER.md`):** Documento detalhado sobre a operação 100% isolada no WSL, governança e monitoramento de daemons (Flask 5000, Paper Trading e Microestrutura).
- **Consolidação de Documentação:** Centralização de `docs/IA_Trader_Documentacao_FINAL_VERSAO_1_0.txt` e microagentes `.agents/` diretamente dentro do repositório `/home/eudespatricio/ia_trader`, eliminando dependências externas do disco compartilhado `D:\Projeto`.

---

## [Não lançado] - 2026-10-14/15 - Auditoria e Correções

### Alterado
- **Transição de Timeframes Intraday (2026-10-16):** Alinhamento operacional do Scalper (Majors BTC/ETH/SOL) para candles 3m com gatilho de momentum rápido e do Golden Pot (Radar Altcoins) para 5m com expansão de volatilidade calibrada; polling ágil a 3m para posições ativas; Smart Trade Exit Ladder mantida intacta; reinício a quente via supervisor com restauração total de estado (trade SOLUSDT preservado).
- **Funil de sinais (2026-10-15):** instrumentação pura (NÃO muda estratégia/decisões): tabela `signal_funnel` (hora UTC x estratégia x estágio, `reject:<motivo>`) alimentada por `PaperTradingEngine.funnel_inc` (dedupe por barra, flush ~30 s e no shutdown); `reset_pilot` a limpa.
- **E8 (2026-10-15):** gate de fluxo ativo (`TapeReadingAgent`, lê `microstructure.db` em modo RO) após a porta do comitê em SCALP/GOLDEN_POT/DAY TRADE: voto do tape deve confirmar a direção (oposto/HOLD bloqueia; dados ausentes = fail-open marcado); auditoria contrafactual em `flow_gate_log`. Piloto reiniciado. Ver ADDENDUM E8.
- **E7 (2026-10-15):** SCALP, GOLDEN_POT e DAY TRADE passam obrigatoriamente pelo comitê (scalp deixa de usar confidence 0.85/±0.80); GOLDEN_POT v3 = momentum + volatilidade extraordinária; **Smart Trade Exit Ladder** comum (TP1 40% + BE, TP2 30% + trailing por ATR sem lookahead, TP3/trailing no runner; perfis em `STRATEGY_PROFILES`). Piloto reiniciado. Ver ADDENDUM E7.
- **GOLDEN_POT v2 (E5, 2026-10-15):** entrada só com concordância do comitê completo (sem veto), `confidence`/`consensus`/`risk` reais, cooldown 16 barras, 1 GP/vela, filtro de faca-caindo, exclusão de ativos tokenizados, ≥400 candles com `sma_200` válida; lote = margem `paper_lot_usd` (padrão US$100) com alavancagem do Smart Trader (`leverage_policy.py`, teto 5x, liquidação). Piloto reiniciado; E4 invalidado para GOLDEN_POT.

### Corrigido
- **Auditoria Estrutural Argon — 6 Correções Validadas em Teste Offline A/B (2026-10-17):**
  1. **Deduplicação do `_flow_gate` por `(strategy, symbol, bar_ts)` (`scripts/run_paper_simulation.py`):** Impede a reavaliação da mesma vela fechada a cada 15s (redução de 99,2% na inflação da `flow_gate_log`) e elimina entradas atrasadas com preço antigo (*stale price*, como o trade `d3be50b1` que havia entrado 9m32s após o fechamento).
  2. **Alinhamento Temporal de Polling e Ratchet do Trailing (`smart_trade.py`, `scripts/run_paper_simulation.py`):** Posições `GOLDEN_POT` (5m) atualizam via velas fechadas de 5m e `SCALP`/`DIRECTIONAL` (3m/1h) via 3m, com inicialização imediata de `_last_tick_bar_ts` na abertura e evolução do `_ratchet_trailing` restrita ao fechamento do bucket nativo da estratégia (`prof.bar_ms`).
  3. **Priorização de Momentum no Scanner do Golden Pot (`agents/golden_pot_agent.py`, `scripts/run_paper_simulation.py`):** `SWING_BREAKOUT` avaliado antes de `SCALP_REVERSION` e fila `top_swings + top_scalps` priorizada para não sufocar rompimentos com ativos em exaustão de VWAP (+38,5% de candidatos de momentum detectados no backtest de 5m).
  4. **Bloqueio de Colisão de Ativo entre Estratégias e Calibração Fat-Tail do Golden Pot (`smart_trade.py`):** `_open_ladder_position` e `evaluate_swing_opportunities` vedam múltiplas posições simultâneas no mesmo símbolo independente da estratégia; `GOLDEN_POT.sl_atr_mult` calibrado de `1.0x` para `1.5x ATR` (alinhado ao `trail_atr_mult = 1.5x ATR`), absorvendo retestes naturais de rompimento em altcoins (Win Rate subiu de 33,3% para 50,0% no replay 5m).
  5. **Escalonamento de `ATR_PCT_EXTREME` por Timeframe e Sincronismo UTC no `restore_state` (`leverage_policy.py`, `smart_trade.py`):** Limiar de volatilidade extrema ajustado por timeframe (`3m`: `1.2%`, `5m`: `1.5%`, `15m`: `2.0%`, `1h`: `3.0%`, `4h`: `5.0%`) e `current_day_utc` sincronizado na restauração.
  6. **Consolidação por `position_id` no `PerformanceTracker` e `LearningTracker` (`performance_tracker.py`, `smart_trade.py`):** `LearningTracker` passa a receber `pos.realized_pnl` (acumulado das parciais) em vez do `net_pnl` apenas da última perna (`BREAKEVEN_STOP -$0.05`), e `PerformanceTracker.compute_metrics_from_db()` agrega por `position_id` (excluindo `FUNDING` isolado e posições abertas), impedindo que trades vencedores em `TP1 + Breakeven` sejam contabilizados como derrotas no `RollbackGuard`.
- **Isolamento de Velas Pré-Entrada (2026-10-16):** Em `smart_trade.py` (`update_market_tick`) e `scripts/run_paper_simulation.py` (`_update_symbol`), corrigido vazamento temporal onde candles anteriores à abertura da posição (`bts < entry_timestamp`) avaliavam a escada de saída e disparavam falso Stop Loss em trades de rompimento (ocorrido em `BTWUSDT`); barras pré-entrada agora são estritamente filtradas no polling e bloqueadas na ladder; testes de regressão adicionados; trava de cooldown do RollbackGuard liberada.
- **Lookahead V1-V8:** CPI no dia 20 do mês seguinte; FEDFUNDS no fim do mês+1; removido `bfill`; snapshots macro/order book só na última barra; `as_of_date` em VIX/DXY/SP500; candle em formação descartado. V9 corrigido com atualização de trailing apenas em barras fechadas.
- **Execução:** taxa de saída em dobro (`smart_trade.py`); cota diária reaberta na virada UTC; teto de margem no carry; race em `update_market_tick`; TP1 parcial duplicado; `entry_fees` em `funding_carry`.
- **Paper trading:** `restore_state()` (ledger, `MANUAL_RESET`); swing com 400 candles + warmup `sma_200` (viés comprador); A3 (sem SL/TP com dados pré-entrada); A1 (SL/BE/MANUAL como taker 0,06% + 0,03% slippage); win_rate por `position_id`; `position_size` em USD no swing.
- **Decisão:** NaN→confiança, peso de fallback, validação de LLM, divisão por zero em `signal_generator`.

### Adicionado
- `data/db_maintenance.py` (checkpoint WAL; purge de símbolos esparsos em dry-run).
- Supervisor: healthcheck 5s, 3 falhas, re-adoção de PID; `logs/flask.log`.
- `docs/CRITERIOS_APROVACAO_PILOTO.md` e `scripts/pilot_report.py`.
- Suíte backend: **544 testes passando** (`tests/test_pre_entry_regression.py` expandido com regressão das 6 correções Argon).

### Pendente / Propostas
- V9; ajustes de consenso (agentes neutros, vetos inertes, double counting) aguardam backtest A/B.
- Piloto pré-reset REPROVADO (35 trades, expectância bruta -0,995%, viesado); piloto limpo desde o reset de 2026-10-14/15, parâmetros congelados >= 56 dias. Alfa NÃO demonstrado.

---

## [1.0.0] - 2026-10-14 - Release Oficial (10 Fases Homologadas)

### Adicionado
- **Ponto de Entrada Unificado (`launcher.py`):**
  - CLI com suporte a flags operacionais: `--db`, `--host`, `--port`, `--headless`, `--no-trader`, `--paper-only`.
  - Orquestração simultânea e resiliente de threads (Paper Trading, TaskScheduler e Servidor Web Flask).
  - Encerramento gracioso via sinais `SIGINT` e `SIGTERM` com `PRAGMA wal_checkpoint(TRUNCATE)` e `PRAGMA optimize`.
- **Empacotamento Standalone com PyInstaller (`ia_trader.spec`):**
  - Binário executável independente autocontido (`dist/ia_trader/ia_trader` - 21.5 MB).
  - Coleta automática e empacotamento de templates web, licença e dependências analíticas (`lightgbm`, `sklearn`, `ta`, `aiohttp`, `flask`).
  - Suporte transparente a `sys._MEIPASS` para extração e renderização de templates em tempo de execução.
- **Suíte de Testes de Hardening e Concorrência (`tests/test_hardening_simulation.py`):**
  - Validação de estresse com 6 threads concorrentes realizando 120 escritas em SQLite WAL sem locks.
  - Testes de disparo de Circuit Breakers (cooldown por 4 perdas consecutivas) e recuperação supervisionada.
  - Elevação da suíte global para **208/208 testes com 100% de aprovação (Zero falhas, 0:01:12)**.

---

## [1.0.0-alpha.8] - 2026-10-14

### Adicionado
- **Módulo Scanner de Pares e Volatilidade Anômala (`pair_scanner.py`):**
  - Detecção precoce de anomalias de volatilidade (ATR relativo $\ge 2.0\times$) e surtos anormais de volume ($\ge 2.5\times$).
  - Detecção de colapso de preços e risco crítico de delistagem ($\le -35\%$), atribuindo isolamento e $0\%$ de alocação de capital.
  - Alocação isolada e independente de capital de risco para pares voláteis (teto de $5\%$).
- **Módulo Educacional Interativo e Didática de Trading (`educational_module.py`):**
  - Tradução e explicabilidade em linguagem simples de operações quantitativas ("Por que a IA comprou/vendeu?").
  - Análise pedagógica de risco, dimensionamento de Stop Loss por ATR e assimetria R:R.
  - Glossário quantitativo completo (`ORDER_BLOCK`, `FAIR_VALUE_GAP`, `LIQUIDITY_SWEEP`, `ATR`, `FUNDING_RATE`, `CIRCUIT_BREAKER`, `RISK_REWARD`).
- **Módulo de Comandos de Voz e Linguagem Natural (`voice_commands.py`):**
  - Roteador semântico para comandos textuais ou via voz ("status do robô", "mostrar últimas operações", "pausar operações", "retomar operações", "qual o regime do mercado", "explicar último trade").
  - Integração direta com `RollbackGuard` para bloqueio emergencial e `PerformanceTracker` para telemetria.
- **Módulo de Gestão de Usuários e Controle de Acesso (`auth_module.py`):**
  - Armazenamento com hash PBKDF2-HMAC-SHA256 (100.000 iterações + salt criptográfico de 16 bytes).
  - RBAC com três níveis de assinatura (`FREE`, `PRO`, `PREMIUM`) com controle estrito de pares, timeframes, golden pots e comandos de voz.
  - Rastreabilidade de consentimento dos termos de uso (LGPD / GDPR).
- **Módulo Legal & Compliance:**
  - `LICENSE.txt`: licença de software e termo de isenção de recomendação financeira.
  - `templates/terms_of_use.html` e `templates/privacy_policy.html`: páginas de termos e privacidade.
- **Rotas REST Integradas no Flask (`flask_interface.py`):**
  - `/terms`, `/privacy`, `/api/educational/glossary`, `/api/educational/explain`, `/api/voice/command`, `/api/scanner/opportunities`.
- **Suíte de Testes da Fase 9 (`tests/test_auxiliary_modules.py`):**
  - 21 novos testes automatizados elevando a suíte para **205/205 testes passando (100% Green)**.

---

## [1.0.0-alpha.7] - 2026-10-14

### Adicionado
- **Módulo de Memória Cognitiva & Aprendizado Adaptativo (`learning_tracker.py`):**
  - Tabela `agent_learning_memory`: armazena deliberações com voto de cada agente, regime de mercado e desfecho real de trade (Win, Loss, PnL).
  - Tabela `agent_regime_weights`: calibração dinâmica de pesos do comitê com base em acertos empíricos e Brier score por regime de mercado.
  - Classe `ModelEvolutionManager`: protocolo Champion-Challenger para retreinamento contínuo de modelos sem parada de sistema (hot-swap seguro com exigência de ganho $\ge 0.5\%$ em ROC-AUC/Accuracy).
- **Módulo Agendador de Tarefas Periódicas (`scheduler.py`):**
  - Loop assíncrono para recalibração de pesos de agentes (a cada 30 min).
  - Loop assíncrono para checagem de retreinamento de modelos (a cada 6h / diário).
  - Manutenção periódica do banco SQLite (`PRAGMA wal_checkpoint` e `optimize` diário).
- **Módulo de Telemetria Financeira (`performance_tracker.py`):**
  - Fonte única da verdade para PnL líquido, equity, pico de capital, Maximum Drawdown ($ e %), Win Rate, Profit Factor, Payoff Ratio, sequências (streaks) e índices de Sharpe, Sortino e Calmar.
  - Decomposição analítica de performance por estratégia (`SCALP`, `GOLDEN_POT`, `CARRY`).
  - Persistência de snapshots históricos na tabela `performance_snapshots`.
- **Módulo de Estabilidade e Circuit Breakers (`rollback_guard.py`):**
  - Circuit Breaker de Drawdown Total (10.0%): trava automática de novas ordens para preservação de capital.
  - Circuit Breaker de Perdas Consecutivas (4 stops): cooldown obrigatório de 2h contra overtrading e desvio de regime.
  - Auto-Rollback por Degradação: detecção de queda crítica de Win Rate (< 30%) e reversão para parâmetros ultraconservadores.
  - Parada manual de emergência e reset supervisionado com trilha de auditoria na tabela `circuit_breaker_events`.
- **Novos Endpoints REST no Dashboard Flask (`flask_interface.py`):**
  - `GET /api/telemetry/performance`: métricas financeiras completas.
  - `GET /api/telemetry/circuit-breaker`: estado ao vivo do guardião (`CLEAR`, `COOLDOWN`, `TRIPPED`).
  - `POST /api/telemetry/circuit-breaker/reset`: reset supervisionado de circuit breaker.
  - `POST /api/telemetry/emergency-stop`: acionamento imediato de parada de emergência.

### Modificado
- `smart_trade.py`: integrados os gates de segurança de circuit breaker em `can_execute_scalp()` e `can_execute_golden_pot()`; acionamento de telemetria e memória cognitiva ao encerrar trades em `close_position()`.
- `core.py`: incorporada a busca de pesos dinamicamente calibrados pelo regime de mercado no `TradingCore`.

---

## [1.0.0-alpha.6] - 2026-10-14

### Adicionado
- **Motor de Execução Smart Trade (`smart_trade.py`):**
  - Execução estrita em modo de simulação (Paper Trading) com bloqueio mandatório de ordens com capital real.
  - Separação e independência de cotas diárias: Scalps intradiários padrões (mínimo 2, teto 5/dia) e Golden Pots de alta convicção (máximo 3/dia) rodando de forma desacoplada sem canibalização.
  - Sistema de saídas parciais escalonadas (TP1 com realização de 50% + ajuste automático de Stop Loss para o Breakeven + TP2 para surfar expansões de tendência).
  - Otimização com compressão inteligente de snapshots de portfólio no SQLite (evita mais de 4.300 gravações redundantes por dia).
- **Daemon de Paper Trading Assíncrono (`scripts/run_paper_simulation.py`):**
  - Execução simultânea não-bloqueante (`asyncio.gather`) para múltiplos pares da Bitget/Binance.
  - Classificação macro de regime via `RegimeClassifier` (`BULL_TREND`, `BEAR_TREND`, `SIDEWAYS_RANGE`, `HIGH_VOLATILITY_PANIC`).

---

## [1.0.0-alpha.5] - 2026-10-14

### Adicionado
- **Simulador de Backtesting Institucional (`backtesting.py`):**
  - Modelagem estrita de microestrutura de custos: taxas maker (0.02%), taker (0.06%), slippage (0.02% a 0.03%) e rolagem de funding rate a cada 8h.
  - Colisão intra-barra conservadora (Stop Loss assumido primeiro em caso de overlap).
- **Módulo de Rigor Quantitativo (`statistical_rigor.py`):**
  - Cálculo do Deflated Sharpe Ratio (DSR - López de Prado) ajustado pelo número de testes múltiplos $N$.
  - Combinatorially Symmetric Cross-Validation (CSCV) para cálculo da Probability of Backtest Overfitting (PBO).
  - Registro atômico de ensaios e tentativas em `datasets/reports/trial_log.csv`.
- **Estratégias Institucionais Estruturais:**
  - Simulador de Funding Carry delta-neutro spot + perp (`funding_carry.py`).
  - Time Series Momentum com volatilidade alvo e banda de no-trade (`trend_following.py`).

---

## [1.0.0-alpha.4] - 2026-10-14

### Adicionado
- **Motor de Estrutura de Mercado & POI (`data/market_structure.py`):**
  - Algoritmo causal de identificação de fractais de Swing High / Swing Low (janela causal $N=3$).
  - Detecção de Fair Value Gaps (FVGs) e Order Blocks (OBs) de ignição institucional com deslocamento $\ge 1.5\times$ ATR.
  - Piscinas de liquidez Buy-Side (BSL) e Sell-Side (SSL) e detecção algorítmica de Liquidity Sweeps (varredura de stops com rejeição).
  - Distância percentual contínua para o suporte mais próximo (`dist_support_pct`) e resistência (`dist_resistance_pct`).
- **Comitê de Decisão Multi-Agente (`agents/`):**
  - `TechnicalAgent`: análise de Machine Learning tabular + confluência com POI e Sweeps.
  - `OrderflowAgent`: desbalanceamento de livro L2 e volume profile.
  - `SentimentAgent`: sentimento contrariano Fear & Greed e notícias CryptoPanic indexadas rigorosamente em D-1.
  - `MacroAgent`: correlações macroeconômicas DXY, VIX e S&P 500 em D-1.
  - `OnchainAgent`: fluxos de stablecoins e TVL DefiLlama em D-1.
  - `RiskSentinelAgent`: poder de veto absoluto por volatilidade anômala, iliquidez, spread alargado e proximidade de resistência/suporte imediato.
- **Juiz de Consenso Ponderado (`consensus_judge.py`):**
  - Ponderação matemática com precedência estrita de veto e timeout de 2.5s para árbitro LLM com fallback local.

---

## [1.0.0-alpha.3] - 2026-10-14

### Adicionado
- **Motor de Treinamento de Modelos (`model_trainer.py`):**
  - Modelos LightGBM e Random Forest com Triple-Barrier labeling (TP, SL e barreira temporal).
  - Validação cruzada temporal (*PurgedGroupTimeSeriesSplit*) com janela de embargo para impedir vazamento de autocorrelação.

---

## [1.0.0-alpha.2] - 2026-10-14

### Adicionado
- **Engenharia de Features Locais (`data/feature_engineering.py`):**
  - 100% vetorizado em `ta` e `numpy` para baixa latência (< 10ms por lote de 500 velas).
  - Indicadores de tendência (SMA 20/50/200, EMA 9/21, MACD), osciladores (RSI 14, Estocástico), volatilidade (ATR 14, Bandas de Bollinger, Bandwidth, NATR).
  - Microestrutura: OBV, Z-score de volume de 20 períodos, desvio de VWAP e imbalance de livro de ofertas.
  - Fatores macroeconômicos alinhados rigorosamente por release_date (anti-lookahead).

---

## [1.0.0-alpha.1] - 2026-10-14

### Adicionado
- **Camada de Dados 100% Gratuita (`data/data_integrations.py`):**
  - Conectores assíncronos independentes para Bitget v2 pública, Binance pública (data.binance.vision), CoinGlass scraping, FRED, Yahoo Finance REST, CryptoPanic e DefiLlama.
- **Gerenciador de Cache Local Multi-Cadência (`data/data_loader.py`):**
  - Cache persistente SQLite em modo WAL (`datasets/market_cache.db`).
  - TTL configurável por cadência de dados e ordenação temporal cronológica estrita.

---

## [1.0.0-alpha.0] - 2026-10-14

### Adicionado
- Setup inicial da arquitetura, governança e definição formal da **Regra de Ouro (Golden Rule)**.
- Documento de rastreabilidade [EVOLUTION_LOG.md](EVOLUTION_LOG.md) e cronograma de 10 fases [CRONOGRAMA_MODULAR.md](CRONOGRAMA_MODULAR.md).
