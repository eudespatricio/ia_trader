# Gaps, Auditoria & Roadmap — Fechamento Patch S8 (`2026-12-13`), Wave S8-3 (`2026-12-10`), Wave S8-2, Wave S8-1, Patch S7 (`v1.0.23`) & Backlog S8

Fechamento de domingo do **Patch S8 (`2026-12-13`)** ([05_e2e_go_nogo_consolidation.json](file:///home/eudespatricio/ia_trader/datasets/reports/s8_closure_20261213/05_e2e_go_nogo_consolidation.json)), da Onda S8-3 (`2026-12-10`; relatórios OOS em [s8_wave3_dir_oos_20261210.json](file:///home/eudespatricio/ia_trader/datasets/reports/s8_wave3_dir_oos_20261210.json) e [s8_wave3_risk_scalp_oos_20261210.json](file:///home/eudespatricio/ia_trader/datasets/reports/s8_wave3_risk_scalp_oos_20261210.json)), da Onda S8-2 ([s8_wave2_ml_oos_20261210.json](file:///home/eudespatricio/ia_trader/datasets/reports/s8_wave2_ml_oos_20261210.json)), da Onda S8-1 (`datasets/reports/audit_20261209/` e [s8_wave1_oos_20261210.json](file:///home/eudespatricio/ia_trader/datasets/reports/s8_wave1_oos_20261210.json)) e do Patch S7 (`v1.0.19–v1.0.23`). Detalhes históricos da S6 em [PLANO_EVOLUTIVO_S6.md](file:///home/eudespatricio/ia_trader/docs/PLANO_EVOLUTIVO_S6.md).

---

## 0-s8-closure. Fechamento Patch S8 (`2026-12-13`) — `GO` Operacional/Linter & `HOLD` Estratégia/ML

1. **Revisão S8 & Comportamento ao Vivo ([01_s8_trades_and_model_behavior.json](file:///home/eudespatricio/ia_trader/datasets/reports/s8_closure_20261213/01_s8_trades_and_model_behavior.json)) — `AUDIT_COMPLETE / HOLD`:**
   - Janela S8 (`2026-12-07 01:00Z .. 2026-12-13 22:25Z`): `8` posições abertas e encerradas (`0 OPEN`, **100% `SHORT`**, `1W/7L`, WR `12.5%`, PnL `-$524.32`, PF `0.2705`, `-5.59R`; Pre-S8-2 `2` `-$230.44`, Post-S8-2 `6` `-$293.88`; incluindo carryover `3609ccdc`: `9` pos, `-$338.05`). Equity `$10,862.93 -> $10,414.26` (`-4.13%`), `3` cooldowns de Circuit Breaker (`CLEAR`).
   - Causa raiz `100% SHORT`: trava baixista unânime nos agentes contextuais (`MacroAgent` `380/380 SELL`, `OnChainAgent` `0 BUY / 317 SELL`, `SentimentAgent` `0 BUY / 218 SELL`); após S8-2, `TechnicalAgent BUY` subiu (`2.0% -> 20.0%`), mas `32/35` morreram em `committee_disagree` contra `MacroAgent`. `0 SCALP` (`31` gatilhos `100% SELL`, `26/31` barrados por `ML 15m >= 0.45`, `4` disagree, `1` flow_gate) e `0 SWING_4H` (`0/120` rompimentos Donchian40).
   - ML ao vivo S8: `15m` pós-S8-2 (`1,950` barras): atividade `1.79%` (`>=0.45`), skew `2.50x` (`RF 4.83x`), TB acc `23.53%` (`BUY 50.0%`, `SELL 12.5%`); `1h` (`495` barras): `0.0%` ativa `>=0.55`. `0` chamadas do árbitro `agy` (`65/68` discordâncias saíram em `base_decision==HOLD`).
2. **Retreino Staged ML (`15m` / `1h`) & Calibração de Agentes ([02_ml_retrain_and_agent_calibration.json](file:///home/eudespatricio/ia_trader/datasets/reports/s8_closure_20261213/02_ml_retrain_and_agent_calibration.json)) — `NO-GO` (Champions & Factory Weights Retidos):**
   - `15m`: reprovado no gate conjunto WF (`lgbm LL 1.07480 -> 1.07464`, `rf LL 1.07595 -> 1.07625`) e OOD 41k `DOGE/LINK/NEAR` (`PF 1.379 -> 1.088`); checagem P0 ao vivo `CLEAR` (`0` NaN/Inf, skew S8 `1.21x` / 30d `1.83x`) -> mantidos `models/*_15m_v1.joblib` (Dec 10).
   - `1h`: reprovado no gate WF e atividade `>=0.55` (`0.002%` OOS / `0.000%` 30d/S8) -> mantidos `models/*_model_v1.joblib` (Nov 30).
   - `LearningTracker` & CFs: scoring WAL-safe (`scored=815`, S8 CF `BUY n=95 r_4h=+0.742R` vs `SELL n=386 r_4h=-0.088R`). Ablação causal (`147` trades / `687` CFs) mostrou ganho `0.000` PF/PnL em variantes `LIMIT 30/100/200` e `hierarchical` (`lam=0.97/0.99`) vs fábrica, enquanto produção (`V1b`: fábrica + dampening TTL 72h) lidera (`all147 PF 1.519 $+2160.9`, `pilot47 PF 1.480 $+799.5`) -> `hierarchical` mantido desligado até `>= 25–30` trades pós-piloto por regime.
3. **Sincronia de Dados & Higienização ([03_sync_and_hygiene.json](file:///home/eudespatricio/ia_trader/datasets/reports/s8_closure_20261213/03_sync_and_hygiene.json)) — `GO`:**
   - Todos os 8 majors sincronizados até `2026-12-13` (`candles` 5m/15m/1h/4h/1d, `funding_rates` `16:00Z`, `macro_daily_history` + calendário); `audit_and_dedup_candles.py --check` `0` duplicatas, `quick_check=ok`, `microstructure.db` WAL truncado (`8.33MB -> 0B`).
   - Raiz de bytes NUL nos logs: desligamentos históricos WSL2 pré-`2026-11-22` (`0` novos NULs desde então; `/proc` confirma `O_APPEND` ativo) + `136` linhas vazadas de pytest em `datasets/supervisor.log`. Patch em [system_supervisor.py](file:///home/eudespatricio/ia_trader/scripts/system_supervisor.py) (guarda pytest + `RotatingFileHandler` 20MBx2 + `_pid_has_non_append_fd` + `O_APPEND` `ftruncate`), limpeza de `shadow_runner.{pid,log}` (PID 297365 morto) / `data/paper_simulation.db` (0B), atualização de [.gitignore](file:///home/eudespatricio/ia_trader/.gitignore) e `rmdir models_s82_candidate`.
4. **Linter Automatizado & Testes Independentes ([repo_linter.py](file:///home/eudespatricio/ia_trader/scripts/repo_linter.py) [`474L`], [test_repo_linter.py](file:///home/eudespatricio/ia_trader/tests/test_repo_linter.py) [`420L`], [test_s8_closure_invariants.py](file:///home/eudespatricio/ia_trader/tests/test_s8_closure_invariants.py) [`139L`], [04_repo_linter_report.json](file:///home/eudespatricio/ia_trader/datasets/reports/s8_closure_20261213/04_repo_linter_report.json)) — `GO`:**
   - Regras `L001..L013` em stdlib pura + [linter_baseline.json](file:///home/eudespatricio/ia_trader/config/linter_baseline.json) (`357` warnings legados, `0` `L001..L003`); corrigido `L007` em [trend_following.py](file:///home/eudespatricio/ia_trader/trend_following.py). `--check --json` passa com `203` arquivos, `errors=0, warnings=0`; `60/60` + `9/9` + `4/4` testes verdes.
5. **Consolidação E2E & Revisão Cross-Model ([05_e2e_go_nogo_consolidation.json](file:///home/eudespatricio/ia_trader/datasets/reports/s8_closure_20261213/05_e2e_go_nogo_consolidation.json)) — `GO` Operacional (`1434 passed` + `10/10` Playwright):**
   - `s8-reviewer` (`Gemini 4 Carbon High` após `429` em `Claude Opus 5.5`): **`VERDICT: APPROVE`** (`0×P0/P1`). Pós-isolamento de [test_dashboard_performance.py](file:///home/eudespatricio/ia_trader/tests/test_dashboard_performance.py) em [pytest.ini](file:///home/eudespatricio/ia_trader/pytest.ini) e remoção de `models_s82_candidate/`: `.venv/bin/python -m pytest -q` **`1434 passed, 1 skipped, 6 xfailed`** (`163.64s`), Playwright isolado **`10 passed`** (`23.06s`), HTTP `/api/status` & `/api/regime` `200`, daemons `663/688/691/693` vivos e `pilot_start_utc` intacto.
   - **[P2/P3 Notas Não-Bloqueantes & Roadmap S9/P3]:**
     - `P2` ([eval_s8_wave3_risk_scalp_oos.py](file:///home/eudespatricio/ia_trader/scripts/eval_s8_wave3_risk_scalp_oos.py):342, [eval_s8_wave3_dir_oos.py](file:///home/eudespatricio/ia_trader/scripts/eval_s8_wave3_dir_oos.py):32): `L006` (`os.nice(10)`) e `L009` (`OOS_START_1H`) na baseline — limpar na próxima manutenção S8-3.
     - `P2` ([test_wave_s8_3_audit.py](file:///home/eudespatricio/ia_trader/tests/test_wave_s8_3_audit.py):46): `not re.search(...) or "tempfile" in src` faz curto-circuito quando `tempfile` é importado (mitigado por check AST em `:37-44`).
     - `P2` ([db_maintenance.py](file:///home/eudespatricio/ia_trader/data/db_maintenance.py):195-202): `prune_microstructure_history` executa `DELETE` monolítico (`45d = 776,816` linhas em dry-run) — fatiar em lotes antes de podar em produção.
     - `P2` ([pytest.ini](file:///home/eudespatricio/ia_trader/pytest.ini)): mover `tests/test_dashboard_performance.py` para `tests/ui/` quando migrar seletores Playwright.
     - `P3`: `repo_linter.py:87` (colisão `bool`/`int` no `L008`), `repo_linter.py:114` (exigir `uri=True` junto a `mode=ro` no `L011`), `system_supervisor.py` (`_pid_has_non_append_fd` restrito ao PID líder), `run_paper_simulation.py` (anexar handler aos loggers `ia_trader.consensus`/`ia_trader.chatgpt_assistant`), `trend_following.py:17-18` (`L009` `field`/`Tuple`).
     - **Foco Wave S9/P3:** Quebrar trava unânime `Macro/OnChain/Sentiment SELL` vs expectância contrafactual `BUY` (`+0.742R`), investigar skew `RF 15m` (`4.83x`) / OOD e redesenhar `DIRECTIONAL_1H` (`Meta-Labeling`).

---

## 0-s8-3. Fechamento Onda S8-3 (`2026-12-10`) — Auditoria Causal OOS (`4/4 NO-GO`, Produção Preservada)

Nenhuma regra, agente, arquivo de produção ou modelo `.joblib` foi modificado (disciplina estrita `GO`-only).

1. **Track A (`DIRECTIONAL_1H`, [eval_s8_wave3_dir_oos.py](file:///home/eudespatricio/ia_trader/scripts/eval_s8_wave3_dir_oos.py) [`385L`], [s8_wave3_dir_oos_20261210.json](file:///home/eudespatricio/ia_trader/datasets/reports/s8_wave3_dir_oos_20261210.json)) — `NO-GO` (`A1`, `A2`, `0/22 ML1H_DECOUPLED`):**
   - `A1_SELL_GUARD_ONLY` reduziu perdas nos shorts OOS (`-162.72R -> -136.79R`) e elevou Pilot (`+3.05R -> +5.50R`), mas liberou capacidade para longs perdedores (`longPF 0.7591 -> 0.7534`, `longR -269.47R -> -279.70R`), piorando o PF OOS líquido (`0.8048 -> 0.7977`, WF `0/3`). `A2_NO_BULLTRAP_SYMMETRIC` piorou (`OOS PF 0.7726, -446.23R`, WF `0/3`).
   - `ML1H_DECOUPLED` revelou dois tetos estruturais: (i) no `ConsensusJudge`, `conf = min(0.99, max(0.51, wavg_conf * (0.80 + 0.20*agreement)))` barra votos ML de `0.48–0.55` abaixo de `CONF_MIN=0.70` (`3/114` a `0.55`, `64/1840` a `0.50`); (ii) baixar o corte standalone para `0.48–0.52` é negativo OOS (`PF 0.8400–0.9463`, WF `1/3`), enquanto `PURE_ML1H_CAUSAL_055` (`n=151, PF=1.1516, +14.47R, DD=9.84%`, WF `2/3`: `2024 +3.62R`, `2025 +9.06R`, `2026 n=1 -1.09R`, Pilot `n=7 PF=0.4695 -2.96R`) falha apenas no gate de atividade (`0.504% < 1%` causal; `0.00%` no refit full-history com teto `max=0.5471`).
2. **Track B (`RiskSentinelAgent` S/R `0.15%`, [eval_s8_wave3_risk_scalp_oos.py](file:///home/eudespatricio/ia_trader/scripts/eval_s8_wave3_risk_scalp_oos.py) [`360L`], [s8_wave3_risk_scalp_oos_20261210.json](file:///home/eudespatricio/ia_trader/datasets/reports/s8_wave3_risk_scalp_oos_20261210.json)) — `NO-GO` (`DIRECTIONAL` & `SCALP`):**
   - `DIRECTIONAL_1H` OOS vetados (`n=43`) perderam (`PF=0.9445, -1.74R`; Pilot `n=1 -1.14R`); `SCALP_15M` teve `0` vetos em `PRE30D`/`Strict_PostDec02` e `3/3` perdedores (`PF=0.0, -3.63R`) em `OutOfDomain_DOGE_LINK_NEAR` (relaxar piorou OOD `PF 0.8221 -> 0.785`).
   - Replay `ETHUSDT 2026-12-09 12:30Z` confirmou que `dist_resistance_pct=0.1147%` veio do `MarketStructureDetector` `15m` (`swing_window=3`) e, sem veto Fase 2, o comitê atingiria apenas `0.669 < 0.70`; no ledger ao vivo, os `6` vetos `SUPPORT_PROXIMITY` `SELL` (`n=5` scored, `avg_r4h=+1.91R`) têm amostra insuficiente (`n<10`) e são contrariados pelo OOS.
3. **Track C1 (`SCALP_15M` `S0` vs `S1` Janelas Alinhadas + Modelos `15m` S8-2) — `NO-GO`:**
   - Apesar da boa calibração (`CAUSAL_PRE30D` `skew=1.54x, ECE=0.0101, acc=54.52%`; `OOD` `skew=1.40x, ECE=0.0072`), `S1` gerou exatamente os mesmos trades que `S0` em `4/4` células `(janela, modelo)` (`CAUSAL_PRE30D n=9 PF=1.3499 +1.58R`, `OOD n=109 PF=0.8221 -13.62R`). Empate não-informativo reprovado.
4. **Track C2 (`CAL-01` Confidence Dampening & Spotcheck `19:45 BRT`) — `NO-GO` (Dampening Protetor Confirmado):**
   - Nas `141` linhas com dampening (`128` scored, todas `n=5..11`), o retorno contrafactual foi **`avg_r4h=-0.3066R (-39.24R`, `tp1_first=24.3%`)** vs **`+0.2268R (+102.49R)`** sem dampening (`n=481`); mesmo unânimes `5/5 DIRECTIONAL` (`n=14` scored) tiveram `-1.055R` (`14.3%` pos). Sim A (`n<5 -> n<12`) desbloqueou `29` linhas (`22` scored) com `avg_r4h=-0.5650R (-12.43R)`.
   - Spotcheck `2026-12-10 19:45 BRT` (`SOLUSDT`/`BTCUSDT` `SCALP SELL 5/5` bloqueado em `0.671/0.666 < 0.70`, com `BEAR_TREND` a `70.9h/72h` TTL): apenas `n=2` casos SCALP sem `r_4h` (`r_1h=+0.623/-0.03`) — reavaliar exceção exclusiva para `SCALP` somente quando houver `>= 10` contrafactuais SCALP scored.
   - **[P2 Roadmap]:** `LIMIT 30` particionado nos `4` regimes mantém todos os agentes abaixo de `min_samples_for_weights=12` (Ridge dormente), e o núcleo `DIRECTIONAL_1H` baseline segue em `OOS PF=0.8048 (-432.19R)` -> próximo passo estrutural recomendado: **Wave P3 (Meta-Labeling / redesign do núcleo `DIRECTIONAL_1H`)** e suíte [test_wave_s8_3_audit.py](file:///home/eudespatricio/ia_trader/tests/test_wave_s8_3_audit.py).

---

## 0-s8-2. Fechamento Onda S8-2 (`2026-12-10`) — Track 15M Promoted (`GO`) & Track 1H Guarded (`NO-GO`)

### A. Causas-Raiz Resolvidas & Promoção Seletiva em Produção **[RESOLVED]**
1. **Equalização Direcional de Priors na Calibração Platt (`dir_eq_platt_v1`):** Em [model_trainer.py](file:///home/eudespatricio/ia_trader/model_trainer.py), `CalibratedMulticlassModel(..., balance_directional_priors=True)` pondera `y_cal` (`sw[0]=1.0`, `sw[1]=0.5*(n_buy+n_sell)/n_buy`, `sw[2]=0.5*(n_buy+n_sell)/n_sell`, preservando `sum(sw)==N` e a massa de `HOLD`) para eliminar a amplificação direcional (~`5.5x`) quando os últimos 20% (`inner_cal`) caem em cauda baixista/altista; `ModelTrainer` expõe `class_weight` configurável (default `"balanced"`).
2. **Poda Estacionária `F0_TECH_NON_STATIONARY_EXTRA` (`40 -> 33` features):** Exportado `F0_TECH_NON_STATIONARY_EXTRA` (`dist_sma_200, dist_sma_50, macro_vix, macro_dxy, macro_regime_risk_off, funding_rate, funding_zscore`) sem alterar `DEAD_ML_FEATURES`, aplicado em `ModelEvolutionManager.run_retraining_cycle()` e `run_15m_retraining_cycle()` em [learning_tracker.py](file:///home/eudespatricio/ia_trader/learning_tracker.py), com recovery de `feature_schema_mismatch` / `calibration_schema="dir_eq_platt_v1"` restrito ao ciclo `15m` aprovado.
3. **Validação Causal OOS ([eval_s8_wave2_ml_oos.py](file:///home/eudespatricio/ia_trader/scripts/eval_s8_wave2_ml_oos.py), [s8_wave2_ml_oos_20261210.json](file:///home/eudespatricio/ia_trader/datasets/reports/s8_wave2_ml_oos_20261210.json)):**
   - **Track 15M (`SCALP_15M`) — `GO` (Promovidos `models/lgbm_15m_v1.joblib` & `models/rf_15m_v1.joblib`; backup em `models/backups/pre_s8_2_20261210/`):**
     * **Simetria & Calibração:** Skew `>=0.45` 30d (`17.217` barras, 6 pares) reduzido de `18.68x` (`68B/1270S`) para `1.99x` no bundle (`140B/278S`, `rate=2.43%`, `ECE=0.0122`, `acc=53.11%`) e `1.854x` no causal pre-30d (`ECE=0.0125`, `acc=52.93%`); pós-Dec02 estrito (`4.326`b): `12.38x -> 1.297x` (`CAUSAL_DEC02`) / `1.097x` (bundle, `acc=72.31%`); `OutOfDomain_41k` (`DOGE/LINK/NEAR`, `62.352`b sem sobreposição de ativo): `10.95x -> 1.359x` (`1450B/1067S`, `rate=4.04%`, `ECE=0.0050`, `acc=47.87%` vs `44.80%`).
     * **Economia OOS (`S0` & `S1`):** `CAUSAL_PRE30D` 30d `n=11, PF 1.1346 -> 1.5175, sumR +1.7155 -> +2.965, MaxDD 8.61% -> 3.08%`; `Strict_PostDec02` `sumR -3.2639R -> -2.1736R, DD 3.23% -> 2.16%`; `OutOfDomain_41k DOGE/LINK/NEAR` `n=51 (27L/24S), WR 54.90%, PF 1.3326/1.2921 -> 1.4916, sumR +11.66/+10.24 -> +13.097R, DD 5.58%`.
   - **Track 1H (`DIRECTIONAL_1H`) — `NO-GO` (Champions `models/{lgbm,rf}_model_v1.joblib` Retidos Intactos):** Mesmo em `H=16, tp/sl=1.5, cw=None`, o ensemble calibrado comprime `max(P)=0.5466 < 0.55` (`0.00%` no bundle; `0.5038% < 1.0%` no causal pre-2025). Restaurados defaults `(horizon=5, multiple_tp=1.2, multiple_sl=1.2, class_weight="balanced")` e mantido `evaluate_challenger_joint()` obrigatório sem bypass em `run_retraining_cycle()`, blindando o retreino diário contra auto-promoção não validada. *(Pista S8-3: `PURE_ML1H_CAUSAL_055` standalone atingiu `n=151, PF=1.1516, sumR=+14.47R, DD=9.84%`, indicando ganho ao desacoplar o limiar ML `0.55` do neurônio fallback RSI).*
4. **Suíte Independente & Revisão Cross-Model:** [test_wave_s8_2_ml.py](file:///home/eudespatricio/ia_trader/tests/test_wave_s8_2_ml.py) (`8 passed`, `485 <= 495` linhas), suítes ML/promoções (`54 passed`), suíte não-UI completa (`1349 passed, 1 skipped, 6 xfailed`) e revisão `s82-reviewer` (`VERDICT: APPROVE`, `0×P0/P1`).

### B. Notas P2/P3 Não-Bloqueantes (Revisão `#53` & Roadmap S8-3)
- **P2** `scripts/eval_s8_wave2_ml_oos.py:394`: `gate_bundle_true_oos` alimenta `p30_bundle` (onde `BTC/ETH/SOL` sobrepõem a cauda `inner_cal` do bundle, enquanto `OutOfDomain_41k` `DOGE/LINK/NEAR` já valida independentemente `skew=1.36x, rate=4.04%, ECE=0.0050, acc=47.87%`).
- **P2 (Roadmap S8-3):** Desacoplar `TechnicalAgent` 1h (`confidence_threshold=0.55` + fallback RSI dominante em `99.5%` das barras) para aproveitar o sinal calibrado puro (`PURE_ML1H_CAUSAL_055`: `PF=1.1516, DD=9.84%`), além das frentes abertas da S8-1 (guarda SELL contra-rali, `RiskSentinel` Fase 2 `RESISTANCE_PROXIMITY` e calibração `LearningTracker`).

---

## 0-s8-1. Fechamento Onda S8-1 (`2026-12-10`) — Infra/Histerese Shipped & Strategy `NO-GO` Hold

### A. Itens Resolvidos e Entregues em Produção **[RESOLVED]**
1. **Isolamento de Retreino ML em Subprocesso + Travas de Arena/Threads (`P1-1`):** Criado [ml_retrain_worker.py](file:///home/eudespatricio/ia_trader/scripts/ml_retrain_worker.py) (`158` linhas, `OMP/OPENBLAS/MKL_NUM_THREADS=2`, `MALLOC_ARENA_MAX=2`, `os.nice(10)`, JSON stdout + logs stderr) integrado ao `PaperTradingDaemon` (`use_subprocess_ml_retrain`, default `True` com `DataLoader`, invalidação automática de cache em `PROMOTED`, encerramento limpo de grupo de processo em `request_shutdown()`); [system_supervisor.py](file:///home/eudespatricio/ia_trader/scripts/system_supervisor.py) aplica `MALLOC_ARENA_MAX=2` e `OMP/OPENBLAS/MKL_NUM_THREADS=1` em Flask, Paper e Collector.
2. **Histerese `15m` & Heartbeat BTC (`P1-2`):** [microstructure_reader.py](file:///home/eudespatricio/ia_trader/data/microstructure_reader.py) (`get_cvd_window`) ancora a janela em `latest_minute_ms + 60_000` (eliminando a race do flush do coletor em `:01s`); [run_paper_simulation.py](file:///home/eudespatricio/ia_trader/scripts/run_paper_simulation.py) repassa `now_ts_ms=int(now_ts)` e só grava `_btc_regime_open_pos_bar_id` após sucesso; [regime_classifier.py](file:///home/eudespatricio/ia_trader/agents/regime_classifier.py) limpa `_fast_regime_active` expirado quando `df_15m` está ausente/`< 20`.
3. **Observabilidade, Rotação, Dual WAL & Manutenção Segura (`P1-4`, `P1-5`, `P1-6`):**
   - [system_supervisor.py](file:///home/eudespatricio/ia_trader/scripts/system_supervisor.py): `maybe_checkpoint_wal()` agora faz checkpoint também em `datasets/microstructure.db`; `maybe_rotate_logs()` rotaciona logs `> 50 MiB` em runtime via `copytruncate`.
   - [flask_interface.py](file:///home/eudespatricio/ia_trader/flask_interface.py): `_LiveTickAccessFilter` + `configure_werkzeug_access_filter()` suprimem acessos HTTP `200` de `/api/live-tick` preservando `4xx/5xx` e demais rotas.
   - [db_maintenance.py](file:///home/eudespatricio/ia_trader/data/db_maintenance.py): adicionados `purge_exchange_candles()` e `prune_microstructure_history(retention_days>=7)` com `dry_run=True` por padrão.
   - [rollback_guard.py](file:///home/eudespatricio/ia_trader/rollback_guard.py): expiração de `COOLDOWN` zera `cooldown_until=0`, emite evento `COOLDOWN_EXPIRED` e log `INFO`.
   - [run_paper_simulation.py](file:///home/eudespatricio/ia_trader/scripts/run_paper_simulation.py): `GOLDEN_POT` `climax_exhaustion` passa a registrar rejeição deduplicada em `counterfactual_ledger`.
4. **Suíte Independente & Revisão Cross-Model:** [test_wave_s8_1.py](file:///home/eudespatricio/ia_trader/tests/test_wave_s8_1.py) (`13 passed`), regressão direcionada (`124 passed`), suíte não-UI completa (`1341 passed, 1 skipped, 6 xfailed`) e revisão imparcial (`s8-reviewer`: `VERDICT: APPROVE`, `0×P0/P1`).

### B. Disciplina OOS (`NO-GO`) & Roadmap S8-2 (`P0/P2` Abertos)
- **Validação Causal OOS ([eval_s8_wave1_oos.py](file:///home/eudespatricio/ia_trader/scripts/eval_s8_wave1_oos.py), [s8_wave1_oos_20261210.json](file:///home/eudespatricio/ia_trader/datasets/reports/s8_wave1_oos_20261210.json)):**
  - **Estudo A (`DIRECTIONAL_1H`, `IS 2022–2024`, `OOS 2025–2026-12-10`):** `D1..D3` elevaram IS (`PF 0.7991 -> 0.8324`), `Pilot_Recent` (`PF 1.0311 -> 1.3264`) e reduziram perda dos shorts OOS (`-164.26R -> -143.58R`), mas BUYs abaixo da SMA200 degradaram longs OOS (`L_PF 0.7591 -> 0.7049..0.7177`) -> `D1/D2/D3` **`NO-GO`** (regras ao vivo mantidas intactas).
  - **Estudo B (`SCALP_15M`, 6 pares `50/50`):** `S1` (`-1.42R`, `PF 1.3819 -> 1.3482`) e `S2` (`PF 1.3415`) **`NO-GO`**; diagnóstico 30d (`n=17.223`) confirmou viés `18.0x SELL` no ensemble 15m (`71 BUY >= 0.45` vs `1.277 SELL >= 0.45`) e `0/176k` barras `>= 0.55` nos modelos ML 1h.
- **Foco da Onda S8-2:** (1) Retreinar ML 1h e 15m corrigindo compressão Platt / dominância `dist_sma_200` (antes de reavaliar `S1`); (2) testar isoladamente guarda de SELL contra-rali sem destravar BUY especulativo abaixo da SMA200; (3) auditar veto `RiskSentinelAgent` Fase 2 (`RESISTANCE_PROXIMITY` em `ETHUSDT 12:30Z`); (4) calibrar `LearningTracker` / avaliar expiração `72h`.
- **[P2/P3 — Notas de Revisão S8-1 (`0×P0/P1`)]:**
  - **P2** `scripts/eval_s8_wave1_oos.py:218-222,350-356`: Estudo B usa split `i < n//2` por símbolo com janelas calendário heterogêneas (`2026-10` vs `2025-10`) e piso fixo `floor_var=0.25` no DSR; alinhar janela comum na Onda S8-2.
  - **P2** `scripts/ml_retrain_worker.py:78-81`: `_handle_sigterm` usa `logger.warning` dentro de signal handler POSIX; mover log para fora do handler em manutenção futura.
  - **P3** `scripts/run_paper_simulation.py:3307-3335` (`stdout=PIPE` assume C extensions sem dumps `>64KB` em fd 1) e `scripts/system_supervisor.py:481-483` (janela teórica de `copytruncate`).

---

## 0-s7. Fechamento Patch S7 (`v1.0.23`, `2026-12-06`) — Resolvidos & Backlog S8

### A. Itens Resolvidos no Patch S7 (`v1.0.23` + `47c1210..896cc06`) **[RESOLVED]**
1. **`S7-AUD-01` / `IMP-01` — Histerese de Regime Rápido `15m` (`agents/regime_classifier.py`) [RESOLVED — `v1.0.23`]:** Exportado `should_hold_fast_regime(...)` + `fast_regime_min_hold_ms=900_000` / `fast_regime_exit_cvd_usd=0.0` em `MarketRegimeClassifier` (`[FAST_15M_HYSTERESIS_HOLD]`, `confidence=0.70`, reset quando base `1h` sai de `SIDEWAYS_RANGE`), reduzindo whipsaws `<=15m` em `-63,6%` (`11 -> 4`) e eliminando oscilação 4-flips-em-7m.
2. **`S7-AUD-05` — Heartbeat `market_regime` com `BTCUSDT DIRECTIONAL` Aberto (`scripts/run_paper_simulation.py`) [RESOLVED — `v1.0.23`]:** Adicionado `_btc_regime_open_pos_bar_id` para executar `_update_btc_regime(..., df_1h=df_feat)` uma vez por barra `1h` antes do `continue` de posição `BTCUSDT DIRECTIONAL` aberta.
3. **`S7-AUD-04` / `IMP-02` — Dedup por Barra `DIRECTIONAL 1h` & `sub_rule='directional_near_sr'` (`scripts/run_paper_simulation.py`) [RESOLVED — `v1.0.23`]:** `_directional_rejected_bars` (poda `>500`) curto-circuita rejeições determinísticas (`committee_disagree`, `veto`, `low_confidence`) antes de `evaluate_multi_strategy`; bloqueios S/R não são cacheados permanentemente (preservando rompimento intra-hora `>=0,15%`), mas deduplicam log/contrafactual via `_directional_sr_logged_bars` com `sub_rule="directional_near_sr"`.
4. **`S7-AUD-03` — `FlowThesisInversionManager` Preset `conservative()` + Shadow Log (`scripts/run_paper_simulation.py`) [RESOLVED — `v1.0.23`]:** Instanciado com `FlowEarlyCutConfig.conservative()`, mantendo `enable_flow_early_cut=False` (`NO-GO` em `eval_t6` e S7) e ativando telemetria shadow não-bloqueante (`enable_flow_early_cut_shadow_log`, log deduplicado `[SHADOW FLOW_EARLY_CUT]` sem `close_position`).
5. **Observabilidade de Sucesso do Árbitro LLM (`consensus_judge.py`) [RESOLVED — `v1.0.23`]:** Log `INFO` adicionado antes de retornar `ConsensusDecision(..., llm_arbitrated=True)` em `judge_async()`.
6. **Calendário Macro Mar/2027 (`scripts/fetch_phase4_aux_history.py`) [RESOLVED — `v1.0.23`]:** Adicionadas `FOMC 2027-03-17` e `CPI 2027-03-10`.
7. **Coletor `binance_series` `HTTP 400` em Altcoins Bitget (`scripts/microstructure_collector.py`) [RESOLVED — `3163d48`]:** Neg-cache para símbolos inexistentes na Binance (`takerlongshortRatio`) eliminando ruído recorrente de HTTP 400.

### B. Pendências Abertas (Backlog S8 — Prioridade P0 → P3)
- **[P0 — S8 Onda 1] Viés Vendedor Estrutural em Mercado Comprador (`datasets/reports/s7_closure_20261206/04_sell_bias_audit.json`):**
  - *Evidência:* `14` `DIRECTIONAL SHORT` consecutivos (`0 LONG` desde `2026-11-29 20:00`, `60/60` `flow_gate DIRECTIONAL=SELL`, `CF S7 DIR 24B vs 266S`) mesmo com BTC `+7–12%` e `BULL_TREND`.
  - *Causa Raiz Tripla:* (1) `ML 1h` neutro mas inoperante (`0B/0S >=0.50` na S7, `90d P(H/B/S)=0.354/0.310/0.335`), empurrando `13/13` entradas `DIRECTIONAL` para fallback heurístico onde `agents/technical_agent.py:473-548` (`close < sma_200` no repique) dispara `SELL` irrestrito na linha `514` (`Tech` S7 `1B/16S`), somado a `agents/orderflow_agent.py:174` (`VWAP` `>=+2.5% -> SELL 0.78-0.80`) e `OnChainAgent` `17/17 SELL` + `MacroAgent` `D-1` reduzindo `agreement_ratio` de `Tech+OF BUY` em `consensus_judge.py:328-364` para `<0.70`; (2) `ML 15m` tem viés vendedor severo (`17.5x`: `82B vs 1.434S` em `30d`; `11B vs 71S` em `BULL_TREND` `30d`; `0B vs 16S` em `BULL_TREND` S7; `7B vs 142S` [`20.3x`] com `close>ema21` S7), guiado por dominância de `dist_sma_200` (`711` splits LGBM) + intercepto Platt classe 2 (`+0.270` vs `+0.045`).
  - *Plano S8 Onda 1:* Validar OOS `2022–2026` + DSR antes de alterar produção: gate no fallback `technical_agent.py:514` + `orderflow_agent.py:174` contra repiques `BULL_TREND`/`close > ema_21 & sma_50`, remoção de penalidade assimétrica em `BULL_TREND`, proteção de `agreement_ratio` para `Tech+OF` primários e retreino `15m` sem viés `dist_sma_200`/Platt.
- **[P1 — Ação Externa do Usuário] Login Único Antigravity CLI (`agy`):** Árbitro LLM do daemon e fluxo Gemini foram migrados da API paga Google AI Studio (`HTTP 402` resolvida por redirecionamento) para o Antigravity CLI oficial (`/home/eudespatricio/.local/bin/agy`, `v1.5.25`, fallback determinístico ativo); falta apenas 1 execução interativa de `agy` no terminal pelo usuário para cachear o login OAuth (DeepSeek também desativado globalmente).
- **[P2 — Pesquisa] `IMP-03` (`WATCH_PREREGISTER` — `OrderFlowAgent` / `poi_confluence`):** Pré-registrar validação OOS completa `2022–2026` + DSR antes de alterar `agents/technical_agent.py` ou `agents/orderflow_agent.py` (confirmar `OrderFlow` em `poi_confluence` / `is_muted=1` e suprimir `flow_source='vwap'` quando `micro_taker_imb_60m` contradiz direção; 52d C3: OOS PF `1.841 -> 2.511`, IS sumR `+11.17R -> +9.06R`).
- **[P2 — Dados] `XRPUSDT` & `AAVEUSDT` Stale (`> 82h` em `funding_rates`, `15m`/`4h`, `S7-AUD-07`):** Majors de treino inativos acumulam defasagem entre retreinos; incluir refresh de funding/15m durante o retreino diário e considerar `SCALP_SYMBOLS` no refresh periódico de `funding_rates` (ativos operacionais hoje protegidos pelo fallback `microstructure.db.derivs`).
- **[P2 — Dados] Candles `1d` Stale (`BTCUSDT` `87h`, `ETHUSDT` `111h`):** Série `1d` em `market_cache.db` sem sync contínuo no daemon (mitigado por resample de `1h`, mas requer rotina periódica caso algum consumidor leia `1d` diretamente).
- **[P2 — Operação/Logs] Rotação Runtime `logs/flask.log` (`45.5 MiB / 50 MiB`) & Vazamento de Teste em `datasets/supervisor.log`:** `scripts/system_supervisor.py` rotaciona `> 50 MiB` apenas em `ServiceManager.start()` (sem rotação em uptime contínuo); adicionalmente, testes unitários em `2026-12-04` gravaram `[paper_daemon_test]`/`[small_svc]` diretamente em `datasets/supervisor.log` — isolar path de log nas fixtures de teste.
- **[P2 — Calendário] Datas Macro Q2 2027 (`scripts/fetch_phase4_aux_history.py`):** Popular datas oficiais FOMC e BLS CPI de Abr–Jun/2027 antes do fim de março/2027.
- **[P2 — Auto-Learner] `recalibrate_agent_weights_hierarchical()` Fora do Loop Live (`hierarchical_wired_in_live: false`):** Implementado na Wave T5 (`learning_tracker.py`), ainda não conectado ao ciclo automático de recalibração em produção (avaliar ativação após janela OOS limpa).
- **[P3 — Higiene (`S7-AUD-08`)]** `SWING_4H CHANNEL_EXIT_10` ainda atualiza `_last_tick_bar_ts[sym]` diretamente; rejeições `SCALP ML15` gravam `sub_rule=""` no `counterfactual_ledger`; `scripts/eval_t6_micro_active_mgmt.py:287,312-315` precisa guarda para `MAX(ts_ms) is None` e desconto proporcional da taxa de entrada nas pernas `TP1`/`TP2`; suíte UI Playwright pré-existente (`tests/ui/test_dashboard_ui.py`, `tests/test_dashboard_performance.py`) segue diferida.
- **[P2/P3 — Notas de Revisão `v1.0.23` (`s7-reviewer` — `VERDICT: APPROVE`, `0×P0/P1`)]**
  - **P2 `_update_btc_regime` `now_ts_ms` (`scripts/run_paper_simulation.py:856-861`):** não repassa `now_ts_ms=int(now_ts)` para `classify_from_df`, quantizando expiração de `min_hold` mid-bar ao fechamento da próxima vela `15m` (mitigado pelo guarda de momentum intacto).
  - **P2 Reset de estado rápido com `df_15m` ausente (`agents/regime_classifier.py:321-330,428-480`):** em `SIDEWAYS_RANGE` com `df_15m=None` ou `< 20` barras, `_fast_regime_active`/`_fast_regime_entered_ts_ms` não é limpo imediatamente em gaps `> 30m` do cache `15m`.
  - **P3 Higiene/Observabilidade `v1.0.23`:** (a) `_btc_regime_open_pos_bar_id` (`scripts/run_paper_simulation.py:2611-2627`) atribuído fora do `try/success` suprimindo re-tentativa na mesma hora após erro transitório; (b) `cf_id` (`counterfactual_ledger.py:155` / `run_paper_simulation.py:2710,2753`) omite `sub_rule`, mantendo a 1ª linha via `INSERT OR IGNORE` se houver bloqueio S/R seguido de rompimento e veto `_flow_gate` na mesma barra; (c) `tests/test_patch_s7_closure_v1_0_23.py:15` possui `import numpy as np` não usado e pode cobrir diretamente `now_ts_ms` kwarg, escala `<1e11` s→ms e `df_15m=None`; (d) cache `1h` (`IMP-02`) ignora mudanças intra-hora de `OrderFlow` por design; (e) DeepSeek desativado globalmente por política do usuário após erros `HTTP 402` (opt-in apenas via `LLM_ENABLE_DEEPSEEK=1`); todo uso de Gemini foi direcionado ao Antigravity.
- **[P3 — Notas de Revisão `v1.0.24` (`APPROVE`, `0×P0/P1/P2`)]** `antigravity_cli_arbiter.py:187-190` mapeia qualquer `rc=3` como `TimeoutError` antes de distinguir `finished_reason="error"`; `build_agy_command` sem `"--"` antes de prompt iniciado por `"-"` e `ia_trader_agy_sandbox` sem check de ownership em multiusuário; margem `0.1s` de startup do PID-file em `tests/test_antigravity_arbiter.py:254-284` sob contenção extrema de CPU; docstring legado em `tests/test_patch_s7_arbiter_and_dedup.py:22-25` e sentinela `0.0` em `_call_gemini`.

---

## 0-s6-4. Solidificação Operacional Onda S6.4 (`v1.0.17`, `2026-11-27`) **[RESOLVED]**

1. **5 Defeitos Silenciosos Corrigidos e Verificados ao Vivo:**
   - **Bloat & Corrupção `market_regime` (`440.388 -> 35.113`):** Sentinela `_UNSET`, throttle `300s` exclusivo `BTCUSDT`, `/api/regime` e `voice_commands` estritamente read-only.
   - **Snapshots `paper_portfolio` / `performance_snapshots` (`151.511 -> 6.536`):** Throttle adaptativo `60s` para pequenas variações de equity + heartbeat `300s` em `run_loop` mesmo com `0` posições (`A12`/`A13`); `VACUUM` pré-backupeado reduziu `market_cache.db` de `415,04 MB` para `285,71 MB` mantendo `MaxDD=19,4755%` e `Δ=$0,0000`.
   - **Árbitro LLM (`Ollama` `47/47` timeouts -> `Gemini Interactions API`):** `client.interactions.create` (`gemini-4-hydrogen`, `store=False`, schema JSON estruturado, `4.5s` timeout) + tag `fallback: True` impedindo veto silencioso em `ConsensusJudge`; aguardando apenas `GEMINI_API_KEY` no `.env`.
   - **Paralelismo & Cooldown por Estratégia (`SWING_4H` vs `DIRECTIONAL`/`SCALP`/`GOLDEN_POT`):** Lock e cooldown isolados por `(symbol, strategy_type)` + proteção `_update_last_tick_bar_ts_on_open()`.
   - **Retreino 24h & Calendário Macro:** Persistência de `last_ml_retrain_check_s` (`EPOCH_KEYS`) e correção FOMC (`2026-12-09`) + Q1 `2027` (`2027-01-13`, `2027-01-27`, `2027-02-11`).
2. **Notas `P2/P3` Não-Bloqueantes (Revisão `reviewer-s64` — `claude-opus-5-5-high`, `VERDICT: APPROVE`, `0×P0/P1`) + UI Diferida:**
   - **P2 Calendário Mar/2027 (`scripts/fetch_phase4_aux_history.py`) [RESOLVED — `v1.0.23`]:** Datas oficiais de março/2027 (`FOMC 2027-03-17`, `CPI 2027-03-10`) adicionadas em `v1.0.23`; manutenção Q2/2027 rastreada na seção `0-s7`.
   - **P2 Heartbeat `market_regime` com `BTCUSDT DIRECTIONAL` Aberto (`scripts/run_paper_simulation.py`) [RESOLVED — `v1.0.23`]:** Resolvido via `_btc_regime_open_pos_bar_id` antes do `continue` de posição aberta em `evaluate_swing_opportunities()`.
   - **P3 `SWING_4H CHANNEL_EXIT_10` Cursor (`scripts/run_paper_simulation.py`):** Chamada residual em `CHANNEL_EXIT_10` ainda atualiza `_last_tick_bar_ts[sym]` diretamente (apenas impacto em falha de rede no mesmo ciclo; mitigado pelo monitor real-time).
   - **P3 Unidade Temporal em `_record_portfolio_snapshot` & Escopo de Lock (`smart_trade.py`):** Heartbeat `run_loop` usa wall-clock ms enquanto `update_market_tick` usa timestamp de abertura da vela; avaliar separação ou relógio explícito e retirar `pt.record_snapshot()` de dentro de `self._lock`, além de filtrar `last_ml_retrain_check_s` em `get_simulation_settings()` se desejado.
   - **P1/P2 Suíte UI Pré-Existente Diferida (`tests/ui/test_dashboard_ui.py`, `tests/test_dashboard_performance.py`):** Arquivos da otimização de dashboard/TradingView pré-existente mantidos não-commitados e isolados do commit S6.4 (`24 failed, 38 passed` em `test_dashboard_ui.py` devido a seletores Plotly obsoletos pós-migração TradingView `#tvChartMount canvas`, e `test_dashboard_performance.py` usa `sync_playwright()` que polui o event loop asyncio no Python 3.14 se executado no mesmo processo `pytest` com testes async). Migrar assertions UI e isolar Playwright em processo separado antes de commitar o patch de UI.

---

## 0-s6-consensus-bias. Correção Estrutural de Viés Somente-Venda no Comitê (`v1.0.16`, `2026-11-27`) **[RESOLVED]**

1. **Causa Raiz do Travamento em `SHORT` (13/13 `DIRECTIONAL`, 0 `BUY` no Piloto desde `2026-11-20`):**
   - `RiskSentinelAgent` (`w=1.5` fixo em `learning_tracker.py`) emitia `HOLD` sem veto quando liberado, mas somava `+1.5` no denominador (`total_weight = 4.50`), enquanto `MacroAgent` (`w=0.6–0.7`) e `OnChainAgent` (`w=0.5`) travados em `SELL` pelos dados diários `D-1` (`DXY > SMA20`, `S&P500 5d = -1.92%`, `Stablecoins 30d = -5.75%`, `DeFi TVL 7d = -4.97%`) limitavam qualquer `BUY` ao teto matemático `+0.186` em `BULL_TREND` (`+0.266` em `SIDEWAYS_RANGE`), abaixo do limiar `+0.30`.
   - Simultaneamente, `OrderFlowAgent=SELL` + `Macro=SELL` + `OnChain=SELL` atingiam `-0.325 <= -0.30` e disparavam `SHORT` mesmo com `TechnicalAgent=HOLD` (caso real `SOLUSDT f0c103c6` às `02:00 UTC` de `2026-11-27`, stopado em 7 min com `-$93.89`). O ensemble ML (`lgbm_model_v1` + `rf_model_v1`) não tinha viés direcional (`mean[H,B,S]` ~0.35/0.30/0.33).
2. **Correção Aplicada ([consensus_judge.py](file:///home/eudespatricio/ia_trader/consensus_judge.py)):**
   - Exclusão de `HOLD` não-veto de `veto_only_agents={"RiskSentinelAgent"}` do denominador (preservando `is_veto=True` absoluto e `w=1.5` em `learning_tracker.py`).
   - Teto proporcional `max_contextual_weight_ratio=0.35` sobre os agentes contextuais ativos (`Macro/OnChain/Sentiment`) em relação ao peso primário ativo (`Technical + OrderFlow`), validado como finito `>= 0.0` (ou `None`), com poda de entradas escaladas a `0.0` antes de checar quórum/dissidentes e simetria exata `BUY`/`SELL`.
   - Guardas simétricas em `_resolve_directional_side()`: `require_technical_confirmation=True` (exige voto do `TechnicalAgent` na direção quando presente) e `block_primary_opposition=True` (bloqueia conflito `TechnicalAgent` vs `OrderFlowAgent` em direções opostas `BUY`/`SELL`).
   - Bloqueio em `judge_async()` de inversões `BUY <-> SELL` pelo árbitro LLM (além de `HOLD -> BUY/SELL`), preservando calibração em `agent_signals`.
3. **Validação & Benchmark:**
   - Benchmark 365 dias (`BTC/ETH/SOL`, 26.280 barras `1h`, ladder do piloto): `WR 39.4% -> 40.4%`, `PF 0.90 -> 0.93` (`LONG 0.81 -> 0.82`, `SHORT 0.99 -> 1.03`), `sumR -108.9R -> -99.7R`; replay no banco ao vivo bloqueia `SOLUSDT f0c103c6 -> HOLD (-0.244)` e destrava `BUY` forte contra-macro (`BULL_TREND conf=0.737`, `SIDEWAYS_RANGE conf=0.735`).
   - Suíte independente ([test_consensus_bias_fix.py](file:///home/eudespatricio/ia_trader/tests/test_consensus_bias_fix.py), `38 passed`), suíte completa (`951 passed, 1 skipped, 6 xfailed`), e revisão cruzada imparcial (`APPROVE`, `0×P0/P1`).

---

## 0-s6-3-hotfix. Hotfix P0 Pós-Restart (`v1.0.15`, `2026-11-25`) **[RESOLVED]**

1. **P0 Stop Fantasma em Catch-up Pós-Restart (`9995d8a3 SOLUSDT`, `06:43 BRT`) [RESOLVED]:**
   - **Causa:** `drop_open_candles()` descartava a vela em formação e `_load_candles_from_db(..., limit=10)` completava a janela com vela antiga do cache SQLite (`01:25 UTC`, 8h antes), avaliada antes do `TP1_PARTIAL` (`07:36:50 UTC`) contra `BREAKEVEN` pós-TP1; adicionalmente `rt_task` iniciava antes do catch-up de `cycle == 1`.
   - **Correção:** [`data/data_loader.py`](file:///home/eudespatricio/ia_trader/data/data_loader.py) busca `limit + 1` dentro do teto de 1 requisição (`< 1000` Binance / `< 500` Bitget); [`smart_trade.py`](file:///home/eudespatricio/ia_trader/smart_trade.py) rastreia monotonicidade causal via `last_event_ts_ms` exclusivamente para `PARTIAL_TRADE_ACTIONS` (`TP1/TP2`, preservando replay de barras em `t0 + k*8h` pós-`FUNDING`); [`scripts/run_paper_simulation.py`](file:///home/eudespatricio/ia_trader/scripts/run_paper_simulation.py) corta gaps desconexos (`> 12 * tf_ms`), normaliza `entry_timestamp` em ms e inicia `rt_task` somente após concluir `update_active_positions()` no ciclo 1.
2. **Dashboard `close_map` & Race `-wal` TOCTOU (`flask_interface.py`) [RESOLVED]:**
   - `_query_paper_positions()` passa a ignorar `TP1_PARTIAL`, `TP2_PARTIAL` e `FUNDING` em `close_map` (evitando exibir `TP1` como saída quando o evento de fechamento teve timestamp anterior) com ordenação `ORDER BY timestamp ASC, rowid ASC`; `get_sqlite_metrics()` trata `FileNotFoundError` em `os.path.getsize(wal_path)`.
   - **Validação & Notas P2/P3 (`hotfix-reviewer` — `APPROVE`, `0×P0/P1`, `910 passed`):** Notas residuais P2/P3 não bloqueantes: filtro `on_tf_grid` via `abs(now_ts - ts[-1]) <= 3*tf_ms`, janela `<=` vs `<` entre barra e tick residual em `update_realtime_price`, e ordenação SQL de `paper_trades` assumindo unidades uniformes.

---

## 0-s6-3. Auditoria Zero Scalps/GP & Ablações OOS (`2026-11-25`) — Pré-Onda S6.3

1. **Ablações OOS `SCALP 15m` & `GOLDEN_POT 5m` (`TRIAL_0176..0191`) [TODOS `NO-GO`]:**
   - `SCALP` (`S0..S7`, `119,1d` OOS, [eval_scalp_s6_oos.py](file:///home/eudespatricio/ia_trader/scripts/eval_scalp_s6_oos.py)): nenhuma variante passou (`S1_NO_ML15` `PF 1,47` / `IS PF 0,74`, `S0` `n=11`, `S6_MOM20` `PF 0,57`); trava de mesmo par com `DIRECTIONAL` (`4,30 t/d`) corta `~53%–73%` dos scalps.
   - `GOLDEN_POT` (`G0..G7`, `220` altcoins após exclusão de `54` TradFi, `20,1d` OOS sendo `19,2d` Bear, [eval_golden_pot_s6_oos.py](file:///home/eudespatricio/ia_trader/scripts/eval_golden_pot_s6_oos.py)): nenhuma passou (`G0` `PF 1,01`, `G1` `PF 1,01`, `G7` `PF 1,09`, `Bear PF 0,88–0,97`).
   - **Notas P2 da Revisão (`leakage-auditor`, `26 passed`):** nos scripts de pesquisa, alinhar pequenas diferenças entre as duas sims `DIRECTIONAL` (janela contexto `60` vs `400`, offset de `1` barra no cooldown, saída BE na mesma barra, fill de gap no open), adicionar piso `SCALP_MIN_ATR_PCT` em `S6_MOM20` se retestado, e registrar que `5m` no DB tem viés de chunks pós-seleção (~400 barras).
2. **`P1/P2` Lacuna do Fallback REST & Cobertura L2 no `GOLDEN_POT` (`80,5% UNAVAILABLE`) [RESOLVED — Onda S6.3 Frente B]:**
   - Em [agents/tape_reading_agent.py](file:///home/eudespatricio/ia_trader/agents/tape_reading_agent.py), `_evaluate_live_binance_fallback()` (`LIVE_FALLBACK_TIMEOUT_S=2.5s`, cache OK `10s`, cooldown erro `15s`) agora é acionado com `con` SQLite RO fechado antes da rede para `book_stale`, `tick_stale`, `tick_insufficient` (`n_min`/`n_trades`/`sat_ratio > 0.50`) e `tick_zero_volume` apenas quando `is_live_call=True` (zero rede em backtest determinístico).
   - Em [scripts/microstructure_collector.py](file:///home/eudespatricio/ia_trader/scripts/microstructure_collector.py), `get_active_golden_pot_symbols(top_n=6)` (`DEFAULT_GP_TOP_N = 6`, `MAX_ACTIVE_SYMBOLS = 16`, deduplicação, filtro `NON_CRYPTO_BASE_EXCLUSIONS` com `log.error` explícito em falha de import) alinhado a `GP_MAX_CANDIDATES = 6`. Suíte independente: `96 passed` (`tests/test_tape_reading_gate.py` + `tests/test_patch_s6_onda3_tape_fallback.py`).
3. **`T11` Expansão de Majors (`3 → 8` Pares) [BACKFILL CONCLUÍDO / PROMOÇÃO `NO-GO` HOLD — Onda S6.3 Frente A]:**
   - Ingestão idempotente via [scripts/backfill_candidate_majors.py](file:///home/eudespatricio/ia_trader/scripts/backfill_candidate_majors.py) concluída com backup online prévio + `--dedup` (`52.828` velas `1h`, `40.338` velas `15m`, `6.604` `funding_rates` para `XRPUSDT`, `NEARUSDT`, `DOGEUSDT`, `LINKUSDT`, `AAVEUSDT`; `30` duplicatas Bitget `NEARUSDT:15m` removidas; `audit_and_dedup_candles.py --check` limpo; `pilot_start_utc` e posições abertas preservados).
   - Validação OOS zero-leakage ([scripts/majors_s6_sim.py](file:///home/eudespatricio/ia_trader/scripts/majors_s6_sim.py), [scripts/eval_majors_expansion_s6_oos.py](file:///home/eudespatricio/ia_trader/scripts/eval_majors_expansion_s6_oos.py), [s6_majors_expansion_oos.json](file:///home/eudespatricio/ia_trader/datasets/reports/s6_majors_expansion_oos.json), `TRIAL_0196..0202`, paridade `0.00e+00`, `79 passed` em `test_patch_s6_onda3_majors.py` + `test_patch_s6_onda3_pnl_core.py`):
     - `DIRECTIONAL 1h` (`M1 PF 0.855, MaxDD 94.93%, DSR 0.0000`) e `SWING_4H 4h` (`M1 MaxDD 21.75%, DSR 0.6497`, paridade 12m `PF 1.078`) fecharam **`NO-GO`**.
     - `SCALP 15m` standalone fechou **`NO-GO`** (`n=33, PF 1.891, DSR 0.9174 < 0.95`; `XRP PF 0.582`, `AAVE PF 0.760`). Embora `scalp_15m_dirlock` (`TRIAL_0199`) tenha marcado `GO` (`n=18, PF 6.159, DSR 0.9619`), é contrafactual porque `DIRECTIONAL 1h` permanece em `BTC/ETH/SOL`; `M3 (NEAR/DOGE/LINK)` é estritamente exploratório (`n=20`); `ML pooled8` degradou `M0` em `SCALP`. Produção mantida intacta em `BTC/ETH/SOL`.
4. **Notas `P2/P3` da Revisão Cross-Model Onda S6.3 (`Claude Opus 5.5` — `APPROVE`, `0×P0/P1`):**
   - **P2 `var_trials` correlacionada:** `var_trials` derivada apenas da grade interna de caps (`corr_cap × risk`) com `n_trials = prior + 42` infla DSR quando a variância da grade é estreita (`SCALP dirlock 0.9619`); aplicar piso pela variância de Sharpe do `trial_log.csv` em estudos futuros.
   - **P2 Auditoria `DIRECTIONAL 1h` M0:** `M0_BASE_3` marcou `PF 0.798 (-406.34R)` no sim sem `_flow_gate` nem calibração de regime; investigar separadamente em Onda futura se o comportamento reflete apenas ausência dos gates live.
   - **P2 Métricas/Higiene:** (a) DD de `DIR`/`SCALP` é medido apenas no fechamento de trades (vs MTM diário em `SWING_4H`); (b) fallback REST `aggTrades limit=500` cobre poucos segundos em majors de alto volume vs janela de 5m; (c) `create_online_backup` em DB vivo pode reiniciar páginas e deixar arquivo parcial em erro; (d) `G8_ATR_EXP_CAP_3X` estourou orçamento de `30s` na R1 (`28.05s`, após registrar `n=55, sumR=-2.0126` idêntico a `G0` na Run 1); (e) `TRIAL_0199` marcado como `CANDIDATE` no `trial_log.csv` porém mantido em hold `NO-GO` por dependência contrafactual do `dirlock`.

---

## 0-s6-2. Auditoria Pós-S5 (`2026-11-24 13:43 BRT`) — Patch S6 Onda 2 (`v1.0.13`)

1. **`S6-3` Deadlock Auto-Travante de Calibração em `BEAR_TREND` (`learning_tracker.py`) [RESOLVED]:**
   - `agent_regime_weights`/`agent_regime_calibration` retenham `n=16` trades pré-S5 de `BEAR_TREND` (`19/11`, `acc=31.25%`), fazendo `ConsensusJudge` travar `TechnicalAgent` e `OrderFlowAgent` em `0.55` e limitar consenso unânime em `0.65–0.698 < 0.70` (`32` `reject:low_confidence` em `DAY_TRADE` nas 25h e deadlock de `1.673,9d` no OOS `V0_PROD`).
   - Implementados isolamento estrito por `pilot_start_utc` (`max(s3_epoch_ms, pilot_ms)` sem fallback pré-piloto) e TTL `72h` anti-deadlock com quebra de cluster por silêncio (`CALIBRATION_STALE_TTL_MS`), vencedor empírico no OOS 5 anos (`V1_TTL_72H` `BEAR OOS PF 0.77` vs `V2_TTL72_UNAN3 PF 0.69` / `V3_NO_DAMPEN_TREND PF 0.75`), mantendo `consensus_judge.py` e `S5-1` (`sweep_trigger` mutado) intactos.
2. **`S6-4` Trava de Baseline Legado no `ModelEvolutionManager` (`models/*.joblib`) [RESOLVED]:**
   - Champions de `08/11` (`rf`) e `17/11` (`lgbm`) sem chaves `log_loss`/`roc_auc_ovr` em `metrics` forçavam `evaluate_challenger_joint()` ao fallback `emitted_signals_accuracy` e barravam Challengers multi-symbol `Platt`.
   - Validada superioridade OOS zero-leakage em `2025–2026` (`LGBM LL 1.0760->1.0733, AUC 0.5847->0.5870`) e pós-`18/11` (`LGBM LL 1.0837->1.0752`, `RF LL 1.0790->1.0720`), executada troca única com `force_promote=True` (`lgbm LL=1.0746/AUC=0.5871`, `rf LL=1.0751/AUC=0.5869`) com arquivamento prévio.
3. **Notas P2 Não-Bloqueantes (Revisão `review-s6-2` & Telemetria Live):**
   - **P2 Timeout `1.0s` Árbitro LLM:** `10` timeouts de `1.0s` observados em 36,5h com `Ollama` ativo, caindo limpo no fallback determinístico (monitorar latência de cold-start local).
   - **P2 Higiene/Alinhamento em `LearningTracker`:** Unificar `S3_EPOCH_MS = 1793577600000` entre `_is_regime_calibration_stale_or_empty` e `recalibrate_agent_weights`, documentar âncora sintética pré-S3 (`pilot_ms is None` e `MAX(ts) < S3_EPOCH_MS`), e avaliar janela `LIMIT 30` por regime vs global caso um regime domine o histórico recente.
   - **P2 Higiene de Teste (`tests/test_patch_s6_onda2.py`):** Migrar `sqlite3.connect` em helpers de teste para `closing(...)`, adicionar `gc.collect()` antes da medição `/proc/self/fd` e cobrir fronteira exata `== TTL`.

---

## 0-s6. Auditoria Pós-Pump (`2026-11-23 11:55 BRT`) — Patch S6 Onda 1 (`v1.0.12`)

1. **`S6-2` Filtro Dinâmico TradFi no `GOLDEN_POT` (`agents/golden_pot_agent.py`, `scripts/run_paper_simulation.py`) [RESOLVED]:**
   - `GP_EXCLUDED_BASE_ASSETS` (`42` estáticos) deixava vazar `28+` perps TradFi (`MUUSDT`, `MUUUSDT`, `ZHONGJIUSDT`, `ZHIPUUSDT`, `NATGASUSDT`, `DRAMUSDT`, `NBISUSDT`, `EWYUSDT`, etc.) dos `253` listados em `/fapi/v1/exchangeInfo`.
   - Criada fonte única `NON_CRYPTO_BASE_EXCLUSIONS` (`85` bases) + cache dinâmico via `/fapi/v1/exchangeInfo` (TTL `6h`, backoff `5m` em erro) filtrando Binance e fallback Bitget sem bloquear tokens cripto/RWA `COIN` (`PAXG`, `XAUT`, `MANTRA`, `CFG`).
2. **`S6-1` Conflito de Camadas `SCALP 15m` / `RSI > 75` (`15m` / `1h`) [NO-GO EMPÍRICO]:**
   - `SCALP 15m` (`N=261` Full Squeeze / `98k` barras OOS): Produção (`6-ag conf>=0.70, RSI<=75`) foi superior em IS e OOS (`OOS PF 1.56, +10.30R`) vs remover `Macro+OnChain` (`PF 1.26, +4.52R`), remover `RSI>75` (`PF 1.06, +1.32R`) ou usar `RiskOnly` (`PF 1.21, +6.43R`). Entradas em `RSI > 75 / < 25` no `15m` tiveram `PF 0.59 (-2.86R)` no Full Squeeze OOS e `PF 0.31 (-3.24R)` pós-`ML15m`.
   - `DAY_TRADE 1h`: Trades isolados em `RSI > 75 / < 25` perderam `-238.0R` (IS) e **`-395.6R` (`PF 0.730`, `n=2.143`)** em OOS `2025–2026`. Filtros originais preservados intactos.

---

## 0. Entregas Patch Final S5 (`v1.0.11`, 2026-11-23)

1. **`S5-1` Living Sub-Rule Learner (`agents/technical_agent.py`, `learning_tracker.py`, `signal_generator.py`, `core.py`):**
   - `enable_sweep_trigger=False` por padrão (`Gatilho Estrutural` isolado: `-333.3R` OOS, `PF 0.66`); deprecado `structure_context` (`0.7/0.85x` SL); calibração `Beta(4,4)` com janela `W=20` e auto-silenciamento em `structural_sub_rule_calibration` (`n>=5, post_wr<0.44, pnl<0`; replay real: `+$821.24 -> +$1,317.32`).
   - Preservação de precedência explícita de `context["sub_rule_multipliers"]` em `core.py` para replay causal.
2. **`S5-2` + `S5-3` ML `1h` Multi-Symbol & Calibração (`model_trainer.py`, `learning_tracker.py`, `agents/technical_agent.py`):**
   - Treino `BTC+ETH+SOL` com Triple-Barrier isolado por ativo e embargo por timestamp; `NaN` nativo preservado apenas para `dist_resistance_pct`/`dist_support_pct` no LightGBM; adição de `ExtraTrees`, regularização rasa LGBM (`max_depth=4, num_leaves=15`), pós-calibração `Platt`/`Isotonic` (`ECE` reduzido ~15×–17× OOS), guarda de classes na calibração e gate conjunto `log_loss` + `roc_auc_ovr`.
3. **`S5-4` Reforma `SentimentAgent` + Bug P0 Funding Live (`agents/sentiment_agent.py`, `data/live_context_enricher.py`):**
   - Novo padrão `mode="trend_momentum"` (`F&G >= 55 & fng_7d_chg >= +5 -> BUY`; `<= 45 & <= -5 -> SELL`), superando `S0` em `+241.3R` OOS standalone e melhorando comitê `1h` OOS (`+34.4R`).
   - Corrigido bug P0 em que `funding_rates` (`> 12h` stale) bloqueava fallback para `microstructure.db.derivs` (`funding_rate == 0.0` em 50/50 decisões ao vivo).
4. **`S5-5` `SWING_4H` Shadow Meta-Sizer (`data/swing_4h_meta_sizer.py`, `scripts/run_paper_simulation.py`):**
   - `Swing4HMetaSizer` causal (`LogReg-L2 C=0.1` em 10 features D-1 + `EWMA_VolTarget`, `OOS Sharpe 1.07 -> 1.24`, `Calmar 2.13`) operando em **`mode="shadow"` por padrão** (`applied_mult = 1.0`), gravando `swing_4h_meta_telemetry` sem alterar `data/swing_4h_strategy.py`.
5. **Notas P2/P3 da Revisão Cruzada & Itens Diferidos para S6 / Wave P4b:**
   - **Overlay `atr_risk_parity_mult` e `rs_14d_mult`:** Calculados e logados em `swing_4h_meta_telemetry` apenas como diagnóstico independente; não são multiplicados junto a `vol_target_mult` em `combined_shadow_mult` para evitar dupla contagem de volatilidade (`VT + S5-5` foi a combinação validada em OOS).
   - **`open_air` sem resistência mapeada:** `dist_res_val is None` continua mapeando `open_air` ("céu aberto") conforme baseline `EXP 6C`; separar `"unknown_sr"` só faz sentido caso o extrator passe a falhar sem sinalizar.
   - **Diferidos propositalmente:** **`T2` Carry Treasury** (em `STANDBY` — yield OOS 2025–26 em `+0.12%/ano`), **`T11` Expansão Top 15–20 Perps** (S6), **`DAY_TRADE 1h` geometria `G2/G3`** (`OOS PF 0.90/0.95 < 1.0`, manter E7 congelado), **`T6a 4h` Lead-Lag** (amostra OOS `n=38` insuficiente), **`Wave P4b` liquidations/`tick_agg`** (~30–60d coleta limpa) e Meta-Labeling sobre gatilhos já filtrados.

---

## 0-prev. Entregas Wave P3 (`v1.0.10`, 2026-11-21)

1. **`SWING_4H` Paralelo (`data/swing_4h_strategy.py`, `smart_trade.py`, `scripts/run_paper_simulation.py`, `rollback_guard.py`, `flask_interface.py`, `scripts/pilot_report.py`):**
   - Motor trend-following 4h independente do comitê (`Donchian40/ExitCh10`, `|dist_sma_200| <= 20%`, `SL 2.5xATR`, trailing puro `3.5xATR`, timeout `120` barras, `max_leverage=2.0`).
   - Referência offline (`scripts/eval_swing_4h_reference.py`, `docs/pilot_backtest_reference.json`, `TRIAL_0174..0175`, custos estresse + funding 8h real):
     - **IS (`< 2025-11-20`):** `524` trades, `PF 1.396`, `exp +0.6781%`, `Sharpe 0.9736`, `MaxDD 15.58%`, `+$12,709.02`.
     - **OOS (`>= 2025-11-20`):** `99` trades, `PF 1.178`, `exp +0.1844%`, `Sharpe 0.4688`, `MaxDD 11.76%`, `+$757.03` (âncora em `pilot_backtest_reference.json`).
     - **FULL (`2020-2026`):** `624` trades, `PF 1.363`, `exp +0.6263%`, `Sharpe 0.8993`, `MaxDD 15.58%`, `+$14,907.65`.
   - Pré-registro formal adicionado em `docs/HIPOTESES_PRE_REGISTRADAS.md` (`Experimento E_SWING_4H`).
2. **Option B — Higiene & Rotação de Logs (`scripts/run_paper_simulation.py`, `scripts/system_supervisor.py`):**
   - `stale candle` em `GP` e `SCALP` rebaixado de `INFO` para `DEBUG`; rotação simples (`> 50 MiB -> .1`) adicionada em `ServiceManager.start()`.
3. **Pendência pós-Wave P3 (Meta-Labeling ML):**
   - Pesquisa de **Meta-Labeling binário (`P[win | sinal]`)** sobre gatilhos já filtrados (`SCALP Squeeze Keltner` / Comitê) segue aberta como próxima frente de pesquisa ML.

---

## 1. Itens P2 do Patch S5 — Resolvidos na Wave P2

1. **`scripts/binance_ws_collector.py` [RESOLVED]:**
   - Migrado endpoint default de `wss://fstream.binance.com/stream` (que conectava silenciosamente e dava `TimeoutError` na leitura) para `wss://fstream.binance.com/market/stream` e logger dedicado `collector.ws`.
   - `on_trade` desacoplado de `ws.recv()` via fila `asyncio.Queue(maxsize=10000)` + `_dispatch_worker` (cancelamento e drenagem determinística em `finally`), mantendo compatibilidade síncrona quando `handle_message()` é chamado diretamente sem fila.
   - Verificado ao vivo pós-restart (`15:56 UTC`): `BTCUSDT` saltou de `500–700` trades truncados (`sat=1`, 95% de saturação 24h) para **`4.345` trades com `sat=0`**, `ETHUSDT` `3.844` trades (`sat=0`), `SOLUSDT` `331` trades (`sat=0`), e `liquidations` saiu de `0` para coleta ativa (`7` eventos nos primeiros minutos).
2. **`data/live_context_enricher.py` [RESOLVED]:**
   - `_parse_yf(res, utc_today=...)` agora filtra barras intradiárias parciais (`date_str >= utc_today`).
   - `_fetch_all` diferencia `"no such table"` (`debug`) de erros SQL inesperados (`warning` + incremento de `_enrich_error_count`, exposto em `ctx["enrich_errors"]`).
   - Fallback de `binance_series` (`kind='taker'`) infere o período real entre linhas (`[60_000, 900_000]` ms) em vez de fixar 5 minutos.
3. **`agents/tape_reading_agent.py` [RESOLVED]:**
   - `refresh_covered_symbols_from_db()` registra erros inesperados em `warning` (mantendo `"no such table"` em `debug`).
   - `_fetch_binance_series_taker` infere cadência real (`LIMIT 4`, filtro `row_ts + period_ms <= now_ms`) preservando compatibilidade com registro único.
4. **`scripts/backtest_scalp_15m_calibration.py` [RESOLVED]:**
   - Adicionado `maker_fill_mode="optimistic" | "realistic"` (toque real na barra seguinte `low[i+1] <= close[i]` para `BUY` / `high[i+1] >= close[i]` para `SELL`) e rótulo explícito `[INFORMATIONAL ONLY — NOT FOR PROMOTION DECISION]` no bloco pós-`created_at`.
   - Pós-desduplicação, ambos os modos empataram em `PF = 1.22` (`n=33 < 1.25`) no winner e `PF = 1.32` (`n=12`) na base `35/1.0/0.45`, mantendo os thresholds de produção em `35.0 / 1.0 / 0.45`.

---

## 2. Resultado Honesto do Benchmark Wave P2-B (Antes `v1` × Depois `v2`)

- **Desduplicação Binance + Bitget (`scripts/audit_and_dedup_candles.py`):** removidos **4.512** candles redundantes da Bitget (`192` sobreposições exatas `ETHUSDT:4h` + `4.320` offsets UTC+8 em `1d` BTC/ETH/SOL), `0` duplicatas restantes e `PRAGMA integrity_check = ok`, preservando as 21 costuras não sobrepostas (tratadas via guard por segmento em `data/ml_features_v2.py`).
- **Comparação `v1` vs `v2` sem vazamento (`datasets/reports/p2_ml_v2_benchmark.json`, `TRIAL_0166..TRIAL_0173`):**
  - `1h` Holdout (`2025-11-20..2026-11-20`): `BEFORE_V1_1H` (`ZImp=11/10`, `N=15`, `PF=0.557`, `E[R]=-0.300`) -> `AFTER_V2_1H_H5` (`ZImp=0/0`, `N=9`, `PF=2.435`, `E[R]=+0.354`) / `AFTER_V2_1H_H18` (`ZImp=0/0`, `N=38`, `PF=1.002`, `E[R]=+0.002`), mas `PBO=0.266` e `DSR=0.000` (`N=173`) -> **`FAIL_REFUTED`**.
  - `15m` Holdout (`2026-07-07..2026-11-20`): `BEFORE_V1_15M` (`ZImp=10/10`, `N=714`, `PF=0.302`, `E[R]=-0.621`) -> `AFTER_V2_15M_H30` (`ZImp=1/0`, `N=1776`, `PF=0.528`, `E[R]=-0.424`), `PBO=0.563` -> **`FAIL_REFUTED`**.
  - Ablação informativa 66 dias (`binance_series`): `dPF=-0.0683`, `dE[R]=-0.0928` -> microestrutura curta não justifica inclusão em treino curto.
- **Decisão:** Modelos `v1` `.joblib` preservados em produção (nenhuma promoção cega). Pipeline v2, hot-reload por `mtime_ns/size` e trava `SKIPPED_V2_GUARD` ficaram operacionais e testados para futuras evoluções.

---

## 3. Gaps P2 Residuais & Roadmap Wave P3 (Meta-Labeling)

1. **`_DefaultMLEnsemble` (`agents/technical_agent.py`) & Promoção `.joblib` (`model_trainer.py`, `scripts/eval_and_train_ml_v2.py`) [RESOLVED]:**
   - Escrita atômica via `_atomic_joblib_dump` (`tempfile.mkstemp` + `os.replace`) aplicada em `ModelTrainer.train_full_model()` e `promote_suite_models()`.
   - Sanitização em `eval_and_train_ml_v2.py` unificada em `_sanitize_feature_frame()` usando explicitamente `_NEUTRAL_DEFAULTS` (ex.: `macro_vix_level = 18.0` em vez de `0.0`); manter conjuntos `lgbm+rf` homogêneos na promoção.
2. **Wave P3 — Pivotar ML para Meta-Labeling Condicionado (López de Prado):**
   - Classificador direcional autônomo barra-a-barra em `1h`/`15m` mostrou ser insuficiente após custos (`E[R] <= 0.002` / `DSR=0.0`). A próxima pesquisa ML deve treinar **Meta-Labeling binário (`P[win | sinal]`)** exclusivamente sobre eventos já filtrados por `SCALP Squeeze Keltner` ou pelo Comitê Multi-Agente, em vez de prever todas as barras do mercado.

---

## 4. Gaps P2/P3 Não-Bloqueantes (Waves T5, T6 & Shadow Pós-S7)

1. **`scripts/run_paper_simulation.py` (`check_flow_early_cuts`) [RESOLVED — `v1.0.22`]:** Corrigido para capturar snapshot escalar imutável de todos os campos de `PaperPosition` dentro de `with self.engine._lock:` antes de executar avaliação em worker thread (`tests/test_s7_shadow_fixes.py`).
2. **`scripts/run_paper_simulation.py` (`GOLDEN_POT` dedup `_gp_terminal_bars` + `counterfactual_ledger` `regime`/`sub_rule`) [RESOLVED — `v1.0.22`]:** Rejeições terminais de barra `5m` (`no_trigger`, `gp_timing_guard`, `climax_exhaustion`, `gp_btc_macro`, `stale_candle` em `bar_id >= expected_closed_bar_id`) agora marcam `_gp_terminal_bars` evitando re-fetches/logs repetidos 8x; `_resolve_current_regime()` corrigiu `regime="UNKNOWN"` lendo `_last_classification.regime`/`_last_persisted_regime` reais de `MarketRegimeClassifier` e populando `sub_rule`.
3. **`scripts/eval_t6_micro_active_mgmt.py:287,312-315` [P3 Open]:** Proteger `MAX(ts_ms) FROM book_features` caso `None` em DB vazio e descontar fração de taxa de entrada nas pernas `TP1`/`TP2` de Part B2.
4. **`scripts/microstructure_collector.py` (`binance_series` HTTP 400 em altcoins Bitget) [RESOLVED — `3163d48`]:** Neg-cache de símbolos inexistentes na Binance implementado em `3163d48`.
5. **Calibração & Shadow 24h (`T4` / `T6`) [UPDATED — `v1.0.23`]:** Modelos Challenger `TwoStage_v3` e retreino staged `2026-12-06` (`lgbm/rf` `1h` e `15m`) permanecem retidos (`NO-GO / RETAIN_PRODUCTION`); `enable_flow_early_cut` permanece `False` com `FlowThesisInversionManager` reconfigurado para `FlowEarlyCutConfig.conservative()` e shadow log não-bloqueante ativo (`v1.0.23`).
