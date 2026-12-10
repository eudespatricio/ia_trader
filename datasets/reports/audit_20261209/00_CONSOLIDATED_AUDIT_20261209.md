# IA Trader — Avaliação Geral do Sistema & Shadow 5m (`2026-12-09`)

- **Escopo**: Auditoria 100% *read-only* sobre produção (`PID 683, 684, 686, 1449` intocados; `HEAD c1a5231`) + observador shadow 5m ativo até `22:02 BRT`.
- **Artefatos base**:
  - [01_perf_and_drought_audit.json](file:///home/eudespatricio/ia_trader/datasets/reports/audit_20261209/01_perf_and_drought_audit.json)
  - [02_db_sync_timing_audit.json](file:///home/eudespatricio/ia_trader/datasets/reports/audit_20261209/02_db_sync_timing_audit.json)
  - [03_strategies_and_agents_audit.json](file:///home/eudespatricio/ia_trader/datasets/reports/audit_20261209/03_strategies_and_agents_audit.json)
  - [shadow_observer_5m.py](file:///home/eudespatricio/ia_trader/scripts/shadow_observer_5m.py) | [test_shadow_observer_5m.py](file:///home/eudespatricio/ia_trader/tests/test_shadow_observer_5m.py)
  - [shadow_hourly_latest.md](file:///home/eudespatricio/ia_trader/datasets/reports/audit_20261209/shadow_hourly_latest.md)

---

## 1. Resumo Executivo: Por que não houve trades (07/12 apenas 1; 08–09/12 zero)

1. **Seca NÃO foi breaker travado**: O `CONSECUTIVE_LOSS_COOLDOWN` (`event_id=93`, 6 perdas consecutivas encerradas em `e928251f` `-$115.53`) durou apenas `02:01:25 -> 04:01:25 BRT` de `08/12` e voltou a `CLEAR` (`allow=1`).
2. **Viés 100% Vendedor em Rali de `+15,86%` (`0` BUY vs `188` SELL em CF `06–09/12`)**:
   - Os modelos ML `1h` (`lgbm_model_v1`/`rf_model_v1`) atingiram no máximo `proba_buy=0.4475` e `proba_sell=0.4507` (`< 0.55`), caindo 100% no fallback heurístico de `TechnicalAgent` ancorado em `close >= sma_200 (1h)` — falso em `184/188` linhas; nas `4` barras `09/12` acima da SMA200, `RSI > 75` disparou `HOLD`.
   - `MacroAgent` (`142/142 SELL`), `OnChainAgent` (`142/142 SELL`) e `SentimentAgent` (`108/142 SELL`, `100%` em `08–09/12` com `F&G=5..7`) travaram o comitê em `SELL`. Todos os `15` votos `BUY` de `OrderFlowAgent` em `07–09/12` foram bloqueados por `require_technical_confirmation=True`.
   - Em `08/12`, amortecimento por `ECE` (`TechnicalAgent` `BEAR ECE=0.3006`, `SIDEWAYS ECE=0.4726`) + mute de `poi_confluence`/`sweep_trigger` derrubou aprovações do `DAY_TRADE` para `0/61` (`31 low_confidence`, `26 committee_disagree`). Em `09/12`, `5/45` acordos `SELL` foram barrados pelo `TapeReadingAgent` (`no_flow_confluence`, evitando perda média `-1.26R` em 1h).
   - **Contrafactuais (`06–09/12`, `n=195` com `r_4h`)**: média **`-0.3763R`** (`123L / 72W`, soma `-73.38R`) — os bloqueios aos `SELL`s no rali **preservaram capital** líquido.
3. **Paralisia das outras 3 estratégias**:
   - **`SCALP_15M`**: `0` triggers em `09/12` (`342/342 no_trigger`) porque expansão de volatilidade deixou só `6/336` barras em squeeze; os `2` breakouts `BUY` (`ETHUSDT`/`DOGEUSDT` `09:30 BRT`) passaram `ML15m >= 0.45`, mas morreram em `h1_dist_sma200 < 0` (`-4.70%` / `-6.40%`). Em `08/12`, `1` candidato (`DOGEUSDT 23:45 SELL`) falhou `_committee_gate` (`0.61 < 0.70`), pois o comitê rodou o **modelo 1h** em dados 15m e sofreu dampen de `BEAR_TREND`.
   - **`SWING_4H`**: `0` triggers em `07–09/12` (`48` evals) pois exige `close > h40` e `0 <= dist_sma200 <= 0.20` — em `09/12 09:00 BRT`, BTC (`$50,552`) estava `-17,99%` abaixo da `SMA200 4h` (`$61,642.83`) e `-$9.29k` abaixo da `h40` (`$59,843.60`).
   - **`GOLDEN_POT`**: `0` candidatos em `4.736` evals (`07–09/12`); `23` bloqueios por `climax_exhaustion` (`14/23` bateram SL antes de TP1, mas sem registro no `counterfactual_ledger`) e `18` por `gp_timing_guard` (`buy_flow_unconfirmed` em `BULL_TREND` filtrou `4/5` vencedores 4h, `+1.209R` médio em `06–09/12`).

---

## 2. Performance Consolidada (Piloto desde `2026-11-20 10:15:34 BRT`)

- **Equity Atual**: `$10,833.46` (`+$833.46` / `+8.33%`) | **Realizado**: `+$887.68` (incl. `+$7.05` funding; fees totais `$181.38`)
- **Trades Fechados**: `40` (`21W / 19L`, WR `52.5%`, **PF `1.4821`**, **MaxDD `7.22%`**) | **Abertas**: `0`
- **Diário `06–09/12` (BRT)**:
  - `06/12`: `5` aberturas (`SHORT`), `4` SLs, PnL trades `-$459.92` (BTC `+8.01%`)
  - `07/12`: `1` abertura (`e928251f` ETH `SHORT` `23:00`), `TP1/TP2` parciais `3609ccdc`, PnL trades `+$143.58` (BTC `-0.87%`)
  - `08/12`: `0` aberturas, `2` fechamentos (`e928251f` SL `-$115.53` `02:01`, `3609ccdc` trail `+$42.29` `06:15`), PnL `-$73.24` (BTC `+0.43%`)
  - `09/12` (até `14:18 BRT`): `0` aberturas, `0` fechamentos, flat `$10,833.46` (BTC `+7.75%`)

---

## 3. Achados Priorizados (P0 → P3)

### P0 (Bloqueadores / Causa Raiz do Comportamento Atual)
- **`P0-1` Viés 100% `SELL` no `DIRECTIONAL_1H` (`DIR-01`)**: ML 1h dormente (`<=0.4507 < 0.55`) + fallback `SMA200` lento + `Macro/OnChain/Sentiment` unidirecionais + `require_technical_confirmation` bloqueando `OrderFlow BUY`.
- **`P0-2` Bloqueio `h1_dist_sma200 < 0` + Mismatch `1h/15m` no `SCALP_15M` (`SCALP-01`)**: `SCALP` matou os 2 únicos squeezes `BUY` (`09/12`) pós-ML15m e rodou modelo `1h` no `_committee_gate` (`08/12`).

### P1 (Degradação Operacional, Calibração, Memória & Integridade)
- **`P1-1` Leak de RSS no `PID 684` (`~1,138–1,166 MB` vs `~212 MB` em `06/12`)**: Retreino ML diário de `08/12 15:01 BRT` rodou `in-process` (`LGBM n_jobs=8`, `RF n_jobs=12`, `feature_pipeline=None` burlou `SKIPPED_V2_GUARD`), deixando `36` arenas glibc (`991.4 MB`) sem `MALLOC_ARENA_MAX`, `OMP_NUM_THREADS` ou isolamento por subprocesso.
- **`P1-2` Race na Histerese `15m` (`08/12 16:20->16:27 BRT`, `7.0m`)**: `MicrostructureReader.get_cvd_window` evictou `18:27Z` antes do flush de `19:26Z` (`FILLS_EVERY=6s`), gerando CVD espúrio `-$5.49M <= -$5.0M`; além disso `_update_btc_regime` omite `now_ts_ms` em `classify_from_df()`.
- **`P1-3` `LearningTracker` Sub-amostrado / Expirado (`CAL-01`)**: `0/4` regimes atingiram `min_samples=12` (Ridge inativo); `SIDEWAYS_RANGE` (`74.02h`) e `HIGH_VOLATILITY_PANIC` (`93.02h`) passaram do TTL `72h`, `BULL_TREND` (`71.02h`, `n=0..2`) prestes a expirar.
- **`P1-4` `GOLDEN_POT` & `SWING_4H` (`GP-01`, `SWING4H-01`)**: `climax_exhaustion` sem log no `counterfactual_ledger`; coerção de `SCALP_REVERSION -> SWING_BREAKOUT` (`run_paper_simulation.py#L2193`); `SWING_4H` cego abaixo da `SMA200 4h`.
- **`P1-5` Retenção de DBs, `WAL` & `flask.log` (`50.23 MB`)**: `microstructure.db` (`1,046.5 MiB + 9.22 MiB WAL`) sem pruning/VACUUM nem checkpoint no `system_supervisor.py`; `market_cache.db` com `109,874` linhas `bitget` mortas; `flask.log` sem rotação em runtime (~47% `/api/live-tick`).
- **`P1-6` Telemetria de Limpeza Silenciosa no `RollbackGuard`**: `can_open_new_position()` limpa `COOLDOWN->CLEAR` sem log, evento ou reset de `cooldown_until=0`.

### P2 / P3 (Compacto)
- **`P2` `agy` Arbiter (`v1.5.27`, pós-`c1a5231`)**: `5` logs de startup, `0` chamadas live / `0` timeouts / `0` fallbacks (`DAY_TRADE` é determinístico; único candidato `SCALP` pós-commit foi unânime `SELL` -> OAuth/latência live de `agy` segue não exercitada).
- **`P2` `reject:stale_bar`/`stale_candle` (`43` em `07–08/12`, `0` nas últimas `33h`)**: Causados por reset de sets de dedup em restarts (`07/12 07:51, 14:33, 14:50, 22:00`; `08/12 03:58`) + expiração de cooldown; relógio 5m do `GOLDEN_POT` (`331/331` em `min%5==0`) e coletor de microestrutura (`book 6–20s`, `derivs 55–67s`, `sat 0.37%`, `ix_null=0`, `frz=0`) **saudáveis**.
- **`P2` Candles de Majors Não-SCALP & Bytes `NUL`**: `XRPUSDT`/`AAVEUSDT` `15m`/`4h` defasados `>6d`; `276 B` (`paper_daemon.log`) e `528 B` (`collector.log`) de `NUL` são estritamente pré-`2026-11-23` (`0` novos em dez).
- **`P3` Limpeza Manual**: `purge_sparse_symbols` (`32,744` linhas `<500` barras em `5m`/`15m`) existe só em `dry_run` sem agendamento.

---

## 4. Shadow 5m Ativo Lado a Lado (até `22:02 BRT`)

- **Runner**: `scripts/shadow_observer_5m.py` (`496` linhas, stdlib-only, `?mode=ro` + `PRAGMA query_only=ON`)
- **Testes**: `tests/test_shadow_observer_5m.py` (`14/14` **PASSED** em `7.54s`) + smoke `--once` verde
- **Agendamento Horário**: Cron `3 15-22 * * *` (`MaxIterations=8`, `IsDaemon=true`) entregará resumo detalhado a cada hora (`15:03` até `22:03 BRT`).
