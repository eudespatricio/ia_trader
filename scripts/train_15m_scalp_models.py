#!/usr/bin/env python3
"""
Treina e persiste o ensemble dedicado de 15m para o SCALP universal (BTCUSDT, ETHUSDT, SOLUSDT):
  - models/lgbm_15m_v1.joblib
  - models/rf_15m_v1.joblib

Usa conexões read-only em datasets/market_cache.db, deduplicação canônica (prioridade `binance`),
features estacionárias consistentes com FeatureEngineer.compute_all_features e validação PurgedTimeSeriesSplit.
"""

from __future__ import annotations

from datetime import datetime, timezone
import os
import sqlite3
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data.feature_engineering import FeatureEngineer  # noqa: E402
from ml_two_stage import TwoStageMetaModel, evaluate_two_stage_walk_forward  # noqa: E402
from model_trainer import (  # noqa: E402
    DEAD_ML_FEATURES,
    ModelTrainer,
    _atomic_joblib_dump,
    _slim_eval_metrics,
    check_multiclass_anti_collapse_gate,
)

DB_PATH = os.path.join(ROOT, "datasets", "market_cache.db")
MODELS_DIR = os.path.join(ROOT, "models")
MAJORS: List[str] = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
MAX_CANDLES_PER_SYMBOL = 25_000
DEFAULT_HORIZON = 8
# Barreiras simétricas alinhadas ao SL=1.4 ATR do perfil SCALP evitam viés de prior SELL (>50%).
DEFAULT_MULTIPLE_TP = 1.4
DEFAULT_MULTIPLE_SL = 1.4

NON_STATIONARY_COLS = frozenset({
    "timestamp", "open", "high", "low", "close", "volume", "quote_volume", "created_at",
    "exchange", "symbol", "timeframe",
    "sma_20", "sma_50", "sma_200", "ema_9", "ema_21", "bb_high", "bb_mid", "bb_low",
    "vwap", "obv", "vol_sma_20", "atr_14", "nearest_bsl", "nearest_ssl",
    "ob_bull_top", "ob_bull_bottom", "ob_bear_top", "ob_bear_bottom",
    "fvg_bull_top", "fvg_bull_bottom", "fvg_bear_top", "fvg_bear_bottom",
})
STRUCTURAL_OPTIONAL_NAN = frozenset({"dist_resistance_pct", "dist_support_pct"})


def load_clean_15m_candles(db_path: str, symbol: str, limit: int = MAX_CANDLES_PER_SYMBOL) -> pd.DataFrame:
    """Carrega velas 15m deduplicadas (priorizando `binance`) e descarta a última barra em formação."""
    con: Optional[sqlite3.Connection] = None
    try:
        con = sqlite3.connect(f"file:{os.path.abspath(db_path)}?mode=ro", uri=True, timeout=30.0)
        df = pd.read_sql_query(
            """
            SELECT exchange, timestamp, open, high, low, close, volume
            FROM candles
            WHERE symbol = ? AND timeframe = '15m'
            ORDER BY timestamp ASC, CASE WHEN exchange = 'binance' THEN 0 ELSE 1 END ASC
            """,
            con,
            params=(symbol,),
        )
    finally:
        if con is not None:
            con.close()
    if df.empty:
        raise RuntimeError(f"Sem candles 15m para {symbol} em {db_path}")
    df = df.drop_duplicates(subset=["timestamp"], keep="first").sort_values("timestamp").reset_index(drop=True)
    if len(df) > 1:
        df = df.iloc[:-1].reset_index(drop=True)
    if limit > 0 and len(df) > limit:
        df = df.iloc[-limit:].reset_index(drop=True)
    return df.drop(columns=["exchange"]).reset_index(drop=True)


def select_stationary_features(df_feat: pd.DataFrame) -> List[str]:
    """Seleciona colunas numéricas estacionárias com baixa taxa de NaN excluindo DEAD_ML_FEATURES."""
    excluded = NON_STATIONARY_COLS | DEAD_ML_FEATURES
    num_cols = df_feat.select_dtypes(include=[np.number]).columns
    return [
        c for c in num_cols
        if c not in excluded
        and (c in STRUCTURAL_OPTIONAL_NAN or float(df_feat[c].notna().mean()) > 0.95)
    ]


def _build_pooled_15m_panel(
    db_path: str,
    symbols: Sequence[str] = MAJORS,
    horizon: int = DEFAULT_HORIZON,
    multiple_tp: float = DEFAULT_MULTIPLE_TP,
    multiple_sl: float = DEFAULT_MULTIPLE_SL,
    max_candles: int = MAX_CANDLES_PER_SYMBOL,
    models_dir: str = MODELS_DIR,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, np.ndarray, np.ndarray, List[str]]:
    feats_by_sym: Dict[str, pd.DataFrame] = {}
    cols_sets: List[set] = []

    for sym in symbols:
        raw = load_clean_15m_candles(db_path, sym, limit=max_candles)
        df_feat = FeatureEngineer.compute_all_features(raw, drop_na=False)
        if "nearest_bsl" in df_feat.columns and "dist_resistance_pct" in df_feat.columns:
            no_bsl = df_feat["nearest_bsl"].isna() | (df_feat["nearest_bsl"] <= 0.0)
            df_feat.loc[no_bsl, "dist_resistance_pct"] = np.nan
        if "nearest_ssl" in df_feat.columns and "dist_support_pct" in df_feat.columns:
            no_ssl = df_feat["nearest_ssl"].isna() | (df_feat["nearest_ssl"] <= 0.0)
            df_feat.loc[no_ssl, "dist_support_pct"] = np.nan
        valid_sma = np.isfinite(df_feat["sma_200"].astype(float)) & (df_feat["sma_200"].astype(float) > 0.0)
        df_feat = df_feat[valid_sma].reset_index(drop=True)
        feats_by_sym[sym] = df_feat
        cols_sets.append(set(select_stationary_features(df_feat)))
        print(f"  [15m prep] {sym}: {len(df_feat)} barras validas pos-SMA200", flush=True)

    feature_cols = sorted(set.intersection(*cols_sets))
    if not feature_cols:
        raise RuntimeError("Nenhuma feature estacionaria em comum encontrada para 15m.")

    prep_trainer = ModelTrainer(
        model_type="lgbm",
        horizon=horizon,
        multiple_tp=multiple_tp,
        multiple_sl=multiple_sl,
        confidence_threshold=0.45,
        n_jobs=8,
        models_dir=models_dir,
    )

    x_parts: List[pd.DataFrame] = []
    y_parts: List[pd.Series] = []
    ohlcv_parts: List[pd.DataFrame] = []
    ts_parts: List[np.ndarray] = []
    sym_parts: List[np.ndarray] = []
    non_sr_cols = [c for c in feature_cols if c not in STRUCTURAL_OPTIONAL_NAN]
    ohlcv_cols = ["timestamp", "open", "high", "low", "close", "atr_14"]

    for sym in symbols:
        df_feat = feats_by_sym[sym]
        X_sym, y_sym = prep_trainer.prepare_dataset(df_feat, feature_columns=feature_cols)
        X_sym = X_sym.replace([np.inf, -np.inf], np.nan)
        if non_sr_cols:
            X_sym[non_sr_cols] = X_sym[non_sr_cols].fillna(0.0)
        ohlcv_sym = df_feat.loc[X_sym.index, ohlcv_cols].copy()
        ts_sym = ohlcv_sym["timestamp"].to_numpy(dtype=np.int64)
        x_parts.append(X_sym)
        y_parts.append(y_sym)
        ohlcv_parts.append(ohlcv_sym)
        ts_parts.append(ts_sym)
        sym_parts.append(np.full(len(X_sym), sym, dtype=object))

    X_pool = pd.concat(x_parts, axis=0, ignore_index=True)
    y_pool = pd.concat(y_parts, axis=0, ignore_index=True)
    ohlcv_pool = pd.concat(ohlcv_parts, axis=0, ignore_index=True)
    ts_all = np.concatenate(ts_parts)
    sym_all = np.concatenate(sym_parts)

    order = np.argsort(ts_all, kind="mergesort")
    return (
        X_pool.iloc[order].reset_index(drop=True),
        y_pool.iloc[order].reset_index(drop=True),
        ohlcv_pool.iloc[order].reset_index(drop=True),
        ts_all[order],
        sym_all[order],
        feature_cols,
    )


def build_pooled_15m_dataset(
    db_path: str,
    symbols: Sequence[str] = MAJORS,
    horizon: int = DEFAULT_HORIZON,
    multiple_tp: float = DEFAULT_MULTIPLE_TP,
    multiple_sl: float = DEFAULT_MULTIPLE_SL,
) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """Prepara e empilha datasets rotulados por ativo ordenados cronologicamente."""
    X_pool, y_pool, _, _, _, feature_cols = _build_pooled_15m_panel(
        db_path=db_path,
        symbols=symbols,
        horizon=horizon,
        multiple_tp=multiple_tp,
        multiple_sl=multiple_sl,
    )
    return X_pool, y_pool, feature_cols


def train_and_save_all(
    db_path: str = DB_PATH,
    models_dir: str = MODELS_DIR,
    symbols: Sequence[str] = MAJORS,
    horizon: int = DEFAULT_HORIZON,
    multiple_tp: float = DEFAULT_MULTIPLE_TP,
    multiple_sl: float = DEFAULT_MULTIPLE_SL,
    use_two_stage: bool = False,
    max_candles: int = MAX_CANDLES_PER_SYMBOL,
    calibration_method: str = "platt",
    enforce_anti_collapse: bool = True,
) -> Dict[str, Dict[str, float]]:
    """Treina LGBM e RF 15m e salva os artefatos .joblib enxutos validando predict_proba."""
    os.makedirs(models_dir, exist_ok=True)
    X_pool, y_pool, ohlcv_pool, ts_pool, sym_pool, feature_cols = _build_pooled_15m_panel(
        db_path=db_path,
        symbols=symbols,
        horizon=horizon,
        multiple_tp=multiple_tp,
        multiple_sl=multiple_sl,
        max_candles=max_candles,
        models_dir=models_dir,
    )
    print(f"Dataset 15m pooled: N={len(X_pool)} amostras | {len(feature_cols)} features | two_stage={use_two_stage}", flush=True)

    summary: Dict[str, Dict[str, float]] = {}
    embargo_ms = float(horizon) * 900_000.0
    cal_raw = str(calibration_method or "platt").strip().lower()
    cal_m = cal_raw if cal_raw in ("none", "platt", "isotonic") else "platt"

    # Fase 1 (v1): valida walk-forward + gate anti-colapso para TODO o ensemble antes de sobrescrever qualquer .joblib
    staged_v1: Dict[str, Tuple[ModelTrainer, pd.DataFrame, Dict[str, Any]]] = {}
    if not use_two_stage:
        for mtype in ("lgbm", "rf"):
            save_name = f"{mtype}_15m_v1.joblib"
            trainer = ModelTrainer(
                model_type=mtype,
                horizon=horizon,
                multiple_tp=multiple_tp,
                multiple_sl=multiple_sl,
                confidence_threshold=0.45,
                n_jobs=8,
                models_dir=models_dir,
                calibration_method=cal_m,
            )
            X_fit = X_pool if mtype == "lgbm" else X_pool.fillna(0.0)
            wf_metrics = trainer.train_walk_forward(
                X_fit,
                y_pool,
                n_splits=4,
                timestamps=ts_pool,
                embargo_ms=embargo_ms,
            )
            if enforce_anti_collapse:
                ok_gate, gate_why = check_multiclass_anti_collapse_gate(wf_metrics)
                if not ok_gate:
                    raise RuntimeError(
                        f"Gate anti-colapso bloqueou sobrescrita de {save_name}: {gate_why}"
                    )
            staged_v1[mtype] = (trainer, X_fit, wf_metrics)

    for mtype in ("lgbm", "rf"):
        save_name = f"{mtype}_15m_v1.joblib"
        filepath = os.path.join(models_dir, save_name)
        if use_two_stage:
            wf_metrics = evaluate_two_stage_walk_forward(
                X_pool,
                ohlcv_pool,
                model_type=mtype,
                n_splits=4,
                timestamps=ts_pool,
                symbol_ids=sym_pool,
                horizon=horizon,
                tp_mult=multiple_tp,
                sl_mult=multiple_sl,
                calibration_method=cal_m,
                embargo_ms=embargo_ms,
                n_jobs=8,
            )
            final_model = TwoStageMetaModel(
                model_type=mtype,
                calibration_method=cal_m,
                tp_mult=multiple_tp,
                sl_mult=multiple_sl,
                n_jobs=8,
            )
            final_model.fit(
                X_pool,
                ohlcv_pool,
                timestamps=ts_pool,
                symbol_ids=sym_pool,
                horizon=horizon,
                embargo_ms=embargo_ms,
            )
            payload: Dict[str, Any] = {
                "model": final_model,
                "model_type": mtype,
                "two_stage": True,
                "calibration_method": cal_m,
                "features": list(feature_cols),
                "feature_names": list(feature_cols),
                "horizon": horizon,
                "multiple_tp": multiple_tp,
                "multiple_sl": multiple_sl,
                "timeframe": "15m",
                "symbols": list(symbols),
                "metrics": _slim_eval_metrics(wf_metrics),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "version": "2.0.0",
            }
            _atomic_joblib_dump(payload, filepath, compress=3)
        else:
            trainer, X_fit, wf_metrics = staged_v1[mtype]
            trainer.train_full_model(
                X_fit,
                y_pool,
                save_name=save_name,
                timestamps=ts_pool,
                embargo_ms=embargo_ms,
                extra_metadata={"timeframe": "15m", "symbols": list(symbols)},
                precomputed_eval_metrics=wf_metrics,
            )

        loaded = joblib.load(filepath)
        proba = loaded["model"].predict_proba(X_pool.iloc[:10] if mtype == "lgbm" else X_pool.iloc[:10].fillna(0.0))
        if proba.shape != (10, 3) or not np.all(np.isfinite(proba)):
            raise RuntimeError(f"predict_proba invalido para {filepath}: shape={proba.shape}")

        m = loaded["metrics"]
        summary[mtype] = {
            "global_accuracy": float(m.get("global_accuracy", 0.0)),
            "emitted_signals_accuracy": float(m.get("emitted_signals_accuracy", 0.0)),
            "emitted_signals_count": int(m.get("emitted_signals_count", 0)),
            "samples_evaluated": int(m.get("samples_evaluated", 0)),
        }
        print(
            f"  [OK] {save_name}: GlobalAcc={summary[mtype]['global_accuracy']:.2%} | "
            f"EmittedAcc={summary[mtype]['emitted_signals_accuracy']:.2%} ({summary[mtype]['emitted_signals_count']} sinais) | "
            f"proba_shape={proba.shape}",
            flush=True,
        )
    return summary


if __name__ == "__main__":
    train_and_save_all()
