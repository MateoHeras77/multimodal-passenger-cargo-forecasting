"""End-to-end pipeline: ETL → features → model training → evaluation → reporting."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.etl import run_etl
from src.features import build_features, train_test_split_ts
from src.models import (
    VARModel,
    fit_and_evaluate_lstm,
    fit_and_evaluate_transformer,
)
from src.utils import DATA_PROCESSED, MODELS_DIR, REPORTS_DIR, get_logger, load_config, set_seed

logger = get_logger(__name__)

TARGET_COLS = ["passengers", "cargo_tonnes"]


def run_pipeline(config_path: str | None = None) -> dict:
    """Execute the full forecasting pipeline.

    Returns a summary dict with metrics for all models.
    """
    cfg = load_config(config_path)
    set_seed(cfg["seed"])

    # ── 1. ETL ──────────────────────────────────────────────────────────
    logger.info("=" * 70)
    logger.info("STEP 1 — ETL: generating synthetic data")
    logger.info("=" * 70)
    raw_df = run_etl(
        start_date=cfg["start_date"],
        end_date=cfg["end_date"],
        seed=cfg["seed"],
    )

    # ── 2. Features ─────────────────────────────────────────────────────
    logger.info("=" * 70)
    logger.info("STEP 2 — Feature engineering")
    logger.info("=" * 70)
    feat_df = build_features(raw_df, targets=TARGET_COLS)
    feat_df.to_csv(DATA_PROCESSED / "yyz_features.csv")

    train_df, test_df = train_test_split_ts(feat_df, train_ratio=cfg["train_ratio"])

    feature_cols = [c for c in feat_df.columns if c not in TARGET_COLS]

    # ── 3. VAR ──────────────────────────────────────────────────────────
    logger.info("=" * 70)
    logger.info("STEP 3 — VAR model")
    logger.info("=" * 70)
    var_model = VARModel(maxlags=cfg["var"]["maxlags"], ic=cfg["var"]["ic"])
    var_model.fit(train_df, endog_cols=TARGET_COLS)

    var_steps = len(test_df)
    var_fc = var_model.forecast_with_index(
        steps=var_steps,
        start_date=test_df.index[0],
        last_obs=train_df[TARGET_COLS].values[-var_model.results.k_ar:],
    )
    var_model.save()

    from src.utils import mae, mape, rmse
    var_metrics: dict[str, dict[str, float]] = {}
    for col in TARGET_COLS:
        actual = test_df[col].values[:var_steps]
        pred = var_fc[col].values[:var_steps]
        var_metrics[col] = {
            "RMSE": rmse(actual, pred),
            "MAE": mae(actual, pred),
            "MAPE": mape(actual, pred),
        }
    logger.info("VAR metrics: %s", var_metrics)

    # ── 4. LSTM ─────────────────────────────────────────────────────────
    logger.info("=" * 70)
    logger.info("STEP 4 — LSTM model")
    logger.info("=" * 70)
    lstm_model, lstm_preds, lstm_metrics, lstm_history, _, _ = fit_and_evaluate_lstm(
        train_df, test_df, feature_cols, TARGET_COLS, cfg, seed=cfg["seed"],
    )
    logger.info("LSTM metrics: %s", lstm_metrics)

    # ── 5. Transformer ──────────────────────────────────────────────────
    logger.info("=" * 70)
    logger.info("STEP 5 — Transformer model")
    logger.info("=" * 70)
    tf_model, tf_preds, tf_metrics, tf_history, _, _ = fit_and_evaluate_transformer(
        train_df, test_df, feature_cols, TARGET_COLS, cfg, seed=cfg["seed"],
    )
    logger.info("Transformer metrics: %s", tf_metrics)

    # ── 6. Summary ──────────────────────────────────────────────────────
    summary = {
        "var": var_metrics,
        "lstm": lstm_metrics,
        "transformer": tf_metrics,
    }

    report_path = REPORTS_DIR / "metrics_summary.json"
    with open(report_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Metrics summary saved → %s", report_path)

    # Save predictions
    var_fc.to_csv(REPORTS_DIR / "var_predictions.csv")
    lstm_preds.to_csv(REPORTS_DIR / "lstm_predictions.csv", index=False)
    tf_preds.to_csv(REPORTS_DIR / "transformer_predictions.csv", index=False)

    logger.info("=" * 70)
    logger.info("Pipeline complete.")
    logger.info("=" * 70)
    return summary


if __name__ == "__main__":
    results = run_pipeline()
    for model_name, metrics in results.items():
        print(f"\n{model_name.upper()}")
        for target, m in metrics.items():
            print(f"  {target}: RMSE={m['RMSE']:,.0f}  MAE={m['MAE']:,.0f}  MAPE={m['MAPE']:.2f}%")
