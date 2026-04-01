"""Feature engineering: transformations, lags, rolling stats, and train/test splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Feature creation
# ---------------------------------------------------------------------------

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar-based features from the DatetimeIndex."""
    out = df.copy()
    out["month"] = out.index.month
    out["quarter"] = out.index.quarter
    out["year"] = out.index.year
    # Cyclical encoding for month
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12)
    return out


def add_lag_features(df: pd.DataFrame, targets: list[str],
                     lags: list[int] | None = None) -> pd.DataFrame:
    """Add lagged values for target columns."""
    if lags is None:
        lags = [1, 2, 3, 6, 12]
    out = df.copy()
    for col in targets:
        for lag in lags:
            out[f"{col}_lag{lag}"] = out[col].shift(lag)
    return out


def add_rolling_features(df: pd.DataFrame, targets: list[str],
                         windows: list[int] | None = None) -> pd.DataFrame:
    """Add rolling mean and std for target columns."""
    if windows is None:
        windows = [3, 6, 12]
    out = df.copy()
    for col in targets:
        for w in windows:
            out[f"{col}_rmean{w}"] = out[col].rolling(w).mean()
            out[f"{col}_rstd{w}"] = out[col].rolling(w).std()
    return out


def add_pct_change(df: pd.DataFrame, targets: list[str],
                   periods: list[int] | None = None) -> pd.DataFrame:
    """Add percentage change features."""
    if periods is None:
        periods = [1, 3, 12]
    out = df.copy()
    for col in targets:
        for p in periods:
            out[f"{col}_pct{p}"] = out[col].pct_change(p)
    return out


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cross-series interaction features."""
    out = df.copy()
    out["cargo_per_pax"] = out["cargo_tonnes"] / out["passengers"] * 1000
    out["pax_x_ecommerce"] = out["passengers"] * out["ecommerce_index"] / 1e6
    out["trade_x_cargo"] = out["trade_volume_index"] * out["cargo_tonnes"] / 1e6
    return out


# ---------------------------------------------------------------------------
# Full feature pipeline
# ---------------------------------------------------------------------------

def build_features(df: pd.DataFrame, targets: list[str] | None = None) -> pd.DataFrame:
    """Run the complete feature engineering pipeline.

    Returns a DataFrame with all generated features, NaN rows from lags dropped.
    """
    if targets is None:
        targets = ["passengers", "cargo_tonnes"]

    logger.info("Building features …")
    out = df.copy()
    out = add_time_features(out)
    out = add_lag_features(out, targets)
    out = add_rolling_features(out, targets)
    out = add_pct_change(out, targets)
    out = add_interaction_features(out)

    n_before = len(out)
    out = out.dropna()
    logger.info("Dropped %d rows with NaN (lag/rolling warm-up) → %d rows remain",
                n_before - len(out), len(out))
    return out


# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------

def train_test_split_ts(df: pd.DataFrame, train_ratio: float = 0.8
                        ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological train/test split (no shuffle)."""
    split_idx = int(len(df) * train_ratio)
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()
    logger.info("Train: %s → %s (%d rows)  |  Test: %s → %s (%d rows)",
                train.index[0].date(), train.index[-1].date(), len(train),
                test.index[0].date(), test.index[-1].date(), len(test))
    return train, test


# ---------------------------------------------------------------------------
# Scaling
# ---------------------------------------------------------------------------

def scale_features(train: pd.DataFrame, test: pd.DataFrame,
                   cols: list[str] | None = None
                   ) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Fit StandardScaler on train, transform both splits. Returns copies."""
    if cols is None:
        cols = train.select_dtypes(include=[np.number]).columns.tolist()
    scaler = StandardScaler()
    train_s = train.copy()
    test_s = test.copy()
    train_s[cols] = scaler.fit_transform(train[cols])
    test_s[cols] = scaler.transform(test[cols])
    return train_s, test_s, scaler
