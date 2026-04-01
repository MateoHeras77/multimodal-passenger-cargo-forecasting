"""Shared utilities: configuration, logging, reproducibility, and I/O helpers."""

from __future__ import annotations

import logging
import random
from pathlib import Path

import numpy as np
import torch
import yaml

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

for _d in (DATA_RAW, DATA_PROCESSED, MODELS_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
_DEFAULT_CONFIG: dict = {
    "seed": 42,
    "start_date": "2010-01-01",
    "end_date": "2025-12-01",
    "train_ratio": 0.8,
    "var": {"maxlags": 12, "ic": "aic"},
    "lstm": {
        "hidden_size": 64,
        "num_layers": 2,
        "dropout": 0.1,
        "lookback": 12,
        "epochs": 150,
        "lr": 1e-3,
        "batch_size": 16,
    },
    "transformer": {
        "d_model": 64,
        "nhead": 4,
        "num_layers": 2,
        "dim_feedforward": 128,
        "dropout": 0.1,
        "lookback": 12,
        "epochs": 150,
        "lr": 1e-3,
        "batch_size": 16,
    },
}


def load_config(path: str | Path | None = None) -> dict:
    """Load YAML config or return defaults."""
    if path is not None:
        with open(path) as f:
            user_cfg = yaml.safe_load(f) or {}
        cfg = {**_DEFAULT_CONFIG, **user_cfg}
    else:
        cfg = _DEFAULT_CONFIG.copy()
    return cfg


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility across numpy, torch, and stdlib."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a consistently-formatted logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter("[%(asctime)s] %(name)s — %(levelname)s — %(message)s",
                                datefmt="%Y-%m-%d %H:%M:%S")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error (%)."""
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(y_true - y_pred)))
