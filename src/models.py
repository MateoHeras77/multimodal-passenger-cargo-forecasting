"""Forecasting models: VAR, LSTM, and Transformer for joint passenger-cargo prediction."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.api import VAR as StatsVAR
from torch.utils.data import DataLoader, Dataset

from src.utils import MODELS_DIR, get_logger, mae, mape, rmse, set_seed

logger = get_logger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  VAR MODEL                                                             ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class VARModel:
    """Wrapper around statsmodels VAR for joint passenger-cargo forecasting."""

    def __init__(self, maxlags: int = 12, ic: str = "aic"):
        self.maxlags = maxlags
        self.ic = ic
        self.model = None
        self.results = None
        self.columns: list[str] = []

    def fit(self, train: pd.DataFrame, endog_cols: list[str] | None = None) -> "VARModel":
        if endog_cols is None:
            endog_cols = ["passengers", "cargo_tonnes"]
        self.columns = endog_cols
        data = train[endog_cols].astype(float)
        self.model = StatsVAR(data)
        self.results = self.model.fit(maxlags=self.maxlags, ic=self.ic)
        logger.info("VAR fitted — order=%d, AIC=%.1f", self.results.k_ar, self.results.aic)
        return self

    def predict(self, steps: int, last_obs: pd.DataFrame | None = None) -> pd.DataFrame:
        if self.results is None:
            raise RuntimeError("Model not fitted.")
        if last_obs is not None:
            y = last_obs[self.columns].values[-self.results.k_ar:]
        else:
            y = self.results.endog[-self.results.k_ar:]
        fc = self.results.forecast(y, steps=steps)
        idx = pd.date_range(
            start=pd.Timestamp("2024-01-01"),  # placeholder — caller should set
            periods=steps, freq="MS",
        )
        return pd.DataFrame(fc, columns=self.columns, index=idx)

    def forecast_with_index(self, steps: int, start_date: pd.Timestamp,
                            last_obs: np.ndarray | None = None) -> pd.DataFrame:
        if self.results is None:
            raise RuntimeError("Model not fitted.")
        if last_obs is None:
            last_obs = self.results.endog[-self.results.k_ar:]
        fc = self.results.forecast(last_obs, steps=steps)
        idx = pd.date_range(start=start_date, periods=steps, freq="MS")
        return pd.DataFrame(fc, columns=self.columns, index=idx)

    def save(self, path: Path | None = None) -> Path:
        path = path or MODELS_DIR / "var_model.pkl"
        with open(path, "wb") as f:
            pickle.dump({"results": self.results, "columns": self.columns}, f)
        logger.info("VAR model saved → %s", path)
        return path


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  DATASET FOR DEEP LEARNING                                             ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class TimeSeriesDataset(Dataset):
    """Sliding-window dataset for sequence models."""

    def __init__(self, data: np.ndarray, targets: np.ndarray, lookback: int = 12):
        self.data = data.astype(np.float32)
        self.targets = targets.astype(np.float32)
        self.lookback = lookback

    def __len__(self) -> int:
        return len(self.data) - self.lookback

    def __getitem__(self, idx: int):
        x = self.data[idx: idx + self.lookback]
        y = self.targets[idx + self.lookback]
        return torch.tensor(x), torch.tensor(y)


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  LSTM MODEL                                                            ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class LSTMForecaster(nn.Module):
    """Multi-output LSTM for joint passenger + cargo forecasting."""

    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2,
                 dropout: float = 0.1, output_size: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  TRANSFORMER MODEL                                                     ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 200):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


class TransformerForecaster(nn.Module):
    """Transformer encoder for multi-output time series forecasting."""

    def __init__(self, input_size: int, d_model: int = 64, nhead: int = 4,
                 num_layers: int = 2, dim_feedforward: int = 128,
                 dropout: float = 0.1, output_size: int = 2):
        super().__init__()
        self.input_proj = nn.Linear(input_size, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_feedforward, dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.pos_enc(x)
        x = self.encoder(x)
        return self.fc(x[:, -1, :])


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  TRAINING UTILITIES                                                    ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def _prepare_dl_data(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    target_cols: list[str],
    lookback: int,
    batch_size: int,
) -> tuple[DataLoader, DataLoader, StandardScaler, StandardScaler]:
    """Scale features/targets and build DataLoaders."""
    feat_scaler = StandardScaler()
    tgt_scaler = StandardScaler()

    X_train = feat_scaler.fit_transform(train_df[feature_cols].values)
    X_test = feat_scaler.transform(test_df[feature_cols].values)

    y_train = tgt_scaler.fit_transform(train_df[target_cols].values)
    y_test = tgt_scaler.transform(test_df[target_cols].values)

    train_ds = TimeSeriesDataset(X_train, y_train, lookback)
    test_ds = TimeSeriesDataset(X_test, y_test, lookback)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=False)
    test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_dl, test_dl, feat_scaler, tgt_scaler


def train_dl_model(
    model: nn.Module,
    train_dl: DataLoader,
    epochs: int = 150,
    lr: float = 1e-3,
    seed: int = 42,
) -> list[float]:
    """Train a PyTorch model and return loss history."""
    set_seed(seed)
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    criterion = nn.MSELoss()

    history: list[float] = []
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)
        avg_loss = epoch_loss / len(train_dl.dataset)
        history.append(avg_loss)
        scheduler.step(avg_loss)
        if epoch % 30 == 0 or epoch == 1:
            logger.info("  Epoch %3d/%d — loss: %.6f", epoch, epochs, avg_loss)
    return history


def evaluate_dl_model(
    model: nn.Module,
    test_dl: DataLoader,
    tgt_scaler: StandardScaler,
    target_cols: list[str],
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Evaluate model, return predictions (inverse-scaled) and metrics dict."""
    model.eval()
    preds, actuals = [], []
    with torch.no_grad():
        for xb, yb in test_dl:
            xb = xb.to(DEVICE)
            pred = model(xb).cpu().numpy()
            preds.append(pred)
            actuals.append(yb.numpy())
    preds = np.concatenate(preds)
    actuals = np.concatenate(actuals)

    # Inverse scale
    preds_orig = tgt_scaler.inverse_transform(preds)
    actuals_orig = tgt_scaler.inverse_transform(actuals)

    metrics = {}
    for i, col in enumerate(target_cols):
        metrics[col] = {
            "RMSE": rmse(actuals_orig[:, i], preds_orig[:, i]),
            "MAE": mae(actuals_orig[:, i], preds_orig[:, i]),
            "MAPE": mape(actuals_orig[:, i], preds_orig[:, i]),
        }
    return pd.DataFrame(preds_orig, columns=target_cols), metrics


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  HIGH-LEVEL FIT + EVALUATE WRAPPERS                                    ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def fit_and_evaluate_lstm(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    target_cols: list[str],
    cfg: dict,
    seed: int = 42,
) -> tuple[LSTMForecaster, pd.DataFrame, dict, list[float], StandardScaler, StandardScaler]:
    """Fit LSTM, evaluate, return (model, predictions_df, metrics, history, feat_scaler, tgt_scaler)."""
    c = cfg["lstm"]
    train_dl, test_dl, feat_scaler, tgt_scaler = _prepare_dl_data(
        train_df, test_df, feature_cols, target_cols, c["lookback"], c["batch_size"],
    )
    model = LSTMForecaster(
        input_size=len(feature_cols),
        hidden_size=c["hidden_size"],
        num_layers=c["num_layers"],
        dropout=c["dropout"],
        output_size=len(target_cols),
    )
    logger.info("Training LSTM (%d params) …", sum(p.numel() for p in model.parameters()))
    history = train_dl_model(model, train_dl, epochs=c["epochs"], lr=c["lr"], seed=seed)
    preds_df, metrics = evaluate_dl_model(model, test_dl, tgt_scaler, target_cols)
    return model, preds_df, metrics, history, feat_scaler, tgt_scaler


def fit_and_evaluate_transformer(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    target_cols: list[str],
    cfg: dict,
    seed: int = 42,
) -> tuple[TransformerForecaster, pd.DataFrame, dict, list[float], StandardScaler, StandardScaler]:
    """Fit Transformer, evaluate, return (model, predictions_df, metrics, history, feat_scaler, tgt_scaler)."""
    c = cfg["transformer"]
    train_dl, test_dl, feat_scaler, tgt_scaler = _prepare_dl_data(
        train_df, test_df, feature_cols, target_cols, c["lookback"], c["batch_size"],
    )
    model = TransformerForecaster(
        input_size=len(feature_cols),
        d_model=c["d_model"],
        nhead=c["nhead"],
        num_layers=c["num_layers"],
        dim_feedforward=c["dim_feedforward"],
        dropout=c["dropout"],
        output_size=len(target_cols),
    )
    logger.info("Training Transformer (%d params) …", sum(p.numel() for p in model.parameters()))
    history = train_dl_model(model, train_dl, epochs=c["epochs"], lr=c["lr"], seed=seed)
    preds_df, metrics = evaluate_dl_model(model, test_dl, tgt_scaler, target_cols)
    return model, preds_df, metrics, history, feat_scaler, tgt_scaler
