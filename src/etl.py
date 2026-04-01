"""ETL module: synthetic data generation for passengers, cargo, and economic indicators."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import DATA_RAW, get_logger, set_seed

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Synthetic data generation
# ---------------------------------------------------------------------------

def _seasonal_component(n: int, period: int = 12, amplitudes: list[float] | None = None) -> np.ndarray:
    """Generate a multi-harmonic seasonal pattern."""
    if amplitudes is None:
        amplitudes = [1.0, 0.4]
    t = np.arange(n)
    seasonal = np.zeros(n)
    for k, amp in enumerate(amplitudes, start=1):
        seasonal += amp * np.sin(2 * np.pi * k * t / period)
    return seasonal


def _covid_shock(dates: pd.DatetimeIndex, drop_pct: float = 0.65,
                 recovery_months: int = 24) -> np.ndarray:
    """Simulate a COVID-like demand shock starting March 2020."""
    shock = np.ones(len(dates))
    covid_start = pd.Timestamp("2020-03-01")
    for i, d in enumerate(dates):
        if d >= covid_start:
            months_since = (d.year - 2020) * 12 + d.month - 3
            if months_since <= 3:
                shock[i] = 1.0 - drop_pct * (months_since / 3)
            else:
                recovery_progress = min((months_since - 3) / recovery_months, 1.0)
                shock[i] = (1.0 - drop_pct) + drop_pct * recovery_progress ** 0.7
    return shock


def generate_passengers(dates: pd.DatetimeIndex, seed: int = 42) -> np.ndarray:
    """Generate synthetic monthly passenger counts for YYZ.

    Components: linear trend + seasonality + COVID shock + noise.
    Baseline ~4M pax/month scaling up to ~5.5M.
    """
    set_seed(seed)
    n = len(dates)
    trend = np.linspace(4_000_000, 5_500_000, n)
    seasonal = _seasonal_component(n) * 600_000
    shock = _covid_shock(dates, drop_pct=0.65, recovery_months=30)
    noise = np.random.normal(0, 120_000, n)
    passengers = (trend + seasonal + noise) * shock
    return np.maximum(passengers, 100_000).astype(int)


def generate_cargo(dates: pd.DatetimeIndex, passengers: np.ndarray,
                   seed: int = 42) -> np.ndarray:
    """Generate synthetic monthly cargo tonnage correlated with passenger volumes.

    Belly cargo (~40% of total) is proportional to passengers.
    Freighter component has its own trend driven by e-commerce growth.
    """
    set_seed(seed + 1)
    n = len(dates)

    # Belly cargo: proportional to passenger volume
    belly_ratio = 0.008  # ~8 kg per passenger → tonnes
    belly = passengers * belly_ratio

    # Independent freighter component with its own trend
    freighter_base = np.linspace(18_000, 28_000, n)
    freighter_seasonal = _seasonal_component(n, amplitudes=[0.8, 0.3]) * 3_000
    freighter_noise = np.random.normal(0, 1_500, n)

    # Freighter COVID shock is milder (cargo demand stayed stronger)
    freighter_shock = _covid_shock(dates, drop_pct=0.25, recovery_months=12)

    freighter = (freighter_base + freighter_seasonal + freighter_noise) * freighter_shock
    cargo = belly + freighter
    return np.maximum(cargo, 5_000).round(1)


def generate_economic_indicators(dates: pd.DatetimeIndex, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic economic proxy variables: GDP growth, trade volume index, e-commerce index."""
    set_seed(seed + 2)
    n = len(dates)

    # GDP growth (quarterly-ish, interpolated monthly): 1.5-3.5% with COVID dip
    gdp_trend = np.linspace(2.5, 3.0, n)
    gdp_cycle = 0.8 * np.sin(2 * np.pi * np.arange(n) / 48)
    gdp_shock = _covid_shock(dates, drop_pct=0.5, recovery_months=18)
    gdp_noise = np.random.normal(0, 0.3, n)
    gdp_growth = (gdp_trend + gdp_cycle + gdp_noise) * gdp_shock

    # Trade volume index (base 100 in 2010)
    trade_trend = np.linspace(100, 145, n)
    trade_seasonal = _seasonal_component(n, amplitudes=[3.0, 1.5])
    trade_shock = _covid_shock(dates, drop_pct=0.30, recovery_months=15)
    trade_noise = np.random.normal(0, 2.5, n)
    trade_index = (trade_trend + trade_seasonal + trade_noise) * trade_shock

    # E-commerce index (base 100 in 2010, accelerating post-COVID)
    ecom_trend = np.linspace(100, 350, n)
    # Post-COVID acceleration
    covid_start_idx = np.searchsorted(dates, pd.Timestamp("2020-03-01"))
    ecom_boost = np.ones(n)
    if covid_start_idx < n:
        remaining = n - covid_start_idx
        ecom_boost[covid_start_idx:] = np.linspace(1.0, 1.25, remaining)
    ecom_noise = np.random.normal(0, 5, n)
    ecom_index = ecom_trend * ecom_boost + ecom_noise

    return pd.DataFrame({
        "gdp_growth_pct": gdp_growth.round(2),
        "trade_volume_index": trade_index.round(1),
        "ecommerce_index": ecom_index.round(1),
    }, index=dates)


# ---------------------------------------------------------------------------
# Main ETL pipeline
# ---------------------------------------------------------------------------

def run_etl(start_date: str = "2010-01-01", end_date: str = "2025-12-01",
            seed: int = 42, save: bool = True) -> pd.DataFrame:
    """Generate all synthetic datasets and merge into a single DataFrame.

    Returns a monthly-indexed DataFrame with columns:
        passengers, cargo_tonnes, gdp_growth_pct, trade_volume_index, ecommerce_index
    """
    logger.info("Generating synthetic data from %s to %s …", start_date, end_date)
    dates = pd.date_range(start=start_date, end=end_date, freq="MS")

    passengers = generate_passengers(dates, seed=seed)
    cargo = generate_cargo(dates, passengers, seed=seed)
    econ = generate_economic_indicators(dates, seed=seed)

    df = pd.DataFrame({
        "passengers": passengers,
        "cargo_tonnes": cargo,
    }, index=dates)
    df = df.join(econ)
    df.index.name = "date"

    if save:
        path = DATA_RAW / "yyz_multimodal.csv"
        df.to_csv(path)
        logger.info("Saved raw data → %s  (%d rows)", path, len(df))

    return df


if __name__ == "__main__":
    df = run_etl()
    print(df.head(12))
    print(f"\nShape: {df.shape}")
