# Multi-Modal Forecasting: Passengers & Cargo at YYZ

A unified forecasting framework that **jointly predicts passenger volumes and cargo tonnage** at Toronto Pearson International Airport (YYZ). The model captures the natural coupling between passenger and cargo demand — belly cargo on passenger flights creates an interdependency that single-series models miss.

## Motivation

Airport capacity planning requires integrated demand signals. Passenger terminals and cargo facilities share runway slots, ground handling, and economic drivers. By modeling both series jointly, we produce forecasts that reflect these real-world dependencies, enabling more coherent infrastructure and operational decisions.

## Architecture

Three modeling approaches are compared:

| Model | Type | Strengths |
|-------|------|-----------|
| **VAR** | Vector Autoregression | Captures linear cross-dependencies, impulse response analysis, Granger causality |
| **LSTM** | Recurrent Neural Network | Learns non-linear sequential patterns, robust to regime changes |
| **Transformer** | Attention-based | Long-range temporal dependencies, parallel training |

All models produce **joint forecasts** for both passengers and cargo simultaneously.

## Project Structure

```
multimodal-passenger-cargo-forecasting/
├── src/
│   ├── __init__.py
│   ├── etl.py          # Synthetic data generation (passengers, cargo, economic indicators)
│   ├── features.py     # Feature engineering (lags, rolling stats, interactions)
│   ├── models.py       # VAR, LSTM, Transformer model definitions & training
│   ├── utils.py        # Configuration, metrics, logging, paths
│   └── pipeline.py     # End-to-end orchestration
├── notebooks/
│   ├── 01_eda_exploration.ipynb           # Exploratory data analysis
│   ├── 02_modeling_evaluation.ipynb       # Model training & comparison
│   └── 03_scenarios_executive_summary.ipynb  # Scenario analysis & business insights
├── data/
│   ├── raw/            # Generated synthetic datasets
│   └── processed/      # Feature-engineered datasets
├── models/             # Saved model artifacts
├── reports/            # Metrics summaries, prediction CSVs
├── pyproject.toml
├── idea.md
└── README.md
```

## Data

All data is **synthetically generated** to simulate realistic patterns:

- **Passenger volumes**: Monthly counts with trend, seasonality, and COVID-like shock/recovery
- **Cargo tonnage**: Correlated with passengers (belly cargo) plus independent freighter component
- **Economic indicators**: GDP growth, trade volume index, e-commerce index

## Quick Start

```bash
# Clone and setup
uv venv
source .venv/bin/activate
uv sync

# Run the full pipeline
uv run python -m src.pipeline

# Or generate data only
uv run python -m src.etl
```

## Notebooks

Run notebooks from the `notebooks/` directory:

```bash
uv run jupyter notebook notebooks/
```

1. **01 — EDA**: Time series visualization, seasonality, correlation analysis, stationarity tests, Granger causality, COVID impact
2. **02 — Modeling**: VAR/LSTM/Transformer training, IRFs, loss curves, feature importance, comparative evaluation
3. **03 — Scenarios**: Baseline/e-commerce boom/travel recovery/slowdown projections, revenue simulation, strategic recommendations

## Key Features

- **Joint modeling**: VAR and DL models predict both series simultaneously
- **Cross-series features**: Cargo-per-passenger ratio, interaction terms
- **Scenario analysis**: E-commerce boom, travel recovery, economic slowdown
- **COVID-aware**: Asymmetric shock modeling (passengers hit harder than cargo)
- **Executive-ready**: Plotly visualizations, Markdown storytelling, business recommendations

## Requirements

- Python ≥ 3.11
- All dependencies managed via `uv` (see `pyproject.toml`)

## License

MIT
