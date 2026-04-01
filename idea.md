# Multi-Modal Forecasting: Passengers and Cargo

## Overview

Build a unified forecasting model that simultaneously predicts passenger volumes and cargo tonnage at YYZ. The model captures the interdependencies between passenger and cargo demand, as belly cargo on passenger flights creates a natural coupling between the two.

## Objective

Provide integrated passenger and cargo forecasts that account for their mutual dependencies, supporting holistic airport capacity planning.

## Data

All data is **simulated**:

- **Passenger volumes**: Synthetic monthly passenger counts with trend, seasonality, and COVID-like shock/recovery patterns.
- **Cargo tonnage**: Simulated monthly cargo volumes correlated with passenger traffic (belly cargo) plus an independent freighter component.
- **Economic indicators**: Generated proxy variables for GDP growth, trade volumes, and e-commerce index.

## Approach

1. Generate correlated synthetic time series for passengers and cargo with shared and independent components.
2. Explore cross-correlations and Granger causality between the two series.
3. Fit a Vector Autoregression (VAR) model capturing mutual dynamics.
4. Train individual and joint deep learning models (LSTM, Transformer-based) for comparison.
5. Evaluate forecast accuracy for both series under joint vs independent modeling.
6. Analyze scenarios: e-commerce boom (cargo spike), travel recovery (passenger surge).

## Impact

A novel multi-modal approach that produces more realistic forecasts by modeling the natural coupling between passenger and cargo demand.
