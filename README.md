# Crypto Risk Engine

A Python-based crypto portfolio risk engine for Monte Carlo scenario generation, GARCH-based volatility modeling, and portfolio tail-risk analysis using **VaR** and **CVaR**.

## Why this project

This repository was built to study downside risk in digital asset portfolios using scenario-based methods. It combines market data handling, stochastic simulation, and portfolio analytics in a modular CLI workflow.

The project is especially relevant for high-volatility markets where point forecasts are not enough and distribution-aware risk metrics matter.

## Core capabilities

- Monte Carlo simulation for crypto price paths
- GARCH-based volatility fitting and diagnostics
- Scenario-based portfolio return generation
- Value at Risk (VaR) and Conditional Value at Risk (CVaR)
- CVaR-aware portfolio optimization
- Efficient frontier generation
- Forward validation and portfolio backtesting
- CLI-driven workflow for repeatable experiments

## Project structure

```text
crypto-risk-engine/
├── btc_mc/                  # core package
│   ├── cli.py               # command-line interface
│   ├── simulator.py         # MC simulation engine
│   ├── garch_fitter.py      # GARCH fitting
│   ├── plotter.py           # visualization utilities
│   └── portfolio/           # portfolio analytics modules
├── configs/
│   └── config.example.yaml  # starter configuration
├── tests/                   # place for future tests
├── requirements.txt
└── README.md
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick start

### 1) Validate configuration

```bash
python -m btc_mc validate-config --config configs/config.example.yaml
```

### 2) Fit a GARCH model

```bash
python -m btc_mc garch fit --run-id demo_garch --config configs/config.example.yaml
```

### 3) Run Monte Carlo simulation

```bash
python -m btc_mc mc simulate --run-id demo_mc --garch-run-id demo_garch --config configs/config.example.yaml --plot
```

### 4) Analyze portfolio risk

```bash
python -m btc_mc portfolio analyze --run-id demo_mc --config configs/config.example.yaml
```

### 5) Backtest an optimized portfolio

```bash
python -m btc_mc portfolio backtest demo_mc --strategy min_cvar --initial-value 10000
```

## Example use cases

- Estimate tail risk for a BTC-heavy crypto portfolio
- Compare risk under GBM versus GARCH-driven simulation
- Evaluate allocations under VaR and CVaR constraints
- Backtest simulated portfolio decisions against a validation window

## Main dependencies

- Python
- NumPy / Pandas
- SciPy
- Matplotlib
- Click
- Pydantic
- ARCH
- CVXPY
- Statsmodels

## Notes

This repository reflects my interest in **quantitative risk management**, **digital asset market analysis**, and **Python-based scenario modeling**.

For recruiter review, the most relevant parts are:
- `btc_mc/simulator.py`
- `btc_mc/garch_fitter.py`
- `btc_mc/portfolio/risk_metrics.py`
- `btc_mc/portfolio/optimizer.py`
- `btc_mc/portfolio/backtest.py`
