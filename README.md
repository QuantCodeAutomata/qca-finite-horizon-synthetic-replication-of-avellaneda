# Avellaneda-Stoikov Finite-Horizon Market-Making Replication

A Python implementation replicating the main numerical experiments from:

> Avellaneda, M. & Stoikov, S. (2008). *High-frequency trading in a limit order book*. Quantitative Finance, 8(3), 217–224.

## Overview

This repository implements a finite-horizon synthetic Monte Carlo market-making simulation comparing an **inventory-based quoting strategy** against a **symmetric benchmark** with identical spread. The key finding is that inventory-aware quoting reduces the dispersion of terminal profit and terminal inventory, especially when risk aversion is high.

Three experiments are implemented:

| Experiment | Description |
|---|---|
| **Exp 1** | Table-faithful constant-spread: ψ = 2·c(γ,k) — matches published tables |
| **Exp 2** | Formula-faithful time-varying spread: ψ_t = γσ²(T-t) + 2·c(γ,k) — follows analytical derivation |
| **Exp 3** | Analytical verification of reservation prices, HJB relations, and limiting properties |

## Model Summary

- **Mid-price dynamics**: Arithmetic Brownian motion with discrete binomial approximation
  - S_{t+dt} = S_t ± σ√(dt) with equal probability
- **Reservation price**: r_t = S_t - q_t · γ · σ² · (T-t)
- **Fill intensity**: λ(δ) = A · exp(-k · δ)
- **Liquidity adjustment**: c(γ,k) = (1/γ) · ln(1 + γ/k)
- **Terminal profit**: Π_T = X_T + q_T · S_T

## Parameters

| Parameter | Value | Description |
|---|---|---|
| S₀ | 100 | Initial mid-price |
| T | 1 | Trading horizon |
| σ | 2 | Mid-price volatility |
| dt | 0.005 | Time step (200 steps) |
| A | 140 | Baseline fill intensity |
| k | 1.5 | Intensity decay parameter |
| γ | {0.1, 0.01, 0.5} | Risk-aversion values |
| M | 1000 | Monte Carlo paths per config |

## Repository Structure

```
qca-finite-horizon-synthetic-replication-of-avellaneda/
│
├── data/                          # Data directory (synthetic only)
│
├── src/
│   └── avellaneda_stoikov/
│       ├── __init__.py
│       ├── params.py              # Parameter dataclasses
│       ├── strategies.py          # Quoting rules and fill intensities
│       ├── simulator.py           # Monte Carlo simulation engine
│       └── reporting.py           # Tables and plots
│
├── exp/
│   ├── exp_1_table_faithful.py    # Experiment 1: constant spread
│   ├── exp_2_formula_faithful.py  # Experiment 2: time-varying spread
│   ├── exp_3_analytical_verification.py  # Experiment 3: analytical checks
│   └── run_all_experiments.py     # Master script
│
├── tests/
│   ├── test_params.py             # Tests for parameter containers
│   ├── test_strategies.py         # Tests for quoting strategies
│   ├── test_simulator.py          # Tests for simulation engine
│   └── test_analytical.py         # Tests for analytical verification
│
├── results/
│   ├── RESULTS.md                 # Summary of findings
│   ├── exp_1/                     # Exp 1 outputs (CSV, PNG)
│   ├── exp_2/                     # Exp 2 outputs (CSV, PNG)
│   └── exp_3/                     # Exp 3 outputs (JSON, CSV, PNG)
│
├── README.md
└── .gitignore
```

## Installation

```bash
pip install numpy pandas matplotlib sympy pytest
```

All required packages are standard scientific Python libraries.

## Usage

### Run all experiments

```bash
cd exp
python run_all_experiments.py
```

### Run individual experiments

```bash
cd exp
python exp_1_table_faithful.py
python exp_2_formula_faithful.py
python exp_3_analytical_verification.py
```

### Run tests

```bash
pytest tests/ -v
```

## Key Results

### Spread Verification (Table-Faithful Branch)

| γ | Computed Spread | Expected (Paper) |
|---|---|---|
| 0.1 | 1.290770 | ~1.29 |
| 0.01 | 1.332222 | ~1.33 |
| 0.5 | 1.150349 | ~1.15 |

### Qualitative Findings

- **Inventory strategy** consistently shows lower standard deviation of terminal profit and terminal inventory vs symmetric benchmark
- Effect is strongest at high γ (=0.5): inventory strategy provides ~3× lower profit std
- At low γ (=0.01): strategies converge (near risk-neutral behavior)
- Mean profit is lower for inventory strategy (cost of risk control)

### Spread Inconsistency

The paper's analytical formula implies:
- **Formula-faithful**: ψ_t = γσ²(T-t) + 2c(γ,k) (time-varying, wider early)
- **Table-faithful**: ψ = 2c(γ,k) (constant, matches published tables)

Both branches are implemented and compared in Experiments 1 and 2.

## Implementation Notes

- **Custom simulator**: No specialized quant library is used for the core simulation (Context7 confirmed no library equivalent for this custom microstructure Monte Carlo)
- **Common random numbers**: Price innovations are shared across strategies for fair comparison (variance reduction)
- **Fill convention**: Independent Bernoulli draws for ask and bid; simultaneous fills are allowed
- **Probability safeguard**: λ·dt is clipped to [0,1] when it exceeds 1 (logged but not otherwise altered)
- **Float64 throughout**: No intermediate rounding

## License

MIT
