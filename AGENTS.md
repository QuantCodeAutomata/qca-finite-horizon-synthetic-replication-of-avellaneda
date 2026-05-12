# AGENTS.md — Repository Knowledge for AI Agents

## Project Overview
Finite-horizon synthetic replication of the Avellaneda-Stoikov (2008) inventory-based market-making model.
Three experiments: table-faithful constant-spread (exp_1), formula-faithful time-varying spread (exp_2), and analytical verification (exp_3).

## Repository Structure
```
src/avellaneda_stoikov/
  params.py       — ASParams dataclass, SimResult dataclass
  strategies.py   — liquidity_adjustment(), reservation_price(), compute_spread(), compute_quotes(), fill_intensities()
  simulator.py    — run_path(), run_experiment(), summarize_results()
  reporting.py    — save_results_csv(), plot_sample_path(), plot_profit_histogram(), plot_inventory()

exp/
  exp_1_table_faithful.py       — Exp 1 runner (constant spread ψ = 2c(γ,k))
  exp_2_formula_faithful.py     — Exp 2 runner (time-varying spread ψ_t = γσ²τ + 2c(γ,k))
  exp_3_analytical_verification.py — Exp 3 analytical/symbolic checks
  run_all_experiments.py        — Master runner for all three experiments

tests/
  test_params.py       — Tests for ASParams and SimResult
  test_strategies.py   — Tests for all strategy functions
  test_simulator.py    — Tests for simulation engine
  test_analytical.py   — Tests for analytical identities

results/
  RESULTS.md           — Summary of all experiment outcomes
  exp_1/, exp_2/, exp_3/ — CSVs, PNGs, JSONs per experiment
```

## Key Parameters (Paper-Faithful)
- S0=100, T=1, sigma=2, dt=0.005, N_steps=200
- A=140, k=1.5, q0=0, X0=0
- Gammas: {0.1, 0.01, 0.5}, M=1000 paths per config
- Seed: 42 (fixed for reproducibility)

## Key Formulas
- Liquidity adjustment: c(γ,k) = (1/γ)·ln(1 + γ/k)
- Table-faithful spread: ψ = 2·c(γ,k)  [constant]
- Formula-faithful spread: ψ_t = γ·σ²·(T-t) + 2·c(γ,k)  [time-varying]
- Reservation price: r_t = S_t - q_t·γ·σ²·(T-t)
- Inventory quotes: p^a = r_t + c, p^b = r_t - c  (table-faithful)
- Symmetric quotes: p^a = S_t + c, p^b = S_t - c
- Fill intensity: λ(δ) = A·exp(-k·δ)
- Fill probability: p_fill = min(λ·dt, 1.0)  [Bernoulli approximation]
- Mid-price update: S_{t+dt} = S_t ± σ·√dt  [binomial, equal prob]
- Terminal profit: Π_T = X_T + q_T·S_T

## Spread Inconsistency (Key Finding)
The paper's analytical formula implies ψ_t = γσ²(T-t) + 2c(γ,k), but the published tables use only ψ = 2c(γ,k). Both branches are implemented. The extra term γσ²(T-t) is the finite-horizon correction.

## Indifference Price Derivation (Corrected Signs)
- v(x,s,q,t) = -exp(-γx)·φ(q) where φ(q) = exp(-γqs)·exp(γ²q²σ²τ/2)
- Ask indifference: exp(-γr^a)·φ(q-1) = φ(q) → r^a = [log φ(q-1) - log φ(q)] / γ
- Bid indifference: exp(γr^b)·φ(q+1) = φ(q) → r^b = [log φ(q) - log φ(q+1)] / γ
- NOTE: The sign convention is critical. r^a = (log φ(q-1) - log φ(q))/γ, NOT (log φ(q) - log φ(q-1))/γ

## Running Experiments
```bash
cd /workspace/project
python -m pytest tests/ -v          # Run all 99 tests
python exp/run_all_experiments.py   # Run all 3 experiments
python exp/exp_1_table_faithful.py  # Run exp_1 only
python exp/exp_2_formula_faithful.py # Run exp_2 only
python exp/exp_3_analytical_verification.py # Run exp_3 only
```

## Dependencies
numpy, pandas, matplotlib, seaborn, sympy — all pre-installed. No specialized quant library needed (custom simulator).

## Test Count
99 tests total: 9 params, 37 simulator, 30 strategies, 23 analytical.
