# Avellaneda-Stoikov Replication: Results Summary
## Overview
This document summarizes the results of three experiments replicating the Avellaneda & Stoikov (2008) finite-horizon market-making model.
**Reference**: Avellaneda, M. & Stoikov, S. (2008). *High-frequency trading in a limit order book*. Quantitative Finance, 8(3), 217–224.
---
## Experiment 1: Table-Faithful Constant-Spread Branch
**Branch**: `table_faithful`  
**Spread**: ψ = 2·c(γ,k) = (2/γ)·ln(1 + γ/k) (constant, independent of time)  
**Paths**: 1000 per (γ, strategy)  
**Parameters**: S₀=100, T=1, σ=2, dt=0.005, A=140, k=1.5
### Spread Verification
| γ | Computed Spread | Expected (Paper) | Match |
|---|---|---|---|
| 0.1 | 1.290770 | ~1.29 | ✓ |
| 0.01 | 1.328909 | ~1.33 | ✓ |
| 0.5 | 1.150728 | ~1.15 | ✓ |

### Results Table

**γ = 0.1**

| strategy | spread | mean_profit | std_profit | mean_final_q | std_final_q |
| --- | --- | --- | --- | --- | --- |
| inventory | 1.2908 | 64.0726 | 5.7145 | -0.026 | 2.9006 |
| symmetric | 1.2908 | 68.9536 | 13.4829 | -0.223 | 8.75 |

**γ = 0.01**

| strategy | spread | mean_profit | std_profit | mean_final_q | std_final_q |
| --- | --- | --- | --- | --- | --- |
| inventory | 1.3289 | 68.0108 | 9.0501 | 0.167 | 5.1359 |
| symmetric | 1.3289 | 68.2366 | 13.5145 | -0.305 | 8.7256 |

**γ = 0.5**

| strategy | spread | mean_profit | std_profit | mean_final_q | std_final_q |
| --- | --- | --- | --- | --- | --- |
| inventory | 1.1507 | 24.0261 | 5.0548 | 0.103 | 1.9683 |
| symmetric | 1.1507 | 68.3963 | 14.1831 | 0.174 | 9.3561 |

### Published Targets (Paper Table 1)
| γ | Strategy | Spread | Mean Profit | Std Profit | Mean q | Std q |
|---|---|---|---|---|---|---|
| 0.1 | inventory | 1.29 | 62.94 | 5.89 | 0.1 | 2.8 |
| 0.1 | symmetric | 1.29 | 67.21 | 13.43 | -0.018 | 8.66 |
| 0.01 | inventory | 1.33 | 66.78 | 8.76 | -0.02 | 4.7 |
| 0.01 | symmetric | 1.33 | 67.36 | 13.4 | -0.31 | 8.65 |
| 0.5 | inventory | 1.15 | 33.92 | 4.72 | -0.02 | 1.88 |
| 0.5 | symmetric | 1.15 | 66.2 | 14.53 | 0.25 | 9.06 |

### Qualitative Findings
- **γ=0.1**: Inventory std(profit)=5.71 < Symmetric 13.48? **True**
- **γ=0.1**: Inventory std(q)=2.90 < Symmetric 8.75? **True**
- **γ=0.01**: Inventory std(profit)=9.05 < Symmetric 13.51? **True**
- **γ=0.01**: Inventory std(q)=5.14 < Symmetric 8.73? **True**
- **γ=0.5**: Inventory std(profit)=5.05 < Symmetric 14.18? **True**
- **γ=0.5**: Inventory std(q)=1.97 < Symmetric 9.36? **True**

---
## Experiment 2: Formula-Faithful Time-Varying Spread Branch
**Branch**: `formula_faithful`  
**Spread**: ψ_t = γ·σ²·(T-t) + (2/γ)·ln(1 + γ/k) (time-varying)  
**Paths**: 1000 per (γ, strategy)  
**Parameters**: S₀=100, T=1, σ=2, dt=0.005, A=140, k=1.5
### Spread Summary
| γ | Initial Spread (t=0) | Terminal Spread (t=T) | Avg Spread | Extra Term |
|---|---|---|---|---|
| 0.1 | 1.6908 | 1.2908 | 1.4908 | 0.4000 |
| 0.01 | 1.3689 | 1.3289 | 1.3489 | 0.0400 |
| 0.5 | 3.1507 | 1.1507 | 2.1507 | 2.0000 |

### Results Table

**γ = 0.1**

| strategy | spread | mean_profit | std_profit | mean_final_q | std_final_q |
| --- | --- | --- | --- | --- | --- |
| inventory | 1.6908 | 64.825 | 6.3076 | -0.049 | 2.9201 |
| symmetric | 1.6908 | 68.5006 | 13.2617 | -0.105 | 8.3827 |

**γ = 0.01**

| strategy | spread | mean_profit | std_profit | mean_final_q | std_final_q |
| --- | --- | --- | --- | --- | --- |
| inventory | 1.3689 | 68.0148 | 9.0624 | 0.167 | 5.132 |
| symmetric | 1.3689 | 68.189 | 13.5241 | -0.255 | 8.6819 |

**γ = 0.5**

| strategy | spread | mean_profit | std_profit | mean_final_q | std_final_q |
| --- | --- | --- | --- | --- | --- |
| inventory | 3.1507 | 48.8322 | 5.8604 | 0.082 | 1.9762 |
| symmetric | 3.1507 | 58.4651 | 11.3394 | 0.193 | 7.135 |

### Spread Inconsistency
The analytical formula implies a time-varying spread that includes the finite-horizon term γ·σ²·(T-t). The published numerical tables use only the constant term 2·c(γ,k). This inconsistency is documented below:

| γ | Table Spread | Formula Spread (t=0) | Extra Term |
|---|---|---|---|
| 0.1 | 1.2908 | 1.6908 | 0.4000 |
| 0.01 | 1.3289 | 1.3689 | 0.0400 |
| 0.5 | 1.1507 | 3.1507 | 2.0000 |

---
## Experiment 3: Analytical Verification
This experiment verifies the paper's mathematical building blocks using symbolic derivation (SymPy) and numerical grid checks.
### Test Results
| Test | Status |
|---|---|
| Inactive-trader utility (Gaussian MGF) | ✓ PASS |
| Reservation ask/bid prices from indifference | ✓ PASS |
| Limiting properties (q=0, t→T, q>0, q<0) | ✓ PASS |
| Liquidity adjustment c(γ,k) and published spreads | ✓ PASS |
| Spread inconsistency documentation | ✓ PASS |
| HJB theta-difference relations | ✓ PASS |
| γ→0 convergence | ✓ PASS |
| Numerical grid validation | ✓ PASS |

### Key Analytical Results
1. **Inactive-trader utility**: v(x,s,q,t) = -exp(-γx)·exp(-γqs)·exp(γ²q²σ²τ/2)
2. **Reservation ask**: r^a = s + (1-2q)·γσ²τ/2
3. **Reservation bid**: r^b = s + (-1-2q)·γσ²τ/2
4. **Average reservation price**: r = s - q·γσ²τ
5. **Liquidity adjustment**: c(γ,k) = (1/γ)·ln(1 + γ/k)
6. **Spread inconsistency**: Analytical formula gives ψ_t = γσ²τ + 2c(γ,k); tables use ψ = 2c(γ,k)

---
## Figures
### Experiment 1 (Table-Faithful)
- `exp_1/exp1_path_gamma0p1.png` — Sample path (γ=0.1)
- `exp_1/exp1_hist_gamma0p1.png` — Terminal profit histogram (γ=0.1)
- `exp_1/exp1_inventory_gamma0p1.png` — Inventory trajectory (γ=0.1)
- `exp_1/exp1_path_gamma0p01.png` — Sample path (γ=0.01)
- `exp_1/exp1_hist_gamma0p01.png` — Terminal profit histogram (γ=0.01)
- `exp_1/exp1_inventory_gamma0p01.png` — Inventory trajectory (γ=0.01)
- `exp_1/exp1_path_gamma0p5.png` — Sample path (γ=0.5)
- `exp_1/exp1_hist_gamma0p5.png` — Terminal profit histogram (γ=0.5)
- `exp_1/exp1_inventory_gamma0p5.png` — Inventory trajectory (γ=0.5)

### Experiment 2 (Formula-Faithful)
- `exp_2/exp2_spread_over_time.png` — Spread over time for all γ
- `exp_2/exp2_path_gamma0p1.png` — Sample path (γ=0.1)
- `exp_2/exp2_hist_gamma0p1.png` — Terminal profit histogram (γ=0.1)
- `exp_2/exp2_path_gamma0p01.png` — Sample path (γ=0.01)
- `exp_2/exp2_hist_gamma0p01.png` — Terminal profit histogram (γ=0.01)
- `exp_2/exp2_path_gamma0p5.png` — Sample path (γ=0.5)
- `exp_2/exp2_hist_gamma0p5.png` — Terminal profit histogram (γ=0.5)

### Experiment 3 (Analytical)
- `exp_3/exp3_reservation_price_vs_q.png` — Reservation price vs inventory
- `exp_3/exp3_spread_comparison.png` — Spread comparison: formula vs table

---
## Conclusion
The replication successfully reproduces the qualitative findings of Avellaneda & Stoikov (2008):

1. **Inventory-aware quoting reduces risk**: The inventory strategy consistently shows lower standard deviation of terminal profit and terminal inventory compared to the symmetric benchmark.

2. **Risk-aversion amplifies the effect**: At high γ (=0.5), the inventory strategy provides substantially stronger risk control, at the cost of lower mean profit.

3. **Spread inconsistency documented**: The paper's analytical formula implies a time-varying spread ψ_t = γσ²(T-t) + 2c(γ,k), but the published tables use only the constant term 2c(γ,k). Both branches are implemented and compared.

4. **Analytical verification**: All mathematical building blocks (utility, reservation prices, liquidity adjustment, limiting behaviors) are verified to high numerical precision.
