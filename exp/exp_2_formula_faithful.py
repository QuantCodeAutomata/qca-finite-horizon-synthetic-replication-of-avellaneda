"""
Experiment 2: Finite-horizon synthetic replication of Avellaneda-Stoikov
inventory-based market making versus symmetric benchmark under the
FORMULA-FAITHFUL time-varying spread specification.

Branch: 'formula_faithful'
Spread: psi_t = gamma * sigma^2 * (T - t) + (2/gamma) * ln(1 + gamma/k)

This branch follows the paper's analytical derivation exactly. The spread
includes an additional finite-horizon term gamma * sigma^2 * (T - t) that
shrinks to zero as t -> T.

Key difference from Exp 1: the spread is time-varying, wider early in the
horizon and narrowing to the constant-spread value at maturity.

Reference: Avellaneda & Stoikov (2008), "High-frequency trading in a limit order book".
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.avellaneda_stoikov.params import ASParams
from src.avellaneda_stoikov.simulator import run_experiment, summarize_results
from src.avellaneda_stoikov.reporting import (
    results_to_dataframe,
    print_result_table,
    save_result_table,
    plot_sample_path,
    plot_profit_histograms,
    plot_inventory_trajectories,
    plot_spread_over_time,
    build_markdown_table,
)
from src.avellaneda_stoikov.strategies import compute_spread, liquidity_adjustment

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BRANCH = "formula_faithful"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "results" / "exp_2"


def compute_average_spread(gamma: float, sigma: float, T: float, k: float) -> float:
    """
    Compute the time-average spread for the formula-faithful branch.

    integral_0^T psi_t dt / T = 0.5 * gamma * sigma^2 * T + 2/gamma * ln(1 + gamma/k)

    Parameters
    ----------
    gamma : float
        Risk-aversion coefficient.
    sigma : float
        Mid-price volatility.
    T : float
        Trading horizon.
    k : float
        Exponential decay parameter.

    Returns
    -------
    float
        Time-average spread.
    """
    c = liquidity_adjustment(gamma, k)
    return 0.5 * gamma * sigma ** 2 * T + 2.0 * c


def analyze_spread_inconsistency(params: ASParams) -> None:
    """
    Document the spread inconsistency between the analytical formula and
    the published numerical tables.

    The table-faithful branch uses: psi = 2*c(gamma,k)
    The formula-faithful branch uses: psi_t = gamma*sigma^2*(T-t) + 2*c(gamma,k)

    The difference is the finite-horizon term gamma*sigma^2*(T-t).
    """
    print("\n--- Spread Inconsistency Analysis ---")
    print(f"{'gamma':>8} {'table_spread':>14} {'formula_spread_t0':>20} {'extra_term_t0':>16} {'avg_formula_spread':>20}")
    print("-" * 82)
    for gamma in params.gammas:
        c = liquidity_adjustment(gamma, params.k)
        table_spread = 2.0 * c
        formula_spread_t0 = compute_spread(gamma, params.sigma, params.T, params.k, "formula_faithful")
        extra_term = gamma * params.sigma ** 2 * params.T
        avg_spread = compute_average_spread(gamma, params.sigma, params.T, params.k)
        print(f"{gamma:>8.3f} {table_spread:>14.6f} {formula_spread_t0:>20.6f} {extra_term:>16.6f} {avg_spread:>20.6f}")
    print()
    print("Note: The table-faithful spread equals the formula-faithful spread only at t=T (tau=0).")
    print("      The extra term gamma*sigma^2*(T-t) is the finite-horizon correction from the HJB solution.")


def run_exp_2() -> None:
    """Execute Experiment 2: formula-faithful time-varying spread replication."""
    params = ASParams(
        S0=100.0,
        T=1.0,
        sigma=2.0,
        dt=0.005,
        q0=0,
        X0=0.0,
        A=140.0,
        k=1.5,
        gammas=[0.1, 0.01, 0.5],
        n_paths=1000,
        seed=42,
    )

    logger.info("=" * 60)
    logger.info("Experiment 2: Formula-Faithful Time-Varying Spread Branch")
    logger.info("Parameters: S0=%.1f, T=%.1f, sigma=%.1f, dt=%.4f, N=%d",
                params.S0, params.T, params.sigma, params.dt, params.n_steps)
    logger.info("Gammas: %s, Paths per config: %d", params.gammas, params.n_paths)
    logger.info("=" * 60)

    # Analyze spread inconsistency
    analyze_spread_inconsistency(params)

    # Run simulation
    logger.info("Running Monte Carlo simulation...")
    path_df, traces = run_experiment(params, branch=BRANCH)

    # Aggregate results
    results = summarize_results(path_df, params, branch=BRANCH)
    result_df = results_to_dataframe(results)

    # Print to console
    print_result_table(results, title="Experiment 2: Formula-Faithful Results")

    # Save outputs
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save CSV
    csv_path = save_result_table(results, OUTPUT_DIR, "exp2_results")
    logger.info("Saved results CSV: %s", csv_path)

    # Save path-level data
    path_csv = OUTPUT_DIR / "exp2_paths.csv"
    path_df.to_csv(path_csv, index=False)
    logger.info("Saved path-level data: %s", path_csv)

    # Spread over time plot
    png = plot_spread_over_time(
        params, branch=BRANCH,
        output_dir=OUTPUT_DIR,
        filename_stem="exp2_spread_over_time",
    )
    logger.info("Saved spread plot: %s", png)

    # Generate plots for each gamma
    for gamma in params.gammas:
        gamma_str = str(gamma).replace(".", "p")

        # Sample path plot
        key_inv = (gamma, "inventory")
        key_sym = (gamma, "symmetric")
        if key_inv in traces and key_sym in traces:
            png = plot_sample_path(
                traces[key_inv], traces[key_sym],
                gamma=gamma, branch=BRANCH,
                output_dir=OUTPUT_DIR,
                filename_stem=f"exp2_path_gamma{gamma_str}",
            )
            logger.info("Saved path plot: %s", png)

        # Profit histogram
        png = plot_profit_histograms(
            path_df, gamma=gamma, branch=BRANCH,
            output_dir=OUTPUT_DIR,
            filename_stem=f"exp2_hist_gamma{gamma_str}",
        )
        logger.info("Saved histogram: %s", png)

        # Inventory trajectory
        png = plot_inventory_trajectories(
            path_df, traces, gamma=gamma, branch=BRANCH,
            output_dir=OUTPUT_DIR,
            filename_stem=f"exp2_inventory_gamma{gamma_str}",
        )
        logger.info("Saved inventory plot: %s", png)

    # Save metadata with spread summary
    spread_summary = {}
    for gamma in params.gammas:
        spread_summary[str(gamma)] = {
            "initial_spread_t0": compute_spread(gamma, params.sigma, params.T, params.k, BRANCH),
            "terminal_spread_tT": compute_spread(gamma, params.sigma, 0.0, params.k, BRANCH),
            "average_spread": compute_average_spread(gamma, params.sigma, params.T, params.k),
        }

    meta = {
        "experiment": "exp_2",
        "branch": BRANCH,
        "seed": params.seed,
        "n_paths": params.n_paths,
        "n_steps": params.n_steps,
        "gammas": params.gammas,
        "spread_summary": spread_summary,
        "parameters": {
            "S0": params.S0, "T": params.T, "sigma": params.sigma,
            "dt": params.dt, "A": params.A, "k": params.k,
        },
    }
    with open(OUTPUT_DIR / "exp2_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    # Print qualitative validation
    print("\n--- Qualitative Validation (Exp 2) ---")
    for gamma in params.gammas:
        inv_row = result_df[(result_df["gamma"] == gamma) & (result_df["strategy"] == "inventory")]
        sym_row = result_df[(result_df["gamma"] == gamma) & (result_df["strategy"] == "symmetric")]
        if inv_row.empty or sym_row.empty:
            continue
        inv = inv_row.iloc[0]
        sym = sym_row.iloc[0]
        lower_profit_std = inv["std_profit"] < sym["std_profit"]
        lower_q_std = inv["std_final_q"] < sym["std_final_q"]
        print(f"  gamma={gamma}: inv_std_profit={inv['std_profit']:.2f} < sym_std_profit={sym['std_profit']:.2f}? {lower_profit_std}")
        print(f"  gamma={gamma}: inv_std_q={inv['std_final_q']:.2f} < sym_std_q={sym['std_final_q']:.2f}? {lower_q_std}")

    # Compare with Exp 1 if available
    exp1_csv = Path(__file__).resolve().parents[1] / "results" / "exp_1" / "exp1_results.csv"
    if exp1_csv.exists():
        exp1_df = pd.read_csv(exp1_csv)
        print("\n--- Comparison: Formula-Faithful vs Table-Faithful ---")
        print(f"{'gamma':>8} {'strategy':>12} {'exp1_profit':>14} {'exp2_profit':>14} {'exp1_std':>12} {'exp2_std':>12}")
        print("-" * 76)
        for gamma in params.gammas:
            for strategy in ["inventory", "symmetric"]:
                e1 = exp1_df[(exp1_df["gamma"] == gamma) & (exp1_df["strategy"] == strategy)]
                e2 = result_df[(result_df["gamma"] == gamma) & (result_df["strategy"] == strategy)]
                if e1.empty or e2.empty:
                    continue
                print(f"{gamma:>8.3f} {strategy:>12} {e1.iloc[0]['mean_profit']:>14.2f} {e2.iloc[0]['mean_profit']:>14.2f} "
                      f"{e1.iloc[0]['std_profit']:>12.2f} {e2.iloc[0]['std_profit']:>12.2f}")

    return result_df, path_df, traces


if __name__ == "__main__":
    run_exp_2()
