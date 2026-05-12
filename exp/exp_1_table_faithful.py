"""
Experiment 1: Finite-horizon synthetic replication of Avellaneda-Stoikov
inventory-based market making versus symmetric benchmark under the
TABLE-FAITHFUL constant-spread specification.

Branch: 'table_faithful'
Spread: psi = 2 * c(gamma, k) = (2/gamma) * ln(1 + gamma/k)

Expected spreads (paper Table 1):
  gamma = 0.1  => spread ~ 1.29
  gamma = 0.01 => spread ~ 1.33
  gamma = 0.5  => spread ~ 1.15

Reference: Avellaneda & Stoikov (2008), "High-frequency trading in a limit order book".
"""

import json
import logging
import sys
from pathlib import Path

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
    build_markdown_table,
)
from src.avellaneda_stoikov.strategies import compute_spread, liquidity_adjustment

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BRANCH = "table_faithful"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "results" / "exp_1"


def verify_spreads(params: ASParams) -> None:
    """Verify that the table-faithful spreads match the paper's published values."""
    expected = {0.1: 1.29, 0.01: 1.33, 0.5: 1.15}
    print("\n--- Spread Verification (Table-Faithful Branch) ---")
    for gamma, expected_spread in expected.items():
        c = liquidity_adjustment(gamma, params.k)
        spread = 2.0 * c
        match = "✓" if abs(spread - expected_spread) < 0.01 else "✗"
        print(f"  gamma={gamma:5.3f}: spread={spread:.6f}  (expected ~{expected_spread})  {match}")


def run_exp_1() -> None:
    """Execute Experiment 1: table-faithful constant-spread replication."""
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
    logger.info("Experiment 1: Table-Faithful Constant-Spread Branch")
    logger.info("Parameters: S0=%.1f, T=%.1f, sigma=%.1f, dt=%.4f, N=%d",
                params.S0, params.T, params.sigma, params.dt, params.n_steps)
    logger.info("Gammas: %s, Paths per config: %d", params.gammas, params.n_paths)
    logger.info("=" * 60)

    # Verify spreads match paper
    verify_spreads(params)

    # Run simulation
    logger.info("Running Monte Carlo simulation...")
    path_df, traces = run_experiment(params, branch=BRANCH)

    # Aggregate results
    results = summarize_results(path_df, params, branch=BRANCH)
    result_df = results_to_dataframe(results)

    # Print to console
    print_result_table(results, title="Experiment 1: Table-Faithful Results")

    # Save outputs
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save CSV
    csv_path = save_result_table(results, OUTPUT_DIR, "exp1_results")
    logger.info("Saved results CSV: %s", csv_path)

    # Save path-level data
    path_csv = OUTPUT_DIR / "exp1_paths.csv"
    path_df.to_csv(path_csv, index=False)
    logger.info("Saved path-level data: %s", path_csv)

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
                filename_stem=f"exp1_path_gamma{gamma_str}",
            )
            logger.info("Saved path plot: %s", png)

        # Profit histogram
        png = plot_profit_histograms(
            path_df, gamma=gamma, branch=BRANCH,
            output_dir=OUTPUT_DIR,
            filename_stem=f"exp1_hist_gamma{gamma_str}",
        )
        logger.info("Saved histogram: %s", png)

        # Inventory trajectory
        png = plot_inventory_trajectories(
            path_df, traces, gamma=gamma, branch=BRANCH,
            output_dir=OUTPUT_DIR,
            filename_stem=f"exp1_inventory_gamma{gamma_str}",
        )
        logger.info("Saved inventory plot: %s", png)

    # Save metadata
    meta = {
        "experiment": "exp_1",
        "branch": BRANCH,
        "seed": params.seed,
        "n_paths": params.n_paths,
        "n_steps": params.n_steps,
        "gammas": params.gammas,
        "parameters": {
            "S0": params.S0, "T": params.T, "sigma": params.sigma,
            "dt": params.dt, "A": params.A, "k": params.k,
        },
    }
    with open(OUTPUT_DIR / "exp1_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    # Print qualitative validation
    print("\n--- Qualitative Validation (Exp 1) ---")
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

    return result_df, path_df, traces


if __name__ == "__main__":
    run_exp_1()
