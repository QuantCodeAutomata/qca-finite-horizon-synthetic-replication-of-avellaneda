"""
Reporting utilities for the Avellaneda-Stoikov replication experiments.

Generates:
  - Result tables (pandas DataFrames, CSV, Markdown)
  - Representative sample path plots
  - Terminal profit histogram overlays
  - Spread comparison plots (for formula-faithful branch)

Reference: Avellaneda & Stoikov (2008), "High-frequency trading in a limit order book".
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless environments
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

from .params import ASParams, SimResult


# ---------------------------------------------------------------------------
# Table generation
# ---------------------------------------------------------------------------

def results_to_dataframe(results: List[SimResult]) -> pd.DataFrame:
    """
    Convert a list of SimResult objects to a pandas DataFrame.

    Parameters
    ----------
    results : List[SimResult]
        Aggregated simulation results.

    Returns
    -------
    pd.DataFrame
        Columns: gamma, strategy, branch, spread, mean_profit, std_profit,
                 mean_final_q, std_final_q, n_paths.
    """
    rows = [
        {
            "gamma": r.gamma,
            "strategy": r.strategy,
            "branch": r.branch,
            "spread": round(r.spread_display, 4),
            "mean_profit": round(r.mean_profit, 4),
            "std_profit": round(r.std_profit, 4),
            "mean_final_q": round(r.mean_final_q, 4),
            "std_final_q": round(r.std_final_q, 4),
            "n_paths": r.n_paths,
        }
        for r in results
    ]
    return pd.DataFrame(rows)


def print_result_table(results: List[SimResult], title: str = "") -> None:
    """
    Print a formatted result table to stdout.

    Parameters
    ----------
    results : List[SimResult]
        Aggregated simulation results.
    title : str
        Optional title to print above the table.
    """
    df = results_to_dataframe(results)
    if title:
        print(f"\n{'='*70}")
        print(f"  {title}")
        print(f"{'='*70}")
    for gamma in sorted(df["gamma"].unique()):
        sub = df[df["gamma"] == gamma]
        print(f"\n  gamma = {gamma}")
        print(
            sub[["strategy", "spread", "mean_profit", "std_profit", "mean_final_q", "std_final_q"]]
            .to_string(index=False)
        )


def save_result_table(
    results: List[SimResult],
    output_dir: Path,
    filename_stem: str,
) -> Path:
    """
    Save result table as CSV.

    Parameters
    ----------
    results : List[SimResult]
        Aggregated simulation results.
    output_dir : Path
        Directory to save the file.
    filename_stem : str
        Base filename without extension.

    Returns
    -------
    Path
        Path to the saved CSV file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    df = results_to_dataframe(results)
    csv_path = output_dir / f"{filename_stem}.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


# ---------------------------------------------------------------------------
# Sample path plot
# ---------------------------------------------------------------------------

def plot_sample_path(
    trace_inv: pd.DataFrame,
    trace_sym: pd.DataFrame,
    gamma: float,
    branch: str,
    output_dir: Path,
    filename_stem: str,
) -> Path:
    """
    Plot a representative sample path showing mid-price, reservation price,
    and bid/ask quotes for both strategies.

    Parameters
    ----------
    trace_inv : pd.DataFrame
        Trace DataFrame for the inventory strategy (first path).
    trace_sym : pd.DataFrame
        Trace DataFrame for the symmetric strategy (first path).
    gamma : float
        Risk-aversion coefficient.
    branch : str
        Branch name for the plot title.
    output_dir : Path
        Directory to save the figure.
    filename_stem : str
        Base filename without extension.

    Returns
    -------
    Path
        Path to the saved PNG file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # --- Top panel: inventory strategy ---
    ax = axes[0]
    ax.plot(trace_inv["t"], trace_inv["S"], color="black", lw=1.2, label="Mid-price $S_t$")
    # Reservation price: r_t = S_t - q_t * gamma * sigma^2 * tau
    # We can reconstruct it from the trace: r = p_ask - (p_ask - S) = p_ask - delta_ask
    # Actually r = (p_ask + p_bid) / 2 for inventory strategy
    r_t = (trace_inv["p_ask"] + trace_inv["p_bid"]) / 2.0
    ax.plot(trace_inv["t"], r_t, color="blue", lw=1.0, linestyle="--", label="Reservation price $r_t$")
    ax.plot(trace_inv["t"], trace_inv["p_ask"], color="red", lw=0.8, alpha=0.7, label="Ask quote $p^a_t$")
    ax.plot(trace_inv["t"], trace_inv["p_bid"], color="green", lw=0.8, alpha=0.7, label="Bid quote $p^b_t$")
    ax.set_ylabel("Price")
    ax.set_title(f"Inventory Strategy — $\\gamma={gamma}$, branch={branch}")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.3)

    # --- Bottom panel: symmetric strategy ---
    ax = axes[1]
    ax.plot(trace_sym["t"], trace_sym["S"], color="black", lw=1.2, label="Mid-price $S_t$")
    ax.plot(trace_sym["t"], trace_sym["p_ask"], color="red", lw=0.8, alpha=0.7, label="Ask quote $p^a_t$")
    ax.plot(trace_sym["t"], trace_sym["p_bid"], color="green", lw=0.8, alpha=0.7, label="Bid quote $p^b_t$")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Price")
    ax.set_title(f"Symmetric Strategy — $\\gamma={gamma}$, branch={branch}")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    png_path = output_dir / f"{filename_stem}.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return png_path


# ---------------------------------------------------------------------------
# Terminal profit histogram
# ---------------------------------------------------------------------------

def plot_profit_histograms(
    path_df: pd.DataFrame,
    gamma: float,
    branch: str,
    output_dir: Path,
    filename_stem: str,
    bins: int = 40,
) -> Path:
    """
    Plot overlaid histograms of terminal profit for inventory vs symmetric strategies.

    Parameters
    ----------
    path_df : pd.DataFrame
        Path-level results with columns gamma, strategy, profit.
    gamma : float
        Risk-aversion coefficient to filter on.
    branch : str
        Branch name for the plot title.
    output_dir : Path
        Directory to save the figure.
    filename_stem : str
        Base filename without extension.
    bins : int
        Number of histogram bins.

    Returns
    -------
    Path
        Path to the saved PNG file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))

    sub = path_df[path_df["gamma"] == gamma]
    inv_profits = sub[sub["strategy"] == "inventory"]["profit"].values
    sym_profits = sub[sub["strategy"] == "symmetric"]["profit"].values

    all_profits = np.concatenate([inv_profits, sym_profits])
    bin_edges = np.linspace(all_profits.min(), all_profits.max(), bins + 1)

    ax.hist(inv_profits, bins=bin_edges, alpha=0.55, color="steelblue",
            label=f"Inventory (μ={inv_profits.mean():.1f}, σ={inv_profits.std():.1f})")
    ax.hist(sym_profits, bins=bin_edges, alpha=0.55, color="tomato",
            label=f"Symmetric (μ={sym_profits.mean():.1f}, σ={sym_profits.std():.1f})")

    ax.axvline(inv_profits.mean(), color="steelblue", linestyle="--", lw=1.5)
    ax.axvline(sym_profits.mean(), color="tomato", linestyle="--", lw=1.5)

    ax.set_xlabel("Terminal Profit $\\Pi_T$")
    ax.set_ylabel("Frequency")
    ax.set_title(f"Terminal Profit Distribution — $\\gamma={gamma}$, branch={branch}")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    png_path = output_dir / f"{filename_stem}.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return png_path


# ---------------------------------------------------------------------------
# Spread comparison plot (formula-faithful branch)
# ---------------------------------------------------------------------------

def plot_spread_over_time(
    params: ASParams,
    branch: str,
    output_dir: Path,
    filename_stem: str,
) -> Path:
    """
    Plot the time-varying spread psi_t over [0, T] for each gamma value.

    For the formula-faithful branch, spread decreases linearly with tau = T - t.
    For the table-faithful branch, spread is constant.

    Parameters
    ----------
    params : ASParams
        Simulation parameters.
    branch : str
        'table_faithful' or 'formula_faithful'.
    output_dir : Path
        Directory to save the figure.
    filename_stem : str
        Base filename without extension.

    Returns
    -------
    Path
        Path to the saved PNG file.
    """
    from .strategies import compute_spread

    output_dir.mkdir(parents=True, exist_ok=True)
    t_grid = np.linspace(0, params.T, 200)
    tau_grid = params.T - t_grid

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["steelblue", "tomato", "seagreen"]
    for gamma, color in zip(params.gammas, colors):
        spreads = [compute_spread(gamma, params.sigma, tau, params.k, branch) for tau in tau_grid]
        ax.plot(t_grid, spreads, color=color, lw=2.0, label=f"$\\gamma={gamma}$")

    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Spread $\\psi_t$")
    ax.set_title(f"Bid-Ask Spread Over Time — branch={branch}")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    png_path = output_dir / f"{filename_stem}.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return png_path


# ---------------------------------------------------------------------------
# Inventory trajectory plot
# ---------------------------------------------------------------------------

def plot_inventory_trajectories(
    path_df: pd.DataFrame,
    traces: Dict[Tuple[float, str], pd.DataFrame],
    gamma: float,
    branch: str,
    output_dir: Path,
    filename_stem: str,
) -> Path:
    """
    Plot inventory q_t over time for the first path of each strategy.

    Parameters
    ----------
    path_df : pd.DataFrame
        Not used directly; kept for API consistency.
    traces : dict
        Mapping (gamma, strategy) -> trace DataFrame.
    gamma : float
        Risk-aversion coefficient.
    branch : str
        Branch name for the plot title.
    output_dir : Path
        Directory to save the figure.
    filename_stem : str
        Base filename without extension.

    Returns
    -------
    Path
        Path to the saved PNG file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4))

    for strategy, color in [("inventory", "steelblue"), ("symmetric", "tomato")]:
        key = (gamma, strategy)
        if key in traces:
            tr = traces[key]
            ax.plot(tr["t"], tr["q"], color=color, lw=1.2, label=strategy.capitalize())

    ax.axhline(0, color="black", linestyle="--", lw=0.8, alpha=0.5)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Inventory $q_t$")
    ax.set_title(f"Inventory Trajectory (Path 0) — $\\gamma={gamma}$, branch={branch}")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    png_path = output_dir / f"{filename_stem}.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return png_path


# ---------------------------------------------------------------------------
# Markdown results summary
# ---------------------------------------------------------------------------

def build_markdown_table(df: pd.DataFrame) -> str:
    """
    Convert a DataFrame to a Markdown table string.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to convert.

    Returns
    -------
    str
        Markdown-formatted table.
    """
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(df.columns)) + " |"
    rows = []
    for _, row in df.iterrows():
        rows.append("| " + " | ".join(str(v) for v in row.values) + " |")
    return "\n".join([header, separator] + rows)
