"""
Core Monte Carlo simulation engine for the Avellaneda-Stoikov finite-horizon
market-making model.

Simulation conventions (documented for reproducibility):
  1. Within each time step, the order of operations is:
       a. Compute reservation price (if inventory strategy).
       b. Compute quotes and distances from mid-price.
       c. Compute fill intensities and Bernoulli fill probabilities.
       d. Draw independent Bernoulli fills for ask and bid sides.
       e. Update cash and inventory from fills.
       f. Update mid-price using binomial increment.
       g. Advance time.
  2. Fill probabilities use the paper's stated approximation: p = lambda * dt,
     clipped to [0, 1] as a numerical safeguard. Events where lambda*dt > 1
     are logged (counted) but not otherwise altered.
  3. Ask and bid fills are drawn independently (two separate Bernoulli draws).
     Simultaneous fills are allowed and both updates are applied.
  4. Mid-price follows the paper's discrete binomial approximation:
       S_{t+dt} = S_t + epsilon * sigma * sqrt(dt), epsilon in {-1, +1} with p=0.5.
  5. Terminal profit: Pi_T = X_T + q_T * S_T (mark-to-market, no forced liquidation).
  6. Common random numbers: the same price-innovation stream is used for both
     strategies within each path (variance reduction / fair comparison). Fill
     draws are strategy-specific because they depend on strategy-specific quotes.

Reference: Avellaneda & Stoikov (2008), "High-frequency trading in a limit order book".
Custom — Context7 found no library equivalent for this custom microstructure simulator.
"""

import math
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .params import ASParams, SimResult
from .strategies import compute_quotes, fill_intensities

logger = logging.getLogger(__name__)


def run_path(
    params: ASParams,
    gamma: float,
    strategy: str,
    branch: str,
    price_innovations: np.ndarray,
    fill_rng: np.random.Generator,
    record_trace: bool = False,
) -> Tuple[float, float, Optional[pd.DataFrame]]:
    """
    Simulate one Monte Carlo path for a given strategy and branch.

    Parameters
    ----------
    params : ASParams
        Simulation parameters.
    gamma : float
        Risk-aversion coefficient for this path.
    strategy : str
        'inventory' or 'symmetric'.
    branch : str
        'table_faithful' or 'formula_faithful'.
    price_innovations : np.ndarray
        Pre-drawn price innovation signs (+1 or -1), shape (n_steps,).
        Shared across strategies for common-random-number variance reduction.
    fill_rng : np.random.Generator
        Random generator for fill draws (strategy-specific).
    record_trace : bool
        If True, record per-step state for plotting.

    Returns
    -------
    Tuple[float, float, Optional[pd.DataFrame]]
        (terminal_profit, terminal_inventory, trace_df or None)
    """
    S = float(params.S0)
    q = float(params.q0)
    X = float(params.X0)
    dt = params.dt
    sigma = params.sigma
    T = params.T
    A = params.A
    k = params.k
    n_steps = params.n_steps

    clipped_count = 0  # count steps where lambda*dt > 1

    trace_rows: List[Dict] = []

    for step in range(n_steps):
        t = step * dt
        tau = T - t

        p_ask, p_bid, delta_ask, delta_bid, psi = compute_quotes(
            S, q, gamma, sigma, tau, k, strategy, branch
        )

        lam_ask, lam_bid = fill_intensities(delta_ask, delta_bid, A, k)

        # Bernoulli fill probabilities: paper's approximation lambda * dt
        p_fill_ask = lam_ask * dt
        p_fill_bid = lam_bid * dt

        # Numerical safeguard: clip to [0, 1] and log occurrences
        if p_fill_ask > 1.0 or p_fill_bid > 1.0:
            clipped_count += 1
        p_fill_ask = min(max(p_fill_ask, 0.0), 1.0)
        p_fill_bid = min(max(p_fill_bid, 0.0), 1.0)

        # Independent Bernoulli draws for ask and bid fills
        ask_fill = fill_rng.random() < p_fill_ask
        bid_fill = fill_rng.random() < p_fill_bid

        # Update cash and inventory (both fills applied if simultaneous)
        if ask_fill:
            q -= 1.0
            X += p_ask
        if bid_fill:
            q += 1.0
            X -= p_bid

        # Mid-price update using paper's binomial approximation
        S += price_innovations[step] * sigma * math.sqrt(dt)

        if record_trace:
            trace_rows.append(
                {
                    "step": step,
                    "t": t,
                    "S": S,
                    "q": q,
                    "X": X,
                    "p_ask": p_ask,
                    "p_bid": p_bid,
                    "delta_ask": delta_ask,
                    "delta_bid": delta_bid,
                    "psi": psi,
                    "lam_ask": lam_ask,
                    "lam_bid": lam_bid,
                    "ask_fill": int(ask_fill),
                    "bid_fill": int(bid_fill),
                }
            )

    if clipped_count > 0:
        logger.debug(
            "gamma=%.3f strategy=%s branch=%s: lambda*dt clipped %d times",
            gamma, strategy, branch, clipped_count,
        )

    terminal_profit = X + q * S
    trace_df = pd.DataFrame(trace_rows) if record_trace else None
    return terminal_profit, q, trace_df


def run_experiment(
    params: ASParams,
    branch: str,
    strategies: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, Dict[Tuple[float, str], pd.DataFrame]]:
    """
    Run the full Monte Carlo experiment for all gammas and strategies.

    Uses common random numbers for price innovations across strategies within
    each path (variance reduction). Fill draws are strategy-specific.

    Parameters
    ----------
    params : ASParams
        Simulation parameters.
    branch : str
        'table_faithful' or 'formula_faithful'.
    strategies : list of str, optional
        Strategies to simulate. Defaults to ['inventory', 'symmetric'].

    Returns
    -------
    Tuple[pd.DataFrame, Dict]
        - path_df: DataFrame with one row per path, columns:
            gamma, strategy, branch, path_id, profit, final_q
        - traces: dict mapping (gamma, strategy) -> trace DataFrame for the
            first path (used for plotting).
    """
    if strategies is None:
        strategies = ["inventory", "symmetric"]

    base_rng = np.random.default_rng(params.seed)
    logger.info("Running experiment branch=%s seed=%d", branch, params.seed)

    rows: List[Dict] = []
    traces: Dict[Tuple[float, str], pd.DataFrame] = {}

    for gamma in params.gammas:
        # Pre-draw all price innovations for this gamma (shared across strategies)
        price_rng = np.random.default_rng(base_rng.integers(0, 2**31))
        # Shape: (n_paths, n_steps), values in {-1, +1}
        raw = price_rng.integers(0, 2, size=(params.n_paths, params.n_steps))
        price_innovations_all = np.where(raw == 1, 1.0, -1.0)

        for strategy in strategies:
            fill_rng = np.random.default_rng(base_rng.integers(0, 2**31))

            for path_id in range(params.n_paths):
                record = path_id == 0  # record trace only for first path
                profit, final_q, trace_df = run_path(
                    params=params,
                    gamma=gamma,
                    strategy=strategy,
                    branch=branch,
                    price_innovations=price_innovations_all[path_id],
                    fill_rng=fill_rng,
                    record_trace=record,
                )
                rows.append(
                    {
                        "gamma": gamma,
                        "strategy": strategy,
                        "branch": branch,
                        "path_id": path_id,
                        "profit": profit,
                        "final_q": final_q,
                    }
                )
                if record and trace_df is not None:
                    traces[(gamma, strategy)] = trace_df

        logger.info("  gamma=%.3f done (%d paths x %d strategies)", gamma, params.n_paths, len(strategies))

    path_df = pd.DataFrame(rows)
    return path_df, traces


def summarize_results(
    path_df: pd.DataFrame,
    params: ASParams,
    branch: str,
) -> List[SimResult]:
    """
    Aggregate path-level results into SimResult objects.

    Parameters
    ----------
    path_df : pd.DataFrame
        Output of run_experiment, with columns gamma, strategy, branch, profit, final_q.
    params : ASParams
        Simulation parameters (used to compute spread display values).
    branch : str
        'table_faithful' or 'formula_faithful'.

    Returns
    -------
    List[SimResult]
        One SimResult per (gamma, strategy) combination.
    """
    from .strategies import compute_spread

    results: List[SimResult] = []
    for gamma in params.gammas:
        # Spread display: constant for table_faithful; initial spread (tau=T) for formula_faithful
        spread_display = compute_spread(gamma, params.sigma, params.T, params.k, branch)

        for strategy in ["inventory", "symmetric"]:
            mask = (path_df["gamma"] == gamma) & (path_df["strategy"] == strategy)
            subset = path_df.loc[mask]
            if subset.empty:
                continue
            results.append(
                SimResult(
                    gamma=gamma,
                    strategy=strategy,
                    branch=branch,
                    spread_display=spread_display,
                    mean_profit=float(subset["profit"].mean()),
                    std_profit=float(subset["profit"].std(ddof=1)),
                    mean_final_q=float(subset["final_q"].mean()),
                    std_final_q=float(subset["final_q"].std(ddof=1)),
                    n_paths=len(subset),
                )
            )
    return results
