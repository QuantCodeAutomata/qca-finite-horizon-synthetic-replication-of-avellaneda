"""
Quoting strategies for the Avellaneda-Stoikov finite-horizon market-making model.

Two branches are implemented:
  - 'table_faithful'   : constant spread psi = 2*c(gamma,k), matching published tables.
  - 'formula_faithful' : time-varying spread psi_t = gamma*sigma^2*(T-t) + 2*c(gamma,k),
                         following the paper's analytical derivation.

Two strategies are implemented for each branch:
  - 'inventory'  : quote center is the reservation price r_t = S_t - q_t*gamma*sigma^2*(T-t).
  - 'symmetric'  : quote center is the mid-price S_t (same spread, ignores inventory).

Reference: Avellaneda & Stoikov (2008), "High-frequency trading in a limit order book".
"""

import math
from typing import Tuple


# Custom — Context7 found no library equivalent (paper Eq. for c(gamma,k))
def liquidity_adjustment(gamma: float, k: float) -> float:
    """
    Compute the constant liquidity adjustment c(gamma, k).

    Derived from the first-order optimality condition for exponential fill intensity
    lambda(delta) = A * exp(-k * delta):

        c(gamma, k) = (1/gamma) * ln(1 + gamma/k)

    This is half the constant spread used in the table-faithful branch.

    Parameters
    ----------
    gamma : float
        Risk-aversion coefficient (must be > 0).
    k : float
        Exponential decay parameter for fill intensity (must be > 0).

    Returns
    -------
    float
        Liquidity adjustment c(gamma, k).
    """
    assert gamma > 0, "gamma must be positive"
    assert k > 0, "k must be positive"
    return math.log(1.0 + gamma / k) / gamma


def reservation_price(S: float, q: float, gamma: float, sigma: float, tau: float) -> float:
    """
    Compute the approximate inventory-adjusted reservation price.

    r_t = S_t - q_t * gamma * sigma^2 * (T - t)

    This is the first-order approximation from the asymptotic expansion of the
    HJB solution (paper Section 3.1).

    Parameters
    ----------
    S : float
        Current mid-price.
    q : float
        Current inventory (signed, in shares).
    gamma : float
        Risk-aversion coefficient.
    sigma : float
        Mid-price volatility.
    tau : float
        Time to maturity T - t (must be >= 0).

    Returns
    -------
    float
        Reservation price r_t.
    """
    return S - q * gamma * sigma ** 2 * tau


def compute_spread(
    gamma: float,
    sigma: float,
    tau: float,
    k: float,
    branch: str,
) -> float:
    """
    Compute the total bid-ask spread for the given branch.

    Table-faithful branch (constant spread):
        psi = 2 * c(gamma, k)

    Formula-faithful branch (time-varying spread):
        psi_t = gamma * sigma^2 * tau + 2 * c(gamma, k)

    Parameters
    ----------
    gamma : float
        Risk-aversion coefficient.
    sigma : float
        Mid-price volatility.
    tau : float
        Time to maturity T - t.
    k : float
        Exponential decay parameter.
    branch : str
        'table_faithful' or 'formula_faithful'.

    Returns
    -------
    float
        Total spread psi (or psi_t).
    """
    c = liquidity_adjustment(gamma, k)
    if branch == "table_faithful":
        return 2.0 * c
    elif branch == "formula_faithful":
        return gamma * sigma ** 2 * tau + 2.0 * c
    else:
        raise ValueError(f"Unknown branch: {branch!r}. Use 'table_faithful' or 'formula_faithful'.")


def compute_quotes(
    S: float,
    q: float,
    gamma: float,
    sigma: float,
    tau: float,
    k: float,
    strategy: str,
    branch: str,
) -> Tuple[float, float, float, float, float]:
    """
    Compute ask and bid quotes, their distances from mid-price, and the spread.

    Parameters
    ----------
    S : float
        Current mid-price.
    q : float
        Current inventory.
    gamma : float
        Risk-aversion coefficient.
    sigma : float
        Mid-price volatility.
    tau : float
        Time to maturity T - t.
    k : float
        Exponential decay parameter.
    strategy : str
        'inventory' or 'symmetric'.
    branch : str
        'table_faithful' or 'formula_faithful'.

    Returns
    -------
    Tuple[float, float, float, float, float]
        (p_ask, p_bid, delta_ask, delta_bid, spread)
        where delta_ask = p_ask - S and delta_bid = S - p_bid.
    """
    psi = compute_spread(gamma, sigma, tau, k, branch)
    half_psi = 0.5 * psi

    if strategy == "inventory":
        r = reservation_price(S, q, gamma, sigma, tau)
        p_ask = r + half_psi
        p_bid = r - half_psi
    elif strategy == "symmetric":
        p_ask = S + half_psi
        p_bid = S - half_psi
    else:
        raise ValueError(f"Unknown strategy: {strategy!r}. Use 'inventory' or 'symmetric'.")

    delta_ask = p_ask - S   # distance of ask from mid-price (positive means ask above mid)
    delta_bid = S - p_bid   # distance of bid from mid-price (positive means bid below mid)

    return p_ask, p_bid, delta_ask, delta_bid, psi


def fill_intensities(
    delta_ask: float,
    delta_bid: float,
    A: float,
    k: float,
) -> Tuple[float, float]:
    """
    Compute Poisson fill intensities for ask and bid sides.

    lambda^a(delta) = A * exp(-k * delta_ask)
    lambda^b(delta) = A * exp(-k * delta_bid)

    Note: If delta becomes negative (large inventory), lambda increases above A.
    This is the paper's model behaviour and is preserved without clipping.
    The Bernoulli probability is clipped at [0, 1] as a numerical safeguard.

    Parameters
    ----------
    delta_ask : float
        Ask quote distance from mid-price (p_ask - S).
    delta_bid : float
        Bid quote distance from mid-price (S - p_bid).
    A : float
        Baseline intensity.
    k : float
        Exponential decay parameter.

    Returns
    -------
    Tuple[float, float]
        (lambda_ask, lambda_bid) — raw Poisson intensities.
    """
    lam_ask = A * math.exp(-k * delta_ask)
    lam_bid = A * math.exp(-k * delta_bid)
    return lam_ask, lam_bid
