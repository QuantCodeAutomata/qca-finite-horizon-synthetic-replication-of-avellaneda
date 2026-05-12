"""
Parameter containers for the Avellaneda-Stoikov finite-horizon market-making model.

Reference: Avellaneda & Stoikov (2008), "High-frequency trading in a limit order book".
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class ASParams:
    """
    Parameters for the Avellaneda-Stoikov synthetic market-making simulation.

    Attributes
    ----------
    S0 : float
        Initial mid-price.
    T : float
        Trading horizon (in years or normalised time units).
    sigma : float
        Mid-price volatility (arithmetic Brownian motion).
    dt : float
        Discrete time step.
    q0 : int
        Initial inventory.
    X0 : float
        Initial cash.
    A : float
        Baseline execution intensity (Poisson arrival rate at zero distance).
    k : float
        Exponential decay parameter for fill intensity lambda(delta)=A*exp(-k*delta).
    gammas : List[float]
        Risk-aversion coefficients to sweep over.
    n_paths : int
        Number of Monte Carlo paths per (gamma, strategy) pair.
    seed : int
        Base random seed for reproducibility.
    """

    S0: float = 100.0
    T: float = 1.0
    sigma: float = 2.0
    dt: float = 0.005
    q0: int = 0
    X0: float = 0.0
    A: float = 140.0
    k: float = 1.5
    gammas: List[float] = field(default_factory=lambda: [0.1, 0.01, 0.5])
    n_paths: int = 1000
    seed: int = 42

    def __post_init__(self) -> None:
        assert self.dt > 0, "dt must be positive"
        assert self.T > 0, "T must be positive"
        assert self.sigma > 0, "sigma must be positive"
        assert self.A > 0, "A must be positive"
        assert self.k > 0, "k must be positive"
        assert self.n_paths > 0, "n_paths must be positive"

    @property
    def n_steps(self) -> int:
        """Number of discrete time steps N = T / dt."""
        return round(self.T / self.dt)


@dataclass
class SimResult:
    """
    Aggregated results for one (gamma, strategy, branch) combination.

    Attributes
    ----------
    gamma : float
        Risk-aversion coefficient.
    strategy : str
        Strategy name: 'inventory' or 'symmetric'.
    branch : str
        Spread branch: 'table_faithful' or 'formula_faithful'.
    spread_display : float
        Spread value used for display (constant for table_faithful; initial spread for formula_faithful).
    mean_profit : float
        Mean terminal mark-to-market profit across paths.
    std_profit : float
        Standard deviation of terminal profit across paths.
    mean_final_q : float
        Mean terminal inventory across paths.
    std_final_q : float
        Standard deviation of terminal inventory across paths.
    n_paths : int
        Number of simulated paths.
    """

    gamma: float
    strategy: str
    branch: str
    spread_display: float
    mean_profit: float
    std_profit: float
    mean_final_q: float
    std_final_q: float
    n_paths: int
