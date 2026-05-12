"""
Unit tests for the analytical verification experiment (exp_3).

Tests verify:
  - Inactive-trader utility formula
  - Reservation price derivation
  - Limiting properties
  - Liquidity adjustment
  - Spread inconsistency documentation
  - Theta-difference relations
  - Gamma -> 0 convergence
  - Numerical grid validation

These tests are deterministic and do not require Monte Carlo simulation.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.avellaneda_stoikov.strategies import (
    liquidity_adjustment,
    reservation_price,
    compute_spread,
)


# ---------------------------------------------------------------------------
# Standard parameters
# ---------------------------------------------------------------------------

SIGMA = 2.0
T = 1.0
K = 1.5
GAMMAS = [0.01, 0.1, 0.5]


# ---------------------------------------------------------------------------
# Tests: inactive-trader utility
# ---------------------------------------------------------------------------

class TestInactiveTraderUtility:
    """Tests for the inactive-trader utility formula."""

    def _utility(self, x, s, q, t, gamma, sigma, T):
        """Analytical inactive-trader utility."""
        tau = T - t
        return (
            -math.exp(-gamma * x)
            * math.exp(-gamma * q * s)
            * math.exp(0.5 * gamma ** 2 * q ** 2 * sigma ** 2 * tau)
        )

    def test_utility_negative(self):
        """Utility should always be negative (exponential utility)."""
        u = self._utility(0.0, 100.0, 2.0, 0.3, 0.1, 2.0, 1.0)
        assert u < 0

    def test_utility_increases_with_cash(self):
        """Higher cash should give higher (less negative) utility."""
        u1 = self._utility(0.0, 100.0, 0.0, 0.0, 0.1, 2.0, 1.0)
        u2 = self._utility(10.0, 100.0, 0.0, 0.0, 0.1, 2.0, 1.0)
        assert u2 > u1

    def test_utility_at_maturity(self):
        """At maturity (t=T), utility should equal -exp(-gamma*(x+q*s))."""
        x, s, q, gamma = 0.0, 100.0, 2.0, 0.1
        u = self._utility(x, s, q, T, gamma, SIGMA, T)
        expected = -math.exp(-gamma * (x + q * s))
        assert abs(u - expected) < 1e-12

    def test_utility_q_zero_simplifies(self):
        """With q=0, utility should equal -exp(-gamma*x)."""
        x, gamma = 5.0, 0.1
        u = self._utility(x, 100.0, 0.0, 0.5, gamma, SIGMA, T)
        expected = -math.exp(-gamma * x)
        assert abs(u - expected) < 1e-12

    def test_utility_mc_consistency(self):
        """Analytical utility should match Monte Carlo estimate within 1%."""
        rng = np.random.default_rng(42)
        n_mc = 200_000
        x_val, s_val, q_val, t_val = 0.0, 100.0, 2.0, 0.3
        gamma_val, sigma_val, T_val = 0.1, 2.0, 1.0
        tau_val = T_val - t_val

        S_T_samples = s_val + sigma_val * math.sqrt(tau_val) * rng.standard_normal(n_mc)
        mc_estimate = np.mean(-np.exp(-gamma_val * (x_val + q_val * S_T_samples)))
        analytical = self._utility(x_val, s_val, q_val, t_val, gamma_val, sigma_val, T_val)

        rel_error = abs(mc_estimate - analytical) / abs(analytical)
        assert rel_error < 0.01, f"MC estimate {mc_estimate:.6f} vs analytical {analytical:.6f}, rel_err={rel_error:.4f}"


# ---------------------------------------------------------------------------
# Tests: reservation price derivation
# ---------------------------------------------------------------------------

class TestReservationPriceDerivation:
    """Tests verifying the reservation price derivation from indifference conditions."""

    def _phi(self, q, s, gamma, sigma, tau):
        """Helper: phi(q) = exp(-gamma*q*s) * exp(gamma^2*q^2*sigma^2*tau/2)."""
        return (
            math.exp(-gamma * q * s)
            * math.exp(0.5 * gamma ** 2 * q ** 2 * sigma ** 2 * tau)
        )

    def _r_ask_from_phi(self, q, s, gamma, sigma, tau):
        """
        r^a from indifference: v(x+r^a, s, q-1, t) = v(x, s, q, t).
        Solving: exp(-gamma*r^a)*phi(q-1) = phi(q)
        => r^a = (log(phi(q-1)) - log(phi(q))) / gamma
        """
        return (math.log(self._phi(q - 1, s, gamma, sigma, tau))
                - math.log(self._phi(q, s, gamma, sigma, tau))) / gamma

    def _r_bid_from_phi(self, q, s, gamma, sigma, tau):
        """
        r^b from indifference: v(x-r^b, s, q+1, t) = v(x, s, q, t).
        Solving: exp(gamma*r^b)*phi(q+1) = phi(q)
        => r^b = (log(phi(q)) - log(phi(q+1))) / gamma
        """
        return (math.log(self._phi(q, s, gamma, sigma, tau))
                - math.log(self._phi(q + 1, s, gamma, sigma, tau))) / gamma

    def test_r_ask_formula(self):
        """r^a should equal s + (1-2q)*gamma*sigma^2*tau/2."""
        for gamma in GAMMAS:
            for q in [-2, 0, 3]:
                for tau in [0.1, 0.5, 1.0]:
                    s = 100.0
                    r_ask_phi = self._r_ask_from_phi(q, s, gamma, SIGMA, tau)
                    r_ask_expected = s + (1 - 2 * q) * gamma * SIGMA ** 2 * tau / 2
                    assert abs(r_ask_phi - r_ask_expected) < 1e-8, (
                        f"gamma={gamma}, q={q}, tau={tau}: r_ask={r_ask_phi:.6f} != {r_ask_expected:.6f}"
                    )

    def test_r_bid_formula(self):
        """r^b should equal s + (-1-2q)*gamma*sigma^2*tau/2."""
        for gamma in GAMMAS:
            for q in [-2, 0, 3]:
                for tau in [0.1, 0.5, 1.0]:
                    s = 100.0
                    r_bid_phi = self._r_bid_from_phi(q, s, gamma, SIGMA, tau)
                    r_bid_expected = s + (-1 - 2 * q) * gamma * SIGMA ** 2 * tau / 2
                    assert abs(r_bid_phi - r_bid_expected) < 1e-8, (
                        f"gamma={gamma}, q={q}, tau={tau}: r_bid={r_bid_phi:.6f} != {r_bid_expected:.6f}"
                    )

    def test_average_reservation_price(self):
        """Average (r^a + r^b)/2 should equal s - q*gamma*sigma^2*tau."""
        for gamma in GAMMAS:
            for q in [-3, 0, 4]:
                for tau in [0.1, 0.5, 1.0]:
                    s = 100.0
                    r_ask = self._r_ask_from_phi(q, s, gamma, SIGMA, tau)
                    r_bid = self._r_bid_from_phi(q, s, gamma, SIGMA, tau)
                    r_avg = (r_ask + r_bid) / 2.0
                    r_expected = s - q * gamma * SIGMA ** 2 * tau
                    assert abs(r_avg - r_expected) < 1e-8, (
                        f"gamma={gamma}, q={q}, tau={tau}: r_avg={r_avg:.6f} != {r_expected:.6f}"
                    )

    def test_spread_from_reservation_prices(self):
        """r^a - r^b should equal gamma*sigma^2*tau (the finite-horizon spread component)."""
        for gamma in GAMMAS:
            for q in [-2, 0, 2]:
                for tau in [0.1, 0.5, 1.0]:
                    s = 100.0
                    r_ask = self._r_ask_from_phi(q, s, gamma, SIGMA, tau)
                    r_bid = self._r_bid_from_phi(q, s, gamma, SIGMA, tau)
                    spread_from_r = r_ask - r_bid
                    expected_spread = gamma * SIGMA ** 2 * tau
                    assert abs(spread_from_r - expected_spread) < 1e-8, (
                        f"gamma={gamma}, q={q}, tau={tau}: r^a-r^b={spread_from_r:.6f} != {expected_spread:.6f}"
                    )


# ---------------------------------------------------------------------------
# Tests: theta-difference relations
# ---------------------------------------------------------------------------

class TestThetaDifferenceRelations:
    """Tests for HJB ansatz theta-difference relations."""

    def _theta(self, s, q, gamma, sigma, tau):
        """Asymptotic theta: theta(s,q,t) = q*s - 0.5*q^2*gamma*sigma^2*tau."""
        return q * s - 0.5 * q ** 2 * gamma * sigma ** 2 * tau

    def test_r_ask_as_theta_difference(self):
        """r^a = theta(q) - theta(q-1) should match direct formula."""
        for gamma in GAMMAS:
            for q in [-2, 0, 3]:
                for tau in [0.1, 0.5, 1.0]:
                    s = 100.0
                    r_ask_theta = self._theta(s, q, gamma, SIGMA, tau) - self._theta(s, q - 1, gamma, SIGMA, tau)
                    r_ask_direct = s + (1 - 2 * q) * gamma * SIGMA ** 2 * tau / 2
                    assert abs(r_ask_theta - r_ask_direct) < 1e-10

    def test_r_bid_as_theta_difference(self):
        """r^b = theta(q+1) - theta(q) should match direct formula."""
        for gamma in GAMMAS:
            for q in [-2, 0, 3]:
                for tau in [0.1, 0.5, 1.0]:
                    s = 100.0
                    r_bid_theta = self._theta(s, q + 1, gamma, SIGMA, tau) - self._theta(s, q, gamma, SIGMA, tau)
                    r_bid_direct = s + (-1 - 2 * q) * gamma * SIGMA ** 2 * tau / 2
                    assert abs(r_bid_theta - r_bid_direct) < 1e-10


# ---------------------------------------------------------------------------
# Tests: liquidity adjustment and spread
# ---------------------------------------------------------------------------

class TestLiquidityAdjustmentAnalytical:
    """Analytical tests for the liquidity adjustment."""

    def test_exact_values(self):
        """Verify exact c(gamma,k) values for paper parameters."""
        # c(0.1, 1.5) = log(1 + 0.1/1.5) / 0.1
        gamma, k = 0.1, 1.5
        expected = math.log(1.0 + gamma / k) / gamma
        computed = liquidity_adjustment(gamma, k)
        assert abs(computed - expected) < 1e-15

    def test_spread_inconsistency_documented(self):
        """
        Verify the spread inconsistency: formula-faithful spread at t=0
        exceeds table-faithful spread by gamma*sigma^2*T.
        """
        for gamma in GAMMAS:
            table = compute_spread(gamma, SIGMA, T, K, "table_faithful")
            formula_t0 = compute_spread(gamma, SIGMA, T, K, "formula_faithful")
            extra = gamma * SIGMA ** 2 * T
            assert abs(formula_t0 - table - extra) < 1e-12, (
                f"gamma={gamma}: formula_t0={formula_t0:.6f}, table={table:.6f}, extra={extra:.6f}"
            )

    def test_formula_spread_at_maturity_equals_table(self):
        """At t=T (tau=0), formula-faithful spread should equal table-faithful spread."""
        for gamma in GAMMAS:
            formula_tT = compute_spread(gamma, SIGMA, 0.0, K, "formula_faithful")
            table = compute_spread(gamma, SIGMA, 0.0, K, "table_faithful")
            assert abs(formula_tT - table) < 1e-12

    def test_c_limit_as_gamma_to_zero(self):
        """As gamma -> 0, c(gamma,k) -> 1/k."""
        k = 1.5
        c_tiny = liquidity_adjustment(1e-9, k)
        assert abs(c_tiny - 1.0 / k) / (1.0 / k) < 1e-6

    def test_published_spread_values(self):
        """Verify published spread values from paper Table 1."""
        cases = [(0.1, 1.29), (0.01, 1.33), (0.5, 1.15)]
        for gamma, expected in cases:
            c = liquidity_adjustment(gamma, K)
            spread = 2.0 * c
            assert abs(spread - expected) < 0.01, (
                f"gamma={gamma}: spread={spread:.4f}, expected ~{expected}"
            )


# ---------------------------------------------------------------------------
# Tests: numerical grid properties
# ---------------------------------------------------------------------------

class TestNumericalGridProperties:
    """Tests for numerical grid validation."""

    def test_reservation_price_linear_in_q(self):
        """Reservation price should be linear in q."""
        s, gamma, sigma, tau = 100.0, 0.1, 2.0, 0.5
        q_vals = np.arange(-5, 6)
        r_vals = np.array([reservation_price(s, q, gamma, sigma, tau) for q in q_vals])
        diffs = np.diff(r_vals)
        expected_diff = -gamma * sigma ** 2 * tau
        assert np.allclose(diffs, expected_diff, atol=1e-10), (
            f"Reservation price not linear in q: diffs={diffs}"
        )

    def test_formula_spread_linear_in_tau(self):
        """Formula-faithful spread should be linear in tau."""
        gamma, sigma, k = 0.1, 2.0, 1.5
        tau_vals = np.linspace(0, T, 11)
        spreads = np.array([compute_spread(gamma, sigma, tau, k, "formula_faithful") for tau in tau_vals])
        diffs = np.diff(spreads)
        expected_diff = gamma * sigma ** 2 * (tau_vals[1] - tau_vals[0])
        assert np.allclose(diffs, expected_diff, atol=1e-10), (
            f"Formula spread not linear in tau: diffs={diffs}"
        )

    def test_table_spread_constant_in_tau(self):
        """Table-faithful spread should be constant in tau."""
        gamma, sigma, k = 0.1, 2.0, 1.5
        tau_vals = np.linspace(0, T, 11)
        spreads = np.array([compute_spread(gamma, sigma, tau, k, "table_faithful") for tau in tau_vals])
        assert np.allclose(spreads, spreads[0], atol=1e-12), (
            f"Table spread not constant: {spreads}"
        )

    def test_reservation_price_monotone_in_q(self):
        """Reservation price should be strictly decreasing in q (for gamma > 0, tau > 0)."""
        s, gamma, sigma, tau = 100.0, 0.1, 2.0, 0.5
        q_vals = np.arange(-5, 6)
        r_vals = [reservation_price(s, q, gamma, sigma, tau) for q in q_vals]
        for i in range(len(r_vals) - 1):
            assert r_vals[i] > r_vals[i + 1], (
                f"r not decreasing: r(q={q_vals[i]})={r_vals[i]:.4f} <= r(q={q_vals[i+1]})={r_vals[i+1]:.4f}"
            )

    def test_spread_positive_everywhere(self):
        """Spread should be positive for all valid parameters."""
        for gamma in GAMMAS:
            for tau in np.linspace(0, T, 11):
                for branch in ["table_faithful", "formula_faithful"]:
                    spread = compute_spread(gamma, SIGMA, tau, K, branch)
                    assert spread > 0, f"Spread={spread} not positive for gamma={gamma}, tau={tau}, branch={branch}"

    def test_inventory_adjustment_vanishes_at_maturity(self):
        """Inventory adjustment q*gamma*sigma^2*tau should vanish as tau -> 0."""
        q, gamma, sigma = 5.0, 0.1, 2.0
        adj = q * gamma * sigma ** 2 * 1e-10
        assert adj < 1e-6, f"Inventory adjustment {adj} should be near zero at tau~0"

    def test_r_ask_minus_r_bid_equals_finite_horizon_term(self):
        """r^a - r^b = gamma*sigma^2*tau (independent of q and s)."""
        s = 100.0
        for gamma in GAMMAS:
            for q in [-3, 0, 3]:
                for tau in [0.1, 0.5, 1.0]:
                    r_ask = s + (1 - 2 * q) * gamma * SIGMA ** 2 * tau / 2
                    r_bid = s + (-1 - 2 * q) * gamma * SIGMA ** 2 * tau / 2
                    diff = r_ask - r_bid
                    expected = gamma * SIGMA ** 2 * tau
                    assert abs(diff - expected) < 1e-10, (
                        f"r^a - r^b = {diff:.6f} != gamma*sigma^2*tau = {expected:.6f}"
                    )
