"""
Unit tests for src/avellaneda_stoikov/strategies.py.

Tests cover:
  - Liquidity adjustment c(gamma,k) formula and limiting behavior
  - Reservation price formula and properties
  - Spread computation for both branches
  - Quote computation for both strategies and branches
  - Fill intensity computation
  - Edge cases and mathematical properties
"""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.avellaneda_stoikov.strategies import (
    liquidity_adjustment,
    reservation_price,
    compute_spread,
    compute_quotes,
    fill_intensities,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def standard_params():
    """Standard paper parameters."""
    return {"sigma": 2.0, "T": 1.0, "A": 140.0, "k": 1.5}


# ---------------------------------------------------------------------------
# Tests: liquidity_adjustment
# ---------------------------------------------------------------------------

class TestLiquidityAdjustment:
    """Tests for c(gamma, k) = (1/gamma) * ln(1 + gamma/k)."""

    def test_published_spread_gamma_0p1(self):
        """gamma=0.1 should give spread ~1.29 (paper Table 1)."""
        c = liquidity_adjustment(0.1, 1.5)
        spread = 2.0 * c
        assert abs(spread - 1.29) < 0.01, f"Expected ~1.29, got {spread:.6f}"

    def test_published_spread_gamma_0p01(self):
        """gamma=0.01 should give spread ~1.33 (paper Table 1)."""
        c = liquidity_adjustment(0.01, 1.5)
        spread = 2.0 * c
        assert abs(spread - 1.33) < 0.01, f"Expected ~1.33, got {spread:.6f}"

    def test_published_spread_gamma_0p5(self):
        """gamma=0.5 should give spread ~1.15 (paper Table 1)."""
        c = liquidity_adjustment(0.5, 1.5)
        spread = 2.0 * c
        assert abs(spread - 1.15) < 0.01, f"Expected ~1.15, got {spread:.6f}"

    def test_positivity(self):
        """c(gamma,k) must be positive for all valid gamma, k."""
        for gamma in [0.001, 0.01, 0.1, 0.5, 1.0, 5.0]:
            for k in [0.5, 1.0, 1.5, 2.0]:
                c = liquidity_adjustment(gamma, k)
                assert c > 0, f"c({gamma},{k}) = {c} is not positive"

    def test_limit_gamma_to_zero(self):
        """As gamma -> 0, c(gamma,k) -> 1/k."""
        k = 1.5
        c_small = liquidity_adjustment(1e-8, k)
        limit = 1.0 / k
        assert abs(c_small - limit) / limit < 1e-5, (
            f"c(1e-8, {k}) = {c_small:.8f}, expected ~{limit:.8f}"
        )

    def test_exact_formula(self):
        """Verify exact formula: c = log(1 + gamma/k) / gamma."""
        gamma, k = 0.1, 1.5
        expected = math.log(1.0 + gamma / k) / gamma
        computed = liquidity_adjustment(gamma, k)
        assert abs(computed - expected) < 1e-15

    def test_invalid_gamma_raises(self):
        """Negative or zero gamma should raise AssertionError."""
        with pytest.raises(AssertionError):
            liquidity_adjustment(-0.1, 1.5)
        with pytest.raises(AssertionError):
            liquidity_adjustment(0.0, 1.5)

    def test_invalid_k_raises(self):
        """Negative or zero k should raise AssertionError."""
        with pytest.raises(AssertionError):
            liquidity_adjustment(0.1, -1.5)
        with pytest.raises(AssertionError):
            liquidity_adjustment(0.1, 0.0)

    def test_decreasing_in_gamma_for_fixed_k(self):
        """c(gamma,k) should decrease as gamma increases (for fixed k)."""
        k = 1.5
        gammas = [0.01, 0.1, 0.5, 1.0]
        c_vals = [liquidity_adjustment(g, k) for g in gammas]
        for i in range(len(c_vals) - 1):
            assert c_vals[i] > c_vals[i + 1], (
                f"c not decreasing: c({gammas[i]},{k})={c_vals[i]:.4f} <= c({gammas[i+1]},{k})={c_vals[i+1]:.4f}"
            )


# ---------------------------------------------------------------------------
# Tests: reservation_price
# ---------------------------------------------------------------------------

class TestReservationPrice:
    """Tests for r_t = S_t - q_t * gamma * sigma^2 * (T - t)."""

    def test_q_zero_equals_mid_price(self):
        """When q=0, reservation price must equal mid-price."""
        for s in [50.0, 100.0, 150.0]:
            for gamma in [0.01, 0.1, 0.5]:
                r = reservation_price(s, 0, gamma, 2.0, 0.5)
                assert abs(r - s) < 1e-12, f"r({s},0,...) = {r} != {s}"

    def test_positive_inventory_below_mid(self):
        """Positive inventory should shift reservation price below mid-price."""
        r = reservation_price(100.0, 3, 0.1, 2.0, 0.5)
        assert r < 100.0, f"r = {r} should be < 100.0 for q=3"

    def test_negative_inventory_above_mid(self):
        """Negative inventory should shift reservation price above mid-price."""
        r = reservation_price(100.0, -3, 0.1, 2.0, 0.5)
        assert r > 100.0, f"r = {r} should be > 100.0 for q=-3"

    def test_tau_zero_equals_mid_price(self):
        """At maturity (tau=0), reservation price must equal mid-price."""
        for q in [-5, 0, 5]:
            r = reservation_price(100.0, q, 0.1, 2.0, 0.0)
            assert abs(r - 100.0) < 1e-12, f"r(tau=0, q={q}) = {r} != 100.0"

    def test_linear_in_q(self):
        """Reservation price should be linear in q with slope -gamma*sigma^2*tau."""
        s, gamma, sigma, tau = 100.0, 0.1, 2.0, 0.5
        expected_slope = -gamma * sigma ** 2 * tau
        r0 = reservation_price(s, 0, gamma, sigma, tau)
        r1 = reservation_price(s, 1, gamma, sigma, tau)
        r2 = reservation_price(s, 2, gamma, sigma, tau)
        assert abs((r1 - r0) - expected_slope) < 1e-10
        assert abs((r2 - r1) - expected_slope) < 1e-10

    def test_exact_formula(self):
        """Verify exact formula value."""
        s, q, gamma, sigma, tau = 100.0, 2.0, 0.1, 2.0, 0.5
        expected = s - q * gamma * sigma ** 2 * tau
        computed = reservation_price(s, q, gamma, sigma, tau)
        assert abs(computed - expected) < 1e-12


# ---------------------------------------------------------------------------
# Tests: compute_spread
# ---------------------------------------------------------------------------

class TestComputeSpread:
    """Tests for spread computation in both branches."""

    def test_table_faithful_constant(self):
        """Table-faithful spread should be constant (independent of tau)."""
        gamma, sigma, k = 0.1, 2.0, 1.5
        spreads = [compute_spread(gamma, sigma, tau, k, "table_faithful") for tau in [0.0, 0.5, 1.0]]
        assert abs(spreads[0] - spreads[1]) < 1e-12
        assert abs(spreads[1] - spreads[2]) < 1e-12

    def test_table_faithful_equals_2c(self):
        """Table-faithful spread should equal 2*c(gamma,k)."""
        gamma, k = 0.1, 1.5
        c = liquidity_adjustment(gamma, k)
        spread = compute_spread(gamma, 2.0, 0.5, k, "table_faithful")
        assert abs(spread - 2.0 * c) < 1e-12

    def test_formula_faithful_decreasing_in_t(self):
        """Formula-faithful spread should decrease as t increases (tau decreases)."""
        gamma, sigma, k = 0.1, 2.0, 1.5
        tau_vals = [1.0, 0.75, 0.5, 0.25, 0.0]
        spreads = [compute_spread(gamma, sigma, tau, k, "formula_faithful") for tau in tau_vals]
        for i in range(len(spreads) - 1):
            assert spreads[i] >= spreads[i + 1], (
                f"Spread not decreasing: psi(tau={tau_vals[i]})={spreads[i]:.4f} < psi(tau={tau_vals[i+1]})={spreads[i+1]:.4f}"
            )

    def test_formula_faithful_at_tau_zero_equals_table(self):
        """At tau=0, formula-faithful spread should equal table-faithful spread."""
        for gamma in [0.01, 0.1, 0.5]:
            formula = compute_spread(gamma, 2.0, 0.0, 1.5, "formula_faithful")
            table = compute_spread(gamma, 2.0, 0.0, 1.5, "table_faithful")
            assert abs(formula - table) < 1e-12, (
                f"gamma={gamma}: formula={formula:.6f} != table={table:.6f} at tau=0"
            )

    def test_formula_faithful_extra_term(self):
        """Formula-faithful spread at tau=T should exceed table-faithful by gamma*sigma^2*T."""
        gamma, sigma, T, k = 0.1, 2.0, 1.0, 1.5
        formula = compute_spread(gamma, sigma, T, k, "formula_faithful")
        table = compute_spread(gamma, sigma, T, k, "table_faithful")
        extra = gamma * sigma ** 2 * T
        assert abs(formula - table - extra) < 1e-12

    def test_invalid_branch_raises(self):
        """Unknown branch should raise ValueError."""
        with pytest.raises(ValueError):
            compute_spread(0.1, 2.0, 0.5, 1.5, "unknown_branch")

    def test_spread_positive(self):
        """Spread should always be positive."""
        for gamma in [0.01, 0.1, 0.5]:
            for tau in [0.0, 0.5, 1.0]:
                for branch in ["table_faithful", "formula_faithful"]:
                    spread = compute_spread(gamma, 2.0, tau, 1.5, branch)
                    assert spread > 0, f"Spread={spread} not positive for gamma={gamma}, tau={tau}, branch={branch}"


# ---------------------------------------------------------------------------
# Tests: compute_quotes
# ---------------------------------------------------------------------------

class TestComputeQuotes:
    """Tests for quote computation."""

    def test_symmetric_equidistant_from_mid(self):
        """Symmetric strategy: ask and bid should be equidistant from mid-price."""
        for branch in ["table_faithful", "formula_faithful"]:
            for gamma in [0.01, 0.1, 0.5]:
                p_ask, p_bid, delta_ask, delta_bid, psi = compute_quotes(
                    S=100.0, q=5.0, gamma=gamma, sigma=2.0, tau=0.5,
                    k=1.5, strategy="symmetric", branch=branch,
                )
                assert abs(delta_ask - delta_bid) < 1e-12, (
                    f"Symmetric: delta_ask={delta_ask:.6f} != delta_bid={delta_bid:.6f}"
                )

    def test_symmetric_centered_on_mid(self):
        """Symmetric strategy: midpoint of quotes should equal mid-price."""
        p_ask, p_bid, delta_ask, delta_bid, psi = compute_quotes(
            S=100.0, q=3.0, gamma=0.1, sigma=2.0, tau=0.5,
            k=1.5, strategy="symmetric", branch="table_faithful",
        )
        midpoint = (p_ask + p_bid) / 2.0
        assert abs(midpoint - 100.0) < 1e-12, f"Symmetric midpoint={midpoint} != 100.0"

    def test_inventory_centered_on_reservation_price(self):
        """Inventory strategy: midpoint of quotes should equal reservation price."""
        S, q, gamma, sigma, tau, k = 100.0, 3.0, 0.1, 2.0, 0.5, 1.5
        p_ask, p_bid, delta_ask, delta_bid, psi = compute_quotes(
            S=S, q=q, gamma=gamma, sigma=sigma, tau=tau,
            k=k, strategy="inventory", branch="table_faithful",
        )
        r = reservation_price(S, q, gamma, sigma, tau)
        midpoint = (p_ask + p_bid) / 2.0
        assert abs(midpoint - r) < 1e-12, f"Inventory midpoint={midpoint} != r={r}"

    def test_inventory_q0_equals_symmetric(self):
        """When q=0, inventory strategy should equal symmetric strategy."""
        for branch in ["table_faithful", "formula_faithful"]:
            inv = compute_quotes(100.0, 0.0, 0.1, 2.0, 0.5, 1.5, "inventory", branch)
            sym = compute_quotes(100.0, 0.0, 0.1, 2.0, 0.5, 1.5, "symmetric", branch)
            assert abs(inv[0] - sym[0]) < 1e-12, f"p_ask differs at q=0: inv={inv[0]}, sym={sym[0]}"
            assert abs(inv[1] - sym[1]) < 1e-12, f"p_bid differs at q=0: inv={inv[1]}, sym={sym[1]}"

    def test_ask_above_bid(self):
        """Ask price should always be above bid price."""
        for strategy in ["inventory", "symmetric"]:
            for branch in ["table_faithful", "formula_faithful"]:
                for q in [-5, 0, 5]:
                    p_ask, p_bid, _, _, _ = compute_quotes(
                        100.0, q, 0.1, 2.0, 0.5, 1.5, strategy, branch
                    )
                    assert p_ask > p_bid, f"p_ask={p_ask} <= p_bid={p_bid} for q={q}"

    def test_positive_inventory_shifts_ask_down(self):
        """Positive inventory should shift ask quote below symmetric ask."""
        S, gamma, sigma, tau, k = 100.0, 0.1, 2.0, 0.5, 1.5
        inv_ask, _, _, _, _ = compute_quotes(S, 3.0, gamma, sigma, tau, k, "inventory", "table_faithful")
        sym_ask, _, _, _, _ = compute_quotes(S, 3.0, gamma, sigma, tau, k, "symmetric", "table_faithful")
        assert inv_ask < sym_ask, f"inv_ask={inv_ask} should be < sym_ask={sym_ask} for q=3"

    def test_invalid_strategy_raises(self):
        """Unknown strategy should raise ValueError."""
        with pytest.raises(ValueError):
            compute_quotes(100.0, 0.0, 0.1, 2.0, 0.5, 1.5, "unknown", "table_faithful")

    def test_spread_equals_ask_minus_bid(self):
        """Spread should equal p_ask - p_bid."""
        for strategy in ["inventory", "symmetric"]:
            for branch in ["table_faithful", "formula_faithful"]:
                p_ask, p_bid, _, _, psi = compute_quotes(
                    100.0, 2.0, 0.1, 2.0, 0.5, 1.5, strategy, branch
                )
                assert abs((p_ask - p_bid) - psi) < 1e-12, (
                    f"p_ask - p_bid = {p_ask - p_bid:.6f} != psi = {psi:.6f}"
                )


# ---------------------------------------------------------------------------
# Tests: fill_intensities
# ---------------------------------------------------------------------------

class TestFillIntensities:
    """Tests for fill intensity computation."""

    def test_positive_intensities(self):
        """Fill intensities should always be positive."""
        lam_ask, lam_bid = fill_intensities(0.5, 0.5, 140.0, 1.5)
        assert lam_ask > 0
        assert lam_bid > 0

    def test_symmetric_equal_intensities(self):
        """Equal distances should give equal intensities."""
        lam_ask, lam_bid = fill_intensities(0.5, 0.5, 140.0, 1.5)
        assert abs(lam_ask - lam_bid) < 1e-12

    def test_larger_distance_lower_intensity(self):
        """Larger quote distance should give lower fill intensity."""
        lam_ask_near, _ = fill_intensities(0.3, 0.5, 140.0, 1.5)
        lam_ask_far, _ = fill_intensities(0.8, 0.5, 140.0, 1.5)
        assert lam_ask_near > lam_ask_far

    def test_zero_distance_equals_A(self):
        """At delta=0, intensity should equal A."""
        lam_ask, lam_bid = fill_intensities(0.0, 0.0, 140.0, 1.5)
        assert abs(lam_ask - 140.0) < 1e-10
        assert abs(lam_bid - 140.0) < 1e-10

    def test_negative_delta_increases_intensity(self):
        """Negative delta (quote inside mid-price) should increase intensity above A."""
        lam_ask, _ = fill_intensities(-0.5, 0.5, 140.0, 1.5)
        assert lam_ask > 140.0, f"lam_ask={lam_ask} should be > A=140 for negative delta"

    def test_exponential_formula(self):
        """Verify exact exponential formula: lambda = A * exp(-k * delta)."""
        A, k, delta = 140.0, 1.5, 0.6
        expected = A * math.exp(-k * delta)
        lam_ask, _ = fill_intensities(delta, 0.5, A, k)
        assert abs(lam_ask - expected) < 1e-10
