"""
Unit tests for src/avellaneda_stoikov/params.py.

Tests cover:
  - ASParams dataclass validation
  - n_steps property
  - SimResult dataclass
  - Edge cases
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.avellaneda_stoikov.params import ASParams, SimResult


class TestASParams:
    """Tests for ASParams dataclass."""

    def test_default_params(self):
        """Default parameters should match paper values."""
        p = ASParams()
        assert p.S0 == 100.0
        assert p.T == 1.0
        assert p.sigma == 2.0
        assert p.dt == 0.005
        assert p.q0 == 0
        assert p.X0 == 0.0
        assert p.A == 140.0
        assert p.k == 1.5
        assert p.n_paths == 1000
        assert p.seed == 42

    def test_n_steps_property(self):
        """n_steps should equal T/dt."""
        p = ASParams(T=1.0, dt=0.005)
        assert p.n_steps == 200

    def test_n_steps_custom(self):
        """n_steps should work for custom T and dt."""
        p = ASParams(T=2.0, dt=0.01)
        assert p.n_steps == 200

    def test_invalid_dt_raises(self):
        """Non-positive dt should raise AssertionError."""
        with pytest.raises(AssertionError):
            ASParams(dt=0.0)
        with pytest.raises(AssertionError):
            ASParams(dt=-0.001)

    def test_invalid_T_raises(self):
        """Non-positive T should raise AssertionError."""
        with pytest.raises(AssertionError):
            ASParams(T=0.0)
        with pytest.raises(AssertionError):
            ASParams(T=-1.0)

    def test_invalid_sigma_raises(self):
        """Non-positive sigma should raise AssertionError."""
        with pytest.raises(AssertionError):
            ASParams(sigma=0.0)
        with pytest.raises(AssertionError):
            ASParams(sigma=-1.0)

    def test_invalid_A_raises(self):
        """Non-positive A should raise AssertionError."""
        with pytest.raises(AssertionError):
            ASParams(A=0.0)

    def test_invalid_k_raises(self):
        """Non-positive k should raise AssertionError."""
        with pytest.raises(AssertionError):
            ASParams(k=0.0)

    def test_invalid_n_paths_raises(self):
        """Non-positive n_paths should raise AssertionError."""
        with pytest.raises(AssertionError):
            ASParams(n_paths=0)

    def test_custom_gammas(self):
        """Custom gamma list should be stored correctly."""
        p = ASParams(gammas=[0.1, 0.5])
        assert p.gammas == [0.1, 0.5]

    def test_paper_n_steps(self):
        """Paper parameters should give exactly 200 steps."""
        p = ASParams(T=1.0, dt=0.005)
        assert p.n_steps == 200


class TestSimResult:
    """Tests for SimResult dataclass."""

    def test_creation(self):
        """SimResult should be creatable with all fields."""
        r = SimResult(
            gamma=0.1,
            strategy="inventory",
            branch="table_faithful",
            spread_display=1.29,
            mean_profit=62.94,
            std_profit=5.89,
            mean_final_q=0.10,
            std_final_q=2.80,
            n_paths=1000,
        )
        assert r.gamma == 0.1
        assert r.strategy == "inventory"
        assert r.branch == "table_faithful"
        assert r.spread_display == 1.29
        assert r.mean_profit == 62.94
        assert r.std_profit == 5.89
        assert r.mean_final_q == 0.10
        assert r.std_final_q == 2.80
        assert r.n_paths == 1000
