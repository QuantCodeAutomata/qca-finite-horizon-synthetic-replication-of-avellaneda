"""
Unit tests for src/avellaneda_stoikov/simulator.py.

Tests cover:
  - Single path simulation correctness
  - Terminal profit computation
  - Experiment aggregation
  - Result summarization
  - Edge cases (zero inventory, extreme gamma)
  - Reproducibility with fixed seed
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.avellaneda_stoikov.params import ASParams
from src.avellaneda_stoikov.simulator import run_path, run_experiment, summarize_results


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def minimal_params():
    """Minimal parameters for fast tests."""
    return ASParams(
        S0=100.0, T=1.0, sigma=2.0, dt=0.005,
        q0=0, X0=0.0, A=140.0, k=1.5,
        gammas=[0.1], n_paths=10, seed=42,
    )


@pytest.fixture
def standard_params():
    """Standard paper parameters with reduced paths for speed."""
    return ASParams(
        S0=100.0, T=1.0, sigma=2.0, dt=0.005,
        q0=0, X0=0.0, A=140.0, k=1.5,
        gammas=[0.1, 0.5], n_paths=50, seed=42,
    )


@pytest.fixture
def price_innovations(minimal_params):
    """Pre-drawn price innovations for testing."""
    rng = np.random.default_rng(0)
    raw = rng.integers(0, 2, size=minimal_params.n_steps)
    return np.where(raw == 1, 1.0, -1.0)


# ---------------------------------------------------------------------------
# Tests: run_path
# ---------------------------------------------------------------------------

class TestRunPath:
    """Tests for single-path simulation."""

    def test_returns_three_values(self, minimal_params, price_innovations):
        """run_path should return (profit, final_q, trace_or_None)."""
        rng = np.random.default_rng(1)
        result = run_path(minimal_params, 0.1, "inventory", "table_faithful",
                          price_innovations, rng, record_trace=False)
        assert len(result) == 3

    def test_profit_is_float(self, minimal_params, price_innovations):
        """Terminal profit should be a float."""
        rng = np.random.default_rng(1)
        profit, final_q, _ = run_path(minimal_params, 0.1, "inventory", "table_faithful",
                                       price_innovations, rng)
        assert isinstance(profit, float)

    def test_final_q_is_float(self, minimal_params, price_innovations):
        """Terminal inventory should be a float."""
        rng = np.random.default_rng(1)
        _, final_q, _ = run_path(minimal_params, 0.1, "inventory", "table_faithful",
                                  price_innovations, rng)
        assert isinstance(final_q, float)

    def test_trace_none_when_not_recorded(self, minimal_params, price_innovations):
        """Trace should be None when record_trace=False."""
        rng = np.random.default_rng(1)
        _, _, trace = run_path(minimal_params, 0.1, "inventory", "table_faithful",
                               price_innovations, rng, record_trace=False)
        assert trace is None

    def test_trace_dataframe_when_recorded(self, minimal_params, price_innovations):
        """Trace should be a DataFrame when record_trace=True."""
        rng = np.random.default_rng(1)
        _, _, trace = run_path(minimal_params, 0.1, "inventory", "table_faithful",
                               price_innovations, rng, record_trace=True)
        assert isinstance(trace, pd.DataFrame)
        assert len(trace) == minimal_params.n_steps

    def test_trace_has_required_columns(self, minimal_params, price_innovations):
        """Trace DataFrame should have required columns."""
        rng = np.random.default_rng(1)
        _, _, trace = run_path(minimal_params, 0.1, "inventory", "table_faithful",
                               price_innovations, rng, record_trace=True)
        required_cols = ["step", "t", "S", "q", "X", "p_ask", "p_bid",
                         "delta_ask", "delta_bid", "psi", "lam_ask", "lam_bid",
                         "ask_fill", "bid_fill"]
        for col in required_cols:
            assert col in trace.columns, f"Missing column: {col}"

    def test_terminal_profit_formula(self, minimal_params, price_innovations):
        """Terminal profit should equal X_T + q_T * S_T."""
        rng = np.random.default_rng(1)
        profit, final_q, trace = run_path(minimal_params, 0.1, "inventory", "table_faithful",
                                           price_innovations, rng, record_trace=True)
        # Last row of trace has the state after the last step
        last_row = trace.iloc[-1]
        expected_profit = last_row["X"] + last_row["q"] * last_row["S"]
        assert abs(profit - expected_profit) < 1e-10, (
            f"profit={profit:.6f} != X+q*S={expected_profit:.6f}"
        )

    def test_reproducibility_same_seed(self, minimal_params, price_innovations):
        """Same seed should produce identical results."""
        rng1 = np.random.default_rng(99)
        rng2 = np.random.default_rng(99)
        profit1, q1, _ = run_path(minimal_params, 0.1, "inventory", "table_faithful",
                                   price_innovations, rng1)
        profit2, q2, _ = run_path(minimal_params, 0.1, "inventory", "table_faithful",
                                   price_innovations, rng2)
        assert profit1 == profit2
        assert q1 == q2

    def test_both_strategies_run(self, minimal_params, price_innovations):
        """Both inventory and symmetric strategies should run without error."""
        for strategy in ["inventory", "symmetric"]:
            rng = np.random.default_rng(1)
            profit, final_q, _ = run_path(minimal_params, 0.1, strategy, "table_faithful",
                                           price_innovations, rng)
            assert math.isfinite(profit)
            assert math.isfinite(final_q)

    def test_both_branches_run(self, minimal_params, price_innovations):
        """Both table_faithful and formula_faithful branches should run without error."""
        for branch in ["table_faithful", "formula_faithful"]:
            rng = np.random.default_rng(1)
            profit, final_q, _ = run_path(minimal_params, 0.1, "inventory", branch,
                                           price_innovations, rng)
            assert math.isfinite(profit)
            assert math.isfinite(final_q)

    def test_all_gammas_run(self, minimal_params, price_innovations):
        """All gamma values should run without error."""
        for gamma in [0.01, 0.1, 0.5]:
            rng = np.random.default_rng(1)
            profit, final_q, _ = run_path(minimal_params, gamma, "inventory", "table_faithful",
                                           price_innovations, rng)
            assert math.isfinite(profit)

    def test_trace_time_steps_correct(self, minimal_params, price_innovations):
        """Trace time steps should match expected values."""
        rng = np.random.default_rng(1)
        _, _, trace = run_path(minimal_params, 0.1, "inventory", "table_faithful",
                               price_innovations, rng, record_trace=True)
        expected_t = [step * minimal_params.dt for step in range(minimal_params.n_steps)]
        for i, (actual, expected) in enumerate(zip(trace["t"].values, expected_t)):
            assert abs(actual - expected) < 1e-10, f"Step {i}: t={actual} != {expected}"

    def test_ask_above_bid_throughout(self, minimal_params, price_innovations):
        """Ask price should always be above bid price throughout the path."""
        rng = np.random.default_rng(1)
        _, _, trace = run_path(minimal_params, 0.1, "inventory", "table_faithful",
                               price_innovations, rng, record_trace=True)
        assert (trace["p_ask"] > trace["p_bid"]).all(), "Ask should always be above bid"


# ---------------------------------------------------------------------------
# Tests: run_experiment
# ---------------------------------------------------------------------------

class TestRunExperiment:
    """Tests for the full experiment runner."""

    def test_returns_dataframe_and_traces(self, minimal_params):
        """run_experiment should return (DataFrame, dict)."""
        path_df, traces = run_experiment(minimal_params, branch="table_faithful")
        assert isinstance(path_df, pd.DataFrame)
        assert isinstance(traces, dict)

    def test_dataframe_has_required_columns(self, minimal_params):
        """path_df should have required columns."""
        path_df, _ = run_experiment(minimal_params, branch="table_faithful")
        required = ["gamma", "strategy", "branch", "path_id", "profit", "final_q"]
        for col in required:
            assert col in path_df.columns, f"Missing column: {col}"

    def test_correct_number_of_rows(self, minimal_params):
        """path_df should have n_paths * n_strategies * n_gammas rows."""
        path_df, _ = run_experiment(minimal_params, branch="table_faithful")
        expected_rows = minimal_params.n_paths * 2 * len(minimal_params.gammas)
        assert len(path_df) == expected_rows, (
            f"Expected {expected_rows} rows, got {len(path_df)}"
        )

    def test_traces_contain_first_path(self, minimal_params):
        """Traces should contain entries for the first path of each (gamma, strategy)."""
        path_df, traces = run_experiment(minimal_params, branch="table_faithful")
        for gamma in minimal_params.gammas:
            for strategy in ["inventory", "symmetric"]:
                key = (gamma, strategy)
                assert key in traces, f"Missing trace for {key}"

    def test_all_profits_finite(self, minimal_params):
        """All terminal profits should be finite."""
        path_df, _ = run_experiment(minimal_params, branch="table_faithful")
        assert path_df["profit"].apply(math.isfinite).all(), "Some profits are not finite"

    def test_branch_column_correct(self, minimal_params):
        """Branch column should match the specified branch."""
        for branch in ["table_faithful", "formula_faithful"]:
            path_df, _ = run_experiment(minimal_params, branch=branch)
            assert (path_df["branch"] == branch).all()

    def test_reproducibility(self, minimal_params):
        """Same seed should produce identical results."""
        df1, _ = run_experiment(minimal_params, branch="table_faithful")
        df2, _ = run_experiment(minimal_params, branch="table_faithful")
        assert (df1["profit"].values == df2["profit"].values).all()

    def test_custom_strategies(self, minimal_params):
        """Custom strategy list should be respected."""
        path_df, _ = run_experiment(minimal_params, branch="table_faithful",
                                     strategies=["inventory"])
        assert set(path_df["strategy"].unique()) == {"inventory"}


# ---------------------------------------------------------------------------
# Tests: summarize_results
# ---------------------------------------------------------------------------

class TestSummarizeResults:
    """Tests for result aggregation."""

    def test_returns_list_of_sim_results(self, minimal_params):
        """summarize_results should return a list of SimResult objects."""
        from src.avellaneda_stoikov.params import SimResult
        path_df, _ = run_experiment(minimal_params, branch="table_faithful")
        results = summarize_results(path_df, minimal_params, branch="table_faithful")
        assert isinstance(results, list)
        assert all(isinstance(r, SimResult) for r in results)

    def test_correct_number_of_results(self, minimal_params):
        """Should return one result per (gamma, strategy) combination."""
        path_df, _ = run_experiment(minimal_params, branch="table_faithful")
        results = summarize_results(path_df, minimal_params, branch="table_faithful")
        expected = len(minimal_params.gammas) * 2  # 2 strategies
        assert len(results) == expected

    def test_std_profit_positive(self, minimal_params):
        """Standard deviation of profit should be positive."""
        path_df, _ = run_experiment(minimal_params, branch="table_faithful")
        results = summarize_results(path_df, minimal_params, branch="table_faithful")
        for r in results:
            assert r.std_profit >= 0, f"std_profit={r.std_profit} is negative"

    def test_n_paths_correct(self, minimal_params):
        """n_paths in results should match simulation."""
        path_df, _ = run_experiment(minimal_params, branch="table_faithful")
        results = summarize_results(path_df, minimal_params, branch="table_faithful")
        for r in results:
            assert r.n_paths == minimal_params.n_paths


# ---------------------------------------------------------------------------
# Tests: qualitative properties (with more paths)
# ---------------------------------------------------------------------------

class TestQualitativeProperties:
    """Tests for qualitative properties from the paper."""

    @pytest.fixture
    def full_params(self):
        """Parameters with enough paths for statistical tests."""
        return ASParams(
            S0=100.0, T=1.0, sigma=2.0, dt=0.005,
            q0=0, X0=0.0, A=140.0, k=1.5,
            gammas=[0.1, 0.5], n_paths=200, seed=42,
        )

    def test_inventory_lower_profit_std_than_symmetric(self, full_params):
        """
        Inventory strategy should have lower profit std than symmetric.
        This is the key qualitative finding of the paper.
        """
        path_df, _ = run_experiment(full_params, branch="table_faithful")
        results = summarize_results(path_df, full_params, branch="table_faithful")

        for gamma in full_params.gammas:
            inv = next(r for r in results if r.gamma == gamma and r.strategy == "inventory")
            sym = next(r for r in results if r.gamma == gamma and r.strategy == "symmetric")
            assert inv.std_profit < sym.std_profit, (
                f"gamma={gamma}: inv_std_profit={inv.std_profit:.2f} >= sym_std_profit={sym.std_profit:.2f}"
            )

    def test_inventory_lower_q_std_than_symmetric(self, full_params):
        """
        Inventory strategy should have lower inventory std than symmetric.
        """
        path_df, _ = run_experiment(full_params, branch="table_faithful")
        results = summarize_results(path_df, full_params, branch="table_faithful")

        for gamma in full_params.gammas:
            inv = next(r for r in results if r.gamma == gamma and r.strategy == "inventory")
            sym = next(r for r in results if r.gamma == gamma and r.strategy == "symmetric")
            assert inv.std_final_q < sym.std_final_q, (
                f"gamma={gamma}: inv_std_q={inv.std_final_q:.2f} >= sym_std_q={sym.std_final_q:.2f}"
            )

    def test_high_gamma_stronger_inventory_control(self, full_params):
        """
        At high gamma, inventory strategy should show stronger risk reduction
        relative to symmetric than at low gamma.
        """
        path_df, _ = run_experiment(full_params, branch="table_faithful")
        results = summarize_results(path_df, full_params, branch="table_faithful")

        # Ratio of std_profit: inventory/symmetric should be smaller at high gamma
        ratios = {}
        for gamma in full_params.gammas:
            inv = next(r for r in results if r.gamma == gamma and r.strategy == "inventory")
            sym = next(r for r in results if r.gamma == gamma and r.strategy == "symmetric")
            ratios[gamma] = inv.std_profit / sym.std_profit

        # gamma=0.5 should have a smaller ratio than gamma=0.1
        assert ratios[0.5] < ratios[0.1], (
            f"Expected stronger control at gamma=0.5: ratio={ratios[0.5]:.3f} vs gamma=0.1: ratio={ratios[0.1]:.3f}"
        )
