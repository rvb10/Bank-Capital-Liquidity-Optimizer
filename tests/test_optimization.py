"""Unit tests for models/optimization.py — CapitalOptimizer and EfficientFrontier."""

from __future__ import annotations

import pytest

from models.balance_sheet import Bank
from models.optimization import STRATEGY_PARAMS, CapitalOptimizer, EfficientFrontier


@pytest.fixture(scope="module")
def optimizer() -> CapitalOptimizer:
    return CapitalOptimizer(Bank())


@pytest.mark.parametrize("strategy", list(STRATEGY_PARAMS.keys()))
def test_optimize_solves_to_optimality(optimizer: CapitalOptimizer, strategy: str):
    result = optimizer.optimize(strategy)
    assert result["status"] in ("optimal", "optimal_inaccurate")


@pytest.mark.parametrize("strategy", list(STRATEGY_PARAMS.keys()))
def test_optimize_respects_capital_budget(optimizer: CapitalOptimizer, strategy: str):
    result = optimizer.optimize(strategy)
    assert result["total_capital_used"] <= result["available_capital"] + 1e-3


@pytest.mark.parametrize("strategy", list(STRATEGY_PARAMS.keys()))
def test_optimize_meets_regulatory_targets(optimizer: CapitalOptimizer, strategy: str):
    result = optimizer.optimize(strategy)
    targets = result["targets"]
    ratios = result["achieved_ratios"]
    tol = 1e-3
    assert ratios["cet1_ratio"] >= targets["cet1_ratio"] - tol
    assert ratios["leverage_ratio"] >= targets["leverage_ratio"] - tol
    assert ratios["lcr"] >= targets["lcr"] - tol
    assert ratios["nsfr"] >= targets["nsfr"] - tol


def test_optimize_allocation_matches_business_lines(optimizer: CapitalOptimizer):
    result = optimizer.optimize("moderate")
    assert set(result["allocation"].keys()) == set(optimizer.business_lines)
    assert all(v >= 0 for v in result["allocation"].values())


def test_conservative_uses_less_or_equal_capital_than_aggressive(optimizer: CapitalOptimizer):
    conservative = optimizer.optimize("conservative")
    aggressive = optimizer.optimize("aggressive")
    # Aggressive strategy allows more balance-sheet growth (higher scale cap)
    assert aggressive["total_capital_used"] >= conservative["total_capital_used"] - 1e-6


def test_invalid_strategy_raises(optimizer: CapitalOptimizer):
    with pytest.raises(ValueError):
        optimizer.optimize("nonexistent_strategy")


def test_compare_strategies_returns_all_three(optimizer: CapitalOptimizer):
    df = optimizer.compare_strategies()
    assert len(df) == 3
    assert set(df["Strategy"]) == {"Conservative", "Moderate", "Aggressive"}


def test_shadow_prices_present(optimizer: CapitalOptimizer):
    result = optimizer.optimize("moderate")
    assert isinstance(result["shadow_prices"], dict)
    assert len(result["shadow_prices"]) > 0


def test_efficient_frontier_sweep_produces_points(optimizer: CapitalOptimizer):
    frontier = EfficientFrontier(optimizer, strategy="moderate")
    df = frontier.sweep(n_points=6)
    assert not df.empty
    assert (df["Capital Consumption ($mm)"] > 0).all()


def test_efficient_frontier_capital_increases_with_target(optimizer: CapitalOptimizer):
    frontier = EfficientFrontier(optimizer, strategy="moderate")
    df = frontier.sweep(n_points=8).sort_values("Target RAROC")
    # Higher RAROC targets should require monotonically non-decreasing capital
    capital_values = df["Capital Consumption ($mm)"].values
    assert (capital_values[1:] >= capital_values[:-1] - 1e-6).all()


def test_optimal_operating_point_within_frontier(optimizer: CapitalOptimizer):
    frontier = EfficientFrontier(optimizer, strategy="moderate")
    df = frontier.sweep(n_points=8)
    point = frontier.optimal_operating_point(df)
    assert point
    assert df["Capital Consumption ($mm)"].min() - 1e-6 <= point["capital_consumption"] <= df["Capital Consumption ($mm)"].max() + 1e-6
