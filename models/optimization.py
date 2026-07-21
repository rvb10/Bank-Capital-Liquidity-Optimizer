"""
optimization.py
================
Capital & liquidity optimization engine. Uses CVXPY to allocate economic
capital across business lines to maximize total Risk-Adjusted Return on
Capital (RAROC), subject to Basel III capital and liquidity constraints.

Modeling approach
------------------
Each business line's balance sheet (assets, RWA, funding, HQLA, ASF, RSF
contributions) is assumed to scale linearly with a per-line "scale factor"
`s_i` relative to its current size. This keeps every regulatory constraint
(CET1, leverage, LCR, NSFR) affine in the decision variables, which is a
standard simplification for this class of strategic balance-sheet
optimization problem and keeps the problem a linear program solvable
reliably with CVXPY/SLSQP-style solvers.

RAROC per business line is treated as a fixed rate of return per dollar of
capital deployed (i.e., marginal RAROC ~ average RAROC), consistent with
the RAROCEngine's point-in-time estimate.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import cvxpy as cp
import numpy as np
import pandas as pd

from config import BUSINESS_LINES, TARGET_CET1_RATIO, TARGET_LCR, TARGET_LEVERAGE_RATIO, TARGET_NSFR
from models.capital import LEVERAGE_EXPOSURE_ADD_ON, BaselIIICapital
from models.liquidity import (
    LiquidityFramework,
    asset_portfolio_for_assets,
    rsf_asset_profile_for_assets,
)
from models.raroc import RAROCEngine

logger = logging.getLogger(__name__)

# Blended liquidity assumptions used to translate a business line's implied
# short-term / long-term funding split (from balance_sheet.py) into LCR
# outflow and NSFR ASF contributions.
BLENDED_ST_RUNOFF_RATE: float = 0.35
BLENDED_LT_ASF_FACTOR: float = 0.95
BLENDED_ST_ASF_FACTOR: float = 0.05

STRATEGY_PARAMS: Dict[str, Dict[str, float]] = {
    "conservative": {
        "target_cet1": 0.15, "target_leverage": 0.055,
        "target_lcr": 1.25, "target_nsfr": 1.15,
        "scale_floor": 0.70, "scale_cap": 1.15,
    },
    "moderate": {
        "target_cet1": 0.13, "target_leverage": 0.040,
        "target_lcr": 1.10, "target_nsfr": 1.05,
        "scale_floor": 0.60, "scale_cap": 1.30,
    },
    "aggressive": {
        "target_cet1": 0.105, "target_leverage": 0.032,
        "target_lcr": 1.02, "target_nsfr": 1.01,
        "scale_floor": 0.50, "scale_cap": 1.60,
    },
}


@dataclass
class LineCoefficients:
    business_line: str
    base_capital: float
    base_rwa: float
    base_assets: float
    raroc: float
    hqla: float
    outflow: float
    asf: float
    rsf: float


class CapitalOptimizer:
    """CVXPY-based capital & liquidity allocation optimizer."""

    def __init__(self, bank, available_capital: Optional[float] = None) -> None:
        self.bank = bank
        self.capital_engine = BaselIIICapital()
        self.liquidity_engine = LiquidityFramework()
        self.raroc_engine = RAROCEngine(bank)
        self.business_lines = list(bank.business_line_assets.keys())
        self.coeffs = self._build_coefficients()
        self.available_capital = available_capital or self.capital_engine.capital_stack.cet1_capital
        logger.info(
            "CapitalOptimizer initialized: %d lines, available capital $%.0fmm",
            len(self.business_lines), self.available_capital,
        )

    # ------------------------------------------------------------------
    # Per-business-line coefficients (linearization constants)
    # ------------------------------------------------------------------

    def _build_coefficients(self) -> Dict[str, LineCoefficients]:
        coeffs = {}
        raroc_results = self.raroc_engine.calculate_all_raroc()
        for bl in self.business_lines:
            base_capital = raroc_results[bl].economic_capital
            base_rwa = self.bank.get_business_line_rwa(bl)
            base_assets = self.bank.get_business_line_assets(bl)
            raroc = raroc_results[bl].raroc

            line_assets = self.bank.business_line_assets[bl]
            hqla = self.liquidity_engine.calculate_hqla(asset_portfolio_for_assets(line_assets))["total_hqla"]

            funding = self.bank.get_business_line_funding(bl)
            outflow = funding["short_term"] * BLENDED_ST_RUNOFF_RATE
            asf = funding["long_term"] * BLENDED_LT_ASF_FACTOR + funding["short_term"] * BLENDED_ST_ASF_FACTOR

            rsf_profile = rsf_asset_profile_for_assets(line_assets)
            rsf = self.liquidity_engine.calculate_rsf(rsf_profile)["total_rsf"]

            coeffs[bl] = LineCoefficients(
                business_line=bl, base_capital=base_capital, base_rwa=base_rwa,
                base_assets=base_assets, raroc=raroc, hqla=hqla, outflow=outflow,
                asf=asf, rsf=rsf,
            )
        return coeffs

    # ------------------------------------------------------------------
    # Core optimization
    # ------------------------------------------------------------------

    def optimize(self, strategy: str = "moderate") -> Dict[str, object]:
        """Solve the capital allocation LP for a given strategy.

        Args:
            strategy: one of "conservative", "moderate", "aggressive".
        """
        if strategy not in STRATEGY_PARAMS:
            raise ValueError(f"Unknown strategy '{strategy}', must be one of {list(STRATEGY_PARAMS)}")
        params = STRATEGY_PARAMS[strategy]
        n = len(self.business_lines)

        base_capital = np.array([self.coeffs[bl].base_capital for bl in self.business_lines])
        base_rwa = np.array([self.coeffs[bl].base_rwa for bl in self.business_lines])
        base_assets = np.array([self.coeffs[bl].base_assets for bl in self.business_lines])
        raroc = np.array([self.coeffs[bl].raroc for bl in self.business_lines])
        hqla = np.array([self.coeffs[bl].hqla for bl in self.business_lines])
        outflow = np.array([self.coeffs[bl].outflow for bl in self.business_lines])
        asf = np.array([self.coeffs[bl].asf for bl in self.business_lines])
        rsf = np.array([self.coeffs[bl].rsf for bl in self.business_lines])

        scale = cp.Variable(n, nonneg=True)

        cet1_capital = self.capital_engine.capital_stack.cet1_capital
        tier1_capital = self.capital_engine.capital_stack.tier1_capital

        total_capital_used = cp.sum(cp.multiply(base_capital, scale))
        total_rwa = cp.sum(cp.multiply(base_rwa, scale))
        total_exposure = cp.sum(cp.multiply(base_assets, scale)) * LEVERAGE_EXPOSURE_ADD_ON
        total_hqla = cp.sum(cp.multiply(hqla, scale))
        total_outflow = cp.sum(cp.multiply(outflow, scale))
        total_asf = cp.sum(cp.multiply(asf, scale))
        total_rsf = cp.sum(cp.multiply(rsf, scale))

        objective = cp.Maximize(cp.sum(cp.multiply(raroc * base_capital, scale)))

        constraints = [
            cet1_capital >= params["target_cet1"] * total_rwa,
            tier1_capital >= params["target_leverage"] * total_exposure,
            total_hqla >= params["target_lcr"] * total_outflow,
            total_asf >= params["target_nsfr"] * total_rsf,
            total_capital_used <= self.available_capital,
            scale >= params["scale_floor"],
            scale <= params["scale_cap"],
        ]

        problem = cp.Problem(objective, constraints)
        problem.solve(solver=cp.HIGHS)

        if problem.status not in ("optimal", "optimal_inaccurate"):
            logger.warning("Optimization status: %s for strategy=%s", problem.status, strategy)

        scale_values = scale.value if scale.value is not None else np.ones(n) * params["scale_floor"]
        allocation = {bl: float(scale_values[i] * base_capital[i]) for i, bl in enumerate(self.business_lines)}
        scale_out = {bl: float(scale_values[i]) for i, bl in enumerate(self.business_lines)}

        achieved_rwa = float(np.sum(base_rwa * scale_values))
        achieved_assets = float(np.sum(base_assets * scale_values))
        achieved_exposure = achieved_assets * LEVERAGE_EXPOSURE_ADD_ON
        achieved_hqla = float(np.sum(hqla * scale_values))
        achieved_outflow = float(np.sum(outflow * scale_values))
        achieved_asf = float(np.sum(asf * scale_values))
        achieved_rsf = float(np.sum(rsf * scale_values))

        achieved_ratios = {
            "cet1_ratio": cet1_capital / achieved_rwa if achieved_rwa else 0.0,
            "leverage_ratio": tier1_capital / achieved_exposure if achieved_exposure else 0.0,
            "lcr": achieved_hqla / achieved_outflow if achieved_outflow else float("inf"),
            "nsfr": achieved_asf / achieved_rsf if achieved_rsf else float("inf"),
        }

        constraint_names = ["cet1", "leverage", "lcr", "nsfr", "total_capital", "scale_floor", "scale_cap"]
        shadow_prices = {}
        binding = []
        for name, con in zip(constraint_names, constraints):
            dual = con.dual_value
            if dual is not None:
                dual_scalar = float(np.sum(np.atleast_1d(dual)))
                shadow_prices[name] = dual_scalar
                if abs(dual_scalar) > 1e-6:
                    binding.append(name)

        total_raroc_value = float(np.sum(raroc * base_capital * scale_values)) / total_capital_used.value \
            if total_capital_used.value else 0.0

        return {
            "strategy": strategy,
            "status": problem.status,
            "objective_value": float(problem.value) if problem.value is not None else 0.0,
            "allocation": allocation,
            "scale_factors": scale_out,
            "raroc_by_line": {bl: float(raroc[i]) for i, bl in enumerate(self.business_lines)},
            "total_raroc": total_raroc_value,
            "total_capital_used": float(total_capital_used.value) if total_capital_used.value else 0.0,
            "available_capital": self.available_capital,
            "achieved_ratios": achieved_ratios,
            "targets": {
                "cet1_ratio": params["target_cet1"],
                "leverage_ratio": params["target_leverage"],
                "lcr": params["target_lcr"],
                "nsfr": params["target_nsfr"],
            },
            "headroom": {k: achieved_ratios[k] - v for k, v in {
                "cet1_ratio": params["target_cet1"], "leverage_ratio": params["target_leverage"],
                "lcr": params["target_lcr"], "nsfr": params["target_nsfr"],
            }.items()},
            "binding_constraints": binding,
            "shadow_prices": shadow_prices,
        }

    def compare_strategies(self) -> pd.DataFrame:
        """Run all three strategies and return a side-by-side comparison table."""
        rows = []
        for strategy in STRATEGY_PARAMS:
            result = self.optimize(strategy)
            rows.append({
                "Strategy": strategy.title(),
                "Total RAROC": result["total_raroc"],
                "Total Capital Used ($mm)": result["total_capital_used"],
                "CET1 Ratio": result["achieved_ratios"]["cet1_ratio"],
                "Leverage Ratio": result["achieved_ratios"]["leverage_ratio"],
                "LCR": result["achieved_ratios"]["lcr"],
                "NSFR": result["achieved_ratios"]["nsfr"],
                "Binding Constraints": ", ".join(result["binding_constraints"]) or "None",
            })
        return pd.DataFrame(rows)

    def allocation_comparison(self) -> pd.DataFrame:
        """Capital allocation per business line, before (current) and after each strategy."""
        rows = []
        for bl in self.business_lines:
            row = {"Business Line": bl, "Current Capital ($mm)": self.coeffs[bl].base_capital}
            for strategy in STRATEGY_PARAMS:
                result = self.optimize(strategy)
                row[f"{strategy.title()} ($mm)"] = result["allocation"][bl]
            rows.append(row)
        return pd.DataFrame(rows)


class EfficientFrontier:
    """Sweeps target RAROC levels to trace the minimum-capital efficient frontier."""

    def __init__(self, optimizer: CapitalOptimizer, strategy: str = "moderate") -> None:
        self.optimizer = optimizer
        self.strategy = strategy
        self.params = STRATEGY_PARAMS[strategy]

    def _solve_min_capital(self, target_profit: float) -> Optional[Dict[str, object]]:
        n = len(self.optimizer.business_lines)
        base_capital = np.array([self.optimizer.coeffs[bl].base_capital for bl in self.optimizer.business_lines])
        base_rwa = np.array([self.optimizer.coeffs[bl].base_rwa for bl in self.optimizer.business_lines])
        base_assets = np.array([self.optimizer.coeffs[bl].base_assets for bl in self.optimizer.business_lines])
        raroc = np.array([self.optimizer.coeffs[bl].raroc for bl in self.optimizer.business_lines])
        hqla = np.array([self.optimizer.coeffs[bl].hqla for bl in self.optimizer.business_lines])
        outflow = np.array([self.optimizer.coeffs[bl].outflow for bl in self.optimizer.business_lines])
        asf = np.array([self.optimizer.coeffs[bl].asf for bl in self.optimizer.business_lines])
        rsf = np.array([self.optimizer.coeffs[bl].rsf for bl in self.optimizer.business_lines])

        scale = cp.Variable(n, nonneg=True)
        cet1_capital = self.optimizer.capital_engine.capital_stack.cet1_capital
        tier1_capital = self.optimizer.capital_engine.capital_stack.tier1_capital

        total_capital_used = cp.sum(cp.multiply(base_capital, scale))
        total_rwa = cp.sum(cp.multiply(base_rwa, scale))
        total_exposure = cp.sum(cp.multiply(base_assets, scale)) * LEVERAGE_EXPOSURE_ADD_ON
        total_hqla = cp.sum(cp.multiply(hqla, scale))
        total_outflow = cp.sum(cp.multiply(outflow, scale))
        total_asf = cp.sum(cp.multiply(asf, scale))
        total_rsf = cp.sum(cp.multiply(rsf, scale))
        total_profit = cp.sum(cp.multiply(raroc * base_capital, scale))

        objective = cp.Minimize(total_capital_used)
        constraints = [
            total_profit >= target_profit,
            cet1_capital >= self.params["target_cet1"] * total_rwa,
            tier1_capital >= self.params["target_leverage"] * total_exposure,
            total_hqla >= self.params["target_lcr"] * total_outflow,
            total_asf >= self.params["target_nsfr"] * total_rsf,
            total_capital_used <= self.optimizer.available_capital,
            scale >= self.params["scale_floor"],
            scale <= self.params["scale_cap"],
        ]
        problem = cp.Problem(objective, constraints)
        try:
            problem.solve(solver=cp.HIGHS)
        except cp.error.SolverError:
            return None

        if problem.status not in ("optimal", "optimal_inaccurate") or total_capital_used.value is None:
            return None

        capital_used = float(total_capital_used.value)
        achieved_raroc = target_profit / capital_used if capital_used else 0.0
        return {"target_profit": target_profit, "capital_consumption": capital_used, "raroc": achieved_raroc}

    def sweep(self, n_points: int = 15, raroc_range: Optional[List[float]] = None) -> pd.DataFrame:
        """Sweep RAROC targets and record minimum capital consumption for each.

        Args:
            n_points: number of points to sweep.
            raroc_range: optional [min, max] RAROC target range; defaults to
                a data-driven range around the current portfolio RAROC.
        """
        base_capital = np.array([c.base_capital for c in self.optimizer.coeffs.values()])
        raroc = np.array([c.raroc for c in self.optimizer.coeffs.values()])
        current_profit = float(np.sum(raroc * base_capital))
        current_capital = float(np.sum(base_capital))
        current_raroc = current_profit / current_capital if current_capital else 0.0

        if raroc_range is None:
            raroc_range = [max(current_raroc * 0.5, 0.01), current_raroc * 1.6]

        targets_raroc = np.linspace(raroc_range[0], raroc_range[1], n_points)
        rows = []
        for target_raroc in targets_raroc:
            target_profit = target_raroc * self.optimizer.available_capital
            result = self._solve_min_capital(target_profit)
            if result:
                rows.append({
                    "Target RAROC": target_raroc,
                    "Achieved RAROC": result["raroc"],
                    "Capital Consumption ($mm)": result["capital_consumption"],
                })
        return pd.DataFrame(rows)

    def optimal_operating_point(self, frontier: Optional[pd.DataFrame] = None) -> Dict[str, float]:
        """Identify the point on the frontier with the steepest RAROC-per-capital slope
        before diminishing returns set in (the 'knee' of the curve)."""
        frontier = frontier if frontier is not None else self.sweep()
        if frontier.empty or len(frontier) < 3:
            return {}
        capital = frontier["Capital Consumption ($mm)"].values
        raroc = frontier["Achieved RAROC"].values
        efficiency = raroc / capital
        idx = int(np.argmax(efficiency))
        return {
            "target_raroc": float(frontier["Target RAROC"].iloc[idx]),
            "achieved_raroc": float(raroc[idx]),
            "capital_consumption": float(capital[idx]),
        }
