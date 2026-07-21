"""
raroc.py
========
Business-line Risk-Adjusted Return on Capital (RAROC) attribution and a
capital-reallocation recommendation engine.

RAROC = (Revenue - Costs - Expected Loss) / Economic Capital

Economic Capital = max(VaR-based capital, regulatory capital), consistent
with how most large banks size internal economic capital as the greater of
a market-risk VaR measure and the Basel regulatory capital requirement.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd

from config import FTP_TERM_LIQUIDITY_SPREAD, HURDLE_RATE, TARGET_CET1_RATIO, VAR_SCALING_FACTOR

logger = logging.getLogger(__name__)

# Illustrative daily P&L volatility as % of gross assets, by business line
# (used to derive a 99%/10-day VaR-equivalent economic capital measure).
DAILY_VOL_PCT: Dict[str, float] = {
    "Equities Trading": 0.0018,
    "Fixed Income Trading": 0.0009,
    "Derivatives": 0.0013,
    "Corporate Lending": 0.0004,
    "Retail Banking": 0.0003,
}

# Illustrative expected-loss rate as % of gross assets, by business line.
EL_PCT_OF_ASSETS: Dict[str, float] = {
    "Equities Trading": 0.0005,
    "Fixed Income Trading": 0.0008,
    "Derivatives": 0.0010,
    "Corporate Lending": 0.0045,
    "Retail Banking": 0.0035,
}

TAX_RATE: float = 0.25
FRANCHISE_FLOOR_PCT: float = 0.70   # can't shrink a line below 70% of current capital
GROWTH_CAP_PCT: float = 1.30        # can't grow a line above 130% of current capital


@dataclass
class BusinessLineRAROC:
    business_line: str
    revenue: float
    operating_costs: float
    funding_cost: float
    expected_loss: float
    var_capital: float
    regulatory_capital: float
    economic_capital: float
    net_income: float
    raroc: float
    return_on_rwa: float
    rwa: float


class RAROCEngine:
    """Computes RAROC attribution and capital reallocation recommendations."""

    def __init__(self, bank, hurdle_rate: float = HURDLE_RATE, tax_rate: float = TAX_RATE) -> None:
        self.bank = bank
        self.hurdle_rate = hurdle_rate
        self.tax_rate = tax_rate
        logger.info("RAROCEngine initialized with hurdle rate %.1f%%", hurdle_rate * 100)

    # ------------------------------------------------------------------
    # FTP funding cost
    # ------------------------------------------------------------------

    def calculate_funding_cost(self, business_line: str) -> float:
        """Internal funds-transfer-price (FTP) funding cost, $mm, based on the
        business line's short-term / long-term funding mix and FTP spreads."""
        funding = self.bank.get_business_line_funding(business_line)
        st_spread = (FTP_TERM_LIQUIDITY_SPREAD["overnight"] + FTP_TERM_LIQUIDITY_SPREAD["30_day"]) / 2
        lt_spread = (FTP_TERM_LIQUIDITY_SPREAD["1_year_plus"] + FTP_TERM_LIQUIDITY_SPREAD["long_term_debt"]) / 2
        return funding["short_term"] * st_spread + funding["long_term"] * lt_spread

    # ------------------------------------------------------------------
    # Economic capital
    # ------------------------------------------------------------------

    def calculate_var_capital(self, business_line: str) -> float:
        """VaR-based economic capital: assets * daily vol * 99%/10-day scaling factor."""
        assets = self.bank.get_business_line_assets(business_line)
        vol = DAILY_VOL_PCT.get(business_line, 0.001)
        return assets * vol * VAR_SCALING_FACTOR

    def calculate_regulatory_capital(self, business_line: str, target_ratio: float = TARGET_CET1_RATIO) -> float:
        """Regulatory capital = business line RWA * management CET1 target ratio."""
        rwa = self.bank.get_business_line_rwa(business_line)
        return rwa * target_ratio

    def calculate_economic_capital(self, business_line: str) -> float:
        """Economic capital = max(VaR-based capital, regulatory capital)."""
        return max(self.calculate_var_capital(business_line), self.calculate_regulatory_capital(business_line))

    # ------------------------------------------------------------------
    # RAROC per business line
    # ------------------------------------------------------------------

    def calculate_business_line_raroc(self, business_line: str) -> BusinessLineRAROC:
        econ = self.bank.business_line_economics.get(business_line, {"revenue": 0.0, "costs": 0.0})
        revenue = econ["revenue"]
        operating_costs = econ["costs"]
        funding_cost = self.calculate_funding_cost(business_line)
        assets = self.bank.get_business_line_assets(business_line)
        expected_loss = assets * EL_PCT_OF_ASSETS.get(business_line, 0.001)

        var_capital = self.calculate_var_capital(business_line)
        regulatory_capital = self.calculate_regulatory_capital(business_line)
        economic_capital = max(var_capital, regulatory_capital)

        pre_tax_income = revenue - operating_costs - funding_cost - expected_loss
        net_income = pre_tax_income * (1 - self.tax_rate)

        raroc = pre_tax_income / economic_capital if economic_capital else 0.0
        rwa = self.bank.get_business_line_rwa(business_line)
        return_on_rwa = net_income / rwa if rwa else 0.0

        return BusinessLineRAROC(
            business_line=business_line,
            revenue=revenue,
            operating_costs=operating_costs,
            funding_cost=funding_cost,
            expected_loss=expected_loss,
            var_capital=var_capital,
            regulatory_capital=regulatory_capital,
            economic_capital=economic_capital,
            net_income=net_income,
            raroc=raroc,
            return_on_rwa=return_on_rwa,
            rwa=rwa,
        )

    def calculate_all_raroc(self) -> Dict[str, BusinessLineRAROC]:
        return {bl: self.calculate_business_line_raroc(bl) for bl in self.bank.business_line_assets}

    def raroc_table(self) -> pd.DataFrame:
        results = self.calculate_all_raroc()
        rows = []
        for bl, r in results.items():
            rows.append({
                "Business Line": bl,
                "Revenue ($mm)": r.revenue,
                "Operating Costs ($mm)": r.operating_costs,
                "Funding Cost ($mm)": r.funding_cost,
                "Expected Loss ($mm)": r.expected_loss,
                "VaR Capital ($mm)": r.var_capital,
                "Regulatory Capital ($mm)": r.regulatory_capital,
                "Economic Capital ($mm)": r.economic_capital,
                "Net Income ($mm)": r.net_income,
                "RAROC": r.raroc,
                "Return on RWA": r.return_on_rwa,
                "Below Hurdle": r.raroc < self.hurdle_rate,
            })
        df = pd.DataFrame(rows).sort_values("RAROC", ascending=False).reset_index(drop=True)
        df.insert(0, "Rank", range(1, len(df) + 1))
        return df

    # ------------------------------------------------------------------
    # Capital reallocation recommendation engine
    # ------------------------------------------------------------------

    def recommend_reallocation(
        self,
        franchise_floor_pct: float = FRANCHISE_FLOOR_PCT,
        growth_cap_pct: float = GROWTH_CAP_PCT,
        step_mm: float = 50.0,
    ) -> Dict[str, object]:
        """Greedily reallocate economic capital from below-hurdle to top-RAROC
        business lines, subject to franchise-value floors and growth caps,
        holding each line's marginal RAROC approximately equal to its current
        (average) RAROC — a standard simplifying assumption for this kind of
        capital-planning exercise.

        Returns before/after capital, RAROC and estimated economic-profit
        (P&L) improvement.
        """
        results = self.calculate_all_raroc()
        current_capital = {bl: r.economic_capital for bl, r in results.items()}
        raroc = {bl: r.raroc for bl, r in results.items()}

        floors = {bl: current_capital[bl] * franchise_floor_pct for bl in current_capital}
        caps = {bl: current_capital[bl] * growth_cap_pct for bl in current_capital}

        allocation = dict(current_capital)
        total_capital = sum(current_capital.values())

        donors = sorted(
            [bl for bl in allocation if raroc[bl] < self.hurdle_rate],
            key=lambda bl: raroc[bl],
        )
        receivers = sorted(allocation.keys(), key=lambda bl: raroc[bl], reverse=True)

        for donor in donors:
            while allocation[donor] > floors[donor]:
                moved = min(step_mm, allocation[donor] - floors[donor])
                receiver = next(
                    (r for r in receivers if r != donor and allocation[r] < caps[r]), None
                )
                if receiver is None:
                    break
                room = caps[receiver] - allocation[receiver]
                moved = min(moved, room)
                if moved <= 0:
                    break
                allocation[donor] -= moved
                allocation[receiver] += moved

        economic_profit_before = {bl: raroc[bl] * current_capital[bl] for bl in allocation}
        economic_profit_after = {bl: raroc[bl] * allocation[bl] for bl in allocation}

        total_profit_before = sum(economic_profit_before.values())
        total_profit_after = sum(economic_profit_after.values())
        total_raroc_before = total_profit_before / total_capital if total_capital else 0.0
        total_raroc_after = total_profit_after / total_capital if total_capital else 0.0

        return {
            "current_allocation": current_capital,
            "recommended_allocation": allocation,
            "raroc_by_line": raroc,
            "economic_profit_before": economic_profit_before,
            "economic_profit_after": economic_profit_after,
            "total_capital": total_capital,
            "total_raroc_before": total_raroc_before,
            "total_raroc_after": total_raroc_after,
            "total_profit_before": total_profit_before,
            "total_profit_after": total_profit_after,
            "profit_improvement": total_profit_after - total_profit_before,
            "profit_improvement_pct": (
                (total_profit_after - total_profit_before) / abs(total_profit_before)
                if total_profit_before else 0.0
            ),
        }

    def reallocation_table(self) -> pd.DataFrame:
        result = self.recommend_reallocation()
        rows = []
        for bl in result["current_allocation"]:
            rows.append({
                "Business Line": bl,
                "RAROC": result["raroc_by_line"][bl],
                "Current Capital ($mm)": result["current_allocation"][bl],
                "Recommended Capital ($mm)": result["recommended_allocation"][bl],
                "Capital Change ($mm)": result["recommended_allocation"][bl] - result["current_allocation"][bl],
                "Economic Profit Before ($mm)": result["economic_profit_before"][bl],
                "Economic Profit After ($mm)": result["economic_profit_after"][bl],
            })
        return pd.DataFrame(rows).sort_values("RAROC", ascending=False).reset_index(drop=True)

    def hurdle_rate_sensitivity(self, hurdle_rates: Optional[List[float]] = None) -> pd.DataFrame:
        """Show how the reallocation recommendation changes across a range of hurdle rates."""
        hurdle_rates = hurdle_rates or [0.06, 0.08, 0.10, 0.12, 0.14, 0.16]
        rows = []
        original_hurdle = self.hurdle_rate
        for h in hurdle_rates:
            self.hurdle_rate = h
            result = self.recommend_reallocation()
            n_below = sum(1 for r in result["raroc_by_line"].values() if r < h)
            rows.append({
                "Hurdle Rate": h,
                "Business Lines Below Hurdle": n_below,
                "Total RAROC Before": result["total_raroc_before"],
                "Total RAROC After": result["total_raroc_after"],
                "Profit Improvement ($mm)": result["profit_improvement"],
            })
        self.hurdle_rate = original_hurdle
        return pd.DataFrame(rows)
