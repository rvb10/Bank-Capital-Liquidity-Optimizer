"""
balance_sheet.py
=================
Balance sheet model for a mid-sized global investment bank (~$500B total
assets) broken out by business line and asset class, consistent with the
Basel III standardized-approach risk weights defined in ``config.py``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List

import pandas as pd

from config import BUSINESS_LINES, RISK_WEIGHTS

logger = logging.getLogger(__name__)

# HQLA-eligibility classification per asset class, used to tag balance-sheet
# line items with their liquidity profile (see liquidity.py for haircuts).
ASSET_LIQUIDITY_CLASS: Dict[str, str] = {
    "cash": "level_1",
    "government_bonds": "level_1",
    "reverse_repo": "level_1",
    "corporate_bonds_ig": "level_2a",
    "corporate_bonds_hy": "level_2b",
    "equities": "level_2b",
    "derivatives": "non_hqla",
    "corporate_loans": "non_hqla",
    "retail_mortgages": "non_hqla",
    "retail_loans": "non_hqla",
}

# Business-line asset composition ($mm), by Basel III asset class.
# Chosen so that gross assets sum to $500,000mm ($500bn) across the bank.
BUSINESS_LINE_ASSETS: Dict[str, Dict[str, float]] = {
    "Equities Trading": {
        "cash": 5_000,
        "reverse_repo": 30_000,
        "equities": 15_000,
        "derivatives": 10_000,
    },
    "Fixed Income Trading": {
        "cash": 10_000,
        "government_bonds": 45_000,
        "reverse_repo": 25_000,
        "corporate_bonds_ig": 30_000,
        "corporate_bonds_hy": 10_000,
    },
    "Derivatives": {
        "derivatives": 40_000,
    },
    "Corporate Lending": {
        "corporate_loans": 130_000,
        "corporate_bonds_ig": 20_000,
    },
    "Retail Banking": {
        "retail_mortgages": 95_000,
        "retail_loans": 25_000,
        "cash": 10_000,
    },
}

# Revenue / cost economics ($mm) per business line (pre funding-cost,
# pre-expected-loss; those are layered on in raroc.py).
BUSINESS_LINE_ECONOMICS: Dict[str, Dict[str, float]] = {
    "Equities Trading":       {"revenue": 3_200, "costs": 2_000},
    "Fixed Income Trading":   {"revenue": 4_500, "costs": 2_800},
    "Derivatives":            {"revenue": 2_000, "costs": 1_100},
    "Corporate Lending":      {"revenue": 5_500, "costs": 2_000},
    "Retail Banking":         {"revenue": 4_000, "costs": 2_500},
}

# Funding mix per business line: share of that line's assets funded
# short-term (<1yr) vs. long-term (>=1yr, incl. equity-like capital).
BUSINESS_LINE_FUNDING_MIX: Dict[str, Dict[str, float]] = {
    "Equities Trading":       {"short_term": 0.70, "long_term": 0.30},
    "Fixed Income Trading":   {"short_term": 0.65, "long_term": 0.35},
    "Derivatives":            {"short_term": 0.60, "long_term": 0.40},
    "Corporate Lending":      {"short_term": 0.20, "long_term": 0.80},
    "Retail Banking":         {"short_term": 0.10, "long_term": 0.90},
}

# Bank-wide liability structure ($mm). Sums to $500,000mm together with
# "other_liabilities" to balance total assets.
LIABILITY_STRUCTURE: Dict[str, float] = {
    "retail_deposits": 140_000,
    "wholesale_funding_overnight": 60_000,
    "wholesale_funding_30_day": 70_000,
    "wholesale_funding_1y_plus": 50_000,
    "long_term_debt": 100_000,
    "equity_capital": 45_000,
    "other_liabilities": 35_000,
}


@dataclass
class Bank:
    """Balance-sheet model for a mid-sized global investment bank.

    Attributes:
        name: Display name of the institution.
        business_line_assets: $mm assets by business line and asset class.
        business_line_economics: revenue/cost economics by business line.
        funding_mix: short-term/long-term funding split by business line.
        liabilities: bank-wide liability structure in $mm.
        risk_weights: Basel III standardized risk weights by asset class.
    """

    name: str = "Mid-Sized Global Investment Bank"
    business_line_assets: Dict[str, Dict[str, float]] = field(
        default_factory=lambda: {k: dict(v) for k, v in BUSINESS_LINE_ASSETS.items()}
    )
    business_line_economics: Dict[str, Dict[str, float]] = field(
        default_factory=lambda: {k: dict(v) for k, v in BUSINESS_LINE_ECONOMICS.items()}
    )
    funding_mix: Dict[str, Dict[str, float]] = field(
        default_factory=lambda: {k: dict(v) for k, v in BUSINESS_LINE_FUNDING_MIX.items()}
    )
    liabilities: Dict[str, float] = field(default_factory=lambda: dict(LIABILITY_STRUCTURE))
    risk_weights: Dict[str, Dict[str, float]] = field(default_factory=lambda: RISK_WEIGHTS)

    def __post_init__(self) -> None:
        logger.info(
            "Initialized Bank '%s' with %d business lines, total assets $%.0fmm",
            self.name, len(self.business_line_assets), self.get_total_assets(),
        )

    # ------------------------------------------------------------------
    # Core aggregation methods
    # ------------------------------------------------------------------

    def get_business_line_assets(self, business_line: str) -> float:
        """Total gross assets ($mm) for a given business line."""
        return sum(self.business_line_assets.get(business_line, {}).values())

    def get_total_assets(self) -> float:
        """Total gross assets across all business lines, $mm."""
        return sum(self.get_business_line_assets(bl) for bl in self.business_line_assets)

    def get_business_line_rwa(self, business_line: str) -> float:
        """RWA ($mm) for a business line under the standardized approach."""
        assets = self.business_line_assets.get(business_line, {})
        rwa = 0.0
        for asset_class, amount in assets.items():
            weight = self.risk_weights.get(asset_class, {}).get("base", 1.0)
            rwa += amount * weight
        return rwa

    def get_total_rwa(self) -> float:
        """Total RWA ($mm) across all business lines."""
        return sum(self.get_business_line_rwa(bl) for bl in self.business_line_assets)

    def get_rwa_by_asset_class(self) -> Dict[str, float]:
        """Bank-wide RWA aggregated by asset class (for treemap/heatmap)."""
        totals: Dict[str, float] = {}
        for bl_assets in self.business_line_assets.values():
            for asset_class, amount in bl_assets.items():
                weight = self.risk_weights.get(asset_class, {}).get("base", 1.0)
                totals[asset_class] = totals.get(asset_class, 0.0) + amount * weight
        return totals

    def get_capital_structure(self) -> Dict[str, float]:
        """Liability + equity structure of the balance sheet, $mm."""
        return dict(self.liabilities)

    def get_total_liabilities_and_equity(self) -> float:
        return sum(self.liabilities.values())

    def get_funding_profile(self) -> Dict[str, float]:
        """Bank-wide short-term vs long-term funding split in $mm.

        Short-term = wholesale overnight + wholesale 30-day.
        Long-term = wholesale 1y+, long-term debt, retail deposits, equity.
        """
        st = (
            self.liabilities.get("wholesale_funding_overnight", 0.0)
            + self.liabilities.get("wholesale_funding_30_day", 0.0)
        )
        lt = (
            self.liabilities.get("wholesale_funding_1y_plus", 0.0)
            + self.liabilities.get("long_term_debt", 0.0)
            + self.liabilities.get("retail_deposits", 0.0)
            + self.liabilities.get("equity_capital", 0.0)
        )
        total = st + lt
        return {
            "short_term": st,
            "long_term": lt,
            "short_term_pct": st / total if total else 0.0,
            "long_term_pct": lt / total if total else 0.0,
        }

    def get_business_line_funding(self, business_line: str) -> Dict[str, float]:
        """Notional short-term/long-term funding $mm implied for a line."""
        assets = self.get_business_line_assets(business_line)
        mix = self.funding_mix.get(business_line, {"short_term": 0.5, "long_term": 0.5})
        return {
            "short_term": assets * mix["short_term"],
            "long_term": assets * mix["long_term"],
        }

    def get_liquidity_classification(self, business_line: str) -> Dict[str, float]:
        """$mm of a business line's assets by HQLA liquidity classification."""
        assets = self.business_line_assets.get(business_line, {})
        out: Dict[str, float] = {}
        for asset_class, amount in assets.items():
            cls = ASSET_LIQUIDITY_CLASS.get(asset_class, "non_hqla")
            out[cls] = out.get(cls, 0.0) + amount
        return out

    # ------------------------------------------------------------------
    # Summary / reporting helpers
    # ------------------------------------------------------------------

    def summary_table(self) -> pd.DataFrame:
        """Business-line level summary: assets, RWA, density, revenue, costs."""
        rows = []
        for bl in self.business_line_assets:
            assets = self.get_business_line_assets(bl)
            rwa = self.get_business_line_rwa(bl)
            econ = self.business_line_economics.get(bl, {"revenue": 0.0, "costs": 0.0})
            rows.append({
                "Business Line": bl,
                "Gross Assets ($mm)": assets,
                "RWA ($mm)": rwa,
                "RWA Density": rwa / assets if assets else 0.0,
                "Revenue ($mm)": econ["revenue"],
                "Costs ($mm)": econ["costs"],
                "Pre-Tax Margin": (econ["revenue"] - econ["costs"]) / econ["revenue"] if econ["revenue"] else 0.0,
            })
        return pd.DataFrame(rows)

    def asset_class_treemap_data(self) -> pd.DataFrame:
        """Long-form DataFrame of (business line, asset class, RWA, assets)."""
        rows = []
        for bl, assets in self.business_line_assets.items():
            for asset_class, amount in assets.items():
                weight = self.risk_weights.get(asset_class, {}).get("base", 1.0)
                rows.append({
                    "Business Line": bl,
                    "Asset Class": asset_class.replace("_", " ").title(),
                    "Assets ($mm)": amount,
                    "RWA ($mm)": amount * weight,
                })
        return pd.DataFrame(rows)
