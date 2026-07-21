"""
liquidity.py
============
Basel III liquidity framework: Liquidity Coverage Ratio (LCR) and Net
Stable Funding Ratio (NSFR).

References
----------
- BCBS "Basel III: The Liquidity Coverage Ratio and liquidity risk
  monitoring tools" (2013).
- BCBS "Basel III: the net stable funding ratio" (2014).
"""

from __future__ import annotations

import logging
from typing import Dict

from config import (
    ASF_FACTORS,
    HQLA_HAIRCUTS,
    HQLA_LEVEL2_CAP,
    HQLA_LEVEL2B_CAP,
    RSF_FACTORS,
    RUNOFF_RATES,
    TARGET_LCR,
    TARGET_NSFR,
)

logger = logging.getLogger(__name__)

MIN_LCR: float = 1.00
MIN_NSFR: float = 1.00


class LiquidityFramework:
    """LCR and NSFR calculation engine."""

    def __init__(self) -> None:
        logger.info("LiquidityFramework initialized")

    # ------------------------------------------------------------------
    # LCR — HQLA
    # ------------------------------------------------------------------

    @staticmethod
    def calculate_hqla(asset_portfolio: Dict[str, float]) -> Dict[str, float]:
        """Calculate stock of High Quality Liquid Assets (HQLA), $mm.

        Args:
            asset_portfolio: raw (pre-haircut) $mm by HQLA level, keys
                "level_1", "level_2a", "level_2b".

        Applies haircuts and the regulatory caps: Level 2 (2A+2B) capped
        at 40% of total HQLA, Level 2B capped at 15% of total HQLA.
        """
        level_1 = asset_portfolio.get("level_1", 0.0) * (1 - HQLA_HAIRCUTS["level_1"])
        level_2a = asset_portfolio.get("level_2a", 0.0) * (1 - HQLA_HAIRCUTS["level_2a"])
        level_2b = asset_portfolio.get("level_2b", 0.0) * (1 - HQLA_HAIRCUTS["level_2b"])

        # BCBS LCR cap methodology (paras 32-33): Level 2B capped at 15% of
        # total HQLA, and Level 2 (2A+2B) capped at 40% of total HQLA. Solved
        # via the standard closed-form ratio approach (15/85 and 40/60),
        # trimming Level 2B first if the combined Level 2 cap still binds.
        l2b_cap_ratio = HQLA_LEVEL2B_CAP / (1 - HQLA_LEVEL2B_CAP)  # 15/85
        adj_level_2b = min(level_2b, l2b_cap_ratio * (level_1 + level_2a))

        l2_cap_ratio = HQLA_LEVEL2_CAP / (1 - HQLA_LEVEL2_CAP)  # 40/60
        max_level_2_total = l2_cap_ratio * level_1

        if level_2a + adj_level_2b <= max_level_2_total:
            level_2a_final = level_2a
            level_2b_final = adj_level_2b
        else:
            level_2a_final = min(level_2a, max_level_2_total)
            level_2b_final = max(min(max_level_2_total - level_2a_final, adj_level_2b), 0.0)

        total_hqla = level_1 + level_2a_final + level_2b_final

        return {
            "level_1": level_1,
            "level_2a": level_2a_final,
            "level_2b": level_2b_final,
            "total_hqla": total_hqla,
        }

    # ------------------------------------------------------------------
    # LCR — Net Cash Outflows
    # ------------------------------------------------------------------

    @staticmethod
    def calculate_net_cash_outflows(liability_profile: Dict[str, float]) -> Dict[str, float]:
        """30-day stressed net cash outflows, $mm.

        Args:
            liability_profile: $mm balances by category matching
                config.RUNOFF_RATES keys, plus optional "derivatives_outflow"
                (pre-computed net collateral requirement) and
                "secured_inflows"/"other_inflows" (capped at 75% of outflows
                per Basel III inflow cap).
        """
        outflows = 0.0
        breakdown: Dict[str, float] = {}
        for category, rate in RUNOFF_RATES.items():
            if category == "derivatives_outflow_rate":
                continue
            balance = liability_profile.get(category, 0.0)
            amount = balance * rate
            breakdown[category] = amount
            outflows += amount

        derivatives_outflow = liability_profile.get("derivatives_outflow", 0.0)
        breakdown["derivatives_outflow"] = derivatives_outflow
        outflows += derivatives_outflow

        inflows = liability_profile.get("contractual_inflows", 0.0)
        capped_inflows = min(inflows, 0.75 * outflows) if outflows else 0.0

        net_outflows = max(outflows - capped_inflows, 0.0)

        return {
            "gross_outflows": outflows,
            "capped_inflows": capped_inflows,
            "net_outflows": net_outflows,
            "breakdown": breakdown,
        }

    @staticmethod
    def calculate_lcr(hqla: float, net_outflows: float) -> float:
        """LCR = HQLA / Net Cash Outflows."""
        if net_outflows <= 0:
            return float("inf")
        return hqla / net_outflows

    # ------------------------------------------------------------------
    # NSFR — ASF
    # ------------------------------------------------------------------

    @staticmethod
    def calculate_asf(funding_profile: Dict[str, float]) -> Dict[str, float]:
        """Available Stable Funding, $mm, applying config.ASF_FACTORS."""
        breakdown = {}
        total = 0.0
        for category, factor in ASF_FACTORS.items():
            balance = funding_profile.get(category, 0.0)
            amount = balance * factor
            breakdown[category] = amount
            total += amount
        return {"total_asf": total, "breakdown": breakdown}

    # ------------------------------------------------------------------
    # NSFR — RSF
    # ------------------------------------------------------------------

    @staticmethod
    def calculate_rsf(asset_profile: Dict[str, float]) -> Dict[str, float]:
        """Required Stable Funding, $mm, applying config.RSF_FACTORS."""
        breakdown = {}
        total = 0.0
        for category, factor in RSF_FACTORS.items():
            balance = asset_profile.get(category, 0.0)
            amount = balance * factor
            breakdown[category] = amount
            total += amount
        return {"total_rsf": total, "breakdown": breakdown}

    @staticmethod
    def calculate_nsfr(asf: float, rsf: float) -> float:
        """NSFR = ASF / RSF."""
        if rsf <= 0:
            return float("inf")
        return asf / rsf

    # ------------------------------------------------------------------
    # Adequacy & headroom
    # ------------------------------------------------------------------

    @staticmethod
    def check_liquidity_adequacy(lcr: float, nsfr: float) -> Dict[str, object]:
        """Check LCR and NSFR against the 100% regulatory minimum."""
        lcr_ok = lcr >= MIN_LCR
        nsfr_ok = nsfr >= MIN_NSFR
        return {
            "adequate": lcr_ok and nsfr_ok,
            "lcr": {"actual": lcr, "minimum": MIN_LCR, "breached": not lcr_ok},
            "nsfr": {"actual": nsfr, "minimum": MIN_NSFR, "breached": not nsfr_ok},
        }

    @staticmethod
    def calculate_liquidity_headroom(current_metrics: Dict[str, float]) -> Dict[str, float]:
        """Headroom vs. both the 100% regulatory minimum and management targets."""
        return {
            "lcr_headroom_to_min": current_metrics.get("lcr", 0.0) - MIN_LCR,
            "nsfr_headroom_to_min": current_metrics.get("nsfr", 0.0) - MIN_NSFR,
            "lcr_headroom_to_target": current_metrics.get("lcr", 0.0) - TARGET_LCR,
            "nsfr_headroom_to_target": current_metrics.get("nsfr", 0.0) - TARGET_NSFR,
        }


# ---------------------------------------------------------------------------
# Helpers to derive liquidity inputs from a Bank balance sheet
# ---------------------------------------------------------------------------

def asset_portfolio_for_assets(assets: Dict[str, float]) -> Dict[str, float]:
    """Map a raw {asset_class: $mm} dict into HQLA level buckets."""
    from models.balance_sheet import ASSET_LIQUIDITY_CLASS

    portfolio = {"level_1": 0.0, "level_2a": 0.0, "level_2b": 0.0}
    for asset_class, amount in assets.items():
        cls = ASSET_LIQUIDITY_CLASS.get(asset_class, "non_hqla")
        if cls in portfolio:
            portfolio[cls] += amount
    return portfolio


def build_asset_portfolio_from_bank(bank) -> Dict[str, float]:
    """Aggregate a Bank's assets into HQLA level buckets."""
    portfolio = {"level_1": 0.0, "level_2a": 0.0, "level_2b": 0.0}
    for bl_assets in bank.business_line_assets.values():
        line_portfolio = asset_portfolio_for_assets(bl_assets)
        for cls, amount in line_portfolio.items():
            portfolio[cls] += amount
    return portfolio


def build_liability_profile_from_bank(bank) -> Dict[str, float]:
    """Map a Bank's liabilities into 30-day LCR runoff categories.

    Retail deposits are split 80/20 stable/less-stable; wholesale overnight
    funding is treated as non-operational unsecured; wholesale 30-day funding
    is split evenly between unsecured non-operational and secured; committed
    facilities and derivatives outflows are sized off total assets as a
    simplified proxy for off-balance-sheet commitments.
    """
    liab = bank.liabilities
    total_assets = bank.get_total_assets()
    retail = liab.get("retail_deposits", 0.0)
    wholesale_on = liab.get("wholesale_funding_overnight", 0.0)
    wholesale_30d = liab.get("wholesale_funding_30_day", 0.0)

    return {
        "retail_deposits_stable": retail * 0.80,
        "retail_deposits_less_stable": retail * 0.20,
        "wholesale_unsecured_operational": wholesale_30d * 0.30,
        "wholesale_unsecured_non_operational": wholesale_on + wholesale_30d * 0.30,
        "wholesale_secured": wholesale_30d * 0.40,
        "committed_credit_facilities_retail": total_assets * 0.02,
        "committed_credit_facilities_wholesale": total_assets * 0.03,
        "committed_liquidity_facilities": total_assets * 0.005,
        "derivatives_outflow": total_assets * 0.01,
        "contractual_inflows": total_assets * 0.015,
    }


def build_funding_profile_from_bank(bank) -> Dict[str, float]:
    """Map a Bank's liabilities into NSFR ASF categories."""
    liab = bank.liabilities
    retail = liab.get("retail_deposits", 0.0)
    return {
        "equity_capital": liab.get("equity_capital", 0.0),
        "long_term_debt": liab.get("long_term_debt", 0.0) + liab.get("wholesale_funding_1y_plus", 0.0),
        "retail_deposits_stable": retail * 0.80,
        "retail_deposits_less_stable": retail * 0.20,
        "wholesale_funding_6_12m": liab.get("wholesale_funding_30_day", 0.0) * 0.5,
        "wholesale_funding_lt_6m": liab.get("wholesale_funding_overnight", 0.0)
        + liab.get("wholesale_funding_30_day", 0.0) * 0.5,
        "wholesale_funding_lt_6m_secured": 0.0,
    }


RSF_ASSET_CLASS_MAPPING: Dict[str, str] = {
    "cash": "cash",
    "reverse_repo": "short_term_securities",
    "government_bonds": "government_bonds",
    "corporate_bonds_ig": "short_term_securities",
    "corporate_bonds_hy": "other_assets",
    "equities": "equities_hqla",
    "derivatives": "derivatives",
    "corporate_loans": "corporate_loans_gt_1y",
    "retail_mortgages": "retail_mortgages",
    "retail_loans": "retail_loans",
}


def rsf_asset_profile_for_assets(assets: Dict[str, float]) -> Dict[str, float]:
    """Map a raw {asset_class: $mm} dict into NSFR RSF categories."""
    totals: Dict[str, float] = {
        "cash": 0.0, "short_term_securities": 0.0, "government_bonds": 0.0,
        "corporate_loans_lt_1y": 0.0, "corporate_loans_gt_1y": 0.0,
        "retail_mortgages": 0.0, "retail_loans": 0.0, "derivatives": 0.0,
        "equities_hqla": 0.0, "other_assets": 0.0,
    }
    for asset_class, amount in assets.items():
        key = RSF_ASSET_CLASS_MAPPING.get(asset_class, "other_assets")
        totals[key] += amount
    return totals


def build_rsf_asset_profile_from_bank(bank) -> Dict[str, float]:
    """Map a Bank's assets into NSFR RSF categories."""
    totals: Dict[str, float] = {
        "cash": 0.0, "short_term_securities": 0.0, "government_bonds": 0.0,
        "corporate_loans_lt_1y": 0.0, "corporate_loans_gt_1y": 0.0,
        "retail_mortgages": 0.0, "retail_loans": 0.0, "derivatives": 0.0,
        "equities_hqla": 0.0, "other_assets": 0.0,
    }
    for bl_assets in bank.business_line_assets.values():
        line_totals = rsf_asset_profile_for_assets(bl_assets)
        for key, amount in line_totals.items():
            totals[key] += amount
    return totals
