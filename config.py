"""
config.py
=========
Central configuration for the Bank Capital & Liquidity Optimization Engine.

All regulatory parameters, hardcoded market data and business-line
definitions live here so that every model module (capital, liquidity,
margin, optimization, scenario, raroc) can be driven from a single,
auditable source of truth. Values are illustrative, Basel III / CRR2
consistent parameters for a mid-sized global investment bank and are
NOT sourced from any single real institution's disclosures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

# ---------------------------------------------------------------------------
# Business lines
# ---------------------------------------------------------------------------

BUSINESS_LINES: List[str] = [
    "Equities Trading",
    "Fixed Income Trading",
    "Derivatives",
    "Corporate Lending",
    "Retail Banking",
]

# ---------------------------------------------------------------------------
# Basel III capital parameters
# ---------------------------------------------------------------------------

MIN_CET1_RATIO: float = 0.045          # Pillar 1 minimum
MIN_TIER1_RATIO: float = 0.06
MIN_TOTAL_CAPITAL_RATIO: float = 0.08
MIN_LEVERAGE_RATIO: float = 0.03

CAPITAL_CONSERVATION_BUFFER: float = 0.025
COUNTERCYCLICAL_BUFFER: float = 0.01           # base case, 0-2.5% range
GSIB_SURCHARGE: float = 0.02                   # base case, 1-3.5% range

# Management targets used by the optimization engine (above regulatory mins)
TARGET_CET1_RATIO: float = 0.13
TARGET_LEVERAGE_RATIO: float = 0.04
TARGET_LCR: float = 1.10
TARGET_NSFR: float = 1.05

# Basel III risk weights by asset class (standardized approach)
# Represented as (min, max) ranges; a representative "base" weight is used
# for balance-sheet construction.
RISK_WEIGHTS: Dict[str, Dict[str, float]] = {
    "cash": {"min": 0.00, "max": 0.00, "base": 0.00},
    "government_bonds": {"min": 0.00, "max": 0.20, "base": 0.00},
    "corporate_bonds_ig": {"min": 0.20, "max": 0.60, "base": 0.50},
    "corporate_bonds_hy": {"min": 0.60, "max": 1.00, "base": 1.00},
    "equities": {"min": 1.00, "max": 3.00, "base": 1.50},
    "derivatives": {"min": 0.20, "max": 1.50, "base": 0.50},
    "retail_mortgages": {"min": 0.35, "max": 0.75, "base": 0.35},
    "corporate_loans": {"min": 0.65, "max": 1.50, "base": 1.00},
    "retail_loans": {"min": 0.75, "max": 1.50, "base": 0.75},
    "reverse_repo": {"min": 0.00, "max": 0.20, "base": 0.10},
}

# IRB Foundation approach constants
IRB_CORRELATION_MIN: float = 0.12
IRB_CORRELATION_MAX: float = 0.24
IRB_MATURITY_ADJ_B_COEFFS: tuple = (0.11852, 0.05478)  # (a, b) style constants for b(PD)

# ---------------------------------------------------------------------------
# Liquidity parameters (LCR / NSFR)
# ---------------------------------------------------------------------------

HQLA_HAIRCUTS: Dict[str, float] = {
    "level_1": 0.00,
    "level_2a": 0.15,
    "level_2b": 0.50,   # worst-case within 25-50% band, applied to equities/lower-rated corp bonds
}
HQLA_LEVEL2_CAP: float = 0.40       # Level 2 (2A+2B) capped at 40% of total HQLA
HQLA_LEVEL2B_CAP: float = 0.15      # Level 2B capped at 15% of total HQLA

RUNOFF_RATES: Dict[str, float] = {
    "retail_deposits_stable": 0.03,
    "retail_deposits_less_stable": 0.10,
    "wholesale_unsecured_operational": 0.25,
    "wholesale_unsecured_non_operational": 1.00,
    "wholesale_secured": 0.25,
    "committed_credit_facilities_retail": 0.05,
    "committed_credit_facilities_wholesale": 0.40,
    "committed_liquidity_facilities": 1.00,
    "derivatives_outflow_rate": 1.00,  # applied to net collateral requirement estimate
}

ASF_FACTORS: Dict[str, float] = {
    "equity_capital": 1.00,
    "long_term_debt": 1.00,          # > 1yr
    "retail_deposits_stable": 0.95,
    "retail_deposits_less_stable": 0.90,
    "wholesale_funding_6_12m": 0.50,
    "wholesale_funding_lt_6m": 0.00,  # <6m unsecured wholesale gets 0% ASF (overnight/short)
    "wholesale_funding_lt_6m_secured": 0.50,
}

RSF_FACTORS: Dict[str, float] = {
    "cash": 0.00,
    "short_term_securities": 0.15,
    "government_bonds": 0.05,
    "corporate_loans_lt_1y": 0.50,
    "corporate_loans_gt_1y": 0.85,
    "retail_mortgages": 0.65,
    "retail_loans": 0.85,
    "derivatives": 1.00,
    "equities_hqla": 0.50,
    "other_assets": 1.00,
}

# ---------------------------------------------------------------------------
# SIMM (margin.py) parameters
# ---------------------------------------------------------------------------

SIMM_ASSET_CLASSES: List[str] = ["Interest Rates", "Credit", "Equity", "FX", "Commodity"]

# Illustrative SIMM-style risk weights (bp / vol pts) per asset class
SIMM_DELTA_RISK_WEIGHTS: Dict[str, float] = {
    "Interest Rates": 65.0,
    "Credit": 85.0,
    "Equity": 28.0,
    "FX": 10.5,
    "Commodity": 19.0,
}
SIMM_VEGA_RISK_WEIGHTS: Dict[str, float] = {
    "Interest Rates": 0.18,
    "Credit": 0.27,
    "Equity": 0.28,
    "FX": 0.16,
    "Commodity": 0.35,
}
SIMM_CURVATURE_SCALAR: float = 0.5

# Cross asset-class correlation matrix (symmetric, illustrative SIMM-like values)
SIMM_CROSS_CORRELATIONS: Dict[str, Dict[str, float]] = {
    "Interest Rates": {"Interest Rates": 1.00, "Credit": 0.27, "Equity": 0.18, "FX": 0.23, "Commodity": 0.30},
    "Credit":         {"Interest Rates": 0.27, "Credit": 1.00, "Equity": 0.35, "FX": 0.18, "Commodity": 0.22},
    "Equity":         {"Interest Rates": 0.18, "Credit": 0.35, "Equity": 1.00, "FX": 0.15, "Commodity": 0.25},
    "FX":             {"Interest Rates": 0.23, "Credit": 0.18, "Equity": 0.15, "FX": 1.00, "Commodity": 0.20},
    "Commodity":      {"Interest Rates": 0.30, "Credit": 0.22, "Equity": 0.25, "FX": 0.20, "Commodity": 1.00},
}

# ---------------------------------------------------------------------------
# RAROC / business economics parameters
# ---------------------------------------------------------------------------

HURDLE_RATE: float = 0.10          # 10% RAROC hurdle
RISK_FREE_RATE: float = 0.045
FTP_TERM_LIQUIDITY_SPREAD: Dict[str, float] = {
    "overnight": 0.0010,
    "30_day": 0.0025,
    "1_year_plus": 0.0060,
    "long_term_debt": 0.0090,
    "equity": 0.0000,
}

# VaR multiplier used to convert 1-day VaR to economic capital equivalent
VAR_SCALING_FACTOR: float = 2.33 * (10 ** 0.5)  # 99% 1-tail, 10-day scaling

# ---------------------------------------------------------------------------
# Stress scenario parameters
# ---------------------------------------------------------------------------

@dataclass
class StressScenario:
    name: str
    equity_shock: float = 0.0          # e.g. -0.40
    rate_shock_bps: float = 0.0        # e.g. +200
    credit_spread_shock_bps: float = 0.0
    fx_shock: float = 0.0
    retail_deposit_outflow: float = 0.0
    wholesale_funding_closure: bool = False
    facility_drawdown_rate: float = 0.0
    rwa_inflation: float = 0.0         # Basel IV output floor impact
    description: str = ""


SCENARIOS: Dict[str, StressScenario] = {
    "base_case": StressScenario(
        name="Base Case",
        description="Current market conditions, no shocks applied.",
    ),
    "market_shock": StressScenario(
        name="Market Shock (CCAR Severely Adverse)",
        equity_shock=-0.40,
        rate_shock_bps=200,
        credit_spread_shock_bps=300,
        fx_shock=-0.15,
        description="CCAR-style severely adverse market shock.",
    ),
    "liquidity_stress": StressScenario(
        name="Liquidity Stress",
        retail_deposit_outflow=0.10,
        wholesale_funding_closure=True,
        facility_drawdown_rate=0.50,
        description="Idiosyncratic + market-wide liquidity stress, 30-day horizon.",
    ),
    "basel_iv": StressScenario(
        name="Regulatory Change (Basel IV Output Floor)",
        rwa_inflation=0.25,
        description="Basel IV output floor phased in at 72.5%, ~25% average RWA inflation.",
    ),
    "combined_stress": StressScenario(
        name="Combined Stress",
        equity_shock=-0.40,
        rate_shock_bps=200,
        credit_spread_shock_bps=300,
        fx_shock=-0.15,
        retail_deposit_outflow=0.10,
        wholesale_funding_closure=True,
        facility_drawdown_rate=0.50,
        rwa_inflation=0.25,
        description="Simultaneous market shock, liquidity stress and Basel IV inflation.",
    ),
}

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

LOG_LEVEL: str = "INFO"
LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
