"""
data.py
=======
Illustrative market data and regulatory parameter tables used across the
dashboard (yield curve, risk-weight schedule, runoff/ASF/RSF factor
tables). All values are static/hardcoded and intended for illustrative,
educational use rather than live market data.
"""

from __future__ import annotations

from typing import Dict

import pandas as pd

from config import (
    ASF_FACTORS,
    HQLA_HAIRCUTS,
    RISK_WEIGHTS,
    RSF_FACTORS,
    RUNOFF_RATES,
)

# Illustrative USD swap curve (annualized, %) as of the base-case date.
YIELD_CURVE: Dict[str, float] = {
    "1M": 4.30, "3M": 4.28, "6M": 4.20, "1Y": 4.05,
    "2Y": 3.90, "5Y": 3.95, "10Y": 4.10, "30Y": 4.25,
}

# Illustrative credit spread indices (bps over swaps) by rating bucket.
CREDIT_SPREADS: Dict[str, float] = {
    "AAA": 35, "AA": 55, "A": 80, "BBB": 130, "BB": 260, "B": 420,
}

# Illustrative implied volatility levels (%) by asset class, for SIMM vega context.
IMPLIED_VOL: Dict[str, float] = {
    "Interest Rates": 22.0, "Credit": 45.0, "Equity": 19.0, "FX": 9.5, "Commodity": 28.0,
}


def risk_weight_table() -> pd.DataFrame:
    """Basel III standardized-approach risk weight schedule as a DataFrame."""
    rows = [
        {"Asset Class": k.replace("_", " ").title(), "Min Weight": v["min"],
         "Max Weight": v["max"], "Base Weight": v["base"]}
        for k, v in RISK_WEIGHTS.items()
    ]
    return pd.DataFrame(rows)


def runoff_rate_table() -> pd.DataFrame:
    rows = [
        {"Category": k.replace("_", " ").title(), "Runoff / Drawdown Rate": v}
        for k, v in RUNOFF_RATES.items()
    ]
    return pd.DataFrame(rows)


def asf_factor_table() -> pd.DataFrame:
    rows = [{"Funding Category": k.replace("_", " ").title(), "ASF Factor": v} for k, v in ASF_FACTORS.items()]
    return pd.DataFrame(rows)


def rsf_factor_table() -> pd.DataFrame:
    rows = [{"Asset Category": k.replace("_", " ").title(), "RSF Factor": v} for k, v in RSF_FACTORS.items()]
    return pd.DataFrame(rows)


def hqla_haircut_table() -> pd.DataFrame:
    rows = [{"HQLA Level": k.replace("_", " ").title(), "Haircut": v} for k, v in HQLA_HAIRCUTS.items()]
    return pd.DataFrame(rows)


def yield_curve_table() -> pd.DataFrame:
    return pd.DataFrame({"Tenor": list(YIELD_CURVE.keys()), "Yield (%)": list(YIELD_CURVE.values())})
