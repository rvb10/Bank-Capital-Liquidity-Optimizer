"""
capital.py
==========
Basel III regulatory capital framework: capital ratios, buffers, and
risk-weighted asset (RWA) calculations under both the Standardized and
Internal Ratings-Based (IRB) Foundation approaches.

References
----------
- Basel Committee on Banking Supervision, "Basel III: A global regulatory
  framework for more resilient banks and banking systems" (2011, rev. 2019).
- BCBS "Calculation of RWA for credit risk" (IRB formulas), CRE30-CRE36.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import norm

from config import (
    CAPITAL_CONSERVATION_BUFFER,
    COUNTERCYCLICAL_BUFFER,
    GSIB_SURCHARGE,
    MIN_CET1_RATIO,
    MIN_LEVERAGE_RATIO,
    MIN_TIER1_RATIO,
    MIN_TOTAL_CAPITAL_RATIO,
    TARGET_CET1_RATIO,
    TARGET_LEVERAGE_RATIO,
)

logger = logging.getLogger(__name__)

# Base-case regulatory capital stack for the illustrative $500bn bank ($mm).
# CET1 alone implies a ~14.8% CET1 ratio against ~$270bn base-case RWA,
# comfortably above the 13% management target.
DEFAULT_CAPITAL_STACK: Dict[str, float] = {
    "cet1_capital": 40_000.0,
    "at1_capital": 4_000.0,
    "tier2_capital": 5_000.0,
}

# Total leverage exposure measure is typically larger than on-balance-sheet
# assets (adds derivative add-ons and off-balance-sheet commitments).
LEVERAGE_EXPOSURE_ADD_ON: float = 1.12  # 12% add-on over total assets


@dataclass
class CapitalStructure:
    """Regulatory capital stack, $mm."""

    cet1_capital: float
    at1_capital: float
    tier2_capital: float

    @property
    def tier1_capital(self) -> float:
        return self.cet1_capital + self.at1_capital

    @property
    def total_capital(self) -> float:
        return self.tier1_capital + self.tier2_capital


class BaselIIICapital:
    """Basel III capital ratio, buffer, and RWA calculation engine."""

    def __init__(
        self,
        capital_stack: CapitalStructure | None = None,
        countercyclical_buffer: float = COUNTERCYCLICAL_BUFFER,
        gsib_surcharge: float = GSIB_SURCHARGE,
    ) -> None:
        self.capital_stack = capital_stack or CapitalStructure(**DEFAULT_CAPITAL_STACK)
        self.countercyclical_buffer = countercyclical_buffer
        self.gsib_surcharge = gsib_surcharge
        logger.info(
            "BaselIIICapital initialized: CET1=$%.0fmm, Tier1=$%.0fmm, Total=$%.0fmm",
            self.capital_stack.cet1_capital,
            self.capital_stack.tier1_capital,
            self.capital_stack.total_capital,
        )

    # ------------------------------------------------------------------
    # Ratios
    # ------------------------------------------------------------------

    @staticmethod
    def calculate_cet1_ratio(capital: float, rwa: float) -> float:
        """CET1 ratio = CET1 Capital / Total RWA."""
        if rwa <= 0:
            raise ValueError("RWA must be positive")
        return capital / rwa

    @staticmethod
    def calculate_tier1_ratio(tier1_capital: float, rwa: float) -> float:
        """Tier 1 ratio = Tier 1 Capital / Total RWA."""
        if rwa <= 0:
            raise ValueError("RWA must be positive")
        return tier1_capital / rwa

    @staticmethod
    def calculate_total_capital_ratio(total_capital: float, rwa: float) -> float:
        """Total Capital ratio = Total Capital / Total RWA."""
        if rwa <= 0:
            raise ValueError("RWA must be positive")
        return total_capital / rwa

    @staticmethod
    def calculate_leverage_ratio(tier1: float, exposure: float) -> float:
        """Leverage ratio = Tier 1 Capital / Total Exposure Measure."""
        if exposure <= 0:
            raise ValueError("Exposure measure must be positive")
        return tier1 / exposure

    def leverage_exposure_measure(self, total_assets: float) -> float:
        """Total leverage exposure ~ on-balance-sheet assets + add-ons."""
        return total_assets * LEVERAGE_EXPOSURE_ADD_ON

    # ------------------------------------------------------------------
    # Buffers & required ratios
    # ------------------------------------------------------------------

    def total_buffer_requirement(self) -> float:
        """Capital conservation + countercyclical + G-SIB buffers (stacked on CET1)."""
        return CAPITAL_CONSERVATION_BUFFER + self.countercyclical_buffer + self.gsib_surcharge

    def required_cet1_ratio(self) -> float:
        """Minimum Pillar 1 CET1 ratio plus all combined buffers."""
        return MIN_CET1_RATIO + self.total_buffer_requirement()

    def regulatory_minimums(self) -> Dict[str, float]:
        """Dict of regulatory minimum ratios including buffers, for reporting."""
        return {
            "cet1_ratio": self.required_cet1_ratio(),
            "tier1_ratio": MIN_TIER1_RATIO + self.total_buffer_requirement(),
            "total_capital_ratio": MIN_TOTAL_CAPITAL_RATIO + self.total_buffer_requirement(),
            "leverage_ratio": MIN_LEVERAGE_RATIO,
        }

    def management_targets(self) -> Dict[str, float]:
        """Management buffer targets used by the optimization engine."""
        return {
            "cet1_ratio": TARGET_CET1_RATIO,
            "leverage_ratio": TARGET_LEVERAGE_RATIO,
        }

    # ------------------------------------------------------------------
    # RWA — Standardized Approach
    # ------------------------------------------------------------------

    @staticmethod
    def calculate_rwa_standardized(
        assets: Dict[str, float], risk_weights: Dict[str, float]
    ) -> float:
        """RWA under the Standardized Approach: sum(exposure_i * risk_weight_i).

        Args:
            assets: exposure amount ($mm) by asset class.
            risk_weights: risk weight (0-1+ fraction) by asset class.
        """
        rwa = 0.0
        for asset_class, amount in assets.items():
            weight = risk_weights.get(asset_class, 1.0)
            rwa += amount * weight
        return rwa

    # ------------------------------------------------------------------
    # RWA — IRB Foundation Approach
    # ------------------------------------------------------------------

    @staticmethod
    def calculate_rwa_irb(
        pd: float, lgd: float, ead: float, maturity: float = 2.5
    ) -> Dict[str, float]:
        """RWA under the IRB Foundation Approach (Basel III corporate formula).

        Args:
            pd: Probability of Default (0 < pd < 1).
            lgd: Loss Given Default (0 < lgd <= 1).
            ead: Exposure at Default, $mm.
            maturity: Effective maturity in years (1-5, floored/capped internally).

        Returns:
            Dict with capital requirement (K), risk weight, and RWA ($mm).
        """
        if not (0 < pd < 1):
            raise ValueError("PD must be strictly between 0 and 1")
        if not (0 < lgd <= 1):
            raise ValueError("LGD must be in (0, 1]")
        if ead < 0:
            raise ValueError("EAD must be non-negative")

        m = float(np.clip(maturity, 1.0, 5.0))

        # Asset correlation R (corporate exposures, Basel III formula, CRE31)
        r = 0.12 * (1 - np.exp(-50 * pd)) / (1 - np.exp(-50)) + 0.24 * (
            1 - (1 - np.exp(-50 * pd)) / (1 - np.exp(-50))
        )

        # Maturity adjustment b(PD)
        b = (0.11852 - 0.05478 * np.log(pd)) ** 2
        maturity_adj = (1 + (m - 2.5) * b) / (1 - 1.5 * b)

        # Conditional expected loss via Vasicek single-factor model
        g_pd = norm.ppf(pd)
        g_999 = norm.ppf(0.999)
        conditional_pd = norm.cdf(
            (1 / np.sqrt(1 - r)) * g_pd + np.sqrt(r / (1 - r)) * g_999
        )

        capital_requirement_k = (lgd * conditional_pd - pd * lgd) * maturity_adj
        capital_requirement_k = max(capital_requirement_k, 0.0)

        risk_weight = capital_requirement_k * 12.5
        rwa = risk_weight * ead

        return {
            "correlation": r,
            "maturity_adjustment": maturity_adj,
            "capital_requirement_k": capital_requirement_k,
            "risk_weight": risk_weight,
            "rwa": rwa,
        }

    # ------------------------------------------------------------------
    # Capital requirement, adequacy & headroom
    # ------------------------------------------------------------------

    def calculate_capital_requirement(self, rwa: float) -> Dict[str, float]:
        """Minimum capital requirement (8% Pillar 1 + buffers) on given RWA."""
        pillar1 = rwa * MIN_TOTAL_CAPITAL_RATIO
        buffer_amount = rwa * self.total_buffer_requirement()
        return {
            "pillar1_requirement": pillar1,
            "buffer_requirement": buffer_amount,
            "total_requirement": pillar1 + buffer_amount,
        }

    def check_capital_adequacy(
        self, ratios: Dict[str, float], minimums: Dict[str, float] | None = None
    ) -> Dict[str, object]:
        """Check each capital ratio against its minimum.

        Returns a dict with an overall `adequate` bool and per-ratio breach detail.
        """
        minimums = minimums or self.regulatory_minimums()
        breaches = {}
        for key, min_value in minimums.items():
            actual = ratios.get(key)
            if actual is None:
                continue
            breached = actual < min_value
            breaches[key] = {
                "actual": actual,
                "minimum": min_value,
                "breached": breached,
                "margin": actual - min_value,
            }
        adequate = not any(v["breached"] for v in breaches.values())
        return {"adequate": adequate, "details": breaches}

    def calculate_capital_headroom(
        self, current_ratios: Dict[str, float], minimums: Dict[str, float] | None = None
    ) -> Dict[str, float]:
        """Headroom (actual - minimum) for each capital ratio, in ratio points."""
        minimums = minimums or self.regulatory_minimums()
        return {
            key: current_ratios[key] - minimums[key]
            for key in minimums
            if key in current_ratios
        }

    # ------------------------------------------------------------------
    # Convenience: full ratio bundle for a Bank instance
    # ------------------------------------------------------------------

    def compute_all_ratios(self, total_rwa: float, total_assets: float) -> Dict[str, float]:
        """Compute CET1, Tier1, Total Capital and Leverage ratios for a bank."""
        exposure = self.leverage_exposure_measure(total_assets)
        return {
            "cet1_ratio": self.calculate_cet1_ratio(self.capital_stack.cet1_capital, total_rwa),
            "tier1_ratio": self.calculate_tier1_ratio(self.capital_stack.tier1_capital, total_rwa),
            "total_capital_ratio": self.calculate_total_capital_ratio(
                self.capital_stack.total_capital, total_rwa
            ),
            "leverage_ratio": self.calculate_leverage_ratio(
                self.capital_stack.tier1_capital, exposure
            ),
        }
