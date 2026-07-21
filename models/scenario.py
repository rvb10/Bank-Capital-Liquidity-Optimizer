"""
scenario.py
===========
Stress testing and scenario analysis engine. Applies market, liquidity,
and regulatory-change shocks to a Bank instance and re-computes capital
ratios, liquidity ratios, business-line P&L, required capital actions,
and an estimated recovery path.

Scenarios (see config.SCENARIOS):
    1. Base Case
    2. Market Shock (CCAR Severely Adverse)
    3. Liquidity Stress
    4. Regulatory Change (Basel IV output floor)
    5. Combined Stress
"""

from __future__ import annotations

import copy
import logging
from typing import Dict, List

import pandas as pd

from config import HURDLE_RATE, SCENARIOS, StressScenario
from models.capital import BaselIIICapital
from models.liquidity import (
    LiquidityFramework,
    build_asset_portfolio_from_bank,
    build_funding_profile_from_bank,
    build_liability_profile_from_bank,
    build_rsf_asset_profile_from_bank,
)
from models.raroc import RAROCEngine

logger = logging.getLogger(__name__)

# Simplified interest-rate / credit-spread duration assumptions (years) used
# to translate rate and credit-spread shocks into mark-to-market P&L.
RATE_DURATION: Dict[str, float] = {
    "government_bonds": 5.0, "corporate_bonds_ig": 4.5, "corporate_bonds_hy": 3.5, "derivatives": 3.0,
}
CREDIT_DURATION: Dict[str, float] = {
    "corporate_bonds_ig": 4.0, "corporate_bonds_hy": 3.5,
}
# Banking-book loans are held at amortized cost, not fair value, so CCAR-style
# stress is expressed as an incremental credit-loss (provisioning) rate rather
# than duration-based mark-to-market, scaled by scenario severity (credit
# spread shock relative to the 300bps severely-adverse anchor).
CREDIT_STRESS_LOSS_RATE: Dict[str, float] = {
    "corporate_loans": 0.040, "retail_mortgages": 0.025, "retail_loans": 0.050,
}
DERIVATIVES_EQUITY_BETA: float = 0.35
FX_EXPOSURE_PCT: float = 0.10
# Fraction of gross MTM shock that flows through to P&L after hedging /
# netting (banks hedge a substantial share of trading-book market risk).
MTM_HEDGE_DISCOUNT: float = 0.50
RETAINED_EARNINGS_RETENTION: float = 0.55  # % of net income retained to rebuild capital


class ScenarioEngine:
    """Applies stress scenarios to a Bank and reports the regulatory/P&L impact."""

    def __init__(self, bank) -> None:
        self.bank = bank
        self.capital_engine = BaselIIICapital()
        self.liquidity_engine = LiquidityFramework()
        self.raroc_engine = RAROCEngine(bank)

    # ------------------------------------------------------------------
    # Market shock P&L
    # ------------------------------------------------------------------

    def _business_line_market_pnl(self, business_line: str, scenario: StressScenario) -> float:
        """P&L impact ($mm) for one business line under a market shock.

        Trading/AFS book positions (equities, bonds, derivatives) take a
        hedged mark-to-market hit; banking-book loans take an incremental
        credit-loss provision instead of a price shock.
        """
        assets = self.bank.business_line_assets.get(business_line, {})
        severity = min(scenario.credit_spread_shock_bps / 300, 1.0) if scenario.credit_spread_shock_bps else 0.0
        mtm_impact = 0.0
        credit_provision_impact = 0.0

        for asset_class, amount in assets.items():
            if asset_class == "equities":
                mtm_impact += amount * scenario.equity_shock
            if asset_class == "derivatives":
                mtm_impact += amount * DERIVATIVES_EQUITY_BETA * scenario.equity_shock

            rate_dur = RATE_DURATION.get(asset_class)
            if rate_dur:
                mtm_impact += -amount * rate_dur * (scenario.rate_shock_bps / 10_000)

            credit_dur = CREDIT_DURATION.get(asset_class)
            if credit_dur:
                mtm_impact += -amount * credit_dur * (scenario.credit_spread_shock_bps / 10_000)

            mtm_impact += amount * FX_EXPOSURE_PCT * scenario.fx_shock

            loss_rate = CREDIT_STRESS_LOSS_RATE.get(asset_class)
            if loss_rate:
                credit_provision_impact += -amount * loss_rate * severity

        return mtm_impact * MTM_HEDGE_DISCOUNT + credit_provision_impact

    def market_shock_pnl_by_line(self, scenario: StressScenario) -> Dict[str, float]:
        return {bl: self._business_line_market_pnl(bl, scenario) for bl in self.bank.business_line_assets}

    # ------------------------------------------------------------------
    # Capital impact
    # ------------------------------------------------------------------

    def capital_impact(self, scenario: StressScenario) -> Dict[str, object]:
        """Stressed CET1 / leverage ratios under the scenario."""
        pnl_by_line = self.market_shock_pnl_by_line(scenario)
        total_pnl = sum(pnl_by_line.values())

        base_rwa = self.bank.get_total_rwa()
        base_assets = self.bank.get_total_assets()

        stressed_rwa = base_rwa * (1 + scenario.rwa_inflation)
        # Asset losses shrink the balance sheet modestly (simplified 1:1 pass-through)
        stressed_assets = max(base_assets + total_pnl, 1.0)

        cet1_capital = self.capital_engine.capital_stack.cet1_capital + total_pnl
        tier1_capital = self.capital_engine.capital_stack.tier1_capital + total_pnl

        exposure = self.capital_engine.leverage_exposure_measure(stressed_assets)

        cet1_ratio = cet1_capital / stressed_rwa if stressed_rwa else 0.0
        leverage_ratio = tier1_capital / exposure if exposure else 0.0

        base_ratios = self.capital_engine.compute_all_ratios(base_rwa, base_assets)

        return {
            "total_pnl": total_pnl,
            "pnl_by_line": pnl_by_line,
            "base_cet1_ratio": base_ratios["cet1_ratio"],
            "stressed_cet1_ratio": cet1_ratio,
            "base_leverage_ratio": base_ratios["leverage_ratio"],
            "stressed_leverage_ratio": leverage_ratio,
            "base_rwa": base_rwa,
            "stressed_rwa": stressed_rwa,
            "stressed_cet1_capital": cet1_capital,
            "stressed_tier1_capital": tier1_capital,
        }

    # ------------------------------------------------------------------
    # Liquidity impact
    # ------------------------------------------------------------------

    def liquidity_impact(self, scenario: StressScenario) -> Dict[str, object]:
        """Stressed LCR / NSFR under the scenario."""
        asset_portfolio = build_asset_portfolio_from_bank(self.bank)
        # Market shock haircuts equities/corp-bond HQLA components further
        if scenario.equity_shock or scenario.credit_spread_shock_bps:
            asset_portfolio = dict(asset_portfolio)
            asset_portfolio["level_2b"] *= (1 + scenario.equity_shock * 0.5)
            asset_portfolio["level_2a"] *= (1 - min(scenario.credit_spread_shock_bps / 10_000, 0.20))

        hqla = self.liquidity_engine.calculate_hqla(asset_portfolio)

        liability_profile = dict(build_liability_profile_from_bank(self.bank))
        if scenario.retail_deposit_outflow:
            extra_retail_outflow = (
                liability_profile["retail_deposits_stable"] + liability_profile["retail_deposits_less_stable"]
            ) * scenario.retail_deposit_outflow
        else:
            extra_retail_outflow = 0.0

        if scenario.wholesale_funding_closure:
            liability_profile["wholesale_unsecured_non_operational"] *= 2.0
            liability_profile["wholesale_secured"] *= 1.5

        if scenario.facility_drawdown_rate:
            for key in ("committed_credit_facilities_retail", "committed_credit_facilities_wholesale",
                        "committed_liquidity_facilities"):
                liability_profile[key] = liability_profile[key] * (
                    scenario.facility_drawdown_rate / 0.10 if scenario.facility_drawdown_rate else 1.0
                )

        outflows = self.liquidity_engine.calculate_net_cash_outflows(liability_profile)
        net_outflows = outflows["net_outflows"] + extra_retail_outflow

        lcr = self.liquidity_engine.calculate_lcr(hqla["total_hqla"], net_outflows)

        funding_profile = dict(build_funding_profile_from_bank(self.bank))
        if scenario.retail_deposit_outflow:
            funding_profile["retail_deposits_stable"] *= (1 - scenario.retail_deposit_outflow)
            funding_profile["retail_deposits_less_stable"] *= (1 - scenario.retail_deposit_outflow)
        if scenario.wholesale_funding_closure:
            funding_profile["wholesale_funding_lt_6m"] = 0.0

        asf = self.liquidity_engine.calculate_asf(funding_profile)
        rsf_profile = build_rsf_asset_profile_from_bank(self.bank)
        rsf = self.liquidity_engine.calculate_rsf(rsf_profile)
        nsfr = self.liquidity_engine.calculate_nsfr(asf["total_asf"], rsf["total_rsf"])

        base_hqla = self.liquidity_engine.calculate_hqla(build_asset_portfolio_from_bank(self.bank))
        base_outflows = self.liquidity_engine.calculate_net_cash_outflows(
            build_liability_profile_from_bank(self.bank)
        )
        base_lcr = self.liquidity_engine.calculate_lcr(base_hqla["total_hqla"], base_outflows["net_outflows"])
        base_asf = self.liquidity_engine.calculate_asf(build_funding_profile_from_bank(self.bank))
        base_nsfr = self.liquidity_engine.calculate_nsfr(base_asf["total_asf"], rsf["total_rsf"])

        return {
            "base_lcr": base_lcr, "stressed_lcr": lcr,
            "base_nsfr": base_nsfr, "stressed_nsfr": nsfr,
            "stressed_hqla": hqla["total_hqla"], "stressed_net_outflows": net_outflows,
            "stressed_asf": asf["total_asf"], "stressed_rsf": rsf["total_rsf"],
        }

    # ------------------------------------------------------------------
    # Required capital actions & recovery
    # ------------------------------------------------------------------

    def required_capital_actions(self, capital_result: Dict[str, object], target_cet1: float = 0.13) -> Dict[str, object]:
        """Capital shortfall vs. management target and possible remediation actions."""
        required_capital = target_cet1 * capital_result["stressed_rwa"]
        shortfall = max(required_capital - capital_result["stressed_cet1_capital"], 0.0)

        if shortfall <= 0:
            return {"shortfall": 0.0, "actions": ["No action required — capital ratios remain above target."]}

        rwa_reduction_needed = shortfall / target_cet1
        actions = [
            f"Raise ${shortfall:,.0f}mm of new CET1 capital (equity issuance / retained earnings acceleration).",
            f"Reduce RWA by ${rwa_reduction_needed:,.0f}mm (deleveraging, asset sales, or RWA-efficient hedging) "
            f"to restore the {target_cet1:.1%} CET1 target without new capital.",
            "Suspend buybacks / reduce dividend payout to accelerate retained-earnings capital build.",
        ]
        return {"shortfall": shortfall, "rwa_reduction_needed": rwa_reduction_needed, "actions": actions}

    def recovery_time_quarters(self, shortfall: float) -> float:
        """Estimated quarters to close a capital shortfall via retained earnings."""
        if shortfall <= 0:
            return 0.0
        raroc_results = self.raroc_engine.calculate_all_raroc()
        annual_net_income = sum(r.net_income for r in raroc_results.values())
        quarterly_retained = max(annual_net_income * RETAINED_EARNINGS_RETENTION / 4, 1e-6)
        return shortfall / quarterly_retained

    # ------------------------------------------------------------------
    # Business line viability
    # ------------------------------------------------------------------

    def business_line_viability(self, scenario: StressScenario) -> pd.DataFrame:
        """Post-stress RAROC and viability flag per business line."""
        pnl_by_line = self.market_shock_pnl_by_line(scenario)
        raroc_results = self.raroc_engine.calculate_all_raroc()
        rows = []
        for bl, r in raroc_results.items():
            stressed_pretax = (r.revenue - r.operating_costs - r.funding_cost - r.expected_loss) + pnl_by_line[bl]
            stressed_raroc = stressed_pretax / r.economic_capital if r.economic_capital else 0.0
            rows.append({
                "Business Line": bl,
                "Base RAROC": r.raroc,
                "Stressed RAROC": stressed_raroc,
                "P&L Shock ($mm)": pnl_by_line[bl],
                "Viable": stressed_raroc >= 0,
            })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Full scenario run
    # ------------------------------------------------------------------

    def run_scenario(self, scenario_key: str, target_cet1: float = 0.13) -> Dict[str, object]:
        """Run a full scenario and return capital, liquidity, P&L and recovery results."""
        scenario = SCENARIOS[scenario_key]
        capital_result = self.capital_impact(scenario)
        liquidity_result = self.liquidity_impact(scenario)
        actions = self.required_capital_actions(capital_result, target_cet1)
        recovery_quarters = self.recovery_time_quarters(actions["shortfall"])
        viability = self.business_line_viability(scenario)

        return {
            "scenario": scenario.name,
            "description": scenario.description,
            "capital": capital_result,
            "liquidity": liquidity_result,
            "actions": actions,
            "recovery_quarters": recovery_quarters,
            "viability": viability,
        }

    def run_all_scenarios(self, target_cet1: float = 0.13) -> pd.DataFrame:
        """Summary table across all scenarios."""
        rows = []
        for key in SCENARIOS:
            result = self.run_scenario(key, target_cet1)
            rows.append({
                "Scenario": result["scenario"],
                "CET1 Ratio": result["capital"]["stressed_cet1_ratio"],
                "Leverage Ratio": result["capital"]["stressed_leverage_ratio"],
                "LCR": result["liquidity"]["stressed_lcr"],
                "NSFR": result["liquidity"]["stressed_nsfr"],
                "Total P&L ($mm)": result["capital"]["total_pnl"],
                "Capital Shortfall ($mm)": result["actions"]["shortfall"],
                "Recovery (Quarters)": result["recovery_quarters"],
            })
        return pd.DataFrame(rows)

    def scenario_impact_matrix(self) -> pd.DataFrame:
        """Business-line x scenario P&L impact matrix, for heatmap visualization."""
        rows = []
        for key, scenario in SCENARIOS.items():
            pnl_by_line = self.market_shock_pnl_by_line(scenario)
            row = {"Scenario": scenario.name}
            row.update(pnl_by_line)
            rows.append(row)
        return pd.DataFrame(rows).set_index("Scenario")
