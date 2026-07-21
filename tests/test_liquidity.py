"""Unit tests for models/liquidity.py — LCR and NSFR framework."""

from __future__ import annotations

import pytest

from models.balance_sheet import Bank
from models.liquidity import (
    LiquidityFramework,
    build_asset_portfolio_from_bank,
    build_funding_profile_from_bank,
    build_liability_profile_from_bank,
    build_rsf_asset_profile_from_bank,
)


@pytest.fixture
def framework() -> LiquidityFramework:
    return LiquidityFramework()


def test_hqla_no_haircut_on_level1(framework: LiquidityFramework):
    result = framework.calculate_hqla({"level_1": 1_000, "level_2a": 0, "level_2b": 0})
    assert result["level_1"] == pytest.approx(1_000)
    assert result["total_hqla"] == pytest.approx(1_000)


def test_hqla_level2a_haircut(framework: LiquidityFramework):
    result = framework.calculate_hqla({"level_1": 1_000, "level_2a": 100, "level_2b": 0})
    assert result["level_2a"] == pytest.approx(100 * 0.85)


def test_hqla_level2_cap_enforced(framework: LiquidityFramework):
    # Level 2 assets massively exceed 40% cap relative to level 1
    result = framework.calculate_hqla({"level_1": 100, "level_2a": 1_000, "level_2b": 0})
    level2_share = result["level_2a"] / result["total_hqla"]
    assert level2_share <= 0.40 + 1e-6


def test_hqla_level2b_cap_enforced(framework: LiquidityFramework):
    result = framework.calculate_hqla({"level_1": 1_000, "level_2a": 0, "level_2b": 1_000})
    level2b_share = result["level_2b"] / result["total_hqla"]
    assert level2b_share <= 0.15 + 1e-6


def test_net_cash_outflows_basic(framework: LiquidityFramework):
    profile = {"retail_deposits_stable": 1_000, "retail_deposits_less_stable": 500}
    result = framework.calculate_net_cash_outflows(profile)
    expected = 1_000 * 0.03 + 500 * 0.10
    assert result["gross_outflows"] == pytest.approx(expected)
    assert result["net_outflows"] == pytest.approx(expected)


def test_net_cash_outflows_inflow_cap(framework: LiquidityFramework):
    profile = {"wholesale_unsecured_non_operational": 1_000, "contractual_inflows": 10_000}
    result = framework.calculate_net_cash_outflows(profile)
    # inflows capped at 75% of gross outflows
    assert result["capped_inflows"] == pytest.approx(0.75 * result["gross_outflows"])
    assert result["net_outflows"] == pytest.approx(0.25 * result["gross_outflows"])


def test_lcr_calculation(framework: LiquidityFramework):
    lcr = framework.calculate_lcr(hqla=150, net_outflows=100)
    assert lcr == pytest.approx(1.5)


def test_lcr_zero_outflows_is_inf(framework: LiquidityFramework):
    assert framework.calculate_lcr(hqla=100, net_outflows=0) == float("inf")


def test_asf_calculation(framework: LiquidityFramework):
    profile = {"equity_capital": 100, "long_term_debt": 200, "wholesale_funding_lt_6m": 50}
    result = framework.calculate_asf(profile)
    expected = 100 * 1.0 + 200 * 1.0 + 50 * 0.0
    assert result["total_asf"] == pytest.approx(expected)


def test_rsf_calculation(framework: LiquidityFramework):
    profile = {"cash": 100, "corporate_loans_gt_1y": 200, "retail_mortgages": 300}
    result = framework.calculate_rsf(profile)
    expected = 100 * 0.0 + 200 * 0.85 + 300 * 0.65
    assert result["total_rsf"] == pytest.approx(expected)


def test_nsfr_calculation(framework: LiquidityFramework):
    nsfr = framework.calculate_nsfr(asf=120, rsf=100)
    assert nsfr == pytest.approx(1.2)


def test_check_liquidity_adequacy_pass(framework: LiquidityFramework):
    result = framework.check_liquidity_adequacy(lcr=1.15, nsfr=1.08)
    assert result["adequate"] is True


def test_check_liquidity_adequacy_breach(framework: LiquidityFramework):
    result = framework.check_liquidity_adequacy(lcr=0.85, nsfr=1.08)
    assert result["adequate"] is False
    assert result["lcr"]["breached"] is True
    assert result["nsfr"]["breached"] is False


def test_liquidity_headroom(framework: LiquidityFramework):
    headroom = framework.calculate_liquidity_headroom({"lcr": 1.20, "nsfr": 1.10})
    assert headroom["lcr_headroom_to_min"] == pytest.approx(0.20)
    assert headroom["nsfr_headroom_to_min"] == pytest.approx(0.10)


def test_bank_derived_lcr_above_zero():
    bank = Bank()
    framework = LiquidityFramework()
    hqla = framework.calculate_hqla(build_asset_portfolio_from_bank(bank))
    outflows = framework.calculate_net_cash_outflows(build_liability_profile_from_bank(bank))
    lcr = framework.calculate_lcr(hqla["total_hqla"], outflows["net_outflows"])
    assert lcr > 0.5  # sanity: bank has meaningful HQLA relative to outflows


def test_bank_derived_nsfr_above_zero():
    bank = Bank()
    framework = LiquidityFramework()
    asf = framework.calculate_asf(build_funding_profile_from_bank(bank))
    rsf = framework.calculate_rsf(build_rsf_asset_profile_from_bank(bank))
    nsfr = framework.calculate_nsfr(asf["total_asf"], rsf["total_rsf"])
    assert nsfr > 0.5
