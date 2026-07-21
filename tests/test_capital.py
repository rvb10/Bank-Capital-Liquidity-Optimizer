"""Unit tests for models/capital.py — Basel III capital framework."""

from __future__ import annotations

import pytest

from models.capital import BaselIIICapital, CapitalStructure
from models.balance_sheet import Bank


@pytest.fixture
def capital_engine() -> BaselIIICapital:
    return BaselIIICapital(CapitalStructure(cet1_capital=40_000, at1_capital=4_000, tier2_capital=5_000))


def test_cet1_ratio_basic():
    ratio = BaselIIICapital.calculate_cet1_ratio(capital=40_000, rwa=270_000)
    assert ratio == pytest.approx(40_000 / 270_000)


def test_cet1_ratio_zero_rwa_raises():
    with pytest.raises(ValueError):
        BaselIIICapital.calculate_cet1_ratio(capital=100, rwa=0)


def test_tier1_ratio(capital_engine: BaselIIICapital):
    ratio = capital_engine.calculate_tier1_ratio(capital_engine.capital_stack.tier1_capital, 250_000)
    assert ratio == pytest.approx(44_000 / 250_000)


def test_total_capital_ratio(capital_engine: BaselIIICapital):
    ratio = capital_engine.calculate_total_capital_ratio(capital_engine.capital_stack.total_capital, 250_000)
    assert ratio == pytest.approx(49_000 / 250_000)


def test_leverage_ratio():
    ratio = BaselIIICapital.calculate_leverage_ratio(tier1=44_000, exposure=560_000)
    assert ratio == pytest.approx(44_000 / 560_000)


def test_leverage_ratio_zero_exposure_raises():
    with pytest.raises(ValueError):
        BaselIIICapital.calculate_leverage_ratio(tier1=100, exposure=0)


def test_capital_structure_properties():
    stack = CapitalStructure(cet1_capital=40_000, at1_capital=4_000, tier2_capital=5_000)
    assert stack.tier1_capital == 44_000
    assert stack.total_capital == 49_000


def test_required_cet1_ratio_includes_buffers(capital_engine: BaselIIICapital):
    required = capital_engine.required_cet1_ratio()
    # 4.5% Pillar 1 + 2.5% conservation + 1% countercyclical + 2% G-SIB = 10%
    assert required == pytest.approx(0.045 + 0.025 + 0.01 + 0.02)


def test_rwa_standardized():
    assets = {"cash": 1_000, "government_bonds": 5_000, "corporate_bonds_ig": 2_000, "equities": 500}
    weights = {"cash": 0.0, "government_bonds": 0.0, "corporate_bonds_ig": 0.5, "equities": 1.5}
    rwa = BaselIIICapital.calculate_rwa_standardized(assets, weights)
    assert rwa == pytest.approx(2_000 * 0.5 + 500 * 1.5)


def test_rwa_irb_positive_and_reasonable():
    result = BaselIIICapital.calculate_rwa_irb(pd=0.01, lgd=0.45, ead=1_000, maturity=2.5)
    assert result["rwa"] > 0
    assert 0 < result["risk_weight"] < 10  # risk weight should be a reasonable multiple, not degenerate
    assert result["correlation"] > 0


def test_rwa_irb_invalid_pd_raises():
    with pytest.raises(ValueError):
        BaselIIICapital.calculate_rwa_irb(pd=0.0, lgd=0.45, ead=1_000)
    with pytest.raises(ValueError):
        BaselIIICapital.calculate_rwa_irb(pd=1.5, lgd=0.45, ead=1_000)


def test_rwa_irb_invalid_lgd_raises():
    with pytest.raises(ValueError):
        BaselIIICapital.calculate_rwa_irb(pd=0.01, lgd=0.0, ead=1_000)


def test_rwa_irb_higher_pd_increases_rwa():
    low = BaselIIICapital.calculate_rwa_irb(pd=0.005, lgd=0.45, ead=1_000)
    high = BaselIIICapital.calculate_rwa_irb(pd=0.05, lgd=0.45, ead=1_000)
    assert high["rwa"] > low["rwa"]


def test_check_capital_adequacy_pass(capital_engine: BaselIIICapital):
    ratios = {"cet1_ratio": 0.15, "tier1_ratio": 0.16, "total_capital_ratio": 0.18, "leverage_ratio": 0.05}
    result = capital_engine.check_capital_adequacy(ratios)
    assert result["adequate"] is True
    assert all(not v["breached"] for v in result["details"].values())


def test_check_capital_adequacy_breach(capital_engine: BaselIIICapital):
    ratios = {"cet1_ratio": 0.02, "tier1_ratio": 0.16, "total_capital_ratio": 0.18, "leverage_ratio": 0.05}
    result = capital_engine.check_capital_adequacy(ratios)
    assert result["adequate"] is False
    assert result["details"]["cet1_ratio"]["breached"] is True


def test_calculate_capital_headroom(capital_engine: BaselIIICapital):
    ratios = {"cet1_ratio": 0.15, "leverage_ratio": 0.05}
    minimums = {"cet1_ratio": 0.10, "leverage_ratio": 0.03}
    headroom = capital_engine.calculate_capital_headroom(ratios, minimums)
    assert headroom["cet1_ratio"] == pytest.approx(0.05)
    assert headroom["leverage_ratio"] == pytest.approx(0.02)


def test_capital_requirement(capital_engine: BaselIIICapital):
    req = capital_engine.calculate_capital_requirement(rwa=100_000)
    assert req["pillar1_requirement"] == pytest.approx(8_000)
    assert req["total_requirement"] > req["pillar1_requirement"]


def test_bank_total_rwa_matches_sum_of_lines():
    bank = Bank()
    total = bank.get_total_rwa()
    line_sum = sum(bank.get_business_line_rwa(bl) for bl in bank.business_line_assets)
    assert total == pytest.approx(line_sum)


def test_bank_total_assets_is_500bn():
    bank = Bank()
    assert bank.get_total_assets() == pytest.approx(500_000, rel=1e-6)


def test_compute_all_ratios_reasonable(capital_engine: BaselIIICapital):
    bank = Bank()
    ratios = capital_engine.compute_all_ratios(bank.get_total_rwa(), bank.get_total_assets())
    assert 0.05 < ratios["cet1_ratio"] < 0.50
    assert 0.01 < ratios["leverage_ratio"] < 0.20
