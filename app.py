"""
app.py
======
Bank Capital & Liquidity Optimization Engine — Streamlit dashboard.

A 6-page interactive dashboard covering balance sheet modeling, Basel III
capital, LCR/NSFR liquidity, CVXPY-based capital optimization, stress
testing, and business-line RAROC attribution.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import streamlit as st

from config import HURDLE_RATE, LOG_FORMAT, LOG_LEVEL, SCENARIOS
from models.balance_sheet import Bank
from models.capital import BaselIIICapital, CapitalStructure
from models.liquidity import (
    LiquidityFramework,
    build_asset_portfolio_from_bank,
    build_funding_profile_from_bank,
    build_liability_profile_from_bank,
    build_rsf_asset_profile_from_bank,
)
from models.margin import SIMMCalculator, sample_portfolio
from models.optimization import STRATEGY_PARAMS, CapitalOptimizer, EfficientFrontier
from models.raroc import RAROCEngine
from models.scenario import ScenarioEngine
from utils import data as data_utils
from utils import visualizations as viz

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger("app")

st.set_page_config(page_title="Bank Capital & Liquidity Optimizer", layout="wide", page_icon="🏦")


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------

@st.cache_resource
def get_bank() -> Bank:
    return Bank()


@st.cache_resource
def get_capital_engine() -> BaselIIICapital:
    return BaselIIICapital()


@st.cache_resource
def get_liquidity_engine() -> LiquidityFramework:
    return LiquidityFramework()


@st.cache_resource
def get_raroc_engine(_bank) -> RAROCEngine:
    return RAROCEngine(_bank)


@st.cache_resource
def get_optimizer(_bank) -> CapitalOptimizer:
    return CapitalOptimizer(_bank)


@st.cache_resource
def get_scenario_engine(_bank) -> ScenarioEngine:
    return ScenarioEngine(_bank)


bank = get_bank()
capital_engine = get_capital_engine()
liquidity_engine = get_liquidity_engine()
raroc_engine = get_raroc_engine(bank)
optimizer = get_optimizer(bank)
scenario_engine = get_scenario_engine(bank)


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------

st.sidebar.title("🏦 Capital Optimizer")
st.sidebar.caption("Bank Capital & Liquidity Optimization Engine")
page = st.sidebar.radio(
    "Navigate",
    [
        "1. Balance Sheet Overview",
        "2. Capital Framework",
        "3. Liquidity Framework",
        "4. Optimization Engine",
        "5. Scenario Analysis",
        "6. Business Line RAROC",
    ],
)
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**About**\n\nModels a $500B mid-sized investment bank's Basel III capital "
    "(CET1/Tier1/Leverage), LCR/NSFR liquidity, SIMM initial margin, and "
    "runs a CVXPY capital-allocation optimizer across 5 business lines."
)

total_rwa = bank.get_total_rwa()
total_assets = bank.get_total_assets()
base_ratios = capital_engine.compute_all_ratios(total_rwa, total_assets)

hqla = liquidity_engine.calculate_hqla(build_asset_portfolio_from_bank(bank))
outflows = liquidity_engine.calculate_net_cash_outflows(build_liability_profile_from_bank(bank))
lcr = liquidity_engine.calculate_lcr(hqla["total_hqla"], outflows["net_outflows"])
asf = liquidity_engine.calculate_asf(build_funding_profile_from_bank(bank))
rsf = liquidity_engine.calculate_rsf(build_rsf_asset_profile_from_bank(bank))
nsfr = liquidity_engine.calculate_nsfr(asf["total_asf"], rsf["total_rsf"])


# ---------------------------------------------------------------------------
# Page 1 — Balance Sheet Overview
# ---------------------------------------------------------------------------

if page == "1. Balance Sheet Overview":
    st.title("Balance Sheet Overview")
    st.caption(f"{bank.name} — illustrative $500B balance sheet across 5 business lines")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Assets", f"${total_assets:,.0f}mm")
    c2.metric("Total RWA", f"${total_rwa:,.0f}mm")
    c3.metric("RWA Density", f"{total_rwa / total_assets:.1%}")
    c4.metric("CET1 Capital", f"${capital_engine.capital_stack.cet1_capital:,.0f}mm")

    st.subheader("Business Line Summary")
    st.dataframe(
        bank.summary_table().style.format({
            "Gross Assets ($mm)": "{:,.0f}", "RWA ($mm)": "{:,.0f}", "RWA Density": "{:.1%}",
            "Revenue ($mm)": "{:,.0f}", "Costs ($mm)": "{:,.0f}", "Pre-Tax Margin": "{:.1%}",
        }),
        use_container_width=True, hide_index=True,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Capital Structure (Liabilities + Equity)")
        cap_df = pd.DataFrame({
            "Category": [k.replace("_", " ").title() for k in bank.get_capital_structure().keys()],
            "$mm": list(bank.get_capital_structure().values()),
        })
        st.dataframe(cap_df, use_container_width=True, hide_index=True)
    with col_b:
        st.subheader("Funding Profile")
        funding = bank.get_funding_profile()
        st.metric("Short-Term Funding", f"${funding['short_term']:,.0f}mm ({funding['short_term_pct']:.1%})")
        st.metric("Long-Term Funding", f"${funding['long_term']:,.0f}mm ({funding['long_term_pct']:.1%})")

    st.subheader("RWA Composition — Business Line × Asset Class")
    st.plotly_chart(viz.rwa_treemap(bank.asset_class_treemap_data()), use_container_width=True)

    st.subheader("Capital Ratio Gauges")
    g1, g2, g3 = st.columns(3)
    with g1:
        st.plotly_chart(viz.gauge_chart(base_ratios["cet1_ratio"], "CET1 Ratio", 0.045, 0.13), use_container_width=True)
    with g2:
        st.plotly_chart(viz.gauge_chart(base_ratios["tier1_ratio"], "Tier 1 Ratio", 0.06, 0.14), use_container_width=True)
    with g3:
        st.plotly_chart(viz.gauge_chart(base_ratios["leverage_ratio"], "Leverage Ratio", 0.03, 0.04), use_container_width=True)

    st.subheader("Liquidity Ratio Gauges")
    g4, g5 = st.columns(2)
    with g4:
        st.plotly_chart(viz.gauge_chart(lcr, "LCR", 1.00, 1.10), use_container_width=True)
    with g5:
        st.plotly_chart(viz.gauge_chart(nsfr, "NSFR", 1.00, 1.05), use_container_width=True)


# ---------------------------------------------------------------------------
# Page 2 — Capital Framework
# ---------------------------------------------------------------------------

elif page == "2. Capital Framework":
    st.title("Basel III Capital Framework")

    st.subheader("Capital Calculation Walkthrough")
    stack = capital_engine.capital_stack
    st.latex(r"\text{CET1 Ratio} = \frac{\text{CET1 Capital}}{\text{Total RWA}} = "
             rf"\frac{{{stack.cet1_capital:,.0f}}}{{{total_rwa:,.0f}}} = {base_ratios['cet1_ratio']:.2%}")
    st.latex(r"\text{Tier 1 Ratio} = \frac{\text{Tier 1 Capital}}{\text{Total RWA}} = "
             rf"\frac{{{stack.tier1_capital:,.0f}}}{{{total_rwa:,.0f}}} = {base_ratios['tier1_ratio']:.2%}")
    st.latex(r"\text{Leverage Ratio} = \frac{\text{Tier 1 Capital}}{\text{Exposure Measure}} = "
             rf"\frac{{{stack.tier1_capital:,.0f}}}{{{capital_engine.leverage_exposure_measure(total_assets):,.0f}}} "
             rf"= {base_ratios['leverage_ratio']:.2%}")

    st.markdown(
        f"**Required CET1 ratio** = Pillar 1 (4.5%) + Capital Conservation Buffer (2.5%) + "
        f"Countercyclical Buffer (1.0%) + G-SIB Surcharge (2.0%) = "
        f"**{capital_engine.required_cet1_ratio():.1%}**"
    )

    st.subheader("RWA Sensitivity to Risk Weight Changes")
    asset_class = st.selectbox("Asset Class", list(bank.risk_weights.keys()), index=6, format_func=lambda x: x.replace("_", " ").title())
    base_weight = bank.risk_weights[asset_class]["base"]
    shock = st.slider("Risk weight shock (percentage points)", -0.30, 0.30, 0.0, 0.01, format="%.2f")
    new_weight = max(base_weight + shock, 0.0)

    sensitivity_rwa = 0.0
    for bl_assets in bank.business_line_assets.values():
        amt = bl_assets.get(asset_class, 0.0)
        sensitivity_rwa += amt * new_weight
    other_rwa = total_rwa - sum(bl.get(asset_class, 0.0) * base_weight for bl in bank.business_line_assets.values())
    new_total_rwa = other_rwa + sensitivity_rwa
    new_cet1 = capital_engine.calculate_cet1_ratio(stack.cet1_capital, new_total_rwa)

    c1, c2, c3 = st.columns(3)
    c1.metric("Risk Weight", f"{new_weight:.1%}", f"{shock:+.1%}")
    c2.metric("New Total RWA", f"${new_total_rwa:,.0f}mm", f"{new_total_rwa - total_rwa:+,.0f}mm")
    c3.metric("New CET1 Ratio", f"{new_cet1:.2%}", f"{new_cet1 - base_ratios['cet1_ratio']:+.2%}")

    st.subheader("Capital Headroom Analysis")
    minimums = capital_engine.regulatory_minimums()
    headroom = capital_engine.calculate_capital_headroom(base_ratios, minimums)
    headroom_df = pd.DataFrame({
        "Ratio": list(headroom.keys()),
        "Actual": [base_ratios[k] for k in headroom],
        "Minimum": [minimums[k] for k in headroom],
        "Headroom": list(headroom.values()),
    })
    st.dataframe(headroom_df.style.format({"Actual": "{:.2%}", "Minimum": "{:.2%}", "Headroom": "{:+.2%}"}),
                 use_container_width=True, hide_index=True)

    st.subheader("Binding Constraint Identification (Moderate Strategy)")
    result = optimizer.optimize("moderate")
    if result["binding_constraints"]:
        st.warning(f"Binding constraints: {', '.join(result['binding_constraints'])}")
    else:
        st.success("No binding regulatory constraints at the optimum.")
    st.json(result["shadow_prices"])

    st.subheader("IRB Foundation Approach — RWA Calculator")
    c1, c2, c3, c4 = st.columns(4)
    pd_input = c1.number_input("PD", 0.0001, 0.99, 0.01, 0.005, format="%.4f")
    lgd_input = c2.number_input("LGD", 0.01, 1.0, 0.45, 0.05)
    ead_input = c3.number_input("EAD ($mm)", 1.0, 100_000.0, 1_000.0, 100.0)
    maturity_input = c4.number_input("Maturity (yrs)", 1.0, 5.0, 2.5, 0.5)
    irb_result = capital_engine.calculate_rwa_irb(pd_input, lgd_input, ead_input, maturity_input)
    st.dataframe(pd.DataFrame([irb_result]).style.format("{:.4f}"), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Page 3 — Liquidity Framework
# ---------------------------------------------------------------------------

elif page == "3. Liquidity Framework":
    st.title("Liquidity Framework — LCR & NSFR")

    c1, c2 = st.columns(2)
    c1.metric("LCR", f"{lcr:.1%}", f"{lcr - 1.10:+.1%} vs. 110% target")
    c2.metric("NSFR", f"{nsfr:.1%}", f"{nsfr - 1.05:+.1%} vs. 105% target")

    st.subheader("LCR Breakdown — HQLA vs. Net Cash Outflows")
    hqla_df = pd.DataFrame({
        "HQLA Level": ["Level 1", "Level 2A", "Level 2B"],
        "$mm (post-haircut)": [hqla["level_1"], hqla["level_2a"], hqla["level_2b"]],
    })
    outflow_breakdown = outflows["breakdown"]
    outflow_df = pd.DataFrame({
        "Category": [k.replace("_", " ").title() for k in outflow_breakdown.keys()],
        "$mm": list(outflow_breakdown.values()),
    })
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(f"**Total HQLA: ${hqla['total_hqla']:,.0f}mm**")
        st.dataframe(hqla_df.style.format({"$mm (post-haircut)": "{:,.0f}"}), use_container_width=True, hide_index=True)
    with col_b:
        st.markdown(f"**Net Cash Outflows: ${outflows['net_outflows']:,.0f}mm**")
        st.dataframe(outflow_df.style.format({"$mm": "{:,.0f}"}), use_container_width=True, hide_index=True)

    st.latex(rf"\text{{LCR}} = \frac{{\text{{HQLA}}}}{{\text{{Net Cash Outflows}}}} = "
             rf"\frac{{{hqla['total_hqla']:,.0f}}}{{{outflows['net_outflows']:,.0f}}} = {lcr:.1%}")

    st.subheader("NSFR Breakdown — ASF vs. RSF")
    col_c, col_d = st.columns(2)
    with col_c:
        st.markdown(f"**Total ASF: ${asf['total_asf']:,.0f}mm**")
        asf_df = pd.DataFrame({"Category": [k.replace("_", " ").title() for k in asf["breakdown"].keys()],
                                "$mm": list(asf["breakdown"].values())})
        st.dataframe(asf_df.style.format({"$mm": "{:,.0f}"}), use_container_width=True, hide_index=True)
    with col_d:
        st.markdown(f"**Total RSF: ${rsf['total_rsf']:,.0f}mm**")
        rsf_df = pd.DataFrame({"Category": [k.replace("_", " ").title() for k in rsf["breakdown"].keys()],
                                "$mm": list(rsf["breakdown"].values())})
        st.dataframe(rsf_df.style.format({"$mm": "{:,.0f}"}), use_container_width=True, hide_index=True)

    st.latex(rf"\text{{NSFR}} = \frac{{\text{{ASF}}}}{{\text{{RSF}}}} = "
             rf"\frac{{{asf['total_asf']:,.0f}}}{{{rsf['total_rsf']:,.0f}}} = {nsfr:.1%}")

    st.subheader("Liquidity Stress Testing")
    stress_choice = st.selectbox("Stress Scenario", ["liquidity_stress", "combined_stress"],
                                  format_func=lambda k: SCENARIOS[k].name)
    stress_result = scenario_engine.run_scenario(stress_choice)
    lc1, lc2, lc3, lc4 = st.columns(4)
    lc1.metric("Stressed LCR", f"{stress_result['liquidity']['stressed_lcr']:.1%}",
               f"{stress_result['liquidity']['stressed_lcr'] - lcr:+.1%}")
    lc2.metric("Stressed NSFR", f"{stress_result['liquidity']['stressed_nsfr']:.1%}",
               f"{stress_result['liquidity']['stressed_nsfr'] - nsfr:+.1%}")
    lc3.metric("Stressed HQLA", f"${stress_result['liquidity']['stressed_hqla']:,.0f}mm")
    lc4.metric("Stressed Outflows", f"${stress_result['liquidity']['stressed_net_outflows']:,.0f}mm")
    adequacy = liquidity_engine.check_liquidity_adequacy(
        stress_result["liquidity"]["stressed_lcr"], stress_result["liquidity"]["stressed_nsfr"]
    )
    if adequacy["adequate"]:
        st.success("Liquidity remains adequate under this stress scenario.")
    else:
        st.error("Liquidity breach detected under this stress scenario — see ratios above.")

    st.subheader("Funding Profile Analysis")
    funding = bank.get_funding_profile()
    fig = viz.capital_liquidity_sankey(bank)
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Page 4 — Optimization Engine
# ---------------------------------------------------------------------------

elif page == "4. Optimization Engine":
    st.title("Capital & Liquidity Optimization Engine")
    st.caption("CVXPY-based allocation of economic capital across business lines to maximize total RAROC")

    st.subheader("Strategy Comparison: Conservative vs. Moderate vs. Aggressive")
    comparison_df = optimizer.compare_strategies()
    st.dataframe(
        comparison_df.style.format({
            "Total RAROC": "{:.2%}", "Total Capital Used ($mm)": "{:,.0f}",
            "CET1 Ratio": "{:.2%}", "Leverage Ratio": "{:.2%}", "LCR": "{:.1%}", "NSFR": "{:.1%}",
        }),
        use_container_width=True, hide_index=True,
    )

    st.subheader("Optimal Capital Allocation by Business Line")
    strategy_choice = st.selectbox("Strategy", list(STRATEGY_PARAMS.keys()), index=1, format_func=str.title)
    result = optimizer.optimize(strategy_choice)
    alloc_df = pd.DataFrame({
        "Business Line": list(result["allocation"].keys()),
        "Current Capital ($mm)": [optimizer.coeffs[bl].base_capital for bl in result["allocation"]],
        "Optimized Capital ($mm)": list(result["allocation"].values()),
    })
    st.plotly_chart(
        viz.capital_allocation_stacked_bar(alloc_df, "Current Capital ($mm)", "Optimized Capital ($mm)",
                                            title=f"Capital Allocation — {strategy_choice.title()} Strategy"),
        use_container_width=True,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Total RAROC", f"{result['total_raroc']:.2%}")
    c2.metric("Total Capital Used", f"${result['total_capital_used']:,.0f}mm")
    c3.metric("Available Capital", f"${result['available_capital']:,.0f}mm")

    st.markdown(f"**Binding constraints:** {', '.join(result['binding_constraints']) or 'None'}")

    st.subheader("Shadow Price Analysis")
    st.caption("Marginal value ($mm of objective per unit of constraint relaxation) of each regulatory constraint")
    shadow_df = pd.DataFrame({
        "Constraint": list(result["shadow_prices"].keys()),
        "Shadow Price": list(result["shadow_prices"].values()),
    })
    st.dataframe(shadow_df, use_container_width=True, hide_index=True)

    st.subheader("Efficient Frontier")
    frontier = EfficientFrontier(optimizer, strategy=strategy_choice)
    frontier_df = frontier.sweep(n_points=15)
    optimal_point = frontier.optimal_operating_point(frontier_df)
    st.plotly_chart(viz.efficient_frontier_scatter(frontier_df, optimal_point), use_container_width=True)
    if optimal_point:
        st.info(
            f"Optimal operating point: **{optimal_point['achieved_raroc']:.2%} RAROC** at "
            f"**${optimal_point['capital_consumption']:,.0f}mm** capital consumption "
            "(steepest RAROC-per-capital efficiency)."
        )


# ---------------------------------------------------------------------------
# Page 5 — Scenario Analysis
# ---------------------------------------------------------------------------

elif page == "5. Scenario Analysis":
    st.title("Scenario Analysis & Stress Testing")

    scenario_key = st.selectbox("Scenario", list(SCENARIOS.keys()), format_func=lambda k: SCENARIOS[k].name)
    result = scenario_engine.run_scenario(scenario_key)
    st.caption(result["description"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("CET1 Ratio", f"{result['capital']['stressed_cet1_ratio']:.2%}",
              f"{result['capital']['stressed_cet1_ratio'] - result['capital']['base_cet1_ratio']:+.2%}")
    c2.metric("Leverage Ratio", f"{result['capital']['stressed_leverage_ratio']:.2%}",
              f"{result['capital']['stressed_leverage_ratio'] - result['capital']['base_leverage_ratio']:+.2%}")
    c3.metric("LCR", f"{result['liquidity']['stressed_lcr']:.1%}",
              f"{result['liquidity']['stressed_lcr'] - result['liquidity']['base_lcr']:+.1%}")
    c4.metric("NSFR", f"{result['liquidity']['stressed_nsfr']:.1%}",
              f"{result['liquidity']['stressed_nsfr'] - result['liquidity']['base_nsfr']:+.1%}")

    st.subheader("Capital Ratio Bridge")
    steps = {
        "Base CET1": result["capital"]["base_cet1_ratio"],
        "Market P&L Impact": (result["capital"]["stressed_cet1_capital"] - capital_engine.capital_stack.cet1_capital) / result["capital"]["base_rwa"],
        "RWA Inflation Impact": result["capital"]["stressed_cet1_capital"] / result["capital"]["stressed_rwa"] - result["capital"]["stressed_cet1_capital"] / result["capital"]["base_rwa"],
        "Stressed CET1": result["capital"]["stressed_cet1_ratio"],
    }
    st.plotly_chart(viz.capital_bridge_waterfall(steps, title=f"CET1 Bridge — {result['scenario']}"), use_container_width=True)

    st.subheader("Business Line P&L Under Stress")
    pnl_df = pd.DataFrame({
        "Business Line": list(result["capital"]["pnl_by_line"].keys()),
        "P&L Impact ($mm)": list(result["capital"]["pnl_by_line"].values()),
    })
    st.bar_chart(pnl_df.set_index("Business Line"))

    st.subheader("Business Line Viability")
    st.dataframe(
        result["viability"].style.format({"Base RAROC": "{:.2%}", "Stressed RAROC": "{:.2%}", "P&L Shock ($mm)": "{:,.0f}"}),
        use_container_width=True, hide_index=True,
    )

    st.subheader("Required Capital Actions & Recovery Path")
    if result["actions"]["shortfall"] > 0:
        st.error(f"Capital shortfall: ${result['actions']['shortfall']:,.0f}mm")
        for action in result["actions"]["actions"]:
            st.markdown(f"- {action}")
        st.metric("Estimated Recovery Time", f"{result['recovery_quarters']:.1f} quarters")

        quarters = np.arange(0, int(result["recovery_quarters"]) + 2)
        raroc_results = raroc_engine.calculate_all_raroc()
        quarterly_build = sum(r.net_income for r in raroc_results.values()) * 0.55 / 4
        path = result["capital"]["stressed_cet1_capital"] + quarterly_build * quarters
        recovery_df = pd.DataFrame({
            "Quarter": quarters,
            "CET1 Ratio": path / result["capital"]["stressed_rwa"],
        })
        st.line_chart(recovery_df.set_index("Quarter"))
    else:
        st.success("No capital shortfall — ratios remain above the management target under this scenario.")

    st.subheader("Scenario Impact Matrix (All Scenarios × Business Lines)")
    st.plotly_chart(viz.scenario_impact_heatmap(scenario_engine.scenario_impact_matrix()), use_container_width=True)

    st.subheader("Regulatory Ratio Headroom Across Scenarios")
    all_scenarios_df = scenario_engine.run_all_scenarios()
    headroom_chart_df = pd.DataFrame({
        "Scenario": all_scenarios_df["Scenario"],
        "CET1 Headroom": all_scenarios_df["CET1 Ratio"] - 0.13,
        "LCR Headroom": all_scenarios_df["LCR"] - 1.00,
        "NSFR Headroom": all_scenarios_df["NSFR"] - 1.00,
    })
    st.plotly_chart(viz.ratio_headroom_line_chart(headroom_chart_df), use_container_width=True)
    st.dataframe(
        all_scenarios_df.style.format({
            "CET1 Ratio": "{:.2%}", "Leverage Ratio": "{:.2%}", "LCR": "{:.1%}", "NSFR": "{:.1%}",
            "Total P&L ($mm)": "{:,.0f}", "Capital Shortfall ($mm)": "{:,.0f}", "Recovery (Quarters)": "{:.1f}",
        }),
        use_container_width=True, hide_index=True,
    )


# ---------------------------------------------------------------------------
# Page 6 — Business Line RAROC
# ---------------------------------------------------------------------------

elif page == "6. Business Line RAROC":
    st.title("Business Line RAROC Attribution")

    raroc_df = raroc_engine.raroc_table()
    st.subheader("RAROC Ranking")
    st.dataframe(
        raroc_df.style.format({
            "Revenue ($mm)": "{:,.0f}", "Operating Costs ($mm)": "{:,.0f}", "Funding Cost ($mm)": "{:,.0f}",
            "Expected Loss ($mm)": "{:,.0f}", "VaR Capital ($mm)": "{:,.0f}", "Regulatory Capital ($mm)": "{:,.0f}",
            "Economic Capital ($mm)": "{:,.0f}", "Net Income ($mm)": "{:,.0f}", "RAROC": "{:.2%}",
            "Return on RWA": "{:.2%}",
        }),
        use_container_width=True, hide_index=True,
    )
    st.plotly_chart(viz.raroc_bar_chart(raroc_df, HURDLE_RATE), use_container_width=True)

    st.subheader("Capital Reallocation Recommendation")
    realloc = raroc_engine.recommend_reallocation()
    c1, c2, c3 = st.columns(3)
    c1.metric("Total RAROC Before", f"{realloc['total_raroc_before']:.2%}")
    c2.metric("Total RAROC After", f"{realloc['total_raroc_after']:.2%}",
              f"{realloc['total_raroc_after'] - realloc['total_raroc_before']:+.2%}")
    c3.metric("P&L Improvement", f"${realloc['profit_improvement']:,.0f}mm",
              f"{realloc['profit_improvement_pct']:+.1%}")

    realloc_table = raroc_engine.reallocation_table()
    st.plotly_chart(
        viz.capital_allocation_stacked_bar(realloc_table, "Current Capital ($mm)", "Recommended Capital ($mm)",
                                            title="Capital Reallocation: Current vs. Recommended"),
        use_container_width=True,
    )
    st.dataframe(
        realloc_table.style.format({
            "RAROC": "{:.2%}", "Current Capital ($mm)": "{:,.0f}", "Recommended Capital ($mm)": "{:,.0f}",
            "Capital Change ($mm)": "{:+,.0f}", "Economic Profit Before ($mm)": "{:,.0f}",
            "Economic Profit After ($mm)": "{:,.0f}",
        }),
        use_container_width=True, hide_index=True,
    )

    st.subheader("Sensitivity to Hurdle Rate Assumption")
    sensitivity_df = raroc_engine.hurdle_rate_sensitivity()
    st.line_chart(sensitivity_df.set_index("Hurdle Rate")[["Total RAROC Before", "Total RAROC After"]])
    st.dataframe(
        sensitivity_df.style.format({
            "Hurdle Rate": "{:.1%}", "Total RAROC Before": "{:.2%}", "Total RAROC After": "{:.2%}",
            "Profit Improvement ($mm)": "{:,.0f}",
        }),
        use_container_width=True, hide_index=True,
    )

    st.subheader("Initial Margin Optimization (SIMM) — Illustrative Derivatives Book")
    simm = SIMMCalculator()
    positions = sample_portfolio()
    margin_result = simm.optimize_trade_selection(positions)
    m1, m2, m3 = st.columns(3)
    m1.metric("Margin Before", f"${margin_result['margin_before']:,.0f}mm")
    m2.metric("Margin After Compression", f"${margin_result['margin_after']:,.0f}mm",
              f"-{margin_result['margin_reduction_pct']:.1%}")
    m3.metric("Margin Efficiency Ratio", f"{margin_result['efficiency_after']:.2f}")
