"""
visualizations.py
==================
Plotly chart builders for the Bank Capital & Liquidity Optimization
dashboard. Every function returns a plotly.graph_objects.Figure so it can
be passed directly to st.plotly_chart().
"""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

TEMPLATE = "plotly_white"
COLOR_SEQUENCE = px.colors.qualitative.Set2


def gauge_chart(value: float, title: str, minimum: float, target: float, max_range: Optional[float] = None) -> go.Figure:
    """Gauge chart for a single ratio (e.g. CET1, LCR) vs. its minimum/target."""
    max_range = max_range or max(target * 1.6, value * 1.3, minimum * 2)
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value * 100,
        number={"suffix": "%"},
        delta={"reference": target * 100, "increasing": {"color": "#2E8B57"}, "decreasing": {"color": "#B22222"}},
        title={"text": title},
        gauge={
            "axis": {"range": [0, max_range * 100]},
            "bar": {"color": "#1f77b4"},
            "steps": [
                {"range": [0, minimum * 100], "color": "#f8d7da"},
                {"range": [minimum * 100, target * 100], "color": "#fff3cd"},
                {"range": [target * 100, max_range * 100], "color": "#d4edda"},
            ],
            "threshold": {"line": {"color": "black", "width": 3}, "thickness": 0.85, "value": minimum * 100},
        },
    ))
    fig.update_layout(template=TEMPLATE, height=280, margin=dict(l=30, r=30, t=60, b=10))
    return fig


def capital_bridge_waterfall(steps: Dict[str, float], title: str = "Capital Ratio Bridge") -> go.Figure:
    """Waterfall chart bridging CET1 ratio from current to stressed, in ratio points (%)."""
    labels = list(steps.keys())
    values = list(steps.values())
    measures = ["absolute"] + ["relative"] * (len(values) - 2) + ["total"]
    fig = go.Figure(go.Waterfall(
        x=labels,
        measure=measures,
        y=[v * 100 for v in values],
        text=[f"{v * 100:+.2f}%" if m == "relative" else f"{v * 100:.2f}%" for v, m in zip(values, measures)],
        connector={"line": {"color": "rgb(120,120,120)"}},
        increasing={"marker": {"color": "#2E8B57"}},
        decreasing={"marker": {"color": "#B22222"}},
        totals={"marker": {"color": "#1f77b4"}},
    ))
    fig.update_layout(title=title, template=TEMPLATE, yaxis_title="CET1 Ratio (%)", height=420)
    return fig


def efficient_frontier_scatter(frontier: pd.DataFrame, optimal_point: Optional[Dict[str, float]] = None) -> go.Figure:
    """Scatter/line plot of the RAROC vs. capital-consumption efficient frontier."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=frontier["Capital Consumption ($mm)"], y=frontier["Achieved RAROC"] * 100,
        mode="lines+markers", name="Efficient Frontier",
        line=dict(color="#1f77b4", width=3), marker=dict(size=7),
    ))
    if optimal_point:
        fig.add_trace(go.Scatter(
            x=[optimal_point["capital_consumption"]], y=[optimal_point["achieved_raroc"] * 100],
            mode="markers", name="Optimal Operating Point",
            marker=dict(size=16, color="#B22222", symbol="star"),
        ))
    fig.update_layout(
        title="Efficient Frontier: RAROC vs. Capital Consumption", template=TEMPLATE,
        xaxis_title="Capital Consumption ($mm)", yaxis_title="Portfolio RAROC (%)", height=450,
    )
    return fig


def scenario_impact_heatmap(matrix: pd.DataFrame, title: str = "Scenario Impact Matrix ($mm P&L)") -> go.Figure:
    """Heatmap of P&L impact across business lines (columns) and scenarios (rows)."""
    fig = go.Figure(go.Heatmap(
        z=matrix.values, x=list(matrix.columns), y=list(matrix.index),
        colorscale="RdYlGn", zmid=0,
        text=[[f"{v:,.0f}" for v in row] for row in matrix.values],
        texttemplate="%{text}", colorbar={"title": "$mm"},
    ))
    fig.update_layout(title=title, template=TEMPLATE, height=420)
    return fig


def raroc_bar_chart(df: pd.DataFrame, hurdle_rate: float, title: str = "RAROC by Business Line") -> go.Figure:
    """Bar chart of RAROC per business line with a hurdle-rate reference line."""
    colors = ["#2E8B57" if v >= hurdle_rate else "#B22222" for v in df["RAROC"]]
    fig = go.Figure(go.Bar(
        x=df["Business Line"], y=df["RAROC"] * 100, marker_color=colors,
        text=[f"{v * 100:.1f}%" for v in df["RAROC"]], textposition="outside",
    ))
    fig.add_hline(y=hurdle_rate * 100, line_dash="dash", line_color="black",
                   annotation_text=f"Hurdle Rate ({hurdle_rate:.0%})", annotation_position="top left")
    fig.update_layout(title=title, template=TEMPLATE, yaxis_title="RAROC (%)", height=420)
    return fig


def capital_allocation_stacked_bar(df: pd.DataFrame, before_col: str, after_col: str,
                                    title: str = "Capital Allocation: Before vs. After Optimization") -> go.Figure:
    """Grouped bar chart comparing capital allocation before/after optimization."""
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Before", x=df["Business Line"], y=df[before_col], marker_color="#94a3b8"))
    fig.add_trace(go.Bar(name="After", x=df["Business Line"], y=df[after_col], marker_color="#1f77b4"))
    fig.update_layout(
        title=title, template=TEMPLATE, barmode="group",
        yaxis_title="Economic Capital ($mm)", height=440,
    )
    return fig


def capital_liquidity_sankey(bank, title: str = "Capital & Liquidity Flows") -> go.Figure:
    """Sankey diagram: liability funding sources -> bank -> business line assets."""
    liabilities = list(bank.liabilities.keys())
    business_lines = list(bank.business_line_assets.keys())
    nodes = liabilities + ["Bank Balance Sheet"] + business_lines
    node_index = {name: i for i, name in enumerate(nodes)}

    sources, targets, values = [], [], []
    total_liab = sum(bank.liabilities.values())
    for liab, amount in bank.liabilities.items():
        sources.append(node_index[liab])
        targets.append(node_index["Bank Balance Sheet"])
        values.append(amount)

    total_assets = bank.get_total_assets()
    for bl in business_lines:
        assets = bank.get_business_line_assets(bl)
        sources.append(node_index["Bank Balance Sheet"])
        targets.append(node_index[bl])
        values.append(assets)

    labels = [n.replace("_", " ").title() for n in nodes]
    fig = go.Figure(go.Sankey(
        node=dict(pad=18, thickness=18, label=labels, color="#1f77b4"),
        link=dict(source=sources, target=targets, value=values, color="rgba(31,119,180,0.3)"),
    ))
    fig.update_layout(title=title, template=TEMPLATE, height=520, font_size=12)
    return fig


def ratio_headroom_line_chart(df: pd.DataFrame, title: str = "Regulatory Ratio Headroom Over Time") -> go.Figure:
    """Line chart of ratio headroom across scenarios (categorical x-axis used as pseudo-timeline)."""
    fig = go.Figure()
    for col in df.columns:
        if col == "Scenario":
            continue
        fig.add_trace(go.Scatter(x=df["Scenario"], y=df[col], mode="lines+markers", name=col))
    fig.add_hline(y=0, line_dash="dash", line_color="red", annotation_text="Regulatory Minimum")
    fig.update_layout(title=title, template=TEMPLATE, yaxis_title="Headroom (ratio pts)", height=450,
                       xaxis_tickangle=-20)
    return fig


def rwa_treemap(df: pd.DataFrame, title: str = "RWA Composition by Business Line & Asset Class") -> go.Figure:
    """Treemap of RWA composition: Business Line -> Asset Class."""
    fig = px.treemap(
        df, path=["Business Line", "Asset Class"], values="RWA ($mm)",
        color="RWA ($mm)", color_continuous_scale="Blues", template=TEMPLATE,
    )
    fig.update_layout(title=title, height=500, margin=dict(t=60, l=10, r=10, b=10))
    return fig
