# Bank Capital & Liquidity Optimization Engine

A regulatory capital and liquidity optimization framework for a mid-sized ($500B) global investment bank — modeling Basel III capital ratios, LCR/NSFR liquidity, SIMM initial margin, and CVXPY-based capital allocation across five business lines, exposed through a 6-page interactive Streamlit dashboard.

## Motivation

Large banks sit at the intersection of two hard constraints: **regulatory capital and liquidity requirements** (CET1, leverage, LCR, NSFR) and **the need to earn an adequate return on the capital those requirements tie up**. Desks that generate the most revenue are not always the ones that use capital most efficiently, and a business line's viability under stress can look very different from its viability in a benign market. This project builds a small, self-contained model of that tension — a balance sheet, a Basel III capital engine, an LCR/NSFR liquidity engine, and an optimizer that reallocates capital toward the business lines with the best risk-adjusted returns without breaching any regulatory constraint — so the trade-offs can be explored interactively rather than described in the abstract.

It is a teaching-grade, illustrative model: every number is a reasonable, hand-picked assumption rather than a real institution's disclosed figures (see [Assumptions & Simplifications](#assumptions--simplifications)).

## Features

- **Balance sheet model** — 5 business lines (Equities Trading, Fixed Income Trading, Derivatives, Corporate Lending, Retail Banking), $500B in assets, Basel III standardized risk weights by asset class.
- **Basel III capital framework** — CET1 / Tier 1 / Total Capital / Leverage ratios, capital buffers (conservation, countercyclical, G-SIB), Standardized and IRB-Foundation RWA calculation.
- **LCR & NSFR liquidity framework** — HQLA level classification and caps, 30-day stressed net cash outflows, ASF/RSF factor tables.
- **Simplified SIMM initial margin model** — delta/vega/curvature margin by asset class, cross-asset-class netting via a correlation matrix, and a `scipy.optimize` (SLSQP) trade-selection optimizer for portfolio compression.
- **CVXPY capital optimization engine** — maximizes total RAROC subject to CET1/leverage/LCR/NSFR constraints across three strategies (conservative / moderate / aggressive), plus an efficient-frontier sweep.
- **Stress testing** — CCAR-style severely adverse market shock, liquidity stress, Basel IV output-floor RWA inflation, and a combined scenario, each with capital actions and an estimated recovery path.
- **RAROC attribution** — per-business-line economic capital, RAROC, Return on RWA, and a capital-reallocation recommendation engine with hurdle-rate sensitivity.

## Architecture

```mermaid
flowchart TB
    subgraph Config["config.py — regulatory parameters"]
        CFG[Risk weights, buffers, LCR/NSFR factors,\nSIMM weights, hurdle rate, scenarios]
    end

    subgraph Models["models/"]
        BS[balance_sheet.py\nBank balance sheet]
        CAP[capital.py\nBasel III capital ratios & RWA]
        LIQ[liquidity.py\nLCR / NSFR]
        MARGIN[margin.py\nSIMM initial margin]
        RAROC[raroc.py\nBusiness-line RAROC]
        OPT[optimization.py\nCVXPY CapitalOptimizer]
        SCEN[scenario.py\nStress testing]
    end

    subgraph Utils["utils/"]
        VIZ[visualizations.py\nPlotly charts]
        DATA[data.py\nMarket data tables]
    end

    APP[app.py\nStreamlit dashboard]

    CFG --> BS
    CFG --> CAP
    CFG --> LIQ
    CFG --> MARGIN
    CFG --> SCEN
    BS --> CAP
    BS --> LIQ
    BS --> RAROC
    CAP --> RAROC
    CAP --> OPT
    LIQ --> OPT
    RAROC --> OPT
    BS --> SCEN
    CAP --> SCEN
    LIQ --> SCEN
    RAROC --> SCEN
    Models --> APP
    Utils --> APP
```

## Regulatory Framework

### Basel III Capital

$$\text{CET1 Ratio} = \frac{\text{CET1 Capital}}{\text{Total RWA}} \geq 4.5\% + \text{Capital Conservation Buffer} (2.5\%) + \text{Countercyclical Buffer} (0\text{–}2.5\%) + \text{G-SIB Surcharge} (1\text{–}3.5\%)$$

$$\text{Tier 1 Ratio} = \frac{\text{Tier 1 Capital}}{\text{Total RWA}} \geq 6\% + \text{buffers}, \qquad \text{Total Capital Ratio} = \frac{\text{Total Capital}}{\text{Total RWA}} \geq 8\% + \text{buffers}$$

$$\text{Leverage Ratio} = \frac{\text{Tier 1 Capital}}{\text{Total Exposure Measure}} \geq 3\%$$

**Standardized RWA:**

$$\text{RWA} = \sum_i \text{Exposure}_i \times \text{RiskWeight}_i$$

**IRB Foundation RWA** (Basel III corporate exposure formula, correlation $R$, maturity adjustment $b(PD)$):

$$R = 0.12\cdot\frac{1-e^{-50\cdot PD}}{1-e^{-50}} + 0.24\cdot\left(1-\frac{1-e^{-50\cdot PD}}{1-e^{-50}}\right)$$

$$b(PD) = \left(0.11852 - 0.05478 \cdot \ln(PD)\right)^2, \qquad \text{MA} = \frac{1+(M-2.5)\cdot b(PD)}{1-1.5\cdot b(PD)}$$

$$K = \left[LGD \cdot \Phi\!\left(\sqrt{\frac{1}{1-R}}\cdot\Phi^{-1}(PD) + \sqrt{\frac{R}{1-R}}\cdot\Phi^{-1}(0.999)\right) - PD\cdot LGD\right]\cdot \text{MA}$$

$$\text{RWA} = K \times 12.5 \times EAD$$

### LCR

$$\text{LCR} = \frac{\text{HQLA}}{\text{Net Cash Outflows}_{30\text{-day}}} \geq 100\%$$

HQLA is capped: Level 2 assets (2A+2B) $\leq 40\%$ of total HQLA, Level 2B $\leq 15\%$ of total HQLA, computed via the standard BCBS ratio method:

$$\text{Adj. Level 2B} = \min\left(\text{Level 2B}, \tfrac{15}{85}\cdot(\text{Level 1} + \text{Level 2A})\right), \qquad \text{Adj. Level 2} = \min\left(\text{Level 2A} + \text{Adj. Level 2B}, \tfrac{40}{60}\cdot\text{Level 1}\right)$$

### NSFR

$$\text{NSFR} = \frac{\text{Available Stable Funding (ASF)}}{\text{Required Stable Funding (RSF)}} \geq 100\%$$

$$\text{ASF} = \sum_i \text{Funding}_i \times \text{ASFFactor}_i, \qquad \text{RSF} = \sum_j \text{Asset}_j \times \text{RSFFactor}_j$$

### Simplified SIMM (Initial Margin)

$$\text{Margin}_{\text{class}} = \text{RiskWeight}_{\text{class}} \times \left|\sum \text{Net Sensitivity}_{\text{class}}\right|$$

Cross-asset-class aggregation via the ISDA SIMM quadratic correlation formula:

$$M_{\text{total}} = \sqrt{\sum_i \sum_j \rho_{ij}\, M_i\, M_j}$$

$$\text{Total IM} = M_{\text{Delta}} + M_{\text{Vega}} + M_{\text{Curvature}}, \qquad \text{Margin Efficiency} = \frac{\text{Net Margin}}{\text{Gross Margin}}$$

### RAROC

$$\text{RAROC} = \frac{\text{Revenue} - \text{Costs} - \text{Expected Loss}}{\text{Economic Capital}}, \qquad \text{Economic Capital} = \max(\text{VaR-based Capital}, \text{Regulatory Capital})$$

## Getting Started

### Requirements

- Python 3.10+

### Installation & Running Locally

```bash
cd bank_capital_optimizer
python -m venv venv && source venv/bin/activate   # optional but recommended
pip install -r requirements.txt
streamlit run app.py
```

The dashboard opens at `http://localhost:8501` with six pages navigable from the sidebar: Balance Sheet Overview, Capital Framework, Liquidity Framework, Optimization Engine, Scenario Analysis, and Business Line RAROC.

### Running Tests

```bash
pytest
```

53 unit tests cover the capital, liquidity, and optimization engines (`tests/test_capital.py`, `tests/test_liquidity.py`, `tests/test_optimization.py`).

## Dashboard Screenshots

| Page | Preview |
|---|---|
| 1. Balance Sheet Overview | ![Balance Sheet Overview](screenshots/page1_balance_sheet_overview.png) |
| 2. Capital Framework | ![Capital Framework](screenshots/page2_capital_framework.png) |
| 3. Liquidity Framework | ![Liquidity Framework](screenshots/page3_liquidity_framework.png) |
| 4. Optimization Engine | ![Optimization Engine](screenshots/page4_optimization_engine.png) |
| 5. Scenario Analysis | ![Scenario Analysis](screenshots/page5_scenario_analysis.png) |
| 6. Business Line RAROC | ![Business Line RAROC](screenshots/page6_business_line_raroc.png) |

## Key Findings

Running the base-case $500B balance sheet through the engine:

- **Base-case capital & liquidity**: CET1 14.81%, Tier 1 16.30%, Leverage 7.86%, LCR 170.0%, NSFR 123.3% — all comfortably above the 13% / 4% / 110% / 105% management targets.
- **Optimization strategies**: Moderate strategy achieves **15.21% total RAROC** using the full $40,000mm capital budget (binding on the CET1 constraint); Aggressive reaches **16.68% RAROC** by relaxing regulatory buffers toward the minimum; Conservative trades RAROC down to 13.83% for materially larger LCR/NSFR buffers (269.5% / 115.0%).
- **Capital reallocation**: Shifting capital from the lowest-RAROC line (Retail Banking, 2.1% RAROC, below the 10% hurdle) toward the highest-RAROC lines (Fixed Income Trading 32.2%, Derivatives 26.8%) improves **total portfolio RAROC from 13.76% to 15.34% (+1.58pp, +11.5% relative)**, worth an estimated **+$554mm** in annual economic profit — subject to franchise-value floors that prevent fully exiting any line.
- **CCAR severely adverse stress**: A combined equity (-40%), rate (+200bps), credit spread (+300bps) and FX (-15%) shock cuts CET1 from 14.81% to **4.09%** and leverage from 7.86% to 2.85%, breaching the ~10% management target and requiring an estimated **$24,050mm** of capital actions.
- **Basel IV output floor**: A 25% RWA inflation alone brings CET1 from 14.81% to **11.85%**, a $3,875mm shortfall against the 13% target — recoverable in under 2 years of retained earnings, versus the multi-year recapitalization implied by the market-shock scenario.
- **Liquidity stress**: A 10% retail deposit outflow plus wholesale funding closure drops LCR from 170.0% to **74.9%**, a regulatory breach, while NSFR (funded mostly by long-term liabilities) stays above 100%.

## Assumptions & Simplifications

This is an illustrative model, not a production risk engine. Notable simplifications:

- **Balance sheet composition, revenue/cost figures, and funding mix per business line are hand-picked, not sourced from any single institution's financials.**
- The optimizer treats each business line's balance sheet as **scaling linearly** with a per-line "scale factor," which keeps every regulatory constraint affine (a linear program) — a standard simplification for strategic capital-allocation problems, but it does not capture non-linear effects (e.g., concentration risk, market-impact of rapid balance-sheet growth).
- **RAROC per business line is treated as a fixed rate of return per dollar of capital** (marginal RAROC ≈ average RAROC) rather than a declining marginal-return curve.
- The **SIMM implementation is a simplified single-bucket-per-asset-class model**, not the full ISDA SIMM specification (which uses dozens of risk buckets, tenor vertices, and detailed concentration thresholds).
- **Stress-scenario P&L** applies duration/beta-based mark-to-market shocks to trading-book assets (with a 50% hedging discount) and incremental credit-loss provisioning to banking-book loans — a simplification of full CCAR-style loss modeling, which uses econometric loss models calibrated on historical default/recovery data.
- **Liquidity contributions per business line** (HQLA, outflows, ASF, RSF) are derived from each line's asset composition and an assumed short-term/long-term funding split, since the balance sheet model does not tag individual liabilities to individual business lines.
- Economic capital uses a simplified VaR proxy (assets × assumed daily volatility × 99%/10-day scaling factor), not a full historical or Monte Carlo VaR model.

## References

- Basel Committee on Banking Supervision, [*Basel III: A global regulatory framework for more resilient banks and banking systems*](https://www.bis.org/publ/bcbs189.htm) (2011, rev. 2019).
- Basel Committee on Banking Supervision, [*Basel III: The Liquidity Coverage Ratio and liquidity risk monitoring tools*](https://www.bis.org/publ/bcbs238.htm) (2013).
- Basel Committee on Banking Supervision, [*Basel III: the net stable funding ratio*](https://www.bis.org/bcbs/publ/d295.htm) (2014).
- Basel Committee on Banking Supervision, [*Calculation of RWA for credit risk*](https://www.bis.org/basel_framework/standard/CRE.htm) (CRE30–CRE36, IRB approach).
- Basel Committee on Banking Supervision, [*Finalising Basel III (the "Basel IV" output floor)*](https://www.bis.org/bcbs/publ/d424.htm) (2017).
- ISDA, [*SIMM Methodology*](https://www.isda.org/protocol/isda-simm/), version 2.6 (2023).
- Federal Reserve, [*Comprehensive Capital Analysis and Review (CCAR)*](https://www.federalreserve.gov/supervisionreg/ccar.htm) — severely adverse scenario design.

## Connection to Real-World Practice

The structure of this project — a balance-sheet model feeding a regulatory-constrained optimizer that allocates scarce capital across trading and lending businesses — mirrors the kind of work done by **Resource Management Strats** teams at large broker-dealers (e.g. Goldman Sachs' Global Resource Management / Firmwide Strats function). Those teams build the analytics that let a bank's Treasury and business-line heads answer questions like: *which desks are RWA-accretive but capital-inefficient? What is the shadow price of the leverage ratio constraint on the swaps desk? How much LCR headroom does a given repo trade consume?* This project is a small, self-contained version of that problem: it treats capital and liquidity as scarce, priced resources (via the CVXPY shadow prices), models the Basel III/LCR/NSFR constraints those resources are measured against, and optimizes a RAROC objective the way a resource-management or strategic-balance-sheet function would frame a capital-allocation review.

## Project Structure

```
bank_capital_optimizer/
├── app.py                      # Main Streamlit app (6 pages)
├── config.py                   # Regulatory parameters & scenario definitions
├── models/
│   ├── balance_sheet.py        # Bank balance sheet modeling
│   ├── capital.py               # Basel III capital framework
│   ├── liquidity.py             # LCR and NSFR modeling
│   ├── margin.py                 # Initial margin optimization (SIMM)
│   ├── optimization.py          # Capital and liquidity optimization engine (CVXPY)
│   ├── scenario.py               # Stress testing and scenario analysis
│   └── raroc.py                  # Business line RAROC attribution
├── utils/
│   ├── visualizations.py        # Plotly charts
│   └── data.py                   # Market data and regulatory parameter tables
├── tests/
│   ├── test_capital.py
│   ├── test_liquidity.py
│   └── test_optimization.py
├── screenshots/
├── requirements.txt
└── README.md
```
