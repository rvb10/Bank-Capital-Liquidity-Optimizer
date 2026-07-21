"""
margin.py
=========
Simplified Standard Initial Margin Model (SIMM) for OTC derivatives,
modeled on the ISDA SIMM sensitivity-based methodology.

This is an illustrative, single-bucket-per-asset-class simplification of
the full ISDA SIMM specification (which uses many risk buckets, tenor
vertices and detailed concentration thresholds). It captures the
essential mechanics: delta/vega/curvature margins, cross-asset-class
diversification via correlations, portfolio compression, and
margin-minimizing trade selection.

References
----------
- ISDA, "SIMM Methodology, version 2.6" (2023).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import minimize

from config import (
    SIMM_ASSET_CLASSES,
    SIMM_CROSS_CORRELATIONS,
    SIMM_CURVATURE_SCALAR,
    SIMM_DELTA_RISK_WEIGHTS,
    SIMM_VEGA_RISK_WEIGHTS,
)

logger = logging.getLogger(__name__)


@dataclass
class Position:
    """A single derivative position / trade for margin purposes.

    Attributes:
        trade_id: unique trade identifier.
        asset_class: one of config.SIMM_ASSET_CLASSES.
        delta_sensitivity: signed sensitivity to underlying price ($mm per unit move).
        vega_sensitivity: signed sensitivity to implied volatility ($mm per vol pt).
        notional: absolute notional, $mm (for reporting/compression only).
    """

    trade_id: str
    asset_class: str
    delta_sensitivity: float
    vega_sensitivity: float
    notional: float = 0.0


class SIMMCalculator:
    """Sensitivity-based initial margin calculator (simplified SIMM)."""

    def __init__(
        self,
        delta_risk_weights: Optional[Dict[str, float]] = None,
        vega_risk_weights: Optional[Dict[str, float]] = None,
        correlations: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> None:
        self.delta_rw = delta_risk_weights or SIMM_DELTA_RISK_WEIGHTS
        self.vega_rw = vega_risk_weights or SIMM_VEGA_RISK_WEIGHTS
        self.correlations = correlations or SIMM_CROSS_CORRELATIONS
        logger.info("SIMMCalculator initialized for asset classes: %s", SIMM_ASSET_CLASSES)

    # ------------------------------------------------------------------
    # Per-asset-class margins (net of intra-class netting)
    # ------------------------------------------------------------------

    def delta_margin_by_class(self, positions: List[Position], scale: Optional[np.ndarray] = None) -> Dict[str, float]:
        """Net delta margin per asset class = risk_weight * |sum of signed sensitivities|."""
        net_sensitivity = self._net_sensitivity(positions, "delta_sensitivity", scale)
        return {
            ac: abs(net_sensitivity.get(ac, 0.0)) * self.delta_rw.get(ac, 0.0)
            for ac in SIMM_ASSET_CLASSES
        }

    def vega_margin_by_class(self, positions: List[Position], scale: Optional[np.ndarray] = None) -> Dict[str, float]:
        """Net vega margin per asset class = risk_weight * |sum of signed sensitivities|."""
        net_sensitivity = self._net_sensitivity(positions, "vega_sensitivity", scale)
        return {
            ac: abs(net_sensitivity.get(ac, 0.0)) * self.vega_rw.get(ac, 0.0)
            for ac in SIMM_ASSET_CLASSES
        }

    def curvature_margin_by_class(self, positions: List[Position], scale: Optional[np.ndarray] = None) -> Dict[str, float]:
        """Curvature margin: simplified as a scalar of the vega margin (2nd-order gamma proxy)."""
        vega_margins = self.vega_margin_by_class(positions, scale)
        return {ac: v * SIMM_CURVATURE_SCALAR for ac, v in vega_margins.items()}

    def _net_sensitivity(
        self, positions: List[Position], attr: str, scale: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        net: Dict[str, float] = {ac: 0.0 for ac in SIMM_ASSET_CLASSES}
        for i, pos in enumerate(positions):
            weight = 1.0 if scale is None else scale[i]
            net[pos.asset_class] = net.get(pos.asset_class, 0.0) + weight * getattr(pos, attr)
        return net

    # ------------------------------------------------------------------
    # Cross-asset-class aggregation (SIMM-style square-root formula)
    # ------------------------------------------------------------------

    def aggregate_across_classes(self, margins_by_class: Dict[str, float]) -> float:
        """Aggregate per-class margins via the SIMM quadratic correlation formula:

            M = sqrt( sum_i sum_j corr_ij * M_i * M_j )
        """
        classes = list(margins_by_class.keys())
        total = 0.0
        for i in classes:
            for j in classes:
                corr = self.correlations.get(i, {}).get(j, 1.0 if i == j else 0.0)
                total += corr * margins_by_class[i] * margins_by_class[j]
        return float(np.sqrt(max(total, 0.0)))

    # ------------------------------------------------------------------
    # Total margin (net) and gross margin (no netting/diversification)
    # ------------------------------------------------------------------

    def calculate_total_margin(self, positions: List[Position], scale: Optional[np.ndarray] = None) -> Dict[str, float]:
        """Total net initial margin = Delta + Vega + Curvature (each cross-class aggregated)."""
        delta_by_class = self.delta_margin_by_class(positions, scale)
        vega_by_class = self.vega_margin_by_class(positions, scale)
        curv_by_class = self.curvature_margin_by_class(positions, scale)

        delta_total = self.aggregate_across_classes(delta_by_class)
        vega_total = self.aggregate_across_classes(vega_by_class)
        curv_total = self.aggregate_across_classes(curv_by_class)

        return {
            "delta_margin": delta_total,
            "vega_margin": vega_total,
            "curvature_margin": curv_total,
            "total_margin": delta_total + vega_total + curv_total,
            "delta_by_class": delta_by_class,
            "vega_by_class": vega_by_class,
        }

    def calculate_gross_margin(self, positions: List[Position]) -> float:
        """Gross margin: sum of each trade's standalone margin, no netting/diversification."""
        gross = 0.0
        for pos in positions:
            delta_m = abs(pos.delta_sensitivity) * self.delta_rw.get(pos.asset_class, 0.0)
            vega_m = abs(pos.vega_sensitivity) * self.vega_rw.get(pos.asset_class, 0.0)
            curv_m = vega_m * SIMM_CURVATURE_SCALAR
            gross += delta_m + vega_m + curv_m
        return gross

    @staticmethod
    def margin_efficiency_ratio(net_margin: float, gross_margin: float) -> float:
        """Margin efficiency ratio = Net Margin / Gross Margin (lower = more netting benefit)."""
        if gross_margin <= 0:
            return 0.0
        return net_margin / gross_margin

    # ------------------------------------------------------------------
    # Portfolio compression
    # ------------------------------------------------------------------

    def identify_netting_opportunities(
        self, positions: List[Position], offset_tolerance: float = 0.10
    ) -> List[Dict[str, object]]:
        """Identify pairs of offsetting trades within the same asset class whose
        delta sensitivities largely cancel (candidates for compression / tear-up).

        Args:
            positions: list of Position.
            offset_tolerance: max residual |sum| / max(|a|,|b|) to flag as offsetting.
        """
        candidates = []
        by_class: Dict[str, List[Position]] = {}
        for pos in positions:
            by_class.setdefault(pos.asset_class, []).append(pos)

        for asset_class, pos_list in by_class.items():
            for i in range(len(pos_list)):
                for j in range(i + 1, len(pos_list)):
                    a, b = pos_list[i], pos_list[j]
                    if a.delta_sensitivity * b.delta_sensitivity < 0:
                        residual = abs(a.delta_sensitivity + b.delta_sensitivity)
                        scale = max(abs(a.delta_sensitivity), abs(b.delta_sensitivity))
                        if scale > 0 and residual / scale <= offset_tolerance:
                            candidates.append({
                                "asset_class": asset_class,
                                "trade_1": a.trade_id,
                                "trade_2": b.trade_id,
                                "residual_delta": a.delta_sensitivity + b.delta_sensitivity,
                                "notional_compressible": min(a.notional, b.notional),
                            })
        return candidates

    # ------------------------------------------------------------------
    # Margin-minimizing trade selection (scipy SLSQP)
    # ------------------------------------------------------------------

    def optimize_trade_selection(
        self,
        positions: List[Position],
        target_net_sensitivity: Optional[Dict[str, float]] = None,
        tolerance: float = 0.05,
    ) -> Dict[str, object]:
        """Minimize total initial margin by scaling each trade's size (0-100% retained),
        subject to preserving each asset class's net delta sensitivity within `tolerance`
        of its original (target) level.

        Uses scipy.optimize.minimize with method="SLSQP".
        """
        n = len(positions)
        if n == 0:
            return {"success": False, "message": "No positions provided"}

        original_net = self._net_sensitivity(positions, "delta_sensitivity")
        target = target_net_sensitivity or original_net

        x0 = np.ones(n)
        bounds = [(0.0, 1.0)] * n

        def objective(scale: np.ndarray) -> float:
            totals = self.calculate_total_margin(positions, scale)
            return totals["total_margin"]

        constraints = []
        for ac in SIMM_ASSET_CLASSES:
            tgt = target.get(ac, 0.0)
            if abs(tgt) < 1e-9:
                continue

            def make_constraint(asset_class=ac, target_val=tgt):
                def con(scale: np.ndarray) -> float:
                    net = self._net_sensitivity(positions, "delta_sensitivity", scale).get(asset_class, 0.0)
                    return tolerance * abs(target_val) - abs(net - target_val)
                return con

            constraints.append({"type": "ineq", "fun": make_constraint()})

        result = minimize(
            objective, x0, method="SLSQP", bounds=bounds, constraints=constraints,
            options={"maxiter": 200, "ftol": 1e-8},
        )

        gross_margin = self.calculate_gross_margin(positions)
        margin_before = self.calculate_total_margin(positions)["total_margin"]
        margin_after = self.calculate_total_margin(positions, result.x)["total_margin"]

        return {
            "success": bool(result.success),
            "message": result.message,
            "trade_weights": {positions[i].trade_id: float(result.x[i]) for i in range(n)},
            "margin_before": margin_before,
            "margin_after": margin_after,
            "margin_reduction": margin_before - margin_after,
            "margin_reduction_pct": (margin_before - margin_after) / margin_before if margin_before else 0.0,
            "gross_margin": gross_margin,
            "efficiency_before": self.margin_efficiency_ratio(margin_before, gross_margin),
            "efficiency_after": self.margin_efficiency_ratio(margin_after, gross_margin),
        }


# ---------------------------------------------------------------------------
# Illustrative sample derivatives portfolio (used by app.py / tests)
# ---------------------------------------------------------------------------

def sample_portfolio() -> List[Position]:
    """A representative multi-asset-class derivatives book for demos/tests."""
    return [
        Position("IRS_001", "Interest Rates", delta_sensitivity=120.0, vega_sensitivity=8.0, notional=2_500),
        Position("IRS_002", "Interest Rates", delta_sensitivity=-95.0, vega_sensitivity=6.0, notional=2_100),
        Position("SWPN_001", "Interest Rates", delta_sensitivity=40.0, vega_sensitivity=15.0, notional=800),
        Position("CDS_001", "Credit", delta_sensitivity=60.0, vega_sensitivity=4.0, notional=1_200),
        Position("CDS_002", "Credit", delta_sensitivity=-50.0, vega_sensitivity=3.5, notional=1_000),
        Position("EQ_OPT_001", "Equity", delta_sensitivity=35.0, vega_sensitivity=12.0, notional=600),
        Position("EQ_OPT_002", "Equity", delta_sensitivity=-30.0, vega_sensitivity=10.0, notional=550),
        Position("EQ_SWAP_001", "Equity", delta_sensitivity=25.0, vega_sensitivity=2.0, notional=900),
        Position("FX_FWD_001", "FX", delta_sensitivity=80.0, vega_sensitivity=3.0, notional=3_000),
        Position("FX_FWD_002", "FX", delta_sensitivity=-70.0, vega_sensitivity=2.5, notional=2_700),
        Position("FX_OPT_001", "FX", delta_sensitivity=20.0, vega_sensitivity=9.0, notional=500),
        Position("CMDTY_001", "Commodity", delta_sensitivity=18.0, vega_sensitivity=5.0, notional=400),
        Position("CMDTY_002", "Commodity", delta_sensitivity=-12.0, vega_sensitivity=4.0, notional=300),
    ]
