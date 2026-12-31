"""Frequency windows, modal character and threshold-selected transport.

All sums are on irreducible q points. mode_kappa and gv_by_gv already
include the star sum. Counts and scalar heat capacities require multiplicity.
"""
from __future__ import annotations

import numpy as np

from .common import AnalysisError, voigt_projection


def _fraction(numerator, denominator):
    return float(numerator / denominator) if denominator != 0 else None


def _rms(velocity2, capacity, mask):
    if velocity2 is None or capacity is None or capacity[mask].sum() <= 0:
        return None
    return float(np.sqrt(np.average(velocity2[mask], weights=capacity[mask])))


def _temperature_slice(dataset, index, shape, label):
    if dataset.ndim != len(shape) + 1 or dataset.shape[1:] != shape or index >= len(dataset):
        raise AnalysisError(f"Unexpected {label} shape.")
    x = np.asarray(dataset[index], dtype=float)
    if not np.isfinite(x).all() or np.any(x < 0):
        raise AnalysisError(f"Expected finite nonnegative {label}.")
    return x


def characterize(options, axes, kh, tidx, mk, freq, weights_q, groups, gamma):
    """Compute shares within each window and the window's share of all retained modes."""
    if not isinstance(options, dict):
        raise AnalysisError("mode_bands must be an object.")
    selected = options.get("directions")
    if (not isinstance(selected, list) or not selected or len(selected) > 3
            or any(not isinstance(k, str) or k not in axes for k in selected)):
        raise AnalysisError("mode_bands.directions must list one to three configured directions.")
    vectors = np.asarray([axes[k] for k in selected])
    if not np.allclose(vectors @ vectors.T, np.eye(len(vectors)), rtol=0, atol=1e-7):
        raise AnalysisError("Use mutually orthogonal directions for a directional mean.")
    edges = np.asarray(options.get("edges_thz", [1, 5, 10]), dtype=float)
    minimum = float(options.get("minimum_thz", 0))
    threshold = float(options.get("threshold", 0.5))
    if not 0 < threshold < 1:
        raise AnalysisError("mode_bands.threshold must be strictly between 0 and 1.")
    if (not np.isfinite(minimum) or minimum < 0 or edges.ndim != 1 or not np.isfinite(edges).all()
            or np.any(edges <= minimum) or np.any(np.diff(edges) <= 0)):
        raise AnalysisError("Use strictly increasing finite edges above a nonnegative minimum_thz.")

    def projected(tensor):
        return np.mean([voigt_projection(tensor, a) for a in vectors], axis=0)

    n = int(weights_q.sum())
    star = np.broadcast_to(weights_q[:, None], freq.shape)
    k = projected(mk) / n
    positive = freq > minimum
    if not positive.any():
        raise AnalysisError("No frequencies above mode_bands.minimum_thz.")
    cap = v2 = fixed = None
    if "heat_capacity" in kh:
        heat = _temperature_slice(kh["heat_capacity"], tidx, freq.shape, "heat_capacity")
        cap = heat * star / n
        if "gv_by_gv" in kh:
            gv = np.asarray(kh["gv_by_gv"][:], dtype=float)
            if gv.shape != (*freq.shape, 6) or not np.isfinite(gv).all():
                raise AnalysisError("Invalid gv_by_gv tensor.")
            vstar = projected(gv)
            if np.any(vstar < -1e-10):
                raise AnalysisError("Negative projected velocity square.")
            vstar = np.maximum(vstar, 0)
            v2 = 1e4 * vstar / star  # (THz angstrom)^2 to (m/s)^2
            if "kappa_unit_conversion" in kh:
                factor = np.asarray(kh["kappa_unit_conversion"][()])
                if factor.size != 1 or not np.isfinite(factor).all() or factor.item() <= 0:
                    raise AnalysisError("Invalid kappa_unit_conversion.")
                # With lifetime 1 ps, 1 / (2 gamma) becomes 2 pi for gamma in THz.
                fixed = float(factor.item()) * heat * vstar * (2 * np.pi / n)

    meta = {
        "directions": selected, "direction_reduction": "mean of projected conductivities",
        "edges_thz": edges.tolist(), "minimum_thz_exclusive": minimum,
        "threshold_exclusive": threshold, "group_metric": "mass-weighted eigenvector character",
        "retained_kappa_w_mk": float(k[positive].sum()),
        "excluded_kappa_w_mk": float(k[~positive].sum()),
        "excluded_weighted_count": int(star[~positive].sum()),
        "signed_contributions": bool(np.any(k[positive] < 0)),
        "capacity_available": cap is not None, "velocity_available": v2 is not None,
        "fixed_1ps_available": fixed is not None,
    }
    bins = np.searchsorted(edges, freq, side="right")
    rows = []
    for j in range(-1, len(edges) + 1):
        keep = positive if j < 0 else positive & (bins == j)
        count = int(star[keep].sum())
        conductivity = k[keep].sum()
        for name, weight in groups.items():
            above = keep & (weight > threshold)
            character = np.sum(k[keep] * weight[keep])
            rows.append({
                "window": "all" if j < 0 else str(j + 1),
                "lower_thz": minimum if j <= 0 else float(edges[j - 1]),
                "upper_thz": float(edges[j]) if 0 <= j < len(edges) else None,
                "group": name, "threshold": threshold,
                "weighted_mode_count": count, "kappa_w_mk": float(conductivity),
                "window_fraction_kappa": _fraction(conductivity, k[positive].sum()),
                "projected_w_mk": float(character),
                "projected_fraction_kappa": _fraction(character, conductivity),
                "above_weighted_count": int(star[above].sum()),
                "above_fraction_modes": _fraction(star[above].sum(), count),
                "above_w_mk": float(k[above].sum()),
                "above_fraction_kappa": _fraction(k[above].sum(), conductivity),
                "above_fraction_heat_capacity": (
                    _fraction(cap[above].sum(), cap[keep].sum()) if cap is not None else None),
                "above_v_rms_m_s": _rms(v2, cap, above),
                "other_v_rms_m_s": _rms(v2, cap, keep & ~above),
                "fixed_1ps_w_mk": float(fixed[keep].sum()) if fixed is not None else None,
                "above_fraction_fixed_1ps": (
                    _fraction(fixed[above].sum(), fixed[keep].sum()) if fixed is not None else None),
                "gamma_ge_frequency_fraction_kappa": (
                    _fraction(k[keep & (gamma >= freq)].sum(), conductivity) if gamma is not None else None),
            })
    return meta, rows
