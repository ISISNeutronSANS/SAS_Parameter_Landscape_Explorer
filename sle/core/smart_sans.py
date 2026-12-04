"""
Smart_SANS integration module for SAS Landscape Explorer.
Provides Separable Nonlinear Least Squares (SNLS), bounded landscape exploration,
valley-floor detection, and candidate local minima discovery.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.optimize import lsq_linear
from sasmodels.core import load_model
from sasmodels.data import empty_data1D
from sasmodels.direct_model import DirectModel


def load_kernel_safe(kernel_or_name: Any):
    """Load a sasmodels kernel safely, supporting aliases and composites."""
    if hasattr(kernel_or_name, "info") and hasattr(kernel_or_name.info, "parameters"):
        return kernel_or_name
    name = str(kernel_or_name).strip()
    if name in ("Ellipsoid_Rasberry", "EllipsoidRasberry"):
        name = "ellipsoid+raspberry+power_law"
    elif name in ("Hayter_CoreShellSphere", "hayter_coreshellsphere", "hayter_core_shell_sphere"):
        try:
            return load_model(name)
        except Exception:
            return load_model("power_law+core_shell_sphere@hayter_msa")
    elif name in ("Hard_CoreShellSphere", "hard_coreshellsphere", "hard_core_shell_sphere"):
        try:
            return load_model(name)
        except Exception:
            return load_model("power_law+core_shell_sphere@hardsphere")
    elif name in ("Sticky_Ellipsoids", "sticky_ellipsoids", "sticky_ellipsoid"):
        try:
            return load_model(name)
        except Exception:
            return load_model("power_law+ellipsoid@stickyhardsphere")
    return load_model(name)


def get_all_kernel_parameter_names(kernel) -> List[str]:
    """Extract all parameter names from kernel info."""
    names = []
    if hasattr(kernel.info, "parameters"):
        if hasattr(kernel.info.parameters, "kernel_parameters"):
            names.extend([p.name for p in kernel.info.parameters.kernel_parameters])
        if hasattr(kernel.info.parameters, "common_parameters"):
            names.extend([p.name for p in kernel.info.parameters.common_parameters])
    return sorted(list(set(names)))


def inspect_model_parameters(kernel) -> Tuple[List[str], List[str]]:
    """Separate model parameters into linear (scale, background) and nonlinear."""
    all_param_names = get_all_kernel_parameter_names(kernel)
    comp_scales = [p for p in all_param_names if "_" in p and p.endswith("_scale")]

    if comp_scales:
        linear_params = sorted(comp_scales)
        if "background" in all_param_names:
            linear_params.append("background")
    else:
        linear_params = []
        if "scale" in all_param_names:
            linear_params.append("scale")
        if "background" in all_param_names:
            linear_params.append("background")

    linear_set = set(linear_params)
    nonlinear_params = [p for p in all_param_names if p not in linear_set]
    return sorted(linear_params), sorted(nonlinear_params)


def solve_bvls(
    basis_matrix: np.ndarray,
    measured: np.ndarray,
    uncertainty: np.ndarray,
    lower_bounds: Optional[np.ndarray] = None,
    upper_bounds: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Solve Bounded Variable Least Squares (BVLS) instantaneously."""
    N, P = basis_matrix.shape
    w = 1.0 / np.maximum(uncertainty, 1e-12)
    w_B = w[:, None] * basis_matrix
    w_y = w * measured

    if lower_bounds is None:
        lower_bounds = np.zeros(P, dtype=float)
    if upper_bounds is None:
        upper_bounds = np.full(P, np.inf, dtype=float)

    if not np.all(np.isfinite(w_B)) or not np.all(np.isfinite(w_y)):
        c_opt = np.zeros(P, dtype=float)
        fitted_intensity = np.zeros(N, dtype=float)
        return c_opt, fitted_intensity, float("inf")

    res = lsq_linear(w_B, w_y, bounds=(lower_bounds, upper_bounds), method="bvls")
    c_opt = res.x
    fitted_intensity = basis_matrix @ c_opt
    residuals = (measured - fitted_intensity) * w
    dof = max(N - P, 1)
    reduced_chisq = float(np.sum(residuals**2) / dof)
    return c_opt, fitted_intensity, reduced_chisq


def construct_basis_matrix(
    q: np.ndarray,
    kernel,
    nonlinear_values: Dict[str, float],
    fixed_values: Optional[Dict[str, float]] = None,
    default_values: Optional[Dict[str, float]] = None,
    return_fixed: bool = False,
) -> Union[Tuple[np.ndarray, List[str]], Tuple[np.ndarray, List[str], np.ndarray]]:
    """
    Construct basis design matrix B(q) for free linear components.
    Excludes fixed scales and fixed background, and computes the fixed intensity offset I_fixed.
    """
    data = empty_data1D(q)
    direct = DirectModel(data, kernel)
    available = get_all_kernel_parameter_names(kernel)

    raw_params = {}
    if default_values:
        raw_params.update(default_values)
    if fixed_values:
        raw_params.update(fixed_values)
    raw_params.update(nonlinear_values)

    base_params = {k: v for k, v in raw_params.items() if k in available}
    for mode_name in ("B_structure_factor_mode", "B_radius_effective_mode", "structure_factor_mode", "radius_effective_mode"):
        if mode_name in available and mode_name not in base_params:
            base_params[mode_name] = 1.0

    base_params.pop("B_radius_effective", None)
    base_params.pop("radius_effective", None)

    fixed_dict = dict(fixed_values) if fixed_values else {}
    comp_scales = [p for p in available if "_" in p and p.endswith("_scale")]
    all_scales = sorted(comp_scales) if comp_scales else (["scale"] if "scale" in available else [])

    free_scales = [s for s in all_scales if s not in fixed_dict]
    bg_is_free = ("background" in available and "background" not in fixed_dict)

    # Compute fixed baseline intensity contribution
    eval_fixed = dict(base_params)
    for s in free_scales:
        eval_fixed[s] = 0.0
    if bg_is_free:
        eval_fixed["background"] = 0.0
    eval_fixed.pop("B_radius_effective", None)
    eval_fixed.pop("radius_effective", None)

    has_fixed_scale = any(s in fixed_dict for s in all_scales)
    has_fixed_bg = ("background" in fixed_dict)
    if has_fixed_scale or has_fixed_bg:
        try:
            I_fixed = direct(**eval_fixed)
        except Exception:
            I_fixed = np.zeros_like(q)
    else:
        I_fixed = np.zeros_like(q)

    columns = []
    col_names = []

    if len(all_scales) > 1 or (all_scales and all_scales[0] != "scale"):
        for comp_scale in free_scales:
            eval_params = dict(base_params)
            for s in all_scales:
                eval_params[s] = 0.0
            eval_params["background"] = 0.0
            eval_params[comp_scale] = 1.0
            eval_params.pop("B_radius_effective", None)
            eval_params.pop("radius_effective", None)
            col_I = direct(**eval_params)
            columns.append(col_I)
            col_names.append(comp_scale)
    else:
        if "scale" in free_scales:
            eval_params = dict(base_params)
            eval_params["scale"] = 1.0
            eval_params["background"] = 0.0
            eval_params.pop("B_radius_effective", None)
            eval_params.pop("radius_effective", None)
            col_I = direct(**eval_params)
            columns.append(col_I)
            col_names.append("scale")

    if bg_is_free:
        columns.append(np.ones_like(q))
        col_names.append("background")

    if columns:
        B = np.column_stack(columns)
    else:
        B = np.empty((len(q), 0), dtype=np.float64)

    if return_fixed:
        return B, col_names, I_fixed
    return B, col_names


def extract_fingerprint(
    q: np.ndarray,
    intensity: np.ndarray,
    n_shape_bins: int = 10,
) -> np.ndarray:
    """Extract multi-scale morphological fingerprint vector from scattering curve."""
    valid = (q > 0) & (intensity > 0) & np.isfinite(q) & np.isfinite(intensity)
    q_v = q[valid]
    I_v = intensity[valid]

    q2 = q_v[:15] ** 2
    log_I = np.log(I_v[:15])
    slope, _ = np.polyfit(q2, log_I, 1)
    rg_est = np.sqrt(max(-3.0 * slope, 1e-4))
    log_rg = float(np.log10(np.clip(rg_est, 1.0, 10000.0)))

    log_q_high = np.log10(q_v[-15:])
    log_I_high = np.log10(I_v[-15:])
    porod_slope, _ = np.polyfit(log_q_high, log_I_high, 1)
    porod_slope = float(np.clip(porod_slope, -6.0, 0.0))

    I_norm = I_v / np.trapezoid(I_v, q_v) if hasattr(np, "trapezoid") else I_v / np.trapz(I_v, q_v)
    m1 = float(np.trapezoid(q_v * I_norm, q_v) if hasattr(np, "trapezoid") else np.trapz(q_v * I_norm, q_v))
    log_m1 = float(np.log10(max(m1, 1e-6)))

    q_bins = np.logspace(np.log10(q_v[0]), np.log10(q_v[-1]), n_shape_bins + 1)
    shape_profile = []
    for i in range(n_shape_bins):
        mask = (q_v >= q_bins[i]) & (q_v < q_bins[i + 1])
        if np.any(mask):
            shape_profile.append(float(np.mean(np.log10(I_v[mask]))))
        else:
            shape_profile.append(0.0)

    prof = np.array(shape_profile)
    prof_norm = (prof - np.mean(prof)) / (np.std(prof) + 1e-8)
    return np.concatenate([[log_rg, porod_slope, log_m1], prof_norm])


def explore_bounded_landscape(
    kernel: Any,
    q: np.ndarray,
    intensity: np.ndarray,
    uncertainty: np.ndarray,
    bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    fixed_params: Optional[Dict[str, float]] = None,
    default_params: Optional[Dict[str, float]] = None,
    n_samples: int = 1500,
    top_k_candidates: int = 5,
    min_separation_ratio: float = 0.12,
    random_seed: int = 42,
    library: Optional[Any] = None,
) -> Tuple[List[Dict[str, Any]], np.ndarray, np.ndarray, Dict[str, Any]]:
    """Self-contained SNLS/BVLS bounded landscape exploration."""
    kernel = load_kernel_safe(kernel)
    q = np.asarray(q, dtype=float)
    intensity = np.asarray(intensity, dtype=float)
    uncertainty = np.asarray(uncertainty, dtype=float)

    valid = np.isfinite(q) & np.isfinite(intensity) & np.isfinite(uncertainty) & (q > 0) & (uncertainty > 0)
    q_v = q[valid]
    I_v = intensity[valid]
    dI_v = uncertainty[valid]

    linear_params, nonlinear_params = inspect_model_parameters(kernel)
    exclude_angles = {"theta", "phi", "psi", "A_theta", "A_phi", "A_psi", "B_theta", "B_phi", "B_psi"}
    fixed_dict = dict(fixed_params) if fixed_params else {}
    base_defaults = dict(default_params) if default_params else {}

    if hasattr(kernel, "info") and hasattr(kernel.info, "parameters"):
        for p in kernel.info.parameters.kernel_parameters:
            if p.name not in base_defaults:
                try:
                    base_defaults[p.name] = float(p.default)
                except Exception:
                    pass

    available_pars = set(get_all_kernel_parameter_names(kernel))
    mode_params = {"B_structure_factor_mode", "B_radius_effective_mode", "structure_factor_mode", "radius_effective_mode"}
    for mp in mode_params:
        if mp in available_pars:
            if mp not in fixed_dict:
                fixed_dict[mp] = 1.0
            base_defaults[mp] = 1.0

    base_defaults.pop("B_radius_effective", None)
    base_defaults.pop("radius_effective", None)
    fixed_dict.pop("B_radius_effective", None)
    fixed_dict.pop("radius_effective", None)

    non_model_pars = {"theta", "phi", "psi", "A_theta", "A_phi", "A_psi", "B_theta", "B_phi", "B_psi", "B_radius_effective", "radius_effective"}
    free_nl = [p for p in nonlinear_params if p not in non_model_pars and p not in fixed_dict and not p.endswith("_mode")]
    active_lin = [p for p in linear_params if p not in fixed_dict]
    all_param_names = free_nl + active_lin

    q_min, q_max = float(np.min(q_v)), float(np.max(q_v))
    r_low = max(np.pi / q_max, 2.0)
    r_high = min(2.5 * np.pi / q_min, 3000.0)

    active_bounds: Dict[str, Tuple[float, float]] = {}
    for p in free_nl:
        if bounds and p in bounds:
            b_low, b_high = float(bounds[p][0]), float(bounds[p][1])
            if b_low > b_high:
                b_low, b_high = b_high, b_low
            elif b_low == b_high:
                b_high = b_low + 1e-5
            active_bounds[p] = (b_low, b_high)
        elif "radius" in p or "length" in p or "thickness" in p:
            active_bounds[p] = (r_low, r_high)
        elif "sld" in p:
            active_bounds[p] = (-2.0, 15.0)
        elif "volfraction" in p:
            active_bounds[p] = (1e-4, 0.74)
        elif "power" in p:
            active_bounds[p] = (1.0, 5.0)
        else:
            def_val = abs(base_defaults.get(p, 1.0))
            if def_val <= 1e-4:
                active_bounds[p] = (0.0, 10.0)
            else:
                active_bounds[p] = (max(def_val * 0.1, 1e-4), max(def_val * 10.0, 1.0))

    rng = np.random.default_rng(random_seed)
    candidates_nl_list: List[Dict[str, float]] = []

    geom_params = [p for p in free_nl if "radius" in p or "length" in p or "thickness" in p]
    if geom_params:
        primary_p = geom_params[0]
        low_g, high_g = active_bounds[primary_p]
        n_scan = min(120, max(60, n_samples // 2))
        scan_vals = np.linspace(low_g, min(high_g, 400.0), n_scan)
        if high_g > 400.0:
            extra_log = np.logspace(np.log10(400.0), np.log10(high_g), 20)
            scan_vals = np.unique(np.sort(np.concatenate([scan_vals, extra_log])))

        scan_records = []
        for val in scan_vals:
            cand = {}
            for p in free_nl:
                if p == primary_p:
                    cand[p] = float(val)
                else:
                    cand[p] = float(base_defaults.get(p, (active_bounds[p][0] + active_bounds[p][1]) / 2.0))
            candidates_nl_list.append(cand)
            try:
                B, col_names, I_fixed = construct_basis_matrix(
                    q_v, kernel, cand, fixed_dict, default_values=base_defaults, return_fixed=True
                )
                y_target = I_v - I_fixed
                if B.shape[1] > 0:
                    c_opt, fitted_lin, _ = solve_bvls(B, y_target, dI_v)
                    fitted_total = I_fixed + fitted_lin
                else:
                    fitted_total = I_fixed
                diff = (I_v - fitted_total) / np.maximum(dI_v, 1e-12)
                dof = max(len(I_v) - len(free_nl) - len(col_names), 1)
                red_chi2 = float(np.sum(diff**2) / dof)
                scan_records.append((float(val), cand, float(red_chi2)))
            except Exception:
                scan_records.append((float(val), cand, float("inf")))

        for i in range(1, len(scan_records) - 1):
            x1, c1, y1 = scan_records[i - 1]
            x2, c2, y2 = scan_records[i]
            x3, c3, y3 = scan_records[i + 1]
            if y2 < y1 and y2 < y3 and np.isfinite(y2):
                denom = (y3 - 2.0 * y2 + y1)
                numer = (y3 - y1)
                h = x2 - x1
                if denom > 1e-12:
                    r_opt = x2 - 0.5 * h * (numer / denom)
                    if x1 <= r_opt <= x3:
                        cand_opt = dict(c2)
                        cand_opt[primary_p] = float(r_opt)
                        candidates_nl_list.append(cand_opt)

    if library is not None:
        try:
            fp = extract_fingerprint(q_v, I_v)
            _, top_indices = library.query(fp, top_k=min(30, len(library.param_values)))
            for idx in top_indices:
                cand_from_lib = library.get_candidate_params(idx)
                cand = {}
                for p in free_nl:
                    if p in cand_from_lib:
                        cand[p] = float(np.clip(cand_from_lib[p], active_bounds[p][0], active_bounds[p][1]))
                    else:
                        cand[p] = float(base_defaults.get(p, (active_bounds[p][0] + active_bounds[p][1]) / 2.0))
                candidates_nl_list.append(cand)
        except Exception:
            pass

    n_rand = max(n_samples - len(candidates_nl_list), 50)
    for _ in range(n_rand):
        cand = {}
        for p in free_nl:
            low, high = active_bounds[p]
            if low > high:
                low, high = high, low
            elif low == high:
                high = low + 1e-5
            if "radius" in p or "length" in p or "thickness" in p:
                l_min = np.log10(max(low, 1.0))
                l_max = np.log10(max(high, 2.0))
                if l_min >= l_max:
                    cand[p] = float(low)
                else:
                    cand[p] = float(10 ** rng.uniform(l_min, l_max))
            elif "volfraction" in p:
                l_min = np.log10(max(low, 1e-4))
                l_max = np.log10(max(high, 1e-3))
                if l_min >= l_max:
                    cand[p] = float(low)
                else:
                    cand[p] = float(10 ** rng.uniform(l_min, l_max))
            else:
                cand[p] = float(rng.uniform(low, high))
        candidates_nl_list.append(cand)

    evaluated_records = []
    for cand_nl in candidates_nl_list:
        try:
            B, col_names, I_fixed = construct_basis_matrix(
                q_v, kernel, cand_nl, fixed_dict, default_values=base_defaults, return_fixed=True
            )
            y_target = I_v - I_fixed
            if B.shape[1] > 0:
                c_opt, fitted_lin, _ = solve_bvls(B, y_target, dI_v)
                fitted_total = I_fixed + fitted_lin
            else:
                c_opt = np.empty(0, dtype=float)
                fitted_total = I_fixed
            diff = (I_v - fitted_total) / np.maximum(dI_v, 1e-12)
            dof = max(len(I_v) - len(free_nl) - len(col_names), 1)
            red_chi2 = float(np.sum(diff**2) / dof)

            if np.isfinite(red_chi2) and red_chi2 > 0:
                p_full = dict(base_defaults)
                p_full.update(fixed_dict)
                p_full.update(cand_nl)
                for col, val in zip(col_names, c_opt):
                    p_full[col] = float(val)

                evaluated_records.append({
                    "params": p_full,
                    "nonlinear_params": cand_nl,
                    "linear_params": {col: float(val) for col, val in zip(col_names, c_opt)},
                    "chi2": float(red_chi2),
                })
        except Exception:
            continue

    if not evaluated_records:
        fallback_p = dict(base_defaults)
        fallback_p.update(fixed_dict)
        fallback_p.pop("B_radius_effective", None)
        fallback_p.pop("radius_effective", None)
        return (
            [{"candidate_id": 1, "rank": 1, "params": fallback_p, "chi2": 1e6, "nonlinear_params": {}, "linear_params": {}, "distance_to_best": 0.0}],
            np.zeros((1, len(all_param_names))),
            np.array([1e6]),
            {"param_names": all_param_names, "nonlinear_params": free_nl, "linear_params": active_lin, "bounds": active_bounds, "n_evaluated": 0, "n_candidates": 1},
        )

    evaluated_records.sort(key=lambda r: r["chi2"])

    candidate_minima: List[Dict[str, Any]] = []
    for rec in evaluated_records:
        cand_nl = rec["nonlinear_params"]
        if not candidate_minima:
            rec_copy = dict(rec)
            rec_copy["candidate_id"] = 1
            rec_copy["rank"] = 1
            rec_copy["distance_to_best"] = 0.0
            candidate_minima.append(rec_copy)
            if len(candidate_minima) >= top_k_candidates:
                break
            continue

        is_distinct = True
        min_dist_to_existing = float("inf")
        for existing in candidate_minima:
            dist_sq = 0.0
            for p in free_nl:
                low, high = active_bounds[p]
                span = max(high - low, 1e-9)
                diff = (cand_nl[p] - existing["nonlinear_params"][p]) / span
                dist_sq += diff * diff
            dist = float(np.sqrt(dist_sq / max(len(free_nl), 1)))
            if dist < min_dist_to_existing:
                min_dist_to_existing = dist
            if dist < min_separation_ratio:
                is_distinct = False
                break

        if is_distinct:
            rec_copy = dict(rec)
            rec_copy["candidate_id"] = len(candidate_minima) + 1
            rec_copy["rank"] = len(candidate_minima) + 1
            dist_to_best_sq = 0.0
            for p in free_nl:
                low, high = active_bounds[p]
                span = max(high - low, 1e-9)
                diff = (cand_nl[p] - candidate_minima[0]["nonlinear_params"][p]) / span
                dist_to_best_sq += diff * diff
            rec_copy["distance_to_best"] = float(np.sqrt(dist_to_best_sq / max(len(free_nl), 1)))
            candidate_minima.append(rec_copy)
            if len(candidate_minima) >= top_k_candidates:
                break

    n_pts = len(evaluated_records)
    n_pars = len(all_param_names)
    all_samples = np.empty((n_pts, n_pars), dtype=np.float64)
    all_chi2 = np.empty(n_pts, dtype=np.float64)

    for i, rec in enumerate(evaluated_records):
        all_chi2[i] = rec["chi2"]
        for j, name in enumerate(all_param_names):
            all_samples[i, j] = rec["params"].get(name, 0.0)

    metadata = {
        "param_names": all_param_names,
        "nonlinear_params": free_nl,
        "linear_params": active_lin,
        "bounds": active_bounds,
        "n_evaluated": n_pts,
        "n_candidates": len(candidate_minima[:top_k_candidates]),
    }
    return candidate_minima[:top_k_candidates], all_samples, all_chi2, metadata


__all__ = [
    "explore_bounded_landscape",
    "inspect_model_parameters",
    "construct_basis_matrix",
    "solve_bvls",
    "extract_fingerprint",
    "load_kernel_safe",
]
