"""
Landscape sampling engine for SAS models.
Performs optimization, Hessian and covariance estimation, eigendecomposition
(H = V Λ V^T), exploration of stiff and sloppy directions, and best-fit manifold tracing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares

from .evaluator import ModelEvaluator


@dataclass
class FitResult:
    """Data container for fit results and landscape topology metrics."""

    success: bool
    model_name: str
    params: Dict[str, float]
    param_names: List[str]
    chi2_min: float
    chi2_sum: float
    residuals: np.ndarray
    jacobian: np.ndarray
    hessian: np.ndarray
    covariance: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    std_errors: Dict[str, float]
    correlation_matrix: np.ndarray
    stiff_directions: List[Dict[str, Any]] = field(default_factory=list)
    sloppy_directions: List[Dict[str, Any]] = field(default_factory=list)
    manifold_samples: Optional[np.ndarray] = None
    manifold_chi2: Optional[np.ndarray] = None
    summary_text: str = ""
    n_under_10: int = 0
    n_under_12: int = 0
    n_under_100: int = 0
    target_threshold: float = 10.0
    basin_threshold: float = 100.0
    all_param_names: List[str] = field(default_factory=list)
    fixed_params: Dict[str, float] = field(default_factory=dict)
    candidate_minima: List[Dict[str, Any]] = field(default_factory=list)
    selected_display_mode: str = "narrow"
    selected_range: Tuple[float, float] = (0.0, 10.0)

    def get_solutions_in_range(
        self,
        min_chi2: float = 0.0,
        max_chi2: float = 10.0,
        relative: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Filter manifold samples within tolerance.
        If relative is True, filters where (chi2 - chi2_min) in [min_chi2, max_chi2].
        If relative is False, filters where chi2 in [min_chi2, max_chi2].
        """
        if self.manifold_samples is None or len(self.manifold_samples) == 0:
            return np.empty((0, len(self.param_names))), np.empty((0,))
        metric_vals = (self.manifold_chi2 - self.chi2_min) if relative else self.manifold_chi2
        if relative:
            metric_vals = np.maximum(metric_vals, 0.0)
        mask = (metric_vals >= min_chi2 - 1e-9) & (metric_vals <= max_chi2 + 1e-9)
        if not np.any(mask):
            return np.empty((0, len(self.param_names))), np.empty((0,))
        return self.manifold_samples[mask], self.manifold_chi2[mask]

    def get_param_ranges_for_range(
        self,
        min_chi2: float = 0.0,
        max_chi2: float = 10.0,
        relative: bool = True,
    ) -> Dict[str, Dict[str, float]]:
        """Calculate min, max, best for each parameter within [min_chi2, max_chi2]."""
        samples, _ = self.get_solutions_in_range(min_chi2, max_chi2, relative=relative)
        ranges = {}
        for i, name in enumerate(self.param_names):
            p_best = self.params.get(name, 0.0)
            if len(samples) > 0:
                p_min = float(np.min(samples[:, i]))
                p_max = float(np.max(samples[:, i]))
            else:
                p_min = p_best
                p_max = p_best
            ranges[name] = {"best": p_best, "min": p_min, "max": p_max}
        return ranges


class LandscapeSampler:
    """
    Explores χ² hypersurfaces, identifies stiff/sloppy eigenmodes,
    and maps the near-optimal manifold {θ | χ²(θ) < χ²_min + Δ}.
    """

    def __init__(
        self,
        evaluator: ModelEvaluator,
        fit_params: Optional[List[str]] = None,
        bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    ):
        """
        Args:
            evaluator: Initialized ModelEvaluator.
            fit_params: Subset of parameter names to fit/sample (defaults to free model params).
            bounds: Optional parameter bounds dict {name: (low, high)}.
        """
        self.evaluator = evaluator

        fitable_1d = self.evaluator.get_fitable_1d_parameters()
        if fit_params is None:
            # Default to all available 1D parameters
            self.fit_params = fitable_1d.copy()
        else:
            self.fit_params = [p for p in fit_params if p in fitable_1d]
            if not self.fit_params:
                self.fit_params = fitable_1d.copy()

        self.bounds: Dict[str, Tuple[float, float]] = {}
        for p in self.fit_params:
            if bounds and p in bounds:
                self.bounds[p] = bounds[p]
            elif p in self.evaluator.param_bounds:
                b = self.evaluator.param_bounds[p]
                if "sld" in p:
                    low = max(b[0], -20.0) if np.isfinite(b[0]) else -20.0
                    high = min(b[1], 50.0) if np.isfinite(b[1]) else 50.0
                elif "background" in p:
                    low = max(b[0], 0.0) if np.isfinite(b[0]) else 0.0
                    high = min(b[1], 1e3) if np.isfinite(b[1]) else 1e3
                elif "scale" in p:
                    low = max(b[0], 1e-6) if np.isfinite(b[0]) else 1e-6
                    high = min(b[1], 1e6) if np.isfinite(b[1]) else 1e6
                else:
                    low = max(b[0], 1e-4) if np.isfinite(b[0]) else 1e-4
                    high = min(b[1], 1e5) if np.isfinite(b[1]) else 1e5
                self.bounds[p] = (low, high)
            else:
                val = self.evaluator.default_params.get(p, 1.0)
                low = -20.0 if "sld" in p else (0.0 if "background" in p else max(1e-4, val * 0.01))
                high = 50.0 if "sld" in p else (1e3 if "background" in p else val * 100.0)
                self.bounds[p] = (low, high)

    def _residuals_func(self, p_vec: np.ndarray, base_params: Dict[str, float]) -> np.ndarray:
        p_dict = base_params.copy()
        for name, val in zip(self.fit_params, p_vec):
            p_dict[name] = float(val)
        return self.evaluator.residuals(p_dict)

    def compute_jacobian(
        self,
        params: Dict[str, float],
        rel_step: float = 1e-4,
    ) -> np.ndarray:
        """
        Compute Jacobian matrix J_ki = d r_k / d theta_i via central finite differences.
        """
        r0 = self.evaluator.residuals(params)
        n_data = len(r0)
        n_pars = len(self.fit_params)
        j_mat = np.zeros((n_data, n_pars), dtype=np.float64)

        for i, name in enumerate(self.fit_params):
            val = float(params.get(name, self.evaluator.default_params[name]))
            step = max(abs(val) * rel_step, 1e-6)

            p_plus = params.copy()
            p_plus[name] = val + step
            r_plus = self.evaluator.residuals(p_plus)

            p_minus = params.copy()
            p_minus[name] = val - step
            r_minus = self.evaluator.residuals(p_minus)

            j_mat[:, i] = (r_plus - r_minus) / (2.0 * step)

        return j_mat

    def fit(
        self,
        initial_params: Optional[Dict[str, float]] = None,
        method: str = "trf",
        max_nfev: int = 500,
    ) -> FitResult:
        """
        Perform least-squares fit and compute local curvature, Hessian, and eigenmodes.
        """
        base_p = self.evaluator.default_params.copy()
        if initial_params:
            for k in self.fit_params:
                if k in initial_params:
                    base_p[k] = float(initial_params[k])
        else:
            # If scale is in fit_params and not provided, estimate scale from data
            if "scale" in self.fit_params:
                try:
                    f0 = self.evaluator.evaluate(base_p)
                    w = self.evaluator._inv_dy_sq
                    y = self.evaluator.data.y
                    denom = np.dot(f0 * f0, w)
                    if denom > 0:
                        base_p["scale"] = max(float(np.dot(y * f0, w) / denom), 1e-6)
                except Exception:
                    pass

        x0 = np.array([float(base_p[k]) for k in self.fit_params], dtype=np.float64)
        lower_b = np.array([self.bounds[k][0] for k in self.fit_params], dtype=np.float64)
        upper_b = np.array([self.bounds[k][1] for k in self.fit_params], dtype=np.float64)

        # Clip x0 strictly inside bounds
        x0 = np.clip(x0, lower_b + 1e-7, upper_b - 1e-7)

        opt_res = least_squares(
            fun=self._residuals_func,
            x0=x0,
            bounds=(lower_b, upper_b),
            method=method,
            max_nfev=max_nfev,
            diff_step=1e-4,
            args=(base_p,),
        )

        best_params = base_p.copy()
        for k, v in zip(self.fit_params, opt_res.x):
            best_params[k] = float(v)

        residuals = opt_res.fun
        chi2_sum = float(np.dot(residuals, residuals))
        n_data = len(residuals)
        n_free = len(self.fit_params)
        dof = max(n_data - n_free, 1)
        chi2_min = chi2_sum / dof

        # Jacobian and Hessian calculation
        if (
            hasattr(opt_res, "jac")
            and opt_res.jac is not None
            and opt_res.jac.shape == (n_data, n_free)
            and np.linalg.norm(opt_res.jac) > 1e-12
        ):
            jacobian = np.asarray(opt_res.jac, dtype=np.float64)
        else:
            jacobian = self.compute_jacobian(best_params, rel_step=1e-4)

        # Gauss-Newton Hessian approximation: H = J^T J
        hessian = np.dot(jacobian.T, jacobian)

        # Covariance matrix via SVD / Moore-Penrose pseudo-inverse
        try:
            cov = np.linalg.pinv(hessian)
        except Exception:
            cov = np.diag(1.0 / np.maximum(np.diag(hessian), 1e-12))

        # 1-sigma standard errors (scaled by reduced chi2)
        variance = np.diag(cov)
        s_sq = chi2_sum / dof
        std_errors = {}
        for i, k in enumerate(self.fit_params):
            std_errors[k] = float(np.sqrt(max(variance[i] * s_sq, 0.0)))

        # Correlation matrix R_ij = C_ij / sqrt(C_ii * C_jj)
        corr_matrix = np.zeros_like(cov)
        std_diag = np.sqrt(np.maximum(np.diag(cov), 1e-18))
        for i in range(n_free):
            for j in range(n_free):
                denom = std_diag[i] * std_diag[j]
                corr_matrix[i, j] = cov[i, j] / denom if denom > 0 else 0.0
        np.fill_diagonal(corr_matrix, 1.0)
        corr_matrix = np.clip(corr_matrix, -1.0, 1.0)

        # Eigendecomposition H = V Λ V^T
        eigvals, eigvecs = np.linalg.eigh(hessian)
        # Sort descending (stiffest first, sloppiest last)
        idx = np.argsort(eigvals)[::-1]
        eigvals = eigvals[idx]
        eigvecs = eigvecs[:, idx]

        max_ev = max(float(eigvals[0]), 1e-12)
        stiff_dirs = []
        sloppy_dirs = []

        for rank, (ev, vec) in enumerate(zip(eigvals, eigvecs.T)):
            dom_idx = int(np.argmax(np.abs(vec)))
            info = {
                "rank": rank + 1,
                "eigenvalue": float(ev),
                "relative_stiffness": float(ev / max_ev),
                "dominant_param": self.fit_params[dom_idx],
                "vector": vec.tolist(),
                "loadings": {p: float(vec[m] ** 2) for m, p in enumerate(self.fit_params)},
            }
            if (ev / max_ev) >= 0.01:
                stiff_dirs.append(info)
            else:
                sloppy_dirs.append(info)

        all_1d_params = self.evaluator.get_fitable_1d_parameters()
        fixed_params = {k: float(best_params[k]) for k in all_1d_params if k not in self.fit_params}
        for mode_p in ("B_structure_factor_mode", "B_radius_effective_mode", "structure_factor_mode", "radius_effective_mode"):
            if mode_p in self.evaluator.param_info and mode_p in best_params:
                fixed_params[mode_p] = float(best_params[mode_p])

        return FitResult(
            success=bool(opt_res.success),
            model_name=self.evaluator.model_name,
            params=best_params,
            param_names=self.fit_params,
            chi2_min=chi2_min,
            chi2_sum=chi2_sum,
            residuals=residuals,
            jacobian=jacobian,
            hessian=hessian,
            covariance=cov,
            eigenvalues=eigvals,
            eigenvectors=eigvecs,
            std_errors=std_errors,
            correlation_matrix=corr_matrix,
            stiff_directions=stiff_dirs,
            sloppy_directions=sloppy_dirs,
            all_param_names=all_1d_params,
            fixed_params=fixed_params,
        )

    def get_data_informed_ranges(self) -> Dict[str, Tuple[float, float]]:
        """
        Estimate wide, physically grounded parameter search ranges from the Q and I data.
        """
        ranges = {}
        q = self.evaluator.data.x
        y = self.evaluator.data.y
        q_min, q_max = float(np.min(q)), float(np.max(q))
        y_min, y_max = float(np.min(y)), float(np.max(y))

        # Geometric dimension limits derived from SAS resolution limits
        r_low = max(np.pi / q_max, 2.0)
        r_high = min(2.5 * np.pi / q_min, 3000.0)

        for p in self.fit_params:
            if "radius" in p or "length" in p or "thickness" in p:
                low, high = r_low, r_high
            elif "scale" in p:
                low, high = 1e-4, 1e2
            elif "background" in p:
                low, high = 0.0, max(y_min * 1.5, 0.1)
            elif "sld" in p:
                low, high = -2.0, 15.0
            elif "volfraction" in p:
                low, high = 1e-4, 0.74
            elif "power" in p:
                low, high = 1.0, 5.0
            else:
                def_val = abs(self.evaluator.default_params.get(p, 1.0))
                if def_val <= 1e-4:
                    low, high = 0.0, 10.0
                else:
                    low, high = max(def_val * 0.1, 1e-4), max(def_val * 10.0, 1.0)

            if self.bounds and p in self.bounds:
                b_low, b_high = self.bounds[p]
                if b_low < b_high:
                    low = max(low, b_low)
                    high = min(high, b_high)
                    if low >= high:
                        low, high = b_low, b_high

            if low > high:
                low, high = high, low
            elif low == high:
                high = low + 1e-5

            ranges[p] = (float(low), float(high))
        return ranges

    def smart_bounded_exploration(
        self,
        n_samples: int = 1500,
        n_candidates: int = 5,
        min_separation: float = 0.12,
        target_chi2: float = 100.0,
        random_seed: int = 42,
        library: Optional[Any] = None,
    ) -> Tuple[List[Dict[str, Any]], np.ndarray, np.ndarray, Optional[Dict[str, float]]]:
        """
        Explore the landscape over a bounded range of parameters using Smart_SANS_parameters
        (Separable Nonlinear Least Squares + BVLS) to find candidates for local minima.

        For each candidate configuration of nonlinear parameters, linear parameters
        (scale, background) are solved in closed-form/BVLS to their exact optimal values.
        Identifies well-separated candidate local minima across the bounded parameter landscape.

        Returns:
            candidate_minima: List of candidate local minima dictionaries
            accepted_samples: Parameter configurations with chi2 <= target_chi2 (or best)
            accepted_chi2: Chi2 values for accepted configurations
            best_params: Parameter dictionary for the top candidate
        """
        from .smart_sans import explore_bounded_landscape

        all_1d = self.evaluator.get_fitable_1d_parameters()
        fixed = {k: float(self.evaluator.default_params[k]) for k in all_1d if k not in self.fit_params}

        # Determine exploration bounds: data-informed ranges merged with parameter bounds
        p_ranges = self.get_data_informed_ranges()
        explore_bounds = {k: v for k, v in p_ranges.items()}
        if self.bounds:
            for k, (b_low, b_high) in self.bounds.items():
                if k in explore_bounds:
                    low = max(explore_bounds[k][0], b_low)
                    high = min(explore_bounds[k][1], b_high)
                    if low >= high:
                        low, high = b_low, b_high
                    explore_bounds[k] = (low, high)
                else:
                    explore_bounds[k] = (b_low, b_high)

        candidates, all_samples_raw, all_chi2, meta = explore_bounded_landscape(
            kernel=self.evaluator.model,
            q=self.evaluator.data.x,
            intensity=self.evaluator.data.y,
            uncertainty=self.evaluator.data.dy,
            bounds=explore_bounds,
            fixed_params=fixed,
            default_params=self.evaluator.default_params,
            n_samples=n_samples,
            top_k_candidates=n_candidates,
            min_separation_ratio=min_separation,
            random_seed=random_seed,
            library=library,
        )

        # Map all_samples to self.fit_params columns
        meta_names = meta.get("param_names", [])
        if len(all_samples_raw) > 0 and len(meta_names) > 0:
            samples_projected = np.empty((len(all_samples_raw), len(self.fit_params)), dtype=np.float64)
            for j, p in enumerate(self.fit_params):
                if p in meta_names:
                    idx = meta_names.index(p)
                    samples_projected[:, j] = all_samples_raw[:, idx]
                else:
                    samples_projected[:, j] = self.evaluator.default_params.get(p, 0.0)
        else:
            samples_projected = np.empty((0, len(self.fit_params)), dtype=np.float64)

        best_p = candidates[0]["params"].copy() if candidates else None

        # Filter points by target_chi2
        mask = np.isfinite(all_chi2) & (all_chi2 <= target_chi2)
        if not np.any(mask) and len(all_chi2) > 0:
            top_idx = np.argsort(all_chi2)[: min(100, len(all_chi2))]
            mask = np.zeros(len(all_chi2), dtype=bool)
            mask[top_idx] = True

        return candidates, samples_projected[mask], all_chi2[mask], best_p

    def explore_and_fit(
        self,
        n_samples: int = 1500,
        n_candidates: int = 5,
        min_separation: float = 0.12,
        target_chi2: float = 100.0,
        delta_chi2: float = 1.0,
        n_manifold_samples: int = 2500,
        random_seed: int = 42,
        library: Optional[Any] = None,
    ) -> FitResult:
        """
        Full two-stage workflow:
        1. Explore the landscape over a bounded range with Smart_SANS_parameters to find candidates
           for local minima.
        2. Explore candidates in more depth with the existing framework (local least-squares refinement,
           Hessian, eigendecomposition, stiff/sloppy classification, manifold sampling, and ridge tracking).
        """
        # Stage 1: Smart SANS bounded exploration
        candidates, _, _, best_initial_p = self.smart_bounded_exploration(
            n_samples=n_samples,
            n_candidates=n_candidates,
            min_separation=min_separation,
            target_chi2=target_chi2,
            random_seed=random_seed,
            library=library,
        )

        # Stage 2: Explore candidates in more depth
        refined_minima = []
        best_fit_res = None
        best_chi2 = float("inf")

        for cand in candidates:
            cand_p = cand["params"]
            try:
                cand_fit = self.fit(initial_params=cand_p)
                # Check for convergence to an existing basin
                is_duplicate = False
                for prev in refined_minima:
                    dist_sq = 0.0
                    for p in self.fit_params:
                        low, high = self.bounds[p]
                        span = max(high - low, 1e-9)
                        d = (cand_fit.params[p] - prev["params"][p]) / span
                        dist_sq += d * d
                    norm_dist = np.sqrt(dist_sq / max(len(self.fit_params), 1))
                    if norm_dist < 0.03:
                        is_duplicate = True
                        prev["basin_count"] = prev.get("basin_count", 1) + 1
                        break

                cand_record = {
                    "candidate_id": cand["candidate_id"],
                    "rank": cand["rank"],
                    "initial_chi2": float(cand["chi2"]),
                    "chi2_refined": float(cand_fit.chi2_min),
                    "params": cand_fit.params,
                    "std_errors": cand_fit.std_errors,
                    "is_duplicate": is_duplicate,
                    "distance_to_best": float(cand.get("distance_to_best", 0.0)),
                }
                refined_minima.append(cand_record)

                if cand_fit.chi2_min < best_chi2:
                    best_chi2 = cand_fit.chi2_min
                    best_fit_res = cand_fit
            except Exception:
                continue

        if best_fit_res is None:
            best_fit_res = self.fit(initial_params=best_initial_p)

        # Mark global minimum and rank refined candidates
        refined_minima.sort(key=lambda c: c.get("chi2_refined", 1e9))
        for idx, c in enumerate(refined_minima):
            c["rank"] = idx + 1
            c["is_global"] = (idx == 0)

        best_fit_res.candidate_minima = refined_minima[:n_candidates]

        # Manifold sampling around the discovered global minimum and candidate basins
        self.sample_manifold(
            best_fit_res,
            target_chi2=10.0,
            max_chi2=100.0,
            delta_chi2=delta_chi2,
            n_samples=n_manifold_samples,
            random_seed=random_seed,
        )
        self.trace_ridge_valley(best_fit_res, delta_chi2=delta_chi2)

        return best_fit_res

    def global_basin_search(
        self,
        n_samples: int = 2000,
        target_chi2: float = 100.0,
        random_seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[Dict[str, float]]]:
        """
        Explore wide parameter space using analytical dimension scanning and quasi-random
        log-uniform sampling to discover basins where reduced χ² < 100 and ideally < 12.
        Refines with local least-squares from the best candidate to lock onto the correct parameter range.
        Delegates to smart_bounded_exploration (SNLS + BVLS) for optimal performance and consistency.
        """
        candidates, accepted_samples, accepted_chi2, best_initial = self.smart_bounded_exploration(
            n_samples=n_samples,
            n_candidates=5,
            target_chi2=target_chi2,
            random_seed=random_seed,
        )

        best_p_dict = None
        if best_initial is not None:
            try:
                opt = self.fit(initial_params=best_initial)
                best_p_dict = opt.params
            except Exception:
                best_p_dict = best_initial

        low_mask = accepted_chi2 <= target_chi2
        if np.any(low_mask):
            return accepted_samples[low_mask], accepted_chi2[low_mask], best_p_dict
        return accepted_samples, accepted_chi2, best_p_dict

    def sample_manifold(
        self,
        fit_result: FitResult,
        target_chi2: Optional[float] = None,
        max_chi2: float = 100.0,
        delta_chi2: float = 1.0,
        n_samples: int = 5000,
        random_seed: int = 42,
        n_jobs: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Sample the parameter space broadly to locate and map regions where reduced χ² < 100
        and ideally χ² < 12.

        Blends:
        1. Eigenmode Valley Line Walks (35%): walks along all eigenmodes out to χ² ≈ 100
        2. Multi-Scale Inflated Covariance Cloud (45%): scales covariance up to the basin threshold
        3. Global Physical Basin Exploration (20%): samples wide physical parameter ranges
        """
        rng = np.random.default_rng(random_seed)
        center = np.array([fit_result.params[k] for k in self.fit_params], dtype=np.float64)
        n_pars = len(self.fit_params)

        # Thresholds: optimal target (default chi2_min + 10.0) and broad basin (default chi2_min + 100.0)
        if target_chi2 is not None:
            opt_thresh = float(target_chi2)
        else:
            opt_thresh = fit_result.chi2_min + max(delta_chi2, 10.0)

        basin_thresh = max(opt_thresh, fit_result.chi2_min + float(max_chi2))

        all_candidate_batches = []

        # 1. Eigenmode Line & Valley Walks (35% of samples)
        n_walk = int(n_samples * 0.35)
        all_modes = fit_result.stiff_directions + fit_result.sloppy_directions
        n_per_mode = max(int(n_walk / max(len(all_modes), 1)), 15)

        p_scale = np.max(np.abs(center)) + 1.0
        for d in all_modes:
            vec = np.array(d["vector"], dtype=np.float64)
            ev_val = max(d["eigenvalue"], 1e-10)
            # Step calibration: delta_chi2 ≈ s^2 * lambda => s_max ≈ sqrt(basin_thresh / lambda)
            s_max = min(np.sqrt(basin_thresh / ev_val), p_scale * 5.0)

            # Generate both linear and geometrically spaced steps
            steps = np.concatenate([
                np.linspace(-s_max, s_max, n_per_mode // 2),
                np.geomspace(max(s_max * 0.01, 1e-4), max(s_max, 1e-3), n_per_mode // 4),
                -np.geomspace(max(s_max * 0.01, 1e-4), max(s_max, 1e-3), n_per_mode // 4),
            ])
            mode_samples = center[None, :] + steps[:, None] * vec[None, :]
            all_candidate_batches.append(mode_samples)

        # 2. Multi-Scale Inflated Covariance Cloud (45% of samples)
        n_gauss = int(n_samples * 0.45)
        cov_scale_factor = max(basin_thresh - fit_result.chi2_min, 10.0)
        cov_scaled = fit_result.covariance * (cov_scale_factor * 2.0)
        ev_c, evec_c = np.linalg.eigh(cov_scaled)
        ev_c = np.maximum(ev_c, 1e-10)
        cov_regularized = evec_c @ np.diag(ev_c) @ evec_c.T

        samples_gauss = rng.multivariate_normal(center, cov_regularized, size=n_gauss)
        all_candidate_batches.append(samples_gauss)

        # 3. Global Physical Basin Exploration (20% of samples)
        n_global = max(n_samples - n_walk - n_gauss, 100)
        p_ranges = self.get_data_informed_ranges()
        samples_global = np.empty((n_global, n_pars), dtype=np.float64)
        for j, k in enumerate(self.fit_params):
            low, high = p_ranges.get(k, self.bounds[k])
            if low > high:
                low, high = high, low
            elif low == high:
                high = low + 1e-5
            if "scale" in k:
                l_low = np.log10(max(low, 1e-8))
                l_high = np.log10(max(high, 1e-7))
                if l_low >= l_high:
                    samples_global[:, j] = float(low)
                else:
                    samples_global[:, j] = 10 ** rng.uniform(l_low, l_high, n_global)
            elif "radius" in k or "length" in k or "thickness" in k:
                l_low = np.log10(max(low, 1.0))
                l_high = np.log10(max(high, 2.0))
                if l_low >= l_high:
                    samples_global[:, j] = float(low)
                else:
                    samples_global[:, j] = 10 ** rng.uniform(l_low, l_high, n_global)
            else:
                samples_global[:, j] = rng.uniform(low, high, n_global)
        all_candidate_batches.append(samples_global)

        all_samples = np.vstack(all_candidate_batches)

        # Clip inside parameter bounds
        for j, k in enumerate(self.fit_params):
            low, high = self.bounds[k]
            all_samples[:, j] = np.clip(all_samples[:, j], low, high)

        # Evaluate χ² for all candidates
        chi2_all = self.evaluator.evaluate_batch(
            all_samples,
            param_names=self.fit_params,
            n_jobs=n_jobs,
        )

        # Auto-refinement: if any sample found lower chi2 than current minimum, update fit_result
        min_idx = int(np.argmin(chi2_all))
        if chi2_all[min_idx] < fit_result.chi2_min - 1e-4:
            better_p = {name: float(all_samples[min_idx, j]) for j, name in enumerate(self.fit_params)}
            refined = self.fit(initial_params=better_p)
            if refined.chi2_min < fit_result.chi2_min:
                fit_result.params = refined.params
                fit_result.chi2_min = refined.chi2_min
                fit_result.chi2_sum = refined.chi2_sum
                fit_result.residuals = refined.residuals
                fit_result.jacobian = refined.jacobian
                fit_result.hessian = refined.hessian
                fit_result.covariance = refined.covariance
                fit_result.eigenvalues = refined.eigenvalues
                fit_result.eigenvectors = refined.eigenvectors
                fit_result.std_errors = refined.std_errors
                fit_result.correlation_matrix = refined.correlation_matrix
                fit_result.stiff_directions = refined.stiff_directions
                fit_result.sloppy_directions = refined.sloppy_directions
                fit_result.all_param_names = refined.all_param_names
                fit_result.fixed_params = refined.fixed_params

        # Filter points satisfying the basin threshold (χ² <= basin_thresh, typically <= 100)
        mask = np.isfinite(chi2_all) & (chi2_all <= basin_thresh)

        if not np.any(mask):
            top_idx = np.argsort(chi2_all)[: min(100, len(chi2_all))]
            mask = np.zeros(len(chi2_all), dtype=bool)
            mask[top_idx] = True

        accepted_samples = all_samples[mask]
        accepted_chi2 = chi2_all[mask]

        # Sort by chi2 ascending (best fits first)
        sort_order = np.argsort(accepted_chi2)
        accepted_samples = accepted_samples[sort_order]
        accepted_chi2 = accepted_chi2[sort_order]

        dchi2 = np.maximum(accepted_chi2 - fit_result.chi2_min, 0.0)
        fit_result.manifold_samples = accepted_samples
        fit_result.manifold_chi2 = accepted_chi2
        fit_result.n_under_10 = int(np.sum(dchi2 <= 10.0))
        fit_result.n_under_12 = int(np.sum(dchi2 <= 12.0))
        fit_result.n_under_100 = int(np.sum(dchi2 <= 100.0))
        fit_result.target_threshold = opt_thresh
        fit_result.basin_threshold = basin_thresh

        return accepted_samples, accepted_chi2

    def sample_grid_2d(
        self,
        param_x: str,
        param_y: str,
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        grid_res: int = 40,
        fixed_params: Optional[Dict[str, float]] = None,
        n_jobs: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Evaluate a 2D slice of χ² on a grid for (param_x, param_y).
        Returns: (X, Y, Z_chi2)
        """
        x_vals = np.linspace(x_range[0], x_range[1], grid_res)
        y_vals = np.linspace(y_range[0], y_range[1], grid_res)
        xx, yy = np.meshgrid(x_vals, y_vals)

        p_dict = self.evaluator.default_params.copy()
        if fixed_params:
            p_dict.update(fixed_params)

        grid_matrix = np.column_stack([xx.flatten(), yy.flatten()])

        names = [param_x, param_y]
        chi2_flat = self.evaluator.evaluate_batch(
            grid_matrix,
            param_names=names,
            n_jobs=n_jobs,
        )

        zz = chi2_flat.reshape(grid_res, grid_res)
        return xx, yy, zz

    def trace_ridge_valley(
        self,
        fit_result: FitResult,
        delta_chi2: float = 1.0,
    ) -> Dict[str, Any]:
        """
        Quantify both the near-optimal manifold (Δχ² <= 10) and broad acceptable basin (Δχ² <= 100).
        """
        if fit_result.manifold_samples is None or len(fit_result.manifold_samples) == 0:
            self.sample_manifold(fit_result, delta_chi2=delta_chi2)

        samples = fit_result.manifold_samples
        chi2s = fit_result.manifold_chi2
        n_pts = len(samples)

        dchi2 = chi2s - fit_result.chi2_min
        mask_10 = dchi2 <= 10.0
        mask_12 = dchi2 <= 12.0
        mask_100 = dchi2 <= 100.0

        samples_10 = samples[mask_10] if np.any(mask_10) else samples[: min(50, n_pts)]
        samples_100 = samples[mask_100] if np.any(mask_100) else samples

        param_ranges = {}
        opt_statements = []
        basin_statements = []

        for i, name in enumerate(self.fit_params):
            vals_10 = samples_10[:, i]
            vals_100 = samples_100[:, i]

            p_best = fit_result.params[name]
            p_min_10, p_max_10 = float(np.min(vals_10)), float(np.max(vals_10))
            p_min_100, p_max_100 = float(np.min(vals_100)), float(np.max(vals_100))

            param_ranges[name] = {
                "best": p_best,
                "min_10": p_min_10,
                "max_10": p_max_10,
                "min_12": p_min_10,
                "max_12": p_max_10,
                "min_100": p_min_100,
                "max_100": p_max_100,
                "min": p_min_10,
                "max": p_max_10,
            }

            span_10 = p_max_10 - p_min_10
            rel_10 = span_10 / (abs(p_best) + 1e-12)
            if rel_10 > 0.05:
                opt_statements.append(f"{name} [{p_min_10:.2f} - {p_max_10:.2f}]")

            span_100 = p_max_100 - p_min_100
            rel_100 = span_100 / (abs(p_best) + 1e-12)
            if rel_100 > 0.10:
                basin_statements.append(f"{name} [{p_min_100:.2f} - {p_max_100:.2f}]")

        n_u10 = int(np.sum(mask_10))
        n_u12 = int(np.sum(mask_12))
        n_u100 = int(np.sum(mask_100))

        summary = (
            f"Identified {n_u10} solutions with Δχ² ≤ 10.0 (optimal valley: {', '.join(opt_statements) or 'compact'}) "
            f"and {n_u100} solutions within broad basin Δχ² ≤ 100.0 (extending across {', '.join(basin_statements) or 'tight'}). "
            f"Global minimum χ² = {fit_result.chi2_min:.3f}."
        )

        fit_result.summary_text = summary
        return {
            "summary": summary,
            "n_under_10": n_u10,
            "n_under_12": n_u12,
            "n_under_100": n_u100,
            "param_ranges": param_ranges,
            "n_manifold_points": n_pts,
        }
