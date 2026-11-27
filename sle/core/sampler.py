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
            base_p.update(initial_params)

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
        chi2_min = chi2_sum / n_data

        # Jacobian and Hessian calculation
        if hasattr(opt_res, "jac") and opt_res.jac is not None and opt_res.jac.shape == (n_data, n_free):
            jacobian = np.asarray(opt_res.jac, dtype=np.float64)
        else:
            jacobian = self.compute_jacobian(best_params)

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
        )

    def sample_manifold(
        self,
        fit_result: FitResult,
        delta_chi2: float = 1.0,
        n_samples: int = 5000,
        random_seed: int = 42,
        n_jobs: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Sample the best-fit manifold defined by {θ | χ²(θ) <= χ²_min + Δχ²}.
        Combines Hessian-guided Gaussian sampling with Latin Hypercube jitter along sloppy axes.
        """
        rng = np.random.default_rng(random_seed)
        center = np.array([fit_result.params[k] for k in self.fit_params], dtype=np.float64)
        n_pars = len(self.fit_params)

        # Build sampling covariance adapted to Δχ²
        # In linear theory, Δχ² = δθ^T H δθ, so covariance scale ~ Δχ² * C
        cov_scaled = fit_result.covariance * (delta_chi2 * 2.0)
        # Ensure positive-definite by regularizing eigenvalues
        ev, evec = np.linalg.eigh(cov_scaled)
        ev = np.maximum(ev, 1e-12)
        cov_regularized = evec @ np.diag(ev) @ evec.T

        # 1. Hessian Gaussian samples
        n_gauss = int(n_samples * 0.6)
        samples_gauss = rng.multivariate_normal(center, cov_regularized, size=n_gauss)

        # 2. Sloppy direction line and box jitter
        n_sloppy = n_samples - n_gauss
        samples_sloppy = np.empty((n_sloppy, n_pars), dtype=np.float64)
        for i in range(n_sloppy):
            p_sample = center.copy()
            # Jitter predominantly along sloppy modes
            for sloppy in fit_result.sloppy_directions:
                vec = np.array(sloppy["vector"])
                ev = max(sloppy["eigenvalue"], 1e-12)
                # scale step inversely with sqrt(lambda) up to reasonable bounds
                step_scale = min(np.sqrt(delta_chi2 / ev), 5.0)
                p_sample += rng.uniform(-step_scale, step_scale) * vec
            # Add minor random noise
            p_sample += rng.normal(0.0, 0.02 * np.abs(center) + 1e-5)
            samples_sloppy[i] = p_sample

        all_samples = np.vstack([samples_gauss, samples_sloppy])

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

        # Check if sampling found a lower chi2 than initial local minimum
        min_idx = int(np.argmin(chi2_all))
        if chi2_all[min_idx] < fit_result.chi2_min - 1e-5:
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

        # Filter points satisfying the manifold condition
        threshold = fit_result.chi2_min + delta_chi2
        mask = np.isfinite(chi2_all) & (chi2_all <= threshold)

        if not np.any(mask):
            # If threshold was too tight, return the top 50 lowest points
            top_idx = np.argsort(chi2_all)[: min(50, len(chi2_all))]
            mask = np.zeros(len(chi2_all), dtype=bool)
            mask[top_idx] = True

        accepted_samples = all_samples[mask]
        accepted_chi2 = chi2_all[mask]

        fit_result.manifold_samples = accepted_samples
        fit_result.manifold_chi2 = accepted_chi2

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

        # Set other parameters as defaults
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
        delta_chi2: float = 0.2,
    ) -> Dict[str, Any]:
        """
        Quantify the best-fit manifold ranges and summarize the valley width.
        Produces qualitative and quantitative statements like:
        "Fit lies within a broad valley extending across radius 45-60 Å and scale 0.07-0.14
        while preserving χ² < 1.2"
        """
        if fit_result.manifold_samples is None or len(fit_result.manifold_samples) == 0:
            self.sample_manifold(fit_result, delta_chi2=delta_chi2)

        samples = fit_result.manifold_samples
        chi2s = fit_result.manifold_chi2

        param_ranges = {}
        statements = []

        threshold = fit_result.chi2_min + delta_chi2
        for i, name in enumerate(self.fit_params):
            vals = samples[:, i]
            p_min, p_max = float(np.min(vals)), float(np.max(vals))
            p_best = fit_result.params[name]
            span = p_max - p_min
            rel_span = span / (abs(p_best) + 1e-12)
            param_ranges[name] = {
                "min": p_min,
                "max": p_max,
                "best": p_best,
                "span": span,
                "rel_span": rel_span,
            }
            if rel_span > 0.15:
                statements.append(f"{name} [{p_min:.2f} - {p_max:.2f}] (span: {rel_span*100:.1f}%)")

        if statements:
            summary = (
                f"Fit lies within a broad valley of equivalent solutions extending across "
                f"{', '.join(statements)} while preserving χ² <= {threshold:.2f} "
                f"(minimum χ² = {fit_result.chi2_min:.2f})."
            )
        else:
            summary = (
                f"Fit solution is tightly bounded: all parameters constrained within <15% variation "
                f"at χ² <= {threshold:.2f} (minimum χ² = {fit_result.chi2_min:.2f})."
            )

        fit_result.summary_text = summary
        return {
            "summary": summary,
            "threshold": threshold,
            "param_ranges": param_ranges,
            "n_manifold_points": len(samples),
        }
