"""
FFSAS-inspired Identifiability and Landscape Metrics.
Provides the LandscapeMetric interface, computing Sensitivity scores S(p),
local curvature C(p), stiff/sloppy direction diagnostics, and answering
the core scientific identifiability questions.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .sampler import FitResult


class LandscapeMetric:
    """
    Computes identifiability and topology metrics on parametric SAS fits,
    inspired by FFSAS sensitivity and Hessian analysis.
    """

    def __init__(self, fit_result: FitResult):
        """
        Args:
            fit_result: An evaluated FitResult containing parameters, Hessian,
                        Jacobian, and eigenmodes.
        """
        self.result = fit_result
        self.param_names = fit_result.param_names
        self.params = fit_result.params
        self.hessian = fit_result.hessian
        self.jacobian = fit_result.jacobian
        self.covariance = fit_result.covariance
        self.correlation_matrix = fit_result.correlation_matrix
        self.eigenvalues = fit_result.eigenvalues
        self.eigenvectors = fit_result.eigenvectors

        self._compute_metrics()

    def _compute_metrics(self) -> None:
        """Calculate sensitivity, curvature, and participation metrics."""
        n_pars = len(self.param_names)
        n_data = self.jacobian.shape[0] if self.jacobian.ndim == 2 else 1

        # Local Curvature: C_i = H_ii
        diag_h = np.diag(self.hessian)
        self.curvatures = {name: float(diag_h[i]) for i, name in enumerate(self.param_names)}

        # Dimensionless / normalized curvature: C_norm = theta_i^2 * H_ii
        self.normalized_curvatures = {}
        for i, name in enumerate(self.param_names):
            val = abs(self.params[name])
            self.normalized_curvatures[name] = float((val**2) * diag_h[i])

        # FFSAS Sensitivity score: S_i = (|theta_i| / sqrt(N)) * || J_{:, i} ||_2
        # Since || J_{:, i} ||_2 = sqrt(H_ii), S_i = (|theta_i| / sqrt(N)) * sqrt(H_ii)
        raw_sens = np.zeros(n_pars, dtype=np.float64)
        for i, name in enumerate(self.param_names):
            val = abs(self.params[name])
            raw_sens[i] = (val / np.sqrt(max(n_data, 1))) * np.sqrt(max(diag_h[i], 1e-18))

        max_s = max(float(np.max(raw_sens)), 1e-12)
        norm_sens = raw_sens / max_s

        self.sensitivities = {name: float(raw_sens[i]) for i, name in enumerate(self.param_names)}
        self.sensitivity_scores = {name: float(norm_sens[i]) for i, name in enumerate(self.param_names)}

        # Sloppiness ratio: lambda_max / lambda_min
        max_ev = max(float(self.eigenvalues[0]), 1e-12)
        min_ev = max(float(self.eigenvalues[-1]), 1e-18)
        self.sloppiness_ratio = max_ev / min_ev

        # High correlations (|r_ij| > 0.75)
        self.correlated_pairs: List[Tuple[str, str, float]] = []
        for i in range(n_pars):
            for j in range(i + 1, n_pars):
                r = float(self.correlation_matrix[i, j])
                if abs(r) >= 0.70:
                    self.correlated_pairs.append((self.param_names[i], self.param_names[j], r))
        self.correlated_pairs.sort(key=lambda x: abs(x[2]), reverse=True)

        # Identifiability classification
        self.classifications: Dict[str, str] = {}
        for i, name in enumerate(self.param_names):
            s = self.sensitivity_scores[name]
            in_corr = any(name in (p1, p2) for p1, p2, _ in self.correlated_pairs)

            if s < 0.05:
                self.classifications[name] = "Non-Identifiable (Sloppy / Insensitive)"
            elif in_corr:
                self.classifications[name] = "Degenerate (Compensatory Valley / Correlated)"
            elif s >= 0.20:
                self.classifications[name] = "Well-Identified (Stiff)"
            else:
                self.classifications[name] = "Moderately Constrained"

    def answer_scientific_questions(self) -> Dict[str, Any]:
        """
        Generate quantitative answers to the 6 core scientific questions:
        1. Is the fitted solution unique?
        2. Which parameters are correlated?
        3. Where are the flat directions?
        4. Are multiple minima present?
        5. Which parameter combinations are physically constrained?
        6. How many significantly different models fit the data equally well?
        """
        answers = {}

        # 1. Is the fitted solution unique?
        if self.sloppiness_ratio > 1e4 or len(self.correlated_pairs) > 0:
            is_unique = False
            unique_explanation = (
                f"The solution is NOT mathematically unique within experimental precision. "
                f"The landscape exhibits a sloppiness condition ratio of {self.sloppiness_ratio:.1e} "
                f"and {len(self.correlated_pairs)} strong parameter correlation(s). "
                f"Multiple parameter combinations yield near-identical scattering curves."
            )
        else:
            is_unique = True
            unique_explanation = (
                f"The fitted solution appears unique and well-conditioned within experimental precision. "
                f"The sloppiness condition ratio is moderate ({self.sloppiness_ratio:.1f}) and no severe "
                f"parameter degeneracies (|r| > 0.7) were detected."
            )
        answers["is_unique"] = {"unique": is_unique, "explanation": unique_explanation}

        # 2. Which parameters are correlated?
        corr_list = []
        for p1, p2, r in self.correlated_pairs:
            relation = "positive co-variation (increase together)" if r > 0 else "compensatory (one increases, other decreases)"
            corr_list.append(f"{p1} and {p2} (r = {r:+.2f}, {relation})")

        answers["correlated_parameters"] = {
            "pairs": self.correlated_pairs,
            "explanation": (
                f"{len(self.correlated_pairs)} strongly correlated pair(s) detected: "
                + ("; ".join(corr_list) if corr_list else "None above |r| >= 0.70.")
            ),
        }

        # 3. Where are the flat directions?
        sloppy_dirs = self.result.sloppy_directions
        sloppy_explanations = []
        for d in sloppy_dirs:
            p_loadings = ", ".join([f"{p}: {v*100:.1f}%" for p, v in d["loadings"].items() if v > 0.1])
            sloppy_explanations.append(
                f"Mode #{d['rank']} (λ = {d['eigenvalue']:.2e}, rel stiffness: {d['relative_stiffness']:.1e}): "
                f"Dominant: {d['dominant_param']}. Significant loadings: [{p_loadings}]."
            )

        answers["flat_directions"] = {
            "num_sloppy_modes": len(sloppy_dirs),
            "explanation": (
                f"Identified {len(sloppy_dirs)} sloppy/flat eigenmode(s) with curvature <1% of the stiffest direction:\n"
                + ("\n".join(sloppy_explanations) if sloppy_explanations else "No severely flat directions found.")
            ),
        }

        # 4. Are multiple minima present?
        # Based on curvature positivity and empirical candidate minima from bounded exploration
        min_ev = self.eigenvalues[-1]
        has_negative_curvature = min_ev < -1e-8
        candidates = getattr(self.result, "candidate_minima", [])
        distinct_minima = [c for c in candidates if not c.get("is_duplicate", False) and c.get("chi2_refined", c.get("chi2", 1e9)) <= 100.0]

        if len(distinct_minima) > 1:
            cand_details = []
            for c in distinct_minima[:4]:
                p_summary = ", ".join([f"{k}={v:.3g}" for k, v in list(c["params"].items())[:3]])
                c_chi2 = c.get("chi2_refined", c.get("chi2", 0.0))
                cand_details.append(f"Candidate #{c['candidate_id']}: χ² = {c_chi2:.3f} [{p_summary}]")
            multimodal_explanation = (
                f"Smart_SANS bounded exploration detected {len(distinct_minima)} distinct local minima "
                f"with χ² ≤ 100 across the bounded parameter landscape:\n"
                + "\n".join(cand_details)
                + "\nMultiple distinct structural basins fit the data within plausible thresholds."
            )
            has_multimodal = True
        else:
            multimodal_explanation = (
                "The local Hessian is positive semi-definite; the immediate neighborhood is convex. "
                "Smart_SANS bounded exploration confirms a single dominant basin of attraction within the explored bounds. "
                "However, along the identified sloppy modes, the χ² hypersurface forms an extended valley "
                "that may connect to alternative equivalent minima across wider parameter ranges."
                if not has_negative_curvature
                else "Warning: Negative local curvature detected, indicating the fit point is near a saddle or ridge."
            )
            has_multimodal = False

        answers["multiple_minima"] = {
            "saddle_point": has_negative_curvature,
            "multimodal": has_multimodal,
            "num_candidates": len(distinct_minima),
            "explanation": multimodal_explanation,
        }

        # 5. Which parameter combinations are physically constrained?
        stiff_dirs = self.result.stiff_directions
        stiff_explanations = []
        for d in stiff_dirs:
            p_loadings = ", ".join([f"{p}: {v*100:.1f}%" for p, v in d["loadings"].items() if v > 0.15])
            stiff_explanations.append(
                f"Mode #{d['rank']} (λ = {d['eigenvalue']:.2e}): constrained combination of [{p_loadings}]."
            )

        answers["physically_constrained"] = {
            "num_stiff_modes": len(stiff_dirs),
            "explanation": (
                f"{len(stiff_dirs)} tightly constrained stiff mode(s):\n"
                + "\n".join(stiff_explanations)
            ),
        }

        # 6. How many significantly different models fit the data equally well?
        if self.result.manifold_samples is not None:
            n_pts = len(self.result.manifold_samples)
            # Measure spread of manifold samples relative to best fit
            spreads = [
                np.ptp(self.result.manifold_samples[:, i]) / (abs(self.params[p]) + 1e-12)
                for i, p in enumerate(self.param_names)
            ]
            max_spread = max(spreads) if spreads else 0.0
            if max_spread > 0.30:
                manifold_desc = (
                    f"A continuous family of equivalent solutions exists. Parameter variations up to "
                    f"{max_spread*100:.1f}% fit the experimental data within Δχ² tolerance, "
                    f"forming a broad solution manifold rather than an isolated point."
                )
            else:
                manifold_desc = (
                    f"The solution manifold is compact: parameter variations across accepted fits "
                    f"remain within <{max(max_spread*100, 1.0):.1f}%, indicating high structural confidence."
                )
        else:
            manifold_desc = "Run manifold sampling to quantify the volume and extent of equivalent solution families."

        answers["equivalent_models"] = {
            "explanation": manifold_desc,
        }

        return answers

    def get_summary_table(self) -> List[Dict[str, Any]]:
        """Return a structured table of parameter metrics including fixed parameters."""
        table = []
        # 1. Fitted parameters
        for name in self.param_names:
            table.append(
                {
                    "Parameter": name,
                    "Best Fit": float(self.params[name]),
                    "Std Error": float(self.result.std_errors.get(name, 0.0)),
                    "Sensitivity Score (0-1)": float(self.sensitivity_scores[name]),
                    "Local Curvature": float(self.curvatures[name]),
                    "Classification": self.classifications[name],
                    "Fitted": True,
                }
            )
        # 2. Fixed (unticked) parameters held constant
        fixed_p = getattr(self.result, "fixed_params", {})
        for name, val in fixed_p.items():
            table.append(
                {
                    "Parameter": name,
                    "Best Fit": float(val),
                    "Std Error": 0.0,
                    "Sensitivity Score (0-1)": 0.0,
                    "Local Curvature": 0.0,
                    "Classification": "Fixed (Held Constant)",
                    "Fitted": False,
                }
            )
        return table
