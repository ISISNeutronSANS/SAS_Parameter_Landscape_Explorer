# Rehabilitation Roadmap: SAS Landscape Explorer (SLE)

This roadmap defines the prioritized, independently implementable tasks required to rehabilitate the SAS Landscape Explorer (SLE) codebase into a scientifically validated, reproducible, and robust software product.

In accordance with `REHABILITATION.md`, all implementation work is paused until explicit user authorization is received.

---

## Task Overview & Dependency Graph

```
┌────────────────────────────────────────────────────────┐
│ TASK 1: Fix Finite-Difference Step Size in sampler.py  │ [COMPLETED & VERIFIED]
└───────────────────────────┬────────────────────────────┘
                            │
┌───────────────────────────▼────────────────────────────┐
│ TASK 2: Fix Range Filtering Precision in sampler.py    │ [COMPLETED & VERIFIED]
└───────────────────────────┬────────────────────────────┘
                            │
┌───────────────────────────▼────────────────────────────┐
│ TASK 3: Declare Missing sasmodels/sasdata              │ [COMPLETED & VERIFIED]
└───────────────────────────┬────────────────────────────┘
                            │
┌───────────────────────────▼────────────────────────────┐
│ TASK 4: Harmonize Chi-Squared Normalization Across Core│ [COMPLETED & VERIFIED]
└───────────────────────────┬────────────────────────────┘
                            │
┌───────────────────────────▼────────────────────────────┐
│ TASK 5: Robust Handling of Zero/Negative Curvature     │ [COMPLETED & VERIFIED]
└───────────────────────────┬────────────────────────────┘
                            │
┌───────────────────────────▼────────────────────────────┐
│ TASK 6: Ingestion Hardening, Units & Provenance        │ (Next)
└───────────────────────────┬────────────────────────────┘
                            │
┌───────────────────────────▼────────────────────────────┐
│ TASK 7: Repository Hygiene & Line Ending Normalization │ (Optional)
└────────────────────────────────────────────────────────┘
```

---

## Task 1: Fix Finite-Difference Step Size & Hessian Computation in `sampler.py`

- **Objective**: Ensure that `scipy.optimize.least_squares` computes non-zero Jacobians for `sasmodels` compiled kernels, and ensure fallback to central-difference `compute_jacobian` when `opt_res.jac` is degenerate.
- **Affected Components**: `sle/core/sampler.py` (`LandscapeSampler.fit`, lines 215-255).
- **Dependencies & Prerequisites**: None (independent task).
- **Acceptance Criteria**:
  1. `opt_res = least_squares(..., diff_step=1e-4, ...)` is configured with a step size scaled to physical model parameters.
  2. If `opt_res.jac` has norm $< 10^{-10}$ or all rows identical, `fit()` calls `self.compute_jacobian(best_params, rel_step=1e-4)`.
  3. `res.hessian`, `res.covariance`, and `res.eigenvalues` contain non-zero, physically meaningful values.
  4. `np.diag(res.correlation_matrix)` equals `1.0`.
  5. `tests/test_sampler.py::test_landscape_sampler_fit` passes.
  6. `tests/test_smart_sans_integration.py::test_explore_and_fit_two_stage_workflow` passes.
- **Verification Strategy**:
  - Run `python -m pytest tests/test_sampler.py tests/test_smart_sans_integration.py -v`.
  - Validate that `res.eigenvalues[0] > 0` and `len(res.stiff_directions) > 0`.
- **Complexity**: Low (surgical 15-line update).
- **Risk Reduction**: Eliminates 2 out of 3 existing test failures and restores scientific identifiability analysis.

---

## Task 2: Fix Solution Range Filtering for Floating-Point Precision in `sampler.py`

- **Objective**: Prevent arbitrary exclusion of valid optimal points with $\Delta\chi^2 \in [-10^{-5}, 0)$ in `get_solutions_in_range`.
- **Affected Components**: `sle/core/sampler.py` (`FitResult.get_solutions_in_range`, lines 48-55).
- **Dependencies & Prerequisites**: Task 1.
- **Acceptance Criteria**:
  1. When `relative=True`, `metric_vals = np.maximum(self.manifold_chi2 - self.chi2_min, 0.0)` or evaluates with floating-point tolerance `min_chi2 - 1e-6`.
  2. `len(res.get_solutions_in_range(0.0, 10.0)[0]) == res.n_under_10`.
  3. `tests/test_smart_sans_integration.py::test_user_choice_display_range_filtering` passes.
- **Verification Strategy**:
  - Run `python -m pytest tests/test_smart_sans_integration.py::test_user_choice_display_range_filtering -v`.
- **Complexity**: Very Low (surgical 4-line update).
- **Risk Reduction**: Resolves the remaining test failure, achieving a 100% passing test baseline (56/56 tests passing).

---

## Task 3: Declare Missing `sasmodels` in `pyproject.toml` & Clean Packaging

- **Objective**: Ensure the package can be installed and resolved in clean environments without runtime import errors.
- **Affected Components**: `pyproject.toml`.
- **Dependencies & Prerequisites**: None.
- **Acceptance Criteria**:
  1. Add `"sasmodels"` to `dependencies` list in `pyproject.toml`.
  2. Declare `"sasdata"` under `dependencies` or `optional-dependencies`.
  3. Remove unused `"Smart_SANS_parameter*"` from `tool.setuptools.packages.find.include`.
  4. Ensure package installs cleanly via `pip install -e .`.
- **Verification Strategy**:
  - Test package installation and dependency resolution.
- **Complexity**: Low.
- **Risk Reduction**: Eliminates fatal installation bugs on fresh machines.

---

## Task 4: Harmonize $\chi^2$ Normalization & Degrees of Freedom Handling

- **Objective**: Reconcile discrepancies between $\chi^2 / N$ (points) and $\chi^2 / (N - P)$ (degrees of freedom) across `evaluator.py`, `sampler.py`, and `smart_sans.py`.
- **Affected Components**: `sle/core/evaluator.py`, `sle/core/sampler.py`, `sle/core/smart_sans.py`.
- **Dependencies & Prerequisites**: Tasks 1 and 2.
- **Acceptance Criteria**:
  1. Standardize the public default definition of reduced $\chi^2$ across all modules: $\chi_{\nu}^2 = \chi_{\text{sum}}^2 / \max(N - P, 1)$.
  2. Preserve backwards compatibility by supporting `normalized="dof"` vs `normalized="points"` in `ModelEvaluator.chi2`.
  3. Align `FitResult.chi2_min` with the standardized reduced $\chi^2$ convention.
  4. Document the exact formula and units in `SCIENTIFIC_MODELS.md` and user-facing tooltips.
- **Verification Strategy**:
  - Unit tests verifying that $\chi^2$ matches between `ModelEvaluator.chi2()`, `LandscapeSampler.fit().chi2_min`, and `smart_sans.solve_bvls()`.
- **Complexity**: Medium.
- **Risk Reduction**: Eliminates statistical inconsistency across scientific modules.

---

## Task 5: Robust Handling of Zero/Negative Curvature in Eigenmode Visualizations & PDF Reports

- **Affected Components**: `sle/visualization/plots.py` (`plot_sloppy_directions`, line 302), `sle/io/export.py` (`_generate_report_figures`, line 195).
- **Dependencies & Prerequisites**: Task 1.
- **Acceptance Criteria**:
  1. Replace unconditional `ax.set_yscale("log")` with positive clipping (`np.maximum(ev, 1e-12)`) or symlog scaling.
  2. Eliminate all `UserWarning: Data has no positive values, and therefore cannot be log-scaled.` during test runs and PDF exports.
  3. Ensure visual indication when eigenvalues are non-positive (indicating a saddle point or unconstrained parameter).
- **Verification Strategy**:
  - Run `pytest tests/test_export.py tests/test_full_suite.py` and verify zero warnings.
- **Complexity**: Low.
- **Risk Reduction**: Improves report aesthetics and eliminates runtime warnings.

---

## Task 6: Data Ingestion Hardening, Units & Provenance

- **Affected Components**: `sle/core/evaluator.py` (`prepare_sas_data`), `sle/io/export.py` (`export_to_hdf5`).
- **Dependencies & Prerequisites**: Task 3.
- **Acceptance Criteria**:
  1. Ensure explicit tracking of $Q$ units (detecting $\text{\AA}^{-1}$ vs $\text{nm}^{-1}$) and intensity units.
  2. Add metadata recording data provenance, original file path, hash, and user notes in HDF5 and PDF exports.
  3. Support multi-process chunk evaluation across all supported platforms.
- **Verification Strategy**:
  - Characterisation tests with experimental data files (`sphere_80.txt`, `cyl_400_20.txt`).
- **Complexity**: Medium.
- **Risk Reduction**: Enhances experimental reproducibility and data integrity.

---

## Task 7: Repository Hygiene & Line Ending Normalization

- **Affected Components**: Root `.gitattributes`, repository files.
- **Dependencies & Prerequisites**: None.
- **Acceptance Criteria**:
  1. Create `.gitattributes` specifying `* text=auto eol=lf`.
  2. Normalize working tree line endings so `git status` reports only deliberately changed files.
- **Verification Strategy**:
  - `git status` returns clean working tree.
- **Complexity**: Low.
- **Risk Reduction**: Prevents phantom diffs and simplifies reviews.
