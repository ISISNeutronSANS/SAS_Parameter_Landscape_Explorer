# Feature Inventory: SAS Landscape Explorer (SLE)

This document provides a systematic inventory of all functionality implemented within the SAS Landscape Explorer (SLE) repository. Each feature is classified according to the audit criteria established in `REHABILITATION.md`:
- **IMPLEMENTED**: Implementation evidence exists and core functionality is verified.
- **PARTIAL**: Functionality is implemented but incomplete or missing edge-case handling.
- **UNVERIFIED**: Implementation exists but automated or scientific verification is incomplete.
- **DEFECTIVE**: A specific defect is supported by reproducible empirical evidence.
- **UNCLEAR**: Intended behaviour or specification cannot be definitively established.

---

## 1. Feature Classification Matrix

| Feature ID | Module / Component | Feature Description | Status Classification | Primary Verification Evidence |
| :--- | :--- | :--- | :--- | :--- |
| **FEAT-01** | `sle.core.evaluator` | SAS Data Loading (ASCII 2-4 col, Dict, Tuple, SasmodelsData1D) | **IMPLEMENTED** | `tests/test_evaluator.py::test_prepare_sas_data_from_dict_and_tuple`, `tests/test_full_suite.py::test_evaluator_two_column_data` |
| **FEAT-02** | `sle.core.evaluator` | Non-1D / 2D Detector Data Detection and Rejection | **IMPLEMENTED** | `tests/test_evaluator.py::test_2d_detector_data_rejection` |
| **FEAT-03** | `sle.core.evaluator` | Synthetic SAS Data Generation with Noise | **IMPLEMENTED** | `tests/test_evaluator.py::test_model_evaluator_supported_models` |
| **FEAT-04** | `sle.core.evaluator` | Model Kernel Parameter Introspection (1D filter) | **IMPLEMENTED** | `tests/test_evaluator.py::test_all_available_1d_parameters_fitable` |
| **FEAT-05** | `sle.core.evaluator` | Batch Vectorized $\chi^2$ Evaluation (Single-thread & Multiprocess) | **PARTIAL** | `tests/test_evaluator.py::test_evaluate_batch_performance` (Single-thread verified; multiprocessing path untested on multi-core) |
| **FEAT-06** | `sle.core.smart_sans`| Parameter Partitioning (Linear Scale/Bkg vs Nonlinear) | **IMPLEMENTED** | `tests/test_full_suite.py::test_inspect_model_parameters_cylinder` |
| **FEAT-07** | `sle.core.smart_sans`| BVLS Non-negative Linear Solver | **IMPLEMENTED** | `tests/test_full_suite.py::test_solve_bvls_nonnegativity_constraint` |
| **FEAT-08** | `sle.core.smart_sans`| Basis Matrix Construction for Composite Models | **IMPLEMENTED** | `tests/test_full_suite.py::test_construct_basis_matrix_composite_model` |
| **FEAT-09** | `sle.core.smart_sans`| Morphological Fingerprint Extraction ($R_g$, Porod, Moments) | **IMPLEMENTED** | `tests/test_full_suite.py::test_extract_fingerprint_structure` |
| **FEAT-10** | `sle.core.smart_sans`| Bounded Landscape Exploration & Minima Discovery | **IMPLEMENTED** | `tests/test_smart_sans_integration.py::test_smart_bounded_exploration_finds_candidates` |
| **FEAT-11** | `sle.core.sampler`   | Bounded Least-Squares Optimization (`scipy least_squares`) | **IMPLEMENTED** | `tests/test_sampler.py::test_landscape_sampler_fit`, `tests/test_rehabilitation.py::test_rehabilitation_least_squares_non_zero_hessian` |
| **FEAT-12** | `sle.core.sampler`   | Central-Difference Jacobian Calculation (`compute_jacobian`) | **IMPLEMENTED** | `LandscapeSampler.compute_jacobian` verified via direct call |
| **FEAT-13** | `sle.core.sampler`   | Gauss-Newton Hessian & Covariance Matrix Estimation | **IMPLEMENTED** | `tests/test_sampler.py::test_landscape_sampler_fit`, `tests/test_rehabilitation.py::test_rehabilitation_least_squares_non_zero_hessian` |
| **FEAT-14** | `sle.core.sampler`   | Eigendecomposition & Stiff/Sloppy Mode Classification | **IMPLEMENTED** | `tests/test_smart_sans_integration.py::test_explore_and_fit_two_stage_workflow` |
| **FEAT-15** | `sle.core.sampler`   | Two-Stage Workflow (`explore_and_fit`) | **IMPLEMENTED** | `tests/test_smart_sans_integration.py::test_explore_and_fit_two_stage_workflow` |
| **FEAT-16** | `sle.core.sampler`   | Manifold Sampling (Eigenmode Walks, Covariance Cloud, Global) | **IMPLEMENTED** | `tests/test_sampler.py::test_manifold_sampling_and_ridge_valley` |
| **FEAT-17** | `sle.core.sampler`   | Ridge/Valley Parametric Interval Tracking | **IMPLEMENTED** | `tests/test_sampler.py::test_manifold_sampling_and_ridge_valley` |
| **FEAT-18** | `sle.core.sampler`   | User Range Filtering (`get_solutions_in_range`) | **IMPLEMENTED** | `tests/test_smart_sans_integration.py::test_user_choice_display_range_filtering`, `tests/test_rehabilitation.py::test_rehabilitation_range_filtering_floating_point_tolerance` |
| **FEAT-19** | `sle.core.sampler`   | 2D Parameter Grid Slice Evaluation (`sample_grid_2d`) | **IMPLEMENTED** | `tests/test_sampler.py::test_sample_grid_2d` |
| **FEAT-20** | `sle.core.sampler`   | Fixed Parameter Holding (Exclusion from fit vector) | **IMPLEMENTED** | `tests/test_full_suite.py::test_sampler_with_fixed_parameters` |
| **FEAT-21** | `sle.core.metrics`   | Curvature & Dimensionless Curvature Calculation | **IMPLEMENTED** | `tests/test_metrics.py::test_landscape_metric_computation` |
| **FEAT-22** | `sle.core.metrics`   | FFSAS Sensitivity Score $S(p)$ & Sloppiness Ratio | **IMPLEMENTED** | `tests/test_metrics.py::test_landscape_metric_computation` |
| **FEAT-23** | `sle.core.metrics`   | 6 Core Scientific Questions Answering Engine | **IMPLEMENTED** | `tests/test_full_suite.py::test_metrics_all_six_scientific_questions` |
| **FEAT-24** | `sle.core.metrics`   | Parameter Summary & Classification Table Generation | **IMPLEMENTED** | `tests/test_full_suite.py::test_metrics_summary_table_classification` |
| **FEAT-25** | `sle.visualization`  | 1D Scattering Fit & Weighted Residuals Plot | **IMPLEMENTED** | `tests/test_plots.py::test_all_visualizations` |
| **FEAT-26** | `sle.visualization`  | 2D $\chi^2$ Contour Plot with Minimum & Manifold Contour | **IMPLEMENTED** | `tests/test_plots.py::test_all_visualizations` |
| **FEAT-27** | `sle.visualization`  | Parameter Correlation Heatmap | **IMPLEMENTED** | `tests/test_plots.py::test_all_visualizations` |
| **FEAT-28** | `sle.visualization`  | Sloppy Direction Eigenvalue Spectrum & Loadings Viewer | **IMPLEMENTED** | `tests/test_plots.py::test_all_visualizations`, `tests/test_rehabilitation.py::test_rehabilitation_plot_and_export_handles_zero_eigenvalues` |
| **FEAT-29** | `sle.visualization`  | Ridge/Valley Manifold Scatter Plot with Candidate Minima | **IMPLEMENTED** | `tests/test_smart_sans_integration.py::test_plot_visualizations_with_candidate_minima_and_display_choices` |
| **FEAT-30** | `sle.visualization`  | 2D Parameter Embeddings (UMAP with PCA fallback) | **IMPLEMENTED** | `tests/test_full_suite.py::test_compute_manifold_embeddings_pca_fallback` |
| **FEAT-31** | `sle.visualization`  | Interactive Solution Cloud Plot with Custom Hover Data | **IMPLEMENTED** | `tests/test_smart_sans_integration.py::test_plot_visualizations_with_candidate_minima_and_display_choices` |
| **FEAT-32** | `sle.io.export`      | Structured HDF5 Export (`/parameters`, `/landscape`, `/manifold`) | **IMPLEMENTED** | `tests/test_full_suite.py::test_hdf5_export_complete_roundtrip` |
| **FEAT-33** | `sle.io.export`      | Publication-grade ReportLab PDF Report Generation | **IMPLEMENTED** | `tests/test_full_suite.py::test_pdf_report_generation`, `tests/test_rehabilitation.py::test_rehabilitation_plot_and_export_handles_zero_eigenvalues` |
| **FEAT-34** | `sle.interface.app`  | Single-Page Dash Web Interface Layout | **IMPLEMENTED** | `tests/test_interface.py::test_create_app`, `tests/test_full_suite.py::test_interface_layout_contains_all_components` |
| **FEAT-35** | `sle.interface.app`  | Reactive Parameter Bounds & Fixed Parameter Controls | **IMPLEMENTED** | `tests/test_full_suite.py::test_interface_param_bounds_toggle_callback` |
| **FEAT-36** | `sle.interface.app`  | Experimental File Upload & ASCII Parsing | **IMPLEMENTED** | `tests/test_interface.py::test_load_sas_data_file_updates_experiment` |
| **FEAT-37** | `sle.interface.app`  | Interactive Candidate Minima Slider & Curve Overlay | **IMPLEMENTED** | `tests/test_full_suite.py::test_interface_candidate_selection_callback` |
| **FEAT-38** | `sle.interface.app`  | Interactive Solution Cloud Click Inspection Callback | **UNVERIFIED** | Callback implementation exists (`cb_inspect_cloud_point`), but unverified by unit/integration tests |
| **FEAT-39** | `sle.interface.app`  | HDF5 and PDF In-Browser Download Triggers | **UNVERIFIED** | Layout and callback hooks exist, but binary generation via Dash Download component lacks automated tests |

---

## 2. In-Depth Defect Analysis

### Defect 1: Zero Jacobian / Hessian from SciPy `least_squares` Step Size (FEAT-11, FEAT-13, FEAT-14, FEAT-15)
- **Files**: `sle/core/sampler.py:220-250`
- **Root Cause**: `scipy.optimize.least_squares` defaults to `diff_step=None`, which scales finite perturbations by machine epsilon $\sqrt{\epsilon} \approx 1.49 \times 10^{-8}$. For `sasmodels` compiled C/OpenCL kernels and numerical quadrature, parameter variations on the order of $10^{-7}$ evaluate to identical floating point values ($I(q + h) - I(q) == 0.0$). As a result, SciPy computes a zero Jacobian matrix, assumes the first-order optimality condition is satisfied on step 0, and returns `opt_res.jac` as all zeros. Because `LandscapeSampler.fit()` blindly accepts `opt_res.jac` if it exists, `hessian`, `covariance`, and `eigenvalues` collapse to zero arrays.
- **Impact**: Optimization terminates prematurely without fitting; curvature and identifiability metrics cannot be computed; `test_landscape_sampler_fit` and `test_explore_and_fit_two_stage_workflow` fail.

### Defect 2: Strict Floating-Point Discrepancy in Range Filtering (FEAT-18)
- **Files**: `sle/core/sampler.py:48-52` and `684-688`
- **Root Cause**: In `FitResult.get_solutions_in_range(min_chi2=0.0, max_chi2=10.0, relative=True)`, the mask evaluates `(metric_vals >= min_chi2) & (metric_vals <= max_chi2)` where `metric_vals = manifold_chi2 - chi2_min`. Due to minor numerical discrepancies between sample evaluation and local optimization, a fraction of accepted manifold points have $\Delta\chi^2 \in [-10^{-5}, 0)$. Because `min_chi2` defaults to `0.0`, all slightly negative points are rejected, causing `len(samples_narrow) == 70` while `res.n_under_10 == 135`.
- **Impact**: `test_user_choice_display_range_filtering` fails; valid optimal fits near the minimum are arbitrarily excluded from narrow display tables and plots.
