# Technical Debt & Code Audit Findings: SAS Landscape Explorer (SLE)

This document provides an evidence-based catalog of all technical debt, code defects, architectural risks, and deficiencies identified during the read-only audit of the SAS Landscape Explorer (SLE) repository.

Each finding follows the standard audit schema:
- **Description & Supporting Evidence**: Detailed diagnosis with file paths and line numbers.
- **Classification**: `FACT` (empirically proven), `INFERENCE` (deduced from facts), `HYPOTHESIS` (probable but unproven), `UNKNOWN`.
- **Severity**: `CRITICAL`, `HIGH`, `MEDIUM`, `LOW`.
- **Confidence**: `HIGH`, `MEDIUM`, `LOW`.
- **Recommended Action**: `RETAIN`, `REFACTOR`, `REPLACE`, or `REDESIGN`.
- **Required Verification**: Test and validation requirements.

---

## Finding 1: Zero Finite-Difference Perturbation Step Size in `least_squares` [RESOLVED]

- **Affected Components**: `sle.core.sampler.LandscapeSampler.fit` (`sle/core/sampler.py:215-255`)
- **Status**: **RESOLVED** via `diff_step=1e-4`, fallback to `compute_jacobian`, and `np.fill_diagonal(corr_matrix, 1.0)`.
- **Classification**: `FACT`
- **Severity**: `CRITICAL`
- **Confidence**: `HIGH`
- **Description & Supporting Evidence**:
  In `LandscapeSampler.fit()`, optimization is invoked via:
  ```python
  opt_res = least_squares(
      fun=self._residuals_func,
      x0=x0,
      bounds=(lower_b, upper_b),
      method=method,
      max_nfev=max_nfev,
      args=(base_p,),
  )
  ```
  `least_squares` defaults to `diff_step=None`, which scales finite perturbations by machine epsilon $\sqrt{\epsilon} \approx 1.49 \times 10^{-8}$. For `sasmodels` compiled C/OpenCL kernels, single-precision calculations and quadrature discretization round perturbations smaller than $10^{-6}$ to zero:
  ```python
  I(q; radius=50.0 + 6.7e-7) - I(q; radius=50.0) == 0.0
  ```
  Because the perturbation evaluates to zero, SciPy calculates `opt_res.jac = np.zeros((N, P))`. The initial gradient `grad = J^T r` evaluates to `[0, 0]`. SciPy terminates on iteration 0 with status 1 (`gtol termination condition is satisfied`).
  Furthermore, `fit()` tests `if hasattr(opt_res, "jac") and opt_res.jac is not None: jacobian = np.asarray(opt_res.jac)` and blindly accepts the zero Jacobian. Consequently:
  `hessian = 0`, `covariance = 0`, `eigenvalues = [0, 0]`, and `correlation_matrix = 0`.
- **Consequences**:
  - `tests/test_sampler.py::test_landscape_sampler_fit` FAILS with `assert np.allclose(np.diag(res.correlation_matrix), 1.0)`.
  - `tests/test_smart_sans_integration.py::test_explore_and_fit_two_stage_workflow` FAILS with `assert len(res.stiff_directions) > 0`.
  - Identifiability metrics, curvature, and stiff/sloppy classifications fail on models evaluated near their starting points.
- **Recommended Action**: `REFACTOR`
  1. Pass `diff_step=1e-4` to `least_squares`.
  2. In `fit()`, validate that `np.linalg.norm(jacobian) > 1e-12`. If `opt_res.jac` is degenerate or near zero, automatically fall back to `self.compute_jacobian(best_params, rel_step=1e-4)`.
- **Required Verification**: `pytest tests/test_sampler.py tests/test_smart_sans_integration.py` passing with non-zero Hessian and unit diagonal correlation matrix.

---

## Finding 2: Strict Floating-Point Exclusion in Solution Range Filtering [RESOLVED]

- **Affected Components**: `sle.core.sampler.FitResult.get_solutions_in_range` (`sle/core/sampler.py:48-52`), `sle.core.sampler.LandscapeSampler.sample_manifold` (`sle/core/sampler.py:680-690`)
- **Status**: **RESOLVED** via `np.maximum(metric_vals, 0.0)` and tolerance band `[min_chi2 - 1e-9, max_chi2 + 1e-9]`.
- **Classification**: `FACT`
- **Severity**: `HIGH`
- **Confidence**: `HIGH`
- **Description & Supporting Evidence**:
  In `LandscapeSampler.sample_manifold()`, lines 630-638:
  ```python
  if chi2_all[min_idx] < fit_result.chi2_min - 1e-4:
      refined = self.fit(initial_params=better_p)
      ...
  ```
  If a sample finds a microscopic improvement over `fit_result.chi2_min` (e.g. improvement $< 10^{-4}$, such as $2.7 \times 10^{-5}$), `fit_result.chi2_min` is NOT updated. Consequently, `dchi2 = accepted_chi2 - fit_result.chi2_min` contains slightly negative values (e.g. $-2.7 \times 10^{-5}$).
  In `FitResult.get_solutions_in_range(min_chi2=0.0, max_chi2=10.0, relative=True)`:
  ```python
  mask = (metric_vals >= min_chi2) & (metric_vals <= max_chi2)
  ```
  Because `min_chi2 = 0.0`, all samples with $\Delta\chi^2 < 0.0$ are strictly dropped:
  `len(samples_narrow) == 70` whereas `res.n_under_10 == 135` (since `n_under_10` checks `dchi2 <= 10.0`).
- **Consequences**:
  - `tests/test_smart_sans_integration.py::test_user_choice_display_range_filtering` FAILS with `assert 70 == 135`.
  - Solutions closest to the global minimum are arbitrarily excluded from narrow display tables and plots.
- **Recommended Action**: `REFACTOR`
  Update `get_solutions_in_range` to tolerate floating-point underflow when `min_chi2 == 0.0` (e.g. `metric_vals >= min_chi2 - 1e-5`), or clamp `metric_vals = np.maximum(metric_vals, 0.0)` for relative $\Delta\chi^2$.
- **Required Verification**: `pytest tests/test_smart_sans_integration.py::test_user_choice_display_range_filtering`.

---

## Finding 3: Undeclared Direct Runtime Dependencies in `pyproject.toml` [RESOLVED]

- **Affected Components**: `pyproject.toml:20-30`
- **Status**: **RESOLVED** by declaring `sasmodels` and `sasdata` under `[project.dependencies]`.
- **Classification**: `FACT`
- **Severity**: `CRITICAL`
- **Confidence**: `HIGH`
- **Description & Supporting Evidence**:
  `pyproject.toml` declares:
  ```toml
  dependencies = [
      "numpy", "scipy", "matplotlib", "plotly", "dash",
      "scikit-learn", "umap-learn", "h5py", "reportlab",
  ]
  ```
  However, `sle.core.evaluator` and `sle.core.smart_sans` unconditionally import:
  ```python
  from sasmodels.core import load_model
  from sasmodels.data import Data1D as SasmodelsData1D
  from sasmodels.direct_model import DirectModel
  ```
  and optionally:
  ```python
  from sasdata.dataloader.loader import Loader
  ```
  Neither `sasmodels` nor `sasdata` is declared in `dependencies`.
- **Consequences**:
  - A standard user installation `pip install .` in a fresh environment produces an unusable installation (`ModuleNotFoundError: No module named 'sasmodels'`).
- **Recommended Action**: `REFACTOR`
  Add `sasmodels` to `dependencies` in `pyproject.toml` and declare `sasdata` in `optional-dependencies` or `dependencies`.
- **Required Verification**: Clean environment installation check (`pip install -e .` without pre-cached site-packages).

---

## Finding 4: Inconsistent $\chi^2$ Normalization & Degrees of Freedom Handling [RESOLVED]

- **Affected Components**: `sle.core.evaluator.ModelEvaluator` (`sle/core/evaluator.py:381-395`), `sle.core.sampler.LandscapeSampler` (`sle/core/sampler.py:230-235`), `sle.core.smart_sans.solve_bvls` (`sle/core/smart_sans.py:80-85`)
- **Status**: **RESOLVED** by adopting standard statistical degrees of freedom ($\chi_{\nu}^2 = \chi^2 / (N - P)$) across all modules as instructed by human specification.
- **Classification**: `FACT`
- **Severity**: `MEDIUM`
- **Confidence**: `HIGH`
- **Description & Supporting Evidence**:
  - In `evaluator.py`: `chi2 = sum(r^2) / N`
  - In `sampler.py`: `chi2_min = sum(r^2) / N` (while computing `dof = N - P`, it remains unused)
  - In `smart_sans.py`: `reduced_chisq = sum(r^2) / (N - P)`
  This represents an internal inconsistency where the same statistical quantity $\chi^2$ has differing normalization across modules.
- **Consequences**:
  - Threshold comparisons ($\Delta\chi^2 \le 1.0, 10.0, 100.0$) have differing physical meaning depending on whether $N$ or $N - P$ was the divisor.
- **Recommended Action**: `REFACTOR`
  Harmonize definition across modules or clearly document the standard convention: allow `normalized="dof"` ($\nu = N - P$) or `normalized="points"` ($N$).
- **Required Verification**: Unit tests comparing `chi2(normalized="dof")` vs `chi2(normalized="points")`.

---

## Finding 5: Log-scale Plot Failure on Zero or Negative Hessian Eigenvalues [RESOLVED]

- **Affected Components**: `sle.io.export._generate_report_figures` (`sle/io/export.py:195`), `sle.visualization.plots.plot_sloppy_directions` (`sle/visualization/plots.py:302`)
- **Status**: **RESOLVED** via `np.maximum(eigenvalues, 1e-12)` floor before log-scale plotting and export.
- **Classification**: `FACT`
- **Severity**: `MEDIUM`
- **Confidence**: `HIGH`
- **Description & Supporting Evidence**:
  In `_generate_report_figures()` and `plot_sloppy_directions()`:
  `ax3.set_yscale("log")`
  When eigenvalues contain non-positive values (such as zero eigenvalues from unconstrained fits or negative eigenvalues near saddle points), Matplotlib emits:
  `UserWarning: Data has no positive values, and therefore cannot be log-scaled.`
- **Consequences**:
  - Test warnings during test execution (`tests/test_export.py`, `tests/test_full_suite.py`).
  - Distorted or unrendered eigenvalue bar plots in PDF reports and GUI.
- **Recommended Action**: `REFACTOR`
  Enforce a lower clipping floor before applying log scale (e.g. `np.maximum(ev, 1e-12)` or linear threshold below $10^{-6}$ using symlog).
- **Required Verification**: Test PDF generation with zero/negative eigenvalues without `UserWarning`.

---

## Finding 6: Unused Package Specification in `pyproject.toml` [RESOLVED]

- **Affected Components**: `pyproject.toml:39`
- **Status**: **RESOLVED** by removing nonexistent `"Smart_SANS_parameter*"` pattern.
- **Classification**: `FACT`
- **Severity**: `LOW`
- **Confidence**: `HIGH`
- **Description & Supporting Evidence**:
  `pyproject.toml` contains:
  ```toml
  [tool.setuptools.packages.find]
  where = ["."]
  include = ["sle*", "Smart_SANS_parameter*"]
  ```
  There is no `Smart_SANS_parameter` directory in the repository; its functionality is fully integrated into `sle.core.smart_sans`.
- **Recommended Action**: `REFACTOR`
  Remove `"Smart_SANS_parameter*"` from `include`.
- **Required Verification**: Packaging build test (`pip install -e .`).

---

## Finding 7: Working Tree Line Ending Inconsistency (CRLF vs LF)

- **Affected Components**: 31 tracked files across the repository
- **Classification**: `FACT`
- **Severity**: `MEDIUM`
- **Confidence**: `HIGH`
- **Description & Supporting Evidence**:
  `git status` reports 31 modified files, but `git diff -w` is empty. The files were checked out or edited with Windows CRLF line endings, differing from the Git index LF endings.
- **Consequences**:
  - Obscures intentional diffs during code reviews and creates noisy commits.
- **Recommended Action**: `REFACTOR`
  Add a repository `.gitattributes` enforcing `* text=auto eol=lf` and normalize line endings.
- **Required Verification**: `git status` reports clean working tree.
