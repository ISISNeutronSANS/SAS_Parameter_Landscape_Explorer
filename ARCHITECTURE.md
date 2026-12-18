# Architecture Specification: SAS Landscape Explorer (SLE)

## 1. System Overview & Objectives

**SAS Landscape Explorer (SLE)** is a scientific software application designed for the topological exploration, identifiability analysis, and visualization of $\chi^2$ hypersurfaces in Small-Angle Scattering (SAS) model fits.

Traditional model fitting software packages (e.g., SasView, Bumps) optimize model parameters to locate a single point estimate (local or global minimum $\theta^*$). However, because SAS is an ill-posed inverse problem characterized by compensatory parameter degeneracies, Brown-Sethna "sloppy" dimensions, and multi-basin topologies, reporting a single parameter set gives a false sense of certainty. 

SLE bridges the gap between single-point parametric fitting and unconstrained free-form inversion by:
1. Exploring the bounded parameter landscape to discover distinct candidate local minima using Separable Nonlinear Least Squares (SNLS) and Bounded Variable Least Squares (BVLS).
2. Quantifying local curvature and parameter covariance via Gauss-Newton Hessian approximations ($H \approx J^T J$) and SVD eigendecomposition ($H = V \Lambda V^T$).
3. Disentangling stiff (tightly constrained) parameter combinations from sloppy (degenerate/flat) valleys.
4. Mapping the continuous near-optimal solution manifold ($\mathcal{M}_\Delta = \{\theta \mid \chi^2(\theta) \le \chi^2_{\min} + \Delta\chi^2\}$) and broader basins of attraction ($\chi^2 \le 100$).
5. Exposing multi-dimensional parameter manifolds through 2D dimensionality reduction (UMAP and PCA) with interactive candidate inspection.
6. Exporting reproducible results to structured HDF5 datasets and publication-ready PDF reports.

---

## 2. Component Decomposition

The SLE system is structured into five logical layers:
- **Core Computational Engines** (`sle.core`): Model evaluation, optimization, landscape sampling, and identifiability metrics.
- **Data Ingestion & Synthesis** (`sle.core.evaluator`): Experimental SAS data standardization and synthetic data generation.
- **Visualization Engine** (`sle.visualization.plots`): Interactive Plotly figures for curves, contours, eigenmodes, and solution clouds.
- **Export & Provenance** (`sle.io.export`): Structured HDF5 serialization and ReportLab PDF document compilation.
- **User Interface** (`sle.interface.app`): Dash web application providing an interactive GUI with reactive state management.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                 ENTRY POINTS                                           │
│                 run_sle.py (CLI)   │   sle.interface.app:run_app                       │
└─────────────────────────────────────────┬──────────────────────────────────────────────┘
                                          │
┌─────────────────────────────────────────▼──────────────────────────────────────────────┐
│                            GRAPHICAL USER INTERFACE                                    │
│                 sle.interface.app (Dash Reactive Single-Page Application)              │
│   ├── Left Sidebar: Model selection, Data upload/synthetic, Parameter bounds/fixed     │
│   ├── Main Dashboard: Executive Verdict Banner + 4 Analytical Tabs                     │
│   └── Callbacks: Reactive evaluation, candidate selection, manifold filtering          │
└──────────────┬──────────────────────────┬─────────────────────────────┬────────────────┘
               │                          │                             │
┌──────────────▼──────────┐ ┌─────────────▼─────────────┐ ┌─────────────▼────────────────┐
│   VISUALIZATION LAYER   │ │   CORE SCIENTIFIC LAYER   │ │       I/O & EXPORT LAYER     │
│  sle.visualization.plots│ │        sle.core           │ │        sle.io.export         │
│  - 1D Fit & Residuals   │ │  - evaluator.py           │ │  - export_to_hdf5            │
│  - 2D χ² Contours       │ │  - sampler.py             │ │  - export_to_pdf             │
│  - Correlation Heatmap  │ │  - smart_sans.py          │ │  - static report generation  │
│  - Sloppy Eigenmodes    │ │  - metrics.py             │ └──────────────────────────────┘
│  - Ridge/Valley Tracker │ └─────────────┬─────────────┘
│  - UMAP/PCA Cloud       │               │
└─────────────────────────┘ ┌─────────────▼──────────────────────────────────────────────┐
                            │               EXTERNAL SCIENTIFIC DEPENDENCIES             │
                            │  sasmodels (Kernel / DirectModel) │ scipy.optimize (LSQ, BVLS)
                            │  numpy / scipy.linalg (SVD, Eigh) │ scikit-learn / umap-learn │
                            └────────────────────────────────────────────────────────────┘
```

### 2.1 `sle.core.evaluator`
- **`prepare_sas_data(source, qmin, qmax, default_error_fraction)`**: Ingests data from file paths (ASCII 2-4 column or via `sasdata`), dictionaries, tuples, or `sasmodels.data.Data1D`. Enforces 1D data integrity, finite value validation, positive $Q$ cutoffs, and default uncertainty imputation when $dI \le 0$.
- **`generate_synthetic_data(model_name, params, q, noise_level, seed)`**: Synthesizes realistic 1D experimental scattering curves with Gaussian noise for predefined standard models (`sphere`, `cylinder`, `ellipsoid`, `core_shell_sphere`).
- **`ModelEvaluator`**: Primary interface to `sasmodels`. Caches `DirectModel` instances, extracts model parameter metadata (limits, defaults, units), filters 1D-relevant parameters (excluding 2D orientation angles `theta`, `phi`, `psi`), and computes theoretical intensity, residuals, and $\chi^2$.
- **`ModelEvaluator.evaluate_batch`**: High-performance vectorized parameter evaluator supporting up to 100,000+ configurations. Implements dual execution paths: fast in-thread loop for small batches ($N < 500$) and chunked multiprocessing via `concurrent.futures.ProcessPoolExecutor` with top-level picklable worker `_eval_chunk_worker`.

### 2.2 `sle.core.smart_sans`
- **Separable Nonlinear Least Squares (SNLS)**: Partitions SAS parameters into linear parameters (scale factors $c_k$, background $B$) and nonlinear structural parameters (radii, lengths, SLDs).
- **`construct_basis_matrix(q, kernel, nonlinear_values, fixed_values, default_values)`**: Evaluates independent theoretical scattering columns for each component at unit scale with zero background, plus an identity column for flat background.
- **`solve_bvls(basis_matrix, measured, uncertainty, lower_bounds, upper_bounds)`**: Solves bounded linear least squares instantaneously via `scipy.optimize.lsq_linear(method="bvls")` to find optimal non-negative scales and background.
- **`extract_fingerprint(q, intensity, n_shape_bins)`**: Computes multi-scale morphological feature vectors ($R_g$ estimate from Guinier region, Porod power-law exponent from high-$Q$, normalized first moment $M_1$, and log-binned intensity profile).
- **`explore_bounded_landscape(...)`**: Explores the bounded parameter volume using 1D primary dimension geometric scanning, parabolic minimum interpolation, and quasi-random log-uniform sampling to identify distinct candidate local basins of attraction.

### 2.3 `sle.core.sampler`
- **`FitResult`**: Structured dataclass encapsulating parameter estimates, minimum $\chi^2$, residuals, Jacobian $J$, Gauss-Newton Hessian $H$, covariance matrix $C$, eigenvalues $\Lambda$, eigenvectors $V$, parameter standard errors $\sigma_p$, correlation matrix $R$, stiff/sloppy mode classifications, candidate minima, and solution manifold samples.
- **`LandscapeSampler`**:
  - `fit(initial_params, method, max_nfev)`: Executes bounded non-linear least squares optimization (`scipy.optimize.least_squares`), computes the Jacobian, approximates the Gauss-Newton Hessian $H = J^T J$, solves the Cramer-Rao covariance $C = H^+$, performs eigendecomposition, and classifies eigenmodes.
  - `compute_jacobian(params, rel_step)`: Central-difference numerical Jacobian calculation ($2 N P$ function evaluations) with step-size scaling $h_j = \max(|p_j| \cdot \text{rel\_step}, 10^{-6})$.
  - `smart_bounded_exploration(...)`: Delegates to `sle.core.smart_sans` to find distinct local minima and acceptable candidate parameter sets.
  - `explore_and_fit(...)`: Orchestrates the two-stage workflow (Stage 1: Smart SANS bounded search -> Stage 2: local gradient refinement, Hessian analysis, and manifold mapping).
  - `sample_manifold(fit_result, ...)`: Generates comprehensive parameter clouds blending eigenmode valley line walks (35%), multi-scale inflated covariance Gaussian clouds (45%), and global physical exploration (20%).
  - `trace_ridge_valley(fit_result, delta_chi2)`: Computes parameter bounding intervals for near-optimal valleys ($\Delta\chi^2 \le 10$) and broad acceptable basins ($\Delta\chi^2 \le 100$), generating executive summary statements.
  - `sample_grid_2d(param_x, param_y, ...)`: Evaluates 2D parameter slices on uniform grids for contour plotting.

### 2.4 `sle.core.metrics`
- **`LandscapeMetric`**: Identifiability and topology analysis engine.
  - Computes raw curvature $C_i = H_{ii}$ and dimensionless curvature $C_{\text{norm}, i} = \theta_i^2 H_{ii}$.
  - Computes FFSAS sensitivity score $S_i = \frac{|\theta_i|}{\sqrt{N}} \| J_{:, i} \|_2 = \frac{|\theta_i|}{\sqrt{N}} \sqrt{H_{ii}}$.
  - Calculates sloppiness ratio $\rho = \frac{\lambda_{\max}}{\lambda_{\min}}$.
  - Detects strongly correlated parameter pairs ($|r_{ij}| \ge 0.70$).
  - Classifies parameters into: *Well-Identified (Stiff)*, *Degenerate (Compensatory Valley)*, *Non-Identifiable (Sloppy)*, and *Moderately Constrained*.
  - Formulates quantitative, human-readable answers to the 6 core scientific identifiability questions.

### 2.5 `sle.visualization.plots`
- **`plot_data_and_fit`**: Dual-subplot Plotly figure displaying experimental data with error bars, theoretical best-fit curve, optional test candidate overlays, and normalized weighted residuals $((I_{\text{calc}} - I_{\text{exp}})/\sigma)$.
- **`plot_chi2_contour`**: 2D contour map showing local $\chi^2$ topology, best fit minimum marker, and the $\Delta\chi^2$ bounding contour.
- **`plot_correlation_matrix`**: Heatmap displaying parameter correlation coefficients $r_{ij} \in [-1, 1]$.
- **`plot_sloppy_directions`**: Dual-subplot figure displaying the Hessian eigenvalue spectrum (color-coded stiff vs. sloppy) and parameter participation loadings ($v_{ik}^2$).
- **`plot_ridge_valley`**: 2D projection of the accepted solution manifold points colored by $\chi^2$ with candidate local minima markers.
- **`compute_manifold_embeddings`**: Projects multi-dimensional parameter samples to 2D using UMAP (with automatic PCA fallback).
- **`plot_solution_cloud`**: Interactive 2D scatter plot of the solution manifold with click-inspection capability.

### 2.6 `sle.io.export`
- **`export_to_hdf5`**: Stores full model metadata, parameter values (fitted and fixed), uncertainties, Jacobian, Hessian, covariance, correlation matrix, eigenmodes, manifold parameter samples, $\chi^2$ values, 2D embeddings, and raw experimental data in standard HDF5 format.
- **`export_to_pdf`**: Generates a publication-grade PDF report via ReportLab, compiling executive verdicts, parameter statistics tables, scientific question assessments, and embedded high-resolution figures.

### 2.7 `sle.interface.app`
- Single-page Dash application providing interactive control over models, data sources, parameter bounds, fixed parameters, sampling parameters, display modes, and tabbed visualizations.

---

## 3. Data Flow & Execution Lifecycle

```
[User Input / ASCII / Synthetic]
              │
              ▼
    prepare_sas_data() ──► SasmodelsData1D (x=q, y=I, dy=dI, dx=dQ)
              │
              ▼
       ModelEvaluator ────► Loads sasmodels Kernel & DirectModel
              │
    ┌─────────┴────────────────────────────────────────┐
    │ Two-Stage Landscape Exploration Lifecycle       │
    ▼                                                  ▼
[Stage 1: Bounded Exploration]             [Stage 2: Local Refinement]
explore_bounded_landscape()                 LandscapeSampler.fit()
  ├── Morphological fingerprint               ├── scipy least_squares (TRF)
  ├── BVLS Linear solve (Scale/Bkg)           ├── Best parameter vector θ*
  └── Candidate Local Minima Discovery         ├── Jacobian J (N × P)
              │                                ├── Gauss-Newton Hessian H = J^T J
              ▼                                ├── Covariance C = H^+
      Candidate Minima                         ├── Eigendecomposition H = V Λ V^T
              │                                └── Stiff/Sloppy Mode Classification
              └────────────────────┬───────────────────────────┘
                                   │
                                   ▼
                         sample_manifold()
                           ├── Eigenmode Valley Walks (35%)
                           ├── Covariance Cloud (45%)
                           └── Global Exploration (20%)
                                   │
                                   ▼
                       trace_ridge_valley()
                                   │
                                   ▼
                        LandscapeMetric Analysis
                           ├── Sensitivities S(p)
                           ├── Curvatures C(p)
                           └── 6 Scientific Answers
                                   │
                ┌──────────────────┴──────────────────┐
                ▼                                     ▼
     Interactive Dash GUI                   Publication Exports
  (Plotly Figures & Tabs)                  (HDF5 & ReportLab PDF)
```

---

## 4. Key Interfaces & Contracts

### `FitResult` Contract
```python
@dataclass
class FitResult:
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
    stiff_directions: List[Dict[str, Any]]
    sloppy_directions: List[Dict[str, Any]]
    manifold_samples: Optional[np.ndarray]
    manifold_chi2: Optional[np.ndarray]
    summary_text: str
    n_under_10: int
    n_under_12: int
    n_under_100: int
    target_threshold: float
    basin_threshold: float
    all_param_names: List[str]
    fixed_params: Dict[str, float]
    candidate_minima: List[Dict[str, Any]]
    selected_display_mode: str
    selected_range: Tuple[float, float]
```

### Range Filtering Methods Contract
`FitResult.get_solutions_in_range(min_chi2, max_chi2, relative=True)`:
- Returns `(samples, chi2_values)` filtered by $\Delta\chi^2 \in [\text{min\_chi2}, \text{max\_chi2}]$ (if relative) or $\chi^2 \in [\text{min\_chi2}, \text{max\_chi2}]$ (if absolute).
- **Design Constraint**: Floating-point tolerances must be handled gracefully so that points with $\chi^2 - \chi^2_{\min} \in [-10^{-5}, 0)$ are not excluded when `min_chi2 == 0.0`.
