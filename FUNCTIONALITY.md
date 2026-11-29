# SAS Landscape Explorer (SLE) — Program Functionality & Technical Architecture

This document provides a comprehensive technical reference for the **SAS Landscape Explorer (SLE)** application. It describes the physical and mathematical foundations, the architectural design of every core module, the execution lifecycle, and how the system solves parameter identifiability and landscape exploration challenges in Small-Angle Scattering (SAS).

---

## 1. Scientific & Mathematical Foundations

### 1.1 The Challenge of Small-Angle Scattering Inverse Problems
In small-angle scattering (SANS/SAXS), the measured intensity $I(q)$ as a function of momentum transfer $q = \frac{4\pi}{\lambda}\sin\theta$ represents a 1D spatial average over structural ensemble orientations, particle sizes, and contrast variations:

$$I(q) = (\Delta\rho)^2 V^2 P(q) S(q) + B_{\text{bkg}}$$

Because 3D spatial structures are projected into a 1D scattering curve over a finite $q$-range $[q_{\min}, q_{\max}]$, SAS inverse problems are fundamentally **ill-posed**:
- **Compensatory Parameter Degeneracy**: Changes in one parameter (e.g., radius $R$) can be nearly perfectly compensated by changes in another parameter (e.g., volume fraction or scale $c$).
- **Sloppy Parameter Dimensions**: Many parameter combinations have almost zero impact on the scattering curve (Brown-Sethna "sloppiness" phenomena in physics models).
- **Multimodal Topologies**: Scattering curves often possess multiple distinct basins of attraction (e.g., core-shell vs. cylinder models, or harmonic oscillatory local minima).

### 1.2 Moving Beyond Single Point Estimates
Traditional SAS software reports only a single "best-fit" point:
$$\theta^* = \arg\min_\theta \chi^2(\theta)$$
This gives the user false confidence in parameter certainty. In reality, experimental noise defines an **extended hypersurface manifold** of physically equivalent solutions:
$$\mathcal{M}_\Delta = \left\{ \theta \in \mathbb{R}^D \;\middle|\; \chi^2(\theta) \le \chi^2_{\min} + \Delta\chi^2 \right\}$$

SLE is designed to systematically explore, map, classify, and visualize this entire manifold $\mathcal{M}_\Delta$.

---

## 2. Core Architectural Modules

```text
               ┌────────────────────────────────────────────────────────┐
               │                  SLE User Interfaces                    │
               │  - Dash Interactive Web UI (sle.interface.app)         │
               │  - Python Scripting API                                │
               └───────────────────────────┬────────────────────────────┘
                                           │
       ┌───────────────────────────────────┼───────────────────────────────────┐
       ▼                                   ▼                                   ▼
┌───────────────────────┐       ┌───────────────────────┐       ┌───────────────────────┐
│   sle.core.evaluator  │       │  sle.core.smart_sans  │       │   sle.core.sampler    │
│ • sasmodels kernel    │◄──────┤ • SNLS parameter split│◄──────┤ • Local least_squares │
│ • Data ingestion/parse│       │ • BVLS linear solver  │       │ • Hessian & Covariance│
│ • Batch evaluation    │       │ • Bounded exploration │       │ • Eigendecomposition  │
└───────────────────────┘       │ • Valley floor detect │       │ • Manifold sampling   │
                                └───────────────────────┘       │ • Ridge/valley tracing│
                                                                └───────────┬───────────┘
                                                                            │
       ┌───────────────────────────────────┬────────────────────────────────┘
       ▼                                   ▼
┌───────────────────────┐       ┌───────────────────────┐
│   sle.core.metrics    │       │ sle.visualization     │
│ • FFSAS Sensitivity S │       │ • 1D Fit & Residuals  │
│ • Curvature C(p)      │       │ • 2D Contours         │
│ • Identifiability     │       │ • Correlation Matrix  │
│ • 6 Scientific Q&A    │       │ • Sloppy Eigenmodes   │
└───────────────────────┘       │ • UMAP Solution Cloud │
                                └───────────────────────┘
```

---

### 2.1 Evaluation Engine (`sle.core.evaluator`)

The `ModelEvaluator` class encapsulates scattering simulation and $\chi^2$ loss calculation:
- **Kernel Integration**: Dynamically loads any model from `sasmodels` (e.g. `sphere`, `cylinder`, `ellipsoid`, `core_shell_sphere`, or composite mixtures like `ellipsoid+raspberry+power_law`).
- **Data Ingestion (`prepare_sas_data`, `parse_uploaded_data`)**:
  - Automatically parses `.dat`, `.csv`, `.txt`, and `.pdh` files with whitespace/comma delimiters.
  - Cleans non-positive $q$, non-finite intensities, and assigns realistic Poisson/Gaussian errors ($5\%$ default) if uncertainty columns are missing or zero.
- **Vectorized Batch Evaluation (`evaluate_batch`)**:
  - Evaluates thousands of parameter configurations in vectorized loops with numerical clipping and domain validation, processing $100,000+$ points in seconds.
- **Loss Metric**:
  $$\chi^2(\theta) = \frac{1}{N_{\text{pts}} - D_{\text{free}}} \sum_{i=1}^{N_{\text{pts}}} \left( \frac{I_{\text{exp}}(q_i) - I_{\text{calc}}(q_i; \theta)}{\sigma_i} \right)^2$$

---

### 2.2 Smart_SANS Bounded Exploration Engine (`sle.core.smart_sans`)

Bridges the Separable Nonlinear Least Squares (SNLS) framework to SLE:
- **Parameter Introspection (`inspect_model_parameters`)**:
  Separates model parameters into:
  - **Linear parameters $\mathbf{c}$**: `scale`, `background`, and component scales (`*_scale`).
  - **Nonlinear parameters $\boldsymbol{\theta}_{\text{nl}}$**: `radius`, `length`, `thickness`, `sld`, `volfraction`, etc.
- **Bounded Variable Least Squares (BVLS) (`solve_bvls`)**:
  For *any* candidate combination of nonlinear parameters $\boldsymbol{\theta}_{\text{nl}}$, the linear parameters are solved instantaneously:
  $$\min_{\mathbf{c} \ge 0} \|\mathbf{W} (\mathbf{I}_{\text{exp}} - \mathbf{B}(q; \boldsymbol{\theta}_{\text{nl}})\mathbf{c})\|_2^2$$
  This solves the linear parameters in $<0.2$ ms with zero risk of scale-mismatch failure.
- **Bounded Exploration (`explore_bounded_landscape`)**:
  - Uniform linear grid scanning across the primary physical dimension (5–400 Å).
  - 1D valley floor detection: identifies indices where $\chi^2_i < \chi^2_{i-1}$ and $\chi^2_i < \chi^2_{i+1}$.
  - Symmetric parabolic interpolation to refine valley floors:
    $$x^* = x_2 - \frac{\Delta x}{2} \left( \frac{\chi^2_3 - \chi^2_1}{\chi^2_3 - 2\chi^2_2 + \chi^2_1} \right)$$
  - Quasi-random log-uniform sampling over remaining nonlinear bounds.
  - Spatial clustering in normalized Euclidean parameter space: ensures returned candidate minima are separated by at least $\delta_{\min} = 10\text{--}12\%$ across bounds.
- **Self-Contained Fallback**: Includes a native SciPy implementation so SLE operates completely independently even if `./Smart_SANS_parameter` is absent.

---

### 2.3 Landscape Sampling & Topology Engine (`sle.core.sampler`)

The `LandscapeSampler` class explores the hypersurface geometry around local minima:
1. **Local Optimization (`fit`)**:
   - Refines candidate parameters using bounded Levenberg-Marquardt / Trust Region Reflective optimization (`scipy.optimize.least_squares`).
2. **Jacobian & Hessian Estimation**:
   - Calculates the central-difference Jacobian matrix $J_{ij} = \frac{\partial r_i}{\partial \theta_j}$, where $r_i = \frac{I_{\text{exp}}(q_i) - I_{\text{calc}}(q_i)}{\sigma_i}$.
   - Estimates the Gauss-Newton Hessian:
     $$H \approx J^T J$$
   - Covariance matrix via Moore-Penrose pseudo-inverse: $C = H^+$.
   - Asymptotic standard errors: $\sigma(\theta_j) = \sqrt{C_{jj}}$.
   - Cramér-Rao correlation matrix: $R_{ij} = \frac{C_{ij}}{\sqrt{C_{ii} C_{jj}}}$.
3. **Eigendecomposition & Sloppy Direction Analysis**:
   $$H = V \Lambda V^T = \sum_{k=1}^D \lambda_k \mathbf{v}_k \mathbf{v}_k^T$$
   - **Stiff Directions**: Modes with large $\lambda_k$ (tightly constrained by data).
   - **Sloppy Directions**: Modes with $\lambda_k < 0.01 \lambda_{\max}$ (unconstrained flat valleys).
   - Eigenvector participation matrix: $P_{ik} = v_{ik}^2$ shows which physical parameters govern each mode.
4. **Manifold Sampling (`sample_manifold`)**:
   - **Eigenmode Line Walks**: Samples along $\pm \mathbf{v}_k$ scaled by $\sqrt{\Delta\chi^2 / \lambda_k}$ to map out the quadratic valley floor and non-linear valley curvature.
   - **Inflated Covariance Cloud**: Draws samples from multivariate normal $\mathcal{N}(\theta^*, \alpha C)$ to map the basin.
   - **Acceptance Filtering**: Classifies points into Near-Optimal ($\chi^2 \le 12.0$) and Plausible Basin ($\chi^2 \le 100.0$).
5. **Ridge/Valley Tracker (`trace_ridge_valley`)**:
   - Tracks the parameter envelopes $[p_{\min}, p_{\max}]$ for both the near-optimal manifold ($\chi^2 \le 12$) and broad basin ($\chi^2 \le 100$).
6. **Two-Stage Workflow (`explore_and_fit`)**:
   - Combines Stage 1 (Smart_SANS bounded exploration) and Stage 2 (deep local refinement, Hessian, eigenmodes, and manifold sampling) in a single call.

---

### 2.4 Identifiability Metrics & FFSAS Extension (`sle.core.metrics`)

The `LandscapeMetric` class converts raw matrix mathematics into interpretable physical verdicts:
- **Sensitivity Score $S(p)$**:
  $$S_i = \frac{|\theta_i^*|}{\sqrt{N}} \|J_{:, i}\|_2 = \frac{|\theta_i^*|}{\sqrt{N}} \sqrt{H_{ii}}$$
  Normalized to $[0, 1]$ relative to the most sensitive parameter.
- **Local Curvature $C(p)$**:
  Dimensionless curvature $C_i = (\theta_i^*)^2 H_{ii}$.
- **Identifiability Classification**:
  - `Well-Identified (Stiff)`: High sensitivity, high curvature, low parameter correlation.
  - `Degenerate Valley (Correlated)`: High sensitivity, but high correlation ($|R_{ij}| > 0.85$) causing flat valleys.
  - `Sloppy / Insensitive`: Low curvature ($<1\%$ of maximum), parameter varies widely without altering fit.
- **Answering the 6 Core Scientific Questions**:
  1. *Is the fitted solution unique?* (Evaluates condition number $\kappa(H) = \lambda_{\max} / \lambda_{\min}$).
  2. *Which parameters are correlated?* (Extracts pairs with $|R_{ij}| > 0.70$).
  3. *Where are the flat / sloppy directions?* (Identifies eigenmodes with $\lambda_k < 0.01 \lambda_{\max}$).
  4. *Are multiple minima present?* (Reports discovered candidate local minima from bounded exploration).
  5. *Which combinations are physically constrained?* (Deconstructs stiff eigenvectors into parameter loadings).
  6. *How many significantly different models fit equally well?* (Measures volume of the accepted manifold).

---

### 2.5 Visualization Engine (`sle.visualization.plots`)

Generates publication-quality interactive **Plotly** figures:
1. `plot_data_and_fit`: Log-log scattering intensity plot with error bars, best-fit curve, candidate comparison curve, and weighted residuals subplot.
2. `plot_chi2_contour`: 2D slice contour map of $\chi^2(p_x, p_y)$ with colorbar and confidence contour line.
3. `plot_correlation_matrix`: Annotated heatmap of parameter correlations $R_{ij}$.
4. `plot_sloppy_directions`: Dual-panel figure showing eigenvalue spectrum bar chart and parameter participation matrix.
5. `plot_ridge_valley`: 2D scatter projection of the accepted manifold points colored by $\chi^2$, featuring global best-fit star and candidate local minima diamonds.
6. `plot_solution_cloud`: 2D dimensionality reduction (UMAP or PCA) of high-dimensional parameter configurations colored by $\chi^2$.

---

### 2.6 Export Engine (`sle.io.export`)

Provides comprehensive serialization for archival and publication:
- **HDF5 Export (`export_to_hdf5`)**:
  - `/metadata`: Model name, timestamp, fit status.
  - `/parameters`: Names, optimal values, standard errors.
  - `/landscape`: Jacobian, Hessian, covariance matrix, correlation matrix, eigenvalues, eigenvectors.
  - `/manifold`: Matrix of accepted parameter sets, $\chi^2$ values, and 2D UMAP embeddings.
- **Publication PDF Report (`export_to_pdf`)**:
  - Formatted via ReportLab.
  - Executive summary callout box with verbal topological verdict.
  - Parameter statistics and FFSAS identifiability table.
  - Complete 6-question scientific landscape assessment.
  - Embedded high-resolution vector figures.

---

### 2.7 Interactive Web Application (`sle.interface.app`)

A full-featured Dash application:
- **Session Caching**: Thread-safe in-memory cache keyed by `session_id`.
- **Dynamic Reactive Updates**: Switching display choices (Narrow $<12$, Large Basin $<100$, Custom) instantly filters all views without re-computing the fit.
- **Point-Click Inspection**: Clicking any point in the 2D solution cloud loads its parameters and immediately renders its scattering curve on the Data tab.
- **Candidate Local Minima Comparison**: Dropdown selector overlays any alternative local minimum on the experimental data.

---

## 3. Execution Lifecycle

A typical session proceeds through the following lifecycle:

```text
1. INITIALIZATION:
   User launches app -> default 'sphere' model and synthetic benchmark loaded.
   Initial fit and manifold samples computed and cached in session.

2. DATA LOADING:
   User uploads experimental file (.dat) or selects bundled example.
   Parser validates q, I, dI -> immediately updates 1D plot and active experiment label.

3. PARAMETER SELECTION:
   User checks/unchecks parameters to fit (e.g., radius, scale).
   Unchecked parameters are fixed at default values.

4. EXPLORATION & FITTING:
   User clicks "Run Landscape Analysis":
   - Stage 1: Smart_SANS bounded exploration evaluates grid & quasi-random samples with BVLS.
   - Stage 1: 1D valley floor detection & parabolic interpolation isolate candidate local minima.
   - Stage 2: Each candidate is refined via bounded least-squares.
   - Stage 2: Global minimum designated; Hessian, covariance, and eigenmodes calculated.
   - Stage 2: Deep manifold sampling explores stiff & sloppy directions out to χ² ≤ 100.
   - Stage 2: UMAP dimensional reduction generates 2D solution cloud.

5. INTERACTIVE EXPLORATION:
   - User toggles between "Narrow Solution" (χ² < 12) and "Large Basin" (χ² < 100).
   - Summary table intervals, 2D valley tracker, and UMAP cloud filter interactively.
   - User selects Candidate #2 in dropdown -> alternative fit curve overlays on 1D data.
   - User clicks point in UMAP cloud -> exact point parameters overlay on 1D data.

6. EXPORT:
   User clicks "Export HDF5" or "Export PDF" to download complete analysis results.
```
