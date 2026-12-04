# SAS Landscape Explorer (SLE)

**A Python framework for exploration, identifiability analysis, and visualization of $\chi^2$ hypersurfaces for small-angle scattering (SAS) model fits.**

[![Python Version](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](https://opensource.org/licenses/BSD-3-Clause)
[![Tested Models](https://img.shields.io/badge/models-sphere%20%7C%20cylinder%20%7C%20ellipsoid%20%7C%20core--shell-green.svg)](https://github.com/SasView/sasmodels)

---

## 🎯 Scientific Objective

Traditional small-angle scattering (SAS) model fitting often returns a single "best fit" point (e.g. $\chi^2 = 1.08$), leaving users with virtually no insight into the underlying topology of the $\chi^2$ landscape. Parameter degeneracies, compensatory correlations, and flat ("sloppy") directions can cause vastly different physical structures to fit experimental data equally well.

**SAS Landscape Explorer (SLE)** bridges the gap between traditional parametric fitting (`bumps`, `sasmodels`) and free-form inversion (`FFSAS`) by exposing:
- **Parameter Degeneracies & Sloppy Directions:** Flat valleys where parameters can vary widely without degrading the fit.
- **Structural Ambiguity & Near-Optimal Manifolds:** Identifying the full family of equivalent solutions $\{\theta \mid \chi^2(\theta) \le \chi^2_{min} + \Delta\chi^2\}$.
- **Identifiability Measures:** Quantitative sensitivity scores $S(p)$ and local curvatures $C(p)$ inspired by FFSAS and inverse problem theory.

Instead of just reporting a single number:
```text
Best fit χ² = 1.08
```
SLE provides quantitative, topological verdicts:
```text
Fit lies within a broad valley of equivalent solutions extending across
radius [45.2 - 60.1 Å] and volume fraction [0.07 - 0.14] while preserving χ² ≤ 1.20.
```

---

## 🏗️ Core Architecture & Work Packages

```
C:\SAS_Landscape_Explorer\
├── sle/
│   ├── core/
│   │   ├── evaluator.py      # WP1: Fast χ² evaluation engine (100k+ points, batch/parallel)
│   │   ├── sampler.py        # WP3: Landscape Sampling (Hessian exploration, ridge tracker)
│   │   └── metrics.py        # WP5: Sensitivity S, curvature C, identifiability
│   ├── visualization/
│   │   └── plots.py          # WP7: Interactive Plotly hypersurface maps, contours, UMAP cloud
│   ├── io/
│   │   └── export.py         # WP10: HDF5 dataset export & ReportLab publication PDF report
│   └── interface/
│       └── app.py            # WP9: 4-Tab Dash Web Application with point-click inspection
├── tests/                    # Automated pytest suite ( unit/integration tests)
├── run_sle.py                # Standalone launcher script
└── pyproject.toml            # Package configuration
```

### 1. $\chi^2$ Evaluation Engine (`sle.core.evaluator`)
- Interfaces seamlessly with `sasmodels` and `sasdata`.
- Supports any valid sasmodels kernel without model-specific coding (benchmarked against `sphere`, `cylinder`, `ellipsoid`, `core_shell_sphere`, `Hayter_CoreShellSphere`, `Hard_CoreShellSphere`, and `Sticky_Ellipsoids` with example data).
- Vectorized and multiprocessing batch evaluation capable of processing **100,000+ parameter sets** in seconds.
- Handles loading experimental data files with sasdata or generates realistic synthetic benchmark curves with Poisson/Gaussian noise.

### 2. Landscape Sampling Engine (`sle.core.sampler`)
- Multi-start or bounded least-squares optimization to identify the global/local minimum $\theta^*$.
- Numerical central-difference Jacobian ($J$) and Gauss-Newton Hessian ($H \approx J^T J$).
- Eigendecomposition:
  $$H = V \Lambda V^T$$
- Separation into **stiff directions** (large $\lambda$, tight physical constraints) and **sloppy directions** ($\lambda \ll \lambda_{max}$, flat unconstrained valleys).
- Best-fit manifold generator tracing $\{\theta \mid \chi_{red}^2(\theta) \le \chi_{red}^2_{min} + \Delta\chi_{red}^2\}$. The threshold in reduced $\Delta\chi_{red}^2$ is selected as either narrow valley ($\Delta\chi_{red}^2 < 10$) or broad region ($\Delta\chi_{red}^2 < 100$).

### 3. FFSAS Extension & Identifiability (`sle.core.metrics`)
- **Sensitivity Score $S(p)$:** Normalized FFSAS-inspired sensitivity measuring fractional parameter impact:
  $$S_i = \frac{|\theta_i|}{\sqrt{N}} \|J_{:, i}\|_2 = \frac{|\theta_i|}{\sqrt{N}} \sqrt{H_{ii}}$$
- **Local Curvature $C(p)$:** $C_i = H_{ii} = \frac{\partial^2 \chi^2}{\partial \theta_i^2}$.
- **Identifiability Classification:** Categorizes each parameter into:
  - *Well-Identified (Stiff)*
  - *Degenerate (Compensatory Valley / Correlated)*
  - *Non-Identifiable (Sloppy / Insensitive)*
- **Answers to the 6 Core Scientific Questions:**
  1. *Is the fitted solution unique?*
  2. *Which parameters are correlated?*
  3. *Where are the flat directions?*
  4. *Are multiple minima present?*
  5. *Which parameter combinations are physically constrained?*
  6. *How many significantly different models fit the data equally well?*

### 4. Hypersurface Maps & Visualizations (`sle.visualization.plots`)
- **1D Data & Fit:** Log-log experimental curve with error bars, best-fit curve, candidate comparison curve, and weighted residuals subplot.
- **2D reduced $\chi^2$ Contour Maps:** Slice along any parameter pair $(p_x, p_y)$ with colorbar, minimum marker, and confidence boundary $\chi_{red}^2 = \chi_{red}^2_{min} + \Delta\chi_{red}^2$.
- **Correlation Matrix Heatmap:** Full Cramér-Rao parameter correlation matrix $R_{ij}$.
- **Sloppy Direction Viewer:** Eigenvalue spectrum ranking bar chart on $\log_{10}$ scale paired with eigenvector parameter participation matrix ($v_{ik}^2$).
- **Ridge/Valley Tracker:** Scatter mapping of the accepted manifold cloud.
- **Interactive Solution Cloud (UMAP):** 2D dimensionality reduction of equivalent solution configurations colored by $\chi_{red}^2$. Clicking any point displays its parameter set and immediately overlays its simulated curve on the Data tab.

### 5. Export Functionality (`sle.io.export`)
- **HDF5 Export (`.h5`):**
  - `/parameters`: names, best-fit values, standard errors
  - `/landscape`: Hessian, covariance, correlation matrix, eigenvalues, eigenvectors
  - `/manifold`: parameter_sets matrix, chi_red^2 array, 2D UMAP embeddings
- **Publication PDF Report:**
  - Built with ReportLab
  - Executive topology verdict callout box
  - Parameter statistics and FFSAS identifiability table
  - Scientific questions & answers summary
  - Embedded high-resolution figures (1D fit, correlation matrix, eigenvalues, and solution cloud)

### 6. Smart_SANS Bounded Exploration & Display Choices (`sle.core.smart_sans`)
- **Separable Nonlinear Least Squares (SNLS) & BVLS:** Decomposes models into linear (scale, background) and nonlinear parameters. Linear parameters are solved instantaneously to their exact mathematical optimum for every candidate configuration.
- **Local Minima Discovery:** Evaluates bounded parameter space to discover multiple candidate local minima, which are then explored in depth with local refinement, Hessian analysis, and eigenmodes.
- **User Display Choices:**
  - **Narrow Solution ($\Delta\chi^2 < 10$):** Near-optimal equivalent solution valley.
  - **Large Basin ($\Delta\chi^2 < 100$):** Broad basin of attraction and parameter tolerance.
- **Candidate Minima Inspector:** Interactive dropdown to overlay and compare alternative local minima directly on 1D scattering curves and residuals.

---

## 🚀 Installation & Setup

Ensure you are in the designated Conda environment:
```powershell
conda activate SLE_environment
```

Install SLE in editable mode:
```powershell
pip install -e .
```

All dependencies (`sasmodels`, `sasdata`, `bumps`, `ffsas`, `torch`, `dash`, `plotly`, `umap-learn`, `scikit-learn`, `reportlab`, `h5py`, `pytest`) are pre-configured.

---

## 💻 Quickstart Guide

### Option 1: Launch the Interactive Web Dashboard
Run the Dash application:
```powershell
python run_sle.py
```
Or with custom arguments:
```powershell
python run_sle.py --port 8050 --debug
```
Open your browser at **`http://127.0.0.1:8050`**.

#### Dashboard Features:
1. **Sidebar:** Select SAS model, choose synthetic benchmark or upload experimental data, configure parameter exploration bounds, and select tolerance choice ($\Delta\chi^2 < 10$ or $< 100$).
2. **Tab 1 (Data & Fit):** Review experimental data vs model curve and weighted residuals.
3. **Tab 2 (Landscape):** Select any parameter pair to view interactive 2D $\chi^2$ contour maps and valley projections.
4. **Tab 3 (Correlations & FFSAS):** Inspect parameter correlations, sloppy eigenmodes, and quantitative FFSAS identifiability answers.
5. **Tab 4 (Solution Cloud):** Click any point on the UMAP solution cloud to immediately inspect its parameters and overlay its scattering curve in Tab 1!
6. **Top Bar:** One-click downloads for structured **HDF5** and publication **PDF Reports**.

---

### Option 2: Python API Workflow

```python
from sle.core.evaluator import ModelEvaluator
from sle.core.sampler import LandscapeSampler
from sle.core.metrics import LandscapeMetric
from sle.visualization.plots import compute_manifold_embeddings
from sle.io.export import export_to_hdf5, export_to_pdf

# 1. Initialize Evaluator
evaluator = ModelEvaluator("sphere")

# 2. Fit and Explore Landscape
sampler = LandscapeSampler(evaluator, fit_params=["radius", "scale"])
fit_res = sampler.fit()
print(f"Best fit χ²: {fit_res.chi2_min:.3f}")

# 3. Sample the Near-Optimal Solution Manifold
samples, chi2s = sampler.sample_manifold(fit_res, delta_chi2=1.0, n_samples=2000)
valley_info = sampler.trace_ridge_valley(fit_res, delta_chi2=1.0)
print(valley_info["summary"])

# 4. FFSAS Identifiability Metrics
metric = LandscapeMetric(fit_res)
answers = metric.answer_scientific_questions()
print("Is solution unique?:", answers["is_unique"]["explanation"])

# 5. Dimension Reduction (UMAP)
embeddings = compute_manifold_embeddings(samples, method="UMAP")

# 6. Export Results
export_to_hdf5("output_landscape.h5", fit_res, embeddings=embeddings, evaluator=evaluator)
export_to_pdf("output_report.pdf", fit_res, metric, evaluator=evaluator, embeddings=embeddings)
```

---

## 🧪 Testing

Run the full automated pytest suite:
```powershell
pytest tests/ -v
```

All 14 unit and integration tests validate:
- Evaluator accuracy and batch evaluation speed across all 4 benchmark models
- Least-squares optimization, Hessian calculation, and eigendecomposition
- FFSAS sensitivity scores and curvature calculations
- Plotly figure generation (1D, 2D contours, correlation, sloppy viewer, UMAP cloud)
- HDF5 structure integrity and ReportLab PDF document compilation
- Dash application layout and callback registration
