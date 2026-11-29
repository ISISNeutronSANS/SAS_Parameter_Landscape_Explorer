# Smart_SANS Bounded Landscape Exploration & Solution Display Guide

This document describes the integration of **Smart_SANS_parameter** with **SAS Landscape Explorer (SLE)**, the two-stage landscape exploration workflow for discovering candidate local minima, and how to use the interactive display choices (Narrow Solution $\chi^2 < 12$, Large Basin $\chi^2 < 100$, or Freely Selectable Custom Range).

---

## 1. Overview & Theoretical Rationale

In Small-Angle Scattering (SAS) data analysis, non-linear least-squares optimization often struggles due to:
1. **Dimensionality & Scale Mismatch**: Randomly sampling parameter space frequently pairs reasonable physical shapes (radii, lengths) with mismatched scale or background parameters, yielding astronomical $\chi^2$ values ($>10^6$) and missing valid basins.
2. **Multimodality & Local Minima**: Scattering curves can exhibit multiple distinct structural interpretations (e.g., core-shell vs. cylinder, Babinet contrast inversions, harmonic oscillations) that fit data within acceptable tolerances.
3. **Valley Degeneracies**: Broad valleys of equivalent solutions exist along sloppy parameter directions.

### The Solution: Separable Nonlinear Least Squares (SNLS) & BVLS
Any SAS model can be separated into **linear parameters** $\mathbf{c}$ (scale, component amplitudes, background) and **nonlinear parameters** $\boldsymbol{\theta}_{\text{nl}}$ (radii, lengths, thickness, SLDs):

$$I(q; \boldsymbol{\theta}_{\text{nl}}, \mathbf{c}) = \sum_{k=1}^P c_k b_k(q; \boldsymbol{\theta}_{\text{nl}}) + c_{\text{bkg}}$$

For any given candidate of nonlinear parameters $\boldsymbol{\theta}_{\text{nl}}$, the linear parameters $\mathbf{c}$ are solved **instantaneously and optimally** using Bounded Variable Least Squares (BVLS):

$$\min_{\mathbf{c} \ge 0} \left\| \mathbf{W} \left( \mathbf{I}_{\text{exp}} - \mathbf{B}(q; \boldsymbol{\theta}_{\text{nl}}) \mathbf{c} \right) \right\|_2^2$$

This reduces the search space dimensionality to only the nonlinear parameters, enabling rapid evaluation of thousands of configurations in seconds with guaranteed optimal scale and background.

---

## 2. Two-Stage Exploration Workflow

```text
[ Experimental Data (q, I, dI) ]
             │
             ▼
┌────────────────────────────────────────────────────────┐
│ STAGE 1: Smart_SANS Bounded Landscape Exploration       │
│  • Introspect linear vs. nonlinear parameters          │
│  • Bounded grid scan & quasi-random sampling           │
│  • Instantaneous BVLS solution for (scale, bkg)        │
│  • Parabolic valley-floor refinement                   │
│  • Spatial clustering to find candidate local minima   │
└────────────────────────────────────────────────────────┘
             │
             ▼  [ Distinct Candidate Minima ]
┌────────────────────────────────────────────────────────┐
│ STAGE 2: Deep Exploration with Existing Framework      │
│  • Local least-squares refinement (least_squares)      │
│  • Basin deduplication & multimodality classification  │
│  • Hessian H = J^T J & Eigendecomposition (H = V Λ V^T)│
│  • Stiff vs. Sloppy direction identification           │
│  • Deep manifold sampling (target χ² < 12 & χ² < 100)  │
│  • Ridge & valley tracing                              │
└────────────────────────────────────────────────────────┘
             │
             ▼
┌────────────────────────────────────────────────────────┐
│ USER DISPLAY CHOICES & VISUALIZATION                   │
│  • Choice 1: Narrow Solution (χ² < 12)                 │
│  • Choice 2: Large Basin (χ² < 100)                    │
│  • Choice 3: Freely Selectable Custom Range [min, max] │
│  • Candidate Local Minima comparison on 1D fit plot    │
│  • UMAP/PCA solution cloud & 2D valley tracker updates │
└────────────────────────────────────────────────────────┘
```

---

## 3. Candidate Local Minima Identification

From the bounded exploration, candidate local minima are isolated using:
1. **Valley Floor Detection**: 1D physical dimension scanning detects points where $\chi^2_i < \chi^2_{i-1}$ and $\chi^2_i < \chi^2_{i+1}$.
2. **Stable Parabolic Interpolation**: Valley minima are refined with symmetric parabolic steps along the local valley floor:
   $$x^* = x_2 - \frac{\Delta x}{2} \left( \frac{\chi^2_3 - \chi^2_1}{\chi^2_3 - 2\chi^2_2 + \chi^2_1} \right)$$
3. **Normalized Parameter Space Clustering**: To avoid clustering redundant points in the same basin, candidates must be separated by a minimum normalized Euclidean distance $\delta_{\min}$ (default: 10–12% across parameter bounds):
   $$d(\boldsymbol{\theta}^{(a)}, \boldsymbol{\theta}^{(b)}) = \sqrt{\frac{1}{D}\sum_{j=1}^D \left(\frac{\theta_j^{(a)} - \theta_j^{(b)}}{\theta_{j,\text{max}} - \theta_{j,\text{min}}}\right)^2} \ge \delta_{\min}$$
4. **Scientific Question 4 Enriched**: In `LandscapeMetric.answer_scientific_questions()`, Question 4 (*"Are multiple minima present?"*) directly reports the distinct local minima discovered during the bounded exploration, their refined $\chi^2$, and parameter values.

---

## 4. User Display Choices

The framework provides three explicit, interactive display choices:

| Display Choice | $\chi^2_{\text{red}}$ Range | Physical & Statistical Meaning |
|---|---|---|
| **Narrow Solution** | $\chi^2 < 12.0$ | The family of near-optimal solutions providing an excellent fit to experimental data. |
| **Large Basin** | $\chi^2 < 100.0$ | The broad basin of attraction showing parameter tolerances and flat valley extents. |
| **Freely Selectable Range** | $[\chi^2_{\min}, \chi^2_{\max}]$ | User-defined interval (e.g., $[1.0, 25.0]$) to inspect arbitrary landscape slices. |

### Dynamic Synchronization Across Views
Selecting a display choice dynamically updates:
- **1D Data & Fit Tab**:
  - Executive status badge shows active choice label and accepted point count.
  - Parameter Summary Table updates the **Active Choice Span** column ($[p_{\min}, p_{\max}]$) to reflect the exact bounds spanned by solutions in the selected range.
  - Discovered Candidate Local Minima dropdown allows comparing alternative solutions directly on the 1D scattering plot with weighted residuals.
- **Landscape Tab**:
  - Ridge/Valley Tracker plot filters accepted manifold points to the active range and plots discovered local minima with diamond markers.
- **Manifold Tab**:
  - Interactive Solution Cloud (UMAP / PCA) filters displayed points to the selected choice with point-count badges.

---

## 5. How to Use

### A. Via the Graphical Web Interface (Dash UI)

1. **Activate the Environment and Start SLE**:
   ```bash
   conda activate SAS_Landscape_Explorer
   python run_sle.py
   ```
   Open your browser at `http://127.0.0.1:8050`.

2. **Configure Smart_SANS Exploration**:
   - In the sidebar under **Landscape Exploration & Display Choices**:
     - Keep **Smart_SANS Exploration (Find candidate minima)** checked.
     - Adjust the **Candidate Local Minima** slider (1 to 10, default: 5).
     - Select your desired **Solution Display Choice**:
       - `Narrow Solution (χ² < 12)`
       - `Large Basin (χ² < 100)`
       - `Freely Selectable Range` (reveals Min $\chi^2$ and Max $\chi^2$ inputs).
   - Click **Run Landscape Analysis**.

3. **Inspect Discovered Local Minima**:
   - On the **Data & Fit** tab, look at the **🔍 Discovered Candidate Local Minima** dropdown.
   - Select any candidate (e.g., `Candidate #2: χ² = 8.42`).
   - The selected candidate's curve and weighted residuals immediately overlay on the 1D plot alongside the experimental data and global best fit.

4. **Explore the Manifold & Solution Cloud**:
   - Switch between **Narrow Solution** and **Large Basin** in the sidebar.
   - On the **Manifold** tab, the UMAP cloud dynamically isolates the selected solution family.
   - Click any point in the cloud to load its exact parameters and overlay its curve.

---

### B. Programmatically via Python API

```python
import numpy as np
from sle.core.evaluator import ModelEvaluator
from sle.core.sampler import LandscapeSampler
from sle.core.metrics import LandscapeMetric
from sle.visualization.plots import plot_ridge_valley, plot_solution_cloud

# 1. Initialize ModelEvaluator with model and experimental/synthetic data
ev = ModelEvaluator("sphere")

# 2. Initialize LandscapeSampler with parameters to fit
sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])

# 3. Run Stage 1: Smart_SANS bounded exploration
candidates, samples_raw, chi2_raw, best_p = sampler.smart_bounded_exploration(
    n_samples=500,
    n_candidates=4,
    min_separation=0.10,
    target_chi2=100.0,
)

print(f"Discovered {len(candidates)} candidate local minima:")
for cand in candidates:
    print(f"  Candidate #{cand['candidate_id']}: χ²={cand['chi2']:.2f}, params={cand['params']}")

# 4. Run Stage 2: Deep exploration and refinement
fit_res = sampler.explore_and_fit(
    n_samples=500,
    n_candidates=4,
    target_chi2=100.0,
    n_manifold_samples=1000,
)

print(f"Global Best Fit: χ² = {fit_res.chi2_min:.4f}")

# 5. Filter solutions by user display choice
# Choice 1: Narrow Solution (χ² < 12)
narrow_samples, narrow_chi2 = fit_res.get_solutions_in_range(0.0, 12.0)
narrow_ranges = fit_res.get_param_ranges_for_range(0.0, 12.0)
print("Narrow solution radius span:", narrow_ranges["radius"])

# Choice 2: Large Basin (χ² < 100)
basin_samples, basin_chi2 = fit_res.get_solutions_in_range(0.0, 100.0)
basin_ranges = fit_res.get_param_ranges_for_range(0.0, 100.0)
print("Large basin radius span:", basin_ranges["radius"])

# Choice 3: Custom Range (e.g., [2.0, 25.0])
custom_samples, custom_chi2 = fit_res.get_solutions_in_range(2.0, 25.0)

# 6. FFSAS Identifiability and Scientific Assessment
metric = LandscapeMetric(fit_res)
answers = metric.answer_scientific_questions()
print("\nQuestion 4 (Multiple Minima):")
print(answers["multiple_minima"]["explanation"])

# 7. Generate plots with candidate minima overlays
fig_ridge = plot_ridge_valley(
    fit_res.manifold_samples,
    fit_res.param_names,
    "radius",
    "scale",
    fit_res.params,
    fit_res.manifold_chi2,
    candidate_minima=fit_res.candidate_minima,
    display_title="Ridge Tracker: Narrow Solution (χ² < 12)",
)
```

---

## 6. Summary of Modified & Created Files

| File | Type | Description |
|---|---|---|
| `Smart_SANS_parameter/sas_starting_guess.py` | Modified | Added `load_kernel_safe`, updated `construct_basis_matrix`, added `explore_bounded_landscape` with SNLS, BVLS, and valley detection. |
| `Smart_SANS_parameter/__init__.py` | New | Packaged `Smart_SANS_parameter` as an importable module. |
| `Smart_SANS_parameter/test_sas_starting_guess.py` | Modified | Added tests for `explore_bounded_landscape` and path-safe imports. |
| `sle/core/smart_sans.py` | New | Integration bridge between `Smart_SANS_parameter` and `sle`. |
| `sle/core/sampler.py` | Modified | Added `smart_bounded_exploration`, `explore_and_fit`, `candidate_minima` tracking, and `get_solutions_in_range` / `get_param_ranges_for_range` methods on `FitResult`. |
| `sle/core/metrics.py` | Modified | Enriched Scientific Question 4 with candidate local minima reporting. |
| `sle/visualization/plots.py` | Modified | Added candidate local minima markers and custom display titles to `plot_ridge_valley` and `plot_solution_cloud`. |
| `sle/interface/app.py` | Modified | Added Solution Display Choice radio selector (Narrow, Basin, Custom), custom range inputs, candidate dropdown, and dynamic view filtering. |
| `tests/test_smart_sans_integration.py` | New | 5 integration tests verifying exploration, refinement, range filtering, and visualization. |
| `pyproject.toml` | Modified | Included `Smart_SANS_parameter*` in setuptools packages. |
