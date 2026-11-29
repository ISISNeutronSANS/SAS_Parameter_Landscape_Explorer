# SAS Landscape Explorer (SLE) — Graphical User Interface Design Document

This document provides a comprehensive specification of the **SAS Landscape Explorer (SLE)** Graphical User Interface (GUI). It details the visual layout, user experience design, every interactive component, state management, and the reactive callback architecture.

---

## 1. Visual Layout & User Interface Architecture

The SLE GUI is designed as a modern, responsive single-page web application built with **Dash**, **Plotly**, and clean CSS styling. It follows a split-screen master-detail layout:
- **Top Navigation Bar (Header)**: Application branding, executive subtitle, and export controls.
- **Left Sidebar (Control Panel)**: Fixed-width (350px) panel housing all model, data, parameter, sampling, and display controls.
- **Main Content Area**: Dynamic dashboard featuring an Executive Summary Verdict Banner and a 4-tab analytical viewport.

```text
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│  🧭 SAS LANDSCAPE EXPLORER          χ² Hypersurface & Identifiability Framework  [Export HDF5] [Export PDF] │
├──────────────────────────────┬───────────────────────────────────────────────────────────────────┤
│ CONTROL PANEL (Sidebar)      │ MAIN ANALYTICAL DASHBOARD                                         │
│                              │ ┌───────────────────────────────────────────────────────────────┐ │
│ 1. Model Selection           │ │ 🚀 Executive Verdict Banner: Best Fit χ²=1.05 | Active Display │ │
│    [Dropdown: sphere/cyl/...]│ └───────────────────────────────────────────────────────────────┘ │
│                              │ ┌───────────────────────────────────────────────────────────────┐ │
│ 2. Data Source Selector      │ │ [📊 1D Fit & Data] [🗺️ Landscape] [🔗 Correlations] [🌌 Cloud] │ │
│    (•) Synthetic ( ) Upload  │ ├───────────────────────────────────────────────────────────────┤ │
│                              │ │                                                               │ │
│ 3. Parameters to Fit         │ │  TAB CONTENT:                                                 │ │
│    [Select All] [Clear All]  │ │   - 1D Scattering Curves + Weighted Residuals                 │ │
│    [✓] radius  [✓] scale     │ │   - Discovered Candidate Local Minima Selector                │ │
│                              │ │   - Model Parameter Uncertainty & Active Range Table          │ │
│ 4. Exploration & Display     │ │   - 2D Contour Maps & Ridge/Valley Trackers                   │ │
│    (•) Narrow (χ² < 12)      │ │   - Correlation Heatmap & Sloppy Eigenmode Viewer             │ │
│    ( ) Large Basin (χ² < 100)│ │   - 6 Core Scientific Identifiability Answers                 │ │
│    ( ) Custom Range          │ │   - Interactive UMAP Solution Cloud with Point-Click Inspect  │ │
│    [✓] Smart_SANS Exploration│ │                                                               │ │
│    Candidate Minima: [ 5 ]   │ │                                                               │ │
│    Ceiling / Δχ² / Samples   │ │                                                               │ │
│                              │ │                                                               │ │
│ 5. Action                    │ │                                                               │ │
│    [ RUN LANDSCAPE ANALYSIS ]│ │                                                               │ │
└──────────────────────────────┴─┴───────────────────────────────────────────────────────────────┴─┘
```

---

## 2. Element-by-Element Specification

### 2.1 Top Navigation Bar (Header)
Located at the top of the viewport (`#0f172a` slate background, white text).

| Element | Component ID | Type | Purpose & Interaction |
|---|---|---|---|
| **Branding Title** | N/A | `html.H1` | Displays `🧭 SAS LANDSCAPE EXPLORER` with primary system identity. |
| **Subtitle** | N/A | `html.P` | Explains scope: *χ² Hypersurface, Identifiability & Solution Manifold Exploration for SAS*. |
| **Export HDF5 Button** | `btn-export-h5` | `html.Button` | Triggers serialization of fit parameters, Hessian, covariance, manifold samples, and UMAP embeddings to a structured `.h5` file and prompts download. |
| **Export PDF Button** | `btn-export-pdf` | `html.Button` | Generates a publication-grade PDF report (via ReportLab) with embedded figures, parameter tables, and scientific Q&A. |
| **Download H5 Pipe** | `download-h5` | `dcc.Download` | Hidden Dash download handler for HDF5 export. |
| **Download PDF Pipe** | `download-pdf` | `dcc.Download` | Hidden Dash download handler for PDF export. |
| **Session Store** | `session-id` | `dcc.Store` | Holds unique session UUID to isolate user cache in multi-tab workflows. |
| **Candidate Store** | `selected-candidate-store` | `dcc.Store` | Holds parameter dictionary of any point clicked in the cloud or selected in candidate minima. |

---

### 2.2 Left Sidebar (Control Panel)
Houses interactive settings inside a scrollable card container (`#f8fafc` background, `#e2e8f0` border).

#### A. SAS Model Selection
- **Header**: `Model Selection`
- **Dropdown (`model-dropdown`)**:
  - Options: `sphere` (Sphere), `cylinder` (Cylinder), `ellipsoid` (Ellipsoid), `core_shell_sphere` (Core-Shell Sphere).
  - Default: `sphere`.
  - Behavior: Changing the model immediately re-inspects available 1D parameters, updates the parameter checklist, resets session cache, and runs an initial evaluation.

#### B. Data Source Selector
- **Radio Buttons (`data-source-radio`)**:
  - Options:
    1. `synthetic`: "Synthetic Benchmark" (generates realistic model curve with Gaussian/Poisson noise).
    2. `upload`: "Upload SAS Data File" (reveals drag-and-drop upload container).
    3. `example`: "Load Example Dataset" (reveals dropdown of bundled benchmark datasets).
  - Default: `synthetic`.
- **File Upload Container (`upload-container`)**:
  - **Upload Component (`upload-data`)**: Drag-and-drop file target accepting `.dat`, `.csv`, `.txt`, `.pdh`. Max size: 10MB.
  - **File Status (`upload-filename`)**: Displays loaded filename, parsed point count, or parser errors.
- **Example Data Container (`example-container`)**:
  - **Dropdown (`example-data-dropdown`)**: Scans `ffsas/examples/` and local test directories for experimental data (e.g. `09319_filtered.dat`, Ludox standards).
- **Active Experiment Badge (`active-experiment-label`)**:
  - Displays current data label and point count (e.g., `Synthetic SPHERE Benchmark (100 pts)`).

#### C. Model Parameters to Fit
- **Action Buttons**:
  - `btn-select-all-params`: Checks all free parameters for fitting.
  - `btn-clear-all-params`: Clears all checkboxes to let users fit a single parameter.
- **Checklist (`params-checklist`)**:
  - Dynamically populated based on active SAS kernel.
  - Examples for `sphere`: `radius`, `scale`, `background`, `sld`, `sld_solvent`.
  - Checkboxes determine which parameters are actively varied in optimization and manifold sampling. Unchecked parameters are automatically fixed at their default values and displayed in the summary table as "Fixed (Unticked)".

#### D. Landscape Exploration & Display Choices
- **Solution Display Choice (`solution-display-choice`)**:
  - Radio items giving the user explicit control over which solution family is displayed:
    1. **`narrow`**: "Narrow Solution (χ² < 12)" — near-optimal solution valley.
    2. **`basin`**: "Large Basin (χ² < 100)" — broad basin of attraction showing full parameter tolerance.
    3. **`custom`**: "Freely Selectable Range" — reveals custom min/max $\chi^2$ numeric inputs.
  - Default: `narrow`.
  - Behavior: Selecting a choice updates the solution cloud, 2D ridge tracker, summary intervals, and verdict badges interactively **without** re-fitting.
- **Custom Range Inputs (`custom-range-container`)**:
  - Hidden unless `custom` is chosen.
  - `custom-chi2-min`: Numeric input for lower $\chi^2$ bound (default: 0.0).
  - `custom-chi2-max`: Numeric input for upper $\chi^2$ bound (default: 25.0).
- **Smart_SANS Bounded Exploration (`smart-sans-check`)**:
  - Checkbox: "Smart_SANS Exploration (Find candidate minima)".
  - Default: Checked (`["smart_sans"]`).
  - Enables Separable Nonlinear Least Squares (SNLS) + BVLS bounded exploration to discover distinct candidate local minima before local gradient descent.
- **Candidate Local Minima Slider (`candidates-slider`)**:
  - Range: 1 to 10 (default: 5).
  - Slider label (`candidates-slider-label`): Reflects active candidate count.
- **Manifold Target Acceptance Ceiling (`target-chi2-dropdown`)**:
  - Options: `12` (Near-Optimal $\chi^2 \le 12.0$), `100` (Broad Basin $\chi^2 \le 100.0$), `delta` (Relative $\chi^2 \le \chi^2_{\min} + \Delta\chi^2$).
- **Global Basin Search Checkbox (`global-search-check`)**:
  - Legacy/fallback flag to ensure backward compatibility with earlier versions.
- **Manifold Tolerance Slider (`delta-chi2-slider`)**:
  - Range: 0.1 to 20.0 (default: 1.0).
  - Dynamic display label (`delta-chi2-label`).
- **Samples Count Slider (`samples-slider`)**:
  - Range: 500 to 5000 (default: 2500, step: 500).
  - Dynamic display label (`samples-count-label`).

#### E. Primary Execution Trigger
- **Action Button (`btn-run-analysis`)**:
  - Styling: Prominent blue call-to-action (`#2563eb`, hover `#1d4ed8`, bold white text).
  - Triggers deep two-stage Smart_SANS bounded exploration, candidate refinement, Hessian eigendecomposition, manifold sampling, and FFSAS identifiability analysis.

---

### 2.3 Main Analytical Viewport

#### Executive Summary Verdict Banner (`verdict-banner`)
Styled alert container (`#eff6ff` background, `#bfdbfe` border) displaying the topological summary:
- Status message (`status-output`).
- Best Fit $\chi^2_{\min}$, points under $\chi^2 \le 12$, points under $\chi^2 \le 100$.
- Active Display Choice badge (`range_label`) and number of matching points.
- Verbal verdict text (`verdict-text`).

#### Navigation Tabs (`main-tabs`)
Four responsive tabs:
1. `tab-data`: **📊 1D Fit & Data**
2. `tab-landscape`: **🗺️ Landscape (2D)**
3. `tab-correlations`: **🔗 Correlations & FFSAS**
4. `tab-manifold`: **🌌 Solution Cloud (UMAP)**

---

### 2.4 Tab 1: 1D Fit & Data (`tab-data`)

1. **Experiment Banner**:
   - Displays dataset name, total data points, $q$-range $[q_{\min}, q_{\max}]$ in Å$^{-1}$.
   - Metrics badges: Reduced $\chi^2_{\min}$ (green), points $\le 12$ (blue), points $\le 100$ (gold), active display choice (purple).
2. **Main 1D Graph (`plot_data_and_fit`)**:
   - **Subplot 1 (Top, 75% height)**:
     - Experimental data: Points with error bars ($I \pm \sigma$).
     - Global Best Fit: Smooth green line representing minimum $\chi^2$.
     - Candidate Model Overlay: Dashed orange curve representing any clicked cloud point or candidate minimum.
     - Log-log axes with scientific tick notation.
   - **Subplot 2 (Bottom, 25% height)**:
     - Weighted residuals: $(I_{\text{exp}} - I_{\text{fit}}) / \sigma$.
     - Reference zero line and $\pm 2\sigma$ tolerance envelope.
3. **🔍 Discovered Candidate Local Minima Card**:
   - Rendered when Smart_SANS bounded exploration identifies candidates.
   - **Candidate Dropdown (`candidate-minima-dropdown`)**:
     - Lists all discovered candidate local minima: e.g., `Candidate #1: χ² = 1.05 (Global Best)`, `Candidate #2: χ² = 8.42 (Local Min)`.
     - Selecting a candidate immediately overlays its curve and residuals on the 1D graph.
   - **Candidate Parameter Details (`candidate-details-text`)**:
     - Displays parameter values of the active candidate.
4. **Model Parameters Summary Table (`best_fit_card`)**:
   - Headers:
     - `Parameter`: Parameter symbol.
     - `Best Fit Value`: Optimal value $\theta^*$.
     - `Error (1σ)`: Asymptotic standard error from covariance matrix.
     - `Near-Optimal Valley (χ² ≤ 12)`: Span $[p_{\min}, p_{\max}]$ where $\chi^2 \le 12$.
     - `Plausible Basin (χ² ≤ 100)`: Span $[p_{\min}, p_{\max}]$ where $\chi^2 \le 100$.
     - `Active Choice Span`: Dynamically displays $[p_{\min}, p_{\max}]$ for the currently selected display choice.
     - `Sensitivity S(p)`: FFSAS sensitivity score (0.0 to 1.0).
     - `Status`: Colored pill badge (`Well-Identified`, `Degenerate Valley`, `Sloppy / Insensitive`).
   - Fixed parameters (unticked by user) are explicitly listed in muted rows showing `"Fixed at <value>"`.
5. **Candidate from Manifold Info Card (`candidate_info`)**:
   - Displays parameters and $\chi^2$ of the point clicked in Tab 4.

---

### 2.5 Tab 2: Landscape (2D Hypersurface Maps) (`tab-landscape`)

1. **Status & Parameter Selectors**:
   - Summary badge showing active display range and point count.
   - Dropdown `landscape-param-x`: Selects parameter for X axis.
   - Dropdown `landscape-param-y`: Selects parameter for Y axis.
2. **2D $\chi^2$ Contour Map (`contour-graph`)**:
   - Regular grid evaluation centered around best-fit values $(p_x^*, p_y^*)$.
   - Filled contour plot colored by $\chi^2$.
   - Red star marker at $(p_x^*, p_y^*)$.
   - White dashed contour line marking confidence boundary $\chi^2 = \chi^2_{\min} + \Delta\chi^2$.
3. **2D Ridge/Valley Tracker (`ridge-graph`)**:
   - Scatter plot of accepted manifold samples projected onto $(p_x, p_y)$.
   - Points filtered dynamically to match the active display choice (Narrow, Large Basin, or Custom).
   - Points colored by $\chi^2$ (Viridis scale).
   - Red star marker for global best fit.
   - **Diamond markers (`Candidate Local Minima`)**: Discovered candidate minima plotted with hover details.

---

### 2.6 Tab 3: Correlations & FFSAS Assessment (`tab-correlations`)

1. **Correlation Matrix Heatmap**:
   - Cramér-Rao correlation coefficients $R_{ij} = C_{ij} / \sqrt{C_{ii} C_{jj}}$.
   - Colorscale: `RdBu_r` (-1.0 blue, 0.0 white, +1.0 red).
   - Text annotations displaying numerical correlation values in each cell.
2. **Sloppy Direction Viewer**:
   - Dual-subplot visualization:
     - Top: Bar chart of eigenvalues $\lambda_k$ on $\log_{10}$ scale, ordered stiffest to sloppiest. Red dashed threshold at $1\%$ of $\lambda_{\max}$.
     - Bottom: Participation matrix heatmap showing squared eigenvector loadings $v_{ik}^2$, identifying which parameters compose each eigenmode.
3. **FFSAS Identifiability & Sensitivity Metrics Table**:
   - Tabular summary of dimensionless local curvatures $C(p)$, sensitivity scores $S(p)$, and identifiability classifications.
4. **Scientific Landscape Assessment (6 Core Questions)**:
   - Dedicated Q&A cards addressing the fundamental topological questions:
     1. *Is the fitted solution unique?*
     2. *Which parameters are correlated?*
     3. *Where are the flat / sloppy directions?*
     4. *Are multiple minima present?* (Reports empirical candidate minima from Smart_SANS bounded exploration).
     5. *Which combinations are physically constrained?* (Stiff eigenmode loadings).
     6. *How many significantly different models fit equally well?* (Manifold volume and span).

---

### 2.7 Tab 4: Solution Cloud / Manifold (`tab-manifold`)

1. **Status Banner**:
   - Displays number of points matching the active solution choice (e.g. `Showing 1,420 / 2,500 solutions matching Narrow Solution (χ² < 12)`).
   - Instructions for point-click interaction.
2. **Interactive 2D Solution Cloud (`solution-cloud-graph`)**:
   - Non-linear dimensional reduction (**UMAP**, fallback to **PCA**) projecting high-dimensional parameter configurations into 2D space.
   - Points colored by $\chi^2$ (Plasma scale).
   - Filtered dynamically to the active display choice.
   - Hover card: Shows Point #, $\chi^2$, and parameter values.
   - Customdata index: Enables instant point-click loading.
3. **Selected Point Detail Card (`cloud-click-details`)**:
   - Revealed upon clicking any point in the cloud.
   - Shows point index, $\chi^2$, parameter pills, and confirmation that the curve is overlaid in Tab 1.

---

## 3. Reactive Callback Graph

The GUI uses a reactive unidirectional data flow:

```text
[User Inputs / Upload / Dropdown]
             │
             ▼
    manage_experiment_and_fitting() ──► Updates SESSION_CACHE[session_id]
             │                          - evaluator
             │                          - fit_result
             │                          - samples, chi2s, embs
             │                          - candidate_minima
             │
             ├─────────────────────────────────────────────────┐
             ▼                                                 ▼
    render_tab_content()                           update_landscape_graphs()
      (Listens to tab, status,                       (Listens to px, py,
       display_choice, custom_min/max,                display_choice, custom_min/max)
       candidate_store)                                        │
             │                                                 ▼
             ├─► Tab 1: 1D Graph + Summary Table     Contour & Ridge Graphs
             ├─► Tab 2: 2D Viewport Layout
             ├─► Tab 3: Correlation & Q&A Cards
             └─► Tab 4: UMAP Solution Cloud
                               ▲
                               │
    on_cloud_point_clicked() ──┤
    on_candidate_selected()  ──┘
```

---

## 4. Accessibility, Responsiveness & Design Principles

- **Typography**: Clean system sans-serif font stack (`system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial`).
- **Color Palette**:
  - Slate Dark (`#0f172a`): Headers and high-contrast text.
  - Primary Blue (`#2563eb`): Primary buttons, active tabs, narrow solution badges.
  - Emerald Green (`#059669`, `#15803d`): Best fit indicators, well-identified parameters.
  - Amber Gold (`#d97706`, `#f59e0b`): Large basin indicators, candidate local minima markers.
  - Purple (`#7e22ce`): Freely selectable range indicators and selected spans.
- **Safety & Error Handling**:
  - Corrupt or unparseable data files produce a non-crashing red error banner while preserving cached model states.
  - Empty or singular Hessians gracefully fall back to diagonal or pseudo-inverse estimates.
