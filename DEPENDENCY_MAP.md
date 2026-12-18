# Dependency Map: SAS Landscape Explorer (SLE)

This document provides a comprehensive mapping of all internal, external, test, and system-level dependencies for the SAS Landscape Explorer (SLE) framework.

---

## 1. External Python Dependencies

### 1.1 Declared Runtime Dependencies (`pyproject.toml`)

| Package Name | Purpose in SLE | Direct Modules Importing | Version Constraints / Status |
| :--- | :--- | :--- | :--- |
| **`numpy`** | Multi-dimensional array processing, linear algebra, vectorization | `sle.core.*`, `sle.visualization.*`, `sle.io.*`, `sle.interface.*` | Direct requirement, unconstrained in `pyproject.toml` |
| **`scipy`** | Non-linear optimization (`least_squares`), linear BVLS (`lsq_linear`), SVD / pseudo-inverse | `sle.core.sampler`, `sle.core.smart_sans`, `sle.core.evaluator` | Direct requirement (`scipy.optimize`, `scipy.linalg`) |
| **`matplotlib`** | Static figure generation for embedding in PDF reports | `sle.io.export` | Non-interactive backend (`Agg`) enforced |
| **`plotly`** | Interactive figure generation (1D fits, 2D contours, eigenmodes, clouds) | `sle.visualization.plots`, `sle.interface.app` | Required for Dash graph rendering |
| **`dash`** | Reactive single-page web GUI framework | `sle.interface.app` | Required for GUI |
| **`scikit-learn`** | PCA dimensionality reduction fallback and data scaling (`StandardScaler`) | `sle.visualization.plots` | Direct requirement |
| **`umap-learn`** | UMAP non-linear manifold projection for interactive solution cloud | `sle.visualization.plots` | Optional fallback to PCA if missing |
| **`h5py`** | Structured HDF5 dataset creation and serialization | `sle.io.export` | Required for `/parameters`, `/landscape`, `/manifold` |
| **`reportlab`** | Multi-page publication-grade PDF report document generator | `sle.io.export` | Required for PDF report compilation |

### 1.2 Undeclared Direct Runtime Dependencies (CRITICAL DEFICIENCY)

The following packages are directly imported by SLE production modules but are **omitted from `[project.dependencies]` in `pyproject.toml`**:

| Package Name | Imported By | Critical Functions Used | Consequence of Omission |
| :--- | :--- | :--- | :--- |
| **`sasmodels`** | `sle.core.evaluator`<br>`sle.core.smart_sans` | `load_model`, `DirectModel`, `Data1D`, `empty_data1D` | **FATAL**: `pip install .` in a clean Python environment cannot run model evaluations or launch the app. |
| **`sasdata`** | `sle.core.evaluator` | `sasdata.dataloader.loader.Loader` | **HIGH**: Experimental ASCII/XML/Nexus SAS data loader cannot be invoked (falls back to basic ASCII parser). |

> **Audit Recommendation**: Immediately update `pyproject.toml` to declare `sasmodels` as a mandatory dependency and `sasdata` as an optional or recommended dependency.

### 1.3 Test Dependencies

| Package Name | Purpose | Location Declared |
| :--- | :--- | :--- |
| **`pytest`** | Test execution framework | `[project.optional-dependencies.test]` |
| **`pytest-cov`** | Test coverage reporting | Present in test environment |
| **`pytest-mock`** | Mocking for interface and unit tests | Present in test environment |

---

## 2. Internal Component Dependency Graph

```
                              ┌───────────────────┐
                              │    run_sle.py     │
                              │   (CLI Launcher)  │
                              └─────────┬─────────┘
                                        │ imports
                                        ▼
                              ┌───────────────────┐
                              │ sle.interface.app │
                              └─────────┬─────────┘
                                        │
             ┌──────────────────────────┼─────────────────────────┐
             │                          │                         │
             ▼                          ▼                         ▼
   ┌───────────────────┐      ┌───────────────────┐     ┌───────────────────┐
   │ sle.visualization │      │     sle.core      │     │   sle.io.export   │
   │      .plots       │      │  (evaluator,      │     │ (HDF5 & PDF)      │
   │                   │      │   sampler,        │     │                   │
   │                   │      │   metrics,        │     │                   │
   │                   │      │   smart_sans)     │     │                   │
   └─────────┬─────────┘      └─────────┬─────────┘     └─────────┬─────────┘
             │                          │                         │
             │                          ▼                         │
             │                 ┌─────────────────┐                │
             └────────────────►│    sasmodels    │◄───────────────┘
                               │  (External C/   │
                               │  OpenCL Kernels)│
                               └─────────────────┘
```

### Module Coupling Matrix

| Calling Module | `evaluator` | `sampler` | `smart_sans` | `metrics` | `plots` | `export` | `app` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`sle.core.evaluator`** | — | — | — | — | — | — | — |
| **`sle.core.smart_sans`**| — | — | — | — | — | — | — |
| **`sle.core.sampler`**   | **Direct** | — | **Direct** | — | — | — | — |
| **`sle.core.metrics`**   | — | **Direct** (`FitResult`) | — | — | — | — | — |
| **`sle.visualization.plots`** | — | — | — | — | — | — | — |
| **`sle.io.export`**      | Optional | **Direct** (`FitResult`) | — | **Direct** (`LandscapeMetric`) | — | — | — |
| **`sle.interface.app`**  | **Direct** | **Direct** | **Direct** | **Direct** | **Direct** | **Direct** | — |

- **Coupling Note**: `sle.core.evaluator` and `sle.core.smart_sans` are leaf modules within `sle`, depending only on external scientific libraries (`numpy`, `scipy`, `sasmodels`).
- `sle.core.sampler` acts as the orchestrator uniting `evaluator` and `smart_sans`.
- `sle.core.metrics` consumes `FitResult` without executing evaluations.
- `sle.visualization.plots` is completely decoupled from `sle.core` classes (accepts raw arrays and dictionaries).
- `sle.io.export` depends on `FitResult` and `LandscapeMetric`.

---

## 3. Platform & Execution Constraints

1. **Operating System Portability**:
   - Primary test environment: Windows 11 (win32), Python 3.14.6.
   - Multiprocessing Pickling: Windows requires process entry points and chunk workers to be top-level functions defined at module scope (`sle.core.evaluator._eval_chunk_worker`).
2. **Matplotlib Headless Server Operation**:
   - When running under web servers or background CLI processes, interactive GUI backends cause process crashes. `sle.io.export` explicitly calls `matplotlib.use("Agg")` prior to importing `pyplot`.
3. **Line Ending Discrepancies**:
   - Git repository working copy on Windows uses CRLF endings whereas repository commits use LF endings. This creates working-tree modifications across 31 files unless `.gitattributes` or `core.autocrlf` is configured.
4. **C Compiler / OpenCL Acceleration**:
   - `sasmodels` optionally utilizes OpenCL or local C compilers (`gcc`, `clang`, `msvc`) to compile scattering kernels. When no compiler or OpenCL device is present, `sasmodels` falls back to pure Python / ctypes execution. SLE is compatible with both.
