"""
Comprehensive Test Suite for SAS Landscape Explorer (SLE).
Exhaustively tests all core modules, edge cases, algorithms, and interface behaviors:
1. Evaluator: parsing, cleaning, synthetic generation, vectorized batch evaluation.
2. Smart_SANS: SNLS decomposition, BVLS solver, 1D valley detection, parabolic floor refinement, fallback engine.
3. Sampler: Hessian estimation, eigendecomposition, stiff/sloppy classification, manifold walks, range filtering.
4. Metrics: Sensitivity scores S(p), local curvature C(p), 6 scientific questions, classification logic.
5. Plots: 1D fit/residuals, 2D contours, correlation heatmaps, sloppy mode viewer, ridge tracker, UMAP/PCA cloud.
6. Export: Full HDF5 structure validation, PDF report creation with ReportLab.
7. Interface: Layout components, reactive callbacks, display choice toggles, candidate selection, export triggers.
"""

import os
import tempfile
from pathlib import Path
import h5py
import numpy as np
import pytest
import plotly.graph_objects as go

from sle.core.evaluator import ModelEvaluator, prepare_sas_data
from sle.core.smart_sans import (
    inspect_model_parameters,
    construct_basis_matrix,
    solve_bvls,
    explore_bounded_landscape,
    load_kernel_safe,
    extract_fingerprint,
)
from sle.core.sampler import LandscapeSampler, FitResult
from sle.core.metrics import LandscapeMetric
from sle.visualization.plots import (
    plot_data_and_fit,
    plot_chi2_contour,
    plot_correlation_matrix,
    plot_sloppy_directions,
    plot_ridge_valley,
    plot_solution_cloud,
    compute_manifold_embeddings,
)
from sle.io.export import export_to_hdf5, export_to_pdf
from sle.interface.app import parse_uploaded_data, create_app, SESSION_CACHE


# ============================================================================
# 1. EVALUATOR TESTS (Edge Cases, Parsing, Batch Loss)
# ============================================================================

def test_evaluator_two_column_data(tmp_path):
    """Verify that 2-column data without uncertainty auto-generates 5% errors."""
    data_file = tmp_path / "two_col.dat"
    q_vals = np.logspace(-3, -1, 30)
    I_vals = 100.0 / (1.0 + (q_vals * 50.0) ** 4)
    data_arr = np.column_stack([q_vals, I_vals])
    np.savetxt(str(data_file), data_arr, header="q I")

    data_obj = prepare_sas_data(str(data_file))
    assert len(data_obj.x) == 30
    assert len(data_obj.y) == 30
    assert len(data_obj.dy) == 30
    np.testing.assert_allclose(data_obj.dy, 0.05 * data_obj.y, rtol=1e-5)


def test_evaluator_comment_and_invalid_row_handling(tmp_path):
    """Verify parser filters out comments, negative q, and zero/NaN intensities."""
    data_file = tmp_path / "messy.dat"
    content = (
        "# Header line\n"
        "// Another comment\n"
        "0.001 1000.0 50.0\n"
        "-0.002 900.0 45.0\n"  # negative q -> should be skipped
        "0.003 -10.0 1.0\n"     # negative I -> should be skipped
        "0.004 NaN 2.0\n"       # NaN I -> should be skipped
        "0.005 500.0 0.0\n"     # zero dy -> should be replaced with 5%
        "0.006 400.0 20.0\n"
    )
    data_file.write_text(content)

    data_obj = prepare_sas_data(str(data_file))
    assert len(data_obj.x) == 4
    assert data_obj.x[0] == 0.001
    assert data_obj.x[2] == 0.005
    assert data_obj.x[3] == 0.006
    assert data_obj.dy[2] == 0.05 * 500.0


def test_evaluator_batch_evaluate_vectorization():
    """Verify evaluate_batch processes multi-parameter vectors accurately."""
    ev = ModelEvaluator("sphere")
    param_names = ["radius", "scale"]
    param_matrix = np.array([
        [45.0, 1.0],
        [50.0, 1.0],
        [55.0, 1.0],
        [100.0, 0.5],
    ])
    losses = ev.evaluate_batch(param_matrix, param_names=param_names)
    assert len(losses) == 4
    assert np.all(np.isfinite(losses))
    assert np.all(losses > 0)
    # The true radius is 50.0, so row 1 (50.0) should have the lowest loss
    assert losses[1] < losses[0]
    assert losses[1] < losses[2]
    assert losses[1] < losses[3]


def test_evaluator_all_standard_models():
    """Verify ModelEvaluator instantiates and evaluates all standard supported models."""
    for model in ["sphere", "cylinder", "ellipsoid", "core_shell_sphere", "Hayter_CoreShellSphere", "Hard_CoreShellSphere", "Sticky_Ellipsoids"]:
        ev = ModelEvaluator(model)
        assert ev.model_name == model
        fitable = ev.get_fitable_1d_parameters()
        assert len(fitable) > 0
        I = ev.evaluate()
        residuals = (I - ev.data.y) / ev.data.dy
        loss = float(np.mean(residuals ** 2))
        assert np.isfinite(loss)
        assert loss > 0


def test_hayter_and_sticky_ellipsoids_snls_and_basis():
    """Verify SNLS linear/nonlinear separation, basis matrix construction, and mode parameter fixing."""
    from sle.core.smart_sans import construct_basis_matrix

    for model_name in ["Hayter_CoreShellSphere", "Hard_CoreShellSphere", "Sticky_Ellipsoids"]:
        kernel = load_kernel_safe(model_name)
        lin, nonlin = inspect_model_parameters(kernel)
        assert len(lin) >= 2
        assert "background" in lin
        assert len(nonlin) >= 5

        # Verify basis matrix generation
        q = np.logspace(-3, -0.5, 30)
        B, col_names = construct_basis_matrix(q, kernel, {})
        assert B.shape == (30, len(col_names))
        assert len(col_names) == len(lin)
        assert np.all(np.isfinite(B))

        # Evaluator checks
        ev = ModelEvaluator(model_name)
        fitable = ev.get_fitable_1d_parameters()
        assert "B_structure_factor_mode" not in fitable
        assert "B_radius_effective_mode" not in fitable
        assert "B_radius_effective" not in fitable
        assert "B_radius_effective" not in ev.default_params
        assert "B_radius_effective" not in ev.param_info
        assert ev.default_params["B_structure_factor_mode"] == 1.0
        assert ev.default_params["B_radius_effective_mode"] == 1.0



# ============================================================================
# 2. SMART_SANS TESTS (SNLS, BVLS, Valley Detection, Fallback)
# ============================================================================

def test_inspect_model_parameters_cylinder():
    """Verify parameter introspection on cylinder model."""
    kernel = load_kernel_safe("cylinder")
    lin, nonlin = inspect_model_parameters(kernel)
    assert "scale" in lin
    assert "background" in lin
    assert "radius" in nonlin
    assert "length" in nonlin


def test_solve_bvls_nonnegativity_constraint():
    """Verify solve_bvls strictly enforces non-negativity lower bounds."""
    # Design matrix with two columns
    B = np.array([
        [10.0, 1.0],
        [5.0, 1.0],
        [1.0, 1.0],
    ])
    # Measured data that would give negative background under unconstrained OLS
    y = np.array([10.0, 5.0, 0.0])
    dy = np.array([0.5, 0.5, 0.5])

    c_opt, fit_I, chi2 = solve_bvls(B, y, dy)
    assert len(c_opt) == 2
    assert np.all(c_opt >= 0.0)
    assert np.isfinite(chi2)


def test_construct_basis_matrix_composite_model():
    """Verify construct_basis_matrix for composite multi-component models."""
    kernel = load_kernel_safe("ellipsoid+raspberry+power_law")
    q = np.logspace(-3, -1, 20)
    nl_vals = {
        "A_radius_polar": 500.0,
        "A_radius_equatorial": 300.0,
        "B_radius_lg": 500.0,
        "B_radius_sm": 200.0,
    }
    B, col_names = construct_basis_matrix(q, kernel, nl_vals)
    assert B.shape[0] == len(q)
    assert B.shape[1] == len(col_names)
    assert "A_scale" in col_names
    assert "B_scale" in col_names
    assert "C_scale" in col_names
    assert "background" in col_names


def test_extract_fingerprint_structure():
    """Verify fingerprint feature vector contains Rg, Porod slope, and shape bins."""
    q = np.logspace(-3, -0.5, 80)
    I = 1000.0 / (1.0 + (q * 80.0) ** 4) + 0.01
    fp = extract_fingerprint(q, I, n_shape_bins=8)
    assert len(fp) == 3 + 8  # [log_rg, porod_slope, log_m1] + 8 shape bins
    assert np.all(np.isfinite(fp))


# ============================================================================
# 3. SAMPLER TESTS (Hessian, Eigendecomposition, Manifold, Range Filtering)
# ============================================================================

def test_sampler_stiff_and_sloppy_direction_identification():
    """Verify eigendecomposition isolates stiff modes from sloppy valleys."""
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale", "background"])
    res = sampler.fit()

    assert res.success is True
    assert len(res.eigenvalues) == 3
    # Eigenvalues should be sorted descending (stiff -> sloppy)
    assert res.eigenvalues[0] >= res.eigenvalues[1] >= res.eigenvalues[2]
    assert len(res.stiff_directions) > 0
    # Stiff direction loadings should sum to 1.0
    for d in res.stiff_directions:
        loadings = list(d["loadings"].values())
        assert abs(sum(loadings) - 1.0) < 1e-4


def test_sampler_manifold_sampling_tolerances():
    """Verify manifold sampling populates near-optimal (<12) and broad basin (<100) sets."""
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])
    res = sampler.fit()

    samples, chi2s = sampler.sample_manifold(
        res,
        target_chi2=12.0,
        max_chi2=100.0,
        delta_chi2=1.0,
        n_samples=400,
        random_seed=42,
    )

    assert len(samples) == len(chi2s)
    assert res.n_under_12 > 0
    assert res.n_under_100 >= res.n_under_12
    assert np.all(chi2s <= 100.0)


def test_fit_result_range_filtering_and_spans():
    """Verify FitResult range filtering methods handle various intervals."""
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])
    res = sampler.fit()
    sampler.sample_manifold(res, target_chi2=12.0, max_chi2=100.0, n_samples=300)

    # Filtering with empty result
    empty_samples, empty_chi2 = res.get_solutions_in_range(500.0, 1000.0)
    assert len(empty_samples) == 0
    assert len(empty_chi2) == 0

    # Range spans for empty subset returns best-fit point
    empty_ranges = res.get_param_ranges_for_range(500.0, 1000.0)
    assert empty_ranges["radius"]["min"] == res.params["radius"]
    assert empty_ranges["radius"]["max"] == res.params["radius"]

    # Range spans for valid interval
    valid_ranges = res.get_param_ranges_for_range(0.0, 12.0)
    assert valid_ranges["radius"]["min"] <= res.params["radius"] <= valid_ranges["radius"]["max"]


def test_sampler_with_fixed_parameters():
    """Verify sampler fits only selected parameters while preserving fixed ones."""
    ev = ModelEvaluator("sphere")
    # Only fit scale, keep radius fixed at 50.0
    sampler = LandscapeSampler(ev, fit_params=["scale"])
    res = sampler.fit()

    assert res.param_names == ["scale"]
    assert "scale" in res.params
    assert "radius" in res.fixed_params
    assert res.fixed_params["radius"] == 50.0


# ============================================================================
# 4. METRICS TESTS (Sensitivity, Curvature, 6 Scientific Questions)
# ============================================================================

def test_metrics_all_six_scientific_questions():
    """Verify all 6 core scientific questions provide quantitative answers."""
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])
    res = sampler.explore_and_fit(n_samples=150, n_candidates=3, n_manifold_samples=100)
    metric = LandscapeMetric(res)
    answers = metric.answer_scientific_questions()

    expected_questions = [
        "is_unique",
        "correlated_parameters",
        "flat_directions",
        "multiple_minima",
        "physically_constrained",
        "equivalent_models",
    ]
    for q in expected_questions:
        assert q in answers
        assert "explanation" in answers[q]
        assert len(answers[q]["explanation"]) > 20

    # Question 4 should report candidate local minima
    assert "multiple_minima" in answers
    assert "Smart_SANS bounded exploration" in answers["multiple_minima"]["explanation"]


def test_metrics_summary_table_classification():
    """Verify get_summary_table assigns proper identifiability classifications."""
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])
    res = sampler.fit()
    metric = LandscapeMetric(res)
    table = metric.get_summary_table()

    assert len(table) > 0
    for row in table:
        assert "Parameter" in row
        assert "Best Fit" in row
        assert "Sensitivity Score (0-1)" in row
        assert "Classification" in row
        assert row["Classification"] in [
            "Well-Identified (Stiff)",
            "Degenerate (Compensatory Valley)",
            "Non-Identifiable (Sloppy / Insensitive)",
            "Fixed (Held Constant)",
        ]


# ============================================================================
# 5. VISUALIZATION TESTS (Plotly Figures, Embeddings, Edge Cases)
# ============================================================================

def test_plots_data_and_fit_with_candidate_overlay():
    """Verify plot_data_and_fit creates subplots with candidate overlay."""
    ev = ModelEvaluator("sphere")
    i_fit = ev.evaluate(ev.default_params)
    i_cand = ev.evaluate({"radius": 60.0, "scale": 0.8})

    fig = plot_data_and_fit(
        ev.data.x,
        ev.data.y,
        ev.data.dy,
        i_fit,
        i_test=i_cand,
        test_label="Candidate #2",
        model_name="SPHERE",
    )
    assert isinstance(fig, go.Figure)
    trace_names = [t.name for t in fig.data if t.name]
    assert "Experiment" in trace_names
    assert "Candidate #2" in trace_names
    assert "Best Fit Residuals" in trace_names
    assert "Candidate #2 Residuals" in trace_names


def test_plots_2d_contour_map():
    """Verify plot_chi2_contour renders 2D contour slice with star marker."""
    x_vals = np.linspace(40, 60, 10)
    y_vals = np.linspace(0.8, 1.2, 10)
    xx, yy = np.meshgrid(x_vals, y_vals)
    zz = (xx - 50.0) ** 2 + 100.0 * (yy - 1.0) ** 2 + 1.0

    fig = plot_chi2_contour(xx, yy, zz, "radius", "scale", 50.0, 1.0, 1.0, delta_chi2=1.0)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= 2  # Contour + best-fit star marker


def test_plots_correlation_and_sloppy_directions():
    """Verify correlation matrix heatmap and sloppy direction viewer."""
    names = ["radius", "scale"]
    corr = np.array([[1.0, 0.4], [0.4, 1.0]])
    fig_corr = plot_correlation_matrix(names, corr)
    assert isinstance(fig_corr, go.Figure)

    evals = np.array([0.01, 10.0])
    evecs = np.array([[0.1, 0.9], [0.9, 0.1]])
    fig_sloppy = plot_sloppy_directions(evals, evecs, names)
    assert isinstance(fig_sloppy, go.Figure)


def test_compute_manifold_embeddings_pca_fallback():
    """Verify compute_manifold_embeddings falls back to PCA gracefully."""
    samples = np.random.randn(20, 3)
    embs_pca = compute_manifold_embeddings(samples, method="PCA")
    assert embs_pca.shape == (20, 2)
    assert np.all(np.isfinite(embs_pca))

    embs_umap = compute_manifold_embeddings(samples, method="UMAP")
    assert embs_umap.shape == (20, 2)
    assert np.all(np.isfinite(embs_umap))


# ============================================================================
# 6. EXPORT TESTS (HDF5 Full Round-Trip & ReportLab PDF Generation)
# ============================================================================

def test_hdf5_export_complete_roundtrip(tmp_path):
    """Verify export_to_hdf5 writes all groups, datasets, and metadata correctly."""
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])
    res = sampler.fit()
    samples, chi2s = sampler.sample_manifold(res, n_samples=50)
    embs = np.random.randn(len(samples), 2)

    h5_path = str(tmp_path / "test_export.h5")
    export_to_hdf5(h5_path, res, embeddings=embs, evaluator=ev)

    assert os.path.exists(h5_path)
    with h5py.File(h5_path, "r") as h5:
        # Check root attributes
        assert h5.attrs["model_name"] == "sphere"
        assert h5.attrs["chi2_min"] == res.chi2_min

        # Check /parameters
        assert "parameters/names" in h5
        assert "parameters/best_fit" in h5
        assert "parameters/std_errors" in h5

        # Check /landscape
        assert "landscape/hessian" in h5
        assert "landscape/covariance" in h5
        assert "landscape/eigenvalues" in h5

        # Check /manifold
        assert "manifold/parameter_sets" in h5
        assert "manifold/chi2" in h5
        assert "manifold/embeddings" in h5

        # Check /data
        assert "data/q" in h5
        assert "data/intensity" in h5


def test_pdf_report_generation(tmp_path):
    """Verify export_to_pdf creates a valid publication PDF with ReportLab."""
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])
    res = sampler.fit()
    sampler.sample_manifold(res, n_samples=50)
    metric = LandscapeMetric(res)
    embs = np.random.randn(len(res.manifold_samples), 2)

    pdf_path = str(tmp_path / "test_report.pdf")
    export_to_pdf(pdf_path, res, metric, evaluator=ev, embeddings=embs)

    assert os.path.exists(pdf_path)
    assert os.path.getsize(pdf_path) > 5000  # Non-trivial PDF size
    with open(pdf_path, "rb") as f:
        header = f.read(5)
        assert header == b"%PDF-"


# ============================================================================
# 7. INTERFACE TESTS (Dash Layout, Reactive Callbacks, UI Interactions)
# ============================================================================

def test_interface_layout_contains_all_components():
    """Verify Dash layout instantiates all expected component IDs."""
    app = create_app()
    layout = app.layout

    # Extract all component IDs from layout tree
    collected_ids = []
    def traverse(comp):
        if hasattr(comp, "id") and comp.id:
            collected_ids.append(comp.id)
        if hasattr(comp, "children"):
            children = comp.children
            if isinstance(children, list):
                for c in children:
                    traverse(c)
            elif children:
                traverse(children)

    traverse(layout)

    expected_ids = [
        "model-dropdown",
        "data-source-radio",
        "upload-data",
        "upload-container",
        "params-container",
        "params-checklist",
        "solution-display-choice",
        "candidates-slider",
        "samples-slider",
        "btn-run-analysis",
        "verdict-banner",
        "main-tabs",
        "tab-content",
        "btn-export-h5",
        "btn-export-pdf",
        "download-h5",
        "download-pdf",
        "session-id",
        "selected-candidate-store",
    ]
    for comp_id in expected_ids:
        assert comp_id in collected_ids, f"Missing component ID: {comp_id}"


def test_interface_param_bounds_toggle_callback():
    """Verify toggling a parameter checkbox switches between bounds inputs and fixed value text field."""
    app = create_app()
    cb_key = [k for k in app.callback_map.keys() if "param-bounds-box" in k][0]
    cb = app.callback_map[cb_key]["callback"].__wrapped__

    # When checked: bounds visible, fixed value input hidden
    bounds_style, fixed_style, row_style = cb(["radius"])
    assert bounds_style["display"] == "flex"
    assert fixed_style["display"] == "none"

    # When unchecked (fixed): bounds hidden (remembered in DOM), fixed value input visible
    bounds_style_u, fixed_style_u, row_style_u = cb([])
    assert bounds_style_u["display"] == "none"
    assert fixed_style_u["display"] == "flex"


def test_interface_fixed_parameter_value_setting():
    """Verify that user-specified fixed parameter value is respected during evaluation."""
    app = create_app()
    cb_key = "..status-output.children...verdict-banner.style...verdict-text.children...upload-filename.children...active-experiment-label.children...session-id.data.."
    cb_func = app.callback_map[cb_key]["callback"].__wrapped__

    # Untick radius, tick scale; fix radius to 85.0
    param_checks = [[], ["scale"]]
    param_ids = [{"type": "param-check", "index": "radius"}, {"type": "param-check", "index": "scale"}]
    param_mins = [1.0, 0.001]
    param_maxs = [1000.0, 100.0]
    param_fixeds = [85.0, 1.0]

    res = cb_func(
        1,
        None,
        "synthetic",
        "sphere",
        None,
        param_checks,
        param_mins,
        param_maxs,
        param_fixeds,
        param_ids,
        n_samples=500,
        n_candidates=0,
        solution_display_choice="narrow",
        session_id="test_fixed_val_sess",
    )

    cached = SESSION_CACHE["test_fixed_val_sess"]
    fit_res = cached["fit_result"]
    assert "radius" not in fit_res.param_names
    assert fit_res.fixed_params["radius"] == 85.0
    assert cached["evaluator"].default_params["radius"] == 85.0


def test_interface_toggle_upload_visibility():
    """Verify upload container toggles visibility when upload data source selected."""
    app = create_app()
    cb = app.callback_map["upload-container.style"]["callback"].__wrapped__
    style_up = cb("upload")
    assert style_up["display"] == "block"
    style_syn = cb("synthetic")
    assert style_syn["display"] == "none"


def test_interface_candidate_selection_callback():
    """Verify selecting a candidate local minimum loads parameter payload."""
    app = create_app()
    cb_key = [k for k in app.callback_map.keys() if "candidate-details-text" in k][0]
    cb = app.callback_map[cb_key]["callback"].__wrapped__

    # Setup dummy session cache
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])
    res = sampler.fit()
    res.candidate_minima = [
        {"candidate_id": 1, "chi2": 1.05, "chi2_refined": 1.05, "params": {"radius": 50.0, "scale": 1.0}, "is_global": True},
        {"candidate_id": 2, "chi2": 8.42, "chi2_refined": 8.42, "params": {"radius": 75.0, "scale": 0.4}, "is_global": False},
    ]
    SESSION_CACHE["test_sess_cand"] = {"fit_result": res}

    payload, text = cb("cand_2", "test_sess_cand")
    assert payload is not None
    assert payload["index"] == 2
    assert payload["chi2"] == 8.42
    assert payload["params"]["radius"] == 75.0
    assert "Candidate #2" in text

    # Candidate 1 (Global Best Fit) returns None payload to show clean global best fit without redundant overlay
    payload_1, text_1 = cb("cand_1", "test_sess_cand")
    assert payload_1 is None
    assert "Global Best Fit" in text_1

    payload_none, text_none = cb("none", "test_sess_cand")
    assert payload_none is None
    assert text_none == ""


def test_candidate_slider_single_candidate():
    """Verify that when n_candidates=1, only the single global minimum is discovered and returned."""
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])
    res = sampler.explore_and_fit(n_samples=200, n_candidates=1, n_manifold_samples=100)
    assert len(res.candidate_minima) == 1
    assert res.candidate_minima[0]["is_global"] is True
    assert res.candidate_minima[0]["rank"] == 1


def test_interface_render_all_tabs():
    """Verify render_tab_content renders each of the 4 tabs without errors."""
    app = create_app()
    cb_key = "tab-content.children"
    cb = app.callback_map[cb_key]["callback"].__wrapped__

    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])
    res = sampler.fit()
    samples, chi2s = sampler.sample_manifold(res, n_samples=100)
    embs = np.random.randn(len(samples), 2)
    metric = LandscapeMetric(res)
    ridge_info = sampler.trace_ridge_valley(res)

    SESSION_CACHE["test_tabs_sess"] = {
        "evaluator": ev,
        "active_data": ev.data,
        "data_label": "Synthetic Test",
        "sampler": sampler,
        "fit_result": res,
        "metric": metric,
        "embeddings": embs,
        "samples": samples,
        "chi2s": chi2s,
        "delta_chi2": 10.0,
        "ridge_info": ridge_info,
        "solution_display_choice": "narrow",
    }

    # Tab 1: Data & Fit
    tab1 = cb("tab-data", "", None, "narrow", None, None, "test_tabs_sess")
    assert tab1 is not None

    # Tab 2: Landscape
    tab2 = cb("tab-landscape", "", None, "basin", None, None, "test_tabs_sess")
    assert tab2 is not None

    # Tab 3: Correlations
    tab3 = cb("tab-correlations", "", None, "narrow", None, None, "test_tabs_sess")
    assert tab3 is not None

    # Tab 4: Manifold
    tab4 = cb("tab-manifold", "", None, "narrow", None, None, "test_tabs_sess")
    assert tab4 is not None
