"""
Dash Interactive Web Application for SAS Landscape Explorer (SLE).
Provides 4 main tabs:
- Data: Experimental curve, best fit, and clicked candidate curve comparison
- Landscape: Interactive 2D χ² contour maps and valley tracker
- Correlations: Correlation matrix, sloppy direction eigenmode viewer, and FFSAS metrics
- Manifold: UMAP / PCA interactive solution cloud with click inspection
"""

from __future__ import annotations

import base64
import glob
import io
import json
import os
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import dash
from dash import Input, Output, State, dcc, html, callback_context
import numpy as np
import plotly.graph_objects as go

from ..core.evaluator import ModelEvaluator, prepare_sas_data
from ..core.sampler import LandscapeSampler, FitResult
from ..core.metrics import LandscapeMetric
from ..visualization.plots import (
    plot_data_and_fit,
    plot_chi2_contour,
    plot_correlation_matrix,
    plot_sloppy_directions,
    plot_ridge_valley,
    compute_manifold_embeddings,
    plot_solution_cloud,
)
from ..io.export import export_to_hdf5, export_to_pdf

# In-memory session store for active datasets and landscape calculations
SESSION_CACHE: Dict[str, Any] = {}


def find_example_data_files() -> List[Tuple[str, str]]:
    """Locate built-in 1D SAS data files in sasmodels example directory."""
    examples = []
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "sasmodels", "example"))
    if os.path.exists(base_dir):
        dat_files = glob.glob(os.path.join(base_dir, "09319*.dat"))
        for f in sorted(dat_files):
            examples.append((os.path.basename(f), f))
    if not examples:
        examples = [("093191_201.dat (ILL D22)", os.path.join(base_dir, "093191_201.dat"))]
    return examples


def parse_uploaded_data(contents: str, filename: str):
    """
    Parse uploaded file content into SasmodelsData1D using sasdata and robust ASCII fallback.
    """
    content_type, content_string = contents.split(",")
    decoded = base64.b64decode(content_string)
    suffix = os.path.splitext(filename)[1] or ".dat"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(decoded)
        tmp_path = tmp.name

    try:
        data_obj = prepare_sas_data(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    return data_obj


def create_app() -> dash.Dash:
    """Build and return configured Dash application."""
    app = dash.Dash(
        __name__,
        title="SAS Landscape Explorer",
        suppress_callback_exceptions=True,
    )

    example_files = find_example_data_files()
    example_options = [{"label": f" {label}", "value": path} for label, path in example_files]
    default_example = example_files[0][1] if example_files else ""

    app_layout = html.Div(
        style={
            "fontFamily": "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif",
            "backgroundColor": "#f8fafc",
            "color": "#1e293b",
            "minHeight": "100vh",
            "padding": "0",
            "margin": "0",
        },
        children=[
            # Hidden storage
            dcc.Store(id="session-id", data="default_session"),
            dcc.Store(id="selected-candidate-store", data=None),
            dcc.Download(id="download-h5"),
            dcc.Download(id="download-pdf"),
            # Top Navigation Bar
            html.Header(
                style={
                    "backgroundColor": "#0f172a",
                    "color": "#ffffff",
                    "padding": "16px 28px",
                    "display": "flex",
                    "alignItems": "center",
                    "justifyContent": "space-between",
                    "boxShadow": "0 2px 4px rgba(0,0,0,0.1)",
                },
                children=[
                    html.Div(
                        children=[
                            html.H1(
                                "SAS Landscape Explorer (SLE)",
                                style={"margin": "0", "fontSize": "22px", "fontWeight": "700", "letterSpacing": "-0.5px"},
                            ),
                            html.P(
                                "Topological χ² Hypersurface & Identifiability Framework for Small-Angle Scattering",
                                style={"margin": "4px 0 0 0", "fontSize": "13px", "color": "#94a3b8"},
                            ),
                        ]
                    ),
                    html.Div(
                        style={"display": "flex", "gap": "10px"},
                        children=[
                            html.Button(
                                "📥 Export HDF5",
                                id="btn-export-h5",
                                style={
                                    "backgroundColor": "#334155",
                                    "color": "#ffffff",
                                    "border": "none",
                                    "padding": "8px 14px",
                                    "borderRadius": "6px",
                                    "fontSize": "13px",
                                    "cursor": "pointer",
                                    "fontWeight": "500",
                                },
                            ),
                            html.Button(
                                "📄 Export PDF Report",
                                id="btn-export-pdf",
                                style={
                                    "backgroundColor": "#2563eb",
                                    "color": "#ffffff",
                                    "border": "none",
                                    "padding": "8px 14px",
                                    "borderRadius": "6px",
                                    "fontSize": "13px",
                                    "cursor": "pointer",
                                    "fontWeight": "500",
                                },
                            ),
                        ],
                    ),
                ],
            ),
            # Main Body Layout (Sidebar + Tabbed Content)
            html.Div(
                style={"display": "flex", "minHeight": "calc(100vh - 75px)"},
                children=[
                    # Left Sidebar Controls
                    html.Aside(
                        style={
                            "width": "330px",
                            "backgroundColor": "#ffffff",
                            "borderRight": "1px solid #e2e8f0",
                            "padding": "20px",
                            "boxSizing": "border-box",
                            "display": "flex",
                            "flexDirection": "column",
                            "gap": "16px",
                        },
                        children=[
                            # Model Selector
                            html.Div(
                                children=[
                                    html.Label("SAS Model", style={"fontWeight": "600", "fontSize": "13px", "display": "block", "marginBottom": "6px"}),
                                    dcc.Dropdown(
                                        id="model-dropdown",
                                        options=[
                                            {"label": "Sphere", "value": "sphere"},
                                            {"label": "Cylinder", "value": "cylinder"},
                                            {"label": "Ellipsoid", "value": "ellipsoid"},
                                            {"label": "Core-Shell Sphere", "value": "core_shell_sphere"},
                                        ],
                                        value="sphere",
                                        clearable=False,
                                        style={"fontSize": "13px"},
                                    ),
                                ]
                            ),
                            # Data Source Selector
                            html.Div(
                                children=[
                                    html.Label("Experiment Data Source", style={"fontWeight": "600", "fontSize": "13px", "display": "block", "marginBottom": "6px"}),
                                    dcc.RadioItems(
                                        id="data-source-radio",
                                        options=[
                                            {"label": " Synthetic Benchmark", "value": "synthetic"},
                                            {"label": " Example SAS Data File", "value": "example"},
                                            {"label": " Upload Custom File (.dat, .txt)", "value": "upload"},
                                        ],
                                        value="synthetic",
                                        labelStyle={"display": "block", "fontSize": "13px", "marginBottom": "4px"},
                                    ),
                                    # Example Dropdown Container
                                    html.Div(
                                        id="example-container",
                                        style={"display": "none", "marginTop": "8px"},
                                        children=[
                                            dcc.Dropdown(
                                                id="example-data-dropdown",
                                                options=example_options,
                                                value=default_example,
                                                clearable=False,
                                                style={"fontSize": "12px"},
                                            ),
                                        ],
                                    ),
                                    # Upload Container
                                    html.Div(
                                        id="upload-container",
                                        style={"display": "none", "marginTop": "8px"},
                                        children=[
                                            dcc.Upload(
                                                id="upload-data",
                                                children=html.Div(["Drag & Drop or ", html.A("Browse SAS Data File")]),
                                                style={
                                                    "width": "100%",
                                                    "height": "52px",
                                                    "lineHeight": "52px",
                                                    "borderWidth": "1.5px",
                                                    "borderStyle": "dashed",
                                                    "borderColor": "#cbd5e1",
                                                    "borderRadius": "6px",
                                                    "textAlign": "center",
                                                    "fontSize": "12px",
                                                    "color": "#64748b",
                                                    "cursor": "pointer",
                                                    "backgroundColor": "#f8fafc",
                                                },
                                            ),
                                            html.Div(id="upload-filename", style={"fontSize": "11px", "color": "#059669", "marginTop": "4px", "fontWeight": "500"}),
                                        ],
                                    ),
                                ]
                            ),
                            # Active Experiment Info Badge in Sidebar
                            html.Div(
                                id="active-experiment-badge",
                                style={
                                    "padding": "10px 12px",
                                    "backgroundColor": "#f1f5f9",
                                    "borderRadius": "6px",
                                    "border": "1px solid #e2e8f0",
                                    "fontSize": "12px",
                                },
                                children=[
                                    html.Div("Active Experiment:", style={"fontWeight": "600", "color": "#475569"}),
                                    html.Div(id="active-experiment-label", style={"color": "#0f172a", "fontWeight": "600", "marginTop": "2px"}),
                                ],
                            ),
                            # Parameters to Fit Checklist
                            html.Div(
                                children=[
                                    html.Div(
                                        style={"display": "flex", "justifyContent": "space-between", "alignItems": "center", "marginBottom": "6px"},
                                        children=[
                                            html.Label("Fitted Parameters (All 1D)", style={"fontWeight": "600", "fontSize": "13px"}),
                                            html.Div(
                                                style={"display": "flex", "gap": "6px"},
                                                children=[
                                                    html.Button("Select All", id="btn-select-all-params", style={"fontSize": "11px", "padding": "2px 6px", "cursor": "pointer", "borderRadius": "4px", "border": "1px solid #cbd5e1", "backgroundColor": "#f1f5f9"}),
                                                    html.Button("Clear", id="btn-clear-all-params", style={"fontSize": "11px", "padding": "2px 6px", "cursor": "pointer", "borderRadius": "4px", "border": "1px solid #cbd5e1", "backgroundColor": "#f1f5f9"}),
                                                ],
                                            ),
                                        ],
                                    ),
                                    dcc.Checklist(
                                        id="params-checklist",
                                        options=[],
                                        value=[],
                                        labelStyle={"display": "block", "fontSize": "12px", "marginBottom": "3px"},
                                    ),
                                ]
                            ),
                            # Sampling Settings
                            html.Div(
                                children=[
                                    html.Label("Landscape Exploration & Display Choices", style={"fontWeight": "600", "fontSize": "13px", "display": "block", "marginBottom": "6px"}),

                                    # Solution Display Choice: Narrow (<12), Large Basin (<100), or Custom
                                    html.Label("Solution Display Choice:", style={"fontSize": "12px", "color": "#1e293b", "fontWeight": "600", "display": "block", "marginBottom": "4px"}),
                                    dcc.RadioItems(
                                        id="solution-display-choice",
                                        options=[
                                            {"label": " Narrow Solution (χ² < 12)", "value": "narrow"},
                                            {"label": " Large Basin (χ² < 100)", "value": "basin"},
                                            {"label": " Freely Selectable Range", "value": "custom"},
                                        ],
                                        value="narrow",
                                        labelStyle={"display": "block", "fontSize": "12px", "marginBottom": "4px", "cursor": "pointer"},
                                    ),
                                    html.Div(
                                        id="custom-range-container",
                                        style={"display": "none", "backgroundColor": "#f8fafc", "padding": "8px 10px", "borderRadius": "6px", "border": "1px solid #e2e8f0", "marginBottom": "10px"},
                                        children=[
                                            html.Div(
                                                style={"display": "flex", "alignItems": "center", "gap": "8px"},
                                                children=[
                                                    html.Label("Min χ²:", style={"fontSize": "11px", "color": "#475569"}),
                                                    dcc.Input(id="custom-chi2-min", type="number", value=0.0, min=0.0, step=0.5, style={"width": "65px", "fontSize": "11px", "padding": "2px 4px"}),
                                                    html.Label("Max χ²:", style={"fontSize": "11px", "color": "#475569"}),
                                                    dcc.Input(id="custom-chi2-max", type="number", value=25.0, min=0.1, step=1.0, style={"width": "65px", "fontSize": "11px", "padding": "2px 4px"}),
                                                ],
                                            ),
                                        ],
                                    ),

                                    # Smart_SANS Bounded Exploration
                                    dcc.Checklist(
                                        id="smart-sans-check",
                                        options=[{"label": " Smart_SANS Exploration (Find candidate minima)", "value": "smart_sans"}],
                                        value=["smart_sans"],
                                        labelStyle={"fontSize": "12px", "fontWeight": "600", "marginBottom": "6px", "color": "#1e3a8a", "display": "block"},
                                    ),
                                    html.Div(
                                        id="candidates-slider-container",
                                        style={"marginBottom": "8px"},
                                        children=[
                                            html.Div(
                                                style={"display": "flex", "justifyContent": "space-between", "fontSize": "11px", "color": "#475569", "marginBottom": "2px"},
                                                children=[
                                                    html.Span("Candidate Local Minima:"),
                                                    html.Span(id="candidates-slider-label", children="5"),
                                                ],
                                            ),
                                            dcc.Slider(
                                                id="candidates-slider",
                                                min=1,
                                                max=10,
                                                step=1,
                                                value=5,
                                                marks={1: "1", 3: "3", 5: "5", 10: "10"},
                                            ),
                                        ],
                                    ),

                                    html.Label("Manifold Target Acceptance Ceiling:", style={"fontSize": "12px", "color": "#475569", "display": "block", "marginBottom": "3px"}),
                                    dcc.Dropdown(
                                        id="target-chi2-dropdown",
                                        options=[
                                            {"label": " Near-Optimal (χ² ≤ 12.0)", "value": "12"},
                                            {"label": " Broad Basin (χ² ≤ 100.0)", "value": "100"},
                                            {"label": " Relative (χ² ≤ χ²_min + Δχ²)", "value": "delta"},
                                        ],
                                        value="12",
                                        clearable=False,
                                        style={"fontSize": "12px", "marginBottom": "8px"},
                                    ),
                                    dcc.Checklist(
                                        id="global-search-check",
                                        options=[{"label": " Global Basin Search (Auto-find correct range)", "value": "global"}],
                                        value=["global"],
                                        labelStyle={"fontSize": "12px", "fontWeight": "500", "marginBottom": "8px", "color": "#1e3a8a", "display": "block"},
                                    ),
                                    html.Div(
                                        id="delta-chi2-container",
                                        children=[
                                            html.Div(
                                                style={"display": "flex", "justifyContent": "space-between", "fontSize": "12px", "marginBottom": "4px"},
                                                children=[
                                                    html.Span("Manifold Tolerance Δχ²:"),
                                                    html.Span(id="delta-chi2-label", children="1.0"),
                                                ],
                                            ),
                                            dcc.Slider(
                                                id="delta-chi2-slider",
                                                min=0.1,
                                                max=20.0,
                                                step=0.5,
                                                value=1.0,
                                                marks={0.1: "0.1", 5.0: "5", 12.0: "12", 20.0: "20"},
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        style={"display": "flex", "justifyContent": "space-between", "fontSize": "12px", "marginTop": "10px", "marginBottom": "4px"},
                                        children=[
                                            html.Span("Samples Count:"),
                                            html.Span(id="samples-count-label", children="2500"),
                                        ],
                                    ),
                                    dcc.Slider(
                                        id="samples-slider",
                                        min=500,
                                        max=5000,
                                        step=500,
                                        value=2500,
                                        marks={500: "500", 2500: "2.5k", 5000: "5k"},
                                    ),
                                ]
                            ),
                            # Run Button
                            html.Button(
                                "🚀 Run Fit & Landscape Analysis",
                                id="btn-run-analysis",
                                style={
                                    "backgroundColor": "#10b981",
                                    "color": "#ffffff",
                                    "border": "none",
                                    "padding": "12px 16px",
                                    "borderRadius": "8px",
                                    "fontSize": "14px",
                                    "fontWeight": "600",
                                    "cursor": "pointer",
                                    "marginTop": "4px",
                                    "boxShadow": "0 2px 4px rgba(16, 185, 129, 0.2)",
                                },
                            ),
                            # Execution Status Indicator
                            dcc.Loading(
                                id="loading-spinner",
                                type="circle",
                                children=html.Div(id="status-output", style={"fontSize": "12px", "color": "#059669", "fontWeight": "500", "textAlign": "center"}),
                            ),
                        ],
                    ),
                    # Right Main Workspace (Tabs)
                    html.Main(
                        style={"flex": "1", "padding": "24px", "overflowY": "auto"},
                        children=[
                            # Topology Summary Banner
                            html.Div(
                                id="verdict-banner",
                                style={
                                    "backgroundColor": "#eff6ff",
                                    "border": "1px solid #bfdbfe",
                                    "borderRadius": "8px",
                                    "padding": "14px 18px",
                                    "marginBottom": "20px",
                                    "display": "none",
                                },
                                children=[
                                    html.Div(
                                        style={"fontWeight": "700", "fontSize": "14px", "color": "#1e3a8a", "marginBottom": "4px"},
                                        children="🔍 Landscape Topology Verdict",
                                    ),
                                    html.Div(id="verdict-text", style={"fontSize": "13px", "color": "#1e40af", "lineHeight": "1.4"}),
                                ],
                            ),
                            # Main Tabs
                            dcc.Tabs(
                                id="main-tabs",
                                value="tab-data",
                                style={"height": "42px"},
                                children=[
                                    dcc.Tab(label="📊 Data & Fit", value="tab-data", style={"padding": "10px 18px", "fontWeight": "500"}, selected_style={"padding": "10px 18px", "fontWeight": "700", "borderTop": "3px solid #2563eb"}),
                                    dcc.Tab(label="🗺️ Landscape (2D χ²)", value="tab-landscape", style={"padding": "10px 18px", "fontWeight": "500"}, selected_style={"padding": "10px 18px", "fontWeight": "700", "borderTop": "3px solid #2563eb"}),
                                    dcc.Tab(label="🔗 Correlations & FFSAS", value="tab-correlations", style={"padding": "10px 18px", "fontWeight": "500"}, selected_style={"padding": "10px 18px", "fontWeight": "700", "borderTop": "3px solid #2563eb"}),
                                    dcc.Tab(label="🌌 Solution Cloud (UMAP)", value="tab-manifold", style={"padding": "10px 18px", "fontWeight": "500"}, selected_style={"padding": "10px 18px", "fontWeight": "700", "borderTop": "3px solid #2563eb"}),
                                ],
                            ),
                            html.Div(id="tab-content", style={"marginTop": "20px"}),
                        ],
                    ),
                ],
            ),
        ],
    )

    app.layout = app_layout

    # --- Callbacks ---

    @app.callback(
        [Output("upload-container", "style"), Output("example-container", "style")],
        Input("data-source-radio", "value"),
    )
    def toggle_data_source_visibility(source_type):
        if source_type == "upload":
            return {"display": "block", "marginTop": "8px"}, {"display": "none"}
        elif source_type == "example":
            return {"display": "none"}, {"display": "block", "marginTop": "8px"}
        return {"display": "none"}, {"display": "none"}

    @app.callback(
        Output("delta-chi2-label", "children"),
        Input("delta-chi2-slider", "value"),
    )
    def update_delta_label(val):
        return f"{val:.1f}"

    @app.callback(
        Output("samples-count-label", "children"),
        Input("samples-slider", "value"),
    )
    def update_samples_label(val):
        return f"{val}"

    @app.callback(
        [Output("params-checklist", "options"), Output("params-checklist", "value")],
        [
            Input("model-dropdown", "value"),
            Input("btn-select-all-params", "n_clicks"),
            Input("btn-clear-all-params", "n_clicks"),
        ],
        State("params-checklist", "options"),
    )
    def update_parameters_for_model(model_name, n_select, n_clear, current_options):
        ev = ModelEvaluator(model_name)
        # Consider all available 1D parameters as fitable
        candidates = ev.get_fitable_1d_parameters()
        options = [{"label": f" {p}", "value": p} for p in candidates]

        try:
            triggered = callback_context.triggered[0]["prop_id"] if callback_context.triggered else ""
        except Exception:
            triggered = ""

        if triggered.startswith("btn-clear-all"):
            return options, []

        # By default (and on select all or model change): all available 1D parameters are selected
        return options, candidates.copy()

    @app.callback(
        Output("custom-range-container", "style"),
        Input("solution-display-choice", "value"),
    )
    def toggle_custom_range_visibility(choice):
        if choice == "custom":
            return {"display": "block", "backgroundColor": "#f8fafc", "padding": "8px 10px", "borderRadius": "6px", "border": "1px solid #e2e8f0", "marginBottom": "10px"}
        return {"display": "none"}

    @app.callback(
        Output("candidates-slider-label", "children"),
        Input("candidates-slider", "value"),
    )
    def update_candidates_slider_label(val):
        return f"{val}"

    # Central Callback: Updates experiment when file loaded OR runs landscape fit
    @app.callback(
        [
            Output("status-output", "children"),
            Output("verdict-banner", "style"),
            Output("verdict-text", "children"),
            Output("upload-filename", "children"),
            Output("active-experiment-label", "children"),
            Output("session-id", "data"),
        ],
        [
            Input("btn-run-analysis", "n_clicks"),
            Input("upload-data", "contents"),
            Input("example-data-dropdown", "value"),
            Input("data-source-radio", "value"),
            Input("model-dropdown", "value"),
        ],
        [
            State("upload-data", "filename"),
            State("params-checklist", "value"),
            State("delta-chi2-slider", "value"),
            State("samples-slider", "value"),
            State("target-chi2-dropdown", "value"),
            State("global-search-check", "value"),
            State("session-id", "data"),
            State("solution-display-choice", "value"),
            State("custom-chi2-min", "value"),
            State("custom-chi2-max", "value"),
            State("smart-sans-check", "value"),
            State("candidates-slider", "value"),
        ],
        prevent_initial_call=False,
    )
    def manage_experiment_and_fitting(
        n_clicks,
        upload_contents,
        example_path,
        data_source,
        model_name,
        upload_filename,
        selected_params,
        delta_chi2,
        n_samples,
        target_chi2_mode,
        global_search_flags,
        session_id,
        solution_display_choice="narrow",
        custom_chi2_min=0.0,
        custom_chi2_max=25.0,
        smart_sans_flags=None,
        n_candidates=5,
    ):
        try:
            triggered_prop = callback_context.triggered[0]["prop_id"] if callback_context.triggered else ""
        except Exception:
            triggered_prop = ""

        # Determine active data object and label
        data_obj = None
        data_label = "Synthetic Benchmark"
        upload_status = ""

        # Retrieve cached data if available and switching model or running fit
        cached = SESSION_CACHE.get(session_id, {})
        active_data = cached.get("active_data", None)
        active_label = cached.get("data_label", "Synthetic Benchmark")

        if (triggered_prop.startswith("upload-data") or data_source == "upload") and upload_contents:
            try:
                data_obj = parse_uploaded_data(upload_contents, upload_filename or "uploaded.dat")
                data_label = upload_filename or "uploaded.dat"
                upload_status = f"✅ Loaded: {data_label} ({len(data_obj.x)} pts)"
            except Exception as e:
                return (
                    f"❌ Error parsing {upload_filename}: {e}",
                    {"display": "none"},
                    "",
                    f"❌ Error: {upload_filename}",
                    active_label,
                    session_id,
                )

        elif (triggered_prop.startswith("example-data") or data_source == "example") and example_path and os.path.exists(example_path):
            try:
                data_obj = prepare_sas_data(example_path)
                data_label = os.path.basename(example_path)
            except Exception as e:
                data_obj = None
                data_label = "Synthetic Benchmark"

        elif data_source == "synthetic":
            data_obj = None
            data_label = f"Synthetic {model_name.upper()} Benchmark"

        else:
            # Triggered by run button or model change or initial load
            if data_source == "upload" and active_data is not None:
                data_obj = active_data
                data_label = active_label
            elif data_source == "example" and example_path and os.path.exists(example_path):
                data_obj = prepare_sas_data(example_path)
                data_label = os.path.basename(example_path)
            else:
                data_obj = active_data if (data_source == "upload" and active_data is not None) else None
                if data_obj is None:
                    data_label = f"Synthetic {model_name.upper()} Benchmark"

        # Create evaluator with active experiment
        ev = ModelEvaluator(model_name, data=data_obj)
        data_label_display = f"{data_label} ({len(ev.data.x)} pts)"

        # Prepare parameters to fit (all available 1D parameters)
        fitable_1d = ev.get_fitable_1d_parameters()
        fit_params = [p for p in selected_params if p in fitable_1d] if selected_params else fitable_1d.copy()
        if not fit_params:
            fit_params = fitable_1d.copy()

        sampler = LandscapeSampler(ev, fit_params=fit_params)

        # If user explicitly clicked Run Fit, run full sampling; otherwise run quick fit & sampling
        is_deep_run = triggered_prop.startswith("btn-run-analysis") or (bool(n_clicks) and not triggered_prop.startswith("upload") and not triggered_prop.startswith("example") and not triggered_prop.startswith("data-source") and not triggered_prop.startswith("model"))
        sample_count = n_samples if is_deep_run else min(400, n_samples)

        # Determine sampling target ceiling based on display choice or dropdown
        if solution_display_choice == "narrow":
            target_ceiling = 12.0
            max_ceiling = 100.0
        elif solution_display_choice == "basin":
            target_ceiling = 100.0
            max_ceiling = 100.0
        elif solution_display_choice == "custom":
            target_ceiling = float(custom_chi2_max if custom_chi2_max is not None else 25.0)
            max_ceiling = max(target_ceiling, 100.0)
        else:
            target_ceiling = 12.0 if target_chi2_mode == "12" else (100.0 if target_chi2_mode == "100" else None)
            max_ceiling = 100.0

        # Smart_SANS bounded exploration or global search if requested
        initial_p = None
        candidate_minima_list = []
        use_smart_sans = (smart_sans_flags and "smart_sans" in smart_sans_flags) or (global_search_flags and "global" in global_search_flags)

        if is_deep_run and use_smart_sans:
            try:
                cands, _, _, smart_best = sampler.smart_bounded_exploration(
                    n_samples=min(1500, n_samples),
                    n_candidates=int(n_candidates if n_candidates is not None else 5),
                    target_chi2=100.0,
                )
                candidate_minima_list = cands
                if smart_best:
                    initial_p = smart_best
            except Exception:
                _, _, global_best = sampler.global_basin_search(n_samples=min(1200, n_samples), target_chi2=100.0)
                if global_best:
                    initial_p = global_best
        elif cached and "fit_result" in cached and cached["fit_result"].model_name == model_name:
            initial_p = cached["fit_result"].params.copy()

        # Explore candidates in more depth with the existing framework
        if is_deep_run and candidate_minima_list:
            refined_minima = []
            best_fit_res = None
            best_chi2 = float("inf")
            for c in candidate_minima_list:
                try:
                    c_fit = sampler.fit(initial_params=c["params"])
                    is_dup = False
                    for prev in refined_minima:
                        dist_sq = sum(((c_fit.params[p] - prev["params"][p]) / max(sampler.bounds[p][1] - sampler.bounds[p][0], 1e-9))**2 for p in fit_params)
                        if np.sqrt(dist_sq / max(len(fit_params), 1)) < 0.03:
                            is_dup = True
                            break
                    refined_minima.append({
                        "candidate_id": c["candidate_id"],
                        "rank": c["rank"],
                        "initial_chi2": float(c["chi2"]),
                        "chi2_refined": float(c_fit.chi2_min),
                        "params": c_fit.params,
                        "std_errors": c_fit.std_errors,
                        "is_duplicate": is_dup,
                        "distance_to_best": float(c.get("distance_to_best", 0.0)),
                    })
                    if c_fit.chi2_min < best_chi2:
                        best_chi2 = c_fit.chi2_min
                        best_fit_res = c_fit
                except Exception:
                    continue
            if best_fit_res is not None:
                fit_res = best_fit_res
                refined_minima.sort(key=lambda x: x.get("chi2_refined", 1e9))
                for idx, c in enumerate(refined_minima):
                    c["rank"] = idx + 1
                    c["is_global"] = (idx == 0)
                fit_res.candidate_minima = refined_minima
            else:
                fit_res = sampler.fit(initial_params=initial_p)
        else:
            fit_res = sampler.fit(initial_params=initial_p)

        samples, chi2s = sampler.sample_manifold(
            fit_res,
            target_chi2=target_ceiling,
            max_chi2=max_ceiling,
            delta_chi2=delta_chi2,
            n_samples=sample_count,
        )
        ridge_info = sampler.trace_ridge_valley(fit_res, delta_chi2=delta_chi2)

        # Synchronize evaluator default parameters with updated best fit
        ev.default_params.update(fit_res.params)

        # FFSAS Identifiability Metrics & UMAP Embeddings
        metric = LandscapeMetric(fit_res)
        embs = compute_manifold_embeddings(samples, method="UMAP")

        fit_res.selected_display_mode = solution_display_choice or "narrow"
        fit_res.selected_range = (
            (0.0, 12.0) if fit_res.selected_display_mode == "narrow"
            else ((0.0, 100.0) if fit_res.selected_display_mode == "basin"
            else (float(custom_chi2_min or 0.0), float(custom_chi2_max or 25.0)))
        )

        # Cache in memory
        SESSION_CACHE[session_id] = {
            "evaluator": ev,
            "active_data": ev.data,
            "data_label": data_label,
            "sampler": sampler,
            "fit_result": fit_res,
            "metric": metric,
            "embeddings": embs,
            "samples": samples,
            "chi2s": chi2s,
            "delta_chi2": delta_chi2,
            "ridge_info": ridge_info,
        }

        banner_style = {
            "backgroundColor": "#eff6ff",
            "border": "1px solid #bfdbfe",
            "borderRadius": "8px",
            "padding": "14px 18px",
            "marginBottom": "20px",
            "display": "block",
        }

        status_msg = (
            f"🚀 Best Fit: χ²_min = {fit_res.chi2_min:.4f} | {fit_res.n_under_12} pts with χ² ≤ 12 | {fit_res.n_under_100} pts with χ² ≤ 100"
            if is_deep_run
            else f"✅ Experiment updated to: {data_label} ({len(ev.data.x)} pts). Best fit χ² = {fit_res.chi2_min:.4f}"
        )

        return (
            status_msg,
            banner_style,
            fit_res.summary_text,
            upload_status,
            data_label_display,
            session_id,
        )

    # Render Content for Tabs
    @app.callback(
        Output("tab-content", "children"),
        [
            Input("main-tabs", "value"),
            Input("status-output", "children"),
            Input("selected-candidate-store", "data"),
            Input("solution-display-choice", "value"),
            Input("custom-chi2-min", "value"),
            Input("custom-chi2-max", "value"),
        ],
        State("session-id", "data"),
    )
    def render_tab_content(
        tab_name,
        status_str,
        selected_candidate,
        solution_display_choice,
        custom_chi2_min,
        custom_chi2_max,
        session_id,
    ):
        if session_id not in SESSION_CACHE:
            return html.Div("Loading experiment and models...", style={"color": "#64748b", "padding": "20px"})

        data = SESSION_CACHE[session_id]
        ev = data["evaluator"]
        data_label = data.get("data_label", "Active Experiment")
        fit_res = data["fit_result"]
        metric = data["metric"]
        samples = data["samples"]
        chi2s = data["chi2s"]
        embs = data["embeddings"]
        delta_chi2 = data["delta_chi2"]
        ridge_info = data.get("ridge_info", {})

        # Determine active display range
        disp_choice = solution_display_choice or data.get("solution_display_choice", "narrow")
        if disp_choice == "narrow":
            min_c = 0.0
            max_c = 12.0
            range_label = "Narrow Solution (χ² < 12)"
            color_badge = "#2563eb"
        elif disp_choice == "basin":
            min_c = 0.0
            max_c = 100.0
            range_label = "Large Basin (χ² < 100)"
            color_badge = "#d97706"
        elif disp_choice == "custom":
            c_min = custom_chi2_min if custom_chi2_min is not None else data.get("custom_chi2_min", 0.0)
            c_max = custom_chi2_max if custom_chi2_max is not None else data.get("custom_chi2_max", 25.0)
            min_c = float(c_min if c_min is not None else 0.0)
            max_c = float(c_max if c_max is not None else 25.0)
            range_label = f"Freely Selectable Range (χ² ∈ [{min_c:.1f}, {max_c:.1f}])"
            color_badge = "#7e22ce"
        else:
            min_c = 0.0
            max_c = 12.0
            range_label = "Narrow Solution (χ² < 12)"
            color_badge = "#2563eb"

        filter_mask = (chi2s >= min_c) & (chi2s <= max_c)
        n_selected_pts = int(np.sum(filter_mask))
        disp_samples = samples[filter_mask] if np.any(filter_mask) else samples
        disp_chi2s = chi2s[filter_mask] if np.any(filter_mask) else chi2s
        disp_embs = embs[filter_mask] if (embs is not None and np.any(filter_mask)) else embs

        # TAB 1: DATA & FIT
        if tab_name == "tab-data":
            i_fit = ev.evaluate(fit_res.params)
            i_test = None
            test_label = "Clicked Candidate"
            if selected_candidate:
                p_test = fit_res.params.copy()
                p_test.update(selected_candidate["params"])
                i_test = ev.evaluate(p_test)
                test_label = f"Candidate (χ²={selected_candidate['chi2']:.2f})"

            fig_data = plot_data_and_fit(
                ev.data.x,
                ev.data.y,
                ev.data.dy,
                i_fit,
                i_test=i_test,
                test_label=test_label,
                model_name=fit_res.model_name.upper(),
                fit_label=f"Best Fit (χ² = {fit_res.chi2_min:.3f})",
            )

            experiment_banner = html.Div(
                style={
                    "backgroundColor": "#f1f5f9",
                    "border": "1px solid #e2e8f0",
                    "borderRadius": "6px",
                    "padding": "10px 14px",
                    "marginBottom": "12px",
                    "fontSize": "13px",
                    "display": "flex",
                    "justifyContent": "space-between",
                    "alignItems": "center",
                    "flexWrap": "wrap",
                    "gap": "10px",
                },
                children=[
                    html.Div(
                        children=[
                            html.B("Current Experiment: "),
                            html.Span(f"{data_label} ", style={"color": "#2563eb", "fontWeight": "600"}),
                            html.Span(f"| Points: {len(ev.data.x)} | Q: [{ev.data.x.min():.4g}, {ev.data.x.max():.4g}] Å⁻¹"),
                        ]
                    ),
                    html.Div(
                        style={"display": "flex", "alignItems": "center", "gap": "10px", "flexWrap": "wrap"},
                        children=[
                            html.Span(f"Reduced χ² = {fit_res.chi2_min:.4f}", style={"backgroundColor": "#dcfce7", "color": "#15803d", "padding": "3px 8px", "borderRadius": "4px", "fontWeight": "700"}),
                            html.Span(f"{fit_res.n_under_12} pts with χ² ≤ 12", style={"backgroundColor": "#eff6ff", "color": "#1d4ed8", "padding": "3px 8px", "borderRadius": "4px", "fontWeight": "600"}),
                            html.Span(f"{fit_res.n_under_100} pts with χ² ≤ 100", style={"backgroundColor": "#fefce8", "color": "#a16207", "padding": "3px 8px", "borderRadius": "4px", "fontWeight": "600"}),
                            html.Span(f"Active Display: {range_label} ({n_selected_pts} pts)", style={"backgroundColor": "#f3e8ff", "color": color_badge, "padding": "3px 8px", "borderRadius": "4px", "fontWeight": "700"}),
                        ],
                    ),
                ],
            )

            # Build Best Fit Parameters Summary Card
            best_fit_rows = []
            param_ranges = ridge_info.get("param_ranges", {})
            for p in fit_res.param_names:
                idx = fit_res.param_names.index(p)
                val = fit_res.params[p]
                err = fit_res.std_errors.get(p, 0.0)
                rng = param_ranges.get(p, {})
                p_min_12 = rng.get("min_12", rng.get("min", val - err))
                p_max_12 = rng.get("max_12", rng.get("max", val + err))
                p_min_100 = rng.get("min_100", val - 2.0 * max(err, 1e-4))
                p_max_100 = rng.get("max_100", val + 2.0 * max(err, 1e-4))
                sens = metric.sensitivity_scores.get(p, 0.0)
                status_cls = metric.classifications.get(p, "Fitted")

                if np.any(filter_mask):
                    p_min_sel = float(np.min(disp_samples[:, idx]))
                    p_max_sel = float(np.max(disp_samples[:, idx]))
                    sel_span_str = f"[{p_min_sel:.4g} - {p_max_sel:.4g}]"
                else:
                    sel_span_str = f"[{val:.4g}]"

                best_fit_rows.append(
                    html.Tr(
                        [
                            html.Td(p, style={"padding": "8px 12px", "fontWeight": "600", "fontSize": "13px", "color": "#0f172a"}),
                            html.Td(f"{val:.4g}", style={"padding": "8px 12px", "color": "#0f172a", "fontWeight": "700", "fontSize": "13px"}),
                            html.Td(f"± {err:.3g}", style={"padding": "8px 12px", "color": "#64748b", "fontSize": "12px"}),
                            html.Td(f"[{p_min_12:.4g} - {p_max_12:.4g}]", style={"padding": "8px 12px", "color": "#2563eb", "fontWeight": "500", "fontSize": "12px"}),
                            html.Td(f"[{p_min_100:.4g} - {p_max_100:.4g}]", style={"padding": "8px 12px", "color": "#d97706", "fontSize": "12px"}),
                            html.Td(sel_span_str, style={"padding": "8px 12px", "color": color_badge, "fontWeight": "600", "fontSize": "12px"}),
                            html.Td(f"{sens:.2f}", style={"padding": "8px 12px", "fontSize": "12px"}),
                            html.Td(
                                html.Span(
                                    status_cls,
                                    style={
                                        "padding": "3px 8px",
                                        "borderRadius": "4px",
                                        "fontSize": "11px",
                                        "backgroundColor": "#ecfdf5" if "Well" in status_cls else ("#fef2f2" if "Sloppy" in status_cls else "#fefce8"),
                                        "color": "#059669" if "Well" in status_cls else ("#dc2626" if "Sloppy" in status_cls else "#ca8a04"),
                                        "fontWeight": "500",
                                    },
                                ),
                                style={"padding": "8px 12px"},
                            ),
                        ],
                        style={"borderBottom": "1px solid #f1f5f9"},
                    )
                )

            # Fixed / Unticked Parameters (Held Constant)
            fixed_dict = getattr(fit_res, "fixed_params", {})
            for p, val in fixed_dict.items():
                best_fit_rows.append(
                    html.Tr(
                        [
                            html.Td(p, style={"padding": "8px 12px", "fontWeight": "600", "fontSize": "13px", "color": "#475569"}),
                            html.Td(f"{val:.4g}", style={"padding": "8px 12px", "color": "#475569", "fontWeight": "600", "fontSize": "13px"}),
                            html.Td("Fixed", style={"padding": "8px 12px", "color": "#94a3b8", "fontSize": "12px", "fontStyle": "italic"}),
                            html.Td(f"Fixed at {val:.4g}", style={"padding": "8px 12px", "color": "#94a3b8", "fontSize": "12px"}),
                            html.Td(f"Fixed at {val:.4g}", style={"padding": "8px 12px", "color": "#94a3b8", "fontSize": "12px"}),
                            html.Td(f"Fixed at {val:.4g}", style={"padding": "8px 12px", "color": "#94a3b8", "fontSize": "12px"}),
                            html.Td("—", style={"padding": "8px 12px", "color": "#94a3b8", "fontSize": "12px"}),
                            html.Td(
                                html.Span(
                                    "Fixed (Unticked)",
                                    style={
                                        "padding": "3px 8px",
                                        "borderRadius": "4px",
                                        "fontSize": "11px",
                                        "backgroundColor": "#f1f5f9",
                                        "color": "#64748b",
                                        "fontWeight": "500",
                                        "border": "1px solid #e2e8f0",
                                    },
                                ),
                                style={"padding": "8px 12px"},
                            ),
                        ],
                        style={"borderBottom": "1px solid #f1f5f9", "backgroundColor": "#fafafa"},
                    )
                )

            best_fit_card = html.Div(
                style={
                    "backgroundColor": "#ffffff",
                    "border": "1px solid #e2e8f0",
                    "borderRadius": "8px",
                    "padding": "16px 20px",
                    "marginTop": "16px",
                    "boxShadow": "0 1px 3px rgba(0,0,0,0.05)",
                },
                children=[
                    html.Div(
                        style={"display": "flex", "justifyContent": "space-between", "alignItems": "center", "marginBottom": "12px", "flexWrap": "wrap", "gap": "8px"},
                        children=[
                            html.Div(
                                style={"display": "flex", "alignItems": "center", "gap": "10px"},
                                children=[
                                    html.Span(f"🏆 Model Parameters ({len(fit_res.param_names)} Fitted, {len(fixed_dict)} Fixed)", style={"fontWeight": "700", "fontSize": "15px", "color": "#0f172a"}),
                                    html.Span(f"χ² = {fit_res.chi2_min:.4f}", style={"backgroundColor": "#dcfce7", "color": "#15803d", "padding": "3px 8px", "borderRadius": "4px", "fontWeight": "700", "fontSize": "13px"}),
                                ],
                            ),
                            html.Span(f"Found {fit_res.n_under_12} pts with χ² ≤ 12 | {fit_res.n_under_100} pts with χ² ≤ 100", style={"fontSize": "12px", "color": "#059669", "fontWeight": "600"}),
                        ],
                    ),
                    html.Table(
                        [
                            html.Thead(
                                html.Tr(
                                    [
                                        html.Th("Parameter", style={"padding": "8px 12px", "textAlign": "left", "fontSize": "12px", "color": "#475569", "borderBottom": "2px solid #e2e8f0"}),
                                        html.Th("Best Fit Value", style={"padding": "8px 12px", "textAlign": "left", "fontSize": "12px", "color": "#475569", "borderBottom": "2px solid #e2e8f0"}),
                                        html.Th("Error (1σ)", style={"padding": "8px 12px", "textAlign": "left", "fontSize": "12px", "color": "#475569", "borderBottom": "2px solid #e2e8f0"}),
                                        html.Th("Near-Optimal (χ² ≤ 12)", style={"padding": "8px 12px", "textAlign": "left", "fontSize": "12px", "color": "#2563eb", "borderBottom": "2px solid #e2e8f0"}),
                                        html.Th("Plausible Basin (χ² ≤ 100)", style={"padding": "8px 12px", "textAlign": "left", "fontSize": "12px", "color": "#d97706", "borderBottom": "2px solid #e2e8f0"}),
                                        html.Th(f"Active Choice: {range_label}", style={"padding": "8px 12px", "textAlign": "left", "fontSize": "12px", "color": color_badge, "fontWeight": "700", "borderBottom": "2px solid #e2e8f0"}),
                                        html.Th("Sensitivity S(p)", style={"padding": "8px 12px", "textAlign": "left", "fontSize": "12px", "color": "#475569", "borderBottom": "2px solid #e2e8f0"}),
                                        html.Th("Status", style={"padding": "8px 12px", "textAlign": "left", "fontSize": "12px", "color": "#475569", "borderBottom": "2px solid #e2e8f0"}),
                                    ]
                                )
                            ),
                            html.Tbody(best_fit_rows),
                        ],
                        style={"width": "100%", "borderCollapse": "collapse"},
                    ),
                ],
            )

            # Candidate Local Minima Inspection Card
            candidate_card = None
            if getattr(fit_res, "candidate_minima", None):
                c_opts = [{"label": "None (Show Global Best Fit)", "value": "none"}]
                for c in fit_res.candidate_minima:
                    cid = c["candidate_id"]
                    c_chi = c.get("chi2_refined", c.get("chi2", 0.0))
                    is_g = c.get("is_global", False)
                    p_brief = ", ".join([f"{k}={v:.3g}" for k, v in list(c["params"].items())[:3]])
                    c_opts.append({
                        "label": f"Candidate #{cid}: χ² = {c_chi:.3f} ({'Global Best' if is_g else 'Local Min'}) [{p_brief}]",
                        "value": f"cand_{cid}",
                    })
                candidate_card = html.Div(
                    style={
                        "backgroundColor": "#f8fafc",
                        "border": "1px solid #cbd5e1",
                        "borderRadius": "8px",
                        "padding": "12px 16px",
                        "marginTop": "14px",
                    },
                    children=[
                        html.Div(
                            style={"display": "flex", "justifyContent": "space-between", "alignItems": "center", "marginBottom": "6px"},
                            children=[
                                html.Span("🔍 Discovered Candidate Local Minima (Smart_SANS Bounded Exploration):", style={"fontWeight": "600", "fontSize": "13px", "color": "#1e293b"}),
                                html.Span(f"{len(fit_res.candidate_minima)} Candidate(s) Found", style={"fontSize": "11px", "color": "#2563eb", "fontWeight": "600"}),
                            ],
                        ),
                        dcc.Dropdown(
                            id="candidate-minima-dropdown",
                            options=c_opts,
                            value="none",
                            clearable=False,
                            style={"fontSize": "12px"},
                        ),
                        html.Div(id="candidate-details-text", style={"fontSize": "11px", "color": "#475569", "marginTop": "4px"}),
                    ],
                )

            candidate_info = html.Div(
                style={"marginTop": "14px", "padding": "12px", "backgroundColor": "#fffbeb", "border": "1px solid #fde68a", "borderRadius": "6px", "fontSize": "13px"},
                children=[
                    html.B("Candidate from Manifold: "),
                    html.Span(f"χ² = {selected_candidate['chi2']:.3f} | " if selected_candidate else "None selected. Click any point in the Solution Cloud tab or select a Candidate Minimum above to overlay here!"),
                    html.Span(", ".join([f"{k}={v:.3g}" for k, v in selected_candidate["params"].items()]) if selected_candidate else ""),
                ],
            )

            tab1_elements = [experiment_banner, dcc.Graph(figure=fig_data, config={"displayModeBar": True})]
            if candidate_card:
                tab1_elements.append(candidate_card)
            tab1_elements.extend([best_fit_card, candidate_info])

            return html.Div(children=tab1_elements)

        # TAB 2: LANDSCAPE (2D CONTOURS)
        elif tab_name == "tab-landscape":
            p_names = fit_res.param_names
            p_x = p_names[0]
            p_y = p_names[1] if len(p_names) > 1 else p_names[0]

            return html.Div(
                children=[
                    html.Div(
                        style={"display": "flex", "justifyContent": "space-between", "alignItems": "center", "marginBottom": "12px"},
                        children=[
                            html.Span(f"Active Display: {range_label} ({n_selected_pts} Points in χ² range [{min_c:.1f}, {max_c:.1f}])", style={"fontWeight": "600", "fontSize": "13px", "color": color_badge}),
                            html.Span(f"Model: {fit_res.model_name.upper()} | Best Fit χ² = {fit_res.chi2_min:.4f}", style={"fontSize": "12px", "color": "#64748b"}),
                        ],
                    ),
                    html.Div(
                        style={"display": "flex", "gap": "20px", "marginBottom": "14px"},
                        children=[
                            html.Div(
                                style={"flex": "1"},
                                children=[
                                    html.Label("Parameter X", style={"fontWeight": "600", "fontSize": "12px"}),
                                    dcc.Dropdown(id="landscape-param-x", options=[{"label": p, "value": p} for p in p_names], value=p_x, clearable=False),
                                ],
                            ),
                            html.Div(
                                style={"flex": "1"},
                                children=[
                                    html.Label("Parameter Y", style={"fontWeight": "600", "fontSize": "12px"}),
                                    dcc.Dropdown(id="landscape-param-y", options=[{"label": p, "value": p} for p in p_names], value=p_y, clearable=False),
                                ],
                            ),
                        ],
                    ),
                    html.Div(
                        style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "20px"},
                        children=[
                            dcc.Graph(id="contour-graph"),
                            dcc.Graph(id="ridge-graph"),
                        ],
                    ),
                ]
            )

        # TAB 3: CORRELATIONS & FFSAS
        elif tab_name == "tab-correlations":
            fig_corr = plot_correlation_matrix(fit_res.param_names, fit_res.correlation_matrix)
            fig_sloppy = plot_sloppy_directions(fit_res.eigenvalues, fit_res.eigenvectors, fit_res.param_names)

            table_rows = metric.get_summary_table()
            table_header = html.Thead(
                html.Tr([html.Th(k, style={"padding": "8px", "borderBottom": "2px solid #cbd5e1", "textAlign": "left", "fontSize": "12px"}) for k in table_rows[0].keys()])
            )
            table_body = html.Tbody(
                [
                    html.Tr(
                        [html.Td(f"{val:.3g}" if isinstance(val, float) else str(val), style={"padding": "8px", "borderBottom": "1px solid #e2e8f0", "fontSize": "12px"}) for val in row.values()]
                    )
                    for row in table_rows
                ]
            )

            answers = metric.answer_scientific_questions()
            qa_elements = [
                html.Div(
                    style={"marginBottom": "12px", "padding": "10px 14px", "backgroundColor": "#ffffff", "border": "1px solid #e2e8f0", "borderRadius": "6px"},
                    children=[
                        html.Div(f"❓ {q}", style={"fontWeight": "600", "fontSize": "13px", "color": "#0f172a"}),
                        html.Div(f"{ans['explanation']}", style={"fontSize": "12px", "color": "#334155", "marginTop": "4px"}),
                    ],
                )
                for q, ans in [
                    ("Is the fitted solution unique?", answers["is_unique"]),
                    ("Which parameters are correlated?", answers["correlated_parameters"]),
                    ("Where are the flat / sloppy directions?", answers["flat_directions"]),
                    ("Are multiple minima present?", answers["multiple_minima"]),
                    ("Which combinations are physically constrained?", answers["physically_constrained"]),
                    ("How many significantly different models fit equally well?", answers["equivalent_models"]),
                ]
            ]

            return html.Div(
                children=[
                    html.Div(
                        style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "20px", "marginBottom": "20px"},
                        children=[
                            dcc.Graph(figure=fig_corr),
                            dcc.Graph(figure=fig_sloppy),
                        ],
                    ),
                    html.H3("FFSAS Identifiability & Sensitivity Metrics", style={"fontSize": "15px", "margin": "16px 0 10px 0"}),
                    html.Table([table_header, table_body], style={"width": "100%", "borderCollapse": "collapse", "backgroundColor": "#ffffff", "borderRadius": "8px", "overflow": "hidden", "boxShadow": "0 1px 3px rgba(0,0,0,0.05)"}),
                    html.H3("Scientific Landscape Assessment", style={"fontSize": "15px", "margin": "24px 0 10px 0"}),
                    html.Div(qa_elements),
                ]
            )

        # TAB 4: MANIFOLD / SOLUTION CLOUD
        elif tab_name == "tab-manifold":
            fig_cloud = plot_solution_cloud(
                disp_embs,
                disp_chi2s,
                disp_samples,
                fit_res.param_names,
                method="UMAP",
                display_title=f"Interactive Solution Cloud: {range_label} ({n_selected_pts} Points)",
                candidate_minima=getattr(fit_res, "candidate_minima", None),
            )

            return html.Div(
                children=[
                    html.Div(
                        style={"display": "flex", "justifyContent": "space-between", "alignItems": "center", "marginBottom": "10px"},
                        children=[
                            html.Span(f"Displaying {n_selected_pts} / {len(samples)} solutions matching {range_label}", style={"fontWeight": "600", "fontSize": "13px", "color": color_badge}),
                            html.Span("Click any point to inspect exact parameters and overlay its model curve on the Data tab", style={"fontSize": "12px", "color": "#64748b"}),
                        ],
                    ),
                    dcc.Graph(id="solution-cloud-graph", figure=fig_cloud, config={"displayModeBar": True}),
                    html.Div(id="cloud-click-details", style={"marginTop": "14px"}),
                ]
            )

    # Callback for 2D contour slice and ridge tracker
    @app.callback(
        [Output("contour-graph", "figure"), Output("ridge-graph", "figure")],
        [
            Input("landscape-param-x", "value"),
            Input("landscape-param-y", "value"),
            Input("solution-display-choice", "value"),
            Input("custom-chi2-min", "value"),
            Input("custom-chi2-max", "value"),
        ],
        State("session-id", "data"),
    )
    def update_landscape_graphs(
        param_x,
        param_y,
        solution_display_choice,
        custom_chi2_min,
        custom_chi2_max,
        session_id,
    ):
        if session_id not in SESSION_CACHE or not param_x or not param_y:
            return go.Figure(), go.Figure()

        data = SESSION_CACHE[session_id]
        sampler = data["sampler"]
        fit_res = data["fit_result"]
        samples = data["samples"]
        chi2s = data["chi2s"]
        delta_chi2 = data["delta_chi2"]

        best_x = fit_res.params[param_x]
        best_y = fit_res.params[param_y]

        span_x = max(abs(best_x) * 0.4, 1.0)
        span_y = max(abs(best_y) * 0.4, 1.0)

        x_range = (max(best_x - span_x, 1e-4), best_x + span_x)
        y_range = (max(best_y - span_y, 1e-4), best_y + span_y)

        # Filter points by active display choice
        choice = solution_display_choice or data.get("solution_display_choice", "narrow")
        if choice == "narrow":
            min_c, max_c = 0.0, 12.0
            range_label = "Narrow Solution (χ² < 12)"
        elif choice == "basin":
            min_c, max_c = 0.0, 100.0
            range_label = "Large Basin (χ² < 100)"
        elif choice == "custom":
            c_min = custom_chi2_min if custom_chi2_min is not None else data.get("custom_chi2_min", 0.0)
            c_max = custom_chi2_max if custom_chi2_max is not None else data.get("custom_chi2_max", 25.0)
            min_c = float(c_min if c_min is not None else 0.0)
            max_c = float(c_max if c_max is not None else 25.0)
            range_label = f"Custom Range (χ² ∈ [{min_c:.1f}, {max_c:.1f}])"
        else:
            min_c, max_c = 0.0, 12.0
            range_label = "Narrow Solution (χ² < 12)"

        mask = (chi2s >= min_c) & (chi2s <= max_c)
        r_samples = samples[mask] if np.any(mask) else samples
        r_chi2s = chi2s[mask] if np.any(mask) else chi2s

        xx, yy, zz = sampler.sample_grid_2d(param_x, param_y, x_range, y_range, grid_res=35)
        fig_contour = plot_chi2_contour(xx, yy, zz, param_x, param_y, best_x, best_y, fit_res.chi2_min, delta_chi2=delta_chi2)
        fig_ridge = plot_ridge_valley(
            r_samples,
            fit_res.param_names,
            param_x,
            param_y,
            fit_res.params,
            r_chi2s,
            delta_chi2=delta_chi2,
            candidate_minima=getattr(fit_res, "candidate_minima", None),
            display_title=f"Manifold Tracker: {param_x} vs {param_y} ({range_label})",
        )

        return fig_contour, fig_ridge

    # Callback for candidate local minima selection dropdown
    @app.callback(
        [Output("selected-candidate-store", "data", allow_duplicate=True), Output("candidate-details-text", "children")],
        Input("candidate-minima-dropdown", "value"),
        State("session-id", "data"),
        prevent_initial_call=True,
    )
    def on_candidate_minima_selected(cand_val, session_id):
        if not cand_val or cand_val == "none" or session_id not in SESSION_CACHE:
            return None, ""
        data = SESSION_CACHE[session_id]
        fit_res = data.get("fit_result")
        if not fit_res or not getattr(fit_res, "candidate_minima", None):
            return None, ""
        for c in fit_res.candidate_minima:
            if f"cand_{c['candidate_id']}" == cand_val:
                p_text = " | ".join([f"{k} = {v:.4g}" for k, v in list(c["params"].items())[:4]])
                chi2_val = float(c.get("chi2_refined", c.get("chi2", 0.0)))
                return (
                    {
                        "index": c["candidate_id"],
                        "chi2": chi2_val,
                        "params": c["params"],
                    },
                    f"Selected Candidate #{c['candidate_id']} (χ² = {chi2_val:.3f}): {p_text}",
                )
        return None, ""

    # Callback for clicking points in the Solution Cloud
    @app.callback(
        [Output("selected-candidate-store", "data"), Output("cloud-click-details", "children")],
        Input("solution-cloud-graph", "clickData"),
        State("session-id", "data"),
    )
    def on_cloud_point_clicked(click_data, session_id):
        if not click_data or session_id not in SESSION_CACHE:
            return None, html.Div()

        pt = click_data["points"][0]
        custom_data = pt.get("customdata", [])
        if not custom_data:
            return None, html.Div()

        idx = int(custom_data[0])
        data = SESSION_CACHE[session_id]
        samples = data["samples"]
        chi2s = data["chi2s"]
        fit_res = data["fit_result"]

        sample_row = samples[idx]
        chi2_val = float(chi2s[idx])

        p_dict = {name: float(sample_row[i]) for i, name in enumerate(fit_res.param_names)}

        details_card = html.Div(
            style={
                "padding": "14px 18px",
                "backgroundColor": "#f0fdf4",
                "border": "1px solid #bbf7d0",
                "borderRadius": "8px",
                "boxShadow": "0 1px 2px rgba(0,0,0,0.05)",
            },
            children=[
                html.Div(
                    style={"display": "flex", "justifyContent": "space-between", "alignItems": "center"},
                    children=[
                        html.Span(f"Selected Candidate Point #{idx+1} (χ² = {chi2_val:.3f})", style={"fontWeight": "700", "fontSize": "13px", "color": "#166534"}),
                        html.Span("✅ Automatically Loaded to Data Tab", style={"fontSize": "12px", "color": "#15803d", "fontWeight": "600"}),
                    ],
                ),
                html.Div(
                    style={"display": "flex", "flexWrap": "wrap", "gap": "14px", "marginTop": "8px"},
                    children=[
                        html.Span(f"{k}: {v:.4g}", style={"backgroundColor": "#ffffff", "padding": "4px 8px", "borderRadius": "4px", "border": "1px solid #dcfce7", "fontSize": "12px"})
                        for k, v in p_dict.items()
                    ],
                ),
            ],
        )

        store_payload = {"index": idx, "chi2": chi2_val, "params": p_dict}
        return store_payload, details_card

    # Download HDF5
    @app.callback(
        Output("download-h5", "data"),
        Input("btn-export-h5", "n_clicks"),
        State("session-id", "data"),
        prevent_initial_call=True,
    )
    def trigger_h5_download(n_clicks, session_id):
        if session_id not in SESSION_CACHE:
            return None

        data = SESSION_CACHE[session_id]
        tmp_dir = tempfile.gettempdir()
        filepath = os.path.join(tmp_dir, f"sle_{data['fit_result'].model_name}_landscape.h5")
        export_to_hdf5(filepath, data["fit_result"], embeddings=data["embeddings"], evaluator=data["evaluator"])
        return dcc.send_file(filepath)

    # Download PDF
    @app.callback(
        Output("download-pdf", "data"),
        Input("btn-export-pdf", "n_clicks"),
        State("session-id", "data"),
        prevent_initial_call=True,
    )
    def trigger_pdf_download(n_clicks, session_id):
        if session_id not in SESSION_CACHE:
            return None

        data = SESSION_CACHE[session_id]
        tmp_dir = tempfile.gettempdir()
        filepath = os.path.join(tmp_dir, f"sle_{data['fit_result'].model_name}_report.pdf")
        export_to_pdf(
            filepath,
            data["fit_result"],
            data["metric"],
            evaluator=data["evaluator"],
            embeddings=data["embeddings"],
        )
        return dcc.send_file(filepath)

    return app


def run_app(host: str = "127.0.0.1", port: int = 8050, debug: bool = False):
    """Run Dash application server."""
    app = create_app()
    app.run(host=host, port=port, debug=debug)


if __name__ == "__main__":
    run_app(debug=True)
