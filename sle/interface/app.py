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

# In-memory session store for large numpy arrays
SESSION_CACHE: Dict[str, Any] = {}


def create_app() -> dash.Dash:
    """Build and return configured Dash application."""
    app = dash.Dash(
        __name__,
        title="SAS Landscape Explorer",
        suppress_callback_exceptions=True,
    )

    # Global modern CSS styling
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
                            "width": "320px",
                            "backgroundColor": "#ffffff",
                            "borderRight": "1px solid #e2e8f0",
                            "padding": "20px",
                            "boxSizing": "border-box",
                            "display": "flex",
                            "flexDirection": "column",
                            "gap": "18px",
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
                            # Data Source
                            html.Div(
                                children=[
                                    html.Label("Data Source", style={"fontWeight": "600", "fontSize": "13px", "display": "block", "marginBottom": "6px"}),
                                    dcc.RadioItems(
                                        id="data-source-radio",
                                        options=[
                                            {"label": "Synthetic Benchmark", "value": "synthetic"},
                                            {"label": "Upload SAS Data File", "value": "upload"},
                                        ],
                                        value="synthetic",
                                        labelStyle={"display": "block", "fontSize": "13px", "marginBottom": "4px"},
                                    ),
                                    html.Div(
                                        id="upload-container",
                                        style={"display": "none", "marginTop": "8px"},
                                        children=[
                                            dcc.Upload(
                                                id="upload-data",
                                                children=html.Div(["Drag & Drop or ", html.A("Browse File (.dat, .txt)")]),
                                                style={
                                                    "width": "100%",
                                                    "height": "50px",
                                                    "lineHeight": "50px",
                                                    "borderWidth": "1px",
                                                    "borderStyle": "dashed",
                                                    "borderColor": "#cbd5e1",
                                                    "borderRadius": "6px",
                                                    "textAlign": "center",
                                                    "fontSize": "12px",
                                                    "color": "#64748b",
                                                },
                                            ),
                                            html.Div(id="upload-filename", style={"fontSize": "11px", "color": "#10b981", "marginTop": "4px"}),
                                        ],
                                    ),
                                ]
                            ),
                            # Parameters to Fit Checklist
                            html.Div(
                                children=[
                                    html.Label("Fitted Parameters", style={"fontWeight": "600", "fontSize": "13px", "display": "block", "marginBottom": "6px"}),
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
                                    html.Label("Landscape Exploration Settings", style={"fontWeight": "600", "fontSize": "13px", "display": "block", "marginBottom": "6px"}),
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
                                        max=5.0,
                                        step=0.1,
                                        value=1.0,
                                        marks={0.1: "0.1", 1.0: "1.0", 3.0: "3.0", 5.0: "5.0"},
                                    ),
                                    html.Div(
                                        style={"display": "flex", "justifyContent": "space-between", "fontSize": "12px", "marginTop": "10px", "marginBottom": "4px"},
                                        children=[
                                            html.Span("Samples Count:"),
                                            html.Span(id="samples-count-label", children="2000"),
                                        ],
                                    ),
                                    dcc.Slider(
                                        id="samples-slider",
                                        min=500,
                                        max=5000,
                                        step=500,
                                        value=2000,
                                        marks={500: "500", 2000: "2k", 5000: "5k"},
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
                                    "marginTop": "8px",
                                    "boxShadow": "0 2px 4px rgba(16, 185, 129, 0.2)",
                                },
                            ),
                            # Execution Status Indicator
                            dcc.Loading(
                                id="loading-spinner",
                                type="circle",
                                children=html.Div(id="status-output", style={"fontSize": "12px", "color": "#64748b", "textAlign": "center"}),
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
        Output("upload-container", "style"),
        Input("data-source-radio", "value"),
    )
    def toggle_upload_visibility(source_type):
        if source_type == "upload":
            return {"display": "block", "marginTop": "8px"}
        return {"display": "none"}

    @app.callback(
        Output("upload-filename", "children"),
        Input("upload-data", "filename"),
    )
    def update_uploaded_filename(filename):
        if filename:
            return f"Loaded: {filename}"
        return ""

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
        Input("model-dropdown", "value"),
    )
    def update_parameters_for_model(model_name):
        ev = ModelEvaluator(model_name)
        candidates = [
            p
            for p in ev.default_params.keys()
            if not p.endswith("_pd") and not p.endswith("_pd_n") and not p.endswith("_pd_nsigma") and "sld" not in p
        ]
        # Always prioritize primary geometrical parameters + scale
        options = [{"label": f" {p}", "value": p} for p in candidates]
        default_selected = [p for p in candidates if p in ["radius", "length", "scale", "radius_polar", "radius_equatorial", "thickness"]]
        if not default_selected and candidates:
            default_selected = candidates[:2]
        return options, default_selected

    @app.callback(
        [
            Output("status-output", "children"),
            Output("verdict-banner", "style"),
            Output("verdict-text", "children"),
            Output("session-id", "data"),
        ],
        Input("btn-run-analysis", "n_clicks"),
        [
            State("model-dropdown", "value"),
            State("data-source-radio", "value"),
            State("upload-data", "contents"),
            State("params-checklist", "value"),
            State("delta-chi2-slider", "value"),
            State("samples-slider", "value"),
            State("session-id", "data"),
        ],
        prevent_initial_call=False,
    )
    def run_fitting_and_sampling(n_clicks, model_name, data_source, upload_contents, selected_params, delta_chi2, n_samples, session_id):
        # Prepare data
        data_obj = None
        if data_source == "upload" and upload_contents:
            try:
                content_type, content_string = upload_contents.split(",")
                decoded = base64.b64decode(content_string).decode("utf-8")
                lines = [line.strip() for line in decoded.splitlines() if line.strip() and not line.startswith("#")]
                arr = np.genfromtxt(io.StringIO("\n".join(lines)))
                data_obj = prepare_sas_data(arr)
            except Exception:
                data_obj = None

        ev = ModelEvaluator(model_name, data=data_obj)

        fit_params = selected_params if selected_params else ["radius", "scale"]
        # Ensure fit_params valid
        fit_params = [p for p in fit_params if p in ev.default_params]
        if not fit_params:
            fit_params = [list(ev.default_params.keys())[0]]

        sampler = LandscapeSampler(ev, fit_params=fit_params)
        fit_res = sampler.fit()

        # Sample manifold
        samples, chi2s = sampler.sample_manifold(fit_res, delta_chi2=delta_chi2, n_samples=n_samples)
        ridge_info = sampler.trace_ridge_valley(fit_res, delta_chi2=delta_chi2)

        # FFSAS Identifiability Metrics
        metric = LandscapeMetric(fit_res)

        # Compute UMAP embeddings
        embs = compute_manifold_embeddings(samples, method="UMAP")

        # Cache in memory
        SESSION_CACHE[session_id] = {
            "evaluator": ev,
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

        return (
            f"Fit Complete: χ²_min = {fit_res.chi2_min:.3f} ({len(samples)} manifold points)",
            banner_style,
            fit_res.summary_text,
            session_id,
        )

    # Render Content for Tabs
    @app.callback(
        Output("tab-content", "children"),
        [
            Input("main-tabs", "value"),
            Input("status-output", "children"),
            Input("selected-candidate-store", "data"),
        ],
        State("session-id", "data"),
    )
    def render_tab_content(tab_name, status_str, selected_candidate, session_id):
        if session_id not in SESSION_CACHE:
            return html.Div("Please click 'Run Fit & Landscape Analysis' to begin.", style={"color": "#64748b", "padding": "20px"})

        data = SESSION_CACHE[session_id]
        ev = data["evaluator"]
        fit_res = data["fit_result"]
        metric = data["metric"]
        samples = data["samples"]
        chi2s = data["chi2s"]
        embs = data["embeddings"]
        delta_chi2 = data["delta_chi2"]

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
            )

            candidate_info = html.Div(
                style={"marginTop": "10px", "padding": "12px", "backgroundColor": "#fffbeb", "border": "1px solid #fde68a", "borderRadius": "6px", "fontSize": "13px"},
                children=[
                    html.B("Candidate from Manifold: "),
                    html.Span(f"χ² = {selected_candidate['chi2']:.3f} | " if selected_candidate else "None selected. Click any point in the Solution Cloud tab to overlay here!"),
                    html.Span(", ".join([f"{k}={v:.3g}" for k, v in selected_candidate["params"].items()]) if selected_candidate else ""),
                ],
            )

            return html.Div(
                children=[
                    dcc.Graph(figure=fig_data, config={"displayModeBar": True}),
                    candidate_info,
                ]
            )

        # TAB 2: LANDSCAPE (2D CONTOURS)
        elif tab_name == "tab-landscape":
            p_names = fit_res.param_names
            p_x = p_names[0]
            p_y = p_names[1] if len(p_names) > 1 else p_names[0]

            return html.Div(
                children=[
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

            # Table of FFSAS Metrics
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

            # Scientific QA Accordion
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
            fig_cloud = plot_solution_cloud(embs, chi2s, samples, fit_res.param_names, method="UMAP")

            return html.Div(
                children=[
                    html.P(
                        "Interactive Solution Cloud: Each point represents an equivalent solution candidate within the best-fit manifold (χ² ≤ χ²_min + Δχ²). "
                        "Click any point to inspect its exact parameters and overlay its model curve on the Data tab.",
                        style={"fontSize": "13px", "color": "#475569", "marginBottom": "12px"},
                    ),
                    dcc.Graph(id="solution-cloud-graph", figure=fig_cloud, config={"displayModeBar": True}),
                    html.Div(id="cloud-click-details", style={"marginTop": "14px"}),
                ]
            )

    # Callback for 2D contour slice and ridge tracker
    @app.callback(
        [Output("contour-graph", "figure"), Output("ridge-graph", "figure")],
        [Input("landscape-param-x", "value"), Input("landscape-param-y", "value")],
        State("session-id", "data"),
    )
    def update_landscape_graphs(param_x, param_y, session_id):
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

        # Determine reasonable grid span around best fit
        span_x = max(abs(best_x) * 0.4, 1.0)
        span_y = max(abs(best_y) * 0.4, 1.0)

        x_range = (max(best_x - span_x, 1e-4), best_x + span_x)
        y_range = (max(best_y - span_y, 1e-4), best_y + span_y)

        xx, yy, zz = sampler.sample_grid_2d(param_x, param_y, x_range, y_range, grid_res=35)
        fig_contour = plot_chi2_contour(xx, yy, zz, param_x, param_y, best_x, best_y, fit_res.chi2_min, delta_chi2=delta_chi2)

        fig_ridge = plot_ridge_valley(samples, fit_res.param_names, param_x, param_y, fit_res.params, chi2s, delta_chi2=delta_chi2)

        return fig_contour, fig_ridge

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
