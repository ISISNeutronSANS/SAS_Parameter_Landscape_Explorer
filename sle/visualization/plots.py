"""
Plotly visualization functions for SAS Landscape Explorer.
Implements:
1. 1D Data and Fit with Residuals
2. 2D χ² Contour Maps
3. Correlation Matrix Heatmap
4. Sloppy Direction Eigenmode Viewer
5. Ridge/Valley Tracker (Best-Fit Manifold)
6. Interactive Solution Cloud (UMAP/PCA with click-inspection)
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def plot_data_and_fit(
    q: np.ndarray,
    i_exp: np.ndarray,
    di_exp: np.ndarray,
    i_fit: np.ndarray,
    i_test: Optional[np.ndarray] = None,
    test_label: str = "Test Candidate",
    model_name: str = "Model",
    fit_label: str = "Best Fit",
) -> go.Figure:
    """
    1D scattering data, best fit curve, and test curve with residuals.
    """
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.72, 0.28],
        subplot_titles=[f"Scattering Intensity ({model_name})", "Weighted Residuals (I_calc - I_exp) / σ"],
    )

    # Experimental points with error bars
    fig.add_trace(
        go.Scatter(
            x=q,
            y=i_exp,
            error_y=dict(type="data", array=di_exp, visible=True, thickness=1, width=2, color="rgba(120, 140, 160, 0.5)"),
            mode="markers",
            name="Experiment",
            marker=dict(color="#3b82f6", size=5, symbol="circle-open", line=dict(width=1.5)),
        ),
        row=1,
        col=1,
    )

    # Best fit curve
    fig.add_trace(
        go.Scatter(
            x=q,
            y=i_fit,
            mode="lines",
            name=fit_label,
            line=dict(color="#10b981", width=2.5),
        ),
        row=1,
        col=1,
    )

    # Optional interactive test candidate curve
    if i_test is not None:
        fig.add_trace(
            go.Scatter(
                x=q,
                y=i_test,
                mode="lines",
                name=test_label,
                line=dict(color="#f59e0b", width=2, dash="dash"),
            ),
            row=1,
            col=1,
        )

    # Residuals for best fit
    res_fit = (i_fit - i_exp) / di_exp
    fig.add_trace(
        go.Scatter(
            x=q,
            y=res_fit,
            mode="markers",
            name="Best Fit Residuals",
            marker=dict(color="#10b981", size=4),
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    # Residuals for test candidate
    if i_test is not None:
        res_test = (i_test - i_exp) / di_exp
        fig.add_trace(
            go.Scatter(
                x=q,
                y=res_test,
                mode="markers",
                name=f"{test_label} Residuals",
                marker=dict(color="#f59e0b", size=4, symbol="diamond"),
                showlegend=False,
            ),
            row=2,
            col=1,
        )

    # Reference lines on residuals
    fig.add_hline(y=0.0, line_dash="solid", line_color="gray", line_width=1, row=2, col=1)
    fig.add_hline(y=2.0, line_dash="dot", line_color="rgba(239, 68, 68, 0.6)", line_width=1, row=2, col=1)
    fig.add_hline(y=-2.0, line_dash="dot", line_color="rgba(239, 68, 68, 0.6)", line_width=1, row=2, col=1)

    fig.update_xaxes(type="log", title_text="Q (Å⁻¹)", row=2, col=1)
    fig.update_xaxes(type="log", row=1, col=1)
    fig.update_yaxes(type="log", title_text="Intensity I(Q) (cm⁻¹)", row=1, col=1)
    fig.update_yaxes(title_text="Residual (σ)", row=2, col=1)

    fig.update_layout(
        template="plotly_white",
        height=580,
        margin=dict(l=60, r=30, t=40, b=40),
        legend=dict(x=0.02, y=0.98, bgcolor="rgba(255,255,255,0.85)"),
    )
    return fig


def plot_chi2_contour(
    xx: np.ndarray,
    yy: np.ndarray,
    zz: np.ndarray,
    param_x: str,
    param_y: str,
    best_x: float,
    best_y: float,
    chi2_min: float,
    delta_chi2: float = 1.0,
) -> go.Figure:
    """
    2D χ² contour slice showing local topology, best fit, and the valley of equivalent solutions.
    """
    fig = go.Figure()

    # Log10-scale heatmap or contour for high dynamic range
    z_log = np.log10(np.maximum(zz, 1e-6))
    fig.add_trace(
        go.Contour(
            x=xx[0, :],
            y=yy[:, 0],
            z=zz,
            colorscale="Viridis",
            reversescale=True,
            contours=dict(
                coloring="heatmap",
                showlabels=True,
                labelfont=dict(size=11, color="white"),
            ),
            colorbar=dict(title="χ²"),
            name="χ² Landscape",
            hovertemplate=f"{param_x}: %{{x:.3f}}<br>{param_y}: %{{y:.3f}}<br>χ²: %{{z:.3f}}<extra></extra>",
        )
    )

    # Threshold contour line: χ² = χ²_min + Δχ²
    thresh = chi2_min + delta_chi2
    fig.add_trace(
        go.Contour(
            x=xx[0, :],
            y=yy[:, 0],
            z=zz,
            showscale=False,
            contours=dict(
                start=thresh,
                end=thresh,
                size=1.0,
                coloring="lines",
            ),
            line=dict(color="#ef4444", width=3, dash="dash"),
            name=f"Manifold (χ² ≤ {thresh:.2f})",
        )
    )

    # Best-fit point marker
    fig.add_trace(
        go.Scatter(
            x=[best_x],
            y=[best_y],
            mode="markers+text",
            marker=dict(symbol="star", size=16, color="#ef4444", line=dict(color="white", width=1.5)),
            text=["Best Fit"],
            textposition="top center",
            name=f"Minimum (χ²={chi2_min:.2f})",
        )
    )

    fig.update_layout(
        title=f"χ² Contour Map: {param_x} vs {param_y}",
        xaxis_title=param_x,
        yaxis_title=param_y,
        template="plotly_white",
        height=540,
        margin=dict(l=60, r=40, t=50, b=50),
    )
    return fig


def plot_correlation_matrix(
    param_names: List[str],
    corr_matrix: np.ndarray,
) -> go.Figure:
    """
    Correlation matrix heatmap displaying parameter co-variances and degeneracies.
    """
    text_matrix = [[f"{corr_matrix[i, j]:+.2f}" for j in range(len(param_names))] for i in range(len(param_names))]

    fig = go.Figure(
        data=go.Heatmap(
            z=corr_matrix,
            x=param_names,
            y=param_names,
            colorscale="RdBu_r",
            zmin=-1.0,
            zmax=1.0,
            text=text_matrix,
            texttemplate="%{text}",
            textfont=dict(size=12),
            colorbar=dict(title="Correlation (r)"),
            hovertemplate="Param 1: %{y}<br>Param 2: %{x}<br>Correlation: %{z:.3f}<extra></extra>",
        )
    )

    fig.update_layout(
        title="Parameter Correlation Matrix (Cramer-Rao Covariance)",
        template="plotly_white",
        height=480,
        margin=dict(l=80, r=40, t=50, b=60),
    )
    return fig


def plot_sloppy_directions(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    param_names: List[str],
) -> go.Figure:
    """
    Sloppy Direction Viewer: Eigenvalue spectrum and eigenvector parameter loadings.
    """
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Hessian Eigenvalue Spectrum (Stiff → Sloppy)", "Eigenmode Parameter Loadings (v_ik²)"],
        horizontal_spacing=0.12,
    )

    n_modes = len(eigenvalues)
    mode_labels = [f"Mode #{i+1}" for i in range(n_modes)]
    ev_pos = np.maximum(eigenvalues, 1e-12)
    max_ev = max(float(ev_pos[0]), 1e-12)
    rel_stiff = ev_pos / max_ev

    # Color code bars: blue for stiff (>0.01), red/orange for sloppy (<0.01)
    bar_colors = ["#2563eb" if (ev / max_ev) >= 0.01 else "#ef4444" for ev in ev_pos]

    fig.add_trace(
        go.Bar(
            x=mode_labels,
            y=ev_pos,
            marker_color=bar_colors,
            text=[f"rel: {r:.1e}" for r in rel_stiff],
            textposition="auto",
            name="Curvature λ_i",
            hovertemplate="Mode: %{x}<br>Eigenvalue λ: %{y:.3e}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # Loadings heatmap: square of eigenvector components
    loadings = (eigenvectors**2).T  # (n_modes, n_params)
    text_load = [[f"{loadings[i, j]*100:.0f}%" for j in range(len(param_names))] for i in range(n_modes)]

    fig.add_trace(
        go.Heatmap(
            z=loadings,
            x=param_names,
            y=mode_labels,
            colorscale="Blues",
            zmin=0.0,
            zmax=1.0,
            text=text_load,
            texttemplate="%{text}",
            textfont=dict(size=11),
            colorbar=dict(title="Loading v²", x=1.02),
            hovertemplate="Mode: %{y}<br>Parameter: %{x}<br>Participation: %{z:.3f}<extra></extra>",
        ),
        row=1,
        col=2,
    )

    fig.update_yaxes(type="log", title_text="Eigenvalue (Curvature)", row=1, col=1)
    fig.update_layout(
        template="plotly_white",
        height=480,
        showlegend=False,
        margin=dict(l=60, r=50, t=50, b=50),
    )
    return fig


def plot_ridge_valley(
    manifold_samples: np.ndarray,
    param_names: List[str],
    param_x: str,
    param_y: str,
    best_params: Dict[str, float],
    chi2_vals: np.ndarray,
    delta_chi2: float = 1.0,
    candidate_minima: Optional[List[Dict[str, Any]]] = None,
    display_title: Optional[str] = None,
) -> go.Figure:
    """
    Ridge/Valley Tracker: Maps points belonging to the best-fit manifold χ² < χ²_min + Δχ².
    """
    idx_x = param_names.index(param_x)
    idx_y = param_names.index(param_y)

    x_pts = manifold_samples[:, idx_x]
    y_pts = manifold_samples[:, idx_y]

    fig = go.Figure()

    # Scatter of accepted manifold points
    fig.add_trace(
        go.Scatter(
            x=x_pts,
            y=y_pts,
            mode="markers",
            marker=dict(
                size=6,
                color=chi2_vals,
                colorscale="Viridis",
                colorbar=dict(title="χ²"),
                opacity=0.75,
            ),
            name="Manifold Points",
            hovertemplate=f"{param_x}: %{{x:.3f}}<br>{param_y}: %{{y:.3f}}<br>χ²: %{{marker.color:.3f}}<extra></extra>",
        )
    )

    # Highlight candidate local minima if available
    if candidate_minima:
        cand_x, cand_y, cand_text = [], [], []
        for c in candidate_minima:
            c_params = c.get("params", {})
            if not c.get("is_global", False) and param_x in c_params and param_y in c_params:
                cand_x.append(c_params[param_x])
                cand_y.append(c_params[param_y])
                c_chi2 = c.get("chi2_refined", c.get("chi2", 0.0))
                cand_text.append(f"Cand #{c.get('candidate_id', '?')} (χ²={c_chi2:.2f})")
        if cand_x:
            fig.add_trace(
                go.Scatter(
                    x=cand_x,
                    y=cand_y,
                    mode="markers+text",
                    marker=dict(symbol="diamond", size=13, color="#f59e0b", line=dict(color="#b45309", width=1.5)),
                    text=cand_text,
                    textposition="bottom center",
                    name="Candidate Local Minima",
                    hovertemplate=f"{param_x}: %{{x:.3f}}<br>{param_y}: %{{y:.3f}}<br>%{{text}}<extra></extra>",
                )
            )

    # Highlight best fit
    fig.add_trace(
        go.Scatter(
            x=[best_params[param_x]],
            y=[best_params[param_y]],
            mode="markers+text",
            marker=dict(symbol="star", size=18, color="#ef4444", line=dict(color="white", width=2)),
            text=["Best Fit"],
            textposition="top center",
            name="Best Fit Minimum",
        )
    )

    plot_title = display_title or f"Best-Fit Manifold / Valley: {param_x} vs {param_y} (Δχ² ≤ {delta_chi2})"
    fig.update_layout(
        title=plot_title,
        xaxis_title=param_x,
        yaxis_title=param_y,
        template="plotly_white",
        height=520,
        margin=dict(l=60, r=40, t=50, b=50),
    )
    return fig


def compute_manifold_embeddings(
    samples: np.ndarray,
    method: str = "UMAP",
    random_state: int = 42,
) -> np.ndarray:
    """
    Compute 2D embedding coordinates for parameter sets using UMAP or PCA.
    """
    if len(samples) < 5:
        # Trivial fallback for very few points
        return samples[:, :2] if samples.shape[1] >= 2 else np.zeros((len(samples), 2))

    # Standardize parameters before projection
    scaler = StandardScaler()
    scaled_x = scaler.fit_transform(samples)

    if method.upper() == "UMAP":
        try:
            import umap

            n_neighbors = min(15, len(samples) - 1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                reducer = umap.UMAP(
                    n_neighbors=n_neighbors,
                    min_dist=0.1,
                    n_components=2,
                    random_state=random_state,
                    compatibility_layout=True,
                )
                embeddings = reducer.fit_transform(scaled_x)
                return embeddings
        except Exception:
            # Fallback to PCA if UMAP fails
            pass

    pca = PCA(n_components=2, random_state=random_state)
    return pca.fit_transform(scaled_x)


def plot_solution_cloud(
    embeddings: np.ndarray,
    chi2_vals: np.ndarray,
    samples: np.ndarray,
    param_names: List[str],
    method: str = "UMAP",
    display_title: Optional[str] = None,
    candidate_minima: Optional[List[Dict[str, Any]]] = None,
) -> go.Figure:
    """
    Interactive Solution Cloud:
    2D projection (UMAP or PCA) of parameter configurations colored by χ².
    Clicking any point allows inspecting and overlaying that model candidate.
    """
    # Create hover information with all parameter values
    hover_texts = []
    custom_data = []

    for i in range(len(samples)):
        p_pairs = [f"{name}={samples[i, j]:.3g}" for j, name in enumerate(param_names)]
        hover_str = f"<b>Point #{i+1}</b><br>χ²: {chi2_vals[i]:.3f}<br>" + "<br>".join(p_pairs[:5])
        hover_texts.append(hover_str)
        # customdata stores the point index and sample array
        custom_data.append([i] + samples[i].tolist())

    axis_name = "UMAP" if method.upper() == "UMAP" else "PCA"

    fig = go.Figure(
        data=go.Scatter(
            x=embeddings[:, 0],
            y=embeddings[:, 1],
            mode="markers",
            marker=dict(
                size=7,
                color=chi2_vals,
                colorscale="Plasma",
                colorbar=dict(title="χ²"),
                showscale=True,
                opacity=0.85,
                line=dict(width=0.5, color="rgba(0,0,0,0.3)"),
            ),
            text=hover_texts,
            hoverinfo="text",
            customdata=custom_data,
            name="Solution Candidates",
        )
    )

    plot_title = display_title or f"Interactive Solution Cloud ({axis_name} Projection of Parameter Manifold)"
    fig.update_layout(
        title=plot_title,
        xaxis_title=f"{axis_name} Dimension 1",
        yaxis_title=f"{axis_name} Dimension 2",
        template="plotly_white",
        height=540,
        margin=dict(l=50, r=40, t=50, b=50),
    )
    return fig
