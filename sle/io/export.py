"""
Export module for SAS Landscape Explorer.
Supports:
1. Structured HDF5 dataset export (parameter_sets, chi2, embeddings, covariance, hessian)
2. Comprehensive PDF summary report using ReportLab
"""

from __future__ import annotations

import datetime
import io
import os
from typing import Any, Dict, List, Optional

import h5py
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/CLI
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from ..core.metrics import LandscapeMetric
from ..core.sampler import FitResult


def export_to_hdf5(
    filepath: str,
    fit_result: FitResult,
    embeddings: Optional[np.ndarray] = None,
    evaluator: Optional[Any] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Export full fit results, landscape topology, and solution manifold to HDF5.

    HDF5 Structure:
    /
    ├── parameters/
    │   ├── names
    │   ├── best_fit
    │   └── std_errors
    ├── landscape/
    │   ├── hessian
    │   ├── covariance
    │   ├── correlation_matrix
    │   ├── eigenvalues
    │   └── eigenvectors
    └── manifold/
        ├── parameter_sets
        ├── chi2
        └── embeddings
    """
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)

    with h5py.File(filepath, "w") as h5:
        # Root attributes
        h5.attrs["model_name"] = fit_result.model_name
        h5.attrs["chi2_min"] = fit_result.chi2_min
        h5.attrs["chi2_sum"] = fit_result.chi2_sum
        h5.attrs["timestamp"] = datetime.datetime.now().isoformat()
        h5.attrs["summary"] = fit_result.summary_text or ""
        if metadata:
            for k, v in metadata.items():
                try:
                    h5.attrs[k] = v
                except Exception:
                    pass

        # Parameters group
        p_grp = h5.create_group("parameters")
        all_p = fit_result.all_param_names if fit_result.all_param_names else list(fit_result.params.keys())
        p_grp.create_dataset("all_names", data=np.array(all_p, dtype="S"))
        p_grp.create_dataset("all_values", data=np.array([fit_result.params[k] for k in all_p], dtype=np.float64))
        p_grp.create_dataset("is_fitted", data=np.array([k in fit_result.param_names for k in all_p], dtype=bool))
        p_grp.create_dataset("names", data=np.array(fit_result.param_names, dtype="S"))
        p_grp.create_dataset("best_fit", data=np.array([fit_result.params[k] for k in fit_result.param_names], dtype=np.float64))
        p_grp.create_dataset(
            "std_errors",
            data=np.array([fit_result.std_errors.get(k, 0.0) for k in fit_result.param_names], dtype=np.float64),
        )
        if fit_result.fixed_params:
            f_names = list(fit_result.fixed_params.keys())
            p_grp.create_dataset("fixed_names", data=np.array(f_names, dtype="S"))
            p_grp.create_dataset("fixed_values", data=np.array([fit_result.fixed_params[k] for k in f_names], dtype=np.float64))

        # Landscape group
        l_grp = h5.create_group("landscape")
        l_grp.create_dataset("hessian", data=fit_result.hessian)
        l_grp.create_dataset("covariance", data=fit_result.covariance)
        l_grp.create_dataset("correlation_matrix", data=fit_result.correlation_matrix)
        l_grp.create_dataset("eigenvalues", data=fit_result.eigenvalues)
        l_grp.create_dataset("eigenvectors", data=fit_result.eigenvectors)

        # Manifold group
        m_grp = h5.create_group("manifold")
        if fit_result.manifold_samples is not None:
            m_grp.create_dataset("parameter_sets", data=fit_result.manifold_samples)
            m_grp.create_dataset("chi2", data=fit_result.manifold_chi2)
        else:
            m_grp.create_dataset("parameter_sets", data=np.empty((0, len(fit_result.param_names))))
            m_grp.create_dataset("chi2", data=np.empty((0,)))

        if embeddings is not None:
            m_grp.create_dataset("embeddings", data=embeddings)
        else:
            m_grp.create_dataset("embeddings", data=np.empty((0, 2)))

        # Data group (optional)
        if evaluator is not None and hasattr(evaluator, "data"):
            d_grp = h5.create_group("data")
            d_grp.create_dataset("q", data=evaluator.data.x)
            d_grp.create_dataset("intensity", data=evaluator.data.y)
            d_grp.create_dataset("uncertainty", data=evaluator.data.dy)

    return filepath


def _generate_report_figures(
    fit_result: FitResult,
    evaluator: Optional[Any],
    embeddings: Optional[np.ndarray],
) -> List[Image]:
    """
    Generate static matplotlib figures to embed directly in the PDF report.
    """
    flowable_images = []

    # Figure 1: 1D Fit and Correlation Matrix side-by-side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=200)

    # 1. 1D Fit
    if evaluator is not None and hasattr(evaluator, "data"):
        ax1.errorbar(
            evaluator.data.x,
            evaluator.data.y,
            yerr=evaluator.data.dy,
            fmt="o",
            ms=3,
            color="#2563eb",
            alpha=0.6,
            label="Experiment",
        )
        i_fit = evaluator.evaluate(fit_result.params)
        ax1.plot(evaluator.data.x, i_fit, color="#10b981", lw=2, label="Best Fit")
        ax1.set_xscale("log")
        ax1.set_yscale("log")
        ax1.set_xlabel("Q (Å⁻¹)")
        ax1.set_ylabel("Intensity (cm⁻¹)")
        ax1.set_title(f"Model Fit ({fit_result.model_name})")
        ax1.legend(loc="upper right", fontsize=8)
        ax1.grid(True, which="both", ls=":", alpha=0.5)

    # 2. Correlation Matrix
    p_names = fit_result.param_names
    c_mat = fit_result.correlation_matrix
    im = ax2.imshow(c_mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ax2.set_xticks(range(len(p_names)))
    ax2.set_yticks(range(len(p_names)))
    ax2.set_xticklabels(p_names, rotation=35, ha="right", fontsize=8)
    ax2.set_yticklabels(p_names, fontsize=8)
    ax2.set_title("Correlation Matrix")
    for i in range(len(p_names)):
        for j in range(len(p_names)):
            ax2.text(j, i, f"{c_mat[i, j]:+.2f}", ha="center", va="center", color="black" if abs(c_mat[i,j]) < 0.6 else "white", fontsize=7)
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    plt.tight_layout()
    buf1 = io.BytesIO()
    plt.savefig(buf1, format="png", bbox_inches="tight")
    plt.close(fig)
    buf1.seek(0)
    flowable_images.append(Image(buf1, width=480, height=200))

    # Figure 2: Eigenmodes and Solution Manifold
    if fit_result.manifold_samples is not None and embeddings is not None and len(embeddings) > 0:
        fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(10, 4.0), dpi=200)

        # Eigenvalues
        ev = np.maximum(fit_result.eigenvalues, 1e-12)
        max_ev = max(float(ev[0]), 1e-12)
        cols = ["#2563eb" if (v / max_ev) >= 0.01 else "#ef4444" for v in ev]
        ax3.bar([f"#{i+1}" for i in range(len(ev))], ev, color=cols)
        ax3.set_yscale("log")
        ax3.set_ylim(bottom=max(float(np.min(ev)) * 0.5, 1e-12))
        ax3.set_title("Hessian Eigenvalues (Stiff → Sloppy)")
        ax3.set_ylabel("Curvature λ")
        ax3.grid(True, axis="y", ls=":", alpha=0.5)

        # Solution Cloud
        sc = ax4.scatter(embeddings[:, 0], embeddings[:, 1], c=fit_result.manifold_chi2, cmap="plasma", s=15, alpha=0.8)
        ax4.set_title("Interactive Solution Cloud (UMAP)")
        ax4.set_xlabel("Dim 1")
        ax4.set_ylabel("Dim 2")
        plt.colorbar(sc, ax=ax4, label="χ²", fraction=0.046, pad=0.04)

        plt.tight_layout()
        buf2 = io.BytesIO()
        plt.savefig(buf2, format="png", bbox_inches="tight")
        plt.close(fig2)
        buf2.seek(0)
        flowable_images.append(Image(buf2, width=480, height=190))

    return flowable_images


def export_to_pdf(
    filepath: str,
    fit_result: FitResult,
    metric: LandscapeMetric,
    evaluator: Optional[Any] = None,
    embeddings: Optional[np.ndarray] = None,
) -> str:
    """
    Generate a publication-grade PDF report with parameter statistics,
    identifiability measures, scientific answers, and landscape maps.
    """
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)

    doc = SimpleDocTemplate(
        filepath,
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#1e293b"),
        alignment=0,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubTitle",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#64748b"),
    )
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading2"],
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#0f172a"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "BodyDark",
        parent=styles["Normal"],
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#334155"),
    )
    callout_style = ParagraphStyle(
        "CalloutBox",
        parent=styles["Normal"],
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#1e3a8a"),
        backColor=colors.HexColor("#eff6ff"),
        borderColor=colors.HexColor("#3b82f6"),
        borderWidth=1,
        borderPadding=6,
        spaceBefore=6,
        spaceAfter=6,
    )

    story = []

    # Title & Header
    story.append(Paragraph("SAS Landscape Explorer (SLE)", title_style))
    story.append(
        Paragraph(
            f"<b>Model:</b> {fit_result.model_name.upper()} &nbsp;|&nbsp; "
            f"<b>Best Fit χ²:</b> {fit_result.chi2_min:.3f} &nbsp;|&nbsp; "
            f"<b>Generated:</b> {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            subtitle_style,
        )
    )
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#cbd5e1"), spaceAfter=8))

    # Executive Valley Statement
    if fit_result.summary_text:
        story.append(Paragraph(f"<b>Topology Verdict:</b> {fit_result.summary_text}", callout_style))

    # Table 1: Parameter Fit & Identifiability Table (Fitted + Fixed)
    story.append(Paragraph("1. Model Parameters (Fitted & Fixed) & FFSAS Metrics", h2_style))
    p_table_data = [
        ["Parameter", "Value", "Std Error", "Sensitivity (0-1)", "Local Curvature", "Status"]
    ]
    summary_rows = metric.get_summary_table()
    for row in summary_rows:
        is_fit = row.get("Fitted", True)
        p_table_data.append(
            [
                row["Parameter"],
                f"{row['Best Fit']:.4g}",
                f"±{row['Std Error']:.3g}" if is_fit else "Fixed",
                f"{row['Sensitivity Score (0-1)']:.2f}" if is_fit else "—",
                f"{row['Local Curvature']:.2e}" if is_fit else "—",
                row["Classification"],
            ]
        )

    t = Table(p_table_data, colWidths=[80, 60, 65, 80, 85, 170])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
            ]
        )
    )
    story.append(t)
    story.append(Spacer(1, 10))

    # Section 2: Core Scientific Questions
    story.append(Paragraph("2. Scientific Landscape Assessment", h2_style))
    answers = metric.answer_scientific_questions()

    qa_items = [
        ("Is the fitted solution unique?", answers["is_unique"]["explanation"]),
        ("Which parameters are correlated?", answers["correlated_parameters"]["explanation"]),
        ("Where are the flat / sloppy directions?", answers["flat_directions"]["explanation"]),
        ("Which combinations are physically constrained?", answers["physically_constrained"]["explanation"]),
        ("Family of equivalent models / manifold?", answers["equivalent_models"]["explanation"]),
    ]

    for q, a in qa_items:
        story.append(Paragraph(f"<b>Q: {q}</b>", body_style))
        story.append(Paragraph(f"A: {a}", ParagraphStyle("A", parent=body_style, leftIndent=12, spaceAfter=4)))

    story.append(Spacer(1, 8))

    # Section 3: Visualizations
    story.append(Paragraph("3. Landscape Visualizations", h2_style))
    fig_images = _generate_report_figures(fit_result, evaluator, embeddings)
    for img in fig_images:
        story.append(img)
        story.append(Spacer(1, 8))

    doc.build(story)
    return filepath
