"""
Visualization package for SAS Landscape Explorer.
Provides interactive Plotly maps, contour plots, sloppy direction viewers,
and UMAP/PCA solution clouds.
"""

from .plots import (
    plot_data_and_fit,
    plot_chi2_contour,
    plot_correlation_matrix,
    plot_sloppy_directions,
    plot_ridge_valley,
    compute_manifold_embeddings,
    plot_solution_cloud,
)

__all__ = [
    "plot_data_and_fit",
    "plot_chi2_contour",
    "plot_correlation_matrix",
    "plot_sloppy_directions",
    "plot_ridge_valley",
    "compute_manifold_embeddings",
    "plot_solution_cloud",
]
