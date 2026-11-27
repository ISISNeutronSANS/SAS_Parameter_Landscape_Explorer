"""
Tests for sle.visualization.plots.
Validates Plotly figure generation for 1D fits, 2D contours, correlation matrices,
sloppy eigenmodes, ridge/valley trackers, and UMAP solution clouds.
"""

import numpy as np
import plotly.graph_objects as go
import pytest

from sle.core.evaluator import ModelEvaluator
from sle.core.sampler import LandscapeSampler
from sle.visualization.plots import (
    compute_manifold_embeddings,
    plot_chi2_contour,
    plot_correlation_matrix,
    plot_data_and_fit,
    plot_ridge_valley,
    plot_sloppy_directions,
    plot_solution_cloud,
)


def test_all_visualizations():
    """Verify figure objects are generated properly without errors."""
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])
    res = sampler.fit()
    samples, chi2s = sampler.sample_manifold(res, n_samples=100)

    # 1. 1D fit
    f_data = plot_data_and_fit(ev.data.x, ev.data.y, ev.data.dy, ev.evaluate(res.params))
    assert isinstance(f_data, go.Figure)

    # 2. Correlation matrix
    f_corr = plot_correlation_matrix(res.param_names, res.correlation_matrix)
    assert isinstance(f_corr, go.Figure)

    # 3. Sloppy directions
    f_sloppy = plot_sloppy_directions(res.eigenvalues, res.eigenvectors, res.param_names)
    assert isinstance(f_sloppy, go.Figure)

    # 4. Ridge valley
    f_ridge = plot_ridge_valley(samples, res.param_names, "radius", "scale", res.params, chi2s)
    assert isinstance(f_ridge, go.Figure)

    # 5. Embeddings & solution cloud
    embs = compute_manifold_embeddings(samples, method="UMAP")
    assert embs.shape == (len(samples), 2)

    f_cloud = plot_solution_cloud(embs, chi2s, samples, res.param_names, method="UMAP")
    assert isinstance(f_cloud, go.Figure)
