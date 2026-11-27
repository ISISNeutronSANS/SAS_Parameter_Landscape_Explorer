"""
Tests for sle.core.sampler.
Validates optimization, Hessian exploration, stiff/sloppy direction classification,
manifold sampling, and ridge/valley tracking.
"""

import numpy as np
import pytest

from sle.core.evaluator import ModelEvaluator
from sle.core.sampler import FitResult, LandscapeSampler


def test_landscape_sampler_fit():
    """Verify least-squares fit, Hessian, and eigendecomposition."""
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])
    res = sampler.fit()

    assert isinstance(res, FitResult)
    assert res.success is True
    assert res.chi2_min < 2.0
    assert "radius" in res.params
    assert "scale" in res.params
    assert res.hessian.shape == (2, 2)
    assert res.covariance.shape == (2, 2)
    assert len(res.eigenvalues) == 2
    assert res.eigenvectors.shape == (2, 2)
    assert res.correlation_matrix.shape == (2, 2)
    assert np.allclose(np.diag(res.correlation_matrix), 1.0)


def test_sampler_fits_all_available_1d_parameters_by_default():
    """Verify that when fit_params is not specified, all available 1D parameters are fit."""
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev)
    # Default should be all 5 1D parameters: radius, sld, sld_solvent, scale, background
    assert len(sampler.fit_params) == 5
    assert set(sampler.fit_params) == set(ev.get_fitable_1d_parameters())

    res = sampler.fit()
    assert res.success is True
    assert res.hessian.shape == (5, 5)
    assert len(res.eigenvalues) == 5


def test_manifold_sampling_and_ridge_valley():
    """Verify sampling of the near-optimal solution manifold."""
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])
    res = sampler.fit()

    samples, chi2s = sampler.sample_manifold(res, delta_chi2=1.0, n_samples=300)
    assert len(samples) > 0
    assert len(chi2s) == len(samples)
    assert np.all(chi2s <= res.chi2_min + 1.0 + 1e-4)

    valley_info = sampler.trace_ridge_valley(res, delta_chi2=1.0)
    assert "summary" in valley_info
    assert "radius" in valley_info["param_ranges"]
    assert len(res.summary_text) > 0


def test_sample_grid_2d():
    """Verify 2D grid slice computation."""
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])
    res = sampler.fit()

    xx, yy, zz = sampler.sample_grid_2d("radius", "scale", (45, 55), (0.8, 1.2), grid_res=15)
    assert xx.shape == (15, 15)
    assert yy.shape == (15, 15)
    assert zz.shape == (15, 15)
    assert np.all(np.isfinite(zz))
