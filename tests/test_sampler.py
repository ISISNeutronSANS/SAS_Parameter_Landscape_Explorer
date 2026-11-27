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
    """Verify sampling of the near-optimal solution manifold targeting chi2 < 12 and chi2 < 100."""
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])
    res = sampler.fit()

    samples, chi2s = sampler.sample_manifold(res, target_chi2=12.0, max_chi2=100.0, n_samples=300)
    assert len(samples) > 0
    assert len(chi2s) == len(samples)
    assert np.all(chi2s <= 100.0)
    assert res.n_under_12 > 0
    assert res.n_under_100 > 0

    valley_info = sampler.trace_ridge_valley(res, delta_chi2=1.0)
    assert "summary" in valley_info
    assert "radius" in valley_info["param_ranges"]
    assert len(res.summary_text) > 0


def test_global_basin_search():
    """Verify global basin search discovers broad parameter space."""
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])
    cands, c_vals, best_p = sampler.global_basin_search(n_samples=500, target_chi2=100.0)
    assert best_p is not None
    assert "radius" in best_p
    assert "scale" in best_p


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


def test_sphere_80_dataset_fit():
    """Verify global basin search and fitting recovers radius=80 Å and chi2 < 12 on sphere_80.txt."""
    import os
    from sle.core.evaluator import prepare_sas_data

    path = "sphere_80.txt"
    if os.path.exists(path):
        data = prepare_sas_data(path)
        ev = ModelEvaluator("sphere", data=data)
        sampler = LandscapeSampler(ev)

        # Global basin search to locate the correct parameter range
        _, _, best_p = sampler.global_basin_search(n_samples=500)
        assert best_p is not None

        res = sampler.fit(initial_params=best_p)
        assert res.success is True
        assert abs(res.params["radius"] - 80.0) < 0.2
        assert res.chi2_min < 12.0

        samples, chi2s = sampler.sample_manifold(res, target_chi2=12.0, max_chi2=100.0, n_samples=300)
        assert res.n_under_12 > 0
        assert res.n_under_100 > 0


def test_cyl_400_20_dataset_fit():
    """Verify fitting recovers radius=20 Å, length=400 Å and chi2 < 12 on cyl_400_20.txt."""
    import os
    from sle.core.evaluator import prepare_sas_data

    path = "cyl_400_20.txt"
    if os.path.exists(path):
        data = prepare_sas_data(path)
        ev = ModelEvaluator("cylinder", data=data)
        sampler = LandscapeSampler(ev)

        res = sampler.fit()
        assert res.success is True
        assert abs(res.params["radius"] - 20.0) < 0.2
        assert abs(res.params["length"] - 400.0) < 1.0
        assert res.chi2_min < 12.0

        samples, chi2s = sampler.sample_manifold(res, target_chi2=12.0, max_chi2=100.0, n_samples=300)
        assert res.n_under_12 > 0
        assert res.n_under_100 > 0
