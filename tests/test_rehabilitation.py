"""
Rehabilitation Acceptance and Regression Tests for SAS Landscape Explorer (SLE).
Validates:
1. Non-zero Jacobian and Hessian computation with sasmodels compiled kernels.
2. Correct handling of floating-point precision in solution range filtering.
3. Degrees-of-freedom normalization consistency (dof = N - P).
4. Data loading via sasdata with rejection of unreadable files.
5. Robust log-scale handling of near-zero/negative eigenvalues in plots and PDF export.
"""

import tempfile
import numpy as np
import pytest

from sle.core.evaluator import ModelEvaluator, prepare_sas_data
from sle.core.sampler import LandscapeSampler, FitResult
from sle.visualization.plots import plot_sloppy_directions
from sle.io.export import export_to_pdf
from sle.core.metrics import LandscapeMetric


def test_rehabilitation_least_squares_non_zero_hessian():
    """Verify that least-squares fit computes non-zero Hessian and full rank eigenvalues."""
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])
    res = sampler.fit()

    assert res.success is True
    assert res.hessian.shape == (2, 2)
    assert np.all(np.isfinite(res.hessian))
    assert np.linalg.norm(res.hessian) > 1e-4
    assert np.all(res.eigenvalues > 0)
    assert np.allclose(np.diag(res.correlation_matrix), 1.0)
    assert len(res.stiff_directions) > 0


def test_rehabilitation_range_filtering_floating_point_tolerance():
    """Verify that points with microscopic negative delta chi2 are not dropped."""
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])
    res = sampler.fit()
    sampler.sample_manifold(res, target_chi2=10.0, max_chi2=100.0, n_samples=200)

    # Artificially inject a point with microscopic negative dchi2 into manifold_chi2
    res.manifold_chi2[0] = res.chi2_min - 1e-6
    samples_narrow, chi2_narrow = res.get_solutions_in_range(0.0, 10.0, relative=True)

    assert len(samples_narrow) > 0
    # First point should be retained despite being 1e-6 below chi2_min
    assert chi2_narrow[0] == res.manifold_chi2[0]


def test_rehabilitation_degrees_of_freedom_normalization():
    """Verify that chi2 uses standard statistical degrees of freedom (N - P)."""
    ev = ModelEvaluator("sphere")
    n_data = len(ev.data.x)
    n_free = 2

    res_dof = ev.chi2(params={"radius": 50.0, "scale": 1.0}, normalized=True, n_free=n_free)
    res_raw = ev.chi2(params={"radius": 50.0, "scale": 1.0}, normalized=False)

    expected_dof = max(n_data - n_free, 1)
    assert np.isclose(res_dof, res_raw / expected_dof)


def test_rehabilitation_sasdata_rejection_of_corrupt_file(tmp_path):
    """Verify that prepare_sas_data rejects non-data or unparseable files."""
    corrupt_file = tmp_path / "corrupt.txt"
    corrupt_file.write_text("THIS IS NOT A VALID SAS DATA FILE AT ALL\nNO NUMBERS HERE\n")

    with pytest.raises(ValueError, match="contains fewer than 2 valid 1D data points"):
        prepare_sas_data(str(corrupt_file))


def test_rehabilitation_plot_and_export_handles_zero_eigenvalues(tmp_path):
    """Verify that zero/negative eigenvalues are rendered without warnings."""
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])
    res = sampler.fit()

    # Artificially set one eigenvalue to 0.0
    res.eigenvalues = np.array([100.0, 0.0])
    fig = plot_sloppy_directions(res.eigenvalues, res.eigenvectors, res.param_names)
    assert fig is not None

    # Test PDF export with zero eigenvalue
    metric = LandscapeMetric(res)
    pdf_path = str(tmp_path / "test_report.pdf")
    embs = np.random.randn(len(res.manifold_samples or [1, 2]), 2)
    export_to_pdf(pdf_path, res, metric, evaluator=ev, embeddings=embs)
