"""
Tests for sle.io.export.
Validates structured HDF5 export and ReportLab PDF report generation.
"""

import os
import tempfile
import h5py
import pytest

from sle.core.evaluator import ModelEvaluator
from sle.core.sampler import LandscapeSampler
from sle.core.metrics import LandscapeMetric
from sle.io.export import export_to_hdf5, export_to_pdf
from sle.visualization.plots import compute_manifold_embeddings


def test_hdf5_and_pdf_export():
    """Verify HDF5 and PDF exports produce correct structures and files."""
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])
    res = sampler.fit()
    samples, chi2s = sampler.sample_manifold(res, n_samples=50)
    sampler.trace_ridge_valley(res, delta_chi2=1.0)
    metric = LandscapeMetric(res)
    embs = compute_manifold_embeddings(samples)

    with tempfile.TemporaryDirectory() as tmp_dir:
        h5_path = os.path.join(tmp_dir, "test.h5")
        pdf_path = os.path.join(tmp_dir, "test.pdf")

        # HDF5 Export
        export_to_hdf5(h5_path, res, embeddings=embs, evaluator=ev)
        assert os.path.exists(h5_path)
        assert os.path.getsize(h5_path) > 0

        # Validate HDF5 contents
        with h5py.File(h5_path, "r") as h5:
            assert "parameters" in h5
            assert "landscape" in h5
            assert "manifold" in h5
            assert "hessian" in h5["landscape"]
            assert "covariance" in h5["landscape"]
            assert "eigenvalues" in h5["landscape"]
            assert "eigenvectors" in h5["landscape"]
            assert "parameter_sets" in h5["manifold"]
            assert "chi2" in h5["manifold"]
            assert "embeddings" in h5["manifold"]
            assert h5.attrs["model_name"] == "sphere"

        # PDF Export
        export_to_pdf(pdf_path, res, metric, evaluator=ev, embeddings=embs)
        assert os.path.exists(pdf_path)
        assert os.path.getsize(pdf_path) > 1000  # Non-trivial PDF
