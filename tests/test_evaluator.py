"""
Tests for sle.core.evaluator.
Validates ModelEvaluator across sphere, cylinder, ellipsoid, and core_shell_sphere,
as well as fast batch evaluation, 1D curve enforcement, and fitable parameters.
"""

import os
import numpy as np
import pytest

from sle.core.evaluator import (
    ModelEvaluator,
    generate_synthetic_data,
    prepare_sas_data,
)


@pytest.mark.parametrize("model_name", ["sphere", "cylinder", "ellipsoid", "core_shell_sphere"])
def test_model_evaluator_supported_models(model_name):
    """Verify all 4 required models initialize and evaluate correctly."""
    evaluator = ModelEvaluator(model_name)
    assert evaluator.model_name == model_name
    assert len(evaluator.data.x) > 0

    intensity = evaluator.evaluate()
    assert isinstance(intensity, np.ndarray)
    assert len(intensity) == len(evaluator.data.x)
    assert np.all(np.isfinite(intensity))
    assert np.all(intensity > 0)


@pytest.mark.parametrize("model_name", ["sphere", "cylinder", "ellipsoid", "core_shell_sphere"])
def test_all_available_1d_parameters_fitable(model_name):
    """Verify all 1D parameters are considered fitable and 2D orientation angles are excluded."""
    evaluator = ModelEvaluator(model_name)
    fitable = evaluator.get_fitable_1d_parameters()

    assert len(fitable) >= 5
    assert "scale" in fitable
    assert "background" in fitable
    assert "theta" not in fitable
    assert "phi" not in fitable
    assert "psi" not in fitable


def test_2d_detector_data_rejection():
    """Verify that 2D detector data files are rejected in favor of 1D scattering curves."""
    sample_2d_file = "sasmodels/example/DEC07266.DAT"
    if os.path.exists(sample_2d_file):
        with pytest.raises(ValueError, match="contains 2D data"):
            prepare_sas_data(sample_2d_file)


def test_chi2_and_residuals():
    """Verify residuals and chi2 calculation."""
    evaluator = ModelEvaluator("sphere")
    res = evaluator.residuals()
    assert isinstance(res, np.ndarray)
    assert len(res) == len(evaluator.data.x)

    chi2_norm = evaluator.chi2(normalized=True)
    chi2_raw = evaluator.chi2(normalized=False)
    assert chi2_norm > 0
    assert chi2_raw > 0
    assert np.isclose(chi2_raw / len(evaluator.data.x), chi2_norm)


def test_evaluate_batch_performance():
    """Verify fast batch evaluation on 2,500 points."""
    evaluator = ModelEvaluator("sphere")
    radii = np.linspace(45, 55, 50)
    scales = np.linspace(0.8, 1.2, 50)
    rr, ss = np.meshgrid(radii, scales)
    matrix = np.column_stack([rr.flatten(), ss.flatten()])

    chi2_vals = evaluator.evaluate_batch(
        matrix,
        param_names=["radius", "scale"],
        n_jobs=1,
    )
    assert len(chi2_vals) == 2500
    assert np.all(np.isfinite(chi2_vals))
    assert np.all(chi2_vals > 0)


def test_prepare_sas_data_from_dict_and_tuple():
    """Verify data preparation from custom dictionaries and tuples."""
    q = np.linspace(0.01, 0.2, 20)
    y = np.exp(-q * 50)
    dy = y * 0.05

    # Dict
    d_dict = prepare_sas_data({"q": q, "i": y, "di": dy})
    assert len(d_dict.x) == 20

    # Tuple
    d_tuple = prepare_sas_data((q, y, dy))
    assert len(d_tuple.x) == 20
