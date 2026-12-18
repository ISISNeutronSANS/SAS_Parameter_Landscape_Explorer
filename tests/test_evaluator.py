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


@pytest.mark.parametrize("model_name", ["Hayter_CoreShellSphere", "Hard_CoreShellSphere", "Sticky_Ellipsoids"])
def test_hayter_and_sticky_ellipsoid_models(model_name):
    """Verify Hayter_CoreShellSphere, Hard_CoreShellSphere, and Sticky_Ellipsoids initialize, evaluate, and provide valid 1D params."""
    ev = ModelEvaluator(model_name)
    assert ev.model_name == model_name
    assert len(ev.data.x) > 0

    intensity = ev.evaluate()
    assert isinstance(intensity, np.ndarray)
    assert len(intensity) == len(ev.data.x)
    assert np.all(np.isfinite(intensity))
    assert np.all(intensity > 0)

    fitable = ev.get_fitable_1d_parameters()
    assert len(fitable) >= 10
    # 2D orientation angles must be excluded from 1D fitting
    assert "theta" not in fitable
    assert "phi" not in fitable
    assert "B_theta" not in fitable
    assert "B_phi" not in fitable

    # Mode parameters are not fittable and must be fixed to 1.0
    assert "B_structure_factor_mode" not in fitable
    assert "B_radius_effective_mode" not in fitable
    assert "B_radius_effective" not in fitable
    assert "B_radius_effective" not in ev.default_params
    assert "B_radius_effective" not in ev.param_info
    assert ev.default_params["B_structure_factor_mode"] == 1.0
    assert ev.default_params["B_radius_effective_mode"] == 1.0

    # Verify suggested bounds
    for p in fitable:
        low, high = ev.get_suggested_bounds(p)
        assert low < high
        val = ev.default_params.get(p, low)
        assert low <= val <= high or np.isclose(val, low) or np.isclose(val, high)

    # Verify chi2 calculation
    c2 = ev.chi2()
    assert np.isfinite(c2)
    assert c2 > 0


@pytest.mark.parametrize("model_name", ["Hayter_CoreShellSphere", "Hard_CoreShellSphere", "Sticky_Ellipsoids"])
def test_mode_parameters_fixed_to_one_in_fitting_and_sampling(model_name):
    """Verify that B_structure_factor_mode and B_radius_effective_mode remain 1.0 throughout fitting and sampling."""
    from sle.core.sampler import LandscapeSampler

    ev = ModelEvaluator(model_name)
    assert "B_structure_factor_mode" not in ev.get_fitable_1d_parameters()
    assert "B_radius_effective_mode" not in ev.get_fitable_1d_parameters()
    assert "B_radius_effective" not in ev.get_fitable_1d_parameters()
    assert "B_radius_effective" not in ev.default_params

    # Fit a subset of parameters
    sample_fit_params = [p for p in ev.get_fitable_1d_parameters() if "radius" in p or "scale" in p][:2]
    sampler = LandscapeSampler(ev, fit_params=sample_fit_params)

    assert "B_structure_factor_mode" not in sampler.fit_params
    assert "B_radius_effective_mode" not in sampler.fit_params
    assert "B_radius_effective" not in sampler.fit_params

    fit_res = sampler.fit()
    assert fit_res.params["B_structure_factor_mode"] == 1.0
    assert fit_res.params["B_radius_effective_mode"] == 1.0
    assert fit_res.fixed_params["B_structure_factor_mode"] == 1.0
    assert fit_res.fixed_params["B_radius_effective_mode"] == 1.0
    assert "B_radius_effective" not in fit_res.fixed_params


@pytest.mark.parametrize("model_name,fit_params", [
    ("Hayter_CoreShellSphere", ["B_radius", "B_thickness"]),
    ("Hard_CoreShellSphere", ["B_radius", "B_thickness"]),
    ("Sticky_Ellipsoids", ["B_radius_polar", "B_radius_equatorial"]),
])
def test_fixed_scale_parameters_preserved_in_fitting_and_exploration(model_name, fit_params):
    """Verify that user fixed values for A_scale and B_scale update model parameters and are preserved."""
    from sle.core.sampler import LandscapeSampler

    ev = ModelEvaluator(model_name)
    # User fixes A_scale to 2.5 and B_scale to 0.5
    ev.default_params["A_scale"] = 2.5
    ev.default_params["B_scale"] = 0.5

    sampler = LandscapeSampler(ev, fit_params=fit_params)

    # 1. Test fit()
    res_fit = sampler.fit()
    assert np.isclose(res_fit.params["A_scale"], 2.5)
    assert np.isclose(res_fit.params["B_scale"], 0.5)
    assert np.isclose(res_fit.fixed_params["A_scale"], 2.5)
    assert np.isclose(res_fit.fixed_params["B_scale"], 0.5)

    # 2. Test explore_and_fit()
    res_exp = sampler.explore_and_fit(n_samples=30, n_candidates=2, n_manifold_samples=20)
    assert np.isclose(res_exp.params["A_scale"], 2.5)
    assert np.isclose(res_exp.params["B_scale"], 0.5)
    assert np.isclose(res_exp.fixed_params["A_scale"], 2.5)
    assert np.isclose(res_exp.fixed_params["B_scale"], 0.5)


def test_single_component_fixed_scale_and_background():
    """Verify that fixing scale and background on single-component models strictly preserves fixed values."""
    from sle.core.sampler import LandscapeSampler

    ev = ModelEvaluator("sphere")
    ev.default_params["scale"] = 0.75
    ev.default_params["background"] = 0.02

    sampler = LandscapeSampler(ev, fit_params=["radius"])
    res = sampler.fit()
    assert np.isclose(res.params["scale"], 0.75)
    assert np.isclose(res.params["background"], 0.02)
    assert np.isclose(res.fixed_params["scale"], 0.75)
    assert np.isclose(res.fixed_params["background"], 0.02)

    res_exp = sampler.explore_and_fit(n_samples=25, n_candidates=2, n_manifold_samples=15)
    assert np.isclose(res_exp.params["scale"], 0.75)
    assert np.isclose(res_exp.params["background"], 0.02)
    assert np.isclose(res_exp.fixed_params["scale"], 0.75)
    assert np.isclose(res_exp.fixed_params["background"], 0.02)


def test_zero_default_parameters_bounded_exploration():
    """Verify that parameters with default value 0.0 (e.g. B_concentration_salt) explore without high - low < 0 errors."""
    from sle.core.sampler import LandscapeSampler

    ev = ModelEvaluator("Hayter_CoreShellSphere")
    assert ev.default_params.get("B_concentration_salt") == 0.0

    sampler = LandscapeSampler(ev, fit_params=["B_concentration_salt", "B_radius"])
    candidates, samples, chi2s, best_p = sampler.smart_bounded_exploration(n_samples=25, n_candidates=2)
    assert len(candidates) > 0
    assert best_p is not None



