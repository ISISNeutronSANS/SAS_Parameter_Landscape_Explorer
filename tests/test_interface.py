"""
Tests for sle.interface.app.
Validates Dash layout creation, callbacks, and experimental data updates upon file loading.
"""

import base64
import os
import numpy as np
import pytest
from sle.interface.app import create_app, SESSION_CACHE


def test_create_app():
    """Verify Dash app initializes and layout is defined."""
    app = create_app()
    assert app is not None
    assert app.layout is not None
    assert hasattr(app, "callback_map")
    assert len(app.callback_map) > 0


def test_load_sas_data_file_updates_experiment():
    """Verify that when a SAS data file is loaded via upload, it immediately updates the experiment."""
    app = create_app()
    cb_key = "..status-output.children...verdict-banner.style...verdict-text.children...upload-filename.children...active-experiment-label.children...session-id.data.."
    cb_func = app.callback_map[cb_key]["callback"].__wrapped__

    # 1. Initial synthetic state
    res_init = cb_func(None, None, "synthetic", "sphere", "", ["radius", "scale"], None, None, None, None, 2000, 5, "narrow", "session_test")
    assert "Synthetic" in res_init[4]

    # 2. Upload base64 encoded SAS data file
    example_path = "sasmodels/example/093191_201.dat"
    if os.path.exists(example_path):
        with open(example_path, "rb") as f:
            raw = f.read()
        encoded = "data:application/octet-stream;base64," + base64.b64encode(raw).decode("utf-8")
        res_upload = cb_func(None, encoded, "upload", "sphere", "uploaded_sample.dat", ["radius", "scale"], None, None, None, None, 2000, 5, "narrow", "session_test")
        assert "uploaded_sample.dat" in res_upload[4]
        assert "97 pts" in res_upload[4]
        assert len(SESSION_CACHE["session_test"]["evaluator"].data.x) == 97
        assert len(SESSION_CACHE["session_test"]["active_data"].x) == 97


def test_curated_models_contains_hayter_and_sticky_ellipsoids():
    """Verify CURATED_MODELS options include Hayter_CoreShellSphere, Hard_CoreShellSphere, and Sticky_Ellipsoids."""
    from sle.interface.app import CURATED_MODELS
    model_values = [m["value"] for m in CURATED_MODELS]
    assert "Hayter_CoreShellSphere" in model_values
    assert "Hard_CoreShellSphere" in model_values
    assert "Sticky_Ellipsoids" in model_values

    labels = {m["value"]: m["label"] for m in CURATED_MODELS}
    assert "Hayter" in labels["Hayter_CoreShellSphere"]
    assert "Hard" in labels["Hard_CoreShellSphere"]
    assert "Sticky" in labels["Sticky_Ellipsoids"]


@pytest.mark.parametrize("model_name", ["Hayter_CoreShellSphere", "Hard_CoreShellSphere", "Sticky_Ellipsoids"])
def test_interface_model_switch_and_parameter_rows(model_name):
    """Verify model dropdown switch updates parameter checklist and creates valid rows."""
    app = create_app()
    param_cb_key = "..params-container.children...params-checklist.options...params-checklist.value.."
    param_func = app.callback_map[param_cb_key]["callback"].__wrapped__

    rows, options, active_vals = param_func(model_name, None, None, [])
    assert len(rows) >= 10
    assert len(options) >= 10
    assert len(active_vals) == len(options)

    # Orientation angles and mode switches should not be in options
    opt_values = [o["value"] for o in options]
    assert "B_theta" not in opt_values
    assert "B_phi" not in opt_values
    assert "B_structure_factor_mode" not in opt_values
    assert "B_radius_effective_mode" not in opt_values
    assert "B_radius_effective" not in opt_values

    # Test central experiment management callback with the model
    central_cb_key = "..status-output.children...verdict-banner.style...verdict-text.children...upload-filename.children...active-experiment-label.children...session-id.data.."
    central_func = app.callback_map[central_cb_key]["callback"].__wrapped__

    res = central_func(
        None, None, "synthetic", model_name, "",
        active_vals[:3], None, None, None, None,
        100, 2, "narrow", f"session_{model_name}"
    )
    assert model_name.upper() in res[4] or model_name in res[4]
    assert f"session_{model_name}" in SESSION_CACHE
    sess_ev = SESSION_CACHE[f"session_{model_name}"]["evaluator"]
    assert sess_ev.model_name == model_name
    assert sess_ev.default_params.get("B_structure_factor_mode") == 1.0
    assert sess_ev.default_params.get("B_radius_effective_mode") == 1.0
    assert "B_radius_effective" not in sess_ev.default_params


def test_interface_fixed_scale_value_updates_parameters():
    """Verify setting a new value for a fixed A_scale updates model parameters in the interface session."""
    app = create_app()
    param_cb_key = "..params-container.children...params-checklist.options...params-checklist.value.."
    param_func = app.callback_map[param_cb_key]["callback"].__wrapped__

    rows, options, active_vals = param_func("Hayter_CoreShellSphere", None, None, [])
    param_names = [o["value"] for o in options]

    # Suppose user unchecks A_scale and enters 3.14 for fixed A_scale
    param_ids = [{"index": p, "type": "param-check"} for p in param_names]
    # Check all parameters except A_scale
    param_checks = [[p] if p != "A_scale" else [] for p in param_names]
    param_mins = [1.0 for _ in param_names]
    param_maxs = [100.0 for _ in param_names]
    param_fixeds = [3.14 if p == "A_scale" else 1.0 for p in param_names]

    central_cb_key = "..status-output.children...verdict-banner.style...verdict-text.children...upload-filename.children...active-experiment-label.children...session-id.data.."
    central_func = app.callback_map[central_cb_key]["callback"].__wrapped__

    res = central_func(
        1, None, "synthetic", "Hayter_CoreShellSphere", "",
        param_checks, param_mins, param_maxs, param_fixeds, param_ids,
        50, 2, "narrow", "session_fixed_test"
    )

    sess = SESSION_CACHE["session_fixed_test"]
    assert np.isclose(sess["evaluator"].default_params["A_scale"], 3.14)
    assert np.isclose(sess["fit_result"].params["A_scale"], 3.14)
    assert np.isclose(sess["fit_result"].fixed_params["A_scale"], 3.14)

