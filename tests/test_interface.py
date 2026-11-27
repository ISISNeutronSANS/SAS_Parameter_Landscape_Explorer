"""
Tests for sle.interface.app.
Validates Dash layout creation, callbacks, and experimental data updates upon file loading.
"""

import base64
import os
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
    """Verify that when a SAS data file is loaded, it immediately updates the experiment."""
    app = create_app()
    cb_key = "..status-output.children...verdict-banner.style...verdict-text.children...upload-filename.children...active-experiment-label.children...session-id.data.."
    cb_func = app.callback_map[cb_key]["callback"].__wrapped__

    # 1. Initial synthetic state
    res_init = cb_func(None, None, "", "synthetic", "sphere", "", ["radius", "scale"], 1.0, 2000, "12", ["global"], "session_test")
    assert "Synthetic" in res_init[4]

    # 2. Select example SAS data file
    example_path = "sasmodels/example/093191_201.dat"
    if os.path.exists(example_path):
        res_ex = cb_func(None, None, example_path, "example", "sphere", "", ["radius", "scale"], 1.0, 2000, "12", ["global"], "session_test")
        assert "093191_201.dat" in res_ex[4]
        assert "97 pts" in res_ex[4]
        assert len(SESSION_CACHE["session_test"]["evaluator"].data.x) == 97
        assert len(SESSION_CACHE["session_test"]["active_data"].x) == 97

        # 3. Upload base64 encoded SAS data file
        with open(example_path, "rb") as f:
            raw = f.read()
        encoded = "data:application/octet-stream;base64," + base64.b64encode(raw).decode("utf-8")
        res_upload = cb_func(None, encoded, "", "upload", "sphere", "uploaded_sample.dat", ["radius", "scale"], 1.0, 2000, "12", ["global"], "session_test")
        assert "uploaded_sample.dat" in res_upload[4]
        assert "97 pts" in res_upload[4]
        assert len(SESSION_CACHE["session_test"]["evaluator"].data.x) == 97
        assert len(SESSION_CACHE["session_test"]["active_data"].x) == 97
