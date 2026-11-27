"""
Tests for sle.interface.app.
Validates Dash layout creation and callbacks.
"""

import pytest
from sle.interface.app import create_app


def test_create_app():
    """Verify Dash app initializes and layout is defined."""
    app = create_app()
    assert app is not None
    assert app.layout is not None
    assert hasattr(app, "callback_map")
    assert len(app.callback_map) > 0
