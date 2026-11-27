"""
Interface package for SAS Landscape Explorer.
Provides Dash interactive web application.
"""

from .app import create_app, run_app

__all__ = ["create_app", "run_app"]
