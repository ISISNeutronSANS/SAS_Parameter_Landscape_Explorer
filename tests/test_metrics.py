"""
Tests for sle.core.metrics.
Validates FFSAS-inspired identifiability, sensitivity scores S(p),
local curvature C(p), and answering scientific questions.
"""

import numpy as np
import pytest

from sle.core.evaluator import ModelEvaluator
from sle.core.sampler import LandscapeSampler
from sle.core.metrics import LandscapeMetric


def test_landscape_metric_computation():
    """Verify sensitivity, curvature, and scientific answers."""
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])
    res = sampler.fit()

    metric = LandscapeMetric(res)

    assert "radius" in metric.sensitivity_scores
    assert "scale" in metric.sensitivity_scores
    assert "radius" in metric.curvatures
    assert "scale" in metric.curvatures

    # Check 0-1 range for sensitivity scores
    assert 0.0 <= metric.sensitivity_scores["radius"] <= 1.0
    assert 0.0 <= metric.sensitivity_scores["scale"] <= 1.0

    # Summary table includes both fitted and fixed parameters for complete reproducibility
    table = metric.get_summary_table()
    assert len(table) == 5
    fitted_rows = [r for r in table if r.get("Fitted")]
    fixed_rows = [r for r in table if not r.get("Fitted")]
    assert len(fitted_rows) == 2
    assert len(fixed_rows) == 3
    assert "Classification" in table[0]

    # Scientific QA
    answers = metric.answer_scientific_questions()
    required_keys = [
        "is_unique",
        "correlated_parameters",
        "flat_directions",
        "multiple_minima",
        "physically_constrained",
        "equivalent_models",
    ]
    for key in required_keys:
        assert key in answers
        assert "explanation" in answers[key]
