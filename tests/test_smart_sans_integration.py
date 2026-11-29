"""
Tests for Smart_SANS bounded landscape exploration, local minima discovery,
and user-selectable solution display range filtering.
"""

import numpy as np
import pytest

from sle.core.evaluator import ModelEvaluator
from sle.core.sampler import LandscapeSampler, FitResult
from sle.core.metrics import LandscapeMetric
from sle.visualization.plots import plot_ridge_valley, plot_solution_cloud


def test_smart_bounded_exploration_finds_candidates():
    """Verify Smart_SANS bounded exploration discovers candidate local minima via BVLS."""
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])

    candidates, samples, chi2s, best_p = sampler.smart_bounded_exploration(
        n_samples=200,
        n_candidates=3,
        min_separation=0.10,
        target_chi2=100.0,
        random_seed=42,
    )

    assert len(candidates) > 0
    assert len(candidates) <= 3
    assert best_p is not None
    assert "radius" in best_p
    assert "scale" in best_p

    # Best candidate should be within the basin of attraction (chi2 < 100)
    best_cand = candidates[0]
    assert best_cand["chi2"] < 100.0
    assert abs(best_cand["params"]["radius"] - 50.0) < 15.0

    # Verify candidates are distinct
    if len(candidates) > 1:
        assert candidates[1]["candidate_id"] == 2
        assert candidates[1]["distance_to_best"] >= 0.05


def test_explore_and_fit_two_stage_workflow():
    """Verify two-stage workflow: bounded exploration first, then in-depth exploration."""
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])

    res = sampler.explore_and_fit(
        n_samples=200,
        n_candidates=3,
        min_separation=0.10,
        target_chi2=100.0,
        n_manifold_samples=150,
        random_seed=42,
    )

    assert isinstance(res, FitResult)
    assert res.success is True
    assert res.chi2_min < 2.0
    assert abs(res.params["radius"] - 50.0) < 2.0
    assert len(res.candidate_minima) > 0

    # Primary candidate should be marked as global minimum
    global_cand = [c for c in res.candidate_minima if c.get("is_global")]
    assert len(global_cand) == 1
    assert global_cand[0]["rank"] == 1
    assert global_cand[0]["chi2_refined"] < 2.0

    # Verify Hessian and eigenmodes were computed
    assert res.hessian.shape == (2, 2)
    assert len(res.eigenvalues) == 2
    assert len(res.stiff_directions) > 0


def test_user_choice_display_range_filtering():
    """
    Verify user display choices:
    - Narrow solution (chi2 < 12)
    - Large basin (chi2 < 100)
    - Freely selectable range [min_chi2, max_chi2]
    """
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])
    res = sampler.fit()
    sampler.sample_manifold(res, target_chi2=12.0, max_chi2=100.0, n_samples=300)

    # 1. Narrow solution: chi2 < 12
    samples_narrow, chi2_narrow = res.get_solutions_in_range(0.0, 12.0)
    assert len(samples_narrow) > 0
    assert np.all(chi2_narrow <= 12.0)
    assert len(samples_narrow) == res.n_under_12

    narrow_ranges = res.get_param_ranges_for_range(0.0, 12.0)
    assert "radius" in narrow_ranges
    assert narrow_ranges["radius"]["min"] <= res.params["radius"] <= narrow_ranges["radius"]["max"]

    # 2. Large basin: chi2 < 100
    samples_basin, chi2_basin = res.get_solutions_in_range(0.0, 100.0)
    assert len(samples_basin) >= len(samples_narrow)
    assert np.all(chi2_basin <= 100.0)

    basin_ranges = res.get_param_ranges_for_range(0.0, 100.0)
    # Basin parameter span should be >= narrow span
    span_narrow = narrow_ranges["radius"]["max"] - narrow_ranges["radius"]["min"]
    span_basin = basin_ranges["radius"]["max"] - basin_ranges["radius"]["min"]
    assert span_basin >= span_narrow

    # 3. Freely selectable custom range: e.g. [2.0, 30.0]
    samples_custom, chi2_custom = res.get_solutions_in_range(2.0, 30.0)
    if len(samples_custom) > 0:
        assert np.all(chi2_custom >= 2.0)
        assert np.all(chi2_custom <= 30.0)

    custom_ranges = res.get_param_ranges_for_range(2.0, 30.0)
    assert "radius" in custom_ranges


def test_scientific_questions_multiple_minima_reporting():
    """Verify that LandscapeMetric incorporates discovered candidate minima in Question 4."""
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])
    res = sampler.explore_and_fit(n_samples=150, n_candidates=2, n_manifold_samples=100)

    metric = LandscapeMetric(res)
    answers = metric.answer_scientific_questions()

    assert "multiple_minima" in answers
    mm_ans = answers["multiple_minima"]
    assert "explanation" in mm_ans
    assert "Smart_SANS bounded exploration" in mm_ans["explanation"]


def test_plot_visualizations_with_candidate_minima_and_display_choices():
    """Verify plots render candidate minima markers and custom display titles."""
    ev = ModelEvaluator("sphere")
    sampler = LandscapeSampler(ev, fit_params=["radius", "scale"])
    res = sampler.explore_and_fit(n_samples=150, n_candidates=2, n_manifold_samples=100)

    # Ridge/Valley with candidate minima
    fig_ridge = plot_ridge_valley(
        res.manifold_samples,
        res.param_names,
        "radius",
        "scale",
        res.params,
        res.manifold_chi2,
        candidate_minima=res.candidate_minima,
        display_title="Custom Manifold Tracker: Narrow Solution (χ² < 12)",
    )
    assert "Narrow Solution" in fig_ridge.layout.title.text

    # Solution Cloud with display title
    embs = np.random.randn(len(res.manifold_samples), 2)
    fig_cloud = plot_solution_cloud(
        embs,
        res.manifold_chi2,
        res.manifold_samples,
        res.param_names,
        method="UMAP",
        display_title="Solution Cloud: Large Basin (χ² < 100)",
        candidate_minima=res.candidate_minima,
    )
    assert "Large Basin" in fig_cloud.layout.title.text
