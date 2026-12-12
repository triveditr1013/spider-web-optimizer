import numpy as np
import pytest

from spider_optimizer import SpiderWebOptimizer


def sphere(x):
    return float(np.sum(x**2))


def shifted_sphere(x):
    target = np.array([2.5, -1.5])
    return float(np.sum((x - target) ** 2))


def rastrigin(x):
    A = 10.0
    return float(A * len(x) + np.sum(x**2 - A * np.cos(2 * np.pi * x)))


def test_converges_on_2d_sphere():
    opt = SpiderWebOptimizer(
        func=sphere,
        bounds=[(-5.0, 5.0), (-5.0, 5.0)],
        n_spiders=35,
        max_iter=80,
        seed=42,
    )
    best_pos, best_score, _ = opt.optimize(record_history=False)

    assert best_pos.shape == (2,)
    assert best_score < 1e-3
    assert np.allclose(best_pos, [0.0, 0.0], atol=0.05)


def test_converges_on_shifted_optimum_with_asymmetric_bounds():
    bounds = [(-1.0, 6.0), (-4.0, 2.0)]
    opt = SpiderWebOptimizer(
        func=shifted_sphere,
        bounds=bounds,
        n_spiders=40,
        max_iter=100,
        seed=7,
    )
    best_pos, best_score, _ = opt.optimize(record_history=False)

    assert best_score < 1e-2
    assert np.allclose(best_pos, [2.5, -1.5], atol=0.1)


def test_converges_on_1d_and_higher_dimensions():
    opt_1d = SpiderWebOptimizer(
        func=lambda x: float((x[0] - 3.0) ** 2),
        bounds=[(-10.0, 10.0)],
        n_spiders=25,
        max_iter=60,
        seed=1,
    )
    pos_1d, score_1d, _ = opt_1d.optimize(record_history=False)
    assert pos_1d.shape == (1,)
    assert score_1d < 1e-2

    opt_5d = SpiderWebOptimizer(
        func=sphere,
        bounds=[(-5.0, 5.0)] * 5,
        n_spiders=50,
        max_iter=120,
        seed=2,
    )
    pos_5d, score_5d, _ = opt_5d.optimize(record_history=False)
    assert pos_5d.shape == (5,)
    assert score_5d < 0.25


def test_strictly_respects_bounds_every_iteration():
    bounds = [(-2.0, 3.0), (10.0, 15.0), (-100.0, -50.0)]
    lower = np.array([b[0] for b in bounds])
    upper = np.array([b[1] for b in bounds])

    opt = SpiderWebOptimizer(
        func=sphere,
        bounds=bounds,
        n_spiders=30,
        max_iter=40,
        seed=123,
    )
    best_pos, _, history = opt.optimize(record_history=True)

    assert np.all(best_pos >= lower) and np.all(best_pos <= upper)
    for pos_snapshot in history["positions"]:
        assert np.all(pos_snapshot >= lower)
        assert np.all(pos_snapshot <= upper)


def test_reproducibility_with_same_seed():
    kwargs = dict(
        func=rastrigin,
        bounds=[(-5.12, 5.12), (-5.12, 5.12)],
        n_spiders=30,
        max_iter=40,
        seed=99,
    )
    pos1, score1, _ = SpiderWebOptimizer(**kwargs).optimize(record_history=False)
    pos2, score2, _ = SpiderWebOptimizer(**kwargs).optimize(record_history=False)

    assert score1 == score2
    assert np.array_equal(pos1, pos2)


def test_different_seeds_produce_different_trajectories():
    common = dict(
        func=rastrigin,
        bounds=[(-5.12, 5.12), (-5.12, 5.12)],
        n_spiders=20,
        max_iter=15,
    )
    _, _, hist1 = SpiderWebOptimizer(**common, seed=10).optimize(record_history=True)
    _, _, hist2 = SpiderWebOptimizer(**common, seed=20).optimize(record_history=True)

    assert not np.array_equal(hist1["positions"][0], hist2["positions"][0])


def test_best_score_is_monotonically_non_increasing():
    opt = SpiderWebOptimizer(
        func=rastrigin,
        bounds=[(-5.12, 5.12), (-5.12, 5.12)],
        n_spiders=35,
        max_iter=50,
        seed=42,
    )
    _, final_best, history = opt.optimize(record_history=True)
    scores = history["best_score"]

    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))
    assert final_best <= scores[-1]


def test_history_recording_toggle():
    opt = SpiderWebOptimizer(
        func=sphere,
        bounds=[(-5.0, 5.0), (-5.0, 5.0)],
        n_spiders=20,
        max_iter=25,
        seed=5,
    )
    _, _, hist_on = opt.optimize(record_history=True)
    _, _, hist_off = opt.optimize(record_history=False)

    for key in ("positions", "targets", "scout_mask", "best_pos", "best_score"):
        assert len(hist_on[key]) == 25
        assert len(hist_off[key]) == 0

    assert hist_on["positions"][0].shape == (20, 2)
    assert hist_on["targets"][0].shape == (20,)
    assert hist_on["scout_mask"][0].shape == (20,)


def test_constant_objective_produces_no_nans():
    """Ensures f_worst == f_best does not cause division-by-zero errors."""
    opt = SpiderWebOptimizer(
        func=lambda x: 5.0,
        bounds=[(-1.0, 1.0), (-1.0, 1.0)],
        n_spiders=15,
        max_iter=20,
        seed=0,
    )
    best_pos, best_score, history = opt.optimize(record_history=True)

    assert best_score == 5.0
    assert np.all(np.isfinite(best_pos))
    assert all(np.all(np.isfinite(p)) for p in history["positions"])


@pytest.mark.parametrize("scout_ratio,expected_scouts", [(0.0, 1), (0.2, 4), (0.5, 10)])
def test_scout_mask_counts(scout_ratio, expected_scouts):
    opt = SpiderWebOptimizer(
        func=sphere,
        bounds=[(-5.0, 5.0), (-5.0, 5.0)],
        n_spiders=20,
        max_iter=5,
        scout_ratio=scout_ratio,
        seed=42,
    )
    _, _, history = opt.optimize(record_history=True)

    for mask in history["scout_mask"]:
        assert int(np.sum(mask)) == expected_scouts