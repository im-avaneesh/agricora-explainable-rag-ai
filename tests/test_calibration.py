import numpy as np

from ml.calibration import apply_temperature, ece, fit_temperature, pick_threshold


def test_temperature_keeps_ranking_and_sums_to_one():
    probs = np.array([[0.7, 0.2, 0.1]])
    softer = apply_temperature(probs, 2.0)
    assert np.isclose(softer.sum(), 1) and softer.argmax() == 0 and softer.max() < 0.7
    assert np.allclose(apply_temperature(probs, 1.0), probs)


def test_fit_softens_an_overconfident_model():
    y = np.array([0, 1] * 50)
    probs = np.tile([0.99, 0.01], (100, 1))        # always sure, right half the time
    temperature = fit_temperature(probs, y)
    assert temperature > 1 and ece(apply_temperature(probs, temperature), y) < ece(probs, y)


def test_threshold_reaches_the_target():
    probs = np.array([[0.95, 0.05], [0.9, 0.1], [0.6, 0.4], [0.55, 0.45]])
    y = np.array([0, 0, 1, 1])
    assert pick_threshold(probs, y, 1.0) == 0.61
