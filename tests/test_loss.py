import numpy as np

from neural_network.loss import mse_loss


def test_mse_matches_tutorial_example():
    assert mse_loss(np.array([1, 0, 0, 1]), np.array([0, 0, 0, 0])) == 0.5


def test_mse_averages_squared_errors():
    assert np.isclose(mse_loss([1, 2], [0, 4]), 2.5)


def test_mse_is_zero_for_identical_values():
    assert mse_loss([0.2, 0.8], [0.2, 0.8]) == 0
