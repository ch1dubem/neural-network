import numpy as np

from neural_network.activation import sigmoid, sigmoid_derivative


def test_sigmoid_at_zero_is_one_half():
    assert sigmoid(0) == 0.5


def test_sigmoid_matches_tutorial_example():
    assert np.isclose(sigmoid(7), 0.9990889488055994)


def test_sigmoid_maps_array_values_into_zero_to_one():
    values = sigmoid(np.array([-3.0, 0.0, 3.0]))
    assert np.all((values > 0) & (values < 1))
    assert np.all(np.diff(values) > 0)


def test_sigmoid_derivative_at_zero_input():
    assert sigmoid_derivative(sigmoid(0)) == 0.25


def test_sigmoid_derivative_matches_numerical_slopes():
    x = np.array([-4., -1., 0., 2., 5.])
    step = 1e-5
    slopes = (sigmoid(x + step) - sigmoid(x - step)) / (2 * step)
    np.testing.assert_allclose(sigmoid_derivative(sigmoid(x)), slopes)
