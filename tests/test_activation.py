import numpy as np

from neural_network.activation import sigmoid


def test_sigmoid_at_zero_is_one_half():
    assert sigmoid(0) == 0.5


def test_sigmoid_matches_tutorial_example():
    assert np.isclose(sigmoid(7), 0.9990889488055994)


def test_sigmoid_maps_array_values_into_zero_to_one():
    values = sigmoid(np.array([-3.0, 0.0, 3.0]))
    assert np.all((values > 0) & (values < 1))
    assert np.all(np.diff(values) > 0)
