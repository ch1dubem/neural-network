import numpy as np

from neural_network.neuron import Neuron


def test_neuron_matches_tutorial_calculation():
    neuron = Neuron(np.array([0, 1]), 4)
    assert np.isclose(neuron.feedforward(np.array([2, 3])), 0.9990889488055994)


def test_neuron_uses_each_input_weight_and_bias():
    neuron = Neuron([2, -1], 0.5)
    expected = 1 / (1 + np.exp(-1.5))
    assert np.isclose(neuron.feedforward([1, 1]), expected)


def test_neuron_returns_probability_range():
    neuron = Neuron([1, 1], 0)
    result = neuron.feedforward([0, 0])
    assert 0 < result < 1
