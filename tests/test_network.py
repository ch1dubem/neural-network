import numpy as np

from neural_network.network import OurNeuralNetwork


def test_network_matches_tutorial_feedforward_value():
    network = OurNeuralNetwork()
    assert np.isclose(network.feedforward([2, 3]), 0.7216325609518421)


def test_both_hidden_neurons_receive_the_original_input():
    network = OurNeuralNetwork()
    expected_hidden_output = 1 / (1 + np.exp(-3))
    assert np.isclose(network.h1.feedforward([2, 3]), expected_hidden_output)
    assert np.isclose(network.h2.feedforward([2, 3]), expected_hidden_output)


def test_network_output_changes_with_input():
    network = OurNeuralNetwork()
    assert network.feedforward([0, 0]) != network.feedforward([2, 3])
