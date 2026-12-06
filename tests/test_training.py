import numpy as np
import pytest

from neural_network.dataset import TRAINING_DATA, TRAINING_LABELS
from neural_network.loss import mse_loss

from neural_network.network import OurNeuralNetwork


def test_gradients_match_finite_differences_for_all_nine_parameters():
    network = OurNeuralNetwork()
    neurons = (network.h1, network.h2, network.o1)
    network.h1.weights[:] = [0.3, -0.2]
    network.h2.weights[:] = [-0.1, 0.4]
    network.o1.weights[:] = [0.6, -0.7]
    inputs = [-2, -1]
    target = 1
    step = 1e-5

    def loss():
        return (network.feedforward(inputs) - target) ** 2

    gradients = network.gradients(inputs, target)
    for neuron, (dw, db) in zip(neurons, gradients, strict=True):
        for i in range(2):
            original = neuron.weights[i]
            neuron.weights[i] = original + step
            above = loss()
            neuron.weights[i] = original - step
            below = loss()
            neuron.weights[i] = original
            np.testing.assert_allclose(dw[i], (above - below) / (2 * step))

        original = neuron.bias
        neuron.bias = original + step
        above = loss()
        neuron.bias = original - step
        below = loss()
        neuron.bias = original
        np.testing.assert_allclose(db, (above - below) / (2 * step))


def test_one_pass_applies_each_update_before_the_next_sample():
    network = OurNeuralNetwork.randomized(seed=7)
    expected = OurNeuralNetwork.randomized(seed=7)
    for x, y in zip(TRAINING_DATA, TRAINING_LABELS):
        gradients = expected.gradients(x, y)
        for neuron, (dw, db) in zip((expected.h1, expected.h2, expected.o1), gradients):
            neuron.weights -= 0.05 * dw
            neuron.bias -= 0.05 * db

    network.train(TRAINING_DATA, TRAINING_LABELS, epochs=1, learning_rate=0.05)
    for name in ("h1", "h2", "o1"):
        actual, reference = getattr(network, name), getattr(expected, name)
        np.testing.assert_allclose(actual.weights, reference.weights)
        assert actual.bias == pytest.approx(reference.bias)


def test_training_reduces_sample_loss():
    network = OurNeuralNetwork.randomized(seed=42)

    def loss():
        return mse_loss(TRAINING_LABELS, [network.feedforward(x) for x in TRAINING_DATA])

    before = loss()
    network.train(TRAINING_DATA, TRAINING_LABELS, epochs=20)
    assert loss() < before


def test_mismatched_labels_are_rejected_before_training():
    network = OurNeuralNetwork()
    with pytest.raises(ValueError, match="one label"):
        network.train(TRAINING_DATA, TRAINING_LABELS[:-1])
    assert network.o1.bias == 0
