import numpy as np

from neural_network.activation import sigmoid


class Neuron:
    """A sigmoid neuron with one weight per input and a bias."""

    def __init__(self, weights, bias):
        self.weights = np.asarray(weights, dtype=float)
        self.bias = float(bias)

    def feedforward(self, inputs):
        """Return sigmoid(dot(weights, inputs) + bias)."""
        inputs = np.asarray(inputs, dtype=float)
        total = np.dot(self.weights, inputs) + self.bias
        return sigmoid(total)
