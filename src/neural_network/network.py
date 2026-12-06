import numpy as np

from neural_network.activation import sigmoid_derivative
from neural_network.neuron import Neuron


class OurNeuralNetwork:
    """The tutorial's two-input, two-hidden-neuron, one-output network."""

    def __init__(self):
        weights = np.array([0, 1])
        bias = 0
        self.h1 = Neuron(weights, bias)
        self.h2 = Neuron(weights, bias)
        self.o1 = Neuron(weights, bias)

    def _forward(self, inputs):
        hidden = np.array([self.h1.feedforward(inputs), self.h2.feedforward(inputs)])
        return hidden, self.o1.feedforward(hidden)

    def feedforward(self, inputs):
        """Return the prediction for one pair of inputs."""
        return self._forward(inputs)[1]

    def gradients(self, inputs, target):
        """Return (weight, bias) gradients for h1, h2 and o1 for one sample."""
        inputs = np.asarray(inputs, dtype=float)
        hidden, prediction = self._forward(inputs)
        output_delta = 2 * (prediction - target) * sigmoid_derivative(prediction)
        hidden_delta = output_delta * self.o1.weights * sigmoid_derivative(hidden)
        return (
            (hidden_delta[0] * inputs, hidden_delta[0]),
            (hidden_delta[1] * inputs, hidden_delta[1]),
            (output_delta * hidden, output_delta),
        )

    @classmethod
    def randomized(cls, seed=None):
        """Start training with independent normal weights and biases."""
        rng = np.random.default_rng(seed)
        network = cls()
        for neuron in (network.h1, network.h2, network.o1):
            neuron.weights = rng.normal(size=2)
            neuron.bias = rng.normal()
        return network

    def train(self, data, labels, *, epochs=1000, learning_rate=0.1):
        """Update the network in place after each sample, in dataset order."""
        data = np.asarray(data, dtype=float)
        labels = np.asarray(labels, dtype=float)
        if data.ndim != 2 or data.shape[1] != 2 or labels.shape != (len(data),):
            raise ValueError("Expected two inputs and one label per sample")

        neurons = (self.h1, self.h2, self.o1)
        for _ in range(epochs):
            for inputs, target in zip(data, labels):
                gradients = self.gradients(inputs, target)
                for neuron, (dw, db) in zip(neurons, gradients):
                    neuron.weights -= learning_rate * dw
                    neuron.bias -= learning_rate * db
