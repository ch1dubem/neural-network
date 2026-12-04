import numpy as np

from neural_network.neuron import Neuron


class OurNeuralNetwork:
    """The tutorial's two-input, two-hidden-neuron, one-output network."""

    def __init__(self):
        weights = np.array([0, 1])
        bias = 0
        self.h1 = Neuron(weights, bias)
        self.h2 = Neuron(weights, bias)
        self.o1 = Neuron(weights, bias)

    def feedforward(self, inputs):
        """Pass inputs through both hidden neurons and the output neuron."""
        out_h1 = self.h1.feedforward(inputs)
        out_h2 = self.h2.feedforward(inputs)
        return self.o1.feedforward(np.array([out_h1, out_h2]))
