import numpy as np

from neural_network.network import OurNeuralNetwork


network = OurNeuralNetwork()
inputs = np.array([2, 3])
print(network.feedforward(inputs))
