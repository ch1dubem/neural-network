import numpy as np

from neural_network.neuron import Neuron


neuron = Neuron(weights=np.array([0, 1]), bias=4)
inputs = np.array([2, 3])
print(neuron.feedforward(inputs))
