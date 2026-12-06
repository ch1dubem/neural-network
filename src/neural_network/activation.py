import numpy as np


def sigmoid(value):
    """Return the logistic sigmoid of a scalar or NumPy array."""
    return 1 / (1 + np.exp(-value))


def sigmoid_derivative(output):
    """Return the sigmoid slope from an already computed activation."""
    return output * (1 - output)
