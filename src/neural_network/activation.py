import numpy as np


def sigmoid(value):
    """Return the logistic sigmoid of a scalar or NumPy array."""
    return 1 / (1 + np.exp(-value))
