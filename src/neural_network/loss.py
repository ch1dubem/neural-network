import numpy as np


def mse_loss(y_true, y_pred):
    """Return the mean squared error between matching target and output arrays."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return np.mean((y_true - y_pred) ** 2)
