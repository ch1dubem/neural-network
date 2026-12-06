import numpy as np

from neural_network.dataset import TRAINING_DATA, TRAINING_LABELS


def test_tutorial_dataset_has_four_two_feature_samples_and_labels():
    assert TRAINING_DATA.shape == (4, 2)
    assert TRAINING_LABELS.shape == (4,)
    assert np.array_equal(TRAINING_DATA[0], [-2, -1])
    assert np.array_equal(TRAINING_LABELS, [1, 0, 0, 1])
