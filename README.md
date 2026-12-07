# Neural Network

## Description of the Project

I built a small neural network in Python to see how each weight changes during training. Two hidden neurons feed into one output neuron. The network uses a sigmoid activation function and updates its six weights and three biases after each training example.

## User Stories

- As a learner, I can run a single neuron and compare its output with the full network.
- As a learner, I can compare the mean squared error before and after training.
- As a developer, I can check the backpropagation calculations against numerical estimates.

## Setup

### Prerequisites

- Python 3.10 or later

From the project directory, run these commands on macOS or Linux.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

### Running the Examples

```sh
PYTHONPATH=src python examples/neuron.py
PYTHONPATH=src python examples/network.py
PYTHONPATH=src python examples/loss.py
PYTHONPATH=src python examples/train.py
```

### Running the Tests

```sh
python -m pytest -q
```

## Technologies Used

- Python
- NumPy
- pytest

## Demo

The training example uses a fixed seed and makes 1,000 passes through four rows of data at a learning rate of 0.1.

```text
Initial training MSE: 0.217714
Final training MSE: 0.001497
Emily: 0.967
Frank: 0.039
```

The first two lines measure how closely the network fits the training rows. The last two are sigmoid scores for two new inputs from the tutorial. The tutorial uses height and weight to illustrate binary labels. Four examples cannot establish whether a model can reliably predict anyone’s gender.

## Future Work

- Plot the loss over the course of training.
- Try a larger dataset with a separate test set to measure how well the network handles new inputs.

## Resources

- [Machine Learning for Beginners: An Introduction to Neural Networks](https://victorzhou.com/blog/intro-to-neural-networks/)

## Thanks

Thanks to Victor Zhou for walking through the math behind each weight update.
