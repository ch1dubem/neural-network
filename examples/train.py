from neural_network.dataset import TRAINING_DATA, TRAINING_LABELS
from neural_network.loss import mse_loss
from neural_network.network import OurNeuralNetwork


def training_loss(network):
    predictions = [network.feedforward(row) for row in TRAINING_DATA]
    return mse_loss(TRAINING_LABELS, predictions)


def main():
    network = OurNeuralNetwork.randomized(seed=42)
    print(f"Initial training MSE: {training_loss(network):.6f}")
    network.train(TRAINING_DATA, TRAINING_LABELS, epochs=1000, learning_rate=0.1)
    print(f"Final training MSE: {training_loss(network):.6f}")

    for name, inputs in [("Emily", [-7, -3]), ("Frank", [20, 2])]:
        print(f"{name}: {network.feedforward(inputs):.3f}")


if __name__ == "__main__":
    main()
