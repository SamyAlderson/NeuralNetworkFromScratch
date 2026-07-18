import numpy as np
from typing import Tuple
from src.neural_network import NeuralNetwork
from src.activation_functions import sigmoid, sigmoid_derivative
from src.data.mnist_dataset import MNISTDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

def train_neural_network(
    dataset: MNISTDataset,
    learning_rate: float,
    num_epochs: int,
    num_hidden_units: int
) -> Tuple[NeuralNetwork, np.ndarray, np.ndarray]:
    """
    Train the neural network on the provided dataset.

    Args:
    - dataset: MNIST dataset for training and testing
    - learning_rate: Learning rate for the neural network
    - num_epochs: Number of epochs for training
    - num_hidden_units: Number of units in the hidden layer

    Returns:
    - A tuple containing the trained neural network, actual predictions, and true labels
    """
    # Split the dataset into training and testing sets
    train_features, test_features, train_labels, test_labels = train_test_split(
        dataset.features,
        dataset.labels,
        test_size=0.2,
        random_state=42
    )

    # Initialize the neural network
    neural_network = NeuralNetwork(
        input_units=dataset.features.shape[1],
        hidden_units=num_hidden_units,
        output_units=dataset.labels.shape[1]
    )

    # Train the neural network
    for epoch in range(num_epochs):
        # Forward pass
        output = neural_network.forward_pass(train_features)

        # Calculate the loss
        loss = np.mean((output - train_labels) ** 2)

        # Backward pass
        neural_network.backward_pass(
            output=output,
            labels=train_labels,
            derivatives=sigmoid_derivative
        )

        # Update the weights
        neural_network.update_weights(learning_rate)

        # Print the loss at each epoch
        print(f"Epoch {epoch+1}, Loss: {loss}")

    # Make predictions on the test set
    predictions = neural_network.forward_pass(test_features)

    return neural_network, predictions, test_labels

def evaluate_neural_network(neural_network: NeuralNetwork, test_features: np.ndarray, test_labels: np.ndarray) -> float:
    """
    Evaluate the neural network on the test set.

    Args:
    - neural_network: Trained neural network
    - test_features: Features of the test set
    - test_labels: Labels of the test set

    Returns:
    - The accuracy of the neural network on the test set
    """
    # Make predictions on the test set
    predictions = neural_network.forward_pass(test_features)

    # Calculate the accuracy
    accuracy = accuracy_score(test_labels, (predictions > 0.5).astype(int))

    return accuracy

def main():
    """
    Main entry point for the neural network training and evaluation.
    """
    # Load the MNIST dataset
    dataset = MNISTDataset()

    # Define the hyperparameters
    learning_rate = 0.01
    num_epochs = 100
    num_hidden_units = 256

    # Train the neural network
    neural_network, predictions, test_labels = train_neural_network(
        dataset=dataset,
        learning_rate=learning_rate,
        num_epochs=num_epochs,
        num_hidden_units=num_hidden_units
    )

    # Evaluate the neural network
    accuracy = evaluate_neural_network(neural_network, dataset.features, dataset.labels)

    # Print the accuracy
    print(f"Accuracy: {accuracy:.2f}")

    # Plot the loss curve
    plt.plot(range(1, num_epochs+1), [neural_network.loss_history[i] for i in range(num_epochs)])
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curve")
    plt.show()

if __name__ == "__main__":
    main()