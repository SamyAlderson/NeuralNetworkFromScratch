# data/mnist_dataset.py

"""
Module for loading and preprocessing the MNIST dataset for training and testing.
"""

import numpy as np
from tensorflow.keras.datasets import mnist
from sklearn.model_selection import train_test_split

def load_mnist_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load the MNIST dataset, split it into training and testing sets, and scale the pixel values to the range [0, 1].

    Returns:
        tuple: Tuple containing the training images, training labels, test images, and test labels.
    """
    # Load the MNIST dataset
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # Scale the pixel values to the range [0, 1]
    x_train = x_train.astype(np.float32) / 255.0
    x_test = x_test.astype(np.float32) / 255.0

    # Reshape the input data to have shape (n_samples, n_features)
    x_train = x_train.reshape(-1, 784)
    x_test = x_test.reshape(-1, 784)

    # Split the training set into training and validation sets
    x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=0.2, random_state=42)

    return x_train, y_train, x_val, y_val, x_test, y_test

def load_mnist_dataset_split(size: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Load a subset of the MNIST dataset, split it into training and testing sets, and scale the pixel values to the range [0, 1].

    Args:
        size: The number of samples to load.

    Returns:
        tuple: Tuple containing the training images, training labels, test images, and test labels.
    """
    # Load the MNIST dataset
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # Scale the pixel values to the range [0, 1]
    x_train = x_train.astype(np.float32) / 255.0
    x_test = x_test.astype(np.float32) / 255.0

    # Reshape the input data to have shape (n_samples, n_features)
    x_train = x_train[:size].reshape(size, 784)
    x_test = x_test[:size].reshape(size, 784)

    # Split the training set into training and testing sets
    x_train, x_val, y_train, y_val = train_test_split(x_train, y_train[:size], test_size=0.2, random_state=42)

    return x_train, y_train, x_val, y_val, x_test, y_test