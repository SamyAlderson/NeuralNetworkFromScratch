# src/activation_functions.py

"""
Activation functions implementation for neural network.

This module implements several activation functions used in neural networks,
including sigmoid and ReLU.

Author: [Your Name]
"""

import numpy as np

def sigmoid(x: np.ndarray) -> np.ndarray:
    """
    Compute the sigmoid of x.

    Args:
    - x: Input array to compute sigmoid.

    Returns:
    - Sigmoid of the input array.
    """
    # Sigmoid function: f(x) = 1 / (1 + exp(-x))
    return 1 / (1 + np.exp(-x))


def sigmoid_derivative(x: np.ndarray) -> np.ndarray:
    """
    Compute the derivative of the sigmoid function.

    Args:
    - x: Input array to compute derivative.

    Returns:
    - Derivative of the sigmoid function at the given input.
    """
    # Derivative of sigmoid: f'(x) = f(x) * (1 - f(x))
    return sigmoid(x) * (1 - sigmoid(x))


def relu(x: np.ndarray) -> np.ndarray:
    """
    Compute the ReLU of x.

    Args:
    - x: Input array to compute ReLU.

    Returns:
    - ReLU of the input array.
    """
    # ReLU function: f(x) = max(0, x)
    return np.maximum(0, x)


def relu_derivative(x: np.ndarray) -> np.ndarray:
    """
    Compute the derivative of the ReLU function.

    Args:
    - x: Input array to compute derivative.

    Returns:
    - Derivative of the ReLU function at the given input.
    """
    # Derivative of ReLU: f'(x) = 1 if x > 0, 0 otherwise
    return np.where(x > 0, 1, 0)