# src/neural_network.py

import numpy as np
from typing import Tuple
from activation_functions import sigmoid, relu, tanh

class NeuralNetwork:
    """
    A neural network class implementing a simple feedforward architecture for binary classification tasks.
    
    Attributes:
    -----------
    layers : list
        A list of layer sizes, representing the architecture of the neural network.
    weights : list
        A list of weight matrices, with each matrix corresponding to a layer in the network.
    biases : list
        A list of bias vectors, with each vector corresponding to a layer in the network.
    activations : list
        A list of activation functions, with each function corresponding to a layer in the network.
    
    Methods:
    --------
    forward_propagation(inputs)
        Performs forward propagation through the network, computing the output for a given input.
    backward_propagation(targets)
        Performs backward propagation through the network, computing the gradients of the loss with respect to each weight and bias.
    train(X, targets, learning_rate, num_iterations)
        Trains the network on the given data, using backpropagation to update the weights and biases.
    predict(inputs)
        Uses the trained network to make predictions on a given input.
    """

    def __init__(self, layers: list):
        """
        Initializes the neural network with the given architecture.
        
        Parameters:
        -----------
        layers : list
            A list of layer sizes, representing the architecture of the neural network.
        """
        self.layers = layers
        self.weights = [np.random.randn(layers[i], layers[i+1]) for i in range(len(layers)-1)]
        self.biases = [np.zeros((layers[i+1], 1)) for i in range(len(layers)-1)]
        self.activations = [relu, sigmoid, tanh]
        self.output = None

    def forward_propagation(self, inputs: np.ndarray) -> np.ndarray:
        """
        Performs forward propagation through the network, computing the output for a given input.
        
        Parameters:
        -----------
        inputs : np.ndarray
            The input to the network, shape (n_samples, n_features).
        
        Returns:
        --------
        output : np.ndarray
            The output of the network, shape (n_samples, n_classes).
        """
        outputs = inputs
        for i in range(len(self.layers)-1):
            outputs = self.activations[i](np.dot(self.weights[i], outputs) + self.biases[i])
        self.output = outputs
        return outputs

    def backward_propagation(self, targets: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Performs backward propagation through the network, computing the gradients of the loss with respect to each weight and bias.
        
        Parameters:
        -----------
        targets : np.ndarray
            The true labels for the training examples, shape (n_samples, n_classes).
        
        Returns:
        --------
        dweights : np.ndarray
            The gradients of the loss with respect to each weight, shape (n_layers-1, n_features).
        dbiases : np.ndarray
            The gradients of the loss with respect to each bias, shape (n_layers-1, 1).
        """
        dweights = [np.zeros_like(self.weights[i]) for i in range(len(self.weights))]
        dbiases = [np.zeros_like(self.biases[i]) for i in range(len(self.biases))]
        doutput = 2 * (self.output - targets)
        for i in range(len(self.layers)-2, -1, -1):
            doutput = np.dot(self.weights[i+1].T, doutput) * self.activations[i](self.output, derivative=True)
            dweights[i] += np.dot(doutput, self.output.T)
            dbiases[i] += np.sum(doutput, axis=0, keepdims=True)
        return dweights, dbiases

    def train(self, X: np.ndarray, targets: np.ndarray, learning_rate: float, num_iterations: int):
        """
        Trains the network on the given data, using backpropagation to update the weights and biases.
        
        Parameters:
        -----------
        X : np.ndarray
            The training data, shape (n_samples, n_features).
        targets : np.ndarray
            The true labels for the training examples, shape (n_samples, n_classes).
        learning_rate : float
            The learning rate for the optimizer.
        num_iterations : int
            The number of iterations to train for.
        """
        for _ in range(num_iterations):
            self.forward_propagation(X)
            dweights, dbiases = self.backward_propagation(targets)
            for i in range(len(self.weights)):
                self.weights[i] -= learning_rate * dweights[i]
                self.biases[i] -= learning_rate * dbiases[i]

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        """
        Uses the trained network to make predictions on a given input.
        
        Parameters:
        -----------
        inputs : np.ndarray
            The input to the network, shape (n_samples, n_features).
        
        Returns:
        --------
        output : np.ndarray
            The output of the network, shape (n_samples, n_classes).
        """
        return self.forward_propagation(inputs)