import unittest
from unittest.mock import patch
import numpy as np
from src.neural_network import NeuralNetwork
from src.activation_functions import Sigmoid, ReLU
from src.data import load_mnist

class TestNeuralNetwork(unittest.TestCase):
    def setUp(self):
        self.x_train, self.y_train, self.x_test, self.y_test = load_mnist()
        self.model = NeuralNetwork(784, 256, 10, activation_functions=[Sigmoid(), ReLU()])

    def test_neural_network_init(self):
        self.assertEqual(self.model.input_dim, 784)
        self.assertEqual(self.model.hidden_dim, 256)
        self.assertEqual(self.model.output_dim, 10)

    @patch('src.data.load_mnist')
    def test_neural_network_train(self, mock_load_mnist):
        mock_load_mnist.return_value = (self.x_train, self.y_train, self.x_test, self.y_test)
        self.model.train(X=self.x_train, y=self.y_train, epochs=10)
        self.assertTrue(self.model.weights_initialized)

    def test_neural_network_forward_pass(self):
        input_data = np.random.rand(1, 784)
        output = self.model.forward_pass(input_data)
        self.assertEqual(output.shape, (1, 10))

    def test_neural_network_backward_pass(self):
        input_data = np.random.rand(1, 784)
        output = self.model.forward_pass(input_data)
        gradients = self.model.backward_pass(output, np.random.rand(1, 10))
        self.assertEqual(gradients.shape, (1, 784))

    def test_neural_network_update_weights(self):
        input_data = np.random.rand(1, 784)
        output = self.model.forward_pass(input_data)
        gradients = self.model.backward_pass(output, np.random.rand(1, 10))
        self.model.update_weights(gradients, learning_rate=0.01)
        self.assertTrue(self.model.weights_updated)

    def test_neural_network_predict(self):
        input_data = np.random.rand(1, 784)
        output = self.model.forward_pass(input_data)
        prediction = self.model.predict(output)
        self.assertEqual(prediction.shape, (1,))

if __name__ == '__main__':
    unittest.main()