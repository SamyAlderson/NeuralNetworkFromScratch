# NeuralNetworkFromScratch

> Implement a neural network from scratch in Python for binary classification tasks.

## Overview
NeuralNetworkFromScratch is a Python implementation of a simple feedforward neural network designed for binary classification tasks. This project aims to provide a basic understanding of neural network architecture and training processes from scratch, without relying on existing deep learning libraries. By leveraging the MNIST dataset, this project demonstrates the effectiveness of neural networks in image classification tasks.

## Features
- **Feedforward Architecture**: A simple neural network architecture suitable for binary classification tasks.
- **Activation Functions**: Implementation of sigmoid and ReLU activation functions for improved model performance.
- **MNIST Dataset**: Loading and preprocessing of the MNIST dataset for training and testing.
- **Neural Network Class**: A Python class implementing the neural network architecture and training process.
- **Unit Testing**: Comprehensive unit tests for the neural network functionality.
- **Scalable Design**: Modular design allowing for easy extension and customization of the neural network architecture.
- **Documentation**: Clear and concise documentation of the project structure and usage.

## Getting Started

### Prerequisites
- Python 3.8 or higher
- NumPy 1.20 or higher
- Matplotlib 3.4 or higher (for visualization)

### Installation
```bash
# Clone the repository
git clone https://github.com/your-username/NeuralNetworkFromScratch.git

# Install required dependencies
pip install -r requirements.txt
```

### Usage
```bash
# Train the neural network on the MNIST dataset
python src/main.py train

# Evaluate the trained model on the test dataset
python src/main.py evaluate

# Visualize the model's performance using a confusion matrix
python src/main.py visualize
```

## Architecture
The project structure consists of the following key files:
- `src/main.py`: The main entry point for neural network training and evaluation.
- `src/neural_network.py`: The implementation of the neural network class and training process.
- `src/activation_functions.py`: The implementation of activation functions (e.g. sigmoid, ReLU).
- `tests/test_neural_network.py`: Comprehensive unit tests for the neural network functionality.
- `data/mnist_dataset.py`: Loading and preprocessing of the MNIST dataset for training and testing.

## API Reference
The neural network class provides the following public interfaces:
- `__init__`: Initializes the neural network with the specified architecture and hyperparameters.
- `train`: Trains the neural network on the provided dataset.
- `evaluate`: Evaluates the trained model on the provided test dataset.

## Testing
```bash
# Run unit tests
python -m unittest discover -s tests
```

## Contributing
1. Fork the repository
2. Create a feature branch
3. Commit changes
4. Push and open a PR

## License
MIT License