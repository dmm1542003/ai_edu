"""
Simple Neural Network from Scratch

A complete implementation of a multi-layer neural network using only NumPy.
Educational implementation with detailed comments.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional


class ActivationFunction:
    """Collection of activation functions and their derivatives."""

    @staticmethod
    def sigmoid(x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))  # Clip for numerical stability

    @staticmethod
    def sigmoid_derivative(x):
        s = ActivationFunction.sigmoid(x)
        return s * (1 - s)

    @staticmethod
    def tanh(x):
        return np.tanh(x)

    @staticmethod
    def tanh_derivative(x):
        return 1 - np.tanh(x) ** 2

    @staticmethod
    def relu(x):
        return np.maximum(0, x)

    @staticmethod
    def relu_derivative(x):
        return (x > 0).astype(float)

    @staticmethod
    def leaky_relu(x, alpha=0.01):
        return np.where(x > 0, x, alpha * x)

    @staticmethod
    def leaky_relu_derivative(x, alpha=0.01):
        return np.where(x > 0, 1, alpha)


class NeuralNetwork:
    """
    Simple feedforward neural network.

    Architecture:
        Input → Hidden Layer(s) → Output

    Features:
        - Multiple hidden layers
        - Choice of activation functions
        - Backpropagation training
        - Mini-batch gradient descent
    """

    def __init__(
        self,
        layer_sizes: List[int],
        activation: str = 'relu',
        learning_rate: float = 0.01,
        random_seed: Optional[int] = None
    ):
        """
        Initialize neural network.

        Args:
            layer_sizes: List of layer sizes [input, hidden1, hidden2, ..., output]
            activation: Activation function ('relu', 'sigmoid', 'tanh')
            learning_rate: Learning rate for gradient descent
            random_seed: Random seed for reproducibility
        """
        if random_seed is not None:
            np.random.seed(random_seed)

        self.layer_sizes = layer_sizes
        self.num_layers = len(layer_sizes)
        self.learning_rate = learning_rate

        # Set activation function
        if activation == 'relu':
            self.activation = ActivationFunction.relu
            self.activation_derivative = ActivationFunction.relu_derivative
        elif activation == 'sigmoid':
            self.activation = ActivationFunction.sigmoid
            self.activation_derivative = ActivationFunction.sigmoid_derivative
        elif activation == 'tanh':
            self.activation = ActivationFunction.tanh
            self.activation_derivative = ActivationFunction.tanh_derivative
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # Initialize weights and biases
        self.weights = []
        self.biases = []

        for i in range(self.num_layers - 1):
            # He initialization for ReLU, Xavier for sigmoid/tanh
            if activation == 'relu':
                weight_scale = np.sqrt(2.0 / layer_sizes[i])
            else:
                weight_scale = np.sqrt(1.0 / layer_sizes[i])

            w = np.random.randn(layer_sizes[i+1], layer_sizes[i]) * weight_scale
            b = np.zeros((layer_sizes[i+1], 1))

            self.weights.append(w)
            self.biases.append(b)

        # Training history
        self.train_losses = []
        self.val_losses = []

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray]]:
        """
        Forward propagation.

        Args:
            X: Input data [batch_size, input_size] or [input_size, 1]

        Returns:
            output: Network output
            activations: List of activations at each layer
            z_values: List of pre-activation values
        """
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        elif X.ndim == 2:
            X = X.T  # [input_size, batch_size]

        activations = [X]
        z_values = []

        current = X

        # Forward through all layers
        for i in range(self.num_layers - 1):
            z = self.weights[i] @ current + self.biases[i]
            z_values.append(z)

            # Activation (use sigmoid for output layer in classification)
            if i == self.num_layers - 2 and self.layer_sizes[-1] == 1:
                # Binary classification output
                current = ActivationFunction.sigmoid(z)
            else:
                current = self.activation(z)

            activations.append(current)

        return current, activations, z_values

    def backward(
        self,
        X: np.ndarray,
        y: np.ndarray,
        activations: List[np.ndarray],
        z_values: List[np.ndarray]
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Backpropagation to compute gradients.

        Args:
            X: Input data
            y: True labels
            activations: Forward pass activations
            z_values: Forward pass pre-activation values

        Returns:
            weight_gradients: Gradients for weights
            bias_gradients: Gradients for biases
        """
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        elif y.ndim == 2:
            y = y.T

        batch_size = y.shape[1]

        # Initialize gradients
        weight_gradients = [np.zeros_like(w) for w in self.weights]
        bias_gradients = [np.zeros_like(b) for b in self.biases]

        # Output layer error (assuming MSE loss)
        delta = activations[-1] - y

        # Backpropagate through layers
        for i in reversed(range(self.num_layers - 1)):
            # Gradient for weights and biases
            weight_gradients[i] = (delta @ activations[i].T) / batch_size
            bias_gradients[i] = np.sum(delta, axis=1, keepdims=True) / batch_size

            # Propagate error to previous layer
            if i > 0:
                delta = (self.weights[i].T @ delta) * self.activation_derivative(z_values[i-1])

        return weight_gradients, bias_gradients

    def update_parameters(
        self,
        weight_gradients: List[np.ndarray],
        bias_gradients: List[np.ndarray]
    ):
        """Update weights and biases using gradients."""
        for i in range(len(self.weights)):
            self.weights[i] -= self.learning_rate * weight_gradients[i]
            self.biases[i] -= self.learning_rate * bias_gradients[i]

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 100,
        batch_size: int = 32,
        verbose: bool = True
    ):
        """
        Train the neural network.

        Args:
            X_train: Training data [num_samples, input_size]
            y_train: Training labels [num_samples, output_size]
            X_val: Validation data (optional)
            y_val: Validation labels (optional)
            epochs: Number of training epochs
            batch_size: Mini-batch size
            verbose: Print training progress
        """
        n_samples = len(X_train)
        n_batches = n_samples // batch_size

        for epoch in range(epochs):
            # Shuffle data
            indices = np.random.permutation(n_samples)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]

            epoch_loss = 0

            # Mini-batch training
            for batch in range(n_batches):
                start = batch * batch_size
                end = start + batch_size

                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                # Forward pass
                output, activations, z_values = self.forward(X_batch)

                # Compute loss
                loss = np.mean((output.T - y_batch) ** 2)
                epoch_loss += loss

                # Backward pass
                weight_grads, bias_grads = self.backward(X_batch, y_batch, activations, z_values)

                # Update parameters
                self.update_parameters(weight_grads, bias_grads)

            # Average loss
            avg_loss = epoch_loss / n_batches
            self.train_losses.append(avg_loss)

            # Validation loss
            if X_val is not None and y_val is not None:
                val_output, _, _ = self.forward(X_val)
                val_loss = np.mean((val_output.T - y_val) ** 2)
                self.val_losses.append(val_loss)

                if verbose and (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - Val Loss: {val_loss:.4f}")
            else:
                if verbose and (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        output, _, _ = self.forward(X)
        return output.T

    def plot_loss(self):
        """Plot training and validation loss curves."""
        plt.figure(figsize=(10, 6))
        plt.plot(self.train_losses, label='Training Loss', alpha=0.8)

        if self.val_losses:
            plt.plot(self.val_losses, label='Validation Loss', alpha=0.8)

        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Progress')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    print("=== Simple Neural Network Demo ===\n")

    # Example 1: XOR Problem
    print("Example 1: XOR Problem")
    print("-" * 50)

    # XOR dataset
    X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y_xor = np.array([[0], [1], [1], [0]])

    # Create network
    nn_xor = NeuralNetwork(
        layer_sizes=[2, 4, 1],  # 2 inputs, 4 hidden, 1 output
        activation='relu',
        learning_rate=0.1,
        random_seed=42
    )

    print("Network architecture:", nn_xor.layer_sizes)
    print("Training...")

    # Train
    nn_xor.train(X_xor, y_xor, epochs=1000, batch_size=4, verbose=False)

    # Test
    print("\nResults:")
    for x, y_true in zip(X_xor, y_xor):
        y_pred = nn_xor.predict(x.reshape(1, -1))[0][0]
        print(f"Input: {x} → True: {y_true[0]}, Predicted: {y_pred:.4f}")

    # Plot
    nn_xor.plot_loss()

    # Example 2: Simple Regression
    print("\n\nExample 2: Simple Regression")
    print("-" * 50)

    # Generate data: y = sin(x) + noise
    np.random.seed(42)
    X_reg = np.random.uniform(-np.pi, np.pi, (200, 1))
    y_reg = np.sin(X_reg) + np.random.normal(0, 0.1, (200, 1))

    # Split into train/val
    split = 160
    X_train, X_val = X_reg[:split], X_reg[split:]
    y_train, y_val = y_reg[:split], y_reg[split:]

    # Create network
    nn_reg = NeuralNetwork(
        layer_sizes=[1, 32, 32, 1],
        activation='relu',
        learning_rate=0.01,
        random_seed=42
    )

    print("Training...")
    nn_reg.train(X_train, y_train, X_val, y_val, epochs=200, batch_size=32)

    # Plot predictions
    X_test = np.linspace(-np.pi, np.pi, 100).reshape(-1, 1)
    y_pred = nn_reg.predict(X_test)

    plt.figure(figsize=(10, 6))
    plt.scatter(X_train, y_train, alpha=0.5, label='Training Data')
    plt.scatter(X_val, y_val, alpha=0.5, label='Validation Data')
    plt.plot(X_test, y_pred, 'r-', linewidth=2, label='Predictions')
    plt.plot(X_test, np.sin(X_test), 'g--', label='True Function')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title('Neural Network Regression')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

    print("\nDemo complete!")
