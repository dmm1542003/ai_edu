"""
Deep Neural Network with Modern Techniques

Demonstrates deep networks with:
- Batch normalization
- Dropout regularization
- Residual connections
- Advanced optimizers (Adam)
- Learning rate scheduling
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional, Dict


class Adam:
    """Adam optimizer (Adaptive Moment Estimation)."""

    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.t = 0

        self.m_weights = []
        self.v_weights = []
        self.m_biases = []
        self.v_biases = []

    def initialize(self, weights, biases):
        """Initialize momentum vectors."""
        self.m_weights = [np.zeros_like(w) for w in weights]
        self.v_weights = [np.zeros_like(w) for w in weights]
        self.m_biases = [np.zeros_like(b) for b in biases]
        self.v_biases = [np.zeros_like(b) for b in biases]

    def update(self, weights, biases, weight_grads, bias_grads):
        """Update parameters using Adam."""
        self.t += 1

        for i in range(len(weights)):
            # Update biased first moment estimate
            self.m_weights[i] = self.beta1 * self.m_weights[i] + (1 - self.beta1) * weight_grads[i]
            self.m_biases[i] = self.beta1 * self.m_biases[i] + (1 - self.beta1) * bias_grads[i]

            # Update biased second moment estimate
            self.v_weights[i] = self.beta2 * self.v_weights[i] + (1 - self.beta2) * (weight_grads[i] ** 2)
            self.v_biases[i] = self.beta2 * self.v_biases[i] + (1 - self.beta2) * (bias_grads[i] ** 2)

            # Compute bias-corrected estimates
            m_w_hat = self.m_weights[i] / (1 - self.beta1 ** self.t)
            m_b_hat = self.m_biases[i] / (1 - self.beta1 ** self.t)
            v_w_hat = self.v_weights[i] / (1 - self.beta2 ** self.t)
            v_b_hat = self.v_biases[i] / (1 - self.beta2 ** self.t)

            # Update parameters
            weights[i] -= self.learning_rate * m_w_hat / (np.sqrt(v_w_hat) + self.epsilon)
            biases[i] -= self.learning_rate * m_b_hat / (np.sqrt(v_b_hat) + self.epsilon)


class BatchNormalization:
    """Batch normalization layer."""

    def __init__(self, num_features, epsilon=1e-5, momentum=0.9):
        self.epsilon = epsilon
        self.momentum = momentum

        # Learnable parameters
        self.gamma = np.ones((num_features, 1))
        self.beta = np.zeros((num_features, 1))

        # Running statistics (for inference)
        self.running_mean = np.zeros((num_features, 1))
        self.running_var = np.ones((num_features, 1))

        # Cache for backprop
        self.cache = {}

    def forward(self, x, training=True):
        """
        Forward pass.

        Args:
            x: Input [num_features, batch_size]
            training: Whether in training mode
        """
        if training:
            # Compute batch statistics
            mean = np.mean(x, axis=1, keepdims=True)
            var = np.var(x, axis=1, keepdims=True)

            # Normalize
            x_norm = (x - mean) / np.sqrt(var + self.epsilon)

            # Update running statistics
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mean
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * var

            # Cache for backward
            self.cache = {'x': x, 'mean': mean, 'var': var, 'x_norm': x_norm}
        else:
            # Use running statistics
            x_norm = (x - self.running_mean) / np.sqrt(self.running_var + self.epsilon)

        # Scale and shift
        out = self.gamma * x_norm + self.beta
        return out

    def backward(self, dout):
        """Backward pass."""
        x = self.cache['x']
        mean = self.cache['mean']
        var = self.cache['var']
        x_norm = self.cache['x_norm']

        batch_size = x.shape[1]

        # Gradients
        dgamma = np.sum(dout * x_norm, axis=1, keepdims=True)
        dbeta = np.sum(dout, axis=1, keepdims=True)

        # Gradient w.r.t. normalized x
        dx_norm = dout * self.gamma

        # Gradient w.r.t. variance
        dvar = np.sum(dx_norm * (x - mean) * -0.5 * (var + self.epsilon) ** (-1.5), axis=1, keepdims=True)

        # Gradient w.r.t. mean
        dmean = np.sum(dx_norm * -1 / np.sqrt(var + self.epsilon), axis=1, keepdims=True)
        dmean += dvar * np.sum(-2 * (x - mean), axis=1, keepdims=True) / batch_size

        # Gradient w.r.t. x
        dx = dx_norm / np.sqrt(var + self.epsilon)
        dx += dvar * 2 * (x - mean) / batch_size
        dx += dmean / batch_size

        return dx, dgamma, dbeta


class DeepNeuralNetwork:
    """
    Deep neural network with modern techniques.

    Features:
    - Arbitrary depth
    - Batch normalization
    - Dropout
    - Residual connections
    - Adam optimizer
    """

    def __init__(
        self,
        layer_sizes: List[int],
        use_batch_norm: bool = True,
        dropout_rate: float = 0.0,
        use_residual: bool = False,
        learning_rate: float = 0.001,
        random_seed: Optional[int] = None
    ):
        """
        Initialize deep neural network.

        Args:
            layer_sizes: List of layer sizes
            use_batch_norm: Use batch normalization
            dropout_rate: Dropout probability (0 = no dropout)
            use_residual: Use residual connections
            learning_rate: Learning rate
            random_seed: Random seed
        """
        if random_seed is not None:
            np.random.seed(random_seed)

        self.layer_sizes = layer_sizes
        self.num_layers = len(layer_sizes)
        self.use_batch_norm = use_batch_norm
        self.dropout_rate = dropout_rate
        self.use_residual = use_residual

        # Initialize weights and biases (He initialization)
        self.weights = []
        self.biases = []

        for i in range(self.num_layers - 1):
            w = np.random.randn(layer_sizes[i+1], layer_sizes[i]) * np.sqrt(2.0 / layer_sizes[i])
            b = np.zeros((layer_sizes[i+1], 1))
            self.weights.append(w)
            self.biases.append(b)

        # Batch normalization layers
        self.batch_norms = []
        if use_batch_norm:
            for i in range(self.num_layers - 2):  # Not on output layer
                bn = BatchNormalization(layer_sizes[i+1])
                self.batch_norms.append(bn)

        # Adam optimizer
        self.optimizer = Adam(learning_rate=learning_rate)
        self.optimizer.initialize(self.weights, self.biases)

        # Training history
        self.train_losses = []
        self.val_losses = []
        self.learning_rates = []

    def relu(self, x):
        return np.maximum(0, x)

    def relu_derivative(self, x):
        return (x > 0).astype(float)

    def dropout(self, x, training=True):
        """Apply dropout."""
        if training and self.dropout_rate > 0:
            mask = (np.random.rand(*x.shape) > self.dropout_rate).astype(float)
            return x * mask / (1 - self.dropout_rate)
        return x

    def forward(self, X, training=True):
        """Forward pass with batch norm and dropout."""
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        elif X.ndim == 2:
            X = X.T

        activations = [X]
        z_values = []

        current = X

        for i in range(self.num_layers - 1):
            # Linear transformation
            z = self.weights[i] @ current + self.biases[i]
            z_values.append(z)

            # Batch normalization (before activation)
            if self.use_batch_norm and i < self.num_layers - 2:
                z = self.batch_norms[i].forward(z, training=training)

            # Activation
            if i == self.num_layers - 2:
                # Output layer (no activation for regression)
                a = z
            else:
                a = self.relu(z)

                # Dropout
                a = self.dropout(a, training=training)

                # Residual connection (if dimensions match)
                if self.use_residual and current.shape == a.shape:
                    a = a + current

            current = a
            activations.append(current)

        return current, activations, z_values

    def backward(self, X, y, activations, z_values):
        """Backward pass."""
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        elif y.ndim == 2:
            y = y.T

        batch_size = y.shape[1]

        weight_gradients = [np.zeros_like(w) for w in self.weights]
        bias_gradients = [np.zeros_like(b) for b in self.biases]

        # Output layer error
        delta = activations[-1] - y

        # Backpropagate
        for i in reversed(range(self.num_layers - 1)):
            # Gradients
            weight_gradients[i] = (delta @ activations[i].T) / batch_size
            bias_gradients[i] = np.sum(delta, axis=1, keepdims=True) / batch_size

            if i > 0:
                # Propagate to previous layer
                delta = (self.weights[i].T @ delta)

                # Batch norm backward
                if self.use_batch_norm and i <= self.num_layers - 2:
                    delta, dgamma, dbeta = self.batch_norms[i-1].backward(delta)
                    # Update batch norm parameters
                    self.batch_norms[i-1].gamma -= self.optimizer.learning_rate * dgamma
                    self.batch_norms[i-1].beta -= self.optimizer.learning_rate * dbeta

                # ReLU derivative
                delta = delta * self.relu_derivative(z_values[i-1])

        return weight_gradients, bias_gradients

    def train(
        self,
        X_train,
        y_train,
        X_val=None,
        y_val=None,
        epochs=100,
        batch_size=32,
        lr_schedule=None,
        verbose=True
    ):
        """Train the network."""
        n_samples = len(X_train)
        n_batches = n_samples // batch_size

        for epoch in range(epochs):
            # Learning rate schedule
            if lr_schedule:
                new_lr = lr_schedule(epoch)
                self.optimizer.learning_rate = new_lr
                self.learning_rates.append(new_lr)

            # Shuffle
            indices = np.random.permutation(n_samples)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]

            epoch_loss = 0

            for batch in range(n_batches):
                start = batch * batch_size
                end = start + batch_size

                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                # Forward
                output, activations, z_values = self.forward(X_batch, training=True)

                # Loss
                loss = np.mean((output.T - y_batch) ** 2)
                epoch_loss += loss

                # Backward
                weight_grads, bias_grads = self.backward(X_batch, y_batch, activations, z_values)

                # Update
                self.optimizer.update(self.weights, self.biases, weight_grads, bias_grads)

            avg_loss = epoch_loss / n_batches
            self.train_losses.append(avg_loss)

            # Validation
            if X_val is not None:
                val_output, _, _ = self.forward(X_val, training=False)
                val_loss = np.mean((val_output.T - y_val) ** 2)
                self.val_losses.append(val_loss)

                if verbose and (epoch + 1) % 10 == 0:
                    lr_str = f" - LR: {self.optimizer.learning_rate:.6f}" if lr_schedule else ""
                    print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - Val: {val_loss:.4f}{lr_str}")

    def predict(self, X):
        """Make predictions."""
        output, _, _ = self.forward(X, training=False)
        return output.T


# ============================================================================
# Demo
# ============================================================================

if __name__ == "__main__":
    print("=== Deep Neural Network Demo ===\n")

    # Generate complex dataset
    np.random.seed(42)
    n_samples = 500

    X = np.random.uniform(-3, 3, (n_samples, 1))
    y = np.sin(X) * X + np.cos(X*2) * 0.5 + np.random.normal(0, 0.2, (n_samples, 1))

    # Split
    split = 400
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # Create deep network
    print("Creating deep network with:")
    print("  - 5 hidden layers")
    print("  - Batch normalization")
    print("  - Dropout (0.2)")
    print("  - Adam optimizer")
    print("  - Learning rate schedule\n")

    model = DeepNeuralNetwork(
        layer_sizes=[1, 64, 64, 64, 64, 64, 1],
        use_batch_norm=True,
        dropout_rate=0.2,
        use_residual=False,
        learning_rate=0.001,
        random_seed=42
    )

    # Learning rate schedule
    def cosine_schedule(epoch, max_epochs=200):
        return 0.001 * 0.5 * (1 + np.cos(np.pi * epoch / max_epochs))

    # Train
    model.train(
        X_train, y_train,
        X_val, y_val,
        epochs=200,
        batch_size=32,
        lr_schedule=cosine_schedule
    )

    # Visualize
    X_test = np.linspace(-3, 3, 200).reshape(-1, 1)
    y_pred = model.predict(X_test)

    plt.figure(figsize=(14, 10))

    # Predictions
    plt.subplot(2, 2, 1)
    plt.scatter(X_train, y_train, alpha=0.3, s=10, label='Train')
    plt.scatter(X_val, y_val, alpha=0.3, s=10, label='Val')
    plt.plot(X_test, y_pred, 'r-', linewidth=2, label='Prediction')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title('Deep Network Predictions')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Loss curves
    plt.subplot(2, 2, 2)
    plt.plot(model.train_losses, label='Train Loss', alpha=0.8)
    plt.plot(model.val_losses, label='Val Loss', alpha=0.8)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Progress')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')

    # Learning rate
    plt.subplot(2, 2, 3)
    plt.plot(model.learning_rates)
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.title('Learning Rate Schedule')
    plt.grid(True, alpha=0.3)

    # Final comparison
    plt.subplot(2, 2, 4)
    errors = np.abs(model.predict(X_val) - y_val)
    plt.hist(errors, bins=30, alpha=0.7, edgecolor='black')
    plt.xlabel('Absolute Error')
    plt.ylabel('Frequency')
    plt.title(f'Prediction Errors (Mean: {np.mean(errors):.4f})')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    print("\nDemo complete!")
