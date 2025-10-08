# Neural Networks Fundamentals

A comprehensive guide to neural network basics - the foundation for understanding transformers and LLMs.

## Table of Contents
1. [Introduction](#introduction)
2. [Perceptron - The Building Block](#perceptron)
3. [Multi-Layer Neural Networks](#multi-layer-networks)
4. [Activation Functions](#activation-functions)
5. [Forward Propagation](#forward-propagation)
6. [Loss Functions](#loss-functions)
7. [Backpropagation](#backpropagation)
8. [Optimization Algorithms](#optimization-algorithms)
9. [Regularization](#regularization)
10. [Training Best Practices](#training-best-practices)

---

## Introduction

**Neural networks** are computational models inspired by biological neurons. They learn to map inputs to outputs through training on examples.

### Why Neural Networks?

Traditional programming:
```
Rule-based: Write explicit rules
if temperature > 30:
    weather = "hot"
```

Neural networks:
```
Learn from data: Show examples
Examples: [(32, "hot"), (15, "cold"), (25, "warm")]
Network learns: temperature → weather mapping
```

### Key Concepts

- **Neurons**: Basic computational units
- **Layers**: Collections of neurons
- **Weights**: Learnable parameters
- **Biases**: Learnable offsets
- **Activation**: Non-linear transformation
- **Loss**: Measure of error
- **Backpropagation**: Algorithm to update weights

---

## Perceptron - The Building Block

### Single Perceptron

A perceptron is the simplest neural unit:

```
Input: x₁, x₂, ..., xₙ
Weights: w₁, w₂, ..., wₙ
Bias: b

Output: y = activation(w₁x₁ + w₂x₂ + ... + wₙxₙ + b)
```

**Geometric interpretation:**
- Linear combination creates a decision boundary
- Activation function makes it non-linear

### Example: AND Gate

```python
import numpy as np

# AND gate training data
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 0, 0, 1])

# Initialize weights and bias
w = np.random.randn(2) * 0.01
b = 0.0

# Learning rate
lr = 0.1

# Training loop
for epoch in range(100):
    for i in range(len(X)):
        # Forward pass
        z = np.dot(X[i], w) + b
        y_pred = 1 if z > 0 else 0  # Step activation

        # Error
        error = y[i] - y_pred

        # Update weights and bias
        w += lr * error * X[i]
        b += lr * error

# Test
for xi, yi in zip(X, y):
    z = np.dot(xi, w) + b
    pred = 1 if z > 0 else 0
    print(f"Input: {xi}, Target: {yi}, Predicted: {pred}")
```

### Limitations

**XOR Problem:** Single perceptron cannot solve XOR
```
XOR truth table:
0 XOR 0 = 0
0 XOR 1 = 1
1 XOR 0 = 1
1 XOR 1 = 0
```

This is not linearly separable! Solution: Multi-layer networks.

---

## Multi-Layer Neural Networks

### Architecture

```
Input Layer → Hidden Layer(s) → Output Layer

Example (XOR):
Input (2) → Hidden (2) → Output (1)

x₁ ─┐
    ├─→ h₁ ─┐
x₂ ─┘       ├─→ y
            │
    h₂ ─────┘
```

### Mathematical Formulation

**Layer 1 (Input → Hidden):**
```
h = activation(W₁ · x + b₁)
```

**Layer 2 (Hidden → Output):**
```
y = activation(W₂ · h + b₂)
```

Where:
- `W₁`: [hidden_size, input_size]
- `b₁`: [hidden_size]
- `W₂`: [output_size, hidden_size]
- `b₂`: [output_size]

### Universal Approximation Theorem

A neural network with:
- At least one hidden layer
- Sufficient neurons
- Non-linear activation

Can approximate **any continuous function** to arbitrary precision!

---

## Activation Functions

Activation functions introduce non-linearity. Without them, multiple layers collapse to a single layer.

### 1. Step Function (Heaviside)

```python
def step(x):
    return 1 if x >= 0 else 0
```

**Pros:** Simple, binary output
**Cons:** Not differentiable, not useful for backprop

### 2. Sigmoid

```python
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)
```

**Properties:**
- Output: (0, 1)
- S-shaped curve
- Smooth and differentiable

**Pros:** Good for probabilities
**Cons:** Vanishing gradients, computationally expensive

**Graph:**
```
1.0 |        ___________
    |      /
0.5 |     /
    |    /
0.0 |___/
    -5  0  5
```

### 3. Tanh (Hyperbolic Tangent)

```python
def tanh(x):
    return np.tanh(x)

def tanh_derivative(x):
    return 1 - np.tanh(x)**2
```

**Properties:**
- Output: (-1, 1)
- Zero-centered (better than sigmoid)

**Pros:** Stronger gradients than sigmoid
**Cons:** Still suffers from vanishing gradients

### 4. ReLU (Rectified Linear Unit)

```python
def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (x > 0).astype(float)
```

**Properties:**
- Output: [0, ∞)
- f(x) = max(0, x)

**Pros:**
- Simple and fast
- No vanishing gradient for positive inputs
- Sparse activation

**Cons:**
- "Dying ReLU" problem (neurons stuck at 0)

**Most popular for deep learning!**

### 5. Leaky ReLU

```python
def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)

def leaky_relu_derivative(x, alpha=0.01):
    return np.where(x > 0, 1, alpha)
```

**Properties:**
- Output: (-∞, ∞)
- Small negative slope for x < 0

**Pros:** Fixes dying ReLU problem
**Cons:** Additional hyperparameter (alpha)

### 6. GELU (Gaussian Error Linear Unit)

```python
def gelu(x):
    # Approximation
    return 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))
```

**Used in transformers (BERT, GPT)!**

### 7. Softmax (Multi-class)

```python
def softmax(x):
    exp_x = np.exp(x - np.max(x))  # Numerical stability
    return exp_x / exp_x.sum(axis=-1, keepdims=True)
```

**Properties:**
- Outputs sum to 1
- Used for probability distributions
- Typically used in output layer

### Comparison Table

| Activation | Range | Pros | Cons | Use Case |
|------------|-------|------|------|----------|
| Sigmoid | (0, 1) | Smooth | Vanishing gradient | Binary output |
| Tanh | (-1, 1) | Zero-centered | Vanishing gradient | Hidden layers (old) |
| ReLU | [0, ∞) | Fast, no vanishing | Dying ReLU | Hidden layers (common) |
| Leaky ReLU | (-∞, ∞) | Fixes dying ReLU | Extra param | Hidden layers |
| GELU | (-∞, ∞) | Smooth ReLU | Slower | Transformers |
| Softmax | (0, 1) | Probabilities | - | Multi-class output |

---

## Forward Propagation

Process of computing output from input by passing through layers.

### Step-by-Step Example

**Network:** 2 → 3 → 1 (input → hidden → output)

**Given:**
```python
# Input
x = np.array([0.5, 0.8])

# Weights and biases (random initialization)
W1 = np.random.randn(3, 2) * 0.01  # [3, 2]
b1 = np.zeros(3)                    # [3]
W2 = np.random.randn(1, 3) * 0.01  # [1, 3]
b2 = np.zeros(1)                    # [1]
```

**Forward pass:**
```python
# Layer 1: Input → Hidden
z1 = np.dot(W1, x) + b1      # [3] = [3,2] @ [2] + [3]
a1 = relu(z1)                 # [3]

# Layer 2: Hidden → Output
z2 = np.dot(W2, a1) + b2     # [1] = [1,3] @ [3] + [1]
a2 = sigmoid(z2)              # [1]

# Final output
y_pred = a2
```

### Vectorized (Batch) Forward Pass

Process multiple examples simultaneously:

```python
# Batch of inputs
X = np.array([[0.5, 0.8],
              [0.2, 0.6],
              [0.9, 0.1]])  # [batch_size, input_size]

# Layer 1
Z1 = X @ W1.T + b1           # [batch_size, hidden_size]
A1 = relu(Z1)

# Layer 2
Z2 = A1 @ W2.T + b2          # [batch_size, output_size]
A2 = sigmoid(Z2)
```

---

## Loss Functions

Measure how wrong the predictions are. Goal: minimize loss.

### 1. Mean Squared Error (MSE) - Regression

```python
def mse_loss(y_true, y_pred):
    return np.mean((y_true - y_pred)**2)

def mse_derivative(y_true, y_pred):
    return 2 * (y_pred - y_true) / len(y_true)
```

**Use case:** Continuous output (house prices, temperature)

### 2. Binary Cross-Entropy - Binary Classification

```python
def binary_cross_entropy(y_true, y_pred):
    epsilon = 1e-10  # Avoid log(0)
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.mean(y_true * np.log(y_pred) +
                    (1 - y_true) * np.log(1 - y_pred))

def binary_cross_entropy_derivative(y_true, y_pred):
    epsilon = 1e-10
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -(y_true / y_pred) + (1 - y_true) / (1 - y_pred)
```

**Use case:** Binary output (spam/not spam, cat/dog)

### 3. Categorical Cross-Entropy - Multi-class

```python
def categorical_cross_entropy(y_true, y_pred):
    epsilon = 1e-10
    y_pred = np.clip(y_pred, epsilon, 1)
    return -np.sum(y_true * np.log(y_pred)) / len(y_true)
```

**Use case:** Multiple classes (digit recognition 0-9)

**With softmax output:**
```python
# y_true: one-hot encoded [0, 0, 1, 0] (class 2)
# y_pred: softmax output [0.1, 0.2, 0.6, 0.1]

loss = -log(y_pred[2]) = -log(0.6) = 0.51
```

### 4. Hinge Loss - SVM

```python
def hinge_loss(y_true, y_pred):
    return np.mean(np.maximum(0, 1 - y_true * y_pred))
```

**Use case:** Support Vector Machines, margin-based classification

---

## Backpropagation

Algorithm to compute gradients for updating weights. **The key to training neural networks!**

### The Chain Rule

Core idea: Compute gradients layer by layer using chain rule.

```
∂Loss/∂W = ∂Loss/∂output × ∂output/∂z × ∂z/∂W
```

### Step-by-Step Example

**Network:** Input(2) → Hidden(3) → Output(1)

**Forward pass (already computed):**
```python
z1 = W1 @ x + b1
a1 = relu(z1)
z2 = W2 @ a1 + b2
a2 = sigmoid(z2)
loss = mse(y_true, a2)
```

**Backward pass:**

```python
# Output layer gradients
dL_da2 = 2 * (a2 - y_true)              # MSE derivative
da2_dz2 = a2 * (1 - a2)                  # Sigmoid derivative
dL_dz2 = dL_da2 * da2_dz2                # Chain rule

# Gradients for W2 and b2
dL_dW2 = dL_dz2 @ a1.T                   # [1,3] = [1,1] @ [1,3]
dL_db2 = dL_dz2                          # [1]

# Hidden layer gradients (backprop through W2)
dL_da1 = W2.T @ dL_dz2                   # [3] = [3,1] @ [1]
da1_dz1 = (z1 > 0).astype(float)         # ReLU derivative
dL_dz1 = dL_da1 * da1_dz1                # Element-wise

# Gradients for W1 and b1
dL_dW1 = dL_dz1 @ x.T                    # [3,2] = [3,1] @ [1,2]
dL_db1 = dL_dz1                          # [3]
```

**Update weights:**
```python
learning_rate = 0.01

W2 -= learning_rate * dL_dW2
b2 -= learning_rate * dL_db2
W1 -= learning_rate * dL_dW1
b1 -= learning_rate * dL_db1
```

### Complete Backpropagation Algorithm

```python
def backprop(x, y_true, W1, b1, W2, b2):
    """
    Complete backpropagation for 2-layer network.
    """
    # Forward pass
    z1 = W1 @ x + b1
    a1 = relu(z1)
    z2 = W2 @ a1 + b2
    a2 = sigmoid(z2)

    # Loss
    loss = mse(y_true, a2)

    # Backward pass
    # Output layer
    dL_da2 = 2 * (a2 - y_true)
    da2_dz2 = a2 * (1 - a2)
    dL_dz2 = dL_da2 * da2_dz2

    dL_dW2 = np.outer(dL_dz2, a1)
    dL_db2 = dL_dz2

    # Hidden layer
    dL_da1 = W2.T @ dL_dz2
    da1_dz1 = (z1 > 0).astype(float)
    dL_dz1 = dL_da1 * da1_dz1

    dL_dW1 = np.outer(dL_dz1, x)
    dL_db1 = dL_dz1

    gradients = {
        'dW1': dL_dW1, 'db1': dL_db1,
        'dW2': dL_dW2, 'db2': dL_db2
    }

    return loss, gradients
```

### Vanishing and Exploding Gradients

**Vanishing:** Gradients become very small in early layers
```
∂L/∂W1 = ∂L/∂a2 × ∂a2/∂z2 × ∂z2/∂a1 × ∂a1/∂z1 × ∂z1/∂W1
          ↓        ↓        ↓        ↓        ↓
         0.1      0.2      0.1      0.15     value

Product becomes tiny! → Slow learning in early layers
```

**Exploding:** Gradients become very large
```
Solution: Gradient clipping
gradient = clip(gradient, -max_norm, max_norm)
```

**Solutions:**
1. Better activation functions (ReLU instead of sigmoid)
2. Better initialization (Xavier, He)
3. Batch normalization
4. Residual connections (skip connections)
5. Gradient clipping

---

## Optimization Algorithms

Methods to update weights using gradients.

### 1. Gradient Descent

```python
# Batch gradient descent
W = W - learning_rate * gradient
```

**Pros:** Guaranteed convergence for convex problems
**Cons:** Slow for large datasets (uses all data per update)

### 2. Stochastic Gradient Descent (SGD)

```python
# Update after each example
for x, y in dataset:
    gradient = compute_gradient(x, y, W)
    W = W - learning_rate * gradient
```

**Pros:** Fast updates, can escape local minima
**Cons:** Noisy updates, oscillations

### 3. Mini-Batch SGD

```python
# Update after small batch
for batch_x, batch_y in batches:
    gradient = compute_gradient(batch_x, batch_y, W)
    W = W - learning_rate * gradient
```

**Most common! Balance between batch GD and SGD.**

### 4. Momentum

```python
# Keep moving in previous direction
v = 0.9 * v + learning_rate * gradient
W = W - v
```

**Benefits:**
- Accelerates in relevant directions
- Dampens oscillations
- Helps escape local minima

### 5. RMSprop

```python
# Adaptive learning rate per parameter
square_grad = 0.9 * square_grad + 0.1 * gradient**2
W = W - learning_rate * gradient / (sqrt(square_grad) + epsilon)
```

**Benefits:**
- Different learning rates for different parameters
- Good for non-stationary objectives

### 6. Adam (Adaptive Moment Estimation)

```python
# Combines momentum and RMSprop
m = beta1 * m + (1 - beta1) * gradient       # First moment
v = beta2 * v + (1 - beta2) * gradient**2    # Second moment

# Bias correction
m_hat = m / (1 - beta1**t)
v_hat = v / (1 - beta2**t)

# Update
W = W - learning_rate * m_hat / (sqrt(v_hat) + epsilon)
```

**Most popular optimizer!**

**Default hyperparameters:**
- learning_rate = 0.001
- beta1 = 0.9
- beta2 = 0.999
- epsilon = 1e-8

### Comparison

| Optimizer | Speed | Memory | Convergence | Use Case |
|-----------|-------|--------|-------------|----------|
| SGD | Fast | Low | Slow | When well-tuned |
| Momentum | Fast | Low | Faster | Accelerate SGD |
| RMSprop | Medium | Medium | Good | RNNs |
| Adam | Medium | Medium | Best | Default choice |

---

## Regularization

Techniques to prevent overfitting.

### 1. L2 Regularization (Weight Decay)

```python
# Add penalty for large weights
loss = data_loss + lambda * sum(W**2)

# In gradient
gradient = gradient + 2 * lambda * W
```

**Effect:** Keeps weights small, smoother functions

### 2. L1 Regularization

```python
# Encourages sparsity
loss = data_loss + lambda * sum(|W|)
```

**Effect:** Many weights become exactly zero

### 3. Dropout

```python
# During training: randomly set neurons to 0
mask = (np.random.rand(size) > dropout_rate).astype(float)
output = output * mask / (1 - dropout_rate)

# During inference: use all neurons
output = output  # No dropout
```

**Typical rate:** 0.5 for hidden layers

**Benefits:**
- Prevents co-adaptation
- Ensemble effect
- Very effective!

### 4. Early Stopping

```python
best_val_loss = float('inf')
patience = 10
counter = 0

for epoch in range(max_epochs):
    train(...)
    val_loss = validate(...)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        save_model()
        counter = 0
    else:
        counter += 1
        if counter >= patience:
            break  # Stop training
```

### 5. Data Augmentation

```python
# For images
augmented_image = random_flip(image)
augmented_image = random_rotate(image)
augmented_image = random_crop(image)

# For text
augmented_text = synonym_replacement(text)
```

---

## Training Best Practices

### 1. Weight Initialization

**Bad: All zeros**
```python
W = np.zeros((n_out, n_in))  # ❌ All neurons learn same thing
```

**Good: Xavier/Glorot (for tanh/sigmoid)**
```python
W = np.random.randn(n_out, n_in) * np.sqrt(1.0 / n_in)
```

**Better: He initialization (for ReLU)**
```python
W = np.random.randn(n_out, n_in) * np.sqrt(2.0 / n_in)
```

### 2. Learning Rate Selection

Start with: `lr = 0.001` (Adam) or `lr = 0.01` (SGD)

**Too large:** Loss oscillates or explodes
**Too small:** Training is very slow

**Learning rate schedule:**
```python
# Step decay
lr = initial_lr * 0.1 ** (epoch // 30)

# Exponential decay
lr = initial_lr * 0.95 ** epoch

# Cosine annealing
lr = min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(pi * t / T))
```

### 3. Batch Size

**Small (32-64):**
- More updates per epoch
- More noise (can help generalization)
- Less memory

**Large (256-512):**
- Fewer updates per epoch
- More stable gradients
- More memory
- Better parallelization

**Rule of thumb:** Start with 32 or 64

### 4. Monitoring Training

**Track:**
- Training loss (should decrease)
- Validation loss (should decrease)
- Training accuracy
- Validation accuracy

**Healthy training:**
```
Train loss: ↓ steadily
Val loss:   ↓ steadily
Gap small:  train ≈ val
```

**Overfitting:**
```
Train loss: ↓ (very low)
Val loss:   ↑ (increasing)
Gap large:  train << val
```

**Underfitting:**
```
Train loss: ↓ (high)
Val loss:   ↓ (high)
Both high even after many epochs
```

### 5. Debugging Checklist

- [ ] Start with small model on small data
- [ ] Verify loss decreases on single batch
- [ ] Check gradient magnitudes (not too large/small)
- [ ] Visualize predictions on training data
- [ ] Test data pipeline (correct labels?)
- [ ] Check for NaN or Inf in loss/gradients

---

## From Neural Networks to Transformers

**Neural Network foundations enable transformers:**

1. **Multi-layer architecture** → Transformer blocks
2. **Non-linear activations** → GELU in feed-forward
3. **Matrix operations** → Efficient attention computation
4. **Backpropagation** → Train transformer weights
5. **Adam optimizer** → Standard for transformers
6. **Layer normalization** → Stabilize deep transformers
7. **Residual connections** → Enable very deep models

**What transformers add:**
- Self-attention mechanism (key innovation!)
- Positional encoding
- Multi-head attention
- Scaled dot-product attention

---

## Key Takeaways

1. **Neurons** are simple computational units
2. **Multiple layers** enable complex patterns
3. **Activation functions** provide non-linearity
4. **Backpropagation** computes gradients efficiently
5. **Optimizers** update weights intelligently
6. **Regularization** prevents overfitting
7. **Proper initialization** is crucial
8. **Monitoring** guides training decisions

---

## Next Steps

1. Implement a simple neural network from scratch
2. Train on MNIST or simple regression
3. Experiment with different architectures
4. Try various optimizers and learning rates
5. Add regularization techniques
6. Move on to transformers!

See `python/0_neural_network_basics/` for implementations.

---

## References

- [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/) - Michael Nielsen
- [Deep Learning Book](https://www.deeplearningbook.org/) - Goodfellow, Bengio, Courville
- [CS231n: Convolutional Neural Networks](http://cs231n.stanford.edu/)
- [Backpropagation Calculus](https://www.youtube.com/watch?v=tIeHLnjs5U8) - 3Blue1Brown
