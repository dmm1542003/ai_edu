# Manual Backpropagation Neural Network

This is a **complete implementation** of a feedforward neural network with **manual gradient computation** - no autodiff library needed!

## Features

✅ **Full backpropagation** - All gradients computed analytically
✅ **Multiple activation functions** - ReLU, Sigmoid, Tanh, Softmax
✅ **Multiple loss functions** - MSE, Cross-Entropy
✅ **Mini-batch training** - Stochastic Gradient Descent
✅ **Flexible architecture** - Add layers dynamically
✅ **Educational** - See exactly how backprop works

## Mathematical Foundation

### Forward Pass
```
Layer i:
  z = xW^T + b           # Linear transformation
  a = activation(z)      # Non-linearity
```

### Backward Pass (Chain Rule)
```
Given: dL/da (gradient from next layer)

Compute:
  dL/dz = dL/da ⊙ da/dz              # Element-wise multiplication
  dL/dW = dL/dz^T × x                # Weight gradient
  dL/db = sum(dL/dz)                 # Bias gradient
  dL/dx = dL/dz × W                  # Input gradient (pass to prev layer)
```

### Activation Derivatives

**ReLU:**
```
f(x) = max(0, x)
f'(x) = 1 if x > 0, else 0
```

**Sigmoid:**
```
f(x) = 1 / (1 + e^(-x))
f'(x) = f(x) × (1 - f(x))
```

**Tanh:**
```
f(x) = tanh(x)
f'(x) = 1 - tanh²(x)
```

**Softmax:**
```
f(x)_i = e^(x_i) / Σ e^(x_j)
Gradient computed with cross-entropy: dL/dz = y_pred - y_true
```

## Build Instructions

### Requirements
- C++17 compiler (g++ or clang++)
- Eigen3 library
- CMake 3.14+

### Install Eigen3
```bash
# Ubuntu/Debian
sudo apt install libeigen3-dev

# Arch Linux
sudo pacman -S eigen

# macOS
brew install eigen
```

### Build
```bash
mkdir build && cd build
cmake ..
make
```

### Alternative (no CMake)
```bash
g++ -std=c++17 -I/usr/include/eigen3 -O3 main.cpp -o manual_backprop
```

## Usage

### Run All Examples
```bash
./manual_backprop
```

### Run Specific Example
```bash
./manual_backprop xor          # XOR problem
./manual_backprop spiral       # Multi-class spiral
./manual_backprop regression   # Quadratic regression
./manual_backprop gradient     # Gradient checking
```

## Examples Included

### 1. XOR Problem
Classic non-linear classification problem.

**Network:** 2 → 4 → 1
**Activation:** Tanh
**Loss:** MSE

```
Input: [0, 0] -> Output: 0
Input: [0, 1] -> Output: 1
Input: [1, 0] -> Output: 1
Input: [1, 1] -> Output: 0
```

### 2. Multi-Class Spiral
Complex 3-class classification with intertwined spirals.

**Network:** 2 → 64 → 32 → 3
**Activation:** ReLU + Softmax
**Loss:** Cross-Entropy
**Accuracy:** ~95%

### 3. Regression (y = x²)
Non-linear function approximation.

**Network:** 1 → 32 → 32 → 1
**Activation:** ReLU + Linear
**Loss:** MSE

### 4. Gradient Checking
Verify backpropagation implementation by comparing analytical vs numerical gradients.

## Code Structure

```
neural_network.h
├── ActivationFunctions   # Forward and backward for ReLU, Sigmoid, Tanh
├── LossFunctions         # MSE and Cross-Entropy with gradients
├── Layer                 # Single neural network layer
│   ├── forward()         # Forward pass with activation
│   └── backward()        # Compute gradients via chain rule
└── NeuralNetwork         # Complete network
    ├── forward()         # Forward through all layers
    ├── backward()        # Backpropagate gradients
    ├── train()           # Training loop with mini-batches
    └── predict()         # Inference

main.cpp
├── DatasetGenerator      # XOR, Spiral, Regression datasets
└── Examples              # Demonstrations
```

## How Backpropagation Works

### Step-by-Step Example

**Network:** x → Layer1 → Layer2 → y → Loss

**Forward Pass:**
```cpp
// Layer 1
z1 = x * W1 + b1
a1 = relu(z1)

// Layer 2
z2 = a1 * W2 + b2
y_pred = z2

// Loss
L = (y_pred - y_true)²
```

**Backward Pass:**
```cpp
// Loss gradient
dL_dy_pred = 2 * (y_pred - y_true)

// Layer 2 gradients
dL_dz2 = dL_dy_pred  (linear activation)
dL_dW2 = dL_dz2^T * a1
dL_db2 = sum(dL_dz2)
dL_da1 = dL_dz2 * W2

// Layer 1 gradients
dL_dz1 = dL_da1 ⊙ relu'(z1)  (element-wise multiply)
dL_dW1 = dL_dz1^T * x
dL_db1 = sum(dL_dz1)

// Update weights
W1 -= learning_rate * dL_dW1
W2 -= learning_rate * dL_dW2
```

## Training Algorithm

```cpp
for epoch in epochs:
    shuffle(data)

    for each mini-batch:
        // Forward pass
        y_pred = model.forward(x_batch)
        loss = compute_loss(y_pred, y_batch)

        // Backward pass
        model.zero_grad()
        model.backward(y_pred, y_batch)

        // Update weights
        model.update_weights(learning_rate)
```

## Performance Tips

### Initialization
- **ReLU:** He initialization - `std = sqrt(2 / fan_in)`
- **Sigmoid/Tanh:** Xavier initialization - `std = sqrt(1 / fan_in)`

### Learning Rate
- Start with 0.01
- Decrease if loss oscillates
- Increase if learning is too slow

### Batch Size
- Larger batches = more stable gradients
- Smaller batches = more updates, faster convergence
- Typical: 32-128

### Architecture
- More layers = more capacity, but harder to train
- Wider layers = more parameters
- ReLU works well for hidden layers
- Softmax for multi-class output

## Limitations

⚠️ **Manual gradient computation** means:
- You must implement derivatives for each operation
- No automatic differentiation
- More error-prone (but educational!)

For production code, use autodiff libraries like PyTorch C++.

## Comparison with Autodiff

| Feature | Manual Backprop | Autodiff (LibTorch) |
|---------|----------------|---------------------|
| Gradient computation | Manual | Automatic |
| Code complexity | High | Low |
| Flexibility | Limited | High |
| Educational value | Excellent | Moderate |
| Production ready | No | Yes |
| Performance | Good | Excellent |

## Next Steps

1. ✅ Understand how backpropagation works
2. ✅ Implement manual gradients
3. ➡️ Try the LibTorch autodiff example
4. ➡️ Build larger networks
5. ➡️ Train on real datasets

## References

- [Backpropagation Explained](http://neuralnetworksanddeeplearning.com/chap2.html)
- [CS231n: Backprop Notes](http://cs231n.github.io/optimization-2/)
- [Mathematics for Generative AI](../../docs/math_for_generative_ai.md)

## License

Educational use - freely modify and share!
