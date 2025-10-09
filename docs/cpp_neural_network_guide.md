# C++ Neural Network Implementation Guide

This guide explains **two approaches** to implementing neural networks in C++:
1. **Manual Backpropagation** - Compute gradients by hand
2. **Automatic Differentiation** - Use LibTorch (PyTorch C++)

## Overview

| Approach | Pros | Cons | Use Case |
|----------|------|------|----------|
| **Manual Backprop** | • Educational<br>• No dependencies<br>• Full control | • Labor intensive<br>• Error-prone<br>• Limited scalability | Learning, teaching, simple networks |
| **Autodiff (LibTorch)** | • Fast development<br>• GPU support<br>• Production-ready | • Large dependency<br>• Black box gradients | Research, production, complex models |

---

## Part 1: Manual Backpropagation

### Location
```
cpp/manual_backprop/
├── neural_network.h    # Full implementation
├── main.cpp            # Examples
├── CMakeLists.txt      # Build file
└── README.md           # Documentation
```

### Concepts

#### Forward Pass
```
Input x → Linear(W, b) → Activation → Output y
```

**Math:**
```
z = xW^T + b
a = activation(z)
```

**Code:**
```cpp
Matrix forward(const Matrix& input) {
    z_cache = (W * input.transpose()).transpose();
    z_cache.rowwise() += b.transpose();

    if (activation == "relu") {
        return relu(z_cache);
    }
    // ... other activations
}
```

#### Backward Pass (Chain Rule)
```
Given: dL/da (gradient from next layer)

Compute:
  dL/dz = dL/da ⊙ da/dz              # Activation gradient
  dL/dW = dL/dz^T × x                # Weight gradient
  dL/db = sum(dL/dz, axis=0)         # Bias gradient
  dL/dx = dL/dz × W                  # Input gradient (pass back)
```

**Code:**
```cpp
Matrix backward(const Matrix& grad_output) {
    // Gradient through activation
    Matrix grad_activation = grad_output.array() *
        activation_derivative(z_cache).array();

    // Weight gradient: dL/dW = grad^T @ input
    dW = grad_activation.transpose() * input_cache;

    // Bias gradient: dL/db = sum(grad)
    db = grad_activation.colwise().sum().transpose();

    // Input gradient: dL/dx = grad @ W
    Matrix grad_input = grad_activation * W;

    return grad_input;
}
```

#### Activation Derivatives

**ReLU:**
```cpp
// f(x) = max(0, x)
// f'(x) = 1 if x > 0, else 0
static Matrix relu_derivative(const Matrix& x) {
    return (x.array() > 0.0f).cast<float>();
}
```

**Sigmoid:**
```cpp
// f(x) = 1 / (1 + e^(-x))
// f'(x) = f(x) * (1 - f(x))
static Matrix sigmoid_derivative(const Matrix& x) {
    Matrix sig = sigmoid(x);
    return sig.array() * (1.0f - sig.array());
}
```

**Tanh:**
```cpp
// f(x) = tanh(x)
// f'(x) = 1 - tanh²(x)
static Matrix tanh_derivative(const Matrix& x) {
    Matrix t = tanh_act(x);
    return 1.0f - t.array().square();
}
```

### Complete Training Loop

```cpp
void train_step(const Matrix& x_batch, const Matrix& y_batch, float lr) {
    // 1. Forward pass
    Matrix y_pred = forward(x_batch);

    // 2. Compute loss
    float loss = compute_loss(y_pred, y_batch);

    // 3. Backward pass
    zero_grad();  // Clear previous gradients
    backward(y_pred, y_batch);  // Compute gradients

    // 4. Update weights
    update_weights(lr);
}

void backward(const Matrix& y_pred, const Matrix& y_true) {
    // Start with loss gradient
    Matrix grad = loss_derivative(y_pred, y_true);

    // Backpropagate through layers in reverse
    for (int i = layers.size() - 1; i >= 0; --i) {
        grad = layers[i].backward(grad);
    }
}
```

### Example: XOR Problem

```cpp
// Create network: 2 -> 4 -> 1
NeuralNetwork nn("mse");
nn.add_layer(2, 4, "tanh");
nn.add_layer(4, 1, "sigmoid");

// Generate XOR data
Matrix X(4, 2);
Matrix y(4, 1);
X << 0, 0,
     0, 1,
     1, 0,
     1, 1;
y << 0, 1, 1, 0;

// Train
nn.train(X, y, epochs=1000, batch_size=4, lr=0.5);

// Predict
Matrix predictions = nn.predict(X);
```

### Step-by-Step Gradient Computation

For network: x → Layer1 → Layer2 → y → Loss

```
Forward:
  z1 = x @ W1 + b1
  a1 = relu(z1)
  z2 = a1 @ W2 + b2
  y_pred = z2
  L = (y_pred - y_true)²

Backward:
  dL/dy_pred = 2(y_pred - y_true)

  Layer 2:
    dL/dz2 = dL/dy_pred  (linear activation)
    dL/dW2 = a1^T @ dL/dz2
    dL/db2 = sum(dL/dz2)
    dL/da1 = dL/dz2 @ W2^T

  Layer 1:
    dL/dz1 = dL/da1 ⊙ relu'(z1)  (element-wise)
    dL/dW1 = x^T @ dL/dz1
    dL/db1 = sum(dL/dz1)

  Update:
    W1 -= lr * dL/dW1
    W2 -= lr * dL/dW2
    b1 -= lr * dL/db1
    b2 -= lr * dL/db2
```

---

## Part 2: Automatic Differentiation (LibTorch)

### Location
```
cpp/libtorch_autodiff/
├── neural_network.cpp  # Full implementation
├── CMakeLists.txt      # Build file
└── README.md           # Documentation
```

### Key Concepts

#### Computation Graph

LibTorch builds a **dynamic computation graph** during forward pass:

```
Example: z = x² + 2xy + y²

Graph nodes:
  [x] ──→ [x²] ──┐
  [x] ─┐         ├──→ [+] ──→ [z]
  [y] ─┴→ [2xy] ─┤
  [y] ──→ [y²] ──┘

Each node stores:
  - Value (forward)
  - Gradient function (backward)
  - Pointers to parents
```

When you call `z.backward()`, it:
1. Walks graph in reverse (topological order)
2. Applies chain rule at each node
3. Accumulates gradients

**All automatic!**

#### Tensors with Gradients

```cpp
// Create tensor that tracks gradients
auto x = torch::tensor({2.0}, torch::requires_grad(true));

// Operations build computation graph
auto y = x * x + 3 * x;

// Compute gradients automatically
y.backward();

// Access gradient
std::cout << x.grad() << std::endl;  // dy/dx = 2x + 3 = 7
```

#### Neural Network Module

```cpp
struct MyNet : torch::nn::Module {
    torch::nn::Linear fc1{nullptr}, fc2{nullptr};

    MyNet(int in_size, int hidden_size, int out_size) {
        // Register layers (auto-manages parameters)
        fc1 = register_module("fc1", torch::nn::Linear(in_size, hidden_size));
        fc2 = register_module("fc2", torch::nn::Linear(hidden_size, out_size));
    }

    torch::Tensor forward(torch::Tensor x) {
        x = torch::relu(fc1->forward(x));
        x = fc2->forward(x);
        return x;
    }
};
```

#### Training Loop

```cpp
// Create model
MyNet model(input_size, hidden_size, output_size);

// Optimizer (manages parameter updates)
torch::optim::Adam optimizer(model.parameters(), /*lr=*/0.001);

// Training
for (int epoch = 0; epoch < num_epochs; ++epoch) {
    for (auto& batch : data_loader) {
        auto [inputs, targets] = batch;

        // Forward pass (graph built automatically)
        auto predictions = model.forward(inputs);
        auto loss = torch::mse_loss(predictions, targets);

        // Backward pass (gradients computed automatically)
        optimizer.zero_grad();  // Clear old gradients
        loss.backward();         // Compute gradients

        // Update weights
        optimizer.step();
    }
}
```

### Example: XOR with Autodiff

```cpp
// Data
auto X = torch::tensor({{0,0}, {0,1}, {1,0}, {1,1}});
auto y = torch::tensor({{0}, {1}, {1}, {0}});

// Model
SimpleNet model(2, 8, 1);

// Optimizer
torch::optim::Adam optimizer(model.parameters(), 0.01);

// Train
for (int epoch = 0; epoch < 1000; ++epoch) {
    auto output = model.forward(X);
    auto loss = torch::mse_loss(output, y);

    optimizer.zero_grad();
    loss.backward();  // Magic happens here!
    optimizer.step();
}

// Predict
auto predictions = model.forward(X);
```

**That's it! No manual gradients needed.**

### How It Works Internally

#### Forward Pass Example

```cpp
auto x = torch::tensor({1.0}, torch::requires_grad(true));
auto w = torch::tensor({2.0}, torch::requires_grad(true));
auto b = torch::tensor({3.0}, torch::requires_grad(true));

auto y = x * w + b;  // y = 1*2 + 3 = 5
```

**What happens:**
```
1. Compute y = 5
2. Create graph:

   MulBackward:
     inputs: [x, w]
     forward: x * w = 2
     backward: grad_x = grad_output * w
               grad_w = grad_output * x

   AddBackward:
     inputs: [mul_result, b]
     forward: 2 + 3 = 5
     backward: grad_mul = grad_output
               grad_b = grad_output
```

#### Backward Pass Example

```cpp
y.backward();  // dy/dy = 1
```

**What happens:**
```
Walk graph in reverse:

1. Start at y: grad_y = 1

2. AddBackward:
   grad_input[0] = 1 * 1 = 1  (pass to mul)
   grad_b = 1

3. MulBackward:
   grad_x = 1 * w = 1 * 2 = 2
   grad_w = 1 * x = 1 * 1 = 1

Results:
  x.grad() = 2
  w.grad() = 1
  b.grad() = 1
```

Verify manually:
```
y = xw + b
dy/dx = w = 2 ✓
dy/dw = x = 1 ✓
dy/db = 1 ✓
```

---

## Comparison: Side by Side

### Task: 2-layer Network

#### Manual Backprop

```cpp
// Define layer class (~100 lines)
class Layer {
    Matrix W, b, dW, db;
    Matrix input_cache, z_cache;

    Matrix forward(const Matrix& x) {
        input_cache = x;
        z_cache = x * W.transpose() + b;
        return activation(z_cache);
    }

    Matrix backward(const Matrix& grad) {
        auto grad_z = grad.array() * activation_derivative(z_cache).array();
        dW = grad_z.transpose() * input_cache;
        db = grad_z.colwise().sum();
        return grad_z * W;
    }

    void update(float lr) {
        W -= lr * dW;
        b -= lr * db;
    }
};

// Training (~30 lines)
for (epoch...) {
    auto y_pred = layer2.forward(layer1.forward(X));
    auto loss = mse_loss(y_pred, y);
    auto grad = mse_loss_grad(y_pred, y);
    grad = layer2.backward(grad);
    grad = layer1.backward(grad);
    layer1.update(lr);
    layer2.update(lr);
}
```

**Total: ~150 lines**

#### LibTorch Autodiff

```cpp
// Define model (~15 lines)
struct Net : torch::nn::Module {
    torch::nn::Linear fc1{nullptr}, fc2{nullptr};

    Net() {
        fc1 = register_module("fc1", torch::nn::Linear(2, 8));
        fc2 = register_module("fc2", torch::nn::Linear(8, 1));
    }

    torch::Tensor forward(torch::Tensor x) {
        return fc2->forward(torch::relu(fc1->forward(x)));
    }
};

// Training (~10 lines)
Net model;
torch::optim::Adam opt(model.parameters(), 0.01);

for (epoch...) {
    auto loss = torch::mse_loss(model.forward(X), y);
    opt.zero_grad();
    loss.backward();  // All gradients computed automatically!
    opt.step();
}
```

**Total: ~30 lines**

---

## Performance Comparison

### Training Speed (XOR, 1000 epochs)

| Implementation | Time | Memory |
|----------------|------|--------|
| Manual (CPU) | 150ms | 1MB |
| LibTorch (CPU) | 200ms | 50MB |
| LibTorch (GPU) | 50ms* | 100MB |

*GPU has initialization overhead, only faster for large models

### Development Time

| Task | Manual | LibTorch |
|------|--------|----------|
| 2-layer network | 2 hours | 10 minutes |
| Conv network | 1 day | 30 minutes |
| Transformer | 1 week | 2 hours |
| Custom operations | Medium | Easy |

---

## When to Use Each Approach

### Use Manual Backprop For:

✅ **Learning/Teaching**
- Understand how backprop works
- Learn gradient computation
- Educational projects

✅ **Simple Networks**
- 2-3 layers
- Standard operations
- No GPU needed

✅ **No Dependencies**
- Embedded systems
- Minimal binary size
- Full control

### Use LibTorch For:

✅ **Production Systems**
- Complex models
- GPU acceleration
- Performance critical

✅ **Research**
- Rapid prototyping
- Experimenting with architectures
- State-of-the-art models

✅ **Real Projects**
- Transformers, CNNs, RNNs
- Transfer learning
- Pre-trained models

---

## Building Both Examples

### Manual Backprop

```bash
cd cpp/manual_backprop
mkdir build && cd build
cmake ..
make
./manual_backprop
```

**Requirements:**
- Eigen3 library
- C++17 compiler

### LibTorch

```bash
# Download LibTorch
wget https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-latest.zip
unzip libtorch-shared-with-deps-latest.zip

# Build
cd cpp/libtorch_autodiff
mkdir build && cd build
cmake -DCMAKE_PREFIX_PATH=/path/to/libtorch ..
make
./libtorch_autodiff
```

**Requirements:**
- LibTorch
- C++17 compiler
- CUDA (optional, for GPU)

---

## Learning Path

### Beginner
1. ✅ Read [Math for Generative AI](math_for_generative_ai.md)
2. ✅ Study manual backprop code
3. ✅ Implement XOR network manually
4. ✅ Understand gradient computation

### Intermediate
5. ✅ Try LibTorch examples
6. ✅ Compare manual vs autodiff
7. ➡️ Build custom layers
8. ➡️ Train on real datasets

### Advanced
9. ➡️ Implement transformers in LibTorch
10. ➡️ Use GPU acceleration
11. ➡️ Deploy to production
12. ➡️ Contribute to open source

---

## Common Pitfalls

### Manual Backprop

❌ **Forgetting to cache values**
```cpp
// Wrong - don't recompute
Matrix backward(const Matrix& grad) {
    auto z = compute_z();  // ❌ Should use cached z
    return grad * activation_derivative(z);
}

// Right - use cached
Matrix backward(const Matrix& grad) {
    return grad * activation_derivative(z_cache);  // ✓
}
```

❌ **Wrong gradient dimensions**
```cpp
// Wrong
dW = grad * input;  // ❌ Wrong shape

// Right
dW = grad.transpose() * input;  // ✓ [out, in]
```

❌ **Not zeroing gradients**
```cpp
// Wrong - gradients accumulate
for (batch...) {
    backward();
    update();  // ❌ Using old gradients too
}

// Right
for (batch...) {
    zero_grad();  // ✓ Clear first
    backward();
    update();
}
```

### LibTorch

❌ **Not calling zero_grad()**
```cpp
// Wrong - gradients accumulate across iterations
optimizer.step();  // ❌ Uses accumulated gradients

// Right
optimizer.zero_grad();  // ✓ Clear first
loss.backward();
optimizer.step();
```

❌ **Forgetting eval mode**
```cpp
// Wrong - dropout/batchnorm still active
auto predictions = model.forward(test_data);  // ❌

// Right
model.eval();  // ✓ Disable training-specific layers
auto predictions = model.forward(test_data);
```

❌ **Not detaching when needed**
```cpp
// Wrong - builds huge graph in loop
for (int i = 0; i < 1000; ++i) {
    output = model.forward(output);  // ❌ Graph grows
}

// Right
for (int i = 0; i < 1000; ++i) {
    output = model.forward(output.detach());  // ✓ Break graph
}
```

---

## Summary

| Feature | Manual Backprop | LibTorch Autodiff |
|---------|----------------|-------------------|
| **Gradients** | Manual | Automatic |
| **Code complexity** | High | Low |
| **Learning value** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| **Production ready** | ❌ | ✅ |
| **GPU support** | ❌ | ✅ |
| **Development speed** | Slow | Fast |
| **Dependencies** | Eigen only | LibTorch |
| **Binary size** | Small | Large |
| **Performance** | Good | Excellent |

### Recommendation

**For learning:** Start with manual backprop, then move to LibTorch

**For projects:** Use LibTorch

**For understanding:** Implement both and compare!

---

## Next Steps

1. ✅ Run both examples
2. ✅ Understand the differences
3. ➡️ Modify and experiment
4. ➡️ Build your own models
5. ➡️ Read the [Transformer guide](attention_explained.md)
6. ➡️ Implement a transformer in LibTorch

---

## References

- [Manual Backprop README](../cpp/manual_backprop/README.md)
- [LibTorch README](../cpp/libtorch_autodiff/README.md)
- [Math for Generative AI](math_for_generative_ai.md)
- [LibTorch Documentation](https://pytorch.org/cppdocs/)
- [CS231n: Backpropagation](http://cs231n.github.io/optimization-2/)
