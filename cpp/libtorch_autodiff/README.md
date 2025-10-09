# Neural Network with Automatic Differentiation (LibTorch)

This demonstrates **automatic differentiation** using **PyTorch C++ API (LibTorch)** - gradients computed automatically!

## Features

✅ **Automatic differentiation** - No manual gradient computation
✅ **GPU acceleration** - CUDA support built-in
✅ **Production-ready** - Same backend as PyTorch Python
✅ **Flexible** - Build any architecture easily
✅ **Optimizers** - Adam, SGD, RMSprop, etc.
✅ **Modern C++** - Clean, expressive code

## What is Automatic Differentiation?

Instead of manually computing derivatives, the library builds a **computation graph** during the forward pass and automatically computes gradients via the **chain rule**.

### Example

**Manual approach:**
```cpp
// Forward
z = x * x + 2 * x * y
// Backward - compute manually
dz_dx = 2 * x + 2 * y
dz_dy = 2 * x + 2 * y
```

**Autodiff approach:**
```cpp
// Forward - graph built automatically
auto z = x.pow(2) + 2 * x * y;
// Backward - gradients computed automatically!
z.backward();
// Access gradients
auto dz_dx = x.grad();
auto dz_dy = y.grad();
```

## Installation

### Step 1: Download LibTorch

Visit [PyTorch download page](https://pytorch.org/get-started/locally/)

For Linux (CPU):
```bash
wget https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.1.0%2Bcpu.zip
unzip libtorch-cxx11-abi-shared-with-deps-2.1.0+cpu.zip
```

For Linux (GPU - CUDA 11.8):
```bash
wget https://download.pytorch.org/libtorch/cu118/libtorch-cxx11-abi-shared-with-deps-2.1.0%2Bcu118.zip
unzip libtorch-cxx11-abi-shared-with-deps-2.1.0+cu118.zip
```

### Step 2: Build

```bash
mkdir build && cd build
cmake -DCMAKE_PREFIX_PATH=/path/to/libtorch ..
make
```

Example:
```bash
cmake -DCMAKE_PREFIX_PATH=~/libtorch ..
make
```

## Usage

### Run All Examples
```bash
./libtorch_autodiff
```

### Run Specific Example
```bash
./libtorch_autodiff xor          # XOR problem
./libtorch_autodiff spiral       # Multi-class spiral
./libtorch_autodiff regression   # Quadratic regression
./libtorch_autodiff gradients    # Show gradients
```

## Examples Included

### 1. XOR Problem
Same as manual backprop example, but with automatic gradients.

**Code comparison:**

**Manual:**
```cpp
// Forward
Matrix z1 = W1 * x + b1;
Matrix a1 = relu(z1);
Matrix y_pred = W2 * a1 + b2;

// Backward - implement chain rule manually
Matrix dL_dy = 2 * (y_pred - y_true);
Matrix dL_dz2 = dL_dy;
Matrix dL_dW2 = dL_dz2^T * a1;
// ... many more lines ...
```

**Autodiff:**
```cpp
// Forward
auto y_pred = model.forward(x);

// Backward - automatic!
auto loss = torch::mse_loss(y_pred, y_true);
loss.backward();

// Gradients ready in model.parameters()
```

### 2. Multi-Class Spiral (3 classes)
**Network:** 2 → 64 → 32 → 3

Features:
- Dropout regularization
- Cross-entropy loss
- Adam optimizer
- ~95% accuracy

### 3. Regression (y = x²)
Non-linear function fitting.

Features:
- Train/test split
- MSE loss
- Multi-layer network

### 4. Gradient Inspection
Shows how gradients are computed automatically:

```cpp
auto x = torch::tensor({2.0}, torch::requires_grad(true));
auto y = torch::tensor({3.0}, torch::requires_grad(true));

// Define computation
auto z = x.pow(2) + 2 * x * y + y.pow(2);

// Compute gradients
z.backward();

// Access gradients
std::cout << "dz/dx = " << x.grad() << std::endl;  // 10.0
std::cout << "dz/dy = " << y.grad() << std::endl;  // 10.0
```

## Code Structure

```cpp
// Define model
struct MyNet : torch::nn::Module {
    torch::nn::Linear fc1{nullptr}, fc2{nullptr};

    MyNet(int in, int hidden, int out) {
        fc1 = register_module("fc1", torch::nn::Linear(in, hidden));
        fc2 = register_module("fc2", torch::nn::Linear(hidden, out));
    }

    torch::Tensor forward(torch::Tensor x) {
        x = torch::relu(fc1->forward(x));
        x = fc2->forward(x);
        return x;
    }
};

// Create model
MyNet model(2, 8, 1);

// Optimizer
torch::optim::Adam optimizer(model.parameters(), 0.01);

// Training loop
for (int epoch = 0; epoch < epochs; ++epoch) {
    // Forward pass
    auto output = model.forward(input);
    auto loss = torch::mse_loss(output, target);

    // Backward pass (automatic!)
    optimizer.zero_grad();
    loss.backward();
    optimizer.step();
}
```

## How Automatic Differentiation Works

### Computation Graph

During forward pass, LibTorch builds a **directed acyclic graph (DAG)**:

```
Forward: z = x² + 2xy + y²

Graph:
    x ──→ x² ──┐
    │          ├──→ + ──→ z
    └─→ 2xy ─→─┤
    y ──→ y² ──┘

Each operation records:
- Input tensors
- Operation type
- How to compute gradient
```

### Backward Pass

When you call `z.backward()`:
1. Start at output node (z)
2. Walk graph in reverse
3. Apply chain rule at each node
4. Accumulate gradients

**Example:**
```
dz/dz = 1

dz/d(sum) = 1 * 1 = 1
dz/d(x²) = 1
dz/d(2xy) = 1
dz/d(y²) = 1

dz/dx = d(x²)/dx * 1 + d(2xy)/dx * 1 = 2x + 2y
dz/dy = d(2xy)/dy * 1 + d(y²)/dy * 1 = 2x + 2y
```

All computed automatically!

## Advantages Over Manual Backprop

| Feature | Manual | Autodiff |
|---------|--------|----------|
| **Gradient computation** | Manual derivatives | Automatic |
| **New operations** | Implement derivative | Just use it |
| **Complex models** | Very difficult | Easy |
| **Code length** | ~500 lines | ~50 lines |
| **Errors** | Common | Rare |
| **Development speed** | Slow | Fast |
| **GPU support** | Manual | Built-in |

## Advanced Features

### GPU Acceleration
```cpp
// Move to GPU
torch::Device device(torch::kCUDA);
model.to(device);
input = input.to(device);

// Training automatically uses GPU
auto output = model.forward(input);
```

### Custom Layers
```cpp
struct ResBlock : torch::nn::Module {
    torch::nn::Conv2d conv1{nullptr}, conv2{nullptr};

    ResBlock(int channels) {
        conv1 = register_module("conv1", torch::nn::Conv2d(channels, channels, 3));
        conv2 = register_module("conv2", torch::nn::Conv2d(channels, channels, 3));
    }

    torch::Tensor forward(torch::Tensor x) {
        auto residual = x;
        x = torch::relu(conv1->forward(x));
        x = conv2->forward(x);
        return x + residual;  // Residual connection
    }
};
```

### Learning Rate Scheduling
```cpp
torch::optim::StepLR scheduler(optimizer, /*step_size=*/10, /*gamma=*/0.1);

for (int epoch = 0; epoch < 100; ++epoch) {
    // Training...
    scheduler.step();  // Decay LR every 10 epochs
}
```

### Saving/Loading Models
```cpp
// Save
torch::save(model, "model.pt");

// Load
MyNet model(2, 8, 1);
torch::load(model, "model.pt");
```

## Performance Tips

### Use GPU
```cpp
if (torch::cuda::is_available()) {
    device = torch::Device(torch::kCUDA);
}
```

### Mixed Precision Training
```cpp
// Use float16 for forward/backward
torch::autocast::AutocastGuard autocast_guard(torch::kCUDA);
auto output = model.forward(input);
```

### Data Loading
```cpp
// Use DataLoader for efficient batching
auto dataset = MyDataset().map(torch::data::transforms::Stack<>());
auto data_loader = torch::data::make_data_loader(
    dataset,
    torch::data::DataLoaderOptions().batch_size(64).workers(4)
);
```

## Comparison: Manual vs Autodiff

### XOR Example

**Manual Backprop:** ~300 lines
```cpp
// Layer.h: ~150 lines (forward + backward)
// Network.h: ~150 lines (train loop)
```

**LibTorch Autodiff:** ~50 lines
```cpp
struct Net : torch::nn::Module {
    torch::nn::Linear fc1{nullptr}, fc2{nullptr};
    Net(int in, int h, int out) {
        fc1 = register_module("fc1", torch::nn::Linear(in, h));
        fc2 = register_module("fc2", torch::nn::Linear(h, out));
    }
    torch::Tensor forward(torch::Tensor x) {
        return fc2->forward(torch::relu(fc1->forward(x)));
    }
};

// Training
torch::optim::Adam opt(model.parameters(), 0.01);
for (...) {
    auto loss = torch::mse_loss(model.forward(x), y);
    opt.zero_grad(); loss.backward(); opt.step();
}
```

## Common Issues

### 1. LibTorch not found
```
CMake Error: Could not find LibTorch
```
**Solution:** Set CMAKE_PREFIX_PATH
```bash
cmake -DCMAKE_PREFIX_PATH=/path/to/libtorch ..
```

### 2. ABI compatibility
```
undefined reference to torch::...
```
**Solution:** Download correct ABI version (cxx11-abi or pre-cxx11-abi)

### 3. CUDA version mismatch
```
CUDA error: invalid device function
```
**Solution:** Download LibTorch matching your CUDA version

## Resources

- [LibTorch Documentation](https://pytorch.org/cppdocs/)
- [PyTorch C++ Frontend Tutorial](https://pytorch.org/tutorials/advanced/cpp_frontend.html)
- [Automatic Differentiation Explained](https://pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html)
- [Mathematics for Generative AI](../../docs/math_for_generative_ai.md)

## When to Use Autodiff vs Manual

### Use Manual Backprop When:
- Learning how neural networks work
- Teaching/education
- Very simple networks
- No library dependencies needed

### Use Autodiff When:
- Production code
- Complex architectures
- Rapid prototyping
- GPU acceleration needed
- Research and experimentation

## Next Steps

1. ✅ Understand automatic differentiation
2. ✅ Build networks with LibTorch
3. ➡️ Implement custom layers
4. ➡️ Use GPU acceleration
5. ➡️ Build transformers with LibTorch

## License

Educational use - freely modify and share!
