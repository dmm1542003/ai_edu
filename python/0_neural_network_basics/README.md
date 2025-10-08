# Neural Network Basics

Educational implementations of neural networks from scratch - the foundation for understanding transformers and deep learning.

## 🎯 Overview

This module provides complete, from-scratch implementations of neural networks using only NumPy. Perfect for understanding the fundamentals before diving into transformers.

## 📚 What's Included

### 1. Simple Neural Network (`simple_nn.py`)

Basic feedforward neural network with:
- Multiple hidden layers
- Various activation functions (ReLU, Sigmoid, Tanh)
- Backpropagation
- Mini-batch gradient descent
- Proper weight initialization

**Examples:**
- XOR problem (classic non-linearly separable problem)
- Regression (fitting sin function)

### 2. Deep Neural Network (`deep_nn.py`)

Advanced deep network with modern techniques:
- **Batch Normalization** - Stabilize training
- **Dropout** - Prevent overfitting
- **Adam Optimizer** - Adaptive learning rates
- **Learning Rate Scheduling** - Cosine annealing
- **Residual Connections** - Enable deeper networks

## 🚀 Quick Start

### Installation

```bash
cd python/0_neural_network_basics
pip install -r requirements.txt
```

### Run Demos

```bash
# Simple neural network
python simple_nn.py

# Deep neural network with modern techniques
python deep_nn.py
```

## 📖 Usage Examples

### Simple Neural Network

```python
from simple_nn import NeuralNetwork

# Create network: 2 inputs → 4 hidden → 1 output
nn = NeuralNetwork(
    layer_sizes=[2, 4, 1],
    activation='relu',
    learning_rate=0.1
)

# Training data (XOR problem)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])

# Train
nn.train(X, y, epochs=1000, batch_size=4)

# Predict
predictions = nn.predict(X)
print(predictions)

# Visualize training
nn.plot_loss()
```

### Deep Neural Network

```python
from deep_nn import DeepNeuralNetwork

# Create deep network with modern techniques
model = DeepNeuralNetwork(
    layer_sizes=[10, 128, 128, 128, 1],
    use_batch_norm=True,      # Batch normalization
    dropout_rate=0.2,          # 20% dropout
    use_residual=True,         # Residual connections
    learning_rate=0.001        # Adam optimizer
)

# Learning rate schedule
def lr_schedule(epoch):
    return 0.001 * 0.5 * (1 + np.cos(np.pi * epoch / 200))

# Train with validation
model.train(
    X_train, y_train,
    X_val, y_val,
    epochs=200,
    batch_size=32,
    lr_schedule=lr_schedule
)

# Predict
predictions = model.predict(X_test)
```

## 🧠 What You'll Learn

### 1. Neural Network Fundamentals

**Forward Propagation:**
```
x → W1 → activation → W2 → activation → ... → output
```

**Backpropagation:**
- Chain rule for gradients
- Layer-by-layer gradient computation
- Weight updates

### 2. Activation Functions

```python
# ReLU
def relu(x):
    return np.maximum(0, x)

# Sigmoid
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Tanh
def tanh(x):
    return np.tanh(x)
```

### 3. Loss Functions

```python
# Mean Squared Error (Regression)
loss = np.mean((y_true - y_pred)**2)

# Binary Cross-Entropy (Classification)
loss = -np.mean(y_true * np.log(y_pred) +
                (1 - y_true) * np.log(1 - y_pred))
```

### 4. Weight Initialization

```python
# He initialization (for ReLU)
W = np.random.randn(n_out, n_in) * np.sqrt(2.0 / n_in)

# Xavier/Glorot (for sigmoid/tanh)
W = np.random.randn(n_out, n_in) * np.sqrt(1.0 / n_in)
```

### 5. Optimization

**Gradient Descent:**
```python
W = W - learning_rate * gradient
```

**Adam Optimizer:**
```python
m = beta1 * m + (1 - beta1) * gradient
v = beta2 * v + (1 - beta2) * gradient**2
W = W - learning_rate * m / (sqrt(v) + epsilon)
```

### 6. Regularization

**Dropout:**
```python
if training:
    mask = (np.random.rand(*x.shape) > dropout_rate)
    x = x * mask / (1 - dropout_rate)
```

**Batch Normalization:**
```python
mean = x.mean()
var = x.var()
x_norm = (x - mean) / sqrt(var + epsilon)
output = gamma * x_norm + beta
```

## 🔬 Experiments to Try

### 1. Architecture Changes

```python
# Shallow vs Deep
model_shallow = NeuralNetwork([2, 10, 1])
model_deep = NeuralNetwork([2, 8, 8, 8, 1])

# Compare performance
```

### 2. Activation Functions

```python
# Try different activations
model_relu = NeuralNetwork([10, 20, 1], activation='relu')
model_tanh = NeuralNetwork([10, 20, 1], activation='tanh')
model_sigmoid = NeuralNetwork([10, 20, 1], activation='sigmoid')
```

### 3. Learning Rates

```python
# Compare learning rates
for lr in [0.001, 0.01, 0.1]:
    model = NeuralNetwork([10, 20, 1], learning_rate=lr)
    model.train(X, y)
    print(f"LR {lr}: Final loss = {model.train_losses[-1]}")
```

### 4. Regularization

```python
# No regularization
model1 = DeepNeuralNetwork([10, 50, 50, 1], dropout_rate=0.0)

# With dropout
model2 = DeepNeuralNetwork([10, 50, 50, 1], dropout_rate=0.5)

# Compare overfitting
```

### 5. Batch Normalization

```python
# Without batch norm
model1 = DeepNeuralNetwork([10, 64, 64, 64, 1], use_batch_norm=False)

# With batch norm
model2 = DeepNeuralNetwork([10, 64, 64, 64, 1], use_batch_norm=True)

# Compare convergence speed
```

## 📊 Performance Tips

### Training Speed

1. **Use ReLU activation** - Faster than sigmoid/tanh
2. **Increase batch size** - Better GPU utilization
3. **Proper initialization** - Faster convergence
4. **Learning rate schedule** - Fine-tune near convergence

### Preventing Overfitting

1. **More training data** - Best solution
2. **Dropout** - Randomly disable neurons
3. **Early stopping** - Stop when validation loss increases
4. **L2 regularization** - Penalize large weights
5. **Data augmentation** - Synthetic training examples

### Dealing with Vanishing Gradients

1. **ReLU activation** - Doesn't saturate
2. **Batch normalization** - Normalize activations
3. **Residual connections** - Direct gradient paths
4. **Careful initialization** - He/Xavier methods
5. **Gradient clipping** - Prevent exploding gradients

## 🎓 Learning Path

**Start here before transformers:**

1. ✅ **Simple Neural Network**
   - Understand forward/backward propagation
   - Implement XOR problem
   - Experiment with architectures

2. ✅ **Deep Neural Network**
   - Learn batch normalization
   - Understand dropout
   - Use Adam optimizer

3. → **CNNs (Optional)**
   - Convolutional layers
   - Pooling
   - Image recognition

4. → **RNNs (Optional)**
   - Recurrent connections
   - Sequential data
   - LSTM/GRU

5. → **Transformers** (`../1_full_transformer_pytorch/`)
   - Self-attention mechanism
   - Multi-head attention
   - Language modeling

## 🔗 Connection to Transformers

**What carries over:**
- ✅ Matrix operations
- ✅ Activation functions (GELU)
- ✅ Layer normalization
- ✅ Residual connections
- ✅ Adam optimizer
- ✅ Backpropagation
- ✅ Training loops

**What's new in transformers:**
- Self-attention mechanism
- Positional encoding
- Multi-head attention
- Causal masking

## 📖 Theory References

### Recommended Reading

1. **Neural Networks Fundamentals** - `../../docs/neural_networks_fundamentals.md`
2. **Deep Neural Networks** - `../../docs/deep_neural_networks.md`
3. **Transformer Architecture** - `../../docs/transformer_architecture.md`

### External Resources

- [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/) - Free online book
- [Deep Learning Book](https://www.deeplearningbook.org/) - Comprehensive reference
- [3Blue1Brown Neural Networks](https://www.youtube.com/watch?v=aircAruvnKk) - Visual explanations
- [CS231n](http://cs231n.stanford.edu/) - Stanford course

## 🐛 Common Issues

### Issue: Loss not decreasing

**Solutions:**
- Check learning rate (try 0.01, 0.001, 0.0001)
- Verify data is normalized
- Check gradient flow
- Try simpler model first

### Issue: NaN or Inf in loss

**Solutions:**
- Lower learning rate
- Add gradient clipping
- Check for division by zero
- Use proper weight initialization

### Issue: Overfitting

**Solutions:**
- Add dropout
- Use more training data
- Simplify model (fewer layers/neurons)
- Early stopping

### Issue: Very slow training

**Solutions:**
- Use GPU (move to PyTorch/TensorFlow)
- Increase batch size
- Use ReLU instead of sigmoid
- Consider smaller model

## 💡 Tips

1. **Start simple** - Get small network working first
2. **Visualize** - Plot loss curves, predictions
3. **Debug gradually** - Add complexity one step at a time
4. **Monitor everything** - Loss, gradients, activations
5. **Compare baselines** - Simple model vs complex
6. **Read code carefully** - Understand every line

## 📊 Example Results

### XOR Problem

After 1000 epochs:
```
Input: [0, 0] → Predicted: 0.02 (Target: 0)
Input: [0, 1] → Predicted: 0.98 (Target: 1)
Input: [1, 0] → Predicted: 0.97 (Target: 1)
Input: [1, 1] → Predicted: 0.03 (Target: 0)
```

### Regression (sin function)

With [1, 32, 32, 1] architecture:
- Training MSE: 0.015
- Validation MSE: 0.018
- Good generalization!

## 🎯 Next Steps

1. Complete simple neural network examples
2. Experiment with deep networks
3. Understand all the code
4. Modify architectures
5. Try your own datasets
6. Move on to transformers!

---

**Remember:** Understanding these basics is crucial for understanding transformers. Take your time and experiment!

## 📄 License

MIT License - Free for educational and commercial use
