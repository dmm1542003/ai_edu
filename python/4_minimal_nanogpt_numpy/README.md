# Pure NumPy Transformer

**Educational implementation showing raw mathematics**

⚠️ **Warning**: This is SLOW and for LEARNING ONLY!
For actual training, use PyTorch or TensorFlow.

## 🎯 Purpose

This implementation uses only NumPy (no deep learning frameworks) to demonstrate:
- **Exact matrix operations** in transformers
- **How attention works** mathematically
- **What frameworks do under the hood**
- **Why frameworks are necessary** (speed!)

## 🚀 Quick Start

```bash
# Only needs NumPy!
pip install numpy

# Run educational example
python transformer_numpy.py
```

This will:
1. Create a tiny transformer
2. Train on a small text sample
3. Generate text
4. Show you it works (slowly!)

## 📚 What You'll See Clearly

### 1. Attention is Just Matrix Math

```python
# Compute Q, K, V (just matrix multiplication!)
Q = x @ W_q  # (B, T, d) @ (d, d) = (B, T, d)
K = x @ W_k
V = x @ W_v

# Attention scores
scores = Q @ K.T / sqrt(d_k)  # (B, T, T)

# Apply softmax
attn_weights = softmax(scores)  # (B, T, T)

# Weighted sum of values
output = attn_weights @ V  # (B, T, T) @ (B, T, d) = (B, T, d)
```

### 2. Softmax is Simple

```python
def softmax(x):
    exp_x = np.exp(x - np.max(x))  # Subtract max for stability
    return exp_x / np.sum(exp_x)
```

### 3. Layer Norm Demystified

```python
mean = np.mean(x, axis=-1, keepdims=True)
var = np.var(x, axis=-1, keepdims=True)
x_norm = (x - mean) / np.sqrt(var + eps)
return gamma * x_norm + beta  # Learnable scale & shift
```

### 4. Forward Pass Step-by-Step

```python
# 1. Embeddings
x = token_embeddings[idx] + positional_embeddings

# 2. Each transformer block
for block in blocks:
    # Attention
    x = x + attention(layer_norm(x))
    # Feed-forward
    x = x + feedforward(layer_norm(x))

# 3. Output projection
logits = x @ output_weights  # Map to vocabulary
```

## 🎓 Perfect For

1. **Deep Understanding**: See exactly what happens
2. **Debugging Concepts**: No framework magic to hide behind
3. **Teaching**: Show students the pure math
4. **Implementing Papers**: Translate math notation directly
5. **Appreciating Frameworks**: Realize why PyTorch/TF exist!

## 📊 Size Limitations

Because NumPy is slow:

| Parameter | NumPy Limit | PyTorch Can Do |
|-----------|-------------|----------------|
| d_model | 32-64 | 768-1024+ |
| num_layers | 2-4 | 12-96 |
| seq_len | 16-64 | 512-32k |
| batch_size | 1-4 | 32-512 |
| Training time | Hours for toy | Minutes for real |

## 💡 Learning Exercises

### 1. Trace a Single Token

Add print statements to see how one token flows through:
```python
print(f"Token embedding: {tok_emb.shape}")
print(f"After attention: {x.shape}")
print(f"After FFN: {x.shape}")
print(f"Final logits: {logits.shape}")
```

### 2. Visualize Attention

```python
# In Attention.forward(), save attention weights
self.last_attn_weights = attn_weights

# Then plot
import matplotlib.pyplot as plt
plt.imshow(model.blocks[0].attn.last_attn_weights[0])
plt.title("Attention Pattern")
plt.show()
```

### 3. Modify the Math

Try changing attention:
```python
# Standard
scores = Q @ K.T / sqrt(d_k)

# Your variant?
scores = Q @ K.T / d_k  # No square root
scores = relu(Q @ K.T)  # ReLU instead of softmax
```

### 4. Implement Missing Features

Add to your understanding:
- Multi-head attention (split into multiple heads)
- Dropout (randomly zero out values)
- Learning rate schedules
- Proper gradient descent

## 🔬 Understanding Key Concepts

### Why Scaled Dot-Product?

```python
# Without scaling
scores = Q @ K.T  # Values can be huge!
# Result: Softmax saturates (all weight on one token)

# With scaling
scores = Q @ K.T / sqrt(d_k)  # Keeps values reasonable
# Result: Smooth attention distribution
```

### Why Causal Mask?

```python
# Without mask: model can "cheat" by seeing future
scores = Q @ K.T  # Can attend to all positions

# With mask: model can only see past
scores = np.where(mask, scores, -inf)
# Result: Position i can only attend to j <= i
```

### Why Residual Connections?

```python
# Without: x = attention(x)
# Problem: Information can be lost

# With: x = x + attention(x)
# Benefit: Original info always preserved, gradient flow easier
```

## 🆚 Comparison: NumPy vs PyTorch

### NumPy (What You See)
```python
# Manual forward pass
Q = x @ W_q
K = x @ W_k
scores = Q @ K.T / sqrt(d_k)
attn = softmax(scores) @ V
```

### PyTorch (What It Does)
```python
# Same thing, but optimized!
attn = F.scaled_dot_product_attention(Q, K, V)
```

PyTorch also:
- Runs on GPU (100x+ faster)
- Computes gradients automatically
- Optimizes memory layout
- Fuses operations
- Supports mixed precision

## 📖 Reading the Code

Start here:
1. `softmax()` - Simplest function
2. `Linear` - Basic layer
3. `Attention` - Core mechanism
4. `TransformerBlock` - Combines pieces
5. `TransformerLM` - Complete model
6. `train_simple_example()` - See it run

## 🚫 Why NOT Use This For Real

1. **Speed**: 100-1000x slower than PyTorch
2. **Memory**: Can't fit large models in RAM efficiently
3. **No GPU**: Can't use hardware acceleration
4. **No autodiff**: Can't easily compute gradients
5. **No optimizations**: No kernel fusion, memory pooling, etc.

## ✅ Why This Exists

To understand:
- "How does attention **really** work?"
- "What is a transformer **actually doing**?"
- "Why do we need deep learning frameworks?"

After this, when you use PyTorch, you'll know what it's doing!

## 🎯 Next Steps

After understanding this:
1. ✅ You know the math
2. → Try the PyTorch version (see how it's done efficiently)
3. → Read the "Attention Is All You Need" paper (you'll understand it!)
4. → Implement your own modifications

## 📄 License

MIT - Learn freely!

---

**Remember**: Understanding the math deeply (NumPy) makes you better at using the tools (PyTorch/TensorFlow) 🧠
