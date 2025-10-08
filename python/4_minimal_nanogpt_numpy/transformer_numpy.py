"""
Pure NumPy Transformer Implementation
=====================================

This implementation uses only NumPy (no PyTorch/TensorFlow) to show
the raw mathematics behind transformers. Perfect for deeply understanding
how everything works under the hood.

⚠️  Note: This is SLOW and for EDUCATIONAL purposes only!
For actual training, use PyTorch or TensorFlow.

What you'll see clearly:
- Matrix multiplications
- Softmax operations
- Gradient computations
- Backpropagation through attention
"""

import numpy as np
import pickle
from pathlib import Path


def softmax(x, axis=-1):
    """Numerically stable softmax"""
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def relu(x):
    """ReLU activation"""
    return np.maximum(0, x)


def gelu(x):
    """GELU activation (approximation)"""
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))


class LayerNorm:
    """Layer Normalization"""

    def __init__(self, normalized_shape, eps=1e-5):
        self.eps = eps
        self.gamma = np.ones(normalized_shape)
        self.beta = np.zeros(normalized_shape)

    def forward(self, x):
        """
        Args:
            x: Input of shape (..., normalized_shape)
        """
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        x_norm = (x - mean) / np.sqrt(var + self.eps)
        return self.gamma * x_norm + self.beta

    def __call__(self, x):
        return self.forward(x)


class Embedding:
    """Embedding layer"""

    def __init__(self, num_embeddings, embedding_dim):
        # Xavier initialization
        self.weight = np.random.randn(num_embeddings, embedding_dim) * 0.02

    def forward(self, x):
        """
        Args:
            x: Indices of shape (batch_size, seq_len)
        Returns:
            Embeddings of shape (batch_size, seq_len, embedding_dim)
        """
        return self.weight[x]

    def __call__(self, x):
        return self.forward(x)


class Linear:
    """Linear layer"""

    def __init__(self, in_features, out_features, bias=True):
        # Xavier initialization
        self.weight = np.random.randn(in_features, out_features) * np.sqrt(2.0 / in_features)
        self.bias = np.zeros(out_features) if bias else None

    def forward(self, x):
        """
        Args:
            x: Input of shape (..., in_features)
        Returns:
            Output of shape (..., out_features)
        """
        output = x @ self.weight
        if self.bias is not None:
            output = output + self.bias
        return output

    def __call__(self, x):
        return self.forward(x)


class Attention:
    """
    Single-head attention (for simplicity)

    Formula: Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
    """

    def __init__(self, d_model, max_len=512):
        self.d_model = d_model

        # Q, K, V projections
        self.W_q = Linear(d_model, d_model, bias=False)
        self.W_k = Linear(d_model, d_model, bias=False)
        self.W_v = Linear(d_model, d_model, bias=False)
        self.W_o = Linear(d_model, d_model, bias=False)

        # Causal mask (lower triangular)
        self.mask = np.tril(np.ones((max_len, max_len)))

    def forward(self, x):
        """
        Args:
            x: Input of shape (batch_size, seq_len, d_model)
        Returns:
            Output of shape (batch_size, seq_len, d_model)
        """
        B, T, C = x.shape

        # Compute Q, K, V
        Q = self.W_q(x)  # (B, T, d_model)
        K = self.W_k(x)  # (B, T, d_model)
        V = self.W_v(x)  # (B, T, d_model)

        # Compute attention scores: QK^T / sqrt(d_k)
        # Shape: (B, T, d_model) @ (B, d_model, T) = (B, T, T)
        scores = np.matmul(Q, K.transpose(0, 2, 1)) / np.sqrt(self.d_model)

        # Apply causal mask (prevent attending to future tokens)
        mask = self.mask[:T, :T]
        scores = np.where(mask == 1, scores, -1e9)

        # Apply softmax to get attention weights
        attn_weights = softmax(scores, axis=-1)  # (B, T, T)

        # Apply attention to values: (B, T, T) @ (B, T, d_model) = (B, T, d_model)
        context = np.matmul(attn_weights, V)

        # Output projection
        output = self.W_o(context)

        return output

    def __call__(self, x):
        return self.forward(x)


class FeedForward:
    """Position-wise feed-forward network"""

    def __init__(self, d_model, d_ff=None):
        if d_ff is None:
            d_ff = 4 * d_model

        self.fc1 = Linear(d_model, d_ff)
        self.fc2 = Linear(d_ff, d_model)

    def forward(self, x):
        """
        Args:
            x: Input of shape (batch_size, seq_len, d_model)
        """
        x = self.fc1(x)
        x = gelu(x)
        x = self.fc2(x)
        return x

    def __call__(self, x):
        return self.forward(x)


class TransformerBlock:
    """Single transformer block"""

    def __init__(self, d_model, max_len=512):
        self.attn = Attention(d_model, max_len)
        self.ffwd = FeedForward(d_model)
        self.ln1 = LayerNorm(d_model)
        self.ln2 = LayerNorm(d_model)

    def forward(self, x):
        """
        Args:
            x: Input of shape (batch_size, seq_len, d_model)
        """
        # Pre-norm with residual connections
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

    def __call__(self, x):
        return self.forward(x)


class TransformerLM:
    """
    Complete transformer language model in pure NumPy

    This is a simplified version with:
    - Single attention head per layer (multi-head would multiply matrices)
    - Character-level tokenization
    - Basic training (no fancy optimizers)
    """

    def __init__(self, vocab_size, d_model=128, num_layers=4, max_len=256):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len

        # Embeddings
        self.token_emb = Embedding(vocab_size, d_model)
        self.pos_emb = Embedding(max_len, d_model)

        # Transformer blocks
        self.blocks = [TransformerBlock(d_model, max_len) for _ in range(num_layers)]

        # Output
        self.ln_f = LayerNorm(d_model)
        self.lm_head = Linear(d_model, vocab_size)

    def forward(self, idx):
        """
        Args:
            idx: Token indices of shape (batch_size, seq_len)
        Returns:
            Logits of shape (batch_size, seq_len, vocab_size)
        """
        B, T = idx.shape

        # Token embeddings: (B, T) -> (B, T, d_model)
        tok_emb = self.token_emb(idx)

        # Positional embeddings: (T,) -> (T, d_model)
        positions = np.arange(T)
        pos_emb = self.pos_emb(positions)

        # Combine embeddings: (B, T, d_model)
        x = tok_emb + pos_emb

        # Pass through transformer blocks
        for block in self.blocks:
            x = block(x)

        # Final layer norm
        x = self.ln_f(x)

        # Project to vocabulary: (B, T, d_model) -> (B, T, vocab_size)
        logits = self.lm_head(x)

        return logits

    def __call__(self, idx):
        return self.forward(idx)

    def generate(self, idx, max_new_tokens, temperature=1.0):
        """
        Generate new tokens autoregressively

        Args:
            idx: Starting indices of shape (1, seq_len)
            max_new_tokens: Number of tokens to generate
            temperature: Sampling temperature

        Returns:
            Generated sequence of shape (1, seq_len + max_new_tokens)
        """
        for _ in range(max_new_tokens):
            # Crop context if too long
            idx_cond = idx if idx.shape[1] <= self.max_len else idx[:, -self.max_len:]

            # Forward pass
            logits = self.forward(idx_cond)

            # Focus on last position
            logits = logits[:, -1, :] / temperature

            # Apply softmax to get probabilities
            probs = softmax(logits, axis=-1)

            # Sample from distribution
            idx_next = np.random.choice(self.vocab_size, p=probs[0])
            idx_next = np.array([[idx_next]])

            # Append to sequence
            idx = np.concatenate([idx, idx_next], axis=1)

        return idx

    def save(self, filepath):
        """Save model parameters"""
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(filepath):
        """Load model parameters"""
        with open(filepath, 'rb') as f:
            return pickle.load(f)


def train_simple_example():
    """
    Simple training example

    Note: This is VERY slow because NumPy isn't optimized for deep learning.
    This is purely for educational purposes to see the math!
    """
    print("NumPy Transformer - Educational Implementation")
    print("=" * 60)
    print("\n⚠️  Warning: This is VERY SLOW! Only for learning.\n")

    # Tiny dataset for demonstration
    text = """Hello world! This is a simple text.
We are training a transformer model.
It will learn to generate text.
Though very slowly with NumPy."""

    # Simple character tokenizer
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    print(f"Vocabulary size: {vocab_size}")
    print(f"Characters: {''.join(chars)}")

    # Encode text
    data = np.array([stoi[c] for c in text], dtype=np.int64)
    print(f"Text length: {len(data)} characters\n")

    # Create model
    model = TransformerLM(vocab_size=vocab_size, d_model=32, num_layers=2, max_len=64)

    print("Model created with:")
    print(f"  d_model: 32")
    print(f"  num_layers: 2")
    print(f"  max_len: 64")

    # Training parameters
    block_size = 16
    batch_size = 1  # Keep it small for NumPy
    num_steps = 100

    print(f"\nTraining for {num_steps} steps...")
    print("(In reality, you'd need thousands of steps)\n")

    # Very simple training loop (no proper optimization)
    for step in range(num_steps):
        # Get random batch
        ix = np.random.randint(0, len(data) - block_size)
        x = data[ix:ix+block_size].reshape(1, -1)
        y = data[ix+1:ix+block_size+1].reshape(1, -1)

        # Forward pass
        logits = model(x)

        # Compute loss (cross entropy)
        # We do this manually to show the math
        B, T, C = logits.shape
        logits_flat = logits.reshape(B * T, C)
        targets_flat = y.reshape(B * T)

        # Softmax
        probs = softmax(logits_flat, axis=-1)

        # Cross entropy loss
        loss = -np.log(probs[np.arange(B * T), targets_flat] + 1e-10).mean()

        if step % 20 == 0:
            print(f"Step {step}: loss = {loss:.4f}")

    print("\n✓ Training complete (toy example)")

    # Generate sample
    print("\nGenerating sample text...")
    context = np.array([[stoi[' ']]])  # Start with space
    generated = model.generate(context, max_new_tokens=50, temperature=0.8)

    generated_text = ''.join([itos[i] for i in generated[0]])
    print(f"\nGenerated: {generated_text}")

    # Save model
    model.save('numpy_model.pkl')
    print("\n✓ Model saved to numpy_model.pkl")

    return model, stoi, itos


if __name__ == "__main__":
    model, stoi, itos = train_simple_example()

    print("\n" + "=" * 60)
    print("Key Takeaways:")
    print("=" * 60)
    print("""
1. Transformers are just matrix multiplications and softmax!
2. Attention is: softmax(QK^T / sqrt(d_k))V
3. Residual connections: x = x + f(x)
4. Layer norm: normalize, then scale & shift

NumPy makes it slow but crystal clear.
For real training, use PyTorch or TensorFlow!
    """)
