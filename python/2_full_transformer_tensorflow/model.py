"""
Complete Transformer Language Model Implementation in TensorFlow/Keras
======================================================================

This is a full transformer implementation using TensorFlow and Keras APIs.
Keras provides a higher-level, more user-friendly API compared to PyTorch,
making it great for beginners.

Key Differences from PyTorch:
- Uses Keras layers (more declarative)
- Built-in training loop with model.fit()
- Automatic differentiation handled by tf.GradientTape
- Easier deployment to TensorFlow Serving, TFLite, TF.js

Architecture: Decoder-only transformer (GPT-style)
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np


class MultiHeadAttention(layers.Layer):
    """
    Multi-Head Self-Attention Layer

    This implements the attention mechanism that allows the model to focus
    on different parts of the input sequence. Keras makes this easier with
    built-in support.

    Args:
        d_model: Dimension of the model
        num_heads: Number of parallel attention heads
        dropout: Dropout rate
    """

    def __init__(self, d_model, num_heads, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Query, Key, Value projections
        self.W_q = layers.Dense(d_model)
        self.W_k = layers.Dense(d_model)
        self.W_v = layers.Dense(d_model)
        self.W_o = layers.Dense(d_model)

        self.dropout = layers.Dropout(dropout)

    def split_heads(self, x, batch_size):
        """
        Split the last dimension into (num_heads, d_k)
        Transpose for attention computation

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)

        Returns:
            Tensor of shape (batch_size, num_heads, seq_len, d_k)
        """
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.d_k))
        return tf.transpose(x, perm=[0, 2, 1, 3])

    def call(self, x, mask=None, training=False):
        """
        Forward pass

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            mask: Optional attention mask
            training: Whether in training mode (for dropout)

        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
        """
        batch_size = tf.shape(x)[0]

        # Linear projections
        Q = self.W_q(x)  # (batch_size, seq_len, d_model)
        K = self.W_k(x)
        V = self.W_v(x)

        # Split into multiple heads
        Q = self.split_heads(Q, batch_size)  # (batch_size, num_heads, seq_len, d_k)
        K = self.split_heads(K, batch_size)
        V = self.split_heads(V, batch_size)

        # Scaled dot-product attention
        # Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
        matmul_qk = tf.matmul(Q, K, transpose_b=True)  # (batch_size, num_heads, seq_len, seq_len)
        scaled_attention_logits = matmul_qk / tf.math.sqrt(tf.cast(self.d_k, tf.float32))

        # Apply mask (for causal attention)
        if mask is not None:
            scaled_attention_logits += (mask * -1e9)

        # Softmax
        attention_weights = tf.nn.softmax(scaled_attention_logits, axis=-1)
        attention_weights = self.dropout(attention_weights, training=training)

        # Apply attention to values
        attention_output = tf.matmul(attention_weights, V)  # (batch_size, num_heads, seq_len, d_k)

        # Concatenate heads
        attention_output = tf.transpose(attention_output, perm=[0, 2, 1, 3])
        concat_attention = tf.reshape(attention_output, (batch_size, -1, self.d_model))

        # Final linear projection
        output = self.W_o(concat_attention)

        return output

    def get_config(self):
        """For model serialization"""
        config = super().get_config()
        config.update({
            'd_model': self.d_model,
            'num_heads': self.num_heads,
        })
        return config


class FeedForward(layers.Layer):
    """
    Position-wise Feed-Forward Network

    Two linear transformations with ReLU activation in between.
    Applied identically to each position.

    Args:
        d_model: Input/output dimension
        d_ff: Hidden layer dimension
        dropout: Dropout rate
    """

    def __init__(self, d_model, d_ff, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.dense1 = layers.Dense(d_ff, activation='relu')
        self.dense2 = layers.Dense(d_model)
        self.dropout = layers.Dropout(dropout)

    def call(self, x, training=False):
        """
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            training: Whether in training mode

        Returns:
            Output tensor of same shape
        """
        x = self.dense1(x)
        x = self.dropout(x, training=training)
        x = self.dense2(x)
        return x


class TransformerBlock(layers.Layer):
    """
    Single Transformer Decoder Block

    Combines multi-head attention and feed-forward with residual connections
    and layer normalization. Uses pre-norm architecture (layer norm before attention).

    Args:
        d_model: Model dimension
        num_heads: Number of attention heads
        d_ff: Feed-forward hidden dimension
        dropout: Dropout rate
    """

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)

        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)

        self.dropout1 = layers.Dropout(dropout)
        self.dropout2 = layers.Dropout(dropout)

    def call(self, x, mask=None, training=False):
        """
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            mask: Attention mask
            training: Whether in training mode

        Returns:
            Output tensor of same shape
        """
        # Pre-norm architecture
        # Attention with residual connection
        norm_x = self.norm1(x)
        attention_output = self.attention(norm_x, mask, training=training)
        attention_output = self.dropout1(attention_output, training=training)
        x = x + attention_output

        # Feed-forward with residual connection
        norm_x = self.norm2(x)
        ff_output = self.feed_forward(norm_x, training=training)
        ff_output = self.dropout2(ff_output, training=training)
        x = x + ff_output

        return x


class PositionalEncoding(layers.Layer):
    """
    Learned positional embeddings

    Adds position information to token embeddings so the model
    knows the order of tokens.

    Args:
        max_len: Maximum sequence length
        d_model: Embedding dimension
    """

    def __init__(self, max_len, d_model, **kwargs):
        super().__init__(**kwargs)
        self.max_len = max_len
        self.d_model = d_model
        self.pos_embedding = layers.Embedding(max_len, d_model)

    def call(self, x):
        """
        Args:
            x: Token embeddings of shape (batch_size, seq_len, d_model)

        Returns:
            Embeddings with positional information
        """
        seq_len = tf.shape(x)[1]
        positions = tf.range(start=0, limit=seq_len, delta=1)
        positions = self.pos_embedding(positions)

        # Broadcasting: adds same positions to all batches
        return x + positions


class TransformerLM(keras.Model):
    """
    Complete Decoder-Only Transformer Language Model

    This is the full model similar to GPT architecture.
    Uses Keras Model API for easy training with model.fit()

    Args:
        vocab_size: Size of vocabulary
        d_model: Model dimension
        num_heads: Number of attention heads
        num_layers: Number of transformer blocks
        d_ff: Feed-forward hidden dimension
        max_len: Maximum sequence length
        dropout: Dropout rate
    """

    def __init__(self, vocab_size, d_model=512, num_heads=8, num_layers=6,
                 d_ff=2048, max_len=512, dropout=0.1, **kwargs):
        super().__init__(**kwargs)

        self.d_model = d_model
        self.max_len = max_len
        self.num_layers = num_layers

        # Token embeddings
        self.token_embedding = layers.Embedding(vocab_size, d_model)

        # Positional encoding
        self.pos_encoding = PositionalEncoding(max_len, d_model)

        # Dropout after embeddings
        self.dropout = layers.Dropout(dropout)

        # Stack of transformer blocks
        self.transformer_blocks = [
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ]

        # Final layer normalization
        self.norm = layers.LayerNormalization(epsilon=1e-6)

        # Language modeling head
        self.lm_head = layers.Dense(vocab_size)

    def create_causal_mask(self, seq_len):
        """
        Create causal mask for autoregressive generation

        Returns lower triangular matrix to prevent attending to future tokens

        Args:
            seq_len: Sequence length

        Returns:
            Mask tensor of shape (seq_len, seq_len)
        """
        mask = 1 - tf.linalg.band_part(tf.ones((seq_len, seq_len)), -1, 0)
        return mask

    def call(self, x, training=False):
        """
        Forward pass

        Args:
            x: Input token IDs of shape (batch_size, seq_len)
            training: Whether in training mode

        Returns:
            Logits of shape (batch_size, seq_len, vocab_size)
        """
        seq_len = tf.shape(x)[1]

        # Token embeddings
        x = self.token_embedding(x)  # (batch_size, seq_len, d_model)

        # Scale embeddings (as per original transformer paper)
        x = x * tf.math.sqrt(tf.cast(self.d_model, tf.float32))

        # Add positional encoding
        x = self.pos_encoding(x)
        x = self.dropout(x, training=training)

        # Create causal mask
        mask = self.create_causal_mask(seq_len)

        # Pass through transformer blocks
        for block in self.transformer_blocks:
            x = block(x, mask, training=training)

        # Final normalization
        x = self.norm(x)

        # Project to vocabulary
        logits = self.lm_head(x)

        return logits

    @tf.function
    def generate_step(self, x, temperature=1.0):
        """
        Single generation step (for efficiency with tf.function)

        Args:
            x: Current sequence of shape (batch_size, seq_len)
            temperature: Sampling temperature

        Returns:
            Next token of shape (batch_size, 1)
        """
        # Get predictions
        logits = self(x, training=False)

        # Focus on last position
        logits = logits[:, -1, :] / temperature

        # Sample from distribution
        next_token = tf.random.categorical(logits, num_samples=1, dtype=tf.int32)

        return next_token

    def generate(self, start_tokens, max_new_tokens, temperature=1.0):
        """
        Generate text autoregressively

        Args:
            start_tokens: Starting token IDs of shape (batch_size, seq_len)
            max_new_tokens: Number of new tokens to generate
            temperature: Sampling temperature

        Returns:
            Generated sequence of shape (batch_size, seq_len + max_new_tokens)
        """
        current_tokens = start_tokens

        for _ in range(max_new_tokens):
            # Crop if exceeds max length
            if tf.shape(current_tokens)[1] > self.max_len:
                current_tokens = current_tokens[:, -self.max_len:]

            # Generate next token
            next_token = self.generate_step(current_tokens, temperature)

            # Append to sequence
            current_tokens = tf.concat([current_tokens, next_token], axis=1)

        return current_tokens

    def count_parameters(self):
        """Return number of trainable parameters"""
        return sum([tf.size(var).numpy() for var in self.trainable_variables])


# Model configuration presets
MODEL_CONFIGS = {
    'nano': {
        'd_model': 128,
        'num_heads': 4,
        'num_layers': 2,
        'd_ff': 512,
        'max_len': 256,
    },
    'tiny': {
        'd_model': 256,
        'num_heads': 8,
        'num_layers': 4,
        'd_ff': 1024,
        'max_len': 512,
    },
    'small': {
        'd_model': 512,
        'num_heads': 8,
        'num_layers': 6,
        'd_ff': 2048,
        'max_len': 512,
    },
    'medium': {
        'd_model': 768,
        'num_heads': 12,
        'num_layers': 12,
        'd_ff': 3072,
        'max_len': 1024,
    },
}


def create_model(vocab_size, config='small', dropout=0.1):
    """
    Factory function to create model with preset configuration

    Args:
        vocab_size: Size of vocabulary
        config: One of 'nano', 'tiny', 'small', 'medium'
        dropout: Dropout rate

    Returns:
        TransformerLM model
    """
    if config not in MODEL_CONFIGS:
        raise ValueError(f"Unknown config: {config}. Choose from {list(MODEL_CONFIGS.keys())}")

    params = MODEL_CONFIGS[config].copy()
    params['vocab_size'] = vocab_size
    params['dropout'] = dropout

    model = TransformerLM(**params)

    # Build model by calling it once
    dummy_input = tf.zeros((1, 1), dtype=tf.int32)
    _ = model(dummy_input)

    print(f"Created {config} model with {model.count_parameters():,} parameters")
    return model


if __name__ == "__main__":
    # Quick test
    print("Testing TensorFlow Transformer Language Model...")

    vocab_size = 1000
    batch_size = 2
    seq_len = 32

    # Create model
    model = create_model(vocab_size, config='nano')

    # Test forward pass
    x = tf.random.uniform((batch_size, seq_len), minval=0, maxval=vocab_size, dtype=tf.int32)
    logits = model(x, training=False)

    print(f"\nInput shape: {x.shape}")
    print(f"Output logits shape: {logits.shape}")

    # Test generation
    print("\nTesting generation...")
    start_tokens = tf.random.uniform((1, 10), minval=0, maxval=vocab_size, dtype=tf.int32)
    generated = model.generate(start_tokens, max_new_tokens=20, temperature=1.0)
    print(f"Generated sequence shape: {generated.shape}")

    print("\n✓ Model test passed!")
