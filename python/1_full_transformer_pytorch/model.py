"""
Complete Transformer Language Model Implementation in PyTorch
==============================================================

This is a full, educational implementation of a decoder-only transformer
(like GPT) with detailed comments explaining each component.

Key Components:
1. Multi-Head Self-Attention: Allows model to focus on different parts of sequence
2. Position-wise Feed-Forward: Processes each position independently
3. Positional Encoding: Adds information about token positions
4. Layer Normalization: Stabilizes training
5. Residual Connections: Helps with gradient flow

Architecture: Decoder-only transformer (autoregressive generation)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Self-Attention Mechanism

    Attention allows the model to focus on different positions when processing each token.
    Multi-head means we have multiple parallel attention mechanisms, each learning
    different types of relationships.

    Formula: Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V

    Args:
        d_model: Dimension of the model (embedding size)
        num_heads: Number of parallel attention heads
        dropout: Dropout probability for regularization
    """

    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # Dimension per head

        # Linear projections for queries, keys, and values
        # We use a single linear layer and split it later for efficiency
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)  # Output projection

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        """
        Forward pass of multi-head attention

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            mask: Optional mask to prevent attention to certain positions
                  (used for causal/autoregressive modeling)

        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
        """
        batch_size, seq_len, d_model = x.shape

        # 1. Linear projections and split into multiple heads
        # Shape: (batch_size, seq_len, d_model) -> (batch_size, num_heads, seq_len, d_k)
        Q = self.W_q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        # 2. Calculate attention scores
        # Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
        # Shape: (batch_size, num_heads, seq_len, seq_len)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # 3. Apply mask if provided (for causal attention)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        # 4. Apply softmax to get attention weights
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        # 5. Apply attention weights to values
        # Shape: (batch_size, num_heads, seq_len, d_k)
        context = torch.matmul(attention_weights, V)

        # 6. Concatenate heads and apply output projection
        # Shape: (batch_size, seq_len, d_model)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        output = self.W_o(context)

        return output


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network

    A simple two-layer neural network applied to each position independently.
    Typically expands the dimension by 4x in the middle layer.

    Formula: FFN(x) = max(0, xW1 + b1)W2 + b2

    Args:
        d_model: Input/output dimension
        d_ff: Hidden layer dimension (usually 4 * d_model)
        dropout: Dropout probability
    """

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
        Returns:
            Output tensor of same shape
        """
        # Expand to d_ff dimensions
        x = F.relu(self.linear1(x))
        x = self.dropout(x)
        # Project back to d_model dimensions
        x = self.linear2(x)
        return x


class PositionalEncoding(nn.Module):
    """
    Positional Encoding

    Since transformers don't have inherent notion of sequence order (unlike RNNs),
    we add positional information to the embeddings. This implementation uses
    learned positional embeddings rather than the sinusoidal encoding from the
    original paper.

    Args:
        d_model: Dimension of embeddings
        max_len: Maximum sequence length
        dropout: Dropout probability
    """

    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # Create learnable positional embeddings
        self.pos_embedding = nn.Embedding(max_len, d_model)

    def forward(self, x):
        """
        Args:
            x: Token embeddings of shape (batch_size, seq_len, d_model)
        Returns:
            Embeddings with positional information added
        """
        batch_size, seq_len, d_model = x.shape

        # Create position indices [0, 1, 2, ..., seq_len-1]
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, -1)

        # Add positional embeddings to token embeddings
        x = x + self.pos_embedding(positions)
        return self.dropout(x)


class TransformerBlock(nn.Module):
    """
    Single Transformer Decoder Block

    Combines multi-head attention and feed-forward network with residual
    connections and layer normalization. This is the core building block
    that we stack to create deep transformers.

    Architecture:
        x -> LayerNorm -> MultiHeadAttention -> Add(x) -> LayerNorm -> FeedForward -> Add

    Args:
        d_model: Model dimension
        num_heads: Number of attention heads
        d_ff: Feed-forward hidden dimension
        dropout: Dropout probability
    """

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        """
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            mask: Attention mask
        Returns:
            Output tensor of same shape
        """
        # Pre-norm architecture (LayerNorm before attention)
        # 1. Multi-head attention with residual connection
        norm_x = self.norm1(x)
        attention_output = self.attention(norm_x, mask)
        x = x + self.dropout(attention_output)

        # 2. Feed-forward with residual connection
        norm_x = self.norm2(x)
        ff_output = self.feed_forward(norm_x)
        x = x + self.dropout(ff_output)

        return x


class TransformerLM(nn.Module):
    """
    Complete Decoder-Only Transformer Language Model

    This is the full model that combines all components. It's similar to GPT
    architecture - a stack of transformer blocks with token and positional
    embeddings at the input and a language modeling head at the output.

    Args:
        vocab_size: Size of vocabulary
        d_model: Model dimension
        num_heads: Number of attention heads
        num_layers: Number of transformer blocks
        d_ff: Feed-forward hidden dimension
        max_len: Maximum sequence length
        dropout: Dropout probability
    """

    def __init__(self, vocab_size, d_model=512, num_heads=8, num_layers=6,
                 d_ff=2048, max_len=512, dropout=0.1):
        super().__init__()

        self.d_model = d_model
        self.max_len = max_len

        # Token embeddings: converts token IDs to dense vectors
        self.token_embedding = nn.Embedding(vocab_size, d_model)

        # Positional encoding: adds position information
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)

        # Stack of transformer blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        # Final layer normalization
        self.norm = nn.LayerNorm(d_model)

        # Language modeling head: projects back to vocabulary
        self.lm_head = nn.Linear(d_model, vocab_size)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """
        Initialize weights using Xavier/Glorot initialization
        This helps with training stability
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def create_causal_mask(self, seq_len, device):
        """
        Create causal mask for autoregressive generation

        This mask prevents the model from attending to future tokens.
        For position i, it can only attend to positions <= i.

        Returns:
            Lower triangular matrix of shape (1, 1, seq_len, seq_len)
        """
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        return mask.unsqueeze(0).unsqueeze(0)  # Add batch and head dimensions

    def forward(self, x, targets=None):
        """
        Forward pass of the model

        Args:
            x: Input token IDs of shape (batch_size, seq_len)
            targets: Optional target token IDs for computing loss

        Returns:
            If targets provided: (logits, loss)
            Otherwise: logits only

            logits shape: (batch_size, seq_len, vocab_size)
        """
        batch_size, seq_len = x.shape
        device = x.device

        # 1. Token embeddings (batch_size, seq_len, d_model)
        x = self.token_embedding(x)

        # Scale embeddings (as per original transformer paper)
        x = x * math.sqrt(self.d_model)

        # 2. Add positional encoding
        x = self.pos_encoding(x)

        # 3. Create causal mask
        mask = self.create_causal_mask(seq_len, device)

        # 4. Pass through transformer blocks
        for block in self.transformer_blocks:
            x = block(x, mask)

        # 5. Final normalization
        x = self.norm(x)

        # 6. Project to vocabulary size
        logits = self.lm_head(x)

        # 7. Calculate loss if targets provided
        loss = None
        if targets is not None:
            # Reshape for cross entropy: (batch_size * seq_len, vocab_size)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1  # Ignore padding tokens if any
            )

        return logits if targets is None else (logits, loss)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Generate new tokens autoregressively

        Args:
            idx: Starting token indices of shape (batch_size, seq_len)
            max_new_tokens: Number of new tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_k: If set, only sample from top k most likely tokens

        Returns:
            Generated sequence of shape (batch_size, seq_len + max_new_tokens)
        """
        for _ in range(max_new_tokens):
            # Crop context if it exceeds max_len
            idx_cond = idx if idx.size(1) <= self.max_len else idx[:, -self.max_len:]

            # Get predictions
            logits = self.forward(idx_cond)

            # Focus only on last time step
            logits = logits[:, -1, :] / temperature

            # Optional: crop to top k logits
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            # Apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1)

            # Sample from distribution
            idx_next = torch.multinomial(probs, num_samples=1)

            # Append to sequence
            idx = torch.cat([idx, idx_next], dim=1)

        return idx

    def count_parameters(self):
        """Return the number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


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
    Factory function to create a model with preset configuration

    Args:
        vocab_size: Size of vocabulary
        config: One of 'nano', 'tiny', 'small', 'medium'
        dropout: Dropout probability

    Returns:
        TransformerLM model
    """
    if config not in MODEL_CONFIGS:
        raise ValueError(f"Unknown config: {config}. Choose from {list(MODEL_CONFIGS.keys())}")

    params = MODEL_CONFIGS[config].copy()
    params['vocab_size'] = vocab_size
    params['dropout'] = dropout

    model = TransformerLM(**params)

    print(f"Created {config} model with {model.count_parameters():,} parameters")
    return model


if __name__ == "__main__":
    # Quick test of the model
    print("Testing Transformer Language Model...")

    vocab_size = 1000
    batch_size = 2
    seq_len = 32

    # Create a small test model
    model = create_model(vocab_size, config='nano')

    # Create random input
    x = torch.randint(0, vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, vocab_size, (batch_size, seq_len))

    # Forward pass
    logits, loss = model(x, targets)

    print(f"\nInput shape: {x.shape}")
    print(f"Output logits shape: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")

    # Test generation
    print("\nTesting generation...")
    start_tokens = torch.randint(0, vocab_size, (1, 10))
    generated = model.generate(start_tokens, max_new_tokens=20, temperature=1.0)
    print(f"Generated sequence shape: {generated.shape}")

    print("\n✓ Model test passed!")
