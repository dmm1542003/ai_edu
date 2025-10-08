"""
Minimal NanoGPT Implementation (~200 lines)
===========================================

A simplified, compact transformer that demonstrates core concepts
without overwhelming detail. Based on Andrej Karpathy's nanoGPT.

This is perfect for:
- Understanding the essential components
- Quick experimentation
- Learning the minimal viable transformer

What's simplified:
- Combined components into single file
- Fewer configuration options
- Simpler training loop
- No separate tokenizer class

What's preserved:
- Full transformer architecture
- Multi-head attention
- Positional embeddings
- Autoregressive generation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class Head(nn.Module):
    """Single attention head"""

    def __init__(self, d_model, head_size, max_len, dropout=0.1):
        super().__init__()
        self.key = nn.Linear(d_model, head_size, bias=False)
        self.query = nn.Linear(d_model, head_size, bias=False)
        self.value = nn.Linear(d_model, head_size, bias=False)
        self.dropout = nn.Dropout(dropout)
        # Causal mask (lower triangular)
        self.register_buffer('mask', torch.tril(torch.ones(max_len, max_len)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)
        v = self.value(x)  # (B, T, head_size)

        # Attention scores
        scores = q @ k.transpose(-2, -1) * (C ** -0.5)  # (B, T, T)
        scores = scores.masked_fill(self.mask[:T, :T] == 0, float('-inf'))
        scores = F.softmax(scores, dim=-1)
        scores = self.dropout(scores)

        # Weighted sum of values
        return scores @ v  # (B, T, head_size)


class MultiHeadAttention(nn.Module):
    """Multiple attention heads in parallel"""

    def __init__(self, d_model, num_heads, max_len, dropout=0.1):
        super().__init__()
        head_size = d_model // num_heads
        self.heads = nn.ModuleList([
            Head(d_model, head_size, max_len, dropout)
            for _ in range(num_heads)
        ])
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.proj(out)
        return self.dropout(out)


class FeedForward(nn.Module):
    """Simple feed-forward network"""

    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.ReLU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Transformer block: attention + feed-forward"""

    def __init__(self, d_model, num_heads, max_len, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, num_heads, max_len, dropout)
        self.ffwd = FeedForward(d_model, dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x):
        # Pre-norm architecture with residual connections
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class NanoGPT(nn.Module):
    """Minimal GPT model"""

    def __init__(self, vocab_size, d_model=128, num_heads=4, num_layers=4,
                 max_len=256, dropout=0.1):
        super().__init__()
        self.max_len = max_len

        # Embeddings
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)

        # Transformer blocks
        self.blocks = nn.Sequential(*[
            Block(d_model, num_heads, max_len, dropout)
            for _ in range(num_layers)
        ])

        # Output
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # Embeddings
        tok_emb = self.token_emb(idx)  # (B, T, d_model)
        pos_emb = self.pos_emb(torch.arange(T, device=idx.device))  # (T, d_model)
        x = tok_emb + pos_emb  # (B, T, d_model)

        # Transformer blocks
        x = self.blocks(x)
        x = self.ln_f(x)

        # Output
        logits = self.lm_head(x)  # (B, T, vocab_size)

        # Loss
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        """Generate new tokens"""
        for _ in range(max_new_tokens):
            # Crop context if needed
            idx_cond = idx if idx.size(1) <= self.max_len else idx[:, -self.max_len:]

            # Get predictions
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature

            # Sample
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)

            # Append
            idx = torch.cat([idx, idx_next], dim=1)

        return idx


# ==============================================================================
# Training Functions
# ==============================================================================

def get_batch(data, block_size, batch_size, device):
    """Get a random batch of data"""
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i+block_size]) for i in ix])
    y = torch.stack([torch.from_numpy(data[i+1:i+block_size+1]) for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, data, block_size, batch_size, device, eval_iters=20):
    """Estimate average loss"""
    model.eval()
    losses = []
    for _ in range(eval_iters):
        X, Y = get_batch(data, block_size, batch_size, device)
        _, loss = model(X, Y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


# ==============================================================================
# Main Training Script
# ==============================================================================

def main():
    # Config
    batch_size = 64
    block_size = 128
    max_iters = 5000
    eval_interval = 500
    learning_rate = 3e-4
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Model params
    d_model = 128
    num_heads = 4
    num_layers = 4
    dropout = 0.1

    print(f"Using device: {device}")

    # Load data
    print("Loading Shakespeare dataset...")
    import urllib.request
    from pathlib import Path

    data_path = Path("shakespeare.txt")
    if not data_path.exists():
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        urllib.request.urlretrieve(url, data_path)

    with open(data_path, 'r') as f:
        text = f.read()

    # Simple character tokenizer
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: ''.join([itos[i] for i in l])

    print(f"Vocabulary size: {vocab_size}")

    # Encode data
    import numpy as np
    data = np.array(encode(text), dtype=np.int64)
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]

    # Create model
    model = NanoGPT(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        max_len=block_size,
        dropout=dropout
    ).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # Training loop
    print("\nTraining...")
    for iter in range(max_iters):
        # Evaluate
        if iter % eval_interval == 0 or iter == max_iters - 1:
            train_loss = estimate_loss(model, train_data, block_size, batch_size, device)
            val_loss = estimate_loss(model, val_data, block_size, batch_size, device)
            print(f"Step {iter}: train loss {train_loss:.4f}, val loss {val_loss:.4f}")

            # Generate sample
            if iter % (eval_interval * 2) == 0:
                context = torch.zeros((1, 1), dtype=torch.long, device=device)
                sample = model.generate(context, max_new_tokens=100, temperature=0.8)[0].tolist()
                print(f"\nSample: {decode(sample)}\n")

        # Training step
        xb, yb = get_batch(train_data, block_size, batch_size, device)
        _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # Save model
    print("\nSaving model...")
    torch.save({
        'model': model.state_dict(),
        'vocab_size': vocab_size,
        'stoi': stoi,
        'itos': itos,
    }, 'nanogpt_model.pt')

    print("Done! Generate text with:")
    print("  python generate.py")


if __name__ == "__main__":
    main()
