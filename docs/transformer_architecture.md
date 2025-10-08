# Transformer Architecture: A Complete Guide

## Table of Contents
1. [Introduction](#introduction)
2. [High-Level Architecture](#high-level-architecture)
3. [Core Components](#core-components)
4. [Mathematical Foundations](#mathematical-foundations)
5. [Implementation Details](#implementation-details)
6. [Training & Inference](#training--inference)
7. [Variants & Evolution](#variants--evolution)

---

## Introduction

The Transformer architecture, introduced in the 2017 paper "Attention Is All You Need" by Vaswani et al., revolutionized natural language processing and deep learning. Unlike previous sequence models that relied on recurrence (RNNs/LSTMs), transformers process entire sequences in parallel using self-attention mechanisms.

### Why Transformers?

**Problems with RNNs/LSTMs:**
- Sequential processing (can't parallelize)
- Vanishing/exploding gradients over long sequences
- Difficulty capturing long-range dependencies
- Slow training on modern GPUs

**Transformer Advantages:**
- Full parallelization across sequence
- Direct connections between all positions
- Better capture of long-range dependencies
- Scales efficiently with compute

---

## High-Level Architecture

### Original Transformer (Encoder-Decoder)

```
Input Text → Tokenization → Embedding → Positional Encoding
                                               ↓
                                    ┌──────────────────┐
                                    │  Encoder Stack   │
                                    │  (N layers)      │
                                    └──────────────────┘
                                               ↓
                                    ┌──────────────────┐
                                    │  Decoder Stack   │
                                    │  (N layers)      │
                                    └──────────────────┘
                                               ↓
                                    Linear + Softmax
                                               ↓
                                        Output Tokens
```

### Decoder-Only (GPT-style)

Most modern LLMs use decoder-only architecture:

```
Input Text → Tokenization → Embedding + Positional Encoding
                                               ↓
                                    ┌──────────────────┐
                                    │ Transformer Block│
                                    │  - Self Attention│
                                    │  - Feed Forward  │
                                    └──────────────────┘
                                               ↓
                                    ┌──────────────────┐
                                    │ Transformer Block│
                                    │  (repeated N×)   │
                                    └──────────────────┘
                                               ↓
                                    Layer Norm + Linear
                                               ↓
                                          Vocabulary
                                          Logits
```

This repository focuses on **decoder-only** models, which are used by GPT, LLaMA, and most modern LLMs.

---

## Core Components

### 1. Token Embeddings

Convert discrete tokens to continuous vectors:

```python
# Token ID → Dense vector
vocab_size = 50,000
d_model = 512

embedding = nn.Embedding(vocab_size, d_model)
x = embedding(token_ids)  # Shape: [batch, seq_len, d_model]
```

**Why embeddings?**
- Neural networks need continuous inputs
- Similar words have similar vectors
- Learned during training

### 2. Positional Encoding

Inject sequence order information:

**Sinusoidal (original paper):**
```python
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

**Learned (modern):**
```python
position_embedding = nn.Embedding(max_len, d_model)
x = token_embedding + position_embedding
```

**Why positional encoding?**
- Self-attention is permutation-invariant
- Need to distinguish position 1 from position 100
- Allows model to use sequence order

### 3. Self-Attention

The core innovation. Allows each position to "attend" to all other positions.

#### Single-Head Attention

```
Input: x  [batch, seq_len, d_model]

1. Project to Query, Key, Value:
   Q = x @ W_q  [batch, seq_len, d_k]
   K = x @ W_k  [batch, seq_len, d_k]
   V = x @ W_v  [batch, seq_len, d_v]

2. Compute attention scores:
   scores = Q @ K^T / √d_k  [batch, seq_len, seq_len]

3. Apply causal mask (decoder-only):
   scores = mask_future(scores)

4. Softmax to get attention weights:
   attn = softmax(scores)  [batch, seq_len, seq_len]

5. Weight values:
   output = attn @ V  [batch, seq_len, d_v]
```

**Intuition:**
- **Query**: "What am I looking for?"
- **Key**: "What do I contain?"
- **Value**: "What information do I provide?"

Attention score between position i and j:
```
score[i][j] = similarity(Q[i], K[j])
            = how much position i should attend to position j
```

#### Multi-Head Attention

Run multiple attention mechanisms in parallel:

```python
class MultiHeadAttention:
    def __init__(self, d_model, num_heads):
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Separate projections for each head
        self.W_q = Linear(d_model, d_model)
        self.W_k = Linear(d_model, d_model)
        self.W_v = Linear(d_model, d_model)
        self.W_o = Linear(d_model, d_model)

    def forward(self, x):
        batch_size, seq_len, d_model = x.shape

        # Project and split into heads
        Q = self.W_q(x).view(batch_size, seq_len, self.num_heads, self.d_k)
        K = self.W_k(x).view(batch_size, seq_len, self.num_heads, self.d_k)
        V = self.W_v(x).view(batch_size, seq_len, self.num_heads, self.d_k)

        # Transpose to [batch, num_heads, seq_len, d_k]
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        # Scaled dot-product attention
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)
        scores = apply_causal_mask(scores)
        attn = softmax(scores)
        context = attn @ V

        # Concatenate heads
        context = context.transpose(1, 2).contiguous()
        context = context.view(batch_size, seq_len, d_model)

        # Final projection
        return self.W_o(context)
```

**Why multiple heads?**
- Different heads learn different patterns
- Head 1: syntactic relationships
- Head 2: semantic similarity
- Head 3: positional patterns
- etc.

### 4. Feed-Forward Network

Simple 2-layer MLP applied independently to each position:

```python
class FeedForward:
    def __init__(self, d_model, d_ff):
        self.linear1 = Linear(d_model, d_ff)
        self.linear2 = Linear(d_ff, d_model)
        self.activation = GELU()

    def forward(self, x):
        # [batch, seq_len, d_model] → [batch, seq_len, d_ff]
        x = self.linear1(x)
        x = self.activation(x)
        # [batch, seq_len, d_ff] → [batch, seq_len, d_model]
        x = self.linear2(x)
        return x
```

**Typical ratio:** `d_ff = 4 × d_model`

**Why feed-forward?**
- Adds non-linearity and capacity
- Position-wise transformation
- Provides "thinking time" after attention

### 5. Layer Normalization

Stabilizes training by normalizing activations:

```python
class LayerNorm:
    def __init__(self, d_model, eps=1e-5):
        self.gamma = Parameter(torch.ones(d_model))
        self.beta = Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x):
        # Normalize across feature dimension
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)

        # Normalize and scale/shift
        x_norm = (x - mean) / (std + self.eps)
        return self.gamma * x_norm + self.beta
```

**Modern practice:** Pre-norm (normalize before sub-layers)

### 6. Residual Connections

Skip connections that help gradient flow:

```python
# Original (post-norm)
x = LayerNorm(x + SelfAttention(x))
x = LayerNorm(x + FeedForward(x))

# Modern (pre-norm)
x = x + SelfAttention(LayerNorm(x))
x = x + FeedForward(LayerNorm(x))
```

**Why residuals?**
- Prevent vanishing gradients
- Allow training very deep networks
- Provide "gradient highway"

---

## Mathematical Foundations

### Attention Computation

**Scaled Dot-Product Attention:**

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

**Why scale by √d_k?**
- Dot products grow large with dimension
- Large values → saturated softmax
- Scaling keeps gradients healthy

### Softmax

Converts scores to probability distribution:

$$\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}}$$

Properties:
- Output sums to 1
- Differentiable
- Emphasizes large values

### Cross-Entropy Loss

For language modeling:

$$L = -\frac{1}{N}\sum_{i=1}^{N} \log P(y_i | x_{<i})$$

Where:
- N = number of tokens
- y_i = target token at position i
- x_{<i} = all previous tokens

---

## Implementation Details

### Complete Transformer Block

```python
class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = FeedForward(d_model, d_ff)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Multi-head attention with residual
        attn_out = self.attention(self.norm1(x), mask)
        x = x + self.dropout(attn_out)

        # Feed-forward with residual
        ff_out = self.feed_forward(self.norm2(x))
        x = x + self.dropout(ff_out)

        return x
```

### Full Model

```python
class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model, num_layers, num_heads, d_ff, max_len):
        super().__init__()

        # Embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_len, d_model)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff)
            for _ in range(num_layers)
        ])

        # Output
        self.norm = LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Tie embeddings (weight sharing)
        self.lm_head.weight = self.token_embedding.weight

    def forward(self, x):
        batch_size, seq_len = x.shape

        # Create embeddings
        positions = torch.arange(seq_len, device=x.device)
        x = self.token_embedding(x) + self.position_embedding(positions)

        # Apply transformer blocks
        for block in self.blocks:
            x = block(x)

        # Project to vocabulary
        x = self.norm(x)
        logits = self.lm_head(x)

        return logits
```

### Causal Masking

Prevent attention to future tokens:

```python
def create_causal_mask(seq_len):
    # Lower triangular matrix
    mask = torch.tril(torch.ones(seq_len, seq_len))
    # Convert to attention mask (0 = attend, -inf = ignore)
    mask = mask.masked_fill(mask == 0, float('-inf'))
    mask = mask.masked_fill(mask == 1, 0.0)
    return mask
```

---

## Training & Inference

### Training Loop

```python
def train_step(model, batch, optimizer):
    # Forward pass
    x, y = batch
    logits = model(x)  # [batch, seq_len, vocab_size]

    # Compute loss
    loss = F.cross_entropy(
        logits.view(-1, vocab_size),
        y.view(-1)
    )

    # Backward pass
    optimizer.zero_grad()
    loss.backward()

    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    optimizer.step()

    return loss.item()
```

### Autoregressive Generation

Generate one token at a time:

```python
@torch.no_grad()
def generate(model, prompt, max_new_tokens, temperature=1.0):
    model.eval()

    for _ in range(max_new_tokens):
        # Get predictions for current sequence
        logits = model(prompt)  # [batch, seq_len, vocab_size]

        # Focus on last position
        logits = logits[:, -1, :] / temperature

        # Sample next token
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        # Append to sequence
        prompt = torch.cat([prompt, next_token], dim=1)

    return prompt
```

### Sampling Strategies

**Temperature Sampling:**
```python
logits = logits / temperature
probs = softmax(logits)
next_token = sample(probs)
```
- temperature < 1: More focused
- temperature > 1: More random

**Top-K Sampling:**
```python
top_k_values, top_k_indices = torch.topk(logits, k=50)
filtered_logits = torch.full_like(logits, float('-inf'))
filtered_logits.scatter_(1, top_k_indices, top_k_values)
```

**Top-P (Nucleus) Sampling:**
```python
sorted_probs, sorted_indices = torch.sort(probs, descending=True)
cumsum = torch.cumsum(sorted_probs, dim=-1)
mask = cumsum <= p
# Sample from filtered distribution
```

---

## Variants & Evolution

### GPT (Decoder-Only)

- Uses only decoder stack
- Causal (left-to-right) attention
- Trained on next-token prediction
- Examples: GPT-2, GPT-3, GPT-4

### BERT (Encoder-Only)

- Uses only encoder stack
- Bidirectional attention
- Trained on masked language modeling
- Good for understanding tasks

### T5 (Encoder-Decoder)

- Full original architecture
- Flexible for various tasks
- Text-to-text framework

### Modern Improvements

**Rotary Position Embeddings (RoPE):**
- Used in LLaMA, GPT-NeoX
- Better extrapolation to longer sequences

**Group Query Attention (GQA):**
- Fewer KV heads than Q heads
- Faster inference

**Flash Attention:**
- Optimized attention computation
- Lower memory usage

**Mixture of Experts (MoE):**
- Multiple feed-forward networks
- Route tokens to specialized experts

---

## Scaling Laws

Relationship between performance and resources:

**Compute (C), Parameters (N), Data (D):**
```
Loss ∝ N^(-α) for fixed C
Loss ∝ D^(-β) for fixed N
Loss ∝ C^(-γ) for optimal N, D
```

**Chinchilla Scaling:**
- Optimal ratio: 20 tokens per parameter
- 70B model → train on 1.4T tokens

---

## Common Hyperparameters

| Model | Layers | d_model | Heads | d_ff | Params |
|-------|--------|---------|-------|------|--------|
| GPT-2 Small | 12 | 768 | 12 | 3072 | 117M |
| GPT-2 Medium | 24 | 1024 | 16 | 4096 | 345M |
| GPT-2 Large | 36 | 1280 | 20 | 5120 | 762M |
| GPT-3 | 96 | 12288 | 96 | 49152 | 175B |
| LLaMA-7B | 32 | 4096 | 32 | 11008 | 7B |

---

## Key Takeaways

1. **Self-Attention**: Core mechanism, allows global context
2. **Parallelization**: Process entire sequence at once
3. **Residuals + LayerNorm**: Enable deep networks
4. **Position Encoding**: Inject sequence order
5. **Autoregressive**: Generate one token at a time
6. **Scaling**: More parameters + data = better performance

---

## References

1. Vaswani et al. (2017) - "Attention Is All You Need"
2. Radford et al. (2018) - "Improving Language Understanding by Generative Pre-Training" (GPT)
3. Brown et al. (2020) - "Language Models are Few-Shot Learners" (GPT-3)
4. Touvron et al. (2023) - "LLaMA: Open and Efficient Foundation Language Models"

---

## Next Steps

- Read [Attention Explained](attention_explained.md) for deeper dive into attention
- See [Training Guide](training_guide.md) for practical training tips
- Try implementations in `python/` and `cpp/` directories

