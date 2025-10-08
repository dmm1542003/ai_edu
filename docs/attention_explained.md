# Attention Mechanism: A Deep Dive

## Table of Contents
1. [Introduction](#introduction)
2. [The Intuition](#the-intuition)
3. [From RNNs to Attention](#from-rnns-to-attention)
4. [Self-Attention Step-by-Step](#self-attention-step-by-step)
5. [Multi-Head Attention](#multi-head-attention)
6. [Types of Attention](#types-of-attention)
7. [Attention Patterns](#attention-patterns)
8. [Computational Complexity](#computational-complexity)
9. [Optimizations](#optimizations)
10. [Practical Examples](#practical-examples)

---

## Introduction

**Attention** is the core mechanism that allows neural networks to focus on relevant parts of the input when processing or generating output. It revolutionized NLP by solving the information bottleneck problem in sequence-to-sequence models.

**Key Idea:** Instead of compressing entire input into a fixed-size vector, let the model dynamically focus on different parts based on what it needs.

---

## The Intuition

### Analogy: Reading Comprehension

Imagine answering: "What color is the sky in the text?"

Text: "The grass is green. The sky is blue. The ocean is vast."

**Human approach:**
1. Read the question: looking for **color** of **sky**
2. Scan text for word "sky"
3. Focus on context around "sky"
4. Extract "blue"

**Attention mechanism does the same:**
- **Query**: "What color is the sky?" (what we're looking for)
- **Keys**: ["grass", "green", "sky", "blue", "ocean", "vast"] (what's available)
- **Values**: The actual information stored at each position
- **Attention**: Focuses strongly on "sky" and "blue", weakly on others

### Simple Example

```
Sentence: "The cat sat on the mat"

When processing word "sat":
- High attention to: "cat" (subject), "on" (preposition)
- Medium attention to: "the", "mat"
- Low attention to: earlier "the"

This helps model understand "cat is the one sitting"
```

---

## From RNNs to Attention

### The Problem with RNNs

**Traditional Seq2Seq:**
```
Encoder RNN:
Input: "The cat sat on the mat"
        ↓  ↓  ↓  ↓  ↓  ↓  ↓
       [h1][h2][h3][h4][h5][h6] → Final hidden state: h6

Decoder RNN:
h6 → "Le" → "chat" → "s'est" → "assis" → ...
```

**Problem:** All information squeezed into final hidden state `h6`!
- Early words forgotten
- Long sentences = information loss
- Bottleneck at fixed-size vector

### Attention Solution

```
Encoder: Keeps ALL hidden states [h1, h2, h3, h4, h5, h6]

Decoder at each step:
- Looks at ALL encoder states
- Decides which ones are relevant
- Creates weighted combination

"Le"    → attend to [h1] (The)
"chat"  → attend to [h2] (cat)
"assis" → attend to [h3] (sat)
```

**Benefit:** Direct path to any input position, no information loss.

---

## Self-Attention Step-by-Step

### Overview

**Self-attention** means each word attends to all other words in the same sequence.

```
Input:  "The cat sat"
Each word looks at entire sequence to understand context
```

### Step 1: Create Query, Key, Value

For each word, create three vectors:

```python
# Input
x = [x1, x2, x3]  # word embeddings, shape: [seq_len, d_model]

# Weight matrices
W_q: [d_model, d_k]  # Query projection
W_k: [d_model, d_k]  # Key projection
W_v: [d_model, d_v]  # Value projection

# Create Q, K, V
Q = x @ W_q  # [seq_len, d_k]
K = x @ W_k  # [seq_len, d_k]
V = x @ W_v  # [seq_len, d_v]
```

**Concrete example:**
```
Input: ["The", "cat", "sat"]
d_model = 512, d_k = 64

For "cat":
  q_cat = embedding_cat @ W_q  # Query: "What am I looking for?"
  k_cat = embedding_cat @ W_k  # Key: "What do I represent?"
  v_cat = embedding_cat @ W_v  # Value: "What information do I have?"
```

### Step 2: Compute Attention Scores

Calculate similarity between each query and all keys:

```python
# Dot product between queries and keys
scores = Q @ K^T  # [seq_len, seq_len]

# Example:
#           "The"_k  "cat"_k  "sat"_k
# "The"_q  [  10      2        1    ]
# "cat"_q  [   3     15        8    ]
# "sat"_q  [   1      7       12    ]
```

**Interpretation:**
- scores[1, 1] = 15: "cat" query strongly matches "cat" key
- scores[1, 2] = 8: "cat" query moderately matches "sat" key
- scores[0, 1] = 2: "The" query weakly matches "cat" key

### Step 3: Scale Scores

Divide by √d_k to prevent large values:

```python
d_k = 64
scores = scores / math.sqrt(d_k)  # Divide by 8

# Why? Large dot products → saturated softmax → vanishing gradients
```

**Before scaling:**
```
scores = [10.0, 50.0, 100.0]
softmax = [0.000, 0.000, 1.000]  # Saturated!
```

**After scaling (d_k=64):**
```
scores = [1.25, 6.25, 12.5]
softmax = [0.001, 0.091, 0.908]  # Better gradients
```

### Step 4: Apply Causal Mask (Decoder Only)

For language modeling, prevent looking at future tokens:

```python
# Create mask
mask = [[0,  -∞,  -∞],
        [0,   0,  -∞],
        [0,   0,   0]]

scores = scores + mask

# Result:
#           "The"  "cat"  "sat"
# "The"    [  1.25  -∞    -∞  ]  → Can only see "The"
# "cat"    [  0.5   6.25  -∞  ]  → Can see "The", "cat"
# "sat"    [  0.2   1.0  12.5 ]  → Can see all
```

### Step 5: Apply Softmax

Convert scores to probabilities:

```python
attention_weights = softmax(scores)  # [seq_len, seq_len]

# For "cat" (row 1):
# Before: [0.5, 6.25, -∞]
# After:  [0.04, 0.96, 0.00]
#
# Interpretation: When processing "cat", pay 96% attention to "cat" itself,
#                 4% to "The", and 0% to future "sat"
```

### Step 6: Weight the Values

Compute weighted sum of value vectors:

```python
output = attention_weights @ V  # [seq_len, d_v]

# For "cat":
output_cat = 0.04 * v_The + 0.96 * v_cat + 0.00 * v_sat
#            └─small contribution    └─main contribution
```

### Complete Forward Pass

```python
def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Args:
        Q: [batch, seq_len, d_k]
        K: [batch, seq_len, d_k]
        V: [batch, seq_len, d_v]
        mask: [seq_len, seq_len] or None
    Returns:
        output: [batch, seq_len, d_v]
        attention_weights: [batch, seq_len, seq_len]
    """
    d_k = Q.size(-1)

    # Compute attention scores
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    # Apply mask (optional)
    if mask is not None:
        scores = scores + mask

    # Softmax to get attention weights
    attention_weights = F.softmax(scores, dim=-1)

    # Weighted sum of values
    output = torch.matmul(attention_weights, V)

    return output, attention_weights
```

---

## Multi-Head Attention

### Why Multiple Heads?

Single attention can only learn one type of relationship. Multiple heads learn different patterns:

**Example: "The cat sat on the mat"**

- **Head 1** (Syntactic): subject-verb relationships
  - "cat" → "sat" (subject-verb)
  - "sat" → "on" (verb-preposition)

- **Head 2** (Semantic): related concepts
  - "cat" → "mat" (cat sits on mat)
  - "mat" → "cat" (mat has cat on it)

- **Head 3** (Positional): nearby words
  - Each word → neighbors

- **Head 4** (Long-range): distant dependencies
  - First word → last word

### Implementation

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Projections for all heads (done in parallel)
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        batch_size, seq_len, d_model = x.shape

        # Project to Q, K, V: [batch, seq_len, d_model]
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # Split into multiple heads: [batch, seq_len, num_heads, d_k]
        Q = Q.view(batch_size, seq_len, self.num_heads, self.d_k)
        K = K.view(batch_size, seq_len, self.num_heads, self.d_k)
        V = V.view(batch_size, seq_len, self.num_heads, self.d_k)

        # Transpose to: [batch, num_heads, seq_len, d_k]
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        # Apply attention for all heads in parallel
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores + mask

        attn_weights = F.softmax(scores, dim=-1)
        context = torch.matmul(attn_weights, V)

        # Concatenate heads: [batch, seq_len, d_model]
        context = context.transpose(1, 2).contiguous()
        context = context.view(batch_size, seq_len, d_model)

        # Final projection
        output = self.W_o(context)

        return output
```

### Visualization

```
Input: [batch, seq_len, d_model]
          ↓
   Project to Q, K, V
          ↓
   [batch, seq_len, d_model=512]
          ↓
   Split into 8 heads
          ↓
   [batch, 8, seq_len, 64]
          ↓
    ┌─────┴─────┬─────────┬────────┐
Head 1      Head 2    Head 3  ...  Head 8
 [64]        [64]      [64]         [64]
    │          │          │           │
  Attn 1    Attn 2    Attn 3  ...  Attn 8
    │          │          │           │
    └─────┬────┴────┬─────┴──────────┘
          ↓
    Concatenate
          ↓
   [batch, seq_len, 512]
          ↓
   Final projection (W_o)
          ↓
   Output: [batch, seq_len, d_model]
```

---

## Types of Attention

### 1. Self-Attention (Intra-Attention)

Each position attends to all positions in the same sequence:

```
Input: "The cat sat"
Q, K, V all come from same input

Used in: GPT, BERT, all transformer models
```

### 2. Cross-Attention (Encoder-Decoder Attention)

Decoder attends to encoder output:

```
Encoder output: "The cat sat" → [h1, h2, h3]
Decoder input: "Le chat"

Q from decoder
K, V from encoder

Used in: Original transformer, T5, translation models
```

### 3. Causal (Masked) Self-Attention

Prevent attending to future positions:

```
"The cat sat on mat"

"The" can attend to: ["The"]
"cat" can attend to: ["The", "cat"]
"sat" can attend to: ["The", "cat", "sat"]

Used in: GPT, all autoregressive models
```

### 4. Bidirectional Self-Attention

Attend to all positions (past and future):

```
"The cat sat on mat"

Each word can attend to all words

Used in: BERT, encoder models
```

---

## Attention Patterns

Real attention patterns learned by models:

### Pattern 1: Previous Token Attention
```
Attention weights for "sat":
["The": 0.1, "cat": 0.7, "sat": 0.2]

→ Strong focus on immediately previous token
→ Captures sequential dependencies
```

### Pattern 2: Delimiter Attention
```
Text: "Q: What is AI? A: Artificial Intelligence"

When generating answer:
- High attention to "Q:", "?"
- Identifies question boundaries
```

### Pattern 3: Induction Heads
```
Text: "... John likes apples. Mary likes ..."

When predicting after "Mary likes":
- Attends to "John likes"
- Pattern: [Name] likes [Object]
- Predicts "bananas", "oranges", etc.
```

### Pattern 4: Skip-Trigram
```
Text: "The cat sat on the mat"

"mat" attends to:
- "the" (determiner-noun pattern)
- "on" (prepositional phrase)
- "cat" (subject of sentence)
```

### Pattern 5: Syntactic Heads
```
Sentence: "The quick brown fox jumps"

"fox" attends to:
- "The" (0.3) - determiner
- "quick" (0.2) - adjective
- "brown" (0.2) - adjective
- "fox" (0.3) - self

→ Captures noun phrase structure
```

---

## Computational Complexity

### Time Complexity

**Self-Attention:**
```
Q @ K^T → [seq_len, d_k] @ [d_k, seq_len] = O(seq_len² × d_k)
Attn @ V → [seq_len, seq_len] @ [seq_len, d_v] = O(seq_len² × d_v)

Total: O(seq_len² × d_model)
```

**Problem:** Quadratic in sequence length!

```
seq_len = 512:  512²  = 262K operations
seq_len = 2048: 2048² = 4.2M operations
seq_len = 8192: 8192² = 67M operations
```

### Memory Complexity

**Attention Matrix:** O(seq_len²)

```
batch_size = 8
num_heads = 8
seq_len = 2048

Attention matrix per head: 2048² = 4M values
Total: 8 × 8 × 4M = 256M values
At fp32: 256M × 4 bytes = 1GB just for attention!
```

---

## Optimizations

### 1. Flash Attention

**Idea:** Compute attention block-by-block, avoid materializing full matrix.

```python
# Standard: O(N²) memory
scores = Q @ K^T  # Store entire N×N matrix
attn = softmax(scores)
output = attn @ V

# Flash Attention: O(N) memory
# Process in blocks, never store full attention matrix
# 2-4x faster, much less memory
```

### 2. Sparse Attention

Only attend to subset of positions:

**Local Attention:**
```
Each position attends to k neighbors:
seq_len = 1024, k = 128
Complexity: O(seq_len × k) instead of O(seq_len²)
```

**Strided Attention:**
```
Attend to every n-th position:
Attend to: [0, 8, 16, 24, ...]
```

**Block Sparse:**
```
Divide into blocks, attend within block + few global positions
```

### 3. Linear Attention

Approximate attention in linear time:

```python
# Standard: O(N²)
scores = softmax(Q @ K^T)
output = scores @ V

# Linear: O(N)
Q' = φ(Q)  # Feature map
K' = φ(K)
output = Q' @ (K'^T @ V)  # Associativity trick!
```

### 4. Multi-Query Attention (MQA)

Share K, V across all heads:

```python
# Standard Multi-Head
Q: [num_heads, seq_len, d_k]
K: [num_heads, seq_len, d_k]  ← Separate for each head
V: [num_heads, seq_len, d_v]  ← Separate for each head

# Multi-Query
Q: [num_heads, seq_len, d_k]
K: [1, seq_len, d_k]  ← Shared across heads
V: [1, seq_len, d_v]  ← Shared across heads

Memory: 1/num_heads
Speed: ~2x faster inference
```

### 5. Grouped-Query Attention (GQA)

Middle ground between MHA and MQA:

```python
# num_heads = 8, num_kv_heads = 2
# Heads 0-3 share one K,V
# Heads 4-7 share another K,V

Better quality than MQA, faster than MHA
Used in: LLaMA-2
```

---

## Practical Examples

### Example 1: Understanding "it" Reference

```python
Text: "The cat sat on the mat because it was tired"

When processing "it":
attention_weights = {
    "The": 0.05,
    "cat": 0.70,  ← High attention!
    "sat": 0.10,
    "on": 0.02,
    "the": 0.03,
    "mat": 0.05,
    "because": 0.02,
    "it": 0.03
}

Model learns: "it" refers to "cat"
```

### Example 2: Long-Range Dependencies

```python
Text: "The keys that the children left on the table are missing"

When processing "are":
attention_weights = {
    "The": 0.05,
    "keys": 0.60,  ← Subject, far away!
    "that": 0.05,
    "children": 0.08,
    "left": 0.05,
    ...
    "are": 0.10
}

Model learns: "are" agrees with "keys", not "table"
```

### Example 3: Code Understanding

```python
code = """
def calculate_total(items):
    total = 0
    for item in items:
        total += item.price
    return total
"""

When processing "total" in "return total":
attention_weights = {
    "def": 0.02,
    "calculate_total": 0.08,
    "total": 0.50,  ← Variable definition
    "=": 0.05,
    "0": 0.10,
    ...
    "return": 0.15,
    "total": 0.10
}

Model understands variable scope and references
```

---

## Visualizing Attention

### Using Attention Weights

```python
import matplotlib.pyplot as plt
import seaborn as sns

def plot_attention(attention_weights, tokens):
    """
    attention_weights: [seq_len, seq_len]
    tokens: list of strings
    """
    plt.figure(figsize=(10, 10))
    sns.heatmap(
        attention_weights,
        xticklabels=tokens,
        yticklabels=tokens,
        cmap='viridis',
        cbar_kws={'label': 'Attention Weight'}
    )
    plt.xlabel('Keys')
    plt.ylabel('Queries')
    plt.title('Attention Pattern')
    plt.show()
```

### Interpreting Attention

**Dark diagonal:** Each token attends to itself
**Horizontal lines:** Token attends uniformly (uncertain)
**Vertical lines:** Many tokens attend to same position (important token)
**Diagonal stripes:** Attend to neighboring tokens
**Block patterns:** Phrase-level attention

---

## Common Issues & Solutions

### Issue 1: Uniform Attention

```
All attention weights ≈ 1/seq_len

Causes:
- Poor initialization
- Learning rate too low
- Model hasn't converged

Solution: Train longer, check hyperparameters
```

### Issue 2: Attention Collapse

```
One token gets all attention

Causes:
- Learning rate too high
- Numerical instability

Solution: Gradient clipping, better initialization
```

### Issue 3: Memory OOM

```
Out of memory during attention computation

Solutions:
- Reduce batch size
- Reduce sequence length
- Use Flash Attention
- Gradient checkpointing
```

---

## Key Takeaways

1. **Attention = Learned Weighted Average**
   - Not magic, just dot products + softmax

2. **Q, K, V are Different Views**
   - Q: what to look for
   - K: what is available
   - V: what to return

3. **Multi-Head = Multiple Patterns**
   - Each head specializes

4. **Complexity is O(N²)**
   - Main bottleneck for long sequences

5. **Attention is Interpretable**
   - Can visualize what model focuses on

---

## Further Reading

1. [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Original paper
2. [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) - Visual guide
3. [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/) - Deep analysis

---

## Exercises

1. **Implement from scratch:** Code attention without frameworks
2. **Visualize patterns:** Load pre-trained model, plot attention
3. **Modify attention:** Try linear attention, local attention
4. **Analyze failure cases:** Find examples where attention fails

---

**Next:** See [Training Guide](training_guide.md) for practical training tips!
