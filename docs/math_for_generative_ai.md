# Mathematics for Generative AI: Beginner to Advanced

## Table of Contents
1. [Foundation: Linear Algebra](#foundation-linear-algebra)
2. [Foundation: Calculus](#foundation-calculus)
3. [Foundation: Probability & Statistics](#foundation-probability--statistics)
4. [Neural Network Fundamentals](#neural-network-fundamentals)
5. [Deep Learning Mathematics](#deep-learning-mathematics)
6. [Transformer & Attention Math](#transformer--attention-math)
7. [Advanced Generative Models](#advanced-generative-models)
8. [Practical Implementation](#practical-implementation)

---

## Foundation: Linear Algebra

### Scalars, Vectors, Matrices, and Tensors

**Scalar**: Single number
```
x = 5
temperature = 0.7
```

**Vector**: 1D array of numbers
```
v = [1, 2, 3]
word_embedding = [0.2, -0.5, 0.8, ..., 0.3]  # 768-dimensional
```

**Matrix**: 2D array of numbers
```
M = [[1, 2, 3],
     [4, 5, 6]]

Weight matrix W: [d_out, d_in]
```

**Tensor**: N-dimensional array
```
# 3D tensor: [batch_size, seq_len, d_model]
batch_embeddings = [
    [[0.1, 0.2], [0.3, 0.4]],  # Sequence 1
    [[0.5, 0.6], [0.7, 0.8]]   # Sequence 2
]
```

### Vector Operations

**Addition:**
```
a = [1, 2, 3]
b = [4, 5, 6]
a + b = [5, 7, 9]
```

**Scalar multiplication:**
```
c = 2
v = [1, 2, 3]
c * v = [2, 4, 6]
```

**Dot product** (inner product):
```
a = [1, 2, 3]
b = [4, 5, 6]

a · b = 1×4 + 2×5 + 3×6 = 4 + 10 + 18 = 32

General formula:
a · b = Σ(aᵢ × bᵢ)
```

**Key property:** Dot product measures similarity
```
a · b = ||a|| ||b|| cos(θ)

If vectors point same direction: cos(0°) = 1 → large positive
If perpendicular: cos(90°) = 0 → zero
If opposite: cos(180°) = -1 → large negative
```

**Application in AI:** This is how attention scores are computed!
```python
query = [0.5, 0.2, 0.8]
key   = [0.4, 0.3, 0.7]

attention_score = query · key = 0.5×0.4 + 0.2×0.3 + 0.8×0.7 = 0.82
```

### Matrix Operations

**Matrix multiplication:**
```
A: [m × n] matrix
B: [n × p] matrix
C = A @ B: [m × p] matrix

Cᵢⱼ = Σₖ Aᵢₖ × Bₖⱼ

Example:
A = [[1, 2],      B = [[5, 6],
     [3, 4]]           [7, 8]]

C = A @ B = [[1×5+2×7, 1×6+2×8],     = [[19, 22],
             [3×5+4×7, 3×6+4×8]]        [43, 50]]
```

**Application in neural networks:**
```python
# Linear layer
x: [batch, d_in]
W: [d_out, d_in]
b: [d_out]

y = x @ W.T + b  # [batch, d_out]

Example:
x = [[0.5, 0.3]]  # [1, 2]
W = [[0.1, 0.2],
     [0.3, 0.4],
     [0.5, 0.6]]   # [3, 2]

y = x @ W.T = [[0.5, 0.3]] @ [[0.1, 0.3, 0.5],
                               [0.2, 0.4, 0.6]]
            = [[0.11, 0.27, 0.43]]  # [1, 3]
```

**Transpose:**
```
A = [[1, 2, 3],
     [4, 5, 6]]

A.T = [[1, 4],
       [2, 5],
       [3, 6]]

Property: (AB).T = B.T @ A.T
```

### Norms

**L2 norm** (Euclidean length):
```
v = [3, 4]
||v||₂ = √(3² + 4²) = √25 = 5

General: ||v||₂ = √(Σ vᵢ²)
```

**L1 norm** (Manhattan distance):
```
v = [3, 4]
||v||₁ = |3| + |4| = 7

General: ||v||₁ = Σ |vᵢ|
```

**Application in AI:**
- **L2 norm** for weight decay (L2 regularization)
- **L1 norm** for sparse regularization
- **Gradient norm** for gradient clipping

```python
# Gradient clipping
grad_norm = torch.sqrt(sum(p.grad.norm()**2 for p in model.parameters()))
if grad_norm > max_norm:
    for p in model.parameters():
        p.grad = p.grad * (max_norm / grad_norm)
```

---

## Foundation: Calculus

### Derivatives

**Definition:** Rate of change

```
f(x) = x²

f'(x) = df/dx = lim[h→0] (f(x+h) - f(x))/h = 2x
```

**Common derivatives:**
```
f(x)     | f'(x)
---------|----------
x²       | 2x
x³       | 3x²
xⁿ       | n×xⁿ⁻¹
eˣ       | eˣ
ln(x)    | 1/x
sin(x)   | cos(x)
cos(x)   | -sin(x)
```

**Chain rule** (CRITICAL for backpropagation):
```
If y = f(g(x)), then:

dy/dx = df/dg × dg/dx

Example:
y = (2x + 3)²

Let u = 2x + 3, so y = u²

dy/dx = dy/du × du/dx = 2u × 2 = 2(2x + 3) × 2 = 8x + 12
```

### Partial Derivatives

For functions of multiple variables:

```
f(x, y) = x²y + y³

∂f/∂x = 2xy  (treat y as constant)
∂f/∂y = x² + 3y²  (treat x as constant)
```

**Gradient:** Vector of all partial derivatives

```
f(x, y, z) = x² + 2y² + 3z²

∇f = [∂f/∂x, ∂f/∂y, ∂f/∂z] = [2x, 4y, 6z]
```

**Key property:** Gradient points in direction of steepest increase

```
To minimize f: move in direction of -∇f (gradient descent!)
```

### Gradient Descent

**Goal:** Minimize loss function L(θ)

**Algorithm:**
```
1. Start with random θ₀
2. Compute gradient: ∇L(θ)
3. Update: θ_new = θ - α × ∇L(θ)
4. Repeat until convergence

α is learning rate (step size)
```

**Example:**
```
L(w) = (w - 5)²  # Want to find w that minimizes L

∇L(w) = 2(w - 5)

Start: w = 0, α = 0.1

Step 1: w₁ = 0 - 0.1 × 2(0-5) = 0 + 1 = 1
Step 2: w₂ = 1 - 0.1 × 2(1-5) = 1 + 0.8 = 1.8
Step 3: w₃ = 1.8 - 0.1 × 2(1.8-5) = 1.8 + 0.64 = 2.44
...
Eventually: w → 5 (minimum)
```

### Backpropagation Math

**Simple example:**
```
Network: x → w₁ → ReLU → w₂ → output → loss

Forward pass:
x = 2
h = w₁ × x = 0.5 × 2 = 1
a = ReLU(h) = max(0, 1) = 1
y = w₂ × a = 0.3 × 1 = 0.3
L = (y - target)² = (0.3 - 1)² = 0.49

Backward pass (chain rule):
∂L/∂y = 2(y - target) = 2(0.3 - 1) = -1.4

∂L/∂w₂ = ∂L/∂y × ∂y/∂w₂ = -1.4 × a = -1.4 × 1 = -1.4

∂L/∂a = ∂L/∂y × ∂y/∂a = -1.4 × w₂ = -1.4 × 0.3 = -0.42

∂L/∂h = ∂L/∂a × ∂a/∂h = -0.42 × ReLU'(h) = -0.42 × 1 = -0.42

∂L/∂w₁ = ∂L/∂h × ∂h/∂w₁ = -0.42 × x = -0.42 × 2 = -0.84

Update weights:
w₁_new = w₁ - α × ∂L/∂w₁ = 0.5 - 0.1 × (-0.84) = 0.584
w₂_new = w₂ - α × ∂L/∂w₂ = 0.3 - 0.1 × (-1.4) = 0.44
```

---

## Foundation: Probability & Statistics

### Probability Basics

**Probability:** Measure of likelihood (0 to 1)

```
P(event) ∈ [0, 1]

P(A) = 0: impossible
P(A) = 1: certain
P(A) = 0.5: equally likely

Properties:
P(not A) = 1 - P(A)
P(A or B) = P(A) + P(B) - P(A and B)
```

**Conditional probability:**
```
P(A | B) = P(A and B) / P(B)

"Probability of A given B"
```

**Independence:**
```
A and B are independent if:
P(A and B) = P(A) × P(B)
```

### Probability Distributions

**Discrete: Categorical distribution**
```
Language model output:
P("cat") = 0.4
P("dog") = 0.3
P("bird") = 0.2
P("fish") = 0.1

Sum = 1.0 (probabilities must sum to 1)
```

**Continuous: Normal (Gaussian) distribution**
```
N(μ, σ²)

μ: mean (center)
σ²: variance (spread)
σ: standard deviation

PDF: p(x) = (1/√(2πσ²)) × e^(-(x-μ)²/(2σ²))

Properties:
68% of data within μ ± σ
95% within μ ± 2σ
99.7% within μ ± 3σ
```

**Application in AI:**
- Weight initialization: sample from N(0, σ²)
- VAE latent space: model as Gaussian
- Noise in dropout: random zeroing

### Expectation and Variance

**Expectation** (mean):
```
E[X] = Σ x × P(x)  (discrete)
E[X] = ∫ x × p(x) dx  (continuous)

Example:
Dice roll: E[X] = 1×(1/6) + 2×(1/6) + ... + 6×(1/6) = 3.5
```

**Variance:**
```
Var(X) = E[(X - E[X])²] = E[X²] - (E[X])²

Measures spread around mean
```

**Standard deviation:**
```
σ = √Var(X)
```

### Information Theory

**Entropy** (uncertainty):
```
H(X) = -Σ P(x) log₂ P(x)

High entropy = high uncertainty
Low entropy = low uncertainty

Example 1 (fair coin):
P(H) = 0.5, P(T) = 0.5
H = -(0.5 log 0.5 + 0.5 log 0.5) = 1 bit

Example 2 (biased coin):
P(H) = 0.9, P(T) = 0.1
H = -(0.9 log 0.9 + 0.1 log 0.1) = 0.47 bits
```

**Cross-entropy** (difference between distributions):
```
H(P, Q) = -Σ P(x) log Q(x)

P: true distribution
Q: predicted distribution

Used as loss function in classification!
```

**KL Divergence** (distance between distributions):
```
D_KL(P || Q) = Σ P(x) log(P(x) / Q(x))

Properties:
- Always ≥ 0
- = 0 if P = Q
- Not symmetric: D_KL(P||Q) ≠ D_KL(Q||P)

Relationship:
D_KL(P || Q) = H(P, Q) - H(P)
```

---

## Neural Network Fundamentals

### Activation Functions

**Why needed:** Introduce non-linearity

Without activation: neural network = linear regression

**ReLU** (Rectified Linear Unit):
```
f(x) = max(0, x)

f(x) = { x  if x > 0
       { 0  if x ≤ 0

Derivative:
f'(x) = { 1  if x > 0
        { 0  if x ≤ 0

Pros: Simple, fast, works well
Cons: "Dying ReLU" (neurons stuck at 0)
```

**Sigmoid:**
```
σ(x) = 1 / (1 + e^(-x))

Output range: (0, 1)

Derivative:
σ'(x) = σ(x) × (1 - σ(x))

Used for: Binary classification, gates in LSTM

Cons: Vanishing gradients for large |x|
```

**Tanh:**
```
tanh(x) = (e^x - e^(-x)) / (e^x + e^(-x))

Output range: (-1, 1)

Derivative:
tanh'(x) = 1 - tanh²(x)

Pros: Zero-centered (better than sigmoid)
Cons: Still vanishing gradients
```

**Softmax** (for multi-class):
```
For vector z = [z₁, z₂, ..., zₙ]:

softmax(z)ᵢ = e^(zᵢ) / Σⱼ e^(zⱼ)

Properties:
- All outputs in (0, 1)
- Outputs sum to 1 (probability distribution)

Example:
z = [1.0, 2.0, 3.0]
e^z = [2.72, 7.39, 20.09]
sum = 30.19

softmax(z) = [0.09, 0.24, 0.67]
```

**GELU** (Gaussian Error Linear Unit):
```
GELU(x) = x × Φ(x)

where Φ(x) is CDF of standard normal

Approximation:
GELU(x) ≈ 0.5x(1 + tanh(√(2/π)(x + 0.044715x³)))

Used in: GPT, BERT (state-of-the-art models)

Pros: Smooth, non-monotonic, performs well
```

### Loss Functions

**Mean Squared Error (MSE)** - Regression:
```
L = (1/n) Σ (yᵢ - ŷᵢ)²

y: true value
ŷ: predicted value

Derivative:
∂L/∂ŷᵢ = 2(ŷᵢ - yᵢ) / n
```

**Binary Cross-Entropy** - Binary classification:
```
L = -(1/n) Σ [yᵢ log(ŷᵢ) + (1-yᵢ) log(1-ŷᵢ)]

y ∈ {0, 1}: true label
ŷ ∈ (0, 1): predicted probability

Example:
y = 1 (true class is positive)
ŷ = 0.9 (model predicts 90% positive)
L = -(1 × log(0.9) + 0 × log(0.1)) = -log(0.9) = 0.105

ŷ = 0.1 (model predicts 10% positive)
L = -(1 × log(0.1)) = -log(0.1) = 2.303 (much worse!)
```

**Cross-Entropy Loss** - Multi-class classification:
```
L = -(1/n) Σᵢ Σⱼ yᵢⱼ log(ŷᵢⱼ)

y: one-hot encoded true labels
ŷ: predicted probabilities (after softmax)

Example:
True class: "cat" → y = [1, 0, 0]
Predictions: ŷ = [0.7, 0.2, 0.1]

L = -(1×log(0.7) + 0×log(0.2) + 0×log(0.1))
  = -log(0.7) = 0.357

Simplified (since only true class matters):
L = -log(ŷ_true_class)
```

**Negative Log-Likelihood (NLL)** - Language models:
```
Same as cross-entropy, used for autoregressive models

For sequence [w₁, w₂, w₃, ...]:

L = -Σₜ log P(wₜ | w₁, ..., wₜ₋₁)

Want to maximize likelihood = minimize negative log-likelihood
```

### Forward and Backward Pass

**Simple 2-layer network:**

```python
# Architecture
input → Linear1 → ReLU → Linear2 → Output

# Forward pass
def forward(x, W1, b1, W2, b2):
    h = x @ W1 + b1      # [batch, hidden]
    a = relu(h)           # [batch, hidden]
    y = a @ W2 + b2       # [batch, output]
    return y, h, a

# Backward pass
def backward(x, y_true, y_pred, h, a, W1, W2):
    batch_size = x.shape[0]

    # Output layer gradient
    dL_dy = (y_pred - y_true) / batch_size  # [batch, output]

    # Linear2 gradients
    dL_dW2 = a.T @ dL_dy                    # [hidden, output]
    dL_db2 = dL_dy.sum(axis=0)              # [output]
    dL_da = dL_dy @ W2.T                    # [batch, hidden]

    # ReLU gradient
    dL_dh = dL_da * (h > 0)                 # [batch, hidden]

    # Linear1 gradients
    dL_dW1 = x.T @ dL_dh                    # [input, hidden]
    dL_db1 = dL_dh.sum(axis=0)              # [hidden]

    return dL_dW1, dL_db1, dL_dW2, dL_db2

# Update
W1 -= learning_rate * dL_dW1
b1 -= learning_rate * dL_db1
W2 -= learning_rate * dL_dW2
b2 -= learning_rate * dL_db2
```

**Key insight:** Backpropagation is just chain rule applied recursively!

---

## Deep Learning Mathematics

### Optimization Algorithms

**SGD** (Stochastic Gradient Descent):
```
θₜ₊₁ = θₜ - α ∇L(θₜ)

α: learning rate

Pros: Simple, works
Cons: Slow, sensitive to learning rate
```

**Momentum:**
```
vₜ = β vₜ₋₁ + ∇L(θₜ)
θₜ₊₁ = θₜ - α vₜ

β: momentum coefficient (typically 0.9)

Think: Rolling ball accumulates velocity
Helps escape local minima and speeds up convergence
```

**RMSprop:**
```
sₜ = β sₜ₋₁ + (1-β) (∇L(θₜ))²
θₜ₊₁ = θₜ - α ∇L(θₜ) / √(sₜ + ε)

Adapts learning rate per parameter
Divides by running average of gradient magnitude
```

**Adam** (most popular):
```
# Moment estimates
mₜ = β₁ mₜ₋₁ + (1-β₁) ∇L(θₜ)      # First moment (mean)
vₜ = β₂ vₜ₋₁ + (1-β₂) (∇L(θₜ))²   # Second moment (variance)

# Bias correction
m̂ₜ = mₜ / (1 - β₁ᵗ)
v̂ₜ = vₜ / (1 - β₂ᵗ)

# Update
θₜ₊₁ = θₜ - α m̂ₜ / (√v̂ₜ + ε)

Default: β₁ = 0.9, β₂ = 0.999, ε = 1e-8

Combines momentum + adaptive learning rates
Works well in practice with minimal tuning
```

**AdamW** (Adam with weight decay):
```
θₜ₊₁ = θₜ - α (m̂ₜ / (√v̂ₜ + ε) + λ θₜ)
                └─────────────┘   └──┘
                    Adam          L2 reg

λ: weight decay coefficient (typically 0.01-0.1)

Preferred for training transformers
```

### Regularization

**L2 Regularization (Weight Decay):**
```
L_total = L_data + λ/2 Σ wᵢ²

Penalizes large weights
Gradient: ∇L_total = ∇L_data + λw

Effect: Weights shrink toward zero
```

**L1 Regularization:**
```
L_total = L_data + λ Σ |wᵢ|

Gradient: ∇L_total = ∇L_data + λ sign(w)

Effect: Encourages sparsity (many weights → 0)
```

**Dropout:**
```
During training:
  For each neuron with probability p:
    Set activation to 0
  Scale remaining by 1/(1-p)

During inference:
  Use all neurons (no dropout)

Math:
h_train = dropout(a) = {
    0           with prob p
    a/(1-p)     with prob 1-p
}

Effect: Prevents co-adaptation, improves generalization
Typical: p = 0.1 to 0.5
```

**Layer Normalization:**
```
For layer activations x = [x₁, x₂, ..., xₙ]:

μ = (1/n) Σ xᵢ                    # Mean
σ² = (1/n) Σ (xᵢ - μ)²            # Variance

x̂ᵢ = (xᵢ - μ) / √(σ² + ε)         # Normalize

y = γ x̂ + β                        # Scale and shift

γ, β: learnable parameters

Effect: Stabilizes training, allows higher learning rates
Used in: Transformers (instead of batch norm)
```

**Batch Normalization:**
```
Same as layer norm, but normalize across batch dimension

For batch B = [x₁, x₂, ..., xₘ]:

μ_B = (1/m) Σ xᵢ
σ²_B = (1/m) Σ (xᵢ - μ_B)²

x̂ᵢ = (xᵢ - μ_B) / √(σ²_B + ε)

y = γ x̂ + β

Used in: CNNs, early transformers
Issue: Behaves differently train vs inference
```

### Embeddings

**Word Embeddings:**
```
Vocabulary size: V (e.g., 50,000 words)
Embedding dimension: d (e.g., 768)

Embedding matrix: E ∈ ℝ^(V × d)

Word "cat" (index 42):
  One-hot: [0, 0, ..., 1, ..., 0]  (size V)
  Embedding: E[42, :] = [0.3, -0.5, 0.8, ...]  (size d)

Lookup operation:
embed(word_idx) = E[word_idx, :]

No computation needed, just array indexing!
```

**Positional Encoding (Sinusoidal):**
```
For position pos and dimension i:

PE(pos, 2i)   = sin(pos / 10000^(2i/d))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d))

Properties:
- Each position gets unique encoding
- Relative positions have consistent pattern
- Can extrapolate to longer sequences

Example (d=4):
pos=0: [sin(0), cos(0), sin(0), cos(0)] = [0, 1, 0, 1]
pos=1: [sin(1), cos(1), sin(1/100), cos(1/100)] ≈ [0.84, 0.54, 0.01, 1.0]
```

**Learned Positional Embeddings:**
```
Alternative: Learn position embeddings like word embeddings

Position embedding matrix: P ∈ ℝ^(max_len × d)

For position t:
  pos_embed(t) = P[t, :]

Combined:
  input_embed = word_embed + pos_embed

Used in: BERT, GPT-2
```

---

## Transformer & Attention Math

### Self-Attention (Detailed)

**Input:**
```
Sequence: X ∈ ℝ^(n × d)
  n: sequence length
  d: model dimension

X = [x₁, x₂, ..., xₙ]ᵀ
```

**Step 1: Project to Q, K, V**
```
Q = X W_q    # [n × d] @ [d × d_k] = [n × d_k]
K = X W_k    # [n × d] @ [d × d_k] = [n × d_k]
V = X W_v    # [n × d] @ [d_v × d_v] = [n × d_v]

Usually: d_k = d_v = d
```

**Step 2: Compute attention scores**
```
S = Q K^T / √d_k    # [n × d_k] @ [d_k × n] = [n × n]

Division by √d_k prevents large values

Sᵢⱼ = similarity between position i and position j
```

**Step 3: Apply softmax**
```
A = softmax(S)    # [n × n]

Aᵢⱼ = e^(Sᵢⱼ) / Σₖ e^(Sᵢₖ)

Each row sums to 1 (probability distribution)
```

**Step 4: Weight values**
```
Output = A V    # [n × n] @ [n × d_v] = [n × d_v]

For position i:
  outputᵢ = Σⱼ Aᵢⱼ vⱼ

Weighted average of all values
```

**Complete formula:**
```
Attention(Q, K, V) = softmax(Q K^T / √d_k) V
```

### Multi-Head Attention

**Why:** Learn different types of relationships

**Process:**
```
For h heads (e.g., h=8):

Split d into h parts: d_head = d / h

For each head i:
  Qᵢ = X W_q^(i)    # [n × d_head]
  Kᵢ = X W_k^(i)    # [n × d_head]
  Vᵢ = X W_v^(i)    # [n × d_head]

  headᵢ = Attention(Qᵢ, Kᵢ, Vᵢ)    # [n × d_head]

Concatenate all heads:
  concat = [head₁; head₂; ...; head_h]    # [n × d]

Final projection:
  output = concat W_o    # [n × d] @ [d × d] = [n × d]
```

**Parameter count:**
```
Per head: 3 × d × d_head parameters (for W_q, W_k, W_v)
All heads: 3 × d × d parameters
Output: d × d parameters

Total: 4 × d² parameters
```

### Causal (Masked) Attention

**For autoregressive models (GPT):**

```
Must prevent attending to future positions

Mask matrix (for n=4):
M = [[0,  -∞,  -∞,  -∞],
     [0,   0,  -∞,  -∞],
     [0,   0,   0,  -∞],
     [0,   0,   0,   0]]

Attention scores:
S = Q K^T / √d_k + M

After softmax, -∞ becomes 0:
A = softmax(S)

Result: Position i can only attend to positions ≤ i
```

### Cross-Attention

**For encoder-decoder models:**

```
Decoder attends to encoder output

Q from decoder:    Q_dec ∈ ℝ^(n_dec × d)
K, V from encoder: K_enc, V_enc ∈ ℝ^(n_enc × d)

Cross_Attention = softmax(Q_dec K_enc^T / √d_k) V_enc

Output shape: [n_dec × d]

Each decoder position attends to all encoder positions
```

### Feed-Forward Network

**After attention, apply FFN to each position:**

```
FFN(x) = ReLU(x W₁ + b₁) W₂ + b₂

or with GELU:
FFN(x) = GELU(x W₁ + b₁) W₂ + b₂

Dimensions:
  W₁: [d × d_ff]    (typically d_ff = 4d)
  b₁: [d_ff]
  W₂: [d_ff × d]
  b₂: [d]

Input:  [n × d]
Hidden: [n × d_ff]
Output: [n × d]

Applied independently to each position
```

**Parameter count:**
```
W₁: d × d_ff = d × 4d = 4d²
W₂: d_ff × d = 4d × d = 4d²
Total: ~8d² parameters (dominates transformer parameters!)
```

### Transformer Block

**Complete transformer layer:**

```
# Input: x ∈ ℝ^(n × d)

# 1. Multi-head self-attention with residual
attn_out = MultiHeadAttention(x, x, x)
x = LayerNorm(x + attn_out)

# 2. Feed-forward with residual
ff_out = FFN(x)
x = LayerNorm(x + ff_out)

# Output: x ∈ ℝ^(n × d)
```

**Residual connections:**
```
y = x + F(x)

Instead of: y = F(x)

Benefits:
- Gradient flows directly through identity path
- Easier to train deep networks
- Each layer refines representation
```

### Transformer Language Model

**Complete architecture (GPT-style):**

```
Input token IDs: [batch, seq_len]
     ↓
Token Embeddings: [batch, seq_len, d]
     +
Position Embeddings: [batch, seq_len, d]
     ↓
Transformer Block 1
     ↓
Transformer Block 2
     ↓
     ...
     ↓
Transformer Block N
     ↓
Layer Norm
     ↓
Linear (d → vocab_size)
     ↓
Logits: [batch, seq_len, vocab_size]
     ↓
Softmax (for probabilities)
     ↓
Sample next token
```

**Training objective:**
```
For input sequence [w₁, w₂, ..., wₙ]:

Predict each token from previous tokens:
  P(w₁)
  P(w₂ | w₁)
  P(w₃ | w₁, w₂)
  ...
  P(wₙ | w₁, ..., wₙ₋₁)

Loss = -Σₜ log P(wₜ | w₁, ..., wₜ₋₁)

Maximize likelihood = minimize negative log-likelihood
```

---

## Advanced Generative Models

### Variational Autoencoder (VAE)

**Goal:** Learn latent representation z that captures data

**Architecture:**
```
Encoder: x → q(z|x) → z
Decoder: z → p(x|z) → x̂

Want to learn:
- Encoder q(z|x) ≈ true posterior p(z|x)
- Decoder p(x|z) reconstructs x from z
```

**Reparameterization trick:**
```
Instead of sampling z ~ N(μ, σ²):

z = μ + σ × ε,  where ε ~ N(0, 1)

Now z is differentiable w.r.t. μ and σ!

Encoder outputs:
  μ = f_μ(x)    # Mean
  log σ² = f_σ(x)    # Log variance

Sample:
  z = μ + exp(0.5 × log σ²) × ε
```

**Loss function:**
```
L = Reconstruction Loss + KL Divergence

Reconstruction:
  L_recon = ||x - x̂||²  or  -log p(x|z)

KL Divergence (regularization):
  D_KL(q(z|x) || p(z)) = -0.5 × Σ(1 + log σ² - μ² - σ²)

  Pushes learned distribution toward prior N(0, 1)

Total:
  L_VAE = E_q[log p(x|z)] - D_KL(q(z|x) || p(z))
       = Reconstruction - KL
```

**Why it works:**
- Reconstruction: Learn to encode/decode accurately
- KL term: Keep latent space smooth and structured
- Result: Can sample new points from latent space

### Generative Adversarial Networks (GAN)

**Two-player game:**

```
Generator G: z → x_fake
Discriminator D: x → [0, 1] (real probability)

G tries to fool D
D tries to distinguish real from fake
```

**Objective:**
```
min_G max_D V(D, G) = E_x[log D(x)] + E_z[log(1 - D(G(z)))]
                      └──────────┘   └──────────────────┘
                         Real            Fake

Discriminator wants to maximize:
  log D(x) → 0 when x is real (D(x) → 1)
  log(1-D(G(z))) → 0 when G(z) is fake (D(G(z)) → 0)

Generator wants to minimize:
  log(1 - D(G(z))) → -∞ (D(G(z)) → 1, fool discriminator)
```

**Training algorithm:**
```
for each iteration:
  # Train discriminator
  - Sample real data x
  - Sample noise z, generate fake data G(z)
  - Update D to maximize log D(x) + log(1 - D(G(z)))

  # Train generator
  - Sample noise z
  - Update G to maximize log D(G(z))
    (equivalent to minimizing log(1 - D(G(z))))
```

**Challenges:**
- Mode collapse: G produces limited variety
- Training instability: Hard to balance G and D
- Vanishing gradients: When D is too good

**Improvements:**
- Wasserstein GAN: Better loss function
- Spectral normalization: Stabilize training
- Progressive growing: Train at increasing resolutions

### Diffusion Models

**Core idea:** Learn to reverse noise addition

**Forward process** (fixed):
```
Start with data x₀
Add Gaussian noise over T steps:

q(xₜ | xₜ₋₁) = N(xₜ; √(1-βₜ) xₜ₋₁, βₜI)

where β₁, ..., βₜ is noise schedule (increases with t)

Result: x_T ~ N(0, I) (pure noise)
```

**Reverse process** (learned):
```
Start with noise x_T ~ N(0, I)
Denoise over T steps:

p_θ(xₜ₋₁ | xₜ) = N(xₜ₋₁; μ_θ(xₜ, t), Σ_θ(xₜ, t))

Learn μ_θ and Σ_θ with neural network
```

**Training objective:**
```
Learn to predict noise ε that was added

L = E_t,x₀,ε [||ε - ε_θ(xₜ, t)||²]

where:
  ε ~ N(0, I): random noise
  xₜ = √ᾱₜ x₀ + √(1-ᾱₜ) ε: noisy version
  ε_θ(xₜ, t): predicted noise

Simple! Just denoise at random timestep
```

**Sampling:**
```
1. Start with x_T ~ N(0, I)
2. For t = T, T-1, ..., 1:
     Predict noise: ε_θ(xₜ, t)
     Compute mean: μₜ = (xₜ - βₜ/√(1-ᾱₜ) ε_θ(xₜ, t)) / √(1-βₜ)
     Add noise: xₜ₋₁ = μₜ + σₜ z, z ~ N(0, I)
3. Return x₀
```

**Why it works:**
- Score matching: Learn gradient of data distribution
- Stochastic differential equations (SDE)
- Each step is small refinement

**Advantages:**
- Training stability (no adversarial training)
- High quality samples
- Flexible conditioning

### Sampling Strategies

**Temperature sampling:**
```
Logits: [z₁, z₂, ..., zᵥ]

Divide by temperature T:
  z' = z / T

Then softmax:
  P(i) = e^(z'ᵢ) / Σⱼ e^(z'ⱼ)

T → 0: Deterministic (argmax)
T = 1: Normal sampling
T → ∞: Uniform random

Low T: Safe, boring
High T: Creative, risky
```

**Top-k sampling:**
```
1. Sort logits
2. Keep only top k
3. Set others to -∞
4. Apply softmax
5. Sample from top k

Example (k=3):
Logits: [2.0, 1.5, 1.0, 0.5, 0.3]
Keep:   [2.0, 1.5, 1.0, -∞,  -∞]
Probs:  [0.5, 0.3, 0.2, 0.0, 0.0]
```

**Top-p (nucleus) sampling:**
```
1. Sort logits
2. Keep smallest set where cumulative prob ≥ p
3. Sample from that set

Example (p=0.8):
Probs (sorted): [0.4, 0.3, 0.15, 0.1, 0.05]
Cumsum:         [0.4, 0.7, 0.85, ...]
Keep:           [0.4, 0.3, 0.15]  (sum = 0.85 ≥ 0.8)
Renormalize:    [0.47, 0.35, 0.18]
```

**Beam search:**
```
Keep top B candidates at each step

Step 1: Generate B candidates
Step 2: For each candidate, generate B continuations
        → B² total sequences
        Keep top B by score
Step 3: Repeat

Score: log P(sequence) / length

Good for: Translation, summarization
Bad for: Creative generation (less diverse)
```

---

## Practical Implementation

### Computing Attention in PyTorch

```python
import torch
import torch.nn.functional as F

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Q: [batch, n_heads, seq_len, d_k]
    K: [batch, n_heads, seq_len, d_k]
    V: [batch, n_heads, seq_len, d_v]
    mask: [seq_len, seq_len] or None
    """
    d_k = Q.size(-1)

    # Attention scores: [batch, n_heads, seq_len, seq_len]
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    # Apply mask (for causal attention)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    # Attention weights
    attn_weights = F.softmax(scores, dim=-1)

    # Weighted values: [batch, n_heads, seq_len, d_v]
    output = torch.matmul(attn_weights, V)

    return output, attn_weights
```

### Multi-Head Attention

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        # Projections
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        batch_size, seq_len, d_model = x.shape

        # Linear projections: [batch, seq_len, d_model]
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # Reshape for multi-head: [batch, n_heads, seq_len, d_k]
        Q = Q.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        # Attention
        attn_output, attn_weights = scaled_dot_product_attention(Q, K, V, mask)

        # Concatenate heads: [batch, seq_len, d_model]
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, d_model)

        # Final projection
        output = self.W_o(attn_output)

        return output
```

### Full Transformer Block

```python
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()

        self.attention = MultiHeadAttention(d_model, n_heads)
        self.norm1 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Self-attention with residual
        attn_out = self.attention(x, mask)
        x = self.norm1(x + self.dropout(attn_out))

        # Feed-forward with residual
        ff_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ff_out))

        return x
```

### Text Generation

```python
@torch.no_grad()
def generate(model, tokenizer, prompt, max_length=100, temperature=1.0, top_k=50):
    model.eval()

    # Encode prompt
    tokens = tokenizer.encode(prompt)
    tokens = torch.tensor(tokens).unsqueeze(0)  # [1, seq_len]

    for _ in range(max_length):
        # Forward pass
        logits = model(tokens)  # [1, seq_len, vocab_size]

        # Get last token logits
        logits = logits[0, -1, :] / temperature  # [vocab_size]

        # Top-k filtering
        if top_k > 0:
            indices_to_remove = logits < torch.topk(logits, top_k)[0][-1]
            logits[indices_to_remove] = float('-inf')

        # Sample
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        # Append to sequence
        tokens = torch.cat([tokens, next_token.unsqueeze(0)], dim=1)

        # Stop at EOS
        if next_token.item() == tokenizer.eos_token_id:
            break

    # Decode
    generated_text = tokenizer.decode(tokens[0].tolist())
    return generated_text
```

### Computing Loss

```python
def compute_loss(model, x, y):
    """
    x: [batch, seq_len] input token IDs
    y: [batch, seq_len] target token IDs (shifted by 1)
    """
    # Forward pass
    logits = model(x)  # [batch, seq_len, vocab_size]

    # Reshape for cross entropy
    batch_size, seq_len, vocab_size = logits.shape
    logits = logits.view(-1, vocab_size)  # [batch * seq_len, vocab_size]
    y = y.view(-1)  # [batch * seq_len]

    # Cross entropy loss
    loss = F.cross_entropy(logits, y, ignore_index=tokenizer.pad_token_id)

    return loss
```

### Gradient Clipping

```python
def train_step(model, optimizer, x, y, max_grad_norm=1.0):
    # Forward
    loss = compute_loss(model, x, y)

    # Backward
    optimizer.zero_grad()
    loss.backward()

    # Gradient clipping (prevent exploding gradients)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

    # Update
    optimizer.step()

    return loss.item()
```

---

## Summary: Key Math Concepts

### Linear Algebra
- **Vectors & matrices**: Building blocks
- **Dot product**: Measures similarity (attention scores)
- **Matrix multiplication**: Linear transformations (all layers)

### Calculus
- **Derivatives**: How function changes
- **Chain rule**: Backpropagation foundation
- **Gradient**: Direction to minimize loss
- **Gradient descent**: Optimization algorithm

### Probability
- **Distributions**: Model uncertainty
- **Expectation**: Average outcome
- **Entropy**: Measure uncertainty
- **Cross-entropy**: Loss function for classification
- **KL divergence**: Distance between distributions

### Neural Networks
- **Activation functions**: Non-linearity (ReLU, GELU)
- **Loss functions**: What to minimize (cross-entropy)
- **Backpropagation**: Compute gradients efficiently
- **Optimization**: Update weights (Adam)

### Transformers
- **Attention**: Weighted average based on similarity
- **Q, K, V**: Different views of input
- **Softmax**: Convert scores to probabilities
- **Layer norm**: Stabilize training
- **Residual connections**: Enable deep networks

### Generative Models
- **Autoregressive**: Predict next token given previous
- **VAE**: Learn latent representation
- **GAN**: Two-player game
- **Diffusion**: Reverse noise addition
- **Sampling**: Convert probabilities to tokens

---

## Next Steps

1. **Master fundamentals**: Linear algebra, calculus, probability
2. **Implement from scratch**: Build attention, transformer blocks
3. **Train small models**: Use nano/tiny configs
4. **Read papers**: Attention Is All You Need, GPT, BERT
5. **Experiment**: Try different architectures, hyperparameters
6. **Build projects**: Fine-tune models, create applications

---

## Further Reading

### Papers
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Original transformer
- [BERT](https://arxiv.org/abs/1810.04805) - Bidirectional encoder
- [GPT-2](https://openai.com/blog/better-language-models/) - Decoder-only model
- [Diffusion Models](https://arxiv.org/abs/2006.11239) - DDPM

### Books
- *Deep Learning* by Goodfellow, Bengio, Courville
- *Mathematics for Machine Learning* by Deisenroth, Faisal, Ong
- *Dive into Deep Learning* by Zhang et al.

### Courses
- Stanford CS231n (CNNs)
- Stanford CS224n (NLP)
- Fast.ai Practical Deep Learning

### Tutorials
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
- [Transformer from Scratch](https://peterbloem.nl/blog/transformers)
- [Annotated Transformer](http://nlp.seas.harvard.edu/annotated-transformer/)

---

**Related docs:**
- [Attention Explained](attention_explained.md) - Deep dive into attention
- [Training Guide](training_guide.md) - Practical training tips
