# Training Guide: From Zero to Language Model

## Table of Contents
1. [Training Pipeline Overview](#training-pipeline-overview)
2. [Data Preparation](#data-preparation)
3. [Hyperparameter Selection](#hyperparameter-selection)
4. [Training Loop](#training-loop)
5. [Optimization Techniques](#optimization-techniques)
6. [Monitoring & Debugging](#monitoring--debugging)
7. [Distributed Training](#distributed-training)
8. [Common Problems & Solutions](#common-problems--solutions)
9. [Evaluation & Validation](#evaluation--validation)
10. [Production Deployment](#production-deployment)

---

## Training Pipeline Overview

```
┌─────────────────┐
│  Raw Text Data  │
└────────┬────────┘
         ↓
┌─────────────────┐
│  Tokenization   │ ← Build/load vocabulary
└────────┬────────┘
         ↓
┌─────────────────┐
│  Data Loading   │ ← Batching, shuffling
└────────┬────────┘
         ↓
┌─────────────────┐
│ Model Training  │ ← Forward/backward pass
└────────┬────────┘
         ↓
┌─────────────────┐
│  Checkpointing  │ ← Save best models
└────────┬────────┘
         ↓
┌─────────────────┐
│   Evaluation    │ ← Validation metrics
└────────┬────────┘
         ↓
┌─────────────────┐
│   Generation    │ ← Test on real prompts
└─────────────────┘
```

---

## Data Preparation

### 1. Data Collection

**Sources:**
```python
# Text files
with open('data.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# Multiple files
import glob
texts = []
for file in glob.glob('data/*.txt'):
    with open(file, 'r') as f:
        texts.append(f.read())
text = '\n'.join(texts)

# Datasets library
from datasets import load_dataset
dataset = load_dataset('wikitext', 'wikitext-2-raw-v1')
text = '\n'.join(dataset['train']['text'])
```

**Data Quality Checklist:**
- [ ] Remove duplicate content
- [ ] Filter low-quality text
- [ ] Handle special characters
- [ ] Balance dataset if needed
- [ ] Check for data leakage

### 2. Tokenization

**Character-level** (simplest):
```python
# Build vocabulary
text = "Hello World"
chars = sorted(set(text))
vocab = {ch: i for i, ch in enumerate(chars)}

# Encode
encoded = [vocab[ch] for ch in text]
# [7, 4, 11, 11, 14, 26, 22, 14, 17, 11, 3]

# Pros: Small vocab, no unknown tokens
# Cons: Long sequences, poor semantic units
```

**Word-level:**
```python
# Split on whitespace
words = text.split()
vocab = {word: i for i, word in enumerate(set(words))}

# Pros: Semantic units
# Cons: Large vocab, unknown words
```

**Subword (BPE/WordPiece/SentencePiece)** (recommended):
```python
from tokenizers import Tokenizer, models, trainers

# Train BPE tokenizer
tokenizer = Tokenizer(models.BPE())
trainer = trainers.BpeTrainer(vocab_size=10000)
tokenizer.train_from_iterator([text], trainer)

# Encode
encoded = tokenizer.encode("Hello World").ids

# Pros: Balanced vocab size, handles unknown words
# Cons: More complex implementation
```

**Pre-trained tokenizers:**
```python
from transformers import GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
tokens = tokenizer.encode("Hello World")

# Pros: Ready to use, well-tested
# Cons: Fixed vocabulary
```

### 3. Dataset Creation

```python
import torch
from torch.utils.data import Dataset, DataLoader

class TextDataset(Dataset):
    def __init__(self, text, tokenizer, block_size):
        self.tokens = tokenizer.encode(text)
        self.block_size = block_size

    def __len__(self):
        return len(self.tokens) - self.block_size

    def __getitem__(self, idx):
        # Get block of tokens
        chunk = self.tokens[idx:idx + self.block_size + 1]

        # Input and target
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)

        return x, y

# Create dataset
dataset = TextDataset(text, tokenizer, block_size=128)
dataloader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    num_workers=4
)
```

### 4. Train/Val/Test Split

```python
# Split data
train_size = int(0.9 * len(text))
val_size = int(0.05 * len(text))

train_text = text[:train_size]
val_text = text[train_size:train_size + val_size]
test_text = text[train_size + val_size:]

# Create datasets
train_dataset = TextDataset(train_text, tokenizer, block_size)
val_dataset = TextDataset(val_text, tokenizer, block_size)
test_dataset = TextDataset(test_text, tokenizer, block_size)
```

---

## Hyperparameter Selection

### Model Architecture

```python
configs = {
    'nano': {
        'd_model': 128,
        'num_layers': 2,
        'num_heads': 4,
        'd_ff': 512,
        'dropout': 0.1,
        # ~500K parameters
        # Good for: Learning, CPU training
    },

    'tiny': {
        'd_model': 256,
        'num_layers': 4,
        'num_heads': 8,
        'd_ff': 1024,
        'dropout': 0.1,
        # ~3M parameters
        # Good for: Small datasets, experiments
    },

    'small': {
        'd_model': 512,
        'num_layers': 6,
        'num_heads': 8,
        'd_ff': 2048,
        'dropout': 0.1,
        # ~15M parameters
        # Good for: Medium datasets, GPU training
    },

    'medium': {
        'd_model': 768,
        'num_layers': 12,
        'num_heads': 12,
        'd_ff': 3072,
        'dropout': 0.1,
        # ~85M parameters
        # Good for: Large datasets, multi-GPU
    }
}
```

### Training Hyperparameters

```python
training_config = {
    # Optimization
    'learning_rate': 3e-4,      # Start here, tune if needed
    'weight_decay': 0.1,        # L2 regularization
    'beta1': 0.9,               # Adam beta1
    'beta2': 0.95,              # Adam beta2
    'grad_clip': 1.0,           # Gradient clipping

    # Training
    'batch_size': 64,           # Adjust for memory
    'epochs': 50,               # Train longer = better
    'warmup_steps': 1000,       # LR warmup

    # Regularization
    'dropout': 0.1,             # Prevent overfitting
    'label_smoothing': 0.0,     # Optional

    # Schedule
    'lr_scheduler': 'cosine',   # or 'linear', 'constant'
    'min_lr': 1e-5,             # Minimum LR for cosine
}
```

### Scaling Rules of Thumb

**Learning Rate:**
```
Small model (< 10M params): 3e-4 to 6e-4
Medium model (10M-100M):   1e-4 to 3e-4
Large model (> 100M):      5e-5 to 1e-4

With larger batch size: scale LR proportionally
batch_size 32  → lr = 3e-4
batch_size 128 → lr = 1.2e-3
```

**Batch Size:**
```
GPU Memory    Recommended Batch Size
8GB          16-32
16GB         32-64
24GB         64-128
40GB+        128-256

Larger batch = faster training, but may need LR tuning
```

**Training Duration:**
```
Nano model:   50-100 epochs
Tiny model:   30-50 epochs
Small model:  20-30 epochs
Medium model: 10-20 epochs

Or train until validation loss plateaus
```

---

## Training Loop

### Basic Training Loop

```python
def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    total_tokens = 0

    for batch_idx, (x, y) in enumerate(dataloader):
        x, y = x.to(device), y.to(device)

        # Forward pass
        logits = model(x)

        # Compute loss
        loss = F.cross_entropy(
            logits.view(-1, vocab_size),
            y.view(-1)
        )

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        # Update weights
        optimizer.step()

        # Track metrics
        total_loss += loss.item() * y.numel()
        total_tokens += y.numel()

    return total_loss / total_tokens
```

### Complete Training Script

```python
def train(model, train_loader, val_loader, config):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay'],
        betas=(config['beta1'], config['beta2'])
    )

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['epochs'],
        eta_min=config['min_lr']
    )

    # Training loop
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []

    for epoch in range(config['epochs']):
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, device)
        train_losses.append(train_loss)

        # Validate
        val_loss = evaluate(model, val_loader, device)
        val_losses.append(val_loss)

        # Update learning rate
        scheduler.step()

        # Print progress
        print(f"Epoch {epoch+1}/{config['epochs']}")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss:   {val_loss:.4f}")
        print(f"  LR:         {scheduler.get_last_lr()[0]:.2e}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': val_loss,
            }, 'checkpoints/best_model.pt')

        # Save checkpoint every N epochs
        if (epoch + 1) % config['save_every'] == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, f'checkpoints/checkpoint_epoch_{epoch+1}.pt')

    return train_losses, val_losses

@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    total_loss = 0
    total_tokens = 0

    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
        total_loss += loss.item() * y.numel()
        total_tokens += y.numel()

    return total_loss / total_tokens
```

---

## Optimization Techniques

### 1. Mixed Precision Training

Train in fp16 for 2x speedup:

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for x, y in dataloader:
    optimizer.zero_grad()

    # Forward in mixed precision
    with autocast():
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))

    # Backward with scaling
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)

    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

    # Update
    scaler.step(optimizer)
    scaler.update()
```

### 2. Gradient Accumulation

Simulate larger batch sizes:

```python
accumulation_steps = 4  # Effective batch size × 4

optimizer.zero_grad()
for i, (x, y) in enumerate(dataloader):
    logits = model(x)
    loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))

    # Scale loss by accumulation steps
    loss = loss / accumulation_steps
    loss.backward()

    # Update every N steps
    if (i + 1) % accumulation_steps == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
```

### 3. Learning Rate Warmup

Gradually increase LR at start:

```python
def get_lr(step, warmup_steps, max_lr, min_lr, total_steps):
    if step < warmup_steps:
        # Linear warmup
        return max_lr * step / warmup_steps
    else:
        # Cosine decay
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return min_lr + (max_lr - min_lr) * 0.5 * (1 + np.cos(np.pi * progress))

# In training loop
for step, (x, y) in enumerate(dataloader):
    lr = get_lr(step, warmup_steps, max_lr, min_lr, total_steps)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    # ... training code ...
```

### 4. Gradient Checkpointing

Trade compute for memory:

```python
from torch.utils.checkpoint import checkpoint

class TransformerBlock(nn.Module):
    def forward(self, x):
        # Use checkpoint for memory efficiency
        x = checkpoint(self.attention, x)
        x = checkpoint(self.feed_forward, x)
        return x

# Saves memory at cost of ~20% slower training
```

### 5. Weight Tying

Share token and output embeddings:

```python
class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model, ...):
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Tie weights
        self.lm_head.weight = self.token_embedding.weight

# Reduces parameters and often improves performance
```

---

## Monitoring & Debugging

### Metrics to Track

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter('runs/experiment1')

# During training
writer.add_scalar('Loss/train', train_loss, epoch)
writer.add_scalar('Loss/val', val_loss, epoch)
writer.add_scalar('Learning_rate', lr, epoch)
writer.add_scalar('Perplexity/train', np.exp(train_loss), epoch)
writer.add_scalar('Perplexity/val', np.exp(val_loss), epoch)

# Gradient statistics
for name, param in model.named_parameters():
    if param.grad is not None:
        writer.add_histogram(f'Gradients/{name}', param.grad, epoch)
        writer.add_scalar(f'Gradient_norm/{name}', param.grad.norm(), epoch)

# Weight statistics
for name, param in model.named_parameters():
    writer.add_histogram(f'Weights/{name}', param, epoch)

# Attention patterns (optional)
writer.add_image('Attention/head_0', attention_heatmap, epoch)
```

### Monitoring Checklist

**Healthy Training:**
- ✅ Loss steadily decreasing
- ✅ Train loss ≈ validation loss (or val slightly higher)
- ✅ Perplexity decreasing
- ✅ Gradient norms stable (not exploding/vanishing)
- ✅ Generated text improving

**Problems:**
- ❌ Loss not decreasing: LR too low, model too small
- ❌ Loss exploding: LR too high, gradient clipping needed
- ❌ Val >> Train loss: Overfitting, add regularization
- ❌ Loss oscillating: LR too high, reduce it
- ❌ Gradients vanishing: Check initialization, add skip connections

### Debugging Tools

```python
# Check gradient flow
def plot_grad_flow(named_parameters):
    ave_grads = []
    layers = []
    for n, p in named_parameters:
        if p.grad is not None:
            layers.append(n)
            ave_grads.append(p.grad.abs().mean().item())

    plt.plot(ave_grads, alpha=0.3, color="b")
    plt.hlines(0, 0, len(ave_grads)+1, linewidth=1, color="k" )
    plt.xticks(range(0,len(ave_grads), 1), layers, rotation="vertical")
    plt.xlabel("Layers")
    plt.ylabel("Average gradient")
    plt.title("Gradient flow")
    plt.grid(True)

# Check model capacity
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"Model has {count_parameters(model):,} trainable parameters")

# Check for dead neurons
def check_dead_neurons(model, dataloader, device):
    activations = []

    def hook(module, input, output):
        activations.append(output.detach())

    # Register hooks
    handles = []
    for module in model.modules():
        if isinstance(module, nn.ReLU):
            handles.append(module.register_forward_hook(hook))

    # Forward pass
    with torch.no_grad():
        for x, _ in dataloader:
            model(x.to(device))
            break

    # Remove hooks
    for handle in handles:
        handle.remove()

    # Check activations
    for i, act in enumerate(activations):
        dead = (act == 0).float().mean().item()
        print(f"Layer {i}: {dead*100:.1f}% dead neurons")
```

---

## Distributed Training

### DataParallel (Single Machine, Multi-GPU)

```python
if torch.cuda.device_count() > 1:
    model = nn.DataParallel(model)
    model = model.to('cuda')

# Rest of training code unchanged
```

### DistributedDataParallel (Multi-Machine)

```python
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# Initialize process group
dist.init_process_group(backend='nccl')
local_rank = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(local_rank)

# Wrap model
model = model.to(local_rank)
model = DDP(model, device_ids=[local_rank])

# Use DistributedSampler
from torch.utils.data.distributed import DistributedSampler
sampler = DistributedSampler(dataset)
dataloader = DataLoader(dataset, sampler=sampler, batch_size=32)

# Training loop
for epoch in range(num_epochs):
    sampler.set_epoch(epoch)  # Important!
    for x, y in dataloader:
        # ... training code ...
```

**Launch:**
```bash
# Single machine, 4 GPUs
torchrun --nproc_per_node=4 train.py

# Multiple machines
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 --master_addr=192.168.1.1 --master_port=29500 train.py
```

---

## Common Problems & Solutions

### Problem 1: Loss Not Decreasing

**Symptoms:**
- Loss stays constant or decreases very slowly
- Perplexity not improving

**Solutions:**
```python
# 1. Check learning rate
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)  # Try higher

# 2. Check data pipeline
for x, y in dataloader:
    print(x.shape, y.shape, x.min(), x.max())
    break  # Ensure data looks correct

# 3. Verify loss computation
logits = model(x)
print("Logits:", logits.min(), logits.max(), logits.mean())
loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
print("Loss:", loss.item())

# 4. Check model initialization
for name, param in model.named_parameters():
    print(name, param.mean(), param.std())
```

### Problem 2: Overfitting

**Symptoms:**
- Train loss << Val loss
- Good on training data, poor on new data

**Solutions:**
```python
# 1. Add/increase dropout
model = Transformer(..., dropout=0.2)  # Increase from 0.1

# 2. Add weight decay
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)

# 3. Use smaller model
config = configs['tiny']  # Instead of 'small'

# 4. Get more data
# Augment or collect more training data

# 5. Early stopping
if val_loss hasn't improved for N epochs:
    break
```

### Problem 3: Out of Memory

**Solutions:**
```python
# 1. Reduce batch size
batch_size = 16  # Instead of 64

# 2. Reduce sequence length
block_size = 64  # Instead of 128

# 3. Use gradient accumulation
accumulation_steps = 4  # Effective batch size × 4

# 4. Enable gradient checkpointing
from torch.utils.checkpoint import checkpoint

# 5. Use mixed precision
from torch.cuda.amp import autocast, GradScaler

# 6. Clear cache
torch.cuda.empty_cache()
```

### Problem 4: Training is Slow

**Solutions:**
```python
# 1. Use GPU
device = torch.device('cuda')

# 2. Increase batch size (if memory allows)
batch_size = 128

# 3. Use mixed precision training
with autocast():
    logits = model(x)

# 4. Optimize data loading
dataloader = DataLoader(dataset, num_workers=4, pin_memory=True)

# 5. Profile code
with torch.profiler.profile() as prof:
    for x, y in dataloader:
        # training code
        break
print(prof.key_averages().table())
```

---

## Evaluation & Validation

### Quantitative Metrics

```python
# 1. Perplexity (lower is better)
perplexity = torch.exp(loss)

# 2. Bits per character/token
bits_per_char = loss / np.log(2)

# 3. Accuracy (next token prediction)
correct = (logits.argmax(-1) == y).float()
accuracy = correct.mean()

# 4. BLEU score (for specific tasks)
from nltk.translate.bleu_score import sentence_bleu
bleu = sentence_bleu(reference, hypothesis)
```

### Qualitative Evaluation

```python
# Generate samples
@torch.no_grad()
def generate_samples(model, tokenizer, prompts, max_length=100):
    model.eval()
    results = []

    for prompt in prompts:
        tokens = tokenizer.encode(prompt)
        generated = model.generate(tokens, max_length, temperature=0.8)
        text = tokenizer.decode(generated)
        results.append(text)

    return results

# Test prompts
prompts = [
    "Once upon a time",
    "The meaning of life is",
    "In a world where",
]

samples = generate_samples(model, tokenizer, prompts)
for prompt, sample in zip(prompts, samples):
    print(f"\nPrompt: {prompt}")
    print(f"Generated: {sample}")
```

---

## Production Deployment

### 1. Export Model

```python
# Save for PyTorch
torch.save(model.state_dict(), 'model_weights.pt')

# Save complete model
torch.save({
    'model_state_dict': model.state_dict(),
    'config': model_config,
    'tokenizer': tokenizer,
    'vocab': vocab,
}, 'model_complete.pt')

# Export to ONNX
torch.onnx.export(
    model,
    dummy_input,
    "model.onnx",
    input_names=['input_ids'],
    output_names=['logits'],
    dynamic_axes={'input_ids': {0: 'batch', 1: 'sequence'}}
)
```

### 2. Optimize for Inference

```python
# 1. Move to eval mode
model.eval()

# 2. Disable gradient computation
torch.no_grad()

# 3. Use inference mode (PyTorch 1.9+)
with torch.inference_mode():
    logits = model(x)

# 4. Compile model (PyTorch 2.0+)
model = torch.compile(model)

# 5. Quantize
quantized_model = torch.quantization.quantize_dynamic(
    model,
    {nn.Linear},
    dtype=torch.qint8
)
```

### 3. Serving

```python
# Simple Flask API
from flask import Flask, request, jsonify

app = Flask(__name__)
model = load_model('model_complete.pt')

@app.route('/generate', methods=['POST'])
def generate():
    data = request.json
    prompt = data['prompt']
    max_length = data.get('max_length', 100)

    output = model.generate(prompt, max_length)
    return jsonify({'generated_text': output})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000)
```

---

## Checklist: Before Training

- [ ] Data is cleaned and preprocessed
- [ ] Train/val/test split is done
- [ ] Tokenizer is trained/loaded
- [ ] Model architecture is defined
- [ ] Hyperparameters are set
- [ ] Training loop is tested on small batch
- [ ] Checkpointing is configured
- [ ] Logging/monitoring is set up
- [ ] GPU is available and utilized
- [ ] Enough disk space for checkpoints

## Checklist: During Training

- [ ] Monitor loss curves
- [ ] Check gradient norms
- [ ] Generate samples periodically
- [ ] Save checkpoints regularly
- [ ] Monitor resource usage (GPU/RAM/disk)
- [ ] Verify validation loss is reasonable
- [ ] Check for overfitting/underfitting

## Checklist: After Training

- [ ] Evaluate on test set
- [ ] Generate diverse samples
- [ ] Compare with baselines
- [ ] Analyze failure cases
- [ ] Save final model
- [ ] Document hyperparameters
- [ ] Test deployment pipeline

---

## Further Reading

1. [Deep Learning Book - Chapter 8: Optimization](https://www.deeplearningbook.org/)
2. [PyTorch Training Recipes](https://pytorch.org/tutorials/recipes/recipes_index.html)
3. [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
4. [Training language models to follow instructions](https://arxiv.org/abs/2203.02155)

---

**Next:** Try training your first model in `python/1_full_transformer_pytorch/`!
