# Visualization Tools

Comprehensive visualization utilities for analyzing transformer models and training progress.

## 📊 Features

### Attention Visualizer
- ✅ Single attention head heatmaps
- ✅ Multi-head comparison
- ✅ Attention summary statistics
- ✅ Layer-wise comparison
- ✅ Attention evolution animation
- ✅ Entropy analysis

### Training Visualizer
- ✅ Loss curves (train/val)
- ✅ Perplexity tracking
- ✅ Learning rate schedules
- ✅ Gradient norm evolution
- ✅ Training dashboard
- ✅ Run comparisons
- ✅ Convergence analysis

## 🚀 Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Basic Usage

#### Visualize Attention Patterns

```python
from attention_visualizer import AttentionVisualizer
import numpy as np

# Your attention weights [seq_len, seq_len]
attention = np.array([[...]])
tokens = ["The", "cat", "sat", "on", "the", "mat"]

# Create visualizer
viz = AttentionVisualizer()

# Plot single head
viz.plot_attention_head(attention, tokens, layer=0, head=0)

# Plot summary
viz.plot_attention_summary(attention, tokens)
```

#### Visualize Training Progress

```python
from training_visualizer import TrainingVisualizer

# Your training metrics
train_losses = [5.2, 4.8, 4.3, 3.9, ...]
val_losses = [5.5, 4.9, 4.5, 4.1, ...]

# Create visualizer
viz = TrainingVisualizer()

# Plot loss curves
viz.plot_loss_curves(train_losses, val_losses)

# Plot comprehensive dashboard
metrics = {
    'train_loss': train_losses,
    'val_loss': val_losses,
    'learning_rate': [0.001, 0.0009, ...],
    'gradient_norm': [10.5, 8.3, ...],
    'epoch_time': [120, 118, ...]
}
viz.plot_training_dashboard(metrics)
```

## 📖 Detailed Usage

### Attention Visualizer

#### Plot Single Attention Head

```python
viz = AttentionVisualizer(figsize=(10, 8), cmap='viridis')

viz.plot_attention_head(
    attention_weights=attn,      # [seq_len, seq_len]
    tokens=["Hello", "World"],   # Token list
    layer=0,                     # Layer number
    head=0,                      # Head number
    save_path='attention.png'    # Save path (optional)
)
```

#### Plot All Heads in a Layer

```python
# List of attention matrices, one per head
attention_heads = [attn_head_0, attn_head_1, ..., attn_head_7]

viz.plot_all_heads(
    attention_weights=attention_heads,
    tokens=tokens,
    layer=0,
    save_path='all_heads.png'
)
```

#### Compare Layers

```python
# List of attention matrices, one per layer
attention_layers = [layer_0_attn, layer_1_attn, ..., layer_N_attn]

viz.plot_layer_comparison(
    attention_weights_by_layer=attention_layers,
    tokens=tokens,
    save_path='layer_comparison.png'
)
```

#### Animate Attention Evolution

```python
# List of attention matrices at each generation step
attention_history = [step_0_attn, step_1_attn, ..., step_T_attn]

viz.animate_attention_evolution(
    attention_history=attention_history,
    tokens=tokens,
    save_path='attention_evolution.gif'
)
```

### Training Visualizer

#### Plot Loss Curves

```python
viz = TrainingVisualizer(figsize=(12, 8))

viz.plot_loss_curves(
    train_losses=[5.2, 4.8, 4.3, ...],
    val_losses=[5.5, 4.9, 4.5, ...],
    smoothing=0.9,                    # EMA smoothing factor
    save_path='loss_curves.png'
)
```

#### Plot Learning Rate Schedule

```python
learning_rates = [0.001, 0.0009, 0.0008, ...]

viz.plot_learning_rate(
    learning_rates=learning_rates,
    save_path='lr_schedule.png'
)
```

#### Plot Gradient Norms

```python
gradient_norms = [10.5, 8.3, 7.2, ...]

viz.plot_gradient_norms(
    gradient_norms=gradient_norms,
    clip_value=1.0,              # Show clipping threshold
    save_path='gradient_norms.png'
)
```

#### Create Training Dashboard

```python
metrics = {
    'train_loss': [...],
    'val_loss': [...],
    'learning_rate': [...],
    'gradient_norm': [...],
    'epoch_time': [...]
}

viz.plot_training_dashboard(
    metrics=metrics,
    save_path='dashboard.png'
)
```

#### Compare Multiple Runs

```python
runs = {
    'Baseline': [5.2, 4.8, 4.3, ...],
    'With Dropout': [5.3, 4.7, 4.1, ...],
    'Larger Model': [5.1, 4.5, 3.9, ...]
}

viz.compare_runs(
    runs=runs,
    metric_name='loss',
    save_path='comparison.png'
)
```

#### Analyze Convergence

```python
viz.plot_convergence(
    losses=[...],
    window=50,                  # Moving average window
    threshold=0.01,             # Convergence threshold
    save_path='convergence.png'
)
```

## 🔧 Integration with Training Loop

### PyTorch Example

```python
from training_visualizer import TrainingVisualizer
from attention_visualizer import AttentionVisualizer

# Initialize visualizers
train_viz = TrainingVisualizer()
attn_viz = AttentionVisualizer()

# Track metrics during training
metrics = {
    'train_loss': [],
    'val_loss': [],
    'learning_rate': [],
    'gradient_norm': []
}

for epoch in range(num_epochs):
    # Train
    train_loss = train_epoch(model, train_loader, optimizer)
    metrics['train_loss'].append(train_loss)

    # Validate
    val_loss = validate(model, val_loader)
    metrics['val_loss'].append(val_loss)

    # Track learning rate
    metrics['learning_rate'].append(optimizer.param_groups[0]['lr'])

    # Track gradient norm
    total_norm = 0
    for p in model.parameters():
        if p.grad is not None:
            total_norm += p.grad.data.norm(2).item() ** 2
    metrics['gradient_norm'].append(total_norm ** 0.5)

    # Visualize every N epochs
    if (epoch + 1) % 10 == 0:
        train_viz.plot_training_dashboard(
            metrics,
            save_path=f'dashboard_epoch_{epoch+1}.png'
        )

# Final visualization
train_viz.plot_training_dashboard(metrics, save_path='final_dashboard.png')

# Extract and visualize attention
with torch.no_grad():
    sample_input = next(iter(val_loader))
    attention_weights = extract_attention(model, sample_input)

attn_viz.plot_attention_head(
    attention_weights,
    tokens=tokenize(sample_input),
    layer=0,
    head=0,
    save_path='final_attention.png'
)
```

## 📊 Understanding Attention Patterns

### Common Patterns

**Diagonal Pattern:**
- Each token attends strongly to itself
- Indicates positional encoding is working

**Horizontal Lines:**
- Token attends uniformly to all positions
- May indicate uncertainty or averaging

**Vertical Lines:**
- Many tokens attend to same position
- Indicates important/special token (e.g., [SEP], punctuation)

**Block Patterns:**
- Attention within phrases or sentences
- Shows syntactic/semantic grouping

**Decay from Diagonal:**
- Strong attention to nearby tokens
- Common in lower layers (local patterns)

**Long-range Dependencies:**
- Attention across distant positions
- Common in higher layers (global patterns)

## 📈 Training Insights

### Healthy Training Signs

✅ **Loss steadily decreasing**
✅ **Train ≈ Val loss** (or val slightly higher)
✅ **Gradient norms stable**
✅ **Perplexity decreasing**

### Problem Indicators

❌ **Loss not decreasing:** LR too low, model too small
❌ **Loss exploding:** LR too high, need gradient clipping
❌ **Val >> Train:** Overfitting, add regularization
❌ **Loss oscillating:** LR too high, reduce it
❌ **Gradients vanishing:** Check initialization

## 🎨 Customization

### Custom Color Maps

```python
# Attention visualizer
viz = AttentionVisualizer(cmap='coolwarm')  # or 'plasma', 'magma', etc.

# Training visualizer
import matplotlib.pyplot as plt
plt.style.use('seaborn-v0_8-darkgrid')  # or any matplotlib style
```

### Figure Size

```python
viz = AttentionVisualizer(figsize=(14, 10))
viz = TrainingVisualizer(figsize=(16, 12))
```

### Save High-Resolution

```python
viz.plot_attention_head(..., save_path='attention.png')
# Saves at 300 DPI by default

# For presentations/papers
viz.plot_attention_head(..., save_path='attention.pdf')  # Vector format
```

## 🚀 Advanced Features

### Extract Attention from PyTorch Model

```python
def extract_attention_pytorch(model, input_ids):
    """Extract attention weights from PyTorch transformer."""
    model.eval()

    attention_weights = []

    def hook_fn(module, input, output):
        # Output format depends on your model
        # Usually: (attention_weights, context_layer)
        attention_weights.append(output[0].detach())

    # Register hooks on attention layers
    hooks = []
    for layer in model.transformer.h:
        hook = layer.attn.register_forward_hook(hook_fn)
        hooks.append(hook)

    # Forward pass
    with torch.no_grad():
        _ = model(input_ids)

    # Remove hooks
    for hook in hooks:
        hook.remove()

    return [w.cpu().numpy() for w in attention_weights]
```

### Custom Metrics Tracking

```python
class MetricsTracker:
    def __init__(self):
        self.metrics = {}

    def log(self, name, value):
        if name not in self.metrics:
            self.metrics[name] = []
        self.metrics[name].append(value)

    def get_all(self):
        return self.metrics

    def save(self, filepath):
        import json
        with open(filepath, 'w') as f:
            json.dump(self.metrics, f)

# Usage
tracker = MetricsTracker()

for epoch in range(num_epochs):
    tracker.log('train_loss', train_loss)
    tracker.log('val_loss', val_loss)
    tracker.log('learning_rate', lr)

# Visualize
viz.plot_training_dashboard(tracker.get_all())
tracker.save('metrics.json')
```

## 📄 Examples

See demo usage in each file:

```bash
# Run attention visualizer demo
python attention_visualizer.py

# Run training visualizer demo
python training_visualizer.py
```

## 🔗 Related

- Training implementations: `../1_full_transformer_pytorch/`, etc.
- Documentation: `../../docs/`
- Model implementations: `../`

## 📄 License

MIT License - Free for educational and commercial use

---

**Pro Tip:** Visualize attention patterns at different layers to understand what your model has learned at each level!
