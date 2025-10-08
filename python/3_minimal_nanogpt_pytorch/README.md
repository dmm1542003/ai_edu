# Minimal NanoGPT - PyTorch

A compact, ~200-line transformer implementation that's easy to understand and modify. Perfect for learning the essentials without getting lost in details.

## 🎯 What Makes This "Minimal"?

- **Single file**: Everything in `nanogpt.py`
- **~200 lines**: Core concepts without bloat
- **Simple training**: Built-in training loop
- **No abstractions**: Direct, readable code
- **Character-level**: No complex tokenizer needed

## 🚀 Quick Start

```bash
# Install PyTorch (if not already installed)
pip install torch numpy

# Train (downloads Shakespeare automatically)
python nanogpt.py

# Generate text
python generate.py
```

That's it! No config files, no separate scripts.

## 📚 Perfect For Learning

### What You'll See Clearly:

1. **Attention Head** (~20 lines)
   ```python
   scores = q @ k.transpose(-2, -1) * (C ** -0.5)
   scores = scores.masked_fill(self.mask[:T, :T] == 0, float('-inf'))
   return softmax(scores) @ v
   ```

2. **Transformer Block** (~15 lines)
   ```python
   x = x + self.attn(self.ln1(x))  # Attention with residual
   x = x + self.ffwd(self.ln2(x))  # Feed-forward with residual
   ```

3. **Generation** (~10 lines)
   ```python
   logits, _ = model(context)
   probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
   next_token = torch.multinomial(probs, num_samples=1)
   ```

## 🔧 Easy to Modify

### Change Model Size
```python
model = NanoGPT(
    vocab_size=vocab_size,
    d_model=256,        # Increase for bigger model
    num_heads=8,        # More heads = more attention patterns
    num_layers=6,       # Deeper model
    max_len=512,        # Longer sequences
)
```

### Experiment with Training
```python
# In nanogpt.py main()
batch_size = 32          # Reduce if OOM
block_size = 64          # Sequence length
learning_rate = 1e-3     # Tune learning
max_iters = 10000        # Train longer
```

### Try Different Data
```python
# Replace Shakespeare with your own text
with open('my_data.txt', 'r') as f:
    text = f.read()
```

## 📊 Expected Performance

Training on CPU for ~10 minutes:
- Loss: ~1.5
- Quality: Recognizable Shakespeare-like text

Training for 1 hour:
- Loss: ~1.0
- Quality: Grammatically correct sentences

## 🎓 Learning Path

1. **Read the code top-to-bottom** - It's designed to be readable
2. **Run it** - See it work
3. **Modify it** - Change parameters, see what happens
4. **Break it** - Understanding errors deepens learning
5. **Rebuild it** - Try coding it from scratch

## 🆚 Comparison with Full Version

| Feature | Minimal NanoGPT | Full Transformer |
|---------|----------------|------------------|
| Lines of code | ~200 | ~800 |
| Files | 2 | 4+ |
| Config system | Inline | Separate configs |
| Tokenizer | Simple char-level | Extensible |
| Training loop | Built-in | Separate script |
| Best for | Learning, quick experiments | Production, research |

## 💡 Common Experiments

### 1. Make it Tiny
```python
# Ultra-small model for testing
d_model=64, num_heads=2, num_layers=2
# Trains in minutes!
```

### 2. Make it Bigger
```python
# More powerful model
d_model=512, num_heads=8, num_layers=12
# Needs GPU!
```

### 3. Different Data Types
- **Code**: Train on Python/JavaScript files
- **Poetry**: Train on poems
- **Dialogue**: Train on movie scripts
- **Custom**: Your own domain text

### 4. Temperature Play
```python
# In generate.py
temperature=0.5  # Conservative, repetitive
temperature=1.0  # Balanced
temperature=1.5  # Creative, chaotic
```

## 🐛 Troubleshooting

**Out of memory?**
```python
batch_size = 16  # Reduce this
block_size = 64  # Or this
```

**Training too slow?**
```python
max_iters = 1000  # Fewer iterations
eval_interval = 100  # Evaluate less often
```

**Poor quality?**
- Train longer (`max_iters`)
- Use bigger model (`d_model`, `num_layers`)
- More data
- Better data (clean, consistent)

## 📖 Next Steps

After mastering this:
1. Check out the full PyTorch implementation (more features)
2. Try the NumPy version (see the math clearly)
3. Read the transformer paper "Attention Is All You Need"
4. Build your own variant!

## 🤝 Integration

Use in your AI assistant:
```python
from nanogpt import NanoGPT

# Load model
model = NanoGPT(vocab_size=65)
model.load_state_dict(torch.load('nanogpt_model.pt')['model'])

# Generate
def complete(prompt):
    context = torch.tensor([encode(prompt)])
    output = model.generate(context, max_new_tokens=100)
    return decode(output[0].tolist())
```

## 📄 License

MIT - Use it however you want!

---

**Remember**: The best way to learn is to read, run, break, and rebuild! 🚀
