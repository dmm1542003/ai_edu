# Full Transformer Language Model - PyTorch

A complete, educational implementation of a decoder-only transformer language model (similar to GPT) using PyTorch. This implementation prioritizes clarity and educational value with extensive documentation.

## 🎯 What You'll Learn

This implementation demonstrates:
- **Self-Attention Mechanism**: How models focus on different parts of input
- **Multi-Head Attention**: Parallel attention for learning diverse relationships
- **Positional Encoding**: Adding sequence order information
- **Feed-Forward Networks**: Position-wise transformations
- **Residual Connections & Layer Normalization**: Training stability
- **Autoregressive Generation**: Predicting one token at a time
- **Training Loop**: Complete pipeline from data to trained model

## 📁 Files

```
1_full_transformer_pytorch/
├── model.py           # Complete transformer implementation with detailed comments
├── train.py           # Training script with checkpointing
├── generate.py        # Text generation with multiple sampling strategies
├── requirements.txt   # Python dependencies
├── README.md          # This file
├── data/              # Dataset directory (created automatically)
├── checkpoints/       # Model checkpoints (created during training)
└── training_plot.png  # Loss curves (generated after training)
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train a Model

Start with the smallest model (nano) for quick experimentation:

```bash
# Train on Shakespeare dataset (downloads automatically)
python train.py --dataset shakespeare --config nano --epochs 50 --batch_size 64

# Training configurations:
# nano:   500K params,   ~10 min on CPU
# tiny:   3M params,     ~1 hour on CPU
# small:  15M params,    ~6 hours on CPU (GPU recommended)
# medium: 85M params,    GPU required
```

### 3. Generate Text

```bash
# Interactive mode
python generate.py --checkpoint checkpoints/best_model.pt --interactive

# Single generation
python generate.py --checkpoint checkpoints/best_model.pt \
    --prompt "Once upon a time" \
    --length 200 \
    --temperature 0.8
```

## 📚 Detailed Usage

### Training Options

```bash
python train.py \
    --dataset shakespeare \        # Dataset name or path to .txt file
    --config small \                # Model size: nano, tiny, small, medium
    --batch_size 64 \               # Batch size (reduce if OOM)
    --block_size 128 \              # Sequence length
    --epochs 50 \                   # Training epochs
    --lr 3e-4 \                     # Learning rate
    --device cuda \                 # Device: auto, cuda, cpu
    --checkpoint_dir checkpoints \  # Where to save models
    --save_every 10                 # Save checkpoint frequency
```

### Using Your Own Data

```bash
# Create a text file with your data
echo "Your custom training text here..." > my_data.txt

# Train on it
python train.py --dataset my_data.txt --config nano --epochs 30
```

### Generation Strategies

The model supports multiple text generation strategies:

#### Temperature Sampling
Controls randomness:
- `0.1-0.5`: Focused, deterministic outputs
- `0.8-1.0`: Balanced creativity
- `1.0-2.0`: Very creative, diverse outputs

```bash
python generate.py --checkpoint checkpoints/best_model.pt \
    --prompt "The future of AI is" \
    --temperature 0.3  # More focused
```

#### Top-K Sampling
Only sample from the K most likely tokens:

```bash
python generate.py --checkpoint checkpoints/best_model.pt \
    --prompt "In a world where" \
    --top_k 50  # Consider top 50 tokens
```

#### Top-P (Nucleus) Sampling
Sample from smallest set of tokens with cumulative probability > P:

```bash
python generate.py --checkpoint checkpoints/best_model.pt \
    --prompt "The meaning of life" \
    --top_p 0.9  # Nucleus sampling
```

#### Repetition Penalty
Reduce repetitive text:

```bash
python generate.py --checkpoint checkpoints/best_model.pt \
    --prompt "Hello world" \
    --repetition_penalty 1.2  # Penalize repetition
```

### Interactive Mode

```bash
python generate.py --checkpoint checkpoints/best_model.pt --interactive
```

In interactive mode:
- Type prompts to generate text
- Use `config` to view/change settings
- Use `set temperature=0.9` to adjust parameters
- Use `quit` to exit

## 🔧 Integration with AI Assistant

### Method 1: Direct Import

```python
from generate import TextGenerator

# Initialize
generator = TextGenerator('checkpoints/best_model.pt', device='cuda')

# Generate text
output = generator.generate(
    prompt="Tell me about",
    max_length=200,
    temperature=0.8
)
print(output)
```

### Method 2: Using LLM Backend API

```python
from generate import LLMBackend

# Initialize
llm = LLMBackend('checkpoints/best_model.pt')

# Simple completion
response = llm.complete("The future of AI is", max_tokens=150)

# Chat-style interaction
context = "You are a helpful assistant."
response = llm.chat("What is machine learning?", context=context)
```

### Method 3: REST API (for remote use)

Create a simple Flask API:

```python
# api.py
from flask import Flask, request, jsonify
from generate import TextGenerator

app = Flask(__name__)
generator = TextGenerator('checkpoints/best_model.pt')

@app.route('/generate', methods=['POST'])
def generate():
    data = request.json
    prompt = data.get('prompt', '')
    max_length = data.get('max_length', 200)
    temperature = data.get('temperature', 0.8)

    output = generator.generate(prompt, max_length, temperature)
    return jsonify({'text': output})

if __name__ == '__main__':
    app.run(port=5000)
```

Run with: `python api.py`

Use in your AI assistant:
```python
import requests

response = requests.post('http://localhost:5000/generate', json={
    'prompt': 'Hello, how are you?',
    'max_length': 100,
    'temperature': 0.7
})
print(response.json()['text'])
```

## 🧪 Model Architecture Details

### Nano Configuration (Default for Learning)
```python
{
    'd_model': 128,      # Embedding dimension
    'num_heads': 4,      # Attention heads
    'num_layers': 2,     # Transformer blocks
    'd_ff': 512,         # Feed-forward dimension
    'max_len': 256,      # Maximum sequence length
}
```

### Scaling Up
| Config | d_model | heads | layers | params | Best for |
|--------|---------|-------|--------|--------|----------|
| nano   | 128     | 4     | 2      | ~500K  | Learning, CPU training |
| tiny   | 256     | 8     | 4      | ~3M    | Small datasets, quick experiments |
| small  | 512     | 8     | 6      | ~15M   | Medium datasets, GPU training |
| medium | 768     | 12    | 12     | ~85M   | Large datasets, multi-GPU |

## 📊 Understanding the Code

### Key Components Explained

#### 1. Multi-Head Attention (`model.py:35-110`)
```python
# Breaks input into multiple "heads" that learn different patterns
Q = self.W_q(x)  # Query: What am I looking for?
K = self.W_k(x)  # Key: What do I contain?
V = self.W_v(x)  # Value: What do I output?

scores = Q @ K.T / sqrt(d_k)  # Attention scores
attention = softmax(scores) @ V  # Weighted combination
```

#### 2. Causal Masking (`model.py:286-293`)
```python
# Prevents model from "cheating" by looking at future tokens
# For position i, can only attend to positions <= i
mask = torch.tril(torch.ones(seq_len, seq_len))
```

#### 3. Autoregressive Generation (`model.py:317-355`)
```python
# Generate one token at a time
for _ in range(max_new_tokens):
    logits = model(current_sequence)
    next_token = sample(logits[-1])  # Sample from last position
    current_sequence = cat([current_sequence, next_token])
```

## 🐛 Troubleshooting

### Out of Memory
```bash
# Reduce batch size
python train.py --batch_size 32

# Use smaller model
python train.py --config nano

# Reduce sequence length
python train.py --block_size 64
```

### Training is Slow
```bash
# Use GPU
python train.py --device cuda

# Reduce model size
python train.py --config tiny

# Increase batch size (if memory allows)
python train.py --batch_size 128
```

### Poor Generation Quality
1. Train longer (more epochs)
2. Use larger model
3. Increase training data
4. Tune temperature/sampling parameters
5. Reduce repetition_penalty if text is too constrained

### Model Overfitting
- Add dropout: Modify `dropout` in model configs
- Use more training data
- Train with smaller model
- Stop training earlier (monitor validation loss)

## 📈 Expected Results

### After Training on Shakespeare (nano model, 50 epochs):

**Initial (random) output:**
```
aelkjad asdf asdf asdf asdf
```

**After 10 epochs:**
```
The king is dead and the king
```

**After 50 epochs:**
```
The king is dead and I will not be a man of the world.
I have no more than the world of the world.
```

Quality improves with:
- Larger models
- More training data
- Longer training
- Better hyperparameters

## 🎓 Learning Exercises

1. **Modify Architecture**
   - Change number of layers/heads
   - Add/remove dropout
   - Implement sparse attention

2. **Experiment with Data**
   - Try different datasets
   - Mix multiple text sources
   - Implement custom tokenization

3. **Improve Training**
   - Implement gradient accumulation
   - Add learning rate warmup
   - Try different optimizers

4. **Enhance Generation**
   - Implement beam search
   - Add constrained generation
   - Create ensemble models

## 📖 Further Reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Original transformer paper
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) - Visual explanations
- [nanoGPT](https://github.com/karpathy/nanoGPT) - Minimalist GPT implementation by Andrej Karpathy

## 🤝 Contributing

Feel free to:
- Add new features
- Improve documentation
- Fix bugs
- Share training results

## 📄 License

MIT License - Free for educational and commercial use
