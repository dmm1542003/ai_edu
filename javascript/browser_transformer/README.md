# Browser Transformer - TypeScript/JavaScript Implementation

A complete transformer implementation that runs entirely in the browser! Built with pure TypeScript (no heavy dependencies), this educational project lets you train and run language models directly in your web browser.

## 🎯 Features

- ✅ **Pure TypeScript** - No TensorFlow.js or heavy ML frameworks
- ✅ **Browser-Native** - Runs 100% client-side
- ✅ **Interactive Visualization** - Real-time attention heatmaps
- ✅ **Educational Focus** - Clear, documented code
- ✅ **Complete Implementation** - Training + inference + generation
- ✅ **WebWorker Support** - Background training without blocking UI
- ✅ **Mobile-Responsive** - Works on phones and tablets

## 🚀 Quick Start

### Option 1: Run the Demo (No Installation)

```bash
# Just open in browser
open demo/index.html
```

### Option 2: Development Setup

```bash
# Install dependencies
npm install

# Start development server
npm run dev

# Build for production
npm run build
```

### Option 3: Use in Your Project

```typescript
import { Transformer, Tokenizer, TopPSampler } from './src';

// Create a tiny transformer
const model = new Transformer({
  vocabSize: 256,
  maxSeqLen: 128,
  dModel: 128,
  nHeads: 4,
  nLayers: 2,
  dFF: 512,
  dropout: 0.1
});

// Train on text
const text = "Hello world! This is a transformer.";
await model.train(text, { epochs: 100 });

// Generate text
const output = model.generate("Hello", { maxLength: 20 });
console.log(output);
```

## 📁 Project Structure

```
browser_transformer/
├── src/
│   ├── core/
│   │   ├── tensor.ts           # Basic tensor operations
│   │   ├── attention.ts        # Multi-head self-attention
│   │   ├── feedforward.ts      # Feed-forward network
│   │   ├── embedding.ts        # Token + positional embeddings
│   │   ├── layer.ts            # Transformer layer
│   │   └── transformer.ts      # Complete model
│   ├── training/
│   │   ├── optimizer.ts        # Adam optimizer
│   │   ├── loss.ts             # Cross-entropy loss
│   │   └── trainer.ts          # Training loop
│   ├── generation/
│   │   ├── sampler.ts          # Sampling strategies
│   │   └── generator.ts        # Text generation
│   ├── utils/
│   │   ├── tokenizer.ts        # Simple BPE tokenizer
│   │   ├── math.ts             # Math utilities
│   │   └── visualization.ts    # Attention viz
│   └── index.ts                # Main exports
├── demo/
│   ├── index.html              # Interactive demo
│   ├── app.ts                  # Demo application
│   ├── visualizer.ts           # Attention visualizer
│   └── styles.css              # Styling
├── examples/
│   ├── basic-training.ts       # Training example
│   ├── text-generation.ts      # Generation example
│   └── attention-viz.ts        # Visualization example
└── tests/
    ├── tensor.test.ts          # Tensor tests
    ├── attention.test.ts       # Attention tests
    └── transformer.test.ts     # Integration tests
```

## 🎓 What You'll Learn

### Core Concepts
1. **Tensor Operations** - Matrix multiplication, broadcasting, gradients
2. **Self-Attention** - Scaled dot-product attention mechanism
3. **Multi-Head Attention** - Parallel attention projections
4. **Feed-Forward Networks** - Position-wise transformations
5. **Layer Normalization** - Stabilizing deep networks
6. **Positional Encoding** - Adding sequence position information

### Training
1. **Backpropagation** - Computing gradients through the network
2. **Adam Optimizer** - Adaptive learning rate optimization
3. **Cross-Entropy Loss** - Language modeling objective
4. **Gradient Clipping** - Preventing exploding gradients

### Generation
1. **Autoregressive Sampling** - Generating text token by token
2. **Temperature Sampling** - Controlling randomness
3. **Top-k Sampling** - Limiting to top tokens
4. **Top-p (Nucleus) Sampling** - Dynamic vocabulary truncation

## 💡 Examples

### Example 1: Train a Character-Level Model

```typescript
import { Transformer, CharTokenizer } from './src';

// Character-level tokenizer
const tokenizer = new CharTokenizer();
const text = "To be or not to be, that is the question.";

// Small model (runs fast in browser)
const model = new Transformer({
  vocabSize: tokenizer.vocabSize,
  maxSeqLen: 64,
  dModel: 64,
  nHeads: 4,
  nLayers: 2,
  dFF: 256
});

// Train
const trainer = new Trainer(model, tokenizer);
await trainer.train(text, {
  epochs: 200,
  batchSize: 16,
  learningRate: 0.001,
  onProgress: (epoch, loss) => {
    console.log(`Epoch ${epoch}: Loss = ${loss}`);
  }
});

// Generate
const generated = model.generate("To be", {
  maxLength: 30,
  temperature: 0.8
});

console.log(generated);
```

### Example 2: Visualize Attention

```typescript
import { AttentionVisualizer } from './src/utils';

// Get attention weights from model
const attentionWeights = model.getAttentionWeights();

// Visualize
const viz = new AttentionVisualizer('canvas-id');
viz.plotAttention(attentionWeights, {
  layer: 0,
  head: 0,
  tokens: ["Hello", "world", "!"],
  colormap: "viridis"
});
```

### Example 3: Different Sampling Strategies

```typescript
import { GreedySampler, TopKSampler, TopPSampler } from './src/generation';

// Greedy (deterministic)
const greedy = new GreedySampler();
const text1 = model.generate("Once upon a time", { sampler: greedy });

// Top-k sampling
const topk = new TopKSampler(40);
const text2 = model.generate("Once upon a time", { sampler: topk });

// Nucleus sampling (recommended)
const nucleus = new TopPSampler(0.9, 0.8); // p=0.9, temp=0.8
const text3 = model.generate("Once upon a time", { sampler: nucleus });
```

## 📊 Model Sizes

Recommended configurations for browser training:

| Size | Layers | dModel | Heads | Parameters | Training Time* |
|------|--------|--------|-------|------------|----------------|
| Nano | 2 | 64 | 4 | ~50K | ~2 minutes |
| Tiny | 2 | 128 | 4 | ~200K | ~5 minutes |
| Small | 4 | 256 | 8 | ~1.5M | ~30 minutes |
| Medium | 6 | 512 | 8 | ~10M | ~3 hours |

*On modern laptop (Chrome/Firefox). Use WebWorkers for larger models.

## 🎨 Interactive Demo Features

The included demo (`demo/index.html`) provides:

1. **Live Training** - Watch loss decrease in real-time
2. **Attention Heatmaps** - See what the model focuses on
3. **Parameter Controls** - Adjust temperature, top-k, top-p
4. **Training Progress** - Loss curves and statistics
5. **Model Inspector** - Explore layer activations
6. **Export/Import** - Save trained models to local storage

## 🧪 Running Tests

```bash
# Run all tests
npm test

# Run specific test
npm test tensor.test.ts

# Watch mode
npm test -- --watch
```

## 🔧 Browser Compatibility

- ✅ Chrome 90+
- ✅ Firefox 88+
- ✅ Safari 14+
- ✅ Edge 90+
- ⚠️ Mobile browsers (may be slower for large models)

## ⚡ Performance Tips

1. **Start Small** - Use nano/tiny models first
2. **WebWorkers** - Train in background thread
3. **Batch Size** - Smaller batches = less memory
4. **Sequence Length** - Shorter sequences train faster
5. **Local Storage** - Cache trained models
6. **WebAssembly** - Consider WASM for compute-heavy ops (future)

## 📖 Learning Resources

### Included Documentation
- `docs/architecture.md` - Transformer architecture explained
- `docs/attention.md` - Self-attention deep dive
- `docs/training.md` - Training tips and tricks
- `docs/generation.md` - Text generation strategies

### External Resources
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Let's Build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY)

## 🤝 Contributing

This is an educational project! Contributions welcome:
- Add new sampling strategies
- Improve visualizations
- Add more examples
- Optimize performance
- Write tutorials

## 📄 License

MIT License - Free for educational and commercial use

## 🙏 Acknowledgments

- Inspired by nanoGPT, GPT-2, and the Transformer paper
- Built for learners who want to understand transformers deeply
- Part of the Educational LLM Implementations project

---

**Ready to explore?** Open `demo/index.html` and start training your first browser-based transformer! 🚀
