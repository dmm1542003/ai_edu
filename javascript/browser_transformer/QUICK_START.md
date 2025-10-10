# Quick Start Guide

Get your browser transformer running in 5 minutes!

## Option 1: No Installation Demo

The simplest way to try it out:

1. Open `demo/index.html` directly in your browser
2. Click "Create Model"
3. Click "Start Training"
4. Enter a prompt and click "Generate"

That's it! No npm install, no build steps needed.

## Option 2: Development Setup

For a proper development environment:

```bash
# Install dependencies
npm install

# Start development server (with hot reload)
npm run dev
```

Open http://localhost:1234 in your browser.

## First Steps

### 1. Create Your First Model

```typescript
import { Transformer, CharTokenizer } from './src';

// Create a nano model (fast!)
const model = new Transformer({
  vocabSize: 256,
  maxSeqLen: 128,
  dModel: 64,
  nHeads: 4,
  nLayers: 2,
  dFF: 256
});

console.log('Model has', model.countParameters(), 'parameters');
```

### 2. Train on Shakespeare

```typescript
const text = `
  To be, or not to be, that is the question:
  Whether 'tis nobler in the mind to suffer...
`;

// Create tokenizer
const tokenizer = new CharTokenizer();
tokenizer.train(text);

// Encode text
const ids = tokenizer.encode(text);

// Simple training loop
for (let epoch = 0; epoch < 100; epoch++) {
  const loss = model.computeLoss(ids.slice(0, -1), ids.slice(1));

  if (epoch % 10 === 0) {
    console.log(`Epoch ${epoch}, Loss: ${loss.toFixed(4)}`);
  }
}
```

### 3. Generate Text

```typescript
// Start with a prompt
const prompt = "To be";
const promptIds = tokenizer.encode(prompt);

// Generate continuation
const generated = model.generate(promptIds, 50, 0.8);

// Decode to text
const text = tokenizer.decode(generated);
console.log(text);
```

## Tips for Browser Training

1. **Start Small**: Use nano or tiny models first
2. **Keep Sequences Short**: 64-128 tokens max
3. **Use WebWorkers**: For larger models, train in background
4. **Save Models**: Use `model.toJSON()` and localStorage
5. **Monitor Memory**: Check browser DevTools

## Model Size Guide

| Size | Training Time | Best For |
|------|---------------|----------|
| Nano | ~2 min | Quick experiments |
| Tiny | ~5 min | Learning, demos |
| Small | ~30 min | Serious projects |

## Common Issues

**Model training is slow**
- Try a smaller model size
- Reduce max sequence length
- Use fewer epochs

**"Out of memory" error**
- Reduce model dimension (dModel)
- Reduce batch size
- Close other browser tabs

**Generation produces gibberish**
- Train for more epochs
- Lower temperature (0.7-0.9)
- Try different prompts

## Next Steps

- Read the full README.md
- Check out examples/ directory
- Experiment with different architectures
- Try visualizing attention patterns

## Need Help?

- Check the examples/ folder for more code
- Read architecture documentation in docs/
- Open an issue on GitHub

Happy transforming! 🚀
