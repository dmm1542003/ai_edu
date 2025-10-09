# Generation Strategies

Advanced text generation strategies for transformer models.

## Strategies Included

### 1. Sampling Methods
- **Greedy decoding**: Always pick highest probability token
- **Temperature sampling**: Control randomness with temperature parameter
- **Top-k sampling**: Sample from k most likely tokens
- **Top-p (nucleus) sampling**: Sample from smallest set with cumulative probability p
- **Combined top-k + top-p**: Use both constraints together

### 2. Beam Search
- Standard beam search
- Diverse beam search (multiple diverse hypotheses)
- Constrained beam search (force certain tokens)
- Length normalization
- N-gram blocking (reduce repetition)

### 3. Advanced Techniques
- Repetition penalty
- Frequency penalty
- Presence penalty
- Contrastive search
- Typical sampling

## Quick Start

### Temperature Sampling

```python
from sampling import TemperatureSampler

sampler = TemperatureSampler(temperature=0.8)
next_token_id = sampler.sample(logits)
```

### Top-k Sampling

```python
from sampling import TopKSampler

sampler = TopKSampler(k=50, temperature=0.9)
next_token_id = sampler.sample(logits)
```

### Top-p (Nucleus) Sampling

```python
from sampling import TopPSampler

sampler = TopPSampler(p=0.9, temperature=0.8)
next_token_id = sampler.sample(logits)
```

### Beam Search

```python
from beam_search import BeamSearch

beam_search = BeamSearch(
    beam_size=5,
    max_length=100,
    length_penalty=0.6,
    early_stopping=True
)

sequences = beam_search.search(
    model=model,
    input_ids=input_ids,
    eos_token_id=tokenizer.eos_token_id
)
```

## Installation

```bash
pip install -r requirements.txt
```

## Detailed Examples

### Generate with Multiple Strategies

```python
from sampling import generate_text

# Greedy
text_greedy = generate_text(
    model, tokenizer,
    prompt="Once upon a time",
    strategy="greedy",
    max_length=50
)

# Temperature
text_temp = generate_text(
    model, tokenizer,
    prompt="Once upon a time",
    strategy="temperature",
    temperature=0.8,
    max_length=50
)

# Top-k
text_topk = generate_text(
    model, tokenizer,
    prompt="Once upon a time",
    strategy="top_k",
    k=50,
    temperature=0.9,
    max_length=50
)

# Top-p
text_topp = generate_text(
    model, tokenizer,
    prompt="Once upon a time",
    strategy="top_p",
    p=0.9,
    temperature=0.8,
    max_length=50
)
```

### Beam Search Generation

```python
from beam_search import generate_with_beam_search

# Generate multiple candidates
candidates = generate_with_beam_search(
    model=model,
    tokenizer=tokenizer,
    prompt="The meaning of life is",
    num_beams=5,
    max_length=50,
    num_return_sequences=3,
    length_penalty=0.6
)

for i, candidate in enumerate(candidates):
    print(f"Candidate {i+1}: {candidate}")
```

### Compare Strategies

```python
from comparison import compare_strategies

results = compare_strategies(
    model=model,
    tokenizer=tokenizer,
    prompt="Artificial intelligence will",
    strategies=["greedy", "temp_0.7", "top_k_50", "top_p_0.9", "beam_5"],
    max_length=30
)

for strategy, text in results.items():
    print(f"\n{strategy}:")
    print(text)
```

## Understanding the Strategies

### Temperature

Controls randomness in generation:
- **Low (0.1-0.5)**: More focused, deterministic output
- **Medium (0.7-1.0)**: Balanced creativity and coherence
- **High (1.2-2.0)**: More random, creative output

### Top-k

Samples from the k most likely tokens:
- **Small k (10-20)**: More focused, less diverse
- **Medium k (40-60)**: Good balance
- **Large k (100+)**: More diverse, potentially less coherent

### Top-p (Nucleus)

Samples from smallest set with cumulative probability e p:
- **Low p (0.8-0.9)**: More focused
- **High p (0.95-0.99)**: More diverse
- Adapts to probability distribution shape

### Beam Search

Explores multiple hypotheses simultaneously:
- **Beam size**: Number of candidates to track (3-10 typical)
- **Length penalty**: Penalize longer sequences (< 1.0 favors shorter)
- **Best for**: Translation, summarization (where there's a "correct" output)
- **Not ideal for**: Open-ended creative generation

## Parameters Guide

| Parameter | Typical Range | Effect |
|-----------|---------------|--------|
| Temperature | 0.1-2.0 | Higher = more random |
| Top-k | 10-100 | Lower = more focused |
| Top-p | 0.8-0.99 | Lower = more focused |
| Beam size | 3-10 | Higher = better but slower |
| Length penalty | 0.5-1.5 | < 1 favors shorter, > 1 favors longer |
| Repetition penalty | 1.0-1.5 | Higher = less repetition |

## Recommended Settings by Task

### Creative Writing
```python
temperature=0.8, top_k=50, top_p=0.9, repetition_penalty=1.2
```

### Factual Q&A
```python
temperature=0.3, top_k=20, top_p=0.85
```

### Code Generation
```python
temperature=0.2, top_p=0.95, repetition_penalty=1.0
```

### Translation
```python
beam_search with beam_size=5, length_penalty=0.6
```

### Chatbot
```python
temperature=0.7, top_p=0.9, repetition_penalty=1.2
```

## Performance Tips

1. **Greedy is fastest** but least diverse
2. **Sampling is fast** and good for creative tasks
3. **Beam search is slower** but better for tasks with "correct" outputs
4. **Combine top-k and top-p** for best results in most cases
5. **Use repetition penalty** to reduce repetitive text

## Advanced: Custom Sampling

```python
from sampling import CustomSampler
import torch
import torch.nn.functional as F

class MyCustomSampler:
    def sample(self, logits):
        # Apply temperature
        logits = logits / 0.8

        # Apply custom filtering
        # ... your logic here ...

        # Sample
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        return next_token

# Use it
sampler = MyCustomSampler()
next_token = sampler.sample(model_logits)
```

## References

- "The Curious Case of Neural Text Degeneration" (Holtzman et al., 2019) - Top-p sampling
- "Hierarchical Neural Story Generation" (Fan et al., 2018) - Creative generation
- "Attention Is All You Need" (Vaswani et al., 2017) - Beam search in transformers

## License

MIT License
