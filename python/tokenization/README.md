# Tokenization Implementations

Educational implementations of popular tokenization algorithms from scratch.

## Algorithms Included

### 1. Byte Pair Encoding (BPE)
- Original algorithm used in GPT-2
- Iteratively merges most frequent byte pairs
- Language-agnostic subword tokenization
- Implementation: `bpe.py`

### 2. WordPiece
- Used in BERT
- Similar to BPE but based on likelihood
- Better for masked language modeling
- Implementation: `wordpiece.py`

### 3. Unigram
- Probabilistic subword tokenization
- Used in models like T5
- Implementation: `unigram.py`

## Quick Start

### Train a BPE Tokenizer

```python
from bpe import BPETokenizer

# Train on text data
tokenizer = BPETokenizer(vocab_size=5000)
tokenizer.train(corpus="path/to/text.txt")

# Or train on list of texts
texts = ["Hello world", "This is a test", ...]
tokenizer.train(corpus=texts)

# Encode/decode
ids = tokenizer.encode("Hello world!")
print(f"Token IDs: {ids}")
print(f"Decoded: {tokenizer.decode(ids)}")

# Save/load
tokenizer.save("tokenizer.json")
tokenizer = BPETokenizer.load("tokenizer.json")
```

### Train a WordPiece Tokenizer

```python
from wordpiece import WordPieceTokenizer

# Train tokenizer
tokenizer = WordPieceTokenizer(vocab_size=30000)
tokenizer.train(corpus="path/to/text.txt")

# Encode with special tokens
ids = tokenizer.encode("[CLS] Hello world [SEP]", add_special_tokens=True)

# Get tokens
tokens = tokenizer.tokenize("Hello world")
print(tokens)  # ['Hello', '##world'] or similar
```

## Installation

```bash
pip install -r requirements.txt
```

## Features

### BPE Tokenizer
- Train from scratch on custom text
- Configurable vocabulary size
- Byte-level encoding (handles any text)
- Special tokens support
- Fast encoding/decoding
- Save/load functionality
- Compatible with GPT-style models

### WordPiece Tokenizer
- Train from scratch
- Subword prefixing (##)
- Special tokens ([CLS], [SEP], [MASK], etc.)
- Unknown token handling
- BERT-compatible
- Likelihood-based merging

### Unigram Tokenizer
- Probabilistic approach
- SentencePiece-style
- Multiple segmentation options
- Character fallback

## Comparison

| Feature | BPE | WordPiece | Unigram |
|---------|-----|-----------|---------|
| Training | Frequency-based | Likelihood-based | Probability-based |
| Speed | Fast | Medium | Slower |
| Used in | GPT-2/3, RoBERTa | BERT, DistilBERT | T5, mBART |
| Byte-level |  | L |  (via SentencePiece) |
| Deterministic |  |  | L (multiple options) |

## Training Your Own Tokenizer

### Prepare Training Data

```python
# From text file
corpus = "path/to/large_text.txt"

# From multiple files
import glob
files = glob.glob("data/*.txt")
corpus = "\n".join([open(f).read() for f in files])

# From dataset
texts = ["sentence 1", "sentence 2", ...]
```

### Train BPE

```python
from bpe import BPETokenizer

tokenizer = BPETokenizer(
    vocab_size=10000,           # Target vocabulary size
    min_frequency=2,            # Minimum pair frequency
    special_tokens=["<PAD>", "<UNK>", "<BOS>", "<EOS>"],
    byte_level=True             # Use byte-level BPE
)

# Train
tokenizer.train(
    corpus=corpus,
    show_progress=True
)

# Test
test_text = "This is a test sentence."
ids = tokenizer.encode(test_text)
decoded = tokenizer.decode(ids)
print(f"Original: {test_text}")
print(f"Token IDs: {ids}")
print(f"Decoded: {decoded}")

# Save
tokenizer.save("my_tokenizer.json")
```

### Train WordPiece

```python
from wordpiece import WordPieceTokenizer

tokenizer = WordPieceTokenizer(
    vocab_size=30000,
    special_tokens={
        "pad": "[PAD]",
        "unk": "[UNK]",
        "cls": "[CLS]",
        "sep": "[SEP]",
        "mask": "[MASK]"
    },
    prefix="##"                 # Subword prefix
)

tokenizer.train(
    corpus=corpus,
    show_progress=True
)

# Test
tokens = tokenizer.tokenize("tokenization example")
print(f"Tokens: {tokens}")

ids = tokenizer.encode("Hello, world!")
print(f"IDs: {ids}")

# Save
tokenizer.save("wordpiece_tokenizer.json")
```

## Understanding the Output

### BPE Example

```python
# Input: "tokenization"
# Possible output: ["token", "ization"]
# Or with byte-level: ["tok", "en", "ization"]
```

### WordPiece Example

```python
# Input: "tokenization"
# Possible output: ["token", "##ization"]
# The ## indicates a subword continuation
```

## Advanced Usage

### Custom Preprocessing

```python
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text

tokenizer = BPETokenizer(preprocessor=preprocess)
```

### Vocabulary Analysis

```python
# Get vocabulary
vocab = tokenizer.get_vocab()
print(f"Vocabulary size: {len(vocab)}")

# Get merge rules
merges = tokenizer.get_merges()
print(f"Number of merges: {len(merges)}")

# Get token frequency
token_freq = tokenizer.get_token_frequency()
```

### Batch Encoding

```python
texts = ["sentence 1", "sentence 2", "sentence 3"]

# Encode batch
ids_batch = tokenizer.encode_batch(
    texts,
    max_length=128,
    padding=True,
    truncation=True
)

# Decode batch
decoded = tokenizer.decode_batch(ids_batch)
```

## Examples

### Example 1: Train on Shakespeare

```bash
cd examples/
python train_bpe_shakespeare.py
```

### Example 2: Compare Tokenizers

```bash
python compare_tokenizers.py
```

### Example 3: Visualize Tokenization

```bash
python visualize_tokens.py --text "Your text here"
```

## Integration with Transformers

### Using Your Tokenizer with PyTorch

```python
from bpe import BPETokenizer
import torch

# Load tokenizer
tokenizer = BPETokenizer.load("tokenizer.json")

# Create dataset
class TextDataset(torch.utils.data.Dataset):
    def __init__(self, texts, tokenizer, max_length=128):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        ids = self.tokenizer.encode(text)

        # Pad or truncate
        if len(ids) < self.max_length:
            ids = ids + [self.tokenizer.pad_token_id] * (self.max_length - len(ids))
        else:
            ids = ids[:self.max_length]

        return torch.tensor(ids)

# Use in training
dataset = TextDataset(texts, tokenizer)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=32)
```

## Performance Tips

1. **Vocabulary Size**: Larger vocabs = fewer tokens but more parameters
   - GPT-2: 50,257
   - BERT: 30,522
   - Small models: 5,000-10,000

2. **Training Data**: More diverse data = better generalization
   - Minimum: 1MB text
   - Recommended: 100MB+
   - Optimal: 1GB+

3. **Byte-level BPE**: Better for handling rare characters and multilingual text

4. **Special Tokens**: Always include:
   - `<PAD>`: Padding
   - `<UNK>`: Unknown tokens
   - `<BOS>`/`<EOS>`: Sequence boundaries

## Testing Your Tokenizer

```python
# Test cases
test_cases = [
    "Hello, world!",
    "Testing 123",
    "émojis =
",
    "CamelCaseWords",
    "hyphenated-words",
    "numbers: 3.14159"
]

for text in test_cases:
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)

    print(f"Input:   {text}")
    print(f"Tokens:  {tokenizer.tokenize(text)}")
    print(f"IDs:     {ids}")
    print(f"Decoded: {decoded}")
    print(f"Match:   {text == decoded}\n")
```

## References

- [BPE Paper](https://arxiv.org/abs/1508.07909) - Neural Machine Translation of Rare Words with Subword Units
- [WordPiece Paper](https://arxiv.org/abs/1609.08144) - Japanese and Korean Voice Search
- [SentencePiece](https://github.com/google/sentencepiece) - Unsupervised text tokenizer
- [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers) - Fast tokenization library

## License

MIT License - Free for educational and commercial use
