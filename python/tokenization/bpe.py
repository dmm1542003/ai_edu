"""
Byte Pair Encoding (BPE) Tokenizer from Scratch

Educational implementation of BPE as used in GPT-2 and other models.
Based on the original paper: "Neural Machine Translation of Rare Words with Subword Units"
"""

import json
import re
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Optional, Union


class BPETokenizer:
    """
    Byte Pair Encoding tokenizer implementation from scratch.

    BPE iteratively merges the most frequent pair of tokens in the corpus.
    """

    def __init__(
        self,
        vocab_size: int = 5000,
        special_tokens: Optional[List[str]] = None,
        byte_level: bool = True,
        min_frequency: int = 2
    ):
        """
        Args:
            vocab_size: Target vocabulary size
            special_tokens: List of special tokens (e.g., ["<PAD>", "<UNK>", "<BOS>", "<EOS>"])
            byte_level: Use byte-level BPE (handles any Unicode character)
            min_frequency: Minimum frequency for a pair to be merged
        """
        self.vocab_size = vocab_size
        self.byte_level = byte_level
        self.min_frequency = min_frequency

        # Special tokens
        if special_tokens is None:
            special_tokens = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
        self.special_tokens = special_tokens

        # Vocabulary and merges
        self.vocab = {}  # token -> id
        self.merges = []  # list of (pair, merged_token)
        self.reverse_vocab = {}  # id -> token

        # Initialize special tokens
        for i, token in enumerate(self.special_tokens):
            self.vocab[token] = i
            self.reverse_vocab[i] = token

        # Byte to character mapping for byte-level BPE
        if self.byte_level:
            self._init_byte_level()

    def _init_byte_level(self):
        """Initialize byte-level BPE vocabulary."""
        # Add all bytes as initial tokens (after special tokens)
        self.byte_vocab = {}
        self.byte_reverse = {}

        # Create printable representation of bytes
        for i in range(256):
            # Use Unicode private use area for bytes
            char = chr(i + 256) if i >= 128 else chr(i)
            self.byte_vocab[i] = char
            self.byte_reverse[char] = i

    def _encode_bytes(self, text: str) -> List[str]:
        """Convert text to byte-level tokens."""
        return [self.byte_vocab[b] for b in text.encode('utf-8')]

    def _decode_bytes(self, tokens: List[str]) -> str:
        """Convert byte-level tokens back to text."""
        bytes_list = []
        for token in tokens:
            for char in token:
                if char in self.byte_reverse:
                    bytes_list.append(self.byte_reverse[char])
        return bytes(bytes_list).decode('utf-8', errors='replace')

    def _get_word_freqs(self, corpus: Union[str, List[str]]) -> Dict[Tuple[str, ...], int]:
        """
        Count word frequencies and split into characters/bytes.

        Returns:
            Dict mapping word tuples to their frequency
        """
        if isinstance(corpus, str):
            # Load from file or treat as text
            try:
                with open(corpus, 'r', encoding='utf-8') as f:
                    text = f.read()
            except FileNotFoundError:
                text = corpus
        else:
            text = " ".join(corpus)

        # Tokenize by whitespace (simple word splitting)
        words = text.split()
        word_freqs = Counter(words)

        # Split words into characters/bytes
        split_word_freqs = {}
        for word, freq in word_freqs.items():
            if self.byte_level:
                split = tuple(self._encode_bytes(word))
            else:
                split = tuple(word)

            split_word_freqs[split] = freq

        return split_word_freqs

    def _get_pair_freqs(self, word_freqs: Dict[Tuple[str, ...], int]) -> Dict[Tuple[str, str], int]:
        """Count frequency of adjacent pairs in the vocabulary."""
        pair_freqs = defaultdict(int)

        for word, freq in word_freqs.items():
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                pair_freqs[pair] += freq

        return pair_freqs

    def _merge_pair(
        self,
        pair: Tuple[str, str],
        word_freqs: Dict[Tuple[str, ...], int]
    ) -> Dict[Tuple[str, ...], int]:
        """Merge all occurrences of a pair in the vocabulary."""
        new_word_freqs = {}

        for word, freq in word_freqs.items():
            new_word = []
            i = 0

            while i < len(word):
                # Check if we can merge
                if i < len(word) - 1 and (word[i], word[i + 1]) == pair:
                    # Merge the pair
                    new_word.append(word[i] + word[i + 1])
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1

            new_word_freqs[tuple(new_word)] = freq

        return new_word_freqs

    def train(
        self,
        corpus: Union[str, List[str]],
        show_progress: bool = True
    ):
        """
        Train the BPE tokenizer on a corpus.

        Args:
            corpus: Text file path, text string, or list of strings
            show_progress: Print training progress
        """
        if show_progress:
            print("Training BPE tokenizer...")
            print(f"Target vocabulary size: {self.vocab_size}")

        # Get initial word frequencies (split into characters/bytes)
        word_freqs = self._get_word_freqs(corpus)

        # Build initial vocabulary from characters/bytes
        initial_vocab = set()
        for word in word_freqs.keys():
            initial_vocab.update(word)

        # Add to vocab
        for token in sorted(initial_vocab):
            if token not in self.vocab:
                self.vocab[token] = len(self.vocab)
                self.reverse_vocab[len(self.reverse_vocab)] = token

        current_vocab_size = len(self.vocab)

        if show_progress:
            print(f"Initial vocabulary size: {current_vocab_size}")

        # Perform merges until we reach target vocabulary size
        iteration = 0
        while current_vocab_size < self.vocab_size:
            # Get pair frequencies
            pair_freqs = self._get_pair_freqs(word_freqs)

            if not pair_freqs:
                break

            # Find most frequent pair
            best_pair = max(pair_freqs, key=pair_freqs.get)
            best_freq = pair_freqs[best_pair]

            # Stop if frequency too low
            if best_freq < self.min_frequency:
                break

            # Merge the pair
            merged_token = best_pair[0] + best_pair[1]

            # Update vocabulary
            self.vocab[merged_token] = len(self.vocab)
            self.reverse_vocab[len(self.reverse_vocab)] = merged_token
            self.merges.append(best_pair)

            # Apply merge to all words
            word_freqs = self._merge_pair(best_pair, word_freqs)

            current_vocab_size += 1
            iteration += 1

            if show_progress and iteration % 100 == 0:
                print(f"Iteration {iteration}: vocab_size={current_vocab_size}, "
                      f"merged {best_pair} (freq={best_freq})")

        if show_progress:
            print(f"\nTraining complete!")
            print(f"Final vocabulary size: {len(self.vocab)}")
            print(f"Number of merges: {len(self.merges)}")

    def _tokenize_word(self, word: str) -> List[str]:
        """Tokenize a single word using learned merges."""
        # Split into initial tokens (bytes or characters)
        if self.byte_level:
            tokens = self._encode_bytes(word)
        else:
            tokens = list(word)

        # Apply merges
        for pair in self.merges:
            i = 0
            while i < len(tokens) - 1:
                if (tokens[i], tokens[i + 1]) == pair:
                    # Merge
                    tokens = tokens[:i] + [tokens[i] + tokens[i + 1]] + tokens[i + 2:]
                else:
                    i += 1

        return tokens

    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into tokens.

        Args:
            text: Input text

        Returns:
            List of token strings
        """
        words = text.split()
        tokens = []

        for word in words:
            word_tokens = self._tokenize_word(word)
            tokens.extend(word_tokens)

        return tokens

    def encode(self, text: str) -> List[int]:
        """
        Encode text to token IDs.

        Args:
            text: Input text

        Returns:
            List of token IDs
        """
        tokens = self.tokenize(text)

        # Convert to IDs
        ids = []
        unk_id = self.vocab.get("<UNK>", 1)

        for token in tokens:
            ids.append(self.vocab.get(token, unk_id))

        return ids

    def decode(self, ids: List[int]) -> str:
        """
        Decode token IDs back to text.

        Args:
            ids: List of token IDs

        Returns:
            Decoded text
        """
        tokens = [self.reverse_vocab.get(id, "<UNK>") for id in ids]

        # Remove special tokens
        tokens = [t for t in tokens if t not in self.special_tokens]

        if self.byte_level:
            # Decode bytes
            return self._decode_bytes(tokens)
        else:
            # Simple join
            return "".join(tokens)

    def encode_batch(
        self,
        texts: List[str],
        max_length: Optional[int] = None,
        padding: bool = False,
        truncation: bool = False
    ) -> List[List[int]]:
        """Encode a batch of texts."""
        encoded = [self.encode(text) for text in texts]

        if truncation and max_length:
            encoded = [ids[:max_length] for ids in encoded]

        if padding and max_length:
            pad_id = self.vocab.get("<PAD>", 0)
            encoded = [
                ids + [pad_id] * (max_length - len(ids))
                if len(ids) < max_length else ids
                for ids in encoded
            ]

        return encoded

    def decode_batch(self, ids_batch: List[List[int]]) -> List[str]:
        """Decode a batch of token ID sequences."""
        return [self.decode(ids) for ids in ids_batch]

    def get_vocab(self) -> Dict[str, int]:
        """Get the vocabulary."""
        return self.vocab.copy()

    def get_merges(self) -> List[Tuple[str, str]]:
        """Get the list of merge operations."""
        return self.merges.copy()

    def save(self, path: str):
        """Save tokenizer to JSON file."""
        data = {
            "vocab": self.vocab,
            "merges": [(p[0], p[1]) for p in self.merges],
            "special_tokens": self.special_tokens,
            "byte_level": self.byte_level,
            "vocab_size": self.vocab_size,
            "min_frequency": self.min_frequency
        }

        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        print(f"Tokenizer saved to {path}")

    @classmethod
    def load(cls, path: str) -> 'BPETokenizer':
        """Load tokenizer from JSON file."""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        tokenizer = cls(
            vocab_size=data['vocab_size'],
            special_tokens=data['special_tokens'],
            byte_level=data['byte_level'],
            min_frequency=data.get('min_frequency', 2)
        )

        tokenizer.vocab = data['vocab']
        tokenizer.merges = [tuple(m) for m in data['merges']]
        tokenizer.reverse_vocab = {v: k for k, v in tokenizer.vocab.items()}

        print(f"Tokenizer loaded from {path}")
        return tokenizer

    @property
    def pad_token_id(self) -> int:
        """Get PAD token ID."""
        return self.vocab.get("<PAD>", 0)

    @property
    def unk_token_id(self) -> int:
        """Get UNK token ID."""
        return self.vocab.get("<UNK>", 1)

    @property
    def bos_token_id(self) -> int:
        """Get BOS token ID."""
        return self.vocab.get("<BOS>", 2)

    @property
    def eos_token_id(self) -> int:
        """Get EOS token ID."""
        return self.vocab.get("<EOS>", 3)


# Demo usage
if __name__ == "__main__":
    print("=" * 60)
    print("BPE Tokenizer Demo")
    print("=" * 60)

    # Sample training corpus
    corpus = """
    The quick brown fox jumps over the lazy dog.
    The dog was not amused by the fox's antics.
    Meanwhile, the cat watched from a distance.
    Tokenization is an important step in natural language processing.
    BPE can handle rare words by splitting them into subwords.
    This makes the model more robust to unknown vocabulary.
    """ * 10  # Repeat for more training data

    # Train tokenizer
    print("\n1. Training BPE Tokenizer")
    print("-" * 60)

    tokenizer = BPETokenizer(
        vocab_size=500,
        special_tokens=["<PAD>", "<UNK>", "<BOS>", "<EOS>"],
        byte_level=True,
        min_frequency=2
    )

    tokenizer.train(corpus, show_progress=True)

    # Test encoding/decoding
    print("\n2. Testing Encoding/Decoding")
    print("-" * 60)

    test_texts = [
        "The quick brown fox",
        "tokenization example",
        "unknown word: supercalifragilisticexpialidocious",
    ]

    for text in test_texts:
        tokens = tokenizer.tokenize(text)
        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids)

        print(f"\nOriginal: {text}")
        print(f"Tokens:   {tokens[:10]}...")  # Show first 10
        print(f"IDs:      {ids}")
        print(f"Decoded:  {decoded}")
        print(f"Match:    {text == decoded}")

    # Vocabulary statistics
    print("\n3. Vocabulary Statistics")
    print("-" * 60)
    vocab = tokenizer.get_vocab()
    print(f"Vocabulary size: {len(vocab)}")
    print(f"Number of merges: {len(tokenizer.get_merges())}")
    print(f"\nFirst 20 tokens:")
    for token, idx in list(vocab.items())[:20]:
        print(f"  {idx:3d}: {repr(token)}")

    # Save and load
    print("\n4. Save and Load")
    print("-" * 60)
    tokenizer.save("bpe_tokenizer_demo.json")

    loaded_tokenizer = BPETokenizer.load("bpe_tokenizer_demo.json")
    print("Tokenizer loaded successfully!")

    # Test loaded tokenizer
    test_text = "Testing the loaded tokenizer"
    original_ids = tokenizer.encode(test_text)
    loaded_ids = loaded_tokenizer.encode(test_text)

    print(f"\nOriginal IDs: {original_ids}")
    print(f"Loaded IDs:   {loaded_ids}")
    print(f"Match: {original_ids == loaded_ids}")

    print("\n Demo complete!")
