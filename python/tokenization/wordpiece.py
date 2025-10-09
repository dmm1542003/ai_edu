"""
WordPiece Tokenizer from Scratch

Educational implementation of WordPiece as used in BERT.
Uses a greedy longest-match-first algorithm during encoding.
"""

import json
import re
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Optional, Union
import math


class WordPieceTokenizer:
    """
    WordPiece tokenizer implementation from scratch.

    WordPiece is similar to BPE but uses a different merging criterion
    based on likelihood rather than frequency.
    """

    def __init__(
        self,
        vocab_size: int = 30000,
        special_tokens: Optional[Dict[str, str]] = None,
        prefix: str = "##",
        unk_token: str = "[UNK]"
    ):
        """
        Args:
            vocab_size: Target vocabulary size
            special_tokens: Dict of special tokens (pad, unk, cls, sep, mask)
            prefix: Prefix for subword tokens (default: "##")
            unk_token: Unknown token
        """
        self.vocab_size = vocab_size
        self.prefix = prefix
        self.unk_token = unk_token

        # Special tokens
        if special_tokens is None:
            special_tokens = {
                "pad": "[PAD]",
                "unk": "[UNK]",
                "cls": "[CLS]",
                "sep": "[SEP]",
                "mask": "[MASK]"
            }
        self.special_tokens = special_tokens

        # Vocabulary
        self.vocab = {}  # token -> id
        self.reverse_vocab = {}  # id -> token

        # Initialize with special tokens
        for i, token in enumerate(self.special_tokens.values()):
            self.vocab[token] = i
            self.reverse_vocab[i] = token

    def _get_word_counts(self, corpus: Union[str, List[str]]) -> Dict[str, int]:
        """Count word frequencies in corpus."""
        if isinstance(corpus, str):
            try:
                with open(corpus, 'r', encoding='utf-8') as f:
                    text = f.read()
            except FileNotFoundError:
                text = corpus
        else:
            text = " ".join(corpus)

        # Basic preprocessing
        text = text.lower()

        # Split into words
        words = re.findall(r'\w+|[^\w\s]', text)

        return Counter(words)

    def _get_subword_counts(self, word_counts: Dict[str, int]) -> Dict[str, int]:
        """
        Count subword frequencies.

        Each word is split into all possible subwords.
        """
        subword_counts = defaultdict(int)

        for word, count in word_counts.items():
            # Add complete word
            subword_counts[word] += count

            # Add all subwords
            for i in range(len(word)):
                for j in range(i + 1, len(word) + 1):
                    subword = word[i:j]

                    # Add prefix if not at start
                    if i > 0:
                        subword = self.prefix + subword

                    subword_counts[subword] += count

        return subword_counts

    def _compute_pair_scores(
        self,
        word_counts: Dict[str, int],
        subword_counts: Dict[str, int]
    ) -> Dict[Tuple[str, str], float]:
        """
        Compute scores for merging pairs.

        Score = freq(AB) / (freq(A) * freq(B))

        Higher scores indicate better merges.
        """
        pair_counts = defaultdict(int)

        # Count adjacent pairs in words
        for word, count in word_counts.items():
            chars = list(word)

            for i in range(len(chars) - 1):
                # Build potential subwords
                left = chars[i] if i == 0 else self.prefix + chars[i]
                right = self.prefix + chars[i + 1] if i + 1 > 0 else chars[i + 1]

                pair_counts[(left, right)] += count

        # Compute scores
        scores = {}
        for (left, right), freq in pair_counts.items():
            left_count = subword_counts.get(left, 1)
            right_count = subword_counts.get(right, 1)

            # Likelihood score
            score = freq / (left_count * right_count)
            scores[(left, right)] = score

        return scores

    def train(
        self,
        corpus: Union[str, List[str]],
        show_progress: bool = True
    ):
        """
        Train the WordPiece tokenizer.

        Args:
            corpus: Text file path, text string, or list of strings
            show_progress: Print training progress
        """
        if show_progress:
            print("Training WordPiece tokenizer...")
            print(f"Target vocabulary size: {self.vocab_size}")

        # Get word counts
        word_counts = self._get_word_counts(corpus)

        if show_progress:
            print(f"Found {len(word_counts)} unique words")

        # Initialize vocabulary with characters
        char_vocab = set()
        for word in word_counts.keys():
            char_vocab.update(word)

        # Add characters to vocab
        for char in sorted(char_vocab):
            if char not in self.vocab:
                self.vocab[char] = len(self.vocab)
                self.reverse_vocab[len(self.reverse_vocab)] = char

            # Also add with prefix
            prefixed = self.prefix + char
            if prefixed not in self.vocab:
                self.vocab[prefixed] = len(self.vocab)
                self.reverse_vocab[len(self.reverse_vocab)] = prefixed

        if show_progress:
            print(f"Initial vocabulary size: {len(self.vocab)}")

        # Get initial subword counts
        subword_counts = self._get_subword_counts(word_counts)

        # Iteratively add subwords
        iteration = 0
        while len(self.vocab) < self.vocab_size:
            # Compute pair scores
            pair_scores = self._compute_pair_scores(word_counts, subword_counts)

            if not pair_scores:
                break

            # Find best pair
            best_pair = max(pair_scores, key=pair_scores.get)
            best_score = pair_scores[best_pair]

            # Create merged token
            merged = best_pair[0] + best_pair[1].replace(self.prefix, "")

            # Add to vocabulary
            if merged not in self.vocab:
                self.vocab[merged] = len(self.vocab)
                self.reverse_vocab[len(self.reverse_vocab)] = merged

            # Update subword counts
            for word, count in word_counts.items():
                if best_pair[0] in word and best_pair[1].replace(self.prefix, "") in word:
                    subword_counts[merged] += count

            iteration += 1

            if show_progress and iteration % 100 == 0:
                print(f"Iteration {iteration}: vocab_size={len(self.vocab)}, "
                      f"merged {best_pair} (score={best_score:.6f})")

            if iteration > self.vocab_size * 2:  # Safety limit
                break

        if show_progress:
            print(f"\nTraining complete!")
            print(f"Final vocabulary size: {len(self.vocab)}")

    def _tokenize_word(self, word: str) -> List[str]:
        """
        Tokenize a single word using greedy longest-match-first.

        This is the standard WordPiece algorithm used in BERT.
        """
        if word in self.special_tokens.values():
            return [word]

        tokens = []
        start = 0

        while start < len(word):
            # Find longest matching subword
            end = len(word)
            found = False

            while end > start:
                subword = word[start:end]

                # Add prefix if not at beginning
                if start > 0:
                    subword = self.prefix + subword

                if subword in self.vocab:
                    tokens.append(subword)
                    found = True
                    break

                end -= 1

            if not found:
                # Unknown subword
                tokens.append(self.unk_token)
                start += 1
            else:
                start = end

        return tokens

    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into WordPiece tokens.

        Args:
            text: Input text

        Returns:
            List of token strings
        """
        # Basic preprocessing
        text = text.lower()

        # Split into words and punctuation
        words = re.findall(r'\w+|[^\w\s]', text)

        # Tokenize each word
        tokens = []
        for word in words:
            tokens.extend(self._tokenize_word(word))

        return tokens

    def encode(
        self,
        text: str,
        add_special_tokens: bool = False
    ) -> List[int]:
        """
        Encode text to token IDs.

        Args:
            text: Input text
            add_special_tokens: Add [CLS] and [SEP] tokens

        Returns:
            List of token IDs
        """
        tokens = self.tokenize(text)

        # Add special tokens if requested
        if add_special_tokens:
            tokens = [self.special_tokens["cls"]] + tokens + [self.special_tokens["sep"]]

        # Convert to IDs
        unk_id = self.vocab.get(self.unk_token, 1)
        ids = [self.vocab.get(token, unk_id) for token in tokens]

        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        """
        Decode token IDs back to text.

        Args:
            ids: List of token IDs
            skip_special_tokens: Skip special tokens in output

        Returns:
            Decoded text
        """
        tokens = [self.reverse_vocab.get(id, self.unk_token) for id in ids]

        # Remove special tokens if requested
        if skip_special_tokens:
            special_token_values = set(self.special_tokens.values())
            tokens = [t for t in tokens if t not in special_token_values]

        # Join tokens and remove prefix markers
        text = ""
        for token in tokens:
            if token.startswith(self.prefix):
                # Continuation of previous word
                text += token[len(self.prefix):]
            else:
                # New word
                if text:
                    text += " "
                text += token

        return text

    def encode_batch(
        self,
        texts: List[str],
        max_length: Optional[int] = None,
        padding: bool = False,
        truncation: bool = False,
        add_special_tokens: bool = False
    ) -> List[List[int]]:
        """Encode a batch of texts."""
        encoded = [self.encode(text, add_special_tokens) for text in texts]

        if truncation and max_length:
            encoded = [ids[:max_length] for ids in encoded]

        if padding and max_length:
            pad_id = self.vocab.get(self.special_tokens["pad"], 0)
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

    def save(self, path: str):
        """Save tokenizer to JSON file."""
        data = {
            "vocab": self.vocab,
            "special_tokens": self.special_tokens,
            "prefix": self.prefix,
            "unk_token": self.unk_token,
            "vocab_size": self.vocab_size
        }

        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        print(f"Tokenizer saved to {path}")

    @classmethod
    def load(cls, path: str) -> 'WordPieceTokenizer':
        """Load tokenizer from JSON file."""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        tokenizer = cls(
            vocab_size=data['vocab_size'],
            special_tokens=data['special_tokens'],
            prefix=data['prefix'],
            unk_token=data['unk_token']
        )

        tokenizer.vocab = data['vocab']
        tokenizer.reverse_vocab = {v: k for k, v in tokenizer.vocab.items()}

        print(f"Tokenizer loaded from {path}")
        return tokenizer

    @property
    def pad_token_id(self) -> int:
        """Get PAD token ID."""
        return self.vocab.get(self.special_tokens["pad"], 0)

    @property
    def unk_token_id(self) -> int:
        """Get UNK token ID."""
        return self.vocab.get(self.unk_token, 1)

    @property
    def cls_token_id(self) -> int:
        """Get CLS token ID."""
        return self.vocab.get(self.special_tokens["cls"], 2)

    @property
    def sep_token_id(self) -> int:
        """Get SEP token ID."""
        return self.vocab.get(self.special_tokens["sep"], 3)

    @property
    def mask_token_id(self) -> int:
        """Get MASK token ID."""
        return self.vocab.get(self.special_tokens["mask"], 4)


# Demo usage
if __name__ == "__main__":
    print("=" * 60)
    print("WordPiece Tokenizer Demo")
    print("=" * 60)

    # Sample training corpus
    corpus = """
    The quick brown fox jumps over the lazy dog.
    Natural language processing is fascinating.
    WordPiece tokenization handles subwords efficiently.
    This tokenizer is used in BERT and other models.
    It can handle unknown words by breaking them into pieces.
    """ * 20  # Repeat for more data

    # Train tokenizer
    print("\n1. Training WordPiece Tokenizer")
    print("-" * 60)

    tokenizer = WordPieceTokenizer(
        vocab_size=1000,
        special_tokens={
            "pad": "[PAD]",
            "unk": "[UNK]",
            "cls": "[CLS]",
            "sep": "[SEP]",
            "mask": "[MASK]"
        },
        prefix="##"
    )

    tokenizer.train(corpus, show_progress=True)

    # Test tokenization
    print("\n2. Testing Tokenization")
    print("-" * 60)

    test_texts = [
        "The quick brown fox",
        "tokenization example",
        "unknown superlongword",
    ]

    for text in test_texts:
        tokens = tokenizer.tokenize(text)
        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids)

        print(f"\nOriginal: {text}")
        print(f"Tokens:   {tokens}")
        print(f"IDs:      {ids}")
        print(f"Decoded:  {decoded}")

    # Test with special tokens
    print("\n3. Testing with Special Tokens")
    print("-" * 60)

    text = "Hello world"
    ids_with_special = tokenizer.encode(text, add_special_tokens=True)
    print(f"Text: {text}")
    print(f"IDs with [CLS] and [SEP]: {ids_with_special}")
    print(f"Decoded: {tokenizer.decode(ids_with_special)}")

    # Vocabulary info
    print("\n4. Vocabulary Information")
    print("-" * 60)
    vocab = tokenizer.get_vocab()
    print(f"Vocabulary size: {len(vocab)}")
    print(f"\nFirst 30 tokens:")
    for token, idx in list(vocab.items())[:30]:
        print(f"  {idx:3d}: {repr(token)}")

    # Save and load
    print("\n5. Save and Load")
    print("-" * 60)
    tokenizer.save("wordpiece_tokenizer_demo.json")

    loaded_tokenizer = WordPieceTokenizer.load("wordpiece_tokenizer_demo.json")

    # Test loaded tokenizer
    test_text = "Testing the loaded tokenizer"
    original_ids = tokenizer.encode(test_text)
    loaded_ids = loaded_tokenizer.encode(test_text)

    print(f"\nOriginal IDs: {original_ids}")
    print(f"Loaded IDs:   {loaded_ids}")
    print(f"Match: {original_ids == loaded_ids}")

    print("\n Demo complete!")
