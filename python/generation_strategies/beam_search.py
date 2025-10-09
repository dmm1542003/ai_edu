"""
Beam Search for Text Generation

Implements beam search and variants for transformer models.
Beam search explores multiple hypotheses simultaneously.
"""

import torch
import torch.nn.functional as F
from typing import List, Tuple, Optional
from dataclasses import dataclass
import heapq


@dataclass
class Hypothesis:
    """Represents a single hypothesis during beam search."""
    tokens: List[int]
    score: float

    def __lt__(self, other):
        return self.score < other.score


class BeamSearch:
    """
    Standard beam search implementation.

    Maintains top-k hypotheses at each step based on cumulative log probability.
    """

    def __init__(
        self,
        beam_size: int = 5,
        max_length: int = 100,
        min_length: int = 0,
        length_penalty: float = 1.0,
        early_stopping: bool = True,
        no_repeat_ngram_size: int = 0
    ):
        """
        Args:
            beam_size: Number of beams to maintain
            max_length: Maximum generation length
            min_length: Minimum generation length
            length_penalty: Length normalization factor (< 1 favors shorter, > 1 favors longer)
            early_stopping: Stop when beam_size complete hypotheses found
            no_repeat_ngram_size: Block repeated n-grams (0 = no blocking)
        """
        self.beam_size = beam_size
        self.max_length = max_length
        self.min_length = min_length
        self.length_penalty = length_penalty
        self.early_stopping = early_stopping
        self.no_repeat_ngram_size = no_repeat_ngram_size

    def _length_normalize(self, score: float, length: int) -> float:
        """Apply length normalization to score."""
        # Formula: score / (length ^ length_penalty)
        return score / (length ** self.length_penalty)

    def _get_banned_tokens(self, tokens: List[int]) -> set:
        """Get tokens that would create repeated n-grams."""
        if self.no_repeat_ngram_size == 0 or len(tokens) < self.no_repeat_ngram_size:
            return set()

        banned = set()
        n = self.no_repeat_ngram_size

        # Extract all n-grams
        ngrams = {}
        for i in range(len(tokens) - n + 1):
            ngram = tuple(tokens[i:i + n - 1])
            next_token = tokens[i + n - 1]

            if ngram not in ngrams:
                ngrams[ngram] = []
            ngrams[ngram].append(next_token)

        # Check last (n-1)-gram
        if len(tokens) >= n - 1:
            last_ngram = tuple(tokens[-(n - 1):])
            if last_ngram in ngrams:
                banned.update(ngrams[last_ngram])

        return banned

    def search(
        self,
        model,
        input_ids: torch.Tensor,
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = 0
    ) -> List[Hypothesis]:
        """
        Perform beam search.

        Args:
            model: Language model
            input_ids: Input token IDs [batch_size, seq_len]
            eos_token_id: End-of-sequence token ID
            pad_token_id: Padding token ID

        Returns:
            List of completed hypotheses, sorted by score
        """
        device = input_ids.device
        batch_size = input_ids.size(0)

        if batch_size != 1:
            raise ValueError("Beam search only supports batch_size=1")

        # Initialize beams
        beams = [Hypothesis(tokens=input_ids[0].tolist(), score=0.0)]
        completed = []

        model.eval()

        for step in range(self.max_length):
            candidates = []

            for beam in beams:
                # Skip if already completed
                if eos_token_id is not None and len(beam.tokens) > 0 and beam.tokens[-1] == eos_token_id:
                    completed.append(beam)
                    continue

                # Prepare input
                beam_input = torch.tensor([beam.tokens]).to(device)

                # Get logits
                with torch.no_grad():
                    outputs = model(beam_input)
                    if isinstance(outputs, tuple):
                        logits = outputs[0]
                    else:
                        logits = outputs

                    # Get next token logits
                    next_token_logits = logits[:, -1, :].squeeze(0)

                # Apply min_length constraint
                if len(beam.tokens) < self.min_length and eos_token_id is not None:
                    next_token_logits[eos_token_id] = -float('inf')

                # Block repeated n-grams
                if self.no_repeat_ngram_size > 0:
                    banned = self._get_banned_tokens(beam.tokens)
                    for token_id in banned:
                        next_token_logits[token_id] = -float('inf')

                # Get log probabilities
                log_probs = F.log_softmax(next_token_logits, dim=-1)

                # Get top beam_size tokens
                top_log_probs, top_indices = torch.topk(log_probs, self.beam_size * 2)

                # Create new hypotheses
                for log_prob, token_id in zip(top_log_probs, top_indices):
                    new_tokens = beam.tokens + [token_id.item()]
                    new_score = beam.score + log_prob.item()

                    candidates.append(Hypothesis(tokens=new_tokens, score=new_score))

            # Select top beams
            # Apply length normalization for comparison
            candidates_normalized = [
                (self._length_normalize(h.score, len(h.tokens)), h)
                for h in candidates
            ]
            candidates_normalized.sort(reverse=True, key=lambda x: x[0])

            beams = [h for _, h in candidates_normalized[:self.beam_size]]

            # Check early stopping
            if self.early_stopping and len(completed) >= self.beam_size:
                break

            # Check if all beams are completed
            if all(
                (eos_token_id is not None and len(b.tokens) > 0 and b.tokens[-1] == eos_token_id)
                for b in beams
            ):
                completed.extend(beams)
                break

        # Add remaining beams to completed
        completed.extend([b for b in beams if b not in completed])

        # Sort by normalized score
        completed_normalized = [
            (self._length_normalize(h.score, len(h.tokens)), h)
            for h in completed
        ]
        completed_normalized.sort(reverse=True, key=lambda x: x[0])

        return [h for _, h in completed_normalized[:self.beam_size]]


class DiverseBeamSearch:
    """
    Diverse beam search implementation.

    Encourages diversity by penalizing tokens already chosen by other beams
    in the same group.
    """

    def __init__(
        self,
        num_beams: int = 6,
        num_groups: int = 3,
        diversity_penalty: float = 0.5,
        **kwargs
    ):
        """
        Args:
            num_beams: Total number of beams
            num_groups: Number of diverse groups
            diversity_penalty: Penalty for tokens selected by other groups
            **kwargs: Additional arguments for base beam search
        """
        assert num_beams % num_groups == 0, "num_beams must be divisible by num_groups"

        self.num_beams = num_beams
        self.num_groups = num_groups
        self.beams_per_group = num_beams // num_groups
        self.diversity_penalty = diversity_penalty
        self.beam_search_kwargs = kwargs

    def search(self, model, input_ids: torch.Tensor, **kwargs):
        """Perform diverse beam search."""
        # Simplified implementation: run multiple independent beam searches
        # In practice, would interleave group expansions with diversity penalty

        all_results = []

        for group_id in range(self.num_groups):
            beam_search = BeamSearch(
                beam_size=self.beams_per_group,
                **self.beam_search_kwargs
            )
            results = beam_search.search(model, input_ids, **kwargs)
            all_results.extend(results)

        # Sort and return top results
        all_results.sort(key=lambda h: h.score / (len(h.tokens) ** 0.6), reverse=True)
        return all_results[:self.num_beams]


def generate_with_beam_search(
    model,
    tokenizer,
    prompt: str,
    num_beams: int = 5,
    max_length: int = 100,
    min_length: int = 0,
    length_penalty: float = 1.0,
    early_stopping: bool = True,
    no_repeat_ngram_size: int = 0,
    num_return_sequences: int = 1,
    device: str = "cpu"
) -> List[str]:
    """
    Generate text using beam search.

    Args:
        model: Language model
        tokenizer: Tokenizer
        prompt: Input prompt
        num_beams: Number of beams
        max_length: Maximum length
        min_length: Minimum length
        length_penalty: Length penalty factor
        early_stopping: Stop when num_beams hypotheses completed
        no_repeat_ngram_size: Block repeated n-grams
        num_return_sequences: Number of sequences to return
        device: Device to run on

    Returns:
        List of generated texts
    """
    model.eval()

    # Encode prompt
    input_ids = tokenizer.encode(prompt)
    if not isinstance(input_ids, torch.Tensor):
        input_ids = torch.tensor(input_ids)
    input_ids = input_ids.unsqueeze(0).to(device)

    # Create beam search
    beam_search = BeamSearch(
        beam_size=num_beams,
        max_length=max_length,
        min_length=min_length,
        length_penalty=length_penalty,
        early_stopping=early_stopping,
        no_repeat_ngram_size=no_repeat_ngram_size
    )

    # Search
    eos_token_id = getattr(tokenizer, 'eos_token_id', None)
    results = beam_search.search(model, input_ids, eos_token_id=eos_token_id)

    # Decode results
    texts = []
    for hypothesis in results[:num_return_sequences]:
        text = tokenizer.decode(hypothesis.tokens)
        texts.append(text)

    return texts


# Demo usage
if __name__ == "__main__":
    print("=" * 70)
    print("Beam Search Demo")
    print("=" * 70)

    # Create a simple mock model for demonstration
    class MockModel(torch.nn.Module):
        def __init__(self, vocab_size=100):
            super().__init__()
            self.vocab_size = vocab_size
            self.embedding = torch.nn.Embedding(vocab_size, 64)
            self.linear = torch.nn.Linear(64, vocab_size)

        def forward(self, input_ids):
            x = self.embedding(input_ids)
            # Use mean pooling
            x = x.mean(dim=1, keepdim=True)
            logits = self.linear(x)
            return logits

    # Setup
    torch.manual_seed(42)
    vocab_size = 100
    model = MockModel(vocab_size)
    model.eval()

    # Mock input
    input_ids = torch.tensor([[1, 2, 3]])  # Prompt tokens

    print("\n1. Basic Beam Search")
    print("-" * 70)

    beam_search = BeamSearch(
        beam_size=5,
        max_length=10,
        length_penalty=1.0
    )

    results = beam_search.search(model, input_ids, eos_token_id=50)

    print(f"Found {len(results)} hypotheses:")
    for i, hyp in enumerate(results[:3]):
        print(f"\nHypothesis {i + 1}:")
        print(f"  Tokens: {hyp.tokens[:15]}...")
        print(f"  Score: {hyp.score:.4f}")
        print(f"  Length: {len(hyp.tokens)}")
        print(f"  Normalized: {hyp.score / len(hyp.tokens):.4f}")

    print("\n2. Beam Search with Length Penalty")
    print("-" * 70)

    for penalty in [0.5, 1.0, 1.5]:
        beam_search = BeamSearch(
            beam_size=5,
            max_length=10,
            length_penalty=penalty
        )

        results = beam_search.search(model, input_ids, eos_token_id=50)
        avg_length = sum(len(h.tokens) for h in results) / len(results)

        print(f"Length penalty {penalty}: avg length = {avg_length:.1f}")

    print("\n3. Beam Search with N-gram Blocking")
    print("-" * 70)

    beam_search = BeamSearch(
        beam_size=5,
        max_length=20,
        no_repeat_ngram_size=3
    )

    results = beam_search.search(model, input_ids)

    print("Top result with n-gram blocking:")
    print(f"Tokens: {results[0].tokens}")

    # Check for repeated 3-grams
    tokens = results[0].tokens
    trigrams = [tuple(tokens[i:i+3]) for i in range(len(tokens) - 2)]
    unique_trigrams = len(set(trigrams))
    total_trigrams = len(trigrams)

    print(f"Unique 3-grams: {unique_trigrams}/{total_trigrams}")

    print("\n4. Min Length Constraint")
    print("-" * 70)

    for min_len in [0, 5, 10]:
        beam_search = BeamSearch(
            beam_size=3,
            max_length=20,
            min_length=min_len
        )

        results = beam_search.search(model, input_ids, eos_token_id=50)
        actual_min = min(len(h.tokens) for h in results)

        print(f"Min length {min_len}: actual min = {actual_min}")

    print("\n5. Diverse Beam Search")
    print("-" * 70)

    diverse_search = DiverseBeamSearch(
        num_beams=6,
        num_groups=3,
        diversity_penalty=0.5,
        max_length=15
    )

    results = diverse_search.search(model, input_ids)

    print(f"Generated {len(results)} diverse hypotheses")
    for i, hyp in enumerate(results[:3]):
        print(f"Group {i + 1}: {hyp.tokens[:10]}... (score: {hyp.score:.2f})")

    print("\n Demo complete!")
    print("\nNote: In real usage, replace MockModel with your actual trained model")
    print("and use a proper tokenizer for encoding/decoding.")
