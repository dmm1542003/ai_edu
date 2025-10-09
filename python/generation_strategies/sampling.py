"""
Sampling Strategies for Text Generation

Implements various sampling methods for transformer-based text generation including:
- Greedy decoding
- Temperature sampling
- Top-k sampling
- Top-p (nucleus) sampling
- Combined strategies
- Repetition penalty
"""

import torch
import torch.nn.functional as F
from typing import Optional, Callable, List
import numpy as np


class GreedySampler:
    """
    Greedy decoding: Always select the token with highest probability.

    Fast but deterministic and can lead to repetitive text.
    """

    def sample(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Sample token using greedy decoding.

        Args:
            logits: Tensor of shape [batch_size, vocab_size] or [vocab_size]

        Returns:
            Selected token ID(s)
        """
        return torch.argmax(logits, dim=-1)


class TemperatureSampler:
    """
    Temperature sampling: Control randomness via temperature parameter.

    Temperature < 1.0: More focused, deterministic
    Temperature = 1.0: Normal sampling from distribution
    Temperature > 1.0: More random, creative
    """

    def __init__(self, temperature: float = 1.0):
        """
        Args:
            temperature: Temperature value (typically 0.1 to 2.0)
        """
        assert temperature > 0, "Temperature must be positive"
        self.temperature = temperature

    def sample(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Sample token with temperature scaling.

        Args:
            logits: Tensor of shape [batch_size, vocab_size] or [vocab_size]

        Returns:
            Sampled token ID(s)
        """
        # Apply temperature
        logits = logits / self.temperature

        # Convert to probabilities
        probs = F.softmax(logits, dim=-1)

        # Sample
        return torch.multinomial(probs, num_samples=1).squeeze(-1)


class TopKSampler:
    """
    Top-k sampling: Sample from k most likely tokens.

    Filters out low-probability tokens to reduce unlikely generations.
    """

    def __init__(self, k: int = 50, temperature: float = 1.0):
        """
        Args:
            k: Number of top tokens to consider (typical: 10-100)
            temperature: Temperature for sampling
        """
        assert k > 0, "k must be positive"
        self.k = k
        self.temperature = temperature

    def sample(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Sample from top-k tokens.

        Args:
            logits: Tensor of shape [batch_size, vocab_size] or [vocab_size]

        Returns:
            Sampled token ID(s)
        """
        # Apply temperature
        logits = logits / self.temperature

        # Get top-k values and indices
        top_k_logits, top_k_indices = torch.topk(logits, self.k, dim=-1)

        # Convert to probabilities
        probs = F.softmax(top_k_logits, dim=-1)

        # Sample from top-k
        sampled_idx = torch.multinomial(probs, num_samples=1)

        # Get actual token ID
        if logits.dim() == 1:
            return top_k_indices[sampled_idx].squeeze()
        else:
            return torch.gather(top_k_indices, -1, sampled_idx).squeeze(-1)


class TopPSampler:
    """
    Top-p (nucleus) sampling: Sample from smallest set with cumulative prob >= p.

    More adaptive than top-k: considers more tokens when distribution is flat,
    fewer when distribution is peaked.
    """

    def __init__(self, p: float = 0.9, temperature: float = 1.0):
        """
        Args:
            p: Cumulative probability threshold (typical: 0.9-0.95)
            temperature: Temperature for sampling
        """
        assert 0 < p <= 1.0, "p must be in (0, 1]"
        self.p = p
        self.temperature = temperature

    def sample(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Sample using nucleus sampling.

        Args:
            logits: Tensor of shape [batch_size, vocab_size] or [vocab_size]

        Returns:
            Sampled token ID(s)
        """
        # Apply temperature
        logits = logits / self.temperature

        # Sort logits in descending order
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)

        # Convert to probabilities
        sorted_probs = F.softmax(sorted_logits, dim=-1)

        # Compute cumulative probabilities
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Find cutoff: first position where cumsum >= p
        # But keep at least one token
        cutoff_mask = cumulative_probs > self.p
        if logits.dim() == 1:
            cutoff_mask[0] = False  # Always keep top token
        else:
            cutoff_mask[:, 0] = False

        # Zero out probabilities beyond cutoff
        sorted_probs[cutoff_mask] = 0.0

        # Renormalize
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)

        # Sample
        sampled_sorted_idx = torch.multinomial(sorted_probs, num_samples=1)

        # Get actual token ID
        if logits.dim() == 1:
            return sorted_indices[sampled_sorted_idx].squeeze()
        else:
            return torch.gather(sorted_indices, -1, sampled_sorted_idx).squeeze(-1)


class TopKTopPSampler:
    """
    Combined top-k and top-p sampling.

    First filter by top-k, then apply nucleus sampling.
    """

    def __init__(self, k: int = 50, p: float = 0.9, temperature: float = 1.0):
        """
        Args:
            k: Number of top tokens to consider
            p: Cumulative probability threshold
            temperature: Temperature for sampling
        """
        self.k = k
        self.p = p
        self.temperature = temperature

    def sample(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Sample using combined top-k and top-p.

        Args:
            logits: Tensor of shape [batch_size, vocab_size] or [vocab_size]

        Returns:
            Sampled token ID(s)
        """
        # Apply temperature
        logits = logits / self.temperature

        # Top-k filtering
        top_k_logits, top_k_indices = torch.topk(logits, self.k, dim=-1)

        # Sort within top-k
        sorted_logits, sorted_indices_within_topk = torch.sort(
            top_k_logits, descending=True, dim=-1
        )

        # Convert to probabilities
        sorted_probs = F.softmax(sorted_logits, dim=-1)

        # Cumulative probabilities
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Top-p filtering
        cutoff_mask = cumulative_probs > self.p
        if logits.dim() == 1:
            cutoff_mask[0] = False
        else:
            cutoff_mask[:, 0] = False

        sorted_probs[cutoff_mask] = 0.0
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)

        # Sample
        sampled_idx = torch.multinomial(sorted_probs, num_samples=1)

        # Map back to original indices
        if logits.dim() == 1:
            topk_idx = sorted_indices_within_topk[sampled_idx].squeeze()
            return top_k_indices[topk_idx]
        else:
            topk_idx = torch.gather(sorted_indices_within_topk, -1, sampled_idx)
            return torch.gather(top_k_indices, -1, topk_idx).squeeze(-1)


class RepetitionPenaltySampler:
    """
    Apply repetition penalty to discourage repeating tokens.

    Reduces probability of tokens that have already been generated.
    """

    def __init__(
        self,
        base_sampler,
        penalty: float = 1.2,
        penalty_window: Optional[int] = None
    ):
        """
        Args:
            base_sampler: Underlying sampler to use after penalty
            penalty: Penalty factor (> 1.0 discourages repetition)
            penalty_window: Only penalize tokens from last N tokens (None = all)
        """
        self.base_sampler = base_sampler
        self.penalty = penalty
        self.penalty_window = penalty_window
        self.generated_tokens = []

    def reset(self):
        """Reset generated tokens history."""
        self.generated_tokens = []

    def sample(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Sample with repetition penalty.

        Args:
            logits: Tensor of shape [batch_size, vocab_size] or [vocab_size]

        Returns:
            Sampled token ID(s)
        """
        # Apply penalty to previously generated tokens
        if len(self.generated_tokens) > 0:
            # Consider only recent tokens if window specified
            tokens_to_penalize = self.generated_tokens
            if self.penalty_window is not None:
                tokens_to_penalize = tokens_to_penalize[-self.penalty_window:]

            # Apply penalty (divide logits for seen tokens)
            for token_id in tokens_to_penalize:
                if logits.dim() == 1:
                    logits[token_id] = logits[token_id] / self.penalty
                else:
                    logits[:, token_id] = logits[:, token_id] / self.penalty

        # Sample using base sampler
        token = self.base_sampler.sample(logits)

        # Record token
        if token.dim() == 0:
            self.generated_tokens.append(token.item())
        else:
            # For batch sampling, track first sample only
            self.generated_tokens.append(token[0].item())

        return token


def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_length: int = 100,
    strategy: str = "top_p",
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.0,
    device: str = "cpu"
) -> str:
    """
    Generate text using specified sampling strategy.

    Args:
        model: Transformer model
        tokenizer: Tokenizer
        prompt: Input prompt
        max_length: Maximum length to generate
        strategy: Sampling strategy ('greedy', 'temperature', 'top_k', 'top_p', 'top_k_top_p')
        temperature: Temperature for sampling
        top_k: k for top-k sampling
        top_p: p for nucleus sampling
        repetition_penalty: Penalty for repetition (1.0 = no penalty)
        device: Device to run on

    Returns:
        Generated text
    """
    model.eval()

    # Select sampler
    if strategy == "greedy":
        sampler = GreedySampler()
    elif strategy == "temperature":
        sampler = TemperatureSampler(temperature)
    elif strategy == "top_k":
        sampler = TopKSampler(k=top_k, temperature=temperature)
    elif strategy == "top_p":
        sampler = TopPSampler(p=top_p, temperature=temperature)
    elif strategy == "top_k_top_p":
        sampler = TopKTopPSampler(k=top_k, p=top_p, temperature=temperature)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    # Apply repetition penalty if requested
    if repetition_penalty > 1.0:
        sampler = RepetitionPenaltySampler(sampler, penalty=repetition_penalty)

    # Encode prompt
    input_ids = tokenizer.encode(prompt)
    if not isinstance(input_ids, torch.Tensor):
        input_ids = torch.tensor(input_ids)
    input_ids = input_ids.unsqueeze(0).to(device)

    # Generate
    with torch.no_grad():
        for _ in range(max_length):
            # Get logits
            outputs = model(input_ids)
            if isinstance(outputs, tuple):
                logits = outputs[0]
            else:
                logits = outputs

            # Get logits for last token
            next_token_logits = logits[:, -1, :]

            # Sample next token
            next_token = sampler.sample(next_token_logits.squeeze(0))

            # Add to sequence
            input_ids = torch.cat([input_ids, next_token.unsqueeze(0).unsqueeze(0)], dim=1)

            # Check for end token
            if hasattr(tokenizer, 'eos_token_id') and next_token.item() == tokenizer.eos_token_id:
                break

    # Decode
    generated_ids = input_ids[0].tolist()
    return tokenizer.decode(generated_ids)


# Demo usage
if __name__ == "__main__":
    print("=" * 70)
    print("Sampling Strategies Demo")
    print("=" * 70)

    # Simulate model output (logits)
    torch.manual_seed(42)
    vocab_size = 1000
    logits = torch.randn(vocab_size) * 2.0

    # Add some structure: make tokens 10-20 more likely
    logits[10:20] += 5.0

    print("\n1. Greedy Sampling")
    print("-" * 70)
    sampler = GreedySampler()
    samples = [sampler.sample(logits).item() for _ in range(5)]
    print(f"Samples: {samples}")
    print("Note: Always returns same token (highest probability)")

    print("\n2. Temperature Sampling")
    print("-" * 70)
    for temp in [0.3, 0.7, 1.0, 1.5]:
        sampler = TemperatureSampler(temperature=temp)
        samples = [sampler.sample(logits).item() for _ in range(5)]
        print(f"Temperature {temp}: {samples}")

    print("\n3. Top-k Sampling")
    print("-" * 70)
    for k in [5, 10, 50]:
        sampler = TopKSampler(k=k, temperature=0.8)
        samples = [sampler.sample(logits).item() for _ in range(5)]
        print(f"Top-{k}: {samples}")

    print("\n4. Top-p (Nucleus) Sampling")
    print("-" * 70)
    for p in [0.7, 0.9, 0.95]:
        sampler = TopPSampler(p=p, temperature=0.8)
        samples = [sampler.sample(logits).item() for _ in range(5)]
        print(f"Top-p {p}: {samples}")

    print("\n5. Combined Top-k + Top-p")
    print("-" * 70)
    sampler = TopKTopPSampler(k=50, p=0.9, temperature=0.8)
    samples = [sampler.sample(logits).item() for _ in range(10)]
    print(f"Samples: {samples}")

    print("\n6. Repetition Penalty")
    print("-" * 70)
    base_sampler = TopPSampler(p=0.9, temperature=0.8)
    sampler = RepetitionPenaltySampler(base_sampler, penalty=1.5)

    print("Without penalty:")
    sampler_no_penalty = TopPSampler(p=0.9, temperature=0.8)
    samples_no_penalty = [sampler_no_penalty.sample(logits).item() for _ in range(10)]
    print(f"Samples: {samples_no_penalty}")
    print(f"Unique tokens: {len(set(samples_no_penalty))}")

    print("\nWith penalty:")
    sampler.reset()
    samples_with_penalty = [sampler.sample(logits.clone()).item() for _ in range(10)]
    print(f"Samples: {samples_with_penalty}")
    print(f"Unique tokens: {len(set(samples_with_penalty))}")

    print("\n7. Probability Distributions")
    print("-" * 70)

    # Visualize how different strategies affect the distribution
    logits_simple = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])

    print("Original logits:", logits_simple.tolist())
    print("Original probs:", F.softmax(logits_simple, dim=0).tolist())

    # Temperature
    print("\nTemperature 0.5:", F.softmax(logits_simple / 0.5, dim=0).tolist())
    print("Temperature 2.0:", F.softmax(logits_simple / 2.0, dim=0).tolist())

    print("\n Demo complete!")
