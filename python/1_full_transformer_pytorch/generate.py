"""
Text Generation Script
======================

Interactive text generation using a trained transformer model.

Features:
- Multiple sampling strategies (greedy, temperature, top-k, top-p)
- Interactive mode for continuous generation
- Batch generation
- Integration-ready API for use in other applications (like AI assistants)

Usage:
    # Interactive mode
    python generate.py --checkpoint checkpoints/best_model.pt

    # Single generation
    python generate.py --checkpoint checkpoints/best_model.pt --prompt "Once upon a time" --length 200

    # As a module (for AI assistant integration)
    from generate import TextGenerator
    generator = TextGenerator('checkpoints/best_model.pt')
    text = generator.generate("Hello", max_length=100)
"""

import torch
import torch.nn.functional as F
import argparse
from pathlib import Path
import sys

from model import TransformerLM, MODEL_CONFIGS


class TextGenerator:
    """
    Text generator class - can be imported and used in other applications
    like your AI Assistant!

    Example integration:
        generator = TextGenerator('path/to/model.pt', device='cuda')
        response = generator.generate("User prompt here", max_length=200)
    """

    def __init__(self, checkpoint_path, device='auto'):
        """
        Initialize the text generator

        Args:
            checkpoint_path: Path to model checkpoint
            device: 'auto', 'cuda', or 'cpu'
        """
        # Setup device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        print(f"Loading model from {checkpoint_path}...")
        print(f"Using device: {self.device}")

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # Recreate tokenizer
        self.char_to_idx = checkpoint['tokenizer_char_to_idx']
        self.idx_to_char = checkpoint['tokenizer_idx_to_char']
        self.vocab_size = checkpoint['vocab_size']

        # Create model
        config = checkpoint['config']
        model_params = MODEL_CONFIGS[config].copy()
        model_params['vocab_size'] = self.vocab_size

        self.model = TransformerLM(**model_params)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()

        print(f"✓ Model loaded successfully ({config} configuration)")
        print(f"  Parameters: {self.model.count_parameters():,}")
        print(f"  Vocabulary size: {self.vocab_size}")

    def encode(self, text):
        """Convert text to token indices"""
        return [self.char_to_idx.get(ch, 0) for ch in text]

    def decode(self, indices):
        """Convert token indices to text"""
        return ''.join([self.idx_to_char.get(i, '?') for i in indices])

    @torch.no_grad()
    def generate(self, prompt, max_length=200, temperature=0.8, top_k=None,
                 top_p=None, repetition_penalty=1.0):
        """
        Generate text continuation from a prompt

        Args:
            prompt: Starting text string
            max_length: Maximum number of new tokens to generate
            temperature: Sampling temperature (higher = more random)
                        0.1-0.5: focused, deterministic
                        0.8-1.0: balanced
                        1.0-2.0: creative, diverse
            top_k: If set, only sample from top k most likely tokens
            top_p: If set, nucleus sampling (sample from top tokens with cumulative prob > p)
            repetition_penalty: Penalty for repeating tokens (>1.0 reduces repetition)

        Returns:
            Generated text string
        """
        # Encode prompt
        tokens = self.encode(prompt)
        input_ids = torch.tensor([tokens], dtype=torch.long).to(self.device)

        # Generate tokens one at a time
        generated_tokens = tokens.copy()

        for _ in range(max_length):
            # Get model predictions
            if input_ids.size(1) > self.model.max_len:
                # Crop context if too long
                input_ids_cond = input_ids[:, -self.model.max_len:]
            else:
                input_ids_cond = input_ids

            logits = self.model(input_ids_cond)

            # Get logits for last position
            logits = logits[:, -1, :]

            # Apply repetition penalty
            if repetition_penalty != 1.0:
                for token_id in set(generated_tokens):
                    logits[0, token_id] /= repetition_penalty

            # Apply temperature
            logits = logits / temperature

            # Apply top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            # Apply top-p (nucleus) filtering
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

                # Remove tokens with cumulative probability above threshold
                sorted_indices_to_remove = cumulative_probs > top_p
                # Keep at least one token
                sorted_indices_to_remove[:, 0] = False

                indices_to_remove = sorted_indices_to_remove.scatter(
                    1, sorted_indices, sorted_indices_to_remove
                )
                logits[indices_to_remove] = float('-inf')

            # Sample from distribution
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Append to sequence
            input_ids = torch.cat([input_ids, next_token], dim=1)
            generated_tokens.append(next_token.item())

        # Decode and return
        return self.decode(generated_tokens)

    def generate_batch(self, prompts, max_length=200, **kwargs):
        """
        Generate text for multiple prompts

        Args:
            prompts: List of prompt strings
            max_length: Maximum tokens to generate
            **kwargs: Additional arguments passed to generate()

        Returns:
            List of generated texts
        """
        return [self.generate(prompt, max_length, **kwargs) for prompt in prompts]


def interactive_mode(generator):
    """
    Interactive text generation mode

    Allows user to continuously input prompts and get generations
    """
    print("\n" + "=" * 60)
    print("Interactive Text Generation Mode")
    print("=" * 60)
    print("\nCommands:")
    print("  Type your prompt and press Enter to generate")
    print("  'config' - Show/change generation settings")
    print("  'quit' or 'exit' - Exit interactive mode")
    print("\n" + "-" * 60)

    # Default settings
    settings = {
        'max_length': 200,
        'temperature': 0.8,
        'top_k': 40,
        'top_p': 0.9,
        'repetition_penalty': 1.1
    }

    while True:
        try:
            prompt = input("\n🤖 Prompt: ").strip()

            if not prompt:
                continue

            if prompt.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break

            if prompt.lower() == 'config':
                print("\nCurrent settings:")
                for key, value in settings.items():
                    print(f"  {key}: {value}")

                print("\nTo change, type: set <param>=<value>")
                print("Example: set temperature=1.2")
                continue

            if prompt.lower().startswith('set '):
                try:
                    param, value = prompt[4:].split('=')
                    param = param.strip()
                    value = float(value.strip()) if '.' in value else int(value.strip())

                    if param in settings:
                        settings[param] = value
                        print(f"✓ {param} = {value}")
                    else:
                        print(f"✗ Unknown parameter: {param}")
                except:
                    print("✗ Invalid format. Use: set param=value")
                continue

            # Generate
            print("\n📝 Generating...", end='', flush=True)
            output = generator.generate(prompt, **settings)
            print("\r" + " " * 20 + "\r", end='')  # Clear "Generating..."
            print(f"📝 Generated text:\n")
            print(output)
            print("\n" + "-" * 60)

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\n✗ Error: {e}")


def main():
    parser = argparse.ArgumentParser(description='Generate text using trained transformer')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--prompt', type=str, default=None,
                        help='Text prompt to continue from')
    parser.add_argument('--length', type=int, default=200,
                        help='Maximum number of tokens to generate')
    parser.add_argument('--temperature', type=float, default=0.8,
                        help='Sampling temperature (0.1-2.0)')
    parser.add_argument('--top_k', type=int, default=40,
                        help='Top-k sampling (0 to disable)')
    parser.add_argument('--top_p', type=float, default=0.9,
                        help='Top-p (nucleus) sampling (0-1, 0 to disable)')
    parser.add_argument('--repetition_penalty', type=float, default=1.1,
                        help='Repetition penalty (1.0 = no penalty)')
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cuda', 'cpu'],
                        help='Device to run on')
    parser.add_argument('--interactive', action='store_true',
                        help='Enter interactive mode')

    args = parser.parse_args()

    # Create generator
    generator = TextGenerator(args.checkpoint, device=args.device)

    # Interactive mode
    if args.interactive or args.prompt is None:
        interactive_mode(generator)
        return

    # Single generation mode
    print(f"\nPrompt: {args.prompt}")
    print(f"Settings: temp={args.temperature}, top_k={args.top_k}, "
          f"top_p={args.top_p}, rep_penalty={args.repetition_penalty}")
    print("\nGenerating...\n")

    output = generator.generate(
        args.prompt,
        max_length=args.length,
        temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None,
        top_p=args.top_p if args.top_p > 0 else None,
        repetition_penalty=args.repetition_penalty
    )

    print("=" * 60)
    print(output)
    print("=" * 60)


# Example API for integration with AI Assistant
class LLMBackend:
    """
    Simple API wrapper for integrating with your AI Assistant

    Usage in your AI assistant:
        llm = LLMBackend('checkpoints/best_model.pt')
        response = llm.complete("The meaning of life is")
    """

    def __init__(self, checkpoint_path, device='auto'):
        self.generator = TextGenerator(checkpoint_path, device)

    def complete(self, prompt, max_tokens=150, temperature=0.7):
        """Simple completion API"""
        return self.generator.generate(
            prompt,
            max_length=max_tokens,
            temperature=temperature,
            top_p=0.9,
            repetition_penalty=1.1
        )

    def chat(self, message, context="", max_tokens=150):
        """Chat-style API with context"""
        full_prompt = f"{context}\nUser: {message}\nAssistant:"
        return self.generator.generate(
            full_prompt,
            max_length=max_tokens,
            temperature=0.8
        )


if __name__ == "__main__":
    main()
