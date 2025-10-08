"""
Text Generation with TensorFlow Transformer
===========================================

Load trained model and generate text interactively.

Usage:
    python generate.py --checkpoint checkpoints/best_model.h5
"""

import tensorflow as tf
from tensorflow import keras
import argparse
import json
from pathlib import Path

from model import TransformerLM


class TextGenerator:
    """Text generator for integration with AI assistants"""

    def __init__(self, checkpoint_path, tokenizer_path=None):
        """
        Initialize generator

        Args:
            checkpoint_path: Path to .h5 model file
            tokenizer_path: Path to tokenizer.json (auto-detected if None)
        """
        print(f"Loading model from {checkpoint_path}...")

        # Load model
        self.model = keras.models.load_model(checkpoint_path, compile=False)

        # Load tokenizer
        if tokenizer_path is None:
            tokenizer_path = Path(checkpoint_path).parent / 'tokenizer.json'

        with open(tokenizer_path, 'r') as f:
            tokenizer_config = json.load(f)

        self.char_to_idx = tokenizer_config['char_to_idx']
        self.idx_to_char = {int(k): v for k, v in tokenizer_config['idx_to_char'].items()}
        self.vocab_size = tokenizer_config['vocab_size']

        print(f"✓ Model loaded (vocab size: {self.vocab_size})")

    def encode(self, text):
        """Convert text to token indices"""
        return [self.char_to_idx.get(ch, 0) for ch in text]

    def decode(self, indices):
        """Convert indices to text"""
        return ''.join([self.idx_to_char.get(i, '?') for i in indices])

    def generate(self, prompt, max_length=200, temperature=0.8):
        """
        Generate text from prompt

        Args:
            prompt: Starting text
            max_length: Max tokens to generate
            temperature: Sampling temperature

        Returns:
            Generated text string
        """
        # Encode prompt
        tokens = self.encode(prompt)
        input_ids = tf.constant([tokens], dtype=tf.int32)

        # Generate
        generated = self.model.generate(input_ids, max_length, temperature)

        # Decode and return
        return self.decode(generated[0].numpy().tolist())


def interactive_mode(generator):
    """Interactive generation loop"""
    print("\n" + "="*60)
    print("Interactive Text Generation")
    print("="*60)
    print("\nType 'quit' to exit\n")

    settings = {
        'max_length': 200,
        'temperature': 0.8
    }

    while True:
        try:
            prompt = input("🤖 Prompt: ").strip()

            if not prompt:
                continue

            if prompt.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break

            # Generate
            print("\n📝 Generating...", end='', flush=True)
            output = generator.generate(prompt, **settings)
            print("\r" + " "*20 + "\r", end='')
            print(f"📝 Generated:\n\n{output}\n")
            print("-"*60)

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--prompt', type=str, default=None)
    parser.add_argument('--length', type=int, default=200)
    parser.add_argument('--temperature', type=float, default=0.8)
    parser.add_argument('--interactive', action='store_true')

    args = parser.parse_args()

    # Create generator
    generator = TextGenerator(args.checkpoint)

    # Interactive or single generation
    if args.interactive or args.prompt is None:
        interactive_mode(generator)
    else:
        print(f"\nPrompt: {args.prompt}\n")
        output = generator.generate(args.prompt, args.length, args.temperature)
        print("="*60)
        print(output)
        print("="*60)


if __name__ == "__main__":
    main()
