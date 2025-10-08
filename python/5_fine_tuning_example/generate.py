"""
Generate text using fine-tuned model
"""

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import argparse


def generate_text(model, tokenizer, prompt, max_length=200, temperature=0.8,
                  top_k=50, top_p=0.9, num_samples=1):
    """Generate text from a prompt"""
    device = next(model.parameters()).device

    # Encode prompt
    input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)

    # Generate
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_length=max_length,
            temperature=temperature,
            do_sample=True,
            top_k=top_k,
            top_p=top_p,
            num_return_sequences=num_samples,
            pad_token_id=tokenizer.eos_token_id
        )

    # Decode
    texts = [tokenizer.decode(output, skip_special_tokens=True) for output in outputs]
    return texts


def main():
    parser = argparse.ArgumentParser(description='Generate text with fine-tuned model')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to fine-tuned model directory')
    parser.add_argument('--prompt', type=str, default=None,
                        help='Starting prompt')
    parser.add_argument('--length', type=int, default=200,
                        help='Maximum length')
    parser.add_argument('--temperature', type=float, default=0.8)
    parser.add_argument('--top_k', type=int, default=50)
    parser.add_argument('--top_p', type=float, default=0.9)
    parser.add_argument('--num_samples', type=int, default=1,
                        help='Number of samples to generate')
    parser.add_argument('--interactive', action='store_true')

    args = parser.parse_args()

    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Loading model from {args.model_path}...")

    tokenizer = GPT2Tokenizer.from_pretrained(args.model_path)
    model = GPT2LMHeadModel.from_pretrained(args.model_path)
    model = model.to(device)
    model.eval()

    print(f"✓ Model loaded on {device}\n")

    # Interactive mode
    if args.interactive or args.prompt is None:
        print("="*60)
        print("Interactive Mode")
        print("="*60)
        print("Type 'quit' to exit\n")

        while True:
            prompt = input("🤖 Prompt: ").strip()

            if prompt.lower() in ['quit', 'exit', 'q']:
                break

            if not prompt:
                continue

            print("\n📝 Generating...\n")

            texts = generate_text(
                model, tokenizer, prompt,
                max_length=args.length,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                num_samples=args.num_samples
            )

            for i, text in enumerate(texts):
                if args.num_samples > 1:
                    print(f"--- Sample {i+1} ---")
                print(text)
                print()

            print("-"*60 + "\n")

    else:
        # Single generation
        print(f"Prompt: {args.prompt}\n")
        texts = generate_text(
            model, tokenizer, args.prompt,
            max_length=args.length,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            num_samples=args.num_samples
        )

        for i, text in enumerate(texts):
            if args.num_samples > 1:
                print(f"\n--- Sample {i+1} ---")
            print(text)


if __name__ == "__main__":
    main()
