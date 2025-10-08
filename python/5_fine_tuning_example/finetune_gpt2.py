"""
Fine-Tuning Pre-Trained Models
===============================

Instead of training from scratch, we can fine-tune existing models like GPT-2.
This is much faster and often gives better results!

What is Fine-Tuning?
--------------------
1. Start with a pre-trained model (trained on billions of tokens)
2. Continue training on your specific data
3. Model adapts to your domain while keeping general knowledge

Examples:
- Customer service chatbot
- Code completion for your framework
- Writing in a specific style
- Domain-specific text generation

This example shows fine-tuning GPT-2 from Hugging Face.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config
from transformers import AdamW, get_linear_schedule_with_warmup
import argparse
from pathlib import Path
from tqdm import tqdm


class TextDataset(Dataset):
    """
    Dataset for fine-tuning on custom text

    The tokenizer splits text into subword tokens (like "running" -> "run", "ning")
    This is more efficient than character-level!
    """

    def __init__(self, texts, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []

        print("Tokenizing texts...")
        for text in tqdm(texts):
            # Tokenize and add special tokens
            tokens = tokenizer.encode(
                text,
                add_special_tokens=True,
                max_length=max_length,
                truncation=True,
                padding='max_length',
                return_tensors='pt'
            )
            self.examples.append(tokens.squeeze())

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


def load_text_data(filepath):
    """Load and split text into training examples"""
    with open(filepath, 'r', encoding='utf-8') as f:
        text = f.read()

    # Split by double newline (paragraphs) or custom delimiter
    # This keeps related text together
    examples = [p.strip() for p in text.split('\n\n') if p.strip()]

    print(f"Loaded {len(examples)} text examples")
    return examples


def train(model, dataloader, optimizer, scheduler, device, epoch, total_epochs):
    """Training loop for one epoch"""
    model.train()
    total_loss = 0
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{total_epochs}")

    for batch in progress_bar:
        batch = batch.to(device)

        # GPT-2 uses same input for inputs and labels (shifted internally)
        outputs = model(batch, labels=batch)
        loss = outputs.loss

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Clip gradients (prevent exploding gradients)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})

    avg_loss = total_loss / len(dataloader)
    return avg_loss


def main():
    parser = argparse.ArgumentParser(description='Fine-tune GPT-2 on custom text')
    parser.add_argument('--data', type=str, required=True,
                        help='Path to training text file')
    parser.add_argument('--model_name', type=str, default='gpt2',
                        choices=['gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'],
                        help='Pre-trained model to fine-tune')
    parser.add_argument('--output_dir', type=str, default='finetuned_model',
                        help='Directory to save fine-tuned model')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size (reduce if OOM)')
    parser.add_argument('--epochs', type=int, default=3,
                        help='Number of epochs')
    parser.add_argument('--lr', type=float, default=5e-5,
                        help='Learning rate (smaller than training from scratch!)')
    parser.add_argument('--max_length', type=int, default=512,
                        help='Maximum sequence length')

    args = parser.parse_args()

    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    # Load pre-trained model and tokenizer
    print(f"\nLoading pre-trained model: {args.model_name}")
    tokenizer = GPT2Tokenizer.from_pretrained(args.model_name)
    model = GPT2LMHeadModel.from_pretrained(args.model_name)

    # Set padding token (GPT-2 doesn't have one by default)
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id

    model = model.to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Load and prepare data
    print(f"\nLoading data from: {args.data}")
    texts = load_text_data(args.data)

    # Create dataset
    dataset = TextDataset(texts, tokenizer, max_length=args.max_length)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2
    )

    # Optimizer and scheduler
    # Use smaller learning rate than training from scratch!
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    total_steps = len(dataloader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=100,
        num_training_steps=total_steps
    )

    # Training loop
    print("\n" + "="*60)
    print("Starting Fine-Tuning")
    print("="*60)

    best_loss = float('inf')

    for epoch in range(args.epochs):
        avg_loss = train(model, dataloader, optimizer, scheduler, device, epoch, args.epochs)

        print(f"\nEpoch {epoch+1} complete. Average loss: {avg_loss:.4f}")

        # Save checkpoint
        if avg_loss < best_loss:
            best_loss = avg_loss
            print("Saving best model...")
            model.save_pretrained(output_dir / "best_model")
            tokenizer.save_pretrained(output_dir / "best_model")

        # Generate sample
        print("\nSample generation:")
        model.eval()
        with torch.no_grad():
            prompt = "Once upon a time"
            input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)
            output = model.generate(
                input_ids,
                max_length=100,
                temperature=0.8,
                do_sample=True,
                top_p=0.9,
                num_return_sequences=1
            )
            generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
            print(f"{generated_text}\n")

    # Save final model
    print("\nSaving final model...")
    model.save_pretrained(output_dir / "final_model")
    tokenizer.save_pretrained(output_dir / "final_model")

    print("\n" + "="*60)
    print("Fine-Tuning Complete!")
    print("="*60)
    print(f"\nModels saved to: {output_dir}")
    print("\nTo use your fine-tuned model:")
    print(f"""
from transformers import GPT2LMHeadModel, GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained('{output_dir}/best_model')
model = GPT2LMHeadModel.from_pretrained('{output_dir}/best_model')

# Generate text
input_ids = tokenizer.encode("Your prompt", return_tensors='pt')
output = model.generate(input_ids, max_length=100)
text = tokenizer.decode(output[0])
print(text)
    """)


if __name__ == "__main__":
    main()
