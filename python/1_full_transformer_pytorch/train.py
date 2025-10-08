"""
Training Script for Transformer Language Model
==============================================

This script handles:
1. Loading and preparing text data
2. Creating training and validation datasets
3. Training loop with progress tracking
4. Model checkpointing
5. Loss visualization

Usage:
    python train.py --dataset shakespeare --config small --epochs 50
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import argparse
import os
import time
from pathlib import Path
import matplotlib.pyplot as plt

from model import create_model


class TextDataset(Dataset):
    """
    Simple character-level or word-level text dataset

    Args:
        data: List of token indices
        block_size: Length of sequences to extract
    """

    def __init__(self, data, block_size):
        self.data = data
        self.block_size = block_size

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        """
        Returns a sequence and its target (sequence shifted by 1)

        For language modeling, the target is the input shifted by one position:
        Input:  "hello worl"
        Target: "ello world"
        """
        x = self.data[idx:idx + self.block_size]
        y = self.data[idx + 1:idx + self.block_size + 1]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


class Tokenizer:
    """
    Simple character-level tokenizer

    For production use, you'd want byte-pair encoding (BPE) or WordPiece,
    but character-level is simpler for learning.
    """

    def __init__(self):
        self.char_to_idx = {}
        self.idx_to_char = {}

    def fit(self, text):
        """Build vocabulary from text"""
        chars = sorted(list(set(text)))
        self.char_to_idx = {ch: i for i, ch in enumerate(chars)}
        self.idx_to_char = {i: ch for i, ch in enumerate(chars)}
        return self

    def encode(self, text):
        """Convert text to list of indices"""
        return [self.char_to_idx[ch] for ch in text]

    def decode(self, indices):
        """Convert list of indices to text"""
        return ''.join([self.idx_to_char[i] for i in indices])

    @property
    def vocab_size(self):
        return len(self.char_to_idx)


def load_dataset(dataset_name):
    """
    Load dataset from file or download if not present

    Supported datasets:
    - shakespeare: Tiny Shakespeare dataset
    - custom: Load your own text file
    """
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)

    if dataset_name == "shakespeare":
        filepath = data_dir / "shakespeare.txt"

        if not filepath.exists():
            print("Downloading Shakespeare dataset...")
            import urllib.request
            url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
            urllib.request.urlretrieve(url, filepath)
            print(f"Downloaded to {filepath}")

        with open(filepath, 'r', encoding='utf-8') as f:
            text = f.read()

    elif dataset_name.endswith('.txt'):
        # Custom text file
        with open(dataset_name, 'r', encoding='utf-8') as f:
            text = f.read()

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    return text


def train_epoch(model, dataloader, optimizer, device, epoch, total_epochs):
    """
    Train for one epoch

    Args:
        model: The transformer model
        dataloader: Training data loader
        optimizer: Optimizer (e.g., Adam)
        device: 'cuda' or 'cpu'
        epoch: Current epoch number
        total_epochs: Total number of epochs

    Returns:
        Average loss for the epoch
    """
    model.train()
    total_loss = 0
    start_time = time.time()

    for batch_idx, (x, y) in enumerate(dataloader):
        x, y = x.to(device), y.to(device)

        # Forward pass
        logits, loss = model(x, y)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item()

        # Print progress
        if (batch_idx + 1) % 50 == 0:
            elapsed = time.time() - start_time
            print(f"Epoch [{epoch+1}/{total_epochs}] "
                  f"Batch [{batch_idx+1}/{len(dataloader)}] "
                  f"Loss: {loss.item():.4f} "
                  f"Time: {elapsed:.1f}s")

    return total_loss / len(dataloader)


@torch.no_grad()
def evaluate(model, dataloader, device):
    """
    Evaluate model on validation set

    Args:
        model: The transformer model
        dataloader: Validation data loader
        device: 'cuda' or 'cpu'

    Returns:
        Average validation loss
    """
    model.eval()
    total_loss = 0

    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        logits, loss = model(x, y)
        total_loss += loss.item()

    return total_loss / len(dataloader)


def plot_losses(train_losses, val_losses, save_path='training_plot.png'):
    """Create a plot of training and validation losses"""
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss', linewidth=2)
    plt.plot(val_losses, label='Val Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training Progress', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Plot saved to {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Train Transformer Language Model')
    parser.add_argument('--dataset', type=str, default='shakespeare',
                        help='Dataset name or path to text file')
    parser.add_argument('--config', type=str, default='nano',
                        choices=['nano', 'tiny', 'small', 'medium'],
                        help='Model size configuration')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size for training')
    parser.add_argument('--block_size', type=int, default=128,
                        help='Sequence length')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=3e-4,
                        help='Learning rate')
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cuda', 'cpu'],
                        help='Device to train on')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                        help='Directory to save model checkpoints')
    parser.add_argument('--save_every', type=int, default=10,
                        help='Save checkpoint every N epochs')

    args = parser.parse_args()

    # Setup device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    print(f"Using device: {device}")

    # Create checkpoint directory
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(exist_ok=True)

    # Load dataset
    print(f"\nLoading dataset: {args.dataset}")
    text = load_dataset(args.dataset)
    print(f"Dataset size: {len(text):,} characters")

    # Create tokenizer
    print("\nBuilding tokenizer...")
    tokenizer = Tokenizer()
    tokenizer.fit(text)
    print(f"Vocabulary size: {tokenizer.vocab_size}")

    # Encode text
    data = tokenizer.encode(text)

    # Split into train and validation
    split_idx = int(0.9 * len(data))
    train_data = data[:split_idx]
    val_data = data[split_idx:]

    print(f"Train size: {len(train_data):,} tokens")
    print(f"Val size: {len(val_data):,} tokens")

    # Create datasets
    train_dataset = TextDataset(train_data, args.block_size)
    val_dataset = TextDataset(val_data, args.block_size)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True if device.type == 'cuda' else False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True if device.type == 'cuda' else False
    )

    # Create model
    print(f"\nCreating {args.config} model...")
    model = create_model(tokenizer.vocab_size, config=args.config)
    model = model.to(device)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    # Learning rate scheduler (cosine annealing)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    print("\n" + "=" * 60)
    print("Starting Training")
    print("=" * 60)

    train_losses = []
    val_losses = []
    best_val_loss = float('inf')

    for epoch in range(args.epochs):
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, device, epoch, args.epochs)
        train_losses.append(train_loss)

        # Validate
        val_loss = evaluate(model, val_loader, device)
        val_losses.append(val_loss)

        # Update learning rate
        scheduler.step()

        print(f"\nEpoch [{epoch+1}/{args.epochs}] Summary:")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss:   {val_loss:.4f}")
        print(f"  LR:         {scheduler.get_last_lr()[0]:.6f}")

        # Save checkpoint
        if (epoch + 1) % args.save_every == 0 or val_loss < best_val_loss:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'config': args.config,
                'vocab_size': tokenizer.vocab_size,
                'tokenizer_char_to_idx': tokenizer.char_to_idx,
                'tokenizer_idx_to_char': tokenizer.idx_to_char,
            }

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                checkpoint_path = checkpoint_dir / 'best_model.pt'
                torch.save(checkpoint, checkpoint_path)
                print(f"  ✓ Saved best model (val_loss: {val_loss:.4f})")

            if (epoch + 1) % args.save_every == 0:
                checkpoint_path = checkpoint_dir / f'checkpoint_epoch_{epoch+1}.pt'
                torch.save(checkpoint, checkpoint_path)
                print(f"  ✓ Saved checkpoint to {checkpoint_path}")

        # Generate sample text
        if (epoch + 1) % 5 == 0:
            model.eval()
            prompt = "The"
            prompt_tokens = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long).to(device)
            generated = model.generate(prompt_tokens, max_new_tokens=100, temperature=0.8)
            generated_text = tokenizer.decode(generated[0].tolist())
            print(f"\n  Sample generation:\n  '{generated_text[:200]}...'\n")

        print("-" * 60)

    # Plot training curves
    print("\nGenerating training plot...")
    plot_losses(train_losses, val_losses, save_path='training_plot.png')

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Model checkpoints saved to: {checkpoint_dir}")
    print("\nTo generate text, run:")
    print(f"  python generate.py --checkpoint {checkpoint_dir}/best_model.pt")


if __name__ == "__main__":
    main()
