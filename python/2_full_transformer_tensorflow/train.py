"""
Training Script for TensorFlow Transformer
==========================================

Uses Keras model.fit() API for simplified training.
TensorFlow provides built-in training loop, callbacks, and monitoring.

Usage:
    python train.py --dataset shakespeare --config nano --epochs 50
"""

import tensorflow as tf
from tensorflow import keras
import numpy as np
import argparse
from pathlib import Path
import urllib.request

from model import create_model


class Tokenizer:
    """Simple character-level tokenizer"""

    def __init__(self):
        self.char_to_idx = {}
        self.idx_to_char = {}

    def fit(self, text):
        chars = sorted(list(set(text)))
        self.char_to_idx = {ch: i for i, ch in enumerate(chars)}
        self.idx_to_char = {i: ch for i, ch in enumerate(chars)}
        return self

    def encode(self, text):
        return [self.char_to_idx[ch] for ch in text]

    def decode(self, indices):
        return ''.join([self.idx_to_char[i] for i in indices])

    @property
    def vocab_size(self):
        return len(self.char_to_idx)


def load_dataset(dataset_name):
    """Load text dataset"""
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)

    if dataset_name == "shakespeare":
        filepath = data_dir / "shakespeare.txt"
        if not filepath.exists():
            print("Downloading Shakespeare dataset...")
            url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
            urllib.request.urlretrieve(url, filepath)

        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    else:
        with open(dataset_name, 'r', encoding='utf-8') as f:
            return f.read()


def create_dataset(data, block_size, batch_size, shuffle=True):
    """
    Create TensorFlow Dataset for training

    Args:
        data: List of token indices
        block_size: Sequence length
        batch_size: Batch size
        shuffle: Whether to shuffle data

    Returns:
        tf.data.Dataset
    """
    # Create sequences
    sequences = []
    for i in range(len(data) - block_size):
        x = data[i:i + block_size]
        y = data[i + 1:i + block_size + 1]
        sequences.append((x, y))

    # Convert to numpy arrays
    x_data = np.array([seq[0] for seq in sequences], dtype=np.int32)
    y_data = np.array([seq[1] for seq in sequences], dtype=np.int32)

    # Create tf.data.Dataset
    dataset = tf.data.Dataset.from_tensor_slices((x_data, y_data))

    if shuffle:
        dataset = dataset.shuffle(buffer_size=10000)

    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


class GenerateTextCallback(keras.callbacks.Callback):
    """
    Custom callback to generate sample text during training

    This helps monitor the model's progress by generating text
    periodically during training.
    """

    def __init__(self, tokenizer, prompt="The ", every_n_epochs=5):
        super().__init__()
        self.tokenizer = tokenizer
        self.prompt = prompt
        self.every_n_epochs = every_n_epochs

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.every_n_epochs == 0:
            # Generate sample text
            prompt_tokens = self.tokenizer.encode(self.prompt)
            start_tokens = tf.constant([prompt_tokens], dtype=tf.int32)

            generated = self.model.generate(start_tokens, max_new_tokens=100, temperature=0.8)
            generated_text = self.tokenizer.decode(generated[0].numpy().tolist())

            print(f"\n{'='*60}")
            print(f"Sample generation at epoch {epoch + 1}:")
            print(f"{generated_text[:200]}...")
            print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description='Train TensorFlow Transformer')
    parser.add_argument('--dataset', type=str, default='shakespeare')
    parser.add_argument('--config', type=str, default='nano',
                        choices=['nano', 'tiny', 'small', 'medium'])
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--block_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')

    args = parser.parse_args()

    # Create directories
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(exist_ok=True)

    # Load dataset
    print(f"Loading dataset: {args.dataset}")
    text = load_dataset(args.dataset)
    print(f"Dataset size: {len(text):,} characters")

    # Create tokenizer
    tokenizer = Tokenizer()
    tokenizer.fit(text)
    print(f"Vocabulary size: {tokenizer.vocab_size}")

    # Encode text
    data = tokenizer.encode(text)

    # Split train/val
    split_idx = int(0.9 * len(data))
    train_data = data[:split_idx]
    val_data = data[split_idx:]

    print(f"Train size: {len(train_data):,} tokens")
    print(f"Val size: {len(val_data):,} tokens")

    # Create datasets
    train_dataset = create_dataset(train_data, args.block_size, args.batch_size, shuffle=True)
    val_dataset = create_dataset(val_data, args.block_size, args.batch_size, shuffle=False)

    # Create model
    print(f"\nCreating {args.config} model...")
    model = create_model(tokenizer.vocab_size, config=args.config)

    # Compile model (Keras magic!)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.lr),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )

    # Callbacks
    callbacks = [
        # Save best model
        keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_dir / 'best_model.h5'),
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ),
        # Reduce learning rate on plateau
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            verbose=1
        ),
        # Early stopping
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        # TensorBoard logging
        keras.callbacks.TensorBoard(
            log_dir='logs',
            histogram_freq=1
        ),
        # Generate sample text
        GenerateTextCallback(tokenizer, prompt="The ", every_n_epochs=5)
    ]

    # Train model (one line!)
    print("\n" + "="*60)
    print("Starting Training")
    print("="*60 + "\n")

    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1
    )

    # Save final model and tokenizer
    print("\nSaving model and tokenizer...")
    model.save(checkpoint_dir / 'final_model.h5')

    # Save tokenizer
    import json
    tokenizer_config = {
        'char_to_idx': tokenizer.char_to_idx,
        'idx_to_char': {int(k): v for k, v in tokenizer.idx_to_char.items()},
        'vocab_size': tokenizer.vocab_size
    }
    with open(checkpoint_dir / 'tokenizer.json', 'w') as f:
        json.dump(tokenizer_config, f)

    print(f"\n✓ Training complete!")
    print(f"  Models saved to: {checkpoint_dir}")
    print(f"  View training logs: tensorboard --logdir logs")
    print(f"\nTo generate text:")
    print(f"  python generate.py --checkpoint {checkpoint_dir}/best_model.h5")


if __name__ == "__main__":
    main()
