"""
Attention Pattern Visualization Tool

Visualize self-attention patterns from transformer models to understand
what the model is focusing on at each layer and head.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Optional, Tuple
import os


class AttentionVisualizer:
    """Visualize attention patterns from transformer models."""

    def __init__(self, figsize=(12, 10), cmap='viridis'):
        """
        Initialize attention visualizer.

        Args:
            figsize: Figure size for plots
            cmap: Colormap for heatmaps
        """
        self.figsize = figsize
        self.cmap = cmap
        sns.set_style("whitegrid")

    def plot_attention_head(
        self,
        attention_weights: np.ndarray,
        tokens: List[str],
        layer: int,
        head: int,
        save_path: Optional[str] = None
    ):
        """
        Plot attention pattern for a single head.

        Args:
            attention_weights: Attention weights [seq_len, seq_len]
            tokens: List of token strings
            layer: Layer number
            head: Head number
            save_path: Path to save figure (optional)
        """
        plt.figure(figsize=(10, 8))

        sns.heatmap(
            attention_weights,
            xticklabels=tokens,
            yticklabels=tokens,
            cmap=self.cmap,
            cbar_kws={'label': 'Attention Weight'},
            square=True,
            linewidths=0.5
        )

        plt.title(f'Attention Pattern - Layer {layer}, Head {head}', fontsize=14, pad=20)
        plt.xlabel('Keys (Attended To)', fontsize=12)
        plt.ylabel('Queries (Attending From)', fontsize=12)

        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved attention plot to {save_path}")

        plt.show()

    def plot_all_heads(
        self,
        attention_weights: List[np.ndarray],
        tokens: List[str],
        layer: int,
        save_path: Optional[str] = None
    ):
        """
        Plot attention patterns for all heads in a layer.

        Args:
            attention_weights: List of attention weights for each head
            tokens: List of token strings
            layer: Layer number
            save_path: Path to save figure (optional)
        """
        num_heads = len(attention_weights)
        cols = min(4, num_heads)
        rows = (num_heads + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))

        if num_heads == 1:
            axes = np.array([axes])

        axes = axes.flatten()

        for head_idx, (ax, attn) in enumerate(zip(axes[:num_heads], attention_weights)):
            sns.heatmap(
                attn,
                xticklabels=tokens if head_idx >= num_heads - cols else [],
                yticklabels=tokens if head_idx % cols == 0 else [],
                cmap=self.cmap,
                ax=ax,
                cbar=True,
                square=True,
                cbar_kws={'label': 'Weight'}
            )

            ax.set_title(f'Head {head_idx}', fontsize=10)

            if head_idx >= num_heads - cols:
                ax.set_xlabel('Keys', fontsize=9)
            if head_idx % cols == 0:
                ax.set_ylabel('Queries', fontsize=9)

        # Hide unused subplots
        for idx in range(num_heads, len(axes)):
            axes[idx].axis('off')

        plt.suptitle(f'All Attention Heads - Layer {layer}', fontsize=14, y=1.01)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved multi-head plot to {save_path}")

        plt.show()

    def plot_attention_summary(
        self,
        attention_weights: np.ndarray,
        tokens: List[str],
        save_path: Optional[str] = None
    ):
        """
        Plot summary statistics of attention patterns.

        Args:
            attention_weights: Attention weights [seq_len, seq_len]
            tokens: List of token strings
            save_path: Path to save figure (optional)
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        # 1. Attention heatmap
        sns.heatmap(
            attention_weights,
            xticklabels=tokens,
            yticklabels=tokens,
            cmap=self.cmap,
            ax=axes[0, 0],
            square=True,
            cbar_kws={'label': 'Attention Weight'}
        )
        axes[0, 0].set_title('Attention Heatmap')
        axes[0, 0].set_xlabel('Keys')
        axes[0, 0].set_ylabel('Queries')

        # 2. Row-wise attention (where each token attends)
        row_attention = attention_weights.mean(axis=1)
        axes[0, 1].barh(range(len(tokens)), row_attention, color='skyblue')
        axes[0, 1].set_yticks(range(len(tokens)))
        axes[0, 1].set_yticklabels(tokens)
        axes[0, 1].set_xlabel('Average Attention Received')
        axes[0, 1].set_title('Average Attention Per Query')
        axes[0, 1].invert_yaxis()

        # 3. Column-wise attention (how much attention each token receives)
        col_attention = attention_weights.mean(axis=0)
        axes[1, 0].bar(range(len(tokens)), col_attention, color='lightcoral')
        axes[1, 0].set_xticks(range(len(tokens)))
        axes[1, 0].set_xticklabels(tokens, rotation=45, ha='right')
        axes[1, 0].set_ylabel('Average Attention Given')
        axes[1, 0].set_title('Average Attention Per Key')

        # 4. Attention entropy (measure of focus)
        entropy = -np.sum(attention_weights * np.log(attention_weights + 1e-10), axis=1)
        axes[1, 1].plot(range(len(tokens)), entropy, marker='o', color='green')
        axes[1, 1].set_xticks(range(len(tokens)))
        axes[1, 1].set_xticklabels(tokens, rotation=45, ha='right')
        axes[1, 1].set_ylabel('Attention Entropy')
        axes[1, 1].set_title('Attention Entropy per Query (lower = more focused)')
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved attention summary to {save_path}")

        plt.show()

    def plot_layer_comparison(
        self,
        attention_weights_by_layer: List[np.ndarray],
        tokens: List[str],
        save_path: Optional[str] = None
    ):
        """
        Compare attention patterns across layers.

        Args:
            attention_weights_by_layer: List of attention weights per layer
            tokens: List of token strings
            save_path: Path to save figure (optional)
        """
        num_layers = len(attention_weights_by_layer)
        cols = min(4, num_layers)
        rows = (num_layers + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))

        if num_layers == 1:
            axes = np.array([axes])

        axes = axes.flatten()

        for layer_idx, (ax, attn) in enumerate(zip(axes[:num_layers], attention_weights_by_layer)):
            sns.heatmap(
                attn,
                xticklabels=tokens if layer_idx >= num_layers - cols else [],
                yticklabels=tokens if layer_idx % cols == 0 else [],
                cmap=self.cmap,
                ax=ax,
                cbar=True,
                square=True
            )

            ax.set_title(f'Layer {layer_idx}', fontsize=10)

        # Hide unused subplots
        for idx in range(num_layers, len(axes)):
            axes[idx].axis('off')

        plt.suptitle('Attention Patterns Across Layers', fontsize=14, y=1.01)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved layer comparison to {save_path}")

        plt.show()

    def animate_attention_evolution(
        self,
        attention_history: List[np.ndarray],
        tokens: List[str],
        save_path: Optional[str] = None
    ):
        """
        Create animation showing how attention evolves during generation.

        Args:
            attention_history: List of attention matrices at each step
            tokens: List of token strings
            save_path: Path to save animation (optional)
        """
        # Note: Requires matplotlib animation
        from matplotlib.animation import FuncAnimation

        fig, ax = plt.subplots(figsize=(10, 8))

        def update(frame):
            ax.clear()
            attn = attention_history[frame]
            current_tokens = tokens[:attn.shape[0]]

            sns.heatmap(
                attn,
                xticklabels=current_tokens,
                yticklabels=current_tokens,
                cmap=self.cmap,
                ax=ax,
                square=True,
                vmin=0,
                vmax=1,
                cbar_kws={'label': 'Attention Weight'}
            )

            ax.set_title(f'Attention Evolution - Step {frame + 1}/{len(attention_history)}')
            ax.set_xlabel('Keys')
            ax.set_ylabel('Queries')

        anim = FuncAnimation(fig, update, frames=len(attention_history), interval=500)

        if save_path:
            anim.save(save_path, writer='pillow', fps=2)
            print(f"Saved animation to {save_path}")

        plt.show()


def extract_attention_from_model(model, input_ids, layer_idx=0, head_idx=0):
    """
    Extract attention weights from a PyTorch model.

    Args:
        model: Transformer model
        input_ids: Input token IDs
        layer_idx: Layer to extract from
        head_idx: Head to extract from

    Returns:
        Attention weights as numpy array
    """
    model.eval()

    # This is model-specific - adjust based on your model architecture
    with torch.no_grad():
        # Hook to capture attention weights
        attention_weights = []

        def hook_fn(module, input, output):
            # Assuming output contains attention weights
            attention_weights.append(output)

        # Register hook (adjust based on model structure)
        # Example: model.transformer.h[layer_idx].attn.register_forward_hook(hook_fn)

        # Forward pass
        outputs = model(input_ids)

        # Extract attention (model-specific)
        # attn = attention_weights[0][head_idx].cpu().numpy()

    # Placeholder return
    return np.random.rand(10, 10)  # Replace with actual extraction


if __name__ == "__main__":
    # Demo usage
    print("=== Attention Visualizer Demo ===\n")

    # Create sample attention pattern
    seq_len = 10
    tokens = ["The", "cat", "sat", "on", "the", "mat", "and", "looked", "around", "."]

    # Simulate attention weights
    np.random.seed(42)
    attention = np.random.rand(seq_len, seq_len)

    # Make it look more like real attention (stronger diagonal, decay)
    for i in range(seq_len):
        for j in range(seq_len):
            distance = abs(i - j)
            attention[i, j] *= np.exp(-distance / 3)

    # Normalize rows to sum to 1 (softmax-like)
    attention = attention / attention.sum(axis=1, keepdims=True)

    # Create visualizer
    viz = AttentionVisualizer()

    # Plot single head
    print("Plotting single attention head...")
    viz.plot_attention_head(attention, tokens, layer=0, head=0)

    # Plot summary
    print("\nPlotting attention summary...")
    viz.plot_attention_summary(attention, tokens)

    print("\nDemo complete!")
