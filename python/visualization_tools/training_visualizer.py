"""
Training Curve Visualization Tool

Visualize training progress including loss curves, learning rate schedules,
gradient norms, and other training metrics.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
import json
import os


class TrainingVisualizer:
    """Visualize training metrics and curves."""

    def __init__(self, figsize=(12, 8)):
        """
        Initialize training visualizer.

        Args:
            figsize: Default figure size for plots
        """
        self.figsize = figsize
        sns.set_style("darkgrid")

    def plot_loss_curves(
        self,
        train_losses: List[float],
        val_losses: Optional[List[float]] = None,
        smoothing: float = 0.9,
        save_path: Optional[str] = None
    ):
        """
        Plot training and validation loss curves.

        Args:
            train_losses: List of training losses
            val_losses: List of validation losses (optional)
            smoothing: Exponential moving average smoothing factor
            save_path: Path to save figure (optional)
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Raw loss curves
        epochs = list(range(1, len(train_losses) + 1))
        axes[0].plot(epochs, train_losses, label='Train Loss', alpha=0.6, linewidth=1)

        if val_losses is not None:
            val_epochs = list(range(1, len(val_losses) + 1))
            axes[0].plot(val_epochs, val_losses, label='Val Loss', alpha=0.6, linewidth=1)

        # Smoothed curves
        smoothed_train = self._exponential_moving_average(train_losses, smoothing)
        axes[0].plot(epochs, smoothed_train, label='Train Loss (smoothed)',
                    linewidth=2, color='blue')

        if val_losses is not None:
            smoothed_val = self._exponential_moving_average(val_losses, smoothing)
            axes[0].plot(val_epochs, smoothed_val, label='Val Loss (smoothed)',
                        linewidth=2, color='orange')

        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Loss', fontsize=12)
        axes[0].set_title('Training Loss Curves', fontsize=14)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Perplexity
        train_perplexity = [np.exp(loss) for loss in train_losses]
        axes[1].plot(epochs, train_perplexity, label='Train Perplexity', alpha=0.8)

        if val_losses is not None:
            val_perplexity = [np.exp(loss) for loss in val_losses]
            axes[1].plot(val_epochs, val_perplexity, label='Val Perplexity', alpha=0.8)

        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Perplexity', fontsize=12)
        axes[1].set_title('Model Perplexity', fontsize=14)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved loss curves to {save_path}")

        plt.show()

    def plot_learning_rate(
        self,
        learning_rates: List[float],
        save_path: Optional[str] = None
    ):
        """
        Plot learning rate schedule.

        Args:
            learning_rates: List of learning rates per step/epoch
            save_path: Path to save figure (optional)
        """
        plt.figure(figsize=(10, 6))

        steps = list(range(1, len(learning_rates) + 1))
        plt.plot(steps, learning_rates, linewidth=2, color='green')

        plt.xlabel('Step', fontsize=12)
        plt.ylabel('Learning Rate', fontsize=12)
        plt.title('Learning Rate Schedule', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.yscale('log')

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved learning rate plot to {save_path}")

        plt.show()

    def plot_gradient_norms(
        self,
        gradient_norms: List[float],
        clip_value: Optional[float] = None,
        save_path: Optional[str] = None
    ):
        """
        Plot gradient norm evolution.

        Args:
            gradient_norms: List of gradient norms
            clip_value: Gradient clipping value (optional)
            save_path: Path to save figure (optional)
        """
        plt.figure(figsize=(12, 6))

        steps = list(range(1, len(gradient_norms) + 1))
        plt.plot(steps, gradient_norms, alpha=0.6, linewidth=1, label='Gradient Norm')

        # Smoothed version
        smoothed = self._exponential_moving_average(gradient_norms, 0.9)
        plt.plot(steps, smoothed, linewidth=2, label='Gradient Norm (smoothed)')

        if clip_value is not None:
            plt.axhline(y=clip_value, color='r', linestyle='--',
                       label=f'Clip Value: {clip_value}', linewidth=2)

        plt.xlabel('Step', fontsize=12)
        plt.ylabel('Gradient Norm', fontsize=12)
        plt.title('Gradient Norm Evolution', fontsize=14)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.yscale('log')

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved gradient norms to {save_path}")

        plt.show()

    def plot_training_dashboard(
        self,
        metrics: Dict[str, List[float]],
        save_path: Optional[str] = None
    ):
        """
        Create comprehensive training dashboard.

        Args:
            metrics: Dictionary with metric names as keys and value lists
                    Expected keys: 'train_loss', 'val_loss', 'learning_rate',
                                  'gradient_norm', 'epoch_time'
            save_path: Path to save figure (optional)
        """
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

        # 1. Loss curves
        ax1 = fig.add_subplot(gs[0, :])
        if 'train_loss' in metrics:
            epochs = list(range(1, len(metrics['train_loss']) + 1))
            ax1.plot(epochs, metrics['train_loss'], label='Train Loss', alpha=0.7)
        if 'val_loss' in metrics:
            epochs = list(range(1, len(metrics['val_loss']) + 1))
            ax1.plot(epochs, metrics['val_loss'], label='Val Loss', alpha=0.7)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training Loss', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. Learning rate
        ax2 = fig.add_subplot(gs[1, 0])
        if 'learning_rate' in metrics:
            steps = list(range(1, len(metrics['learning_rate']) + 1))
            ax2.plot(steps, metrics['learning_rate'], color='green')
            ax2.set_yscale('log')
        ax2.set_xlabel('Step')
        ax2.set_ylabel('Learning Rate')
        ax2.set_title('Learning Rate Schedule', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)

        # 3. Gradient norms
        ax3 = fig.add_subplot(gs[1, 1])
        if 'gradient_norm' in metrics:
            steps = list(range(1, len(metrics['gradient_norm']) + 1))
            ax3.plot(steps, metrics['gradient_norm'], alpha=0.6)
            smoothed = self._exponential_moving_average(metrics['gradient_norm'], 0.9)
            ax3.plot(steps, smoothed, linewidth=2, label='Smoothed')
        ax3.set_xlabel('Step')
        ax3.set_ylabel('Gradient Norm')
        ax3.set_title('Gradient Norms', fontsize=12, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. Training time
        ax4 = fig.add_subplot(gs[2, 0])
        if 'epoch_time' in metrics:
            epochs = list(range(1, len(metrics['epoch_time']) + 1))
            ax4.bar(epochs, metrics['epoch_time'], alpha=0.7, color='steelblue')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Time (seconds)')
        ax4.set_title('Time per Epoch', fontsize=12, fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='y')

        # 5. Perplexity
        ax5 = fig.add_subplot(gs[2, 1])
        if 'train_loss' in metrics:
            epochs = list(range(1, len(metrics['train_loss']) + 1))
            perplexity = [np.exp(loss) for loss in metrics['train_loss']]
            ax5.plot(epochs, perplexity, label='Train Perplexity')
        if 'val_loss' in metrics:
            epochs = list(range(1, len(metrics['val_loss']) + 1))
            perplexity = [np.exp(loss) for loss in metrics['val_loss']]
            ax5.plot(epochs, perplexity, label='Val Perplexity')
        ax5.set_xlabel('Epoch')
        ax5.set_ylabel('Perplexity')
        ax5.set_title('Model Perplexity', fontsize=12, fontweight='bold')
        ax5.legend()
        ax5.grid(True, alpha=0.3)

        plt.suptitle('Training Dashboard', fontsize=16, fontweight='bold', y=0.995)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved training dashboard to {save_path}")

        plt.show()

    def compare_runs(
        self,
        runs: Dict[str, List[float]],
        metric_name: str = 'loss',
        save_path: Optional[str] = None
    ):
        """
        Compare multiple training runs.

        Args:
            runs: Dictionary with run names as keys and metric lists as values
            metric_name: Name of the metric being compared
            save_path: Path to save figure (optional)
        """
        plt.figure(figsize=(12, 7))

        for run_name, values in runs.items():
            epochs = list(range(1, len(values) + 1))
            plt.plot(epochs, values, label=run_name, linewidth=2, alpha=0.8)

        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel(metric_name.capitalize(), fontsize=12)
        plt.title(f'{metric_name.capitalize()} Comparison Across Runs', fontsize=14)
        plt.legend()
        plt.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved run comparison to {save_path}")

        plt.show()

    def plot_convergence(
        self,
        losses: List[float],
        window: int = 50,
        threshold: float = 0.01,
        save_path: Optional[str] = None
    ):
        """
        Visualize training convergence.

        Args:
            losses: List of losses
            window: Window size for moving average
            threshold: Threshold for determining convergence
            save_path: Path to save figure (optional)
        """
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))

        steps = list(range(1, len(losses) + 1))

        # Loss curve with convergence threshold
        axes[0].plot(steps, losses, alpha=0.5, label='Loss')

        moving_avg = self._moving_average(losses, window)
        axes[0].plot(steps[window-1:], moving_avg,
                    linewidth=2, label=f'Moving Average (window={window})')

        # Mark convergence point
        if len(moving_avg) > 1:
            convergence_step = self._find_convergence(moving_avg, threshold)
            if convergence_step is not None:
                axes[0].axvline(x=convergence_step + window,
                              color='r', linestyle='--',
                              label=f'Convergence (threshold={threshold})')

        axes[0].set_xlabel('Step')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Loss Convergence')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Loss improvement rate
        if len(losses) > 1:
            improvement = [-((losses[i] - losses[i-1]) / losses[i-1])
                          for i in range(1, len(losses))]
            axes[1].plot(range(2, len(losses) + 1), improvement)
            axes[1].axhline(y=0, color='k', linestyle='-', linewidth=0.5)
            axes[1].axhline(y=threshold, color='r', linestyle='--',
                          label=f'Threshold: {threshold}')

        axes[1].set_xlabel('Step')
        axes[1].set_ylabel('Relative Improvement')
        axes[1].set_title('Loss Improvement Rate')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved convergence plot to {save_path}")

        plt.show()

    @staticmethod
    def _exponential_moving_average(values: List[float], smoothing: float) -> List[float]:
        """Calculate exponential moving average."""
        smoothed = []
        ema = values[0]

        for value in values:
            ema = smoothing * ema + (1 - smoothing) * value
            smoothed.append(ema)

        return smoothed

    @staticmethod
    def _moving_average(values: List[float], window: int) -> List[float]:
        """Calculate simple moving average."""
        return [
            sum(values[i:i+window]) / window
            for i in range(len(values) - window + 1)
        ]

    @staticmethod
    def _find_convergence(values: List[float], threshold: float) -> Optional[int]:
        """Find convergence point where improvement falls below threshold."""
        for i in range(1, len(values)):
            improvement = abs((values[i] - values[i-1]) / values[i-1])
            if improvement < threshold:
                return i
        return None

    def save_metrics(self, metrics: Dict[str, List[float]], filepath: str):
        """Save training metrics to JSON file."""
        with open(filepath, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"Saved metrics to {filepath}")

    def load_metrics(self, filepath: str) -> Dict[str, List[float]]:
        """Load training metrics from JSON file."""
        with open(filepath, 'r') as f:
            metrics = json.load(f)
        print(f"Loaded metrics from {filepath}")
        return metrics


if __name__ == "__main__":
    # Demo usage
    print("=== Training Visualizer Demo ===\n")

    # Create sample training data
    np.random.seed(42)
    epochs = 100

    # Simulate training loss (decreasing with noise)
    train_loss = [5.0 * np.exp(-i/30) + np.random.rand() * 0.3 for i in range(epochs)]
    val_loss = [5.2 * np.exp(-i/30) + np.random.rand() * 0.4 for i in range(0, epochs, 5)]

    # Simulate other metrics
    learning_rates = [0.001 * (0.98 ** i) for i in range(epochs)]
    gradient_norms = [10.0 * np.exp(-i/40) + np.random.rand() * 2 for i in range(epochs)]
    epoch_times = [60 + np.random.rand() * 10 for _ in range(epochs)]

    # Create visualizer
    viz = TrainingVisualizer()

    # Plot loss curves
    print("Plotting loss curves...")
    viz.plot_loss_curves(train_loss, val_loss)

    # Plot comprehensive dashboard
    print("\nPlotting training dashboard...")
    metrics = {
        'train_loss': train_loss,
        'val_loss': val_loss,
        'learning_rate': learning_rates,
        'gradient_norm': gradient_norms,
        'epoch_time': epoch_times
    }
    viz.plot_training_dashboard(metrics)

    # Plot convergence
    print("\nPlotting convergence analysis...")
    viz.plot_convergence(train_loss)

    print("\nDemo complete!")
