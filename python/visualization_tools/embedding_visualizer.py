"""
Embedding Visualizer for Transformer Models

Visualize token embeddings, positional encodings, and embedding spaces
using dimensionality reduction techniques (t-SNE, UMAP, PCA).
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import warnings

try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    warnings.warn("UMAP not available. Install with: pip install umap-learn")


class EmbeddingVisualizer:
    """Visualize embeddings from transformer models."""

    def __init__(self, figsize=(12, 8)):
        """
        Args:
            figsize: Figure size for plots (width, height)
        """
        self.figsize = figsize

    def visualize_embeddings_2d(
        self,
        embeddings,
        labels=None,
        method='tsne',
        perplexity=30,
        n_neighbors=15,
        save_path=None,
        title=None,
        show_labels=True
    ):
        """
        Visualize embeddings in 2D using dimensionality reduction.

        Args:
            embeddings: Array of shape [n_samples, embedding_dim]
            labels: Optional list of labels for each embedding
            method: 'tsne', 'umap', or 'pca'
            perplexity: Perplexity for t-SNE (5-50 typical)
            n_neighbors: Number of neighbors for UMAP (2-100)
            save_path: Path to save the figure
            title: Plot title
            show_labels: Whether to annotate points with labels
        """
        # Reduce dimensionality
        if method == 'tsne':
            reducer = TSNE(n_components=2, perplexity=perplexity, random_state=42)
            coords_2d = reducer.fit_transform(embeddings)
        elif method == 'umap':
            if not UMAP_AVAILABLE:
                raise ImportError("UMAP not installed. Use 'tsne' or 'pca' instead.")
            reducer = umap.UMAP(n_components=2, n_neighbors=n_neighbors, random_state=42)
            coords_2d = reducer.fit_transform(embeddings)
        elif method == 'pca':
            reducer = PCA(n_components=2, random_state=42)
            coords_2d = reducer.fit_transform(embeddings)
        else:
            raise ValueError(f"Unknown method: {method}")

        # Create plot
        fig, ax = plt.subplots(figsize=self.figsize)

        # Scatter plot
        scatter = ax.scatter(
            coords_2d[:, 0],
            coords_2d[:, 1],
            alpha=0.6,
            s=100,
            c=range(len(coords_2d)),
            cmap='viridis'
        )

        # Add labels if provided
        if labels is not None and show_labels:
            for i, label in enumerate(labels):
                ax.annotate(
                    label,
                    (coords_2d[i, 0], coords_2d[i, 1]),
                    fontsize=9,
                    alpha=0.7,
                    xytext=(5, 5),
                    textcoords='offset points'
                )

        ax.set_xlabel(f'{method.upper()} Dimension 1')
        ax.set_ylabel(f'{method.upper()} Dimension 2')

        if title is None:
            title = f'Embedding Visualization ({method.upper()})'
        ax.set_title(title, fontsize=14, fontweight='bold')

        plt.colorbar(scatter, ax=ax, label='Token Index')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved embedding visualization to {save_path}")

        plt.show()
        return coords_2d

    def visualize_token_clusters(
        self,
        embeddings,
        tokens,
        n_clusters=5,
        method='tsne',
        save_path=None
    ):
        """
        Visualize token embeddings with clustering.

        Args:
            embeddings: Array of shape [vocab_size, embedding_dim]
            tokens: List of token strings
            n_clusters: Number of clusters for coloring
            method: Dimensionality reduction method
            save_path: Path to save the figure
        """
        from sklearn.cluster import KMeans

        # Reduce dimensionality
        coords_2d = self.visualize_embeddings_2d(
            embeddings,
            labels=None,
            method=method,
            show_labels=False
        )
        plt.close()

        # Cluster
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        clusters = kmeans.fit_predict(embeddings)

        # Create plot
        fig, ax = plt.subplots(figsize=self.figsize)

        # Scatter with cluster colors
        scatter = ax.scatter(
            coords_2d[:, 0],
            coords_2d[:, 1],
            c=clusters,
            cmap='tab10',
            alpha=0.6,
            s=100
        )

        # Annotate selected tokens
        for i in range(0, len(tokens), max(1, len(tokens) // 50)):
            ax.annotate(
                tokens[i],
                (coords_2d[i, 0], coords_2d[i, 1]),
                fontsize=8,
                alpha=0.7
            )

        ax.set_xlabel(f'{method.upper()} Dimension 1')
        ax.set_ylabel(f'{method.upper()} Dimension 2')
        ax.set_title(f'Token Embeddings Clustered ({n_clusters} clusters)', fontsize=14, fontweight='bold')

        plt.colorbar(scatter, ax=ax, label='Cluster')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved cluster visualization to {save_path}")

        plt.show()

    def visualize_positional_encodings(
        self,
        pos_encodings,
        max_positions=100,
        save_path=None
    ):
        """
        Visualize positional encodings as a heatmap.

        Args:
            pos_encodings: Array of shape [max_len, d_model]
            max_positions: Maximum number of positions to show
            save_path: Path to save the figure
        """
        fig, ax = plt.subplots(figsize=(12, 6))

        # Take subset if needed
        encodings = pos_encodings[:max_positions]

        # Create heatmap
        im = ax.imshow(encodings.T, aspect='auto', cmap='RdBu_r', interpolation='nearest')

        ax.set_xlabel('Position', fontsize=12)
        ax.set_ylabel('Embedding Dimension', fontsize=12)
        ax.set_title('Positional Encodings', fontsize=14, fontweight='bold')

        plt.colorbar(im, ax=ax, label='Encoding Value')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved positional encoding visualization to {save_path}")

        plt.show()

    def compare_embeddings(
        self,
        embeddings_dict,
        labels=None,
        method='tsne',
        save_path=None
    ):
        """
        Compare multiple sets of embeddings (e.g., before/after training).

        Args:
            embeddings_dict: Dict mapping names to embedding arrays
            labels: Optional list of labels
            method: Dimensionality reduction method
            save_path: Path to save the figure
        """
        n_sets = len(embeddings_dict)
        fig, axes = plt.subplots(1, n_sets, figsize=(6 * n_sets, 5))

        if n_sets == 1:
            axes = [axes]

        for ax, (name, embeddings) in zip(axes, embeddings_dict.items()):
            # Reduce dimensionality
            if method == 'tsne':
                reducer = TSNE(n_components=2, perplexity=30, random_state=42)
                coords_2d = reducer.fit_transform(embeddings)
            elif method == 'umap':
                if not UMAP_AVAILABLE:
                    raise ImportError("UMAP not installed.")
                reducer = umap.UMAP(n_components=2, random_state=42)
                coords_2d = reducer.fit_transform(embeddings)
            elif method == 'pca':
                reducer = PCA(n_components=2, random_state=42)
                coords_2d = reducer.fit_transform(embeddings)

            # Plot
            scatter = ax.scatter(
                coords_2d[:, 0],
                coords_2d[:, 1],
                alpha=0.6,
                s=100,
                c=range(len(coords_2d)),
                cmap='viridis'
            )

            # Add labels if provided
            if labels is not None:
                for i, label in enumerate(labels[:20]):  # Show first 20 labels
                    ax.annotate(
                        label,
                        (coords_2d[i, 0], coords_2d[i, 1]),
                        fontsize=8,
                        alpha=0.7
                    )

            ax.set_title(name, fontsize=12, fontweight='bold')
            ax.set_xlabel(f'{method.upper()} Dim 1')
            ax.set_ylabel(f'{method.upper()} Dim 2')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved comparison to {save_path}")

        plt.show()

    def visualize_similarity_matrix(
        self,
        embeddings,
        tokens,
        n_tokens=50,
        metric='cosine',
        save_path=None
    ):
        """
        Visualize similarity between token embeddings.

        Args:
            embeddings: Array of shape [vocab_size, embedding_dim]
            tokens: List of token strings
            n_tokens: Number of tokens to show (for readability)
            metric: 'cosine' or 'euclidean'
            save_path: Path to save the figure
        """
        from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances

        # Take subset
        embeddings = embeddings[:n_tokens]
        tokens = tokens[:n_tokens]

        # Compute similarity
        if metric == 'cosine':
            similarity = cosine_similarity(embeddings)
        elif metric == 'euclidean':
            # Convert distance to similarity
            distances = euclidean_distances(embeddings)
            similarity = 1 / (1 + distances)
        else:
            raise ValueError(f"Unknown metric: {metric}")

        # Create plot
        fig, ax = plt.subplots(figsize=(12, 10))

        im = ax.imshow(similarity, cmap='YlOrRd', interpolation='nearest')

        # Set ticks
        ax.set_xticks(range(len(tokens)))
        ax.set_yticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=90, fontsize=8)
        ax.set_yticklabels(tokens, fontsize=8)

        ax.set_title(f'Token Similarity Matrix ({metric})', fontsize=14, fontweight='bold')

        plt.colorbar(im, ax=ax, label='Similarity')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved similarity matrix to {save_path}")

        plt.show()


# Demo usage
if __name__ == "__main__":
    print("Embedding Visualizer Demo")
    print("=" * 50)

    # Generate sample embeddings
    np.random.seed(42)
    n_tokens = 100
    embedding_dim = 128

    # Create sample embeddings with some structure
    embeddings = np.random.randn(n_tokens, embedding_dim)

    # Add structure: make some tokens more similar
    embeddings[:20] += np.array([1, 0] + [0] * (embedding_dim - 2))  # Group 1
    embeddings[20:40] += np.array([0, 1] + [0] * (embedding_dim - 2))  # Group 2
    embeddings[40:60] += np.array([-1, 0] + [0] * (embedding_dim - 2))  # Group 3

    # Sample tokens
    tokens = [f"token_{i}" for i in range(n_tokens)]

    # Create visualizer
    viz = EmbeddingVisualizer()

    print("\n1. Visualizing embeddings with t-SNE...")
    viz.visualize_embeddings_2d(
        embeddings,
        labels=tokens[:20],  # Show first 20 labels
        method='tsne',
        title='Sample Token Embeddings (t-SNE)'
    )

    print("\n2. Visualizing embeddings with PCA...")
    viz.visualize_embeddings_2d(
        embeddings,
        labels=tokens[:20],
        method='pca',
        title='Sample Token Embeddings (PCA)'
    )

    print("\n3. Visualizing token clusters...")
    viz.visualize_token_clusters(
        embeddings,
        tokens,
        n_clusters=3
    )

    print("\n4. Visualizing positional encodings...")
    # Generate sinusoidal positional encodings
    max_len = 100
    d_model = 64
    position = np.arange(max_len)[:, np.newaxis]
    div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))

    pos_encodings = np.zeros((max_len, d_model))
    pos_encodings[:, 0::2] = np.sin(position * div_term)
    pos_encodings[:, 1::2] = np.cos(position * div_term)

    viz.visualize_positional_encodings(pos_encodings)

    print("\n5. Visualizing similarity matrix...")
    viz.visualize_similarity_matrix(
        embeddings,
        tokens,
        n_tokens=30,
        metric='cosine'
    )

    print("\n6. Comparing embeddings before/after...")
    # Simulate "trained" embeddings
    embeddings_trained = embeddings + np.random.randn(*embeddings.shape) * 0.3

    viz.compare_embeddings(
        {
            'Before Training': embeddings[:50],
            'After Training': embeddings_trained[:50]
        },
        labels=tokens[:50],
        method='pca'
    )

    print("\n Demo complete! Check the plots above.")
