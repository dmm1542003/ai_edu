/**
 * Transformer Layer
 *
 * A single transformer block consisting of:
 * 1. Multi-head self-attention
 * 2. Layer normalization
 * 3. Feed-forward network
 * 4. Residual connections
 *
 * Structure:
 * x = LayerNorm(x + Attention(x))
 * x = LayerNorm(x + FFN(x))
 */

import { Tensor } from './tensor';
import { MultiHeadAttention, AttentionConfig } from './attention';
import { FeedForward, FFNConfig } from './feedforward';

/**
 * Layer Normalization
 *
 * Normalizes across features for each sample:
 * y = (x - mean) / sqrt(var + eps) * gamma + beta
 */
export class LayerNorm {
  private dModel: number;
  private eps: number;
  private gamma: Tensor; // Scale parameter
  private beta: Tensor; // Shift parameter

  constructor(dModel: number, eps = 1e-5) {
    this.dModel = dModel;
    this.eps = eps;

    // Initialize to identity transformation
    this.gamma = Tensor.ones([dModel], true);
    this.beta = Tensor.zeros([dModel], true);
  }

  /**
   * Forward pass
   *
   * @param x Input tensor [seqLen, dModel]
   * @returns Normalized tensor [seqLen, dModel]
   */
  forward(x: Tensor): Tensor {
    const [seqLen, dModel] = x.shape;
    const result = new Float32Array(x.size);

    // Normalize each position independently
    for (let i = 0; i < seqLen; i++) {
      const offset = i * dModel;

      // Compute mean
      let mean = 0;
      for (let j = 0; j < dModel; j++) {
        mean += x.data[offset + j];
      }
      mean /= dModel;

      // Compute variance
      let variance = 0;
      for (let j = 0; j < dModel; j++) {
        const diff = x.data[offset + j] - mean;
        variance += diff * diff;
      }
      variance /= dModel;

      // Normalize and apply affine transformation
      const std = Math.sqrt(variance + this.eps);
      for (let j = 0; j < dModel; j++) {
        const normalized = (x.data[offset + j] - mean) / std;
        result[offset + j] = normalized * this.gamma.data[j] + this.beta.data[j];
      }
    }

    return new Tensor(result, x.shape, x.requiresGrad);
  }

  parameters(): Tensor[] {
    return [this.gamma, this.beta];
  }
}

export interface TransformerLayerConfig {
  dModel: number;
  nHeads: number;
  dFF: number;
  dropout?: number;
  causal?: boolean;
}

/**
 * Single Transformer Layer
 */
export class TransformerLayer {
  private attention: MultiHeadAttention;
  private ffn: FeedForward;
  private norm1: LayerNorm;
  private norm2: LayerNorm;
  private dropout: number;

  constructor(config: TransformerLayerConfig) {
    this.dropout = config.dropout || 0.0;

    // Multi-head attention
    this.attention = new MultiHeadAttention({
      dModel: config.dModel,
      nHeads: config.nHeads,
      dropout: this.dropout,
      causal: config.causal
    });

    // Feed-forward network
    this.ffn = new FeedForward({
      dModel: config.dModel,
      dFF: config.dFF,
      dropout: this.dropout
    });

    // Layer normalizations
    this.norm1 = new LayerNorm(config.dModel);
    this.norm2 = new LayerNorm(config.dModel);
  }

  /**
   * Forward pass
   *
   * @param x Input tensor [seqLen, dModel]
   * @returns Output tensor [seqLen, dModel]
   */
  forward(x: Tensor): Tensor {
    // Self-attention with residual connection
    // x = LayerNorm(x + Attention(x))
    const attnOut = this.attention.forward(x);
    let x1 = x.add(attnOut);
    x1 = this.norm1.forward(x1);

    // Feed-forward with residual connection
    // x = LayerNorm(x + FFN(x))
    const ffnOut = this.ffn.forward(x1);
    let x2 = x1.add(ffnOut);
    x2 = this.norm2.forward(x2);

    return x2;
  }

  /**
   * Get trainable parameters
   */
  parameters(): Tensor[] {
    return [
      ...this.attention.parameters(),
      ...this.ffn.parameters(),
      ...this.norm1.parameters(),
      ...this.norm2.parameters()
    ];
  }

  /**
   * Get attention weights for visualization
   */
  getAttentionWeights(): Tensor | undefined {
    return this.attention.getAttentionWeights();
  }
}
