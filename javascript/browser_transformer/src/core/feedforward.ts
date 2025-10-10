/**
 * Feed-Forward Network (FFN)
 *
 * Two-layer MLP with GELU activation:
 * FFN(x) = GELU(x @ W1 + b1) @ W2 + b2
 *
 * The FFN is applied position-wise (same operation at each position)
 * and provides the transformer with non-linear transformations.
 */

import { Tensor } from './tensor';

export interface FFNConfig {
  dModel: number; // Input/output dimension
  dFF: number; // Hidden dimension (usually 4 * dModel)
  dropout?: number; // Dropout rate
}

export class FeedForward {
  private dModel: number;
  private dFF: number;
  private dropout: number;

  // Parameters
  private w1: Tensor; // First layer weights
  private b1: Tensor; // First layer bias
  private w2: Tensor; // Second layer weights
  private b2: Tensor; // Second layer bias

  constructor(config: FFNConfig) {
    this.dModel = config.dModel;
    this.dFF = config.dFF;
    this.dropout = config.dropout || 0.0;

    // Xavier/Glorot initialization
    const scale1 = Math.sqrt(2.0 / (this.dModel + this.dFF));
    const scale2 = Math.sqrt(2.0 / (this.dFF + this.dModel));

    this.w1 = Tensor.randn([this.dModel, this.dFF], true, scale1);
    this.b1 = Tensor.zeros([this.dFF], true);

    this.w2 = Tensor.randn([this.dFF, this.dModel], true, scale2);
    this.b2 = Tensor.zeros([this.dModel], true);
  }

  /**
   * Forward pass
   *
   * @param x Input tensor [seqLen, dModel]
   * @returns Output tensor [seqLen, dModel]
   */
  forward(x: Tensor): Tensor {
    // First layer: [seqLen, dModel] @ [dModel, dFF] = [seqLen, dFF]
    let hidden = x.matmul(this.w1).add(this.b1);

    // GELU activation
    hidden = hidden.gelu();

    // Dropout
    if (this.dropout > 0) {
      hidden = this.applyDropout(hidden, this.dropout);
    }

    // Second layer: [seqLen, dFF] @ [dFF, dModel] = [seqLen, dModel]
    const output = hidden.matmul(this.w2).add(this.b2);

    return output;
  }

  /**
   * Apply dropout
   */
  private applyDropout(x: Tensor, rate: number): Tensor {
    const result = x.clone();

    for (let i = 0; i < x.size; i++) {
      if (Math.random() < rate) {
        result.data[i] = 0;
      } else {
        result.data[i] /= (1 - rate);
      }
    }

    return result;
  }

  /**
   * Get trainable parameters
   */
  parameters(): Tensor[] {
    return [this.w1, this.b1, this.w2, this.b2];
  }
}
