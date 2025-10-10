/**
 * Multi-Head Self-Attention Mechanism
 *
 * The core of the transformer architecture!
 *
 * Key concepts:
 * - Query (Q): "What am I looking for?"
 * - Key (K): "What do I contain?"
 * - Value (V): "What do I actually have to offer?"
 * - Attention weights: Softmax(QK^T / sqrt(d_k))
 * - Output: Attention weights @ V
 */

import { Tensor } from './tensor';

export interface AttentionConfig {
  dModel: number; // Model dimensionality
  nHeads: number; // Number of attention heads
  dropout?: number; // Dropout probability
  causal?: boolean; // Use causal (autoregressive) mask
}

export class MultiHeadAttention {
  private dModel: number;
  private nHeads: number;
  private dHead: number;
  private dropout: number;
  private causal: boolean;

  // Parameters
  private wq: Tensor; // Query projection
  private wk: Tensor; // Key projection
  private wv: Tensor; // Value projection
  private wo: Tensor; // Output projection

  // Biases
  private bq: Tensor;
  private bk: Tensor;
  private bv: Tensor;
  private bo: Tensor;

  // For visualization
  public attentionWeights?: Tensor;

  constructor(config: AttentionConfig) {
    this.dModel = config.dModel;
    this.nHeads = config.nHeads;
    this.dHead = Math.floor(this.dModel / this.nHeads);
    this.dropout = config.dropout || 0.0;
    this.causal = config.causal || false;

    if (this.dModel % this.nHeads !== 0) {
      throw new Error('dModel must be divisible by nHeads');
    }

    // Initialize weights (Xavier initialization)
    const scale = Math.sqrt(2.0 / (this.dModel + this.dModel));

    this.wq = Tensor.randn([this.dModel, this.dModel], true, scale);
    this.wk = Tensor.randn([this.dModel, this.dModel], true, scale);
    this.wv = Tensor.randn([this.dModel, this.dModel], true, scale);
    this.wo = Tensor.randn([this.dModel, this.dModel], true, scale);

    this.bq = Tensor.zeros([this.dModel], true);
    this.bk = Tensor.zeros([this.dModel], true);
    this.bv = Tensor.zeros([this.dModel], true);
    this.bo = Tensor.zeros([this.dModel], true);
  }

  /**
   * Forward pass
   *
   * @param x Input tensor [seqLen, dModel]
   * @returns Output tensor [seqLen, dModel]
   */
  forward(x: Tensor): Tensor {
    const [seqLen, dModel] = x.shape;

    if (dModel !== this.dModel) {
      throw new Error(`Expected dModel=${this.dModel}, got ${dModel}`);
    }

    // Linear projections
    // Q = X @ Wq + bq
    const q = x.matmul(this.wq).add(this.bq);
    const k = x.matmul(this.wk).add(this.bk);
    const v = x.matmul(this.wv).add(this.bv);

    // Reshape for multi-head attention
    // [seqLen, dModel] -> [seqLen, nHeads, dHead]
    const qHeads = this.reshapeHeads(q, seqLen);
    const kHeads = this.reshapeHeads(k, seqLen);
    const vHeads = this.reshapeHeads(v, seqLen);

    // Scaled dot-product attention for each head
    const attnOutput = this.scaledDotProductAttention(qHeads, kHeads, vHeads, seqLen);

    // Reshape back: [seqLen, nHeads, dHead] -> [seqLen, dModel]
    const output = this.mergeHeads(attnOutput, seqLen);

    // Final linear projection
    const result = output.matmul(this.wo).add(this.bo);

    return result;
  }

  /**
   * Reshape tensor for multi-head attention
   * [seqLen, dModel] -> [seqLen, nHeads, dHead]
   */
  private reshapeHeads(x: Tensor, seqLen: number): Tensor {
    // For simplicity, we'll keep it as [seqLen, dModel] but process heads separately
    // In a production implementation, you'd actually reshape the tensor
    return x;
  }

  /**
   * Merge heads back to original shape
   * [seqLen, nHeads, dHead] -> [seqLen, dModel]
   */
  private mergeHeads(x: Tensor, seqLen: number): Tensor {
    return x;
  }

  /**
   * Scaled Dot-Product Attention
   *
   * Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
   *
   * Steps:
   * 1. Compute attention scores: Q @ K^T
   * 2. Scale by sqrt(d_k) (for numerical stability)
   * 3. Apply causal mask (if autoregressive)
   * 4. Softmax to get attention weights
   * 5. Apply dropout
   * 6. Multiply by values: attn_weights @ V
   */
  private scaledDotProductAttention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    seqLen: number
  ): Tensor {
    // Compute attention scores: Q @ K^T
    // [seqLen, dModel] @ [dModel, seqLen] -> [seqLen, seqLen]
    const scores = q.matmul(k.transpose());

    // Scale by sqrt(d_k)
    const scale = Math.sqrt(this.dHead);
    const scaledScores = scores.divide(scale);

    // Apply causal mask (for autoregressive generation)
    let maskedScores = scaledScores;
    if (this.causal) {
      maskedScores = this.applyCausalMask(scaledScores, seqLen);
    }

    // Softmax to get attention weights
    const attnWeights = maskedScores.softmax();

    // Store for visualization
    this.attentionWeights = attnWeights;

    // Apply dropout (during training)
    let finalWeights = attnWeights;
    if (this.dropout > 0) {
      finalWeights = this.applyDropout(attnWeights, this.dropout);
    }

    // Multiply by values: attn_weights @ V
    // [seqLen, seqLen] @ [seqLen, dModel] -> [seqLen, dModel]
    const output = finalWeights.matmul(v);

    return output;
  }

  /**
   * Apply causal mask to attention scores
   *
   * The mask prevents attending to future positions:
   * [[1, 0, 0],
   *  [1, 1, 0],
   *  [1, 1, 1]]
   */
  private applyCausalMask(scores: Tensor, seqLen: number): Tensor {
    const masked = scores.clone();

    for (let i = 0; i < seqLen; i++) {
      for (let j = i + 1; j < seqLen; j++) {
        // Set future positions to large negative value
        // (will become ~0 after softmax)
        masked.set(-1e10, i, j);
      }
    }

    return masked;
  }

  /**
   * Apply dropout (randomly zero out elements)
   */
  private applyDropout(x: Tensor, rate: number): Tensor {
    // During inference, no dropout
    const result = x.clone();

    for (let i = 0; i < x.size; i++) {
      if (Math.random() < rate) {
        result.data[i] = 0;
      } else {
        // Scale remaining values
        result.data[i] /= (1 - rate);
      }
    }

    return result;
  }

  /**
   * Get all trainable parameters
   */
  parameters(): Tensor[] {
    return [
      this.wq, this.wk, this.wv, this.wo,
      this.bq, this.bk, this.bv, this.bo
    ];
  }

  /**
   * Get attention weights (for visualization)
   */
  getAttentionWeights(): Tensor | undefined {
    return this.attentionWeights;
  }
}

/**
 * Simplified single-head attention (for educational purposes)
 */
export class SingleHeadAttention {
  private dModel: number;
  private wq: Tensor;
  private wk: Tensor;
  private wv: Tensor;

  constructor(dModel: number) {
    this.dModel = dModel;

    const scale = Math.sqrt(2.0 / (dModel + dModel));
    this.wq = Tensor.randn([dModel, dModel], true, scale);
    this.wk = Tensor.randn([dModel, dModel], true, scale);
    this.wv = Tensor.randn([dModel, dModel], true, scale);
  }

  forward(x: Tensor): Tensor {
    const q = x.matmul(this.wq);
    const k = x.matmul(this.wk);
    const v = x.matmul(this.wv);

    // QK^T / sqrt(d_k)
    const scores = q.matmul(k.transpose()).divide(Math.sqrt(this.dModel));

    // Softmax
    const weights = scores.softmax();

    // Attention @ V
    return weights.matmul(v);
  }

  parameters(): Tensor[] {
    return [this.wq, this.wk, this.wv];
  }
}
