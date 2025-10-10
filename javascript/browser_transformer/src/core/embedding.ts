/**
 * Embeddings for Transformers
 *
 * Two types of embeddings:
 * 1. Token embeddings: Map token IDs to dense vectors
 * 2. Positional embeddings: Add position information to sequence
 *
 * Final embedding = Token embedding + Positional embedding
 */

import { Tensor } from './tensor';

/**
 * Token Embedding Layer
 *
 * Maps discrete token IDs to continuous vectors
 */
export class TokenEmbedding {
  private vocabSize: number;
  private dModel: number;
  private weights: Tensor;

  constructor(vocabSize: number, dModel: number) {
    this.vocabSize = vocabSize;
    this.dModel = dModel;

    // Initialize embedding matrix
    // Shape: [vocabSize, dModel]
    const scale = Math.sqrt(1.0 / dModel);
    this.weights = Tensor.randn([vocabSize, dModel], true, scale);
  }

  /**
   * Look up embeddings for token IDs
   *
   * @param tokenIds Array of token IDs [seqLen]
   * @returns Embedding tensor [seqLen, dModel]
   */
  forward(tokenIds: number[]): Tensor {
    const seqLen = tokenIds.length;
    const result = new Float32Array(seqLen * this.dModel);

    // Look up each token's embedding
    for (let i = 0; i < seqLen; i++) {
      const tokenId = tokenIds[i];
      if (tokenId >= this.vocabSize) {
        throw new Error(`Token ID ${tokenId} exceeds vocab size ${this.vocabSize}`);
      }

      // Copy embedding vector
      for (let j = 0; j < this.dModel; j++) {
        result[i * this.dModel + j] = this.weights.data[tokenId * this.dModel + j];
      }
    }

    return new Tensor(result, [seqLen, this.dModel], true);
  }

  parameters(): Tensor[] {
    return [this.weights];
  }
}

/**
 * Positional Encoding
 *
 * Two approaches:
 * 1. Sinusoidal (fixed, from original paper)
 * 2. Learned (trainable parameters)
 */
export class PositionalEncoding {
  private maxSeqLen: number;
  private dModel: number;
  private encoding: Tensor;
  private learnable: boolean;

  constructor(maxSeqLen: number, dModel: number, learnable = false) {
    this.maxSeqLen = maxSeqLen;
    this.dModel = dModel;
    this.learnable = learnable;

    if (learnable) {
      // Learned positional embeddings
      const scale = Math.sqrt(1.0 / dModel);
      this.encoding = Tensor.randn([maxSeqLen, dModel], true, scale);
    } else {
      // Sinusoidal positional encodings (from original paper)
      this.encoding = this.createSinusoidalEncoding();
    }
  }

  /**
   * Create sinusoidal positional encodings
   *
   * PE(pos, 2i) = sin(pos / 10000^(2i/dModel))
   * PE(pos, 2i+1) = cos(pos / 10000^(2i/dModel))
   */
  private createSinusoidalEncoding(): Tensor {
    const encoding = new Float32Array(this.maxSeqLen * this.dModel);

    for (let pos = 0; pos < this.maxSeqLen; pos++) {
      for (let i = 0; i < this.dModel; i++) {
        const angle = pos / Math.pow(10000, (2 * Math.floor(i / 2)) / this.dModel);

        if (i % 2 === 0) {
          // Even indices: sine
          encoding[pos * this.dModel + i] = Math.sin(angle);
        } else {
          // Odd indices: cosine
          encoding[pos * this.dModel + i] = Math.cos(angle);
        }
      }
    }

    return new Tensor(encoding, [this.maxSeqLen, this.dModel], false);
  }

  /**
   * Get positional encodings for sequence
   *
   * @param seqLen Length of sequence
   * @returns Positional encoding tensor [seqLen, dModel]
   */
  forward(seqLen: number): Tensor {
    if (seqLen > this.maxSeqLen) {
      throw new Error(`Sequence length ${seqLen} exceeds maximum ${this.maxSeqLen}`);
    }

    // Extract first seqLen positions
    const result = new Float32Array(seqLen * this.dModel);
    for (let i = 0; i < seqLen * this.dModel; i++) {
      result[i] = this.encoding.data[i];
    }

    return new Tensor(result, [seqLen, this.dModel], this.learnable);
  }

  parameters(): Tensor[] {
    return this.learnable ? [this.encoding] : [];
  }
}

/**
 * Combined Embedding Layer
 *
 * Token embeddings + Positional encodings
 */
export class TransformerEmbedding {
  private tokenEmb: TokenEmbedding;
  private posEmb: PositionalEncoding;
  private dropout: number;

  constructor(vocabSize: number, dModel: number, maxSeqLen: number, dropout = 0.1) {
    this.tokenEmb = new TokenEmbedding(vocabSize, dModel);
    this.posEmb = new PositionalEncoding(maxSeqLen, dModel, true); // Learned
    this.dropout = dropout;
  }

  /**
   * Forward pass
   *
   * @param tokenIds Token IDs [seqLen]
   * @returns Embedded sequence [seqLen, dModel]
   */
  forward(tokenIds: number[]): Tensor {
    const seqLen = tokenIds.length;

    // Get token embeddings
    const tokEmb = this.tokenEmb.forward(tokenIds);

    // Get positional encodings
    const posEmb = this.posEmb.forward(seqLen);

    // Add them together
    let combined = tokEmb.add(posEmb);

    // Apply dropout
    if (this.dropout > 0) {
      combined = this.applyDropout(combined, this.dropout);
    }

    return combined;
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

  parameters(): Tensor[] {
    return [...this.tokenEmb.parameters(), ...this.posEmb.parameters()];
  }
}
