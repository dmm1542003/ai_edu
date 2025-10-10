/**
 * Complete Transformer Model
 *
 * GPT-style decoder-only transformer for language modeling.
 *
 * Architecture:
 * 1. Token + Positional Embeddings
 * 2. Stack of Transformer Layers
 * 3. Final Layer Norm
 * 4. Output projection (to vocabulary)
 *
 * For next-token prediction (language modeling)
 */

import { Tensor } from './tensor';
import { TransformerEmbedding } from './embedding';
import { TransformerLayer, TransformerLayerConfig } from './layer';

export interface TransformerConfig {
  vocabSize: number; // Vocabulary size
  maxSeqLen: number; // Maximum sequence length
  dModel: number; // Model dimension
  nHeads: number; // Number of attention heads
  nLayers: number; // Number of transformer layers
  dFF: number; // Feed-forward dimension
  dropout?: number; // Dropout rate
}

export class Transformer {
  private config: TransformerConfig;

  // Components
  private embedding: TransformerEmbedding;
  private layers: TransformerLayer[];
  private lmHead: Tensor; // Language model head (output projection)

  constructor(config: TransformerConfig) {
    this.config = config;

    // Embedding layer
    this.embedding = new TransformerEmbedding(
      config.vocabSize,
      config.dModel,
      config.maxSeqLen,
      config.dropout || 0.1
    );

    // Stack of transformer layers
    this.layers = [];
    for (let i = 0; i < config.nLayers; i++) {
      const layerConfig: TransformerLayerConfig = {
        dModel: config.dModel,
        nHeads: config.nHeads,
        dFF: config.dFF,
        dropout: config.dropout,
        causal: true // Autoregressive (can't see future tokens)
      };
      this.layers.push(new TransformerLayer(layerConfig));
    }

    // Output projection (share weights with embedding or separate)
    const scale = Math.sqrt(1.0 / config.dModel);
    this.lmHead = Tensor.randn([config.dModel, config.vocabSize], true, scale);
  }

  /**
   * Forward pass
   *
   * @param tokenIds Input token IDs [seqLen]
   * @returns Logits for next token [seqLen, vocabSize]
   */
  forward(tokenIds: number[]): Tensor {
    // 1. Embeddings (token + positional)
    let x = this.embedding.forward(tokenIds);

    // 2. Pass through transformer layers
    for (const layer of this.layers) {
      x = layer.forward(x);
    }

    // 3. Project to vocabulary
    // [seqLen, dModel] @ [dModel, vocabSize] = [seqLen, vocabSize]
    const logits = x.matmul(this.lmHead);

    return logits;
  }

  /**
   * Generate text autoregressively
   *
   * @param prompt Initial tokens
   * @param maxLength Maximum length to generate
   * @param temperature Sampling temperature
   * @returns Generated token IDs
   */
  generate(
    prompt: number[],
    maxLength: number,
    temperature = 1.0
  ): number[] {
    const generated = [...prompt];

    for (let i = prompt.length; i < maxLength; i++) {
      // Get logits for current sequence
      const logits = this.forward(generated);

      // Get logits for last position
      const lastLogits = this.getLastPosition(logits);

      // Apply temperature
      const scaledLogits = lastLogits.divide(temperature);

      // Softmax to get probabilities
      const probs = scaledLogits.softmax();

      // Sample next token
      const nextToken = this.sampleFromProbs(probs);

      generated.push(nextToken);

      // Stop if we hit max length or end token
      if (generated.length >= this.config.maxSeqLen) {
        break;
      }
    }

    return generated;
  }

  /**
   * Extract logits for last position
   */
  private getLastPosition(logits: Tensor): Tensor {
    const [seqLen, vocabSize] = logits.shape;
    const lastPos = seqLen - 1;

    const result = new Float32Array(vocabSize);
    for (let i = 0; i < vocabSize; i++) {
      result[i] = logits.data[lastPos * vocabSize + i];
    }

    return new Tensor(result, [vocabSize], false);
  }

  /**
   * Sample token from probability distribution
   */
  private sampleFromProbs(probs: Tensor): number {
    const random = Math.random();
    let cumSum = 0;

    for (let i = 0; i < probs.size; i++) {
      cumSum += probs.data[i];
      if (random < cumSum) {
        return i;
      }
    }

    return probs.size - 1;
  }

  /**
   * Compute loss for language modeling
   *
   * Cross-entropy loss between predicted and target tokens
   */
  computeLoss(tokenIds: number[], targets: number[]): number {
    // Forward pass
    const logits = this.forward(tokenIds);

    // Compute cross-entropy loss
    let totalLoss = 0;
    const [seqLen, vocabSize] = logits.shape;

    for (let i = 0; i < seqLen && i < targets.length; i++) {
      const target = targets[i];

      // Get logits for this position
      const offset = i * vocabSize;
      const posLogits = new Float32Array(vocabSize);
      for (let j = 0; j < vocabSize; j++) {
        posLogits[j] = logits.data[offset + j];
      }

      // Softmax
      const maxLogit = Math.max(...Array.from(posLogits));
      let sumExp = 0;
      for (let j = 0; j < vocabSize; j++) {
        sumExp += Math.exp(posLogits[j] - maxLogit);
      }

      // Cross-entropy: -log(p(target))
      const logProb = posLogits[target] - maxLogit - Math.log(sumExp);
      totalLoss -= logProb;
    }

    return totalLoss / Math.min(seqLen, targets.length);
  }

  /**
   * Get all trainable parameters
   */
  parameters(): Tensor[] {
    let params: Tensor[] = [];

    // Embedding parameters
    params.push(...this.embedding.parameters());

    // Layer parameters
    for (const layer of this.layers) {
      params.push(...layer.parameters());
    }

    // Output projection
    params.push(this.lmHead);

    return params;
  }

  /**
   * Get attention weights from all layers
   */
  getAttentionWeights(): (Tensor | undefined)[] {
    return this.layers.map(layer => layer.getAttentionWeights());
  }

  /**
   * Count total parameters
   */
  countParameters(): number {
    return this.parameters().reduce((sum, param) => sum + param.size, 0);
  }

  /**
   * Save model to JSON
   */
  toJSON(): any {
    return {
      config: this.config,
      parameters: this.parameters().map(p => ({
        shape: p.shape,
        data: Array.from(p.data)
      }))
    };
  }

  /**
   * Load model from JSON
   */
  static fromJSON(json: any): Transformer {
    const model = new Transformer(json.config);

    // Load parameters
    const params = model.parameters();
    for (let i = 0; i < params.length && i < json.parameters.length; i++) {
      const savedParam = json.parameters[i];
      params[i].data.set(savedParam.data);
    }

    return model;
  }
}
