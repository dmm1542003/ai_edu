/**
 * Sampling Strategies for Text Generation
 *
 * Different methods for selecting the next token:
 * - Greedy: Always pick highest probability
 * - Temperature: Scale logits before sampling
 * - Top-k: Sample from k highest probability tokens
 * - Top-p (Nucleus): Sample from smallest set with cumulative prob >= p
 */

import { Tensor } from '../core/tensor';

export interface SamplerConfig {
  temperature?: number;
  topK?: number;
  topP?: number;
}

/**
 * Base sampler class
 */
export abstract class Sampler {
  abstract sample(logits: Tensor): number;
}

/**
 * Greedy Sampler - Always pick highest probability token
 */
export class GreedySampler extends Sampler {
  sample(logits: Tensor): number {
    let maxIdx = 0;
    let maxVal = logits.data[0];

    for (let i = 1; i < logits.size; i++) {
      if (logits.data[i] > maxVal) {
        maxVal = logits.data[i];
        maxIdx = i;
      }
    }

    return maxIdx;
  }
}

/**
 * Temperature Sampler - Scale logits before sampling
 *
 * temperature < 1: More confident (peaky distribution)
 * temperature > 1: More random (flat distribution)
 */
export class TemperatureSampler extends Sampler {
  private temperature: number;

  constructor(temperature: number = 1.0) {
    super();
    this.temperature = temperature;
  }

  sample(logits: Tensor): number {
    // Scale by temperature
    const scaled = logits.divide(this.temperature);

    // Softmax
    const probs = scaled.softmax();

    // Sample
    return this.sampleFromProbs(probs);
  }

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
}

/**
 * Top-K Sampler - Sample from k highest probability tokens
 */
export class TopKSampler extends Sampler {
  private k: number;
  private temperature: number;

  constructor(k: number = 50, temperature: number = 1.0) {
    super();
    this.k = k;
    this.temperature = temperature;
  }

  sample(logits: Tensor): number {
    // Scale by temperature
    const scaled = this.temperature !== 1.0 ? logits.divide(this.temperature) : logits;

    // Get top-k indices
    const indices = Array.from({ length: scaled.size }, (_, i) => i);
    indices.sort((a, b) => scaled.data[b] - scaled.data[a]);
    const topK = indices.slice(0, this.k);

    // Zero out non-top-k logits
    const filtered = new Float32Array(scaled.size).fill(-Infinity);
    for (const idx of topK) {
      filtered[idx] = scaled.data[idx];
    }

    // Softmax
    const probs = new Tensor(filtered, [scaled.size], false).softmax();

    // Sample
    return this.sampleFromProbs(probs);
  }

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
}

/**
 * Top-P (Nucleus) Sampler
 *
 * Sample from smallest set of tokens with cumulative probability >= p
 */
export class TopPSampler extends Sampler {
  private p: number;
  private temperature: number;

  constructor(p: number = 0.9, temperature: number = 1.0) {
    super();
    this.p = p;
    this.temperature = temperature;
  }

  sample(logits: Tensor): number {
    // Scale by temperature
    const scaled = this.temperature !== 1.0 ? logits.divide(this.temperature) : logits;

    // Softmax to get probabilities
    const probs = scaled.softmax();

    // Sort indices by probability (descending)
    const indices = Array.from({ length: probs.size }, (_, i) => i);
    indices.sort((a, b) => probs.data[b] - probs.data[a]);

    // Find nucleus (smallest set with cumulative prob >= p)
    let cumProb = 0;
    const nucleus: number[] = [];

    for (const idx of indices) {
      nucleus.push(idx);
      cumProb += probs.data[idx];
      if (cumProb >= this.p) {
        break;
      }
    }

    // Renormalize probabilities within nucleus
    let nucleusSum = 0;
    for (const idx of nucleus) {
      nucleusSum += probs.data[idx];
    }

    // Sample from nucleus
    const random = Math.random() * nucleusSum;
    let cumSum = 0;

    for (const idx of nucleus) {
      cumSum += probs.data[idx];
      if (random < cumSum) {
        return idx;
      }
    }

    return nucleus[nucleus.length - 1];
  }
}

/**
 * Combined Top-K + Top-P Sampler
 */
export class TopKTopPSampler extends Sampler {
  private k: number;
  private p: number;
  private temperature: number;

  constructor(k: number = 50, p: number = 0.9, temperature: number = 1.0) {
    super();
    this.k = k;
    this.p = p;
    this.temperature = temperature;
  }

  sample(logits: Tensor): number {
    // First apply top-k
    const topKSampler = new TopKSampler(this.k, this.temperature);
    const topKLogits = this.getTopKLogits(logits);

    // Then apply top-p
    const topPSampler = new TopPSampler(this.p, 1.0);
    return topPSampler.sample(topKLogits);
  }

  private getTopKLogits(logits: Tensor): Tensor {
    const indices = Array.from({ length: logits.size }, (_, i) => i);
    indices.sort((a, b) => logits.data[b] - logits.data[a]);
    const topK = indices.slice(0, this.k);

    const filtered = new Float32Array(logits.size).fill(-Infinity);
    for (const idx of topK) {
      filtered[idx] = logits.data[idx];
    }

    return new Tensor(filtered, [logits.size], false);
  }
}
