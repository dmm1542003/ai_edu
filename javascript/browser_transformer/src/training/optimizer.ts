/**
 * Optimizers for Training
 *
 * Implements:
 * - SGD (Stochastic Gradient Descent)
 * - Adam (Adaptive Moment Estimation)
 */

import { Tensor } from '../core/tensor';

export interface OptimizerConfig {
  lr: number; // Learning rate
  weightDecay?: number; // L2 regularization
}

export abstract class Optimizer {
  protected lr: number;
  protected weightDecay: number;

  constructor(config: OptimizerConfig) {
    this.lr = config.lr;
    this.weightDecay = config.weightDecay || 0.0;
  }

  abstract step(parameters: Tensor[]): void;

  abstract zeroGrad(parameters: Tensor[]): void;
}

/**
 * SGD Optimizer
 */
export class SGD extends Optimizer {
  private momentum: number;
  private velocities: Map<Tensor, Float32Array>;

  constructor(config: OptimizerConfig & { momentum?: number }) {
    super(config);
    this.momentum = config.momentum || 0.0;
    this.velocities = new Map();
  }

  step(parameters: Tensor[]): void {
    for (const param of parameters) {
      if (!param.grad) continue;

      // Get or initialize velocity
      if (!this.velocities.has(param)) {
        this.velocities.set(param, new Float32Array(param.size));
      }
      const velocity = this.velocities.get(param)!;

      // Update parameters
      for (let i = 0; i < param.size; i++) {
        let grad = param.grad.data[i];

        // Add weight decay (L2 regularization)
        if (this.weightDecay > 0) {
          grad += this.weightDecay * param.data[i];
        }

        // Update velocity
        velocity[i] = this.momentum * velocity[i] - this.lr * grad;

        // Update parameter
        param.data[i] += velocity[i];
      }
    }
  }

  zeroGrad(parameters: Tensor[]): void {
    for (const param of parameters) {
      if (param.grad) {
        param.grad.data.fill(0);
      }
    }
  }
}

/**
 * Adam Optimizer
 *
 * Adaptive learning rate optimization with momentum
 */
export class Adam extends Optimizer {
  private beta1: number;
  private beta2: number;
  private eps: number;
  private t: number;

  // First and second moment estimates
  private m: Map<Tensor, Float32Array>;
  private v: Map<Tensor, Float32Array>;

  constructor(config: OptimizerConfig & { beta1?: number; beta2?: number; eps?: number }) {
    super(config);
    this.beta1 = config.beta1 || 0.9;
    this.beta2 = config.beta2 || 0.999;
    this.eps = config.eps || 1e-8;
    this.t = 0;

    this.m = new Map();
    this.v = new Map();
  }

  step(parameters: Tensor[]): void {
    this.t += 1;

    for (const param of parameters) {
      if (!param.grad) continue;

      // Initialize moments if needed
      if (!this.m.has(param)) {
        this.m.set(param, new Float32Array(param.size));
        this.v.set(param, new Float32Array(param.size));
      }

      const m = this.m.get(param)!;
      const v = this.v.get(param)!;

      // Update parameters
      for (let i = 0; i < param.size; i++) {
        let grad = param.grad.data[i];

        // Add weight decay
        if (this.weightDecay > 0) {
          grad += this.weightDecay * param.data[i];
        }

        // Update biased first moment estimate
        m[i] = this.beta1 * m[i] + (1 - this.beta1) * grad;

        // Update biased second raw moment estimate
        v[i] = this.beta2 * v[i] + (1 - this.beta2) * grad * grad;

        // Compute bias-corrected first moment estimate
        const mHat = m[i] / (1 - Math.pow(this.beta1, this.t));

        // Compute bias-corrected second raw moment estimate
        const vHat = v[i] / (1 - Math.pow(this.beta2, this.t));

        // Update parameters
        param.data[i] -= this.lr * mHat / (Math.sqrt(vHat) + this.eps);
      }
    }
  }

  zeroGrad(parameters: Tensor[]): void {
    for (const param of parameters) {
      if (param.grad) {
        param.grad.data.fill(0);
      }
    }
  }
}
