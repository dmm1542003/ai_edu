/**
 * Tensor - Basic tensor operations for neural networks
 *
 * Educational implementation supporting:
 * - Matrix operations (matmul, transpose, reshape)
 * - Element-wise operations (add, multiply, etc.)
 * - Broadcasting
 * - Automatic differentiation (gradients)
 */

export class Tensor {
  data: Float32Array;
  shape: number[];
  grad?: Tensor;
  requiresGrad: boolean;

  // For autograd
  private _backward?: () => void;
  private _prev: Set<Tensor>;

  constructor(data: number[] | Float32Array | number[][], shape?: number[], requiresGrad = false) {
    if (Array.isArray(data)) {
      // Handle nested arrays
      const flat = this.flatten(data);
      this.data = new Float32Array(flat);
      this.shape = shape || this.inferShape(data);
    } else {
      this.data = data;
      this.shape = shape || [data.length];
    }

    this.requiresGrad = requiresGrad;
    this._prev = new Set();

    if (requiresGrad) {
      this.grad = new Tensor(new Float32Array(this.data.length), this.shape, false);
    }
  }

  /**
   * Flatten nested array to 1D
   */
  private flatten(arr: any[]): number[] {
    const result: number[] = [];
    const recurse = (a: any[]) => {
      for (const item of a) {
        if (Array.isArray(item)) {
          recurse(item);
        } else {
          result.push(item);
        }
      }
    };
    recurse(arr);
    return result;
  }

  /**
   * Infer shape from nested array
   */
  private inferShape(arr: any[]): number[] {
    const shape: number[] = [];
    let current = arr;
    while (Array.isArray(current)) {
      shape.push(current.length);
      current = current[0];
    }
    return shape;
  }

  /**
   * Get total number of elements
   */
  get size(): number {
    return this.shape.reduce((a, b) => a * b, 1);
  }

  /**
   * Matrix multiplication
   */
  matmul(other: Tensor): Tensor {
    if (this.shape.length !== 2 || other.shape.length !== 2) {
      throw new Error('matmul requires 2D tensors');
    }

    const [m, k] = this.shape;
    const [k2, n] = other.shape;

    if (k !== k2) {
      throw new Error(`Shape mismatch: [${m}, ${k}] x [${k2}, ${n}]`);
    }

    const result = new Float32Array(m * n);

    // Standard matrix multiplication
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < n; j++) {
        let sum = 0;
        for (let p = 0; p < k; p++) {
          sum += this.data[i * k + p] * other.data[p * n + j];
        }
        result[i * n + j] = sum;
      }
    }

    const out = new Tensor(result, [m, n], this.requiresGrad || other.requiresGrad);

    // Backward pass
    if (out.requiresGrad) {
      out._prev.add(this);
      out._prev.add(other);
      out._backward = () => {
        if (this.requiresGrad && out.grad) {
          // dL/dA = dL/dOut @ B^T
          const grad = out.grad.matmul(other.transpose());
          this.accumGrad(grad);
        }
        if (other.requiresGrad && out.grad) {
          // dL/dB = A^T @ dL/dOut
          const grad = this.transpose().matmul(out.grad);
          other.accumGrad(grad);
        }
      };
    }

    return out;
  }

  /**
   * Transpose 2D matrix
   */
  transpose(): Tensor {
    if (this.shape.length !== 2) {
      throw new Error('transpose requires 2D tensor');
    }

    const [m, n] = this.shape;
    const result = new Float32Array(m * n);

    for (let i = 0; i < m; i++) {
      for (let j = 0; j < n; j++) {
        result[j * m + i] = this.data[i * n + j];
      }
    }

    return new Tensor(result, [n, m], this.requiresGrad);
  }

  /**
   * Element-wise addition
   */
  add(other: Tensor | number): Tensor {
    if (typeof other === 'number') {
      const result = this.data.map(x => x + other);
      return new Tensor(result, this.shape, this.requiresGrad);
    }

    // Broadcast if needed
    const [a, b] = this.broadcast(this, other);
    const result = new Float32Array(a.size);

    for (let i = 0; i < a.size; i++) {
      result[i] = a.data[i] + b.data[i];
    }

    const out = new Tensor(result, a.shape, a.requiresGrad || b.requiresGrad);

    if (out.requiresGrad) {
      out._prev.add(this);
      out._prev.add(other);
      out._backward = () => {
        if (this.requiresGrad && out.grad) {
          this.accumGrad(this.sumToShape(out.grad, this.shape));
        }
        if (other.requiresGrad && out.grad) {
          other.accumGrad(this.sumToShape(out.grad, other.shape));
        }
      };
    }

    return out;
  }

  /**
   * Element-wise multiplication
   */
  multiply(other: Tensor | number): Tensor {
    if (typeof other === 'number') {
      const result = this.data.map(x => x * other);
      const out = new Tensor(result, this.shape, this.requiresGrad);

      if (out.requiresGrad) {
        out._prev.add(this);
        out._backward = () => {
          if (this.requiresGrad && out.grad) {
            const grad = out.grad.multiply(other);
            this.accumGrad(grad);
          }
        };
      }

      return out;
    }

    const [a, b] = this.broadcast(this, other);
    const result = new Float32Array(a.size);

    for (let i = 0; i < a.size; i++) {
      result[i] = a.data[i] * b.data[i];
    }

    const out = new Tensor(result, a.shape, a.requiresGrad || b.requiresGrad);

    if (out.requiresGrad) {
      out._prev.add(this);
      out._prev.add(other);
      out._backward = () => {
        if (this.requiresGrad && out.grad) {
          const grad = out.grad.multiply(b);
          this.accumGrad(this.sumToShape(grad, this.shape));
        }
        if (other.requiresGrad && out.grad) {
          const grad = out.grad.multiply(a);
          other.accumGrad(this.sumToShape(grad, other.shape));
        }
      };
    }

    return out;
  }

  /**
   * Element-wise division
   */
  divide(other: Tensor | number): Tensor {
    if (typeof other === 'number') {
      return this.multiply(1 / other);
    }

    const [a, b] = this.broadcast(this, other);
    const result = new Float32Array(a.size);

    for (let i = 0; i < a.size; i++) {
      result[i] = a.data[i] / b.data[i];
    }

    return new Tensor(result, a.shape, a.requiresGrad || b.requiresGrad);
  }

  /**
   * Sum along axis
   */
  sum(axis?: number): Tensor {
    if (axis === undefined) {
      // Sum all elements
      const sum = this.data.reduce((a, b) => a + b, 0);
      const out = new Tensor([sum], [1], this.requiresGrad);

      if (out.requiresGrad) {
        out._prev.add(this);
        out._backward = () => {
          if (this.requiresGrad && out.grad) {
            // Gradient is broadcast to original shape
            const grad = new Tensor(
              new Float32Array(this.size).fill(out.grad.data[0]),
              this.shape,
              false
            );
            this.accumGrad(grad);
          }
        };
      }

      return out;
    }

    // Sum along specific axis
    const newShape = [...this.shape];
    newShape[axis] = 1;
    const result = new Float32Array(this.size / this.shape[axis]);

    // TODO: Implement axis-specific sum

    return new Tensor(result, newShape, this.requiresGrad);
  }

  /**
   * Mean
   */
  mean(): number {
    return this.data.reduce((a, b) => a + b, 0) / this.size;
  }

  /**
   * Reshape tensor
   */
  reshape(newShape: number[]): Tensor {
    const newSize = newShape.reduce((a, b) => a * b, 1);
    if (newSize !== this.size) {
      throw new Error(`Cannot reshape ${this.shape} to ${newShape}`);
    }
    return new Tensor(this.data, newShape, this.requiresGrad);
  }

  /**
   * Softmax along last axis
   */
  softmax(): Tensor {
    const result = new Float32Array(this.size);
    const lastDim = this.shape[this.shape.length - 1];
    const numVectors = this.size / lastDim;

    for (let i = 0; i < numVectors; i++) {
      const offset = i * lastDim;

      // Find max for numerical stability
      let max = -Infinity;
      for (let j = 0; j < lastDim; j++) {
        max = Math.max(max, this.data[offset + j]);
      }

      // Compute exp and sum
      let sum = 0;
      for (let j = 0; j < lastDim; j++) {
        const exp = Math.exp(this.data[offset + j] - max);
        result[offset + j] = exp;
        sum += exp;
      }

      // Normalize
      for (let j = 0; j < lastDim; j++) {
        result[offset + j] /= sum;
      }
    }

    const out = new Tensor(result, this.shape, this.requiresGrad);

    if (out.requiresGrad) {
      out._prev.add(this);
      out._backward = () => {
        if (this.requiresGrad && out.grad) {
          // Softmax gradient: s_i * (dL/ds_i - sum_j(s_j * dL/ds_j))
          const grad = new Float32Array(this.size);

          for (let i = 0; i < numVectors; i++) {
            const offset = i * lastDim;

            // Compute sum_j(s_j * dL/ds_j)
            let dotProduct = 0;
            for (let j = 0; j < lastDim; j++) {
              dotProduct += out.data[offset + j] * out.grad.data[offset + j];
            }

            // Compute gradient
            for (let j = 0; j < lastDim; j++) {
              grad[offset + j] = out.data[offset + j] * (out.grad.data[offset + j] - dotProduct);
            }
          }

          this.accumGrad(new Tensor(grad, this.shape, false));
        }
      };
    }

    return out;
  }

  /**
   * ReLU activation
   */
  relu(): Tensor {
    const result = this.data.map(x => Math.max(0, x));
    const out = new Tensor(result, this.shape, this.requiresGrad);

    if (out.requiresGrad) {
      out._prev.add(this);
      out._backward = () => {
        if (this.requiresGrad && out.grad) {
          const grad = new Float32Array(this.size);
          for (let i = 0; i < this.size; i++) {
            grad[i] = this.data[i] > 0 ? out.grad.data[i] : 0;
          }
          this.accumGrad(new Tensor(grad, this.shape, false));
        }
      };
    }

    return out;
  }

  /**
   * GELU activation (approximation)
   */
  gelu(): Tensor {
    const result = new Float32Array(this.size);
    for (let i = 0; i < this.size; i++) {
      const x = this.data[i];
      // GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
      const cube = x * x * x;
      const inner = Math.sqrt(2 / Math.PI) * (x + 0.044715 * cube);
      result[i] = 0.5 * x * (1 + Math.tanh(inner));
    }

    return new Tensor(result, this.shape, this.requiresGrad);
  }

  /**
   * Broadcast two tensors to compatible shapes
   */
  private broadcast(a: Tensor, b: Tensor): [Tensor, Tensor] {
    // For now, just check if shapes match
    if (JSON.stringify(a.shape) === JSON.stringify(b.shape)) {
      return [a, b];
    }

    // Handle scalar broadcast
    if (b.size === 1) {
      const result = new Float32Array(a.size).fill(b.data[0]);
      return [a, new Tensor(result, a.shape, b.requiresGrad)];
    }

    if (a.size === 1) {
      const result = new Float32Array(b.size).fill(a.data[0]);
      return [new Tensor(result, b.shape, a.requiresGrad), b];
    }

    // TODO: Full broadcasting logic
    throw new Error(`Broadcasting not implemented for shapes ${a.shape} and ${b.shape}`);
  }

  /**
   * Sum tensor to target shape (for gradient accumulation)
   */
  private sumToShape(tensor: Tensor, targetShape: number[]): Tensor {
    // If shapes match, return as is
    if (JSON.stringify(tensor.shape) === JSON.stringify(targetShape)) {
      return tensor;
    }

    // If target is scalar, sum all
    if (targetShape.length === 1 && targetShape[0] === 1) {
      return tensor.sum();
    }

    // TODO: Implement proper sum-to-shape logic
    return tensor;
  }

  /**
   * Accumulate gradient (for backprop)
   */
  accumGrad(grad: Tensor): void {
    if (!this.grad) {
      this.grad = grad;
    } else {
      // Add gradients
      for (let i = 0; i < this.size; i++) {
        this.grad.data[i] += grad.data[i];
      }
    }
  }

  /**
   * Backpropagation
   */
  backward(): void {
    // Topological sort
    const topo: Tensor[] = [];
    const visited = new Set<Tensor>();

    const buildTopo = (node: Tensor) => {
      if (!visited.has(node)) {
        visited.add(node);
        for (const prev of node._prev) {
          buildTopo(prev);
        }
        topo.push(node);
      }
    };

    buildTopo(this);

    // Initialize gradient
    if (!this.grad) {
      this.grad = new Tensor(new Float32Array(this.size).fill(1), this.shape, false);
    }

    // Backward pass
    for (let i = topo.length - 1; i >= 0; i--) {
      const node = topo[i];
      if (node._backward) {
        node._backward();
      }
    }
  }

  /**
   * Zero gradients
   */
  zeroGrad(): void {
    if (this.grad) {
      this.grad.data.fill(0);
    }
  }

  /**
   * Clone tensor
   */
  clone(): Tensor {
    return new Tensor(new Float32Array(this.data), [...this.shape], this.requiresGrad);
  }

  /**
   * Convert to string for debugging
   */
  toString(): string {
    return `Tensor(shape=[${this.shape}], data=[${this.data.slice(0, 10)}...])`;
  }

  /**
   * Get element at index
   */
  get(...indices: number[]): number {
    if (indices.length !== this.shape.length) {
      throw new Error('Index dimension mismatch');
    }

    let idx = 0;
    let stride = 1;
    for (let i = this.shape.length - 1; i >= 0; i--) {
      idx += indices[i] * stride;
      stride *= this.shape[i];
    }

    return this.data[idx];
  }

  /**
   * Set element at index
   */
  set(value: number, ...indices: number[]): void {
    if (indices.length !== this.shape.length) {
      throw new Error('Index dimension mismatch');
    }

    let idx = 0;
    let stride = 1;
    for (let i = this.shape.length - 1; i >= 0; i--) {
      idx += indices[i] * stride;
      stride *= this.shape[i];
    }

    this.data[idx] = value;
  }

  /**
   * Create zeros tensor
   */
  static zeros(shape: number[], requiresGrad = false): Tensor {
    const size = shape.reduce((a, b) => a * b, 1);
    return new Tensor(new Float32Array(size), shape, requiresGrad);
  }

  /**
   * Create ones tensor
   */
  static ones(shape: number[], requiresGrad = false): Tensor {
    const size = shape.reduce((a, b) => a * b, 1);
    const data = new Float32Array(size).fill(1);
    return new Tensor(data, shape, requiresGrad);
  }

  /**
   * Create random tensor (Xavier/Glorot initialization)
   */
  static randn(shape: number[], requiresGrad = false, scale = 1.0): Tensor {
    const size = shape.reduce((a, b) => a * b, 1);
    const data = new Float32Array(size);

    // Box-Muller transform for normal distribution
    for (let i = 0; i < size; i += 2) {
      const u1 = Math.random();
      const u2 = Math.random();
      const z0 = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      const z1 = Math.sqrt(-2 * Math.log(u1)) * Math.sin(2 * Math.PI * u2);
      data[i] = z0 * scale;
      if (i + 1 < size) {
        data[i + 1] = z1 * scale;
      }
    }

    return new Tensor(data, shape, requiresGrad);
  }
}
