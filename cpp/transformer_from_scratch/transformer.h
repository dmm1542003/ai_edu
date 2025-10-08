#pragma once

#include <Eigen/Dense>
#include <vector>
#include <cmath>
#include <random>
#include <iostream>
#include <fstream>
#include <memory>
#include <algorithm>

using Matrix = Eigen::MatrixXf;
using Vector = Eigen::VectorXf;

// ============================================================================
// Activation Functions
// ============================================================================

class GELU {
public:
    static Matrix forward(const Matrix& x) {
        // GELU(x) = x * Φ(x) where Φ is cumulative distribution function
        // Approximation: 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))
        Matrix x_cubed = x.array().pow(3);
        Matrix inner = 0.79788456f * (x.array() + 0.044715f * x_cubed.array());
        return 0.5f * x.array() * (1.0f + inner.array().tanh());
    }

    static Matrix backward(const Matrix& x, const Matrix& grad_output) {
        // Derivative of GELU
        Matrix x_cubed = x.array().pow(3);
        Matrix tanh_arg = 0.79788456f * (x.array() + 0.044715f * x_cubed.array());
        Matrix tanh_out = tanh_arg.array().tanh();
        Matrix sech2 = 1.0f - tanh_out.array().square();

        Matrix cdf = 0.5f * (1.0f + tanh_out.array());
        Matrix pdf = 0.39894228f * (1.0f + 0.134145f * x_cubed.array()) * sech2.array();

        return grad_output.array() * (cdf.array() + x.array() * pdf.array());
    }
};

class Softmax {
public:
    static Matrix forward(const Matrix& x) {
        // Numerically stable softmax
        Matrix shifted = x.rowwise() - x.colwise().maxCoeff();
        Matrix exp_x = shifted.array().exp();
        Vector sums = exp_x.rowwise().sum();
        return exp_x.array().colwise() / sums.array();
    }
};

// ============================================================================
// Layer Normalization
// ============================================================================

class LayerNorm {
private:
    int d_model;
    Vector gamma;  // Scale
    Vector beta;   // Shift
    float eps;

    // For backward pass
    Matrix x_normalized;
    Vector mean;
    Vector std;

public:
    LayerNorm(int d_model_, float eps_ = 1e-5f)
        : d_model(d_model_), eps(eps_) {
        gamma = Vector::Ones(d_model);
        beta = Vector::Zero(d_model);
    }

    Matrix forward(const Matrix& x) {
        // x: [seq_len, d_model]
        mean = x.rowwise().mean();
        Matrix centered = x.colwise() - mean;
        Vector variance = (centered.array().square()).rowwise().mean();
        std = (variance.array() + eps).sqrt();
        x_normalized = centered.array().colwise() / std.array();
        return (x_normalized.array().rowwise() * gamma.transpose().array()).rowwise() + beta.transpose().array();
    }

    Vector& get_gamma() { return gamma; }
    Vector& get_beta() { return beta; }
};

// ============================================================================
// Linear Layer
// ============================================================================

class Linear {
private:
    Matrix weight;  // [out_features, in_features]
    Vector bias;    // [out_features]

public:
    Linear(int in_features, int out_features, bool use_bias = true) {
        // He initialization
        float std = std::sqrt(2.0f / in_features);
        std::mt19937 gen(std::random_device{}());
        std::normal_distribution<float> dist(0.0f, std);

        weight = Matrix::Zero(out_features, in_features);
        for (int i = 0; i < out_features; ++i) {
            for (int j = 0; j < in_features; ++j) {
                weight(i, j) = dist(gen);
            }
        }

        if (use_bias) {
            bias = Vector::Zero(out_features);
        }
    }

    Matrix forward(const Matrix& x) {
        // x: [seq_len, in_features]
        // output: [seq_len, out_features]
        return (weight * x.transpose()).transpose().rowwise() + bias.transpose();
    }

    Matrix& get_weight() { return weight; }
    Vector& get_bias() { return bias; }
};

// ============================================================================
// Multi-Head Attention
// ============================================================================

class MultiHeadAttention {
private:
    int d_model;
    int num_heads;
    int d_k;  // d_model / num_heads

    Linear W_q, W_k, W_v, W_o;

public:
    MultiHeadAttention(int d_model_, int num_heads_)
        : d_model(d_model_), num_heads(num_heads_), d_k(d_model_ / num_heads_),
          W_q(d_model_, d_model_), W_k(d_model_, d_model_),
          W_v(d_model_, d_model_), W_o(d_model_, d_model_) {

        if (d_model % num_heads != 0) {
            throw std::runtime_error("d_model must be divisible by num_heads");
        }
    }

    Matrix forward(const Matrix& x, bool causal_mask = true) {
        // x: [seq_len, d_model]
        int seq_len = x.rows();

        // Project to Q, K, V
        Matrix Q = W_q.forward(x);  // [seq_len, d_model]
        Matrix K = W_k.forward(x);
        Matrix V = W_v.forward(x);

        // Reshape for multi-head: [seq_len, num_heads, d_k]
        // For simplicity, we'll process heads sequentially
        Matrix output = Matrix::Zero(seq_len, d_model);

        for (int h = 0; h < num_heads; ++h) {
            // Extract head
            Matrix Q_h = Q.block(0, h * d_k, seq_len, d_k);
            Matrix K_h = K.block(0, h * d_k, seq_len, d_k);
            Matrix V_h = V.block(0, h * d_k, seq_len, d_k);

            // Compute attention scores
            Matrix scores = (Q_h * K_h.transpose()) / std::sqrt(static_cast<float>(d_k));

            // Apply causal mask if needed
            if (causal_mask) {
                for (int i = 0; i < seq_len; ++i) {
                    for (int j = i + 1; j < seq_len; ++j) {
                        scores(i, j) = -std::numeric_limits<float>::infinity();
                    }
                }
            }

            // Softmax
            Matrix attn_weights = Softmax::forward(scores);

            // Apply attention to values
            Matrix context = attn_weights * V_h;

            // Store in output
            output.block(0, h * d_k, seq_len, d_k) = context;
        }

        // Final projection
        return W_o.forward(output);
    }
};

// ============================================================================
// Feed-Forward Network
// ============================================================================

class FeedForward {
private:
    Linear linear1;
    Linear linear2;

public:
    FeedForward(int d_model, int d_ff)
        : linear1(d_model, d_ff), linear2(d_ff, d_model) {}

    Matrix forward(const Matrix& x) {
        // x -> linear1 -> GELU -> linear2
        Matrix hidden = linear1.forward(x);
        hidden = GELU::forward(hidden);
        return linear2.forward(hidden);
    }
};

// ============================================================================
// Transformer Block
// ============================================================================

class TransformerBlock {
private:
    MultiHeadAttention attention;
    FeedForward feed_forward;
    LayerNorm norm1;
    LayerNorm norm2;
    float dropout_rate;

public:
    TransformerBlock(int d_model, int num_heads, int d_ff, float dropout = 0.1f)
        : attention(d_model, num_heads),
          feed_forward(d_model, d_ff),
          norm1(d_model),
          norm2(d_model),
          dropout_rate(dropout) {}

    Matrix forward(const Matrix& x, bool training = false) {
        // Pre-norm architecture
        // x = x + attention(norm(x))
        Matrix normed = norm1.forward(x);
        Matrix attn_out = attention.forward(normed, true);
        Matrix x1 = x + attn_out;

        // x = x + feedforward(norm(x))
        normed = norm2.forward(x1);
        Matrix ff_out = feed_forward.forward(normed);
        Matrix x2 = x1 + ff_out;

        return x2;
    }
};

// ============================================================================
// Positional Encoding
// ============================================================================

class PositionalEncoding {
private:
    Matrix encodings;  // [max_len, d_model]

public:
    PositionalEncoding(int max_len, int d_model) {
        encodings = Matrix::Zero(max_len, d_model);

        for (int pos = 0; pos < max_len; ++pos) {
            for (int i = 0; i < d_model; i += 2) {
                float angle = pos / std::pow(10000.0f, static_cast<float>(i) / d_model);
                encodings(pos, i) = std::sin(angle);
                if (i + 1 < d_model) {
                    encodings(pos, i + 1) = std::cos(angle);
                }
            }
        }
    }

    Matrix get_encoding(int seq_len) const {
        return encodings.topRows(seq_len);
    }
};

// ============================================================================
// Transformer Language Model
// ============================================================================

class TransformerLM {
private:
    int vocab_size;
    int d_model;
    int num_layers;
    int num_heads;
    int d_ff;
    int max_len;

    Matrix token_embedding;  // [vocab_size, d_model]
    PositionalEncoding pos_encoding;
    std::vector<TransformerBlock> blocks;
    LayerNorm final_norm;
    Linear lm_head;  // Projects to vocabulary

public:
    TransformerLM(int vocab_size_, int d_model_, int num_layers_,
                  int num_heads_, int d_ff_, int max_len_ = 256)
        : vocab_size(vocab_size_), d_model(d_model_), num_layers(num_layers_),
          num_heads(num_heads_), d_ff(d_ff_), max_len(max_len_),
          pos_encoding(max_len_, d_model_),
          final_norm(d_model_),
          lm_head(d_model_, vocab_size_) {

        // Initialize token embeddings
        std::mt19937 gen(std::random_device{}());
        std::normal_distribution<float> dist(0.0f, 0.02f);

        token_embedding = Matrix::Zero(vocab_size, d_model);
        for (int i = 0; i < vocab_size; ++i) {
            for (int j = 0; j < d_model; ++j) {
                token_embedding(i, j) = dist(gen);
            }
        }

        // Create transformer blocks
        for (int i = 0; i < num_layers; ++i) {
            blocks.emplace_back(d_model, num_heads, d_ff);
        }
    }

    Matrix forward(const std::vector<int>& input_ids) {
        int seq_len = input_ids.size();

        // Token embeddings
        Matrix x = Matrix::Zero(seq_len, d_model);
        for (int i = 0; i < seq_len; ++i) {
            x.row(i) = token_embedding.row(input_ids[i]);
        }

        // Add positional encoding
        x += pos_encoding.get_encoding(seq_len);

        // Apply transformer blocks
        for (auto& block : blocks) {
            x = block.forward(x);
        }

        // Final norm
        x = final_norm.forward(x);

        // Project to vocabulary
        Matrix logits = lm_head.forward(x);

        return logits;  // [seq_len, vocab_size]
    }

    int generate_token(const std::vector<int>& context, float temperature = 1.0f) {
        Matrix logits = forward(context);
        Vector last_logits = logits.row(logits.rows() - 1).transpose();

        // Apply temperature
        last_logits /= temperature;

        // Softmax
        float max_logit = last_logits.maxCoeff();
        Vector exp_logits = (last_logits.array() - max_logit).exp();
        float sum_exp = exp_logits.sum();
        Vector probs = exp_logits / sum_exp;

        // Sample from distribution
        std::mt19937 gen(std::random_device{}());
        std::discrete_distribution<int> dist(probs.data(), probs.data() + probs.size());

        return dist(gen);
    }

    std::vector<int> generate(const std::vector<int>& prompt, int max_new_tokens,
                              float temperature = 1.0f) {
        std::vector<int> result = prompt;

        for (int i = 0; i < max_new_tokens; ++i) {
            // Get context (last max_len tokens)
            std::vector<int> context;
            int start = std::max(0, static_cast<int>(result.size()) - max_len);
            context.assign(result.begin() + start, result.end());

            // Generate next token
            int next_token = generate_token(context, temperature);
            result.push_back(next_token);
        }

        return result;
    }

    float compute_loss(const std::vector<int>& input_ids, const std::vector<int>& targets) {
        Matrix logits = forward(input_ids);

        // Cross-entropy loss
        float total_loss = 0.0f;
        for (size_t i = 0; i < targets.size(); ++i) {
            Vector probs = Softmax::forward(logits.row(i).transpose());
            total_loss -= std::log(probs(targets[i]) + 1e-10f);
        }

        return total_loss / targets.size();
    }

    void save(const std::string& filepath) {
        std::ofstream file(filepath, std::ios::binary);

        // Save hyperparameters
        file.write(reinterpret_cast<const char*>(&vocab_size), sizeof(int));
        file.write(reinterpret_cast<const char*>(&d_model), sizeof(int));
        file.write(reinterpret_cast<const char*>(&num_layers), sizeof(int));
        file.write(reinterpret_cast<const char*>(&num_heads), sizeof(int));
        file.write(reinterpret_cast<const char*>(&d_ff), sizeof(int));
        file.write(reinterpret_cast<const char*>(&max_len), sizeof(int));

        // Save token embeddings
        file.write(reinterpret_cast<const char*>(token_embedding.data()),
                   token_embedding.size() * sizeof(float));

        // Note: Complete weight saving would require saving all layer weights
        // This is a simplified version

        file.close();
        std::cout << "Model saved to " << filepath << std::endl;
    }

    void print_info() {
        size_t total_params = 0;

        // Token embeddings
        total_params += vocab_size * d_model;

        // Each transformer block
        size_t block_params = 0;
        block_params += 4 * d_model * d_model;  // Q, K, V, O projections
        block_params += 2 * d_model * d_ff;     // Feed-forward
        block_params += 4 * d_model;            // Layer norms

        total_params += num_layers * block_params;

        // Output projection
        total_params += d_model * vocab_size;

        std::cout << "=== Transformer LM ===" << std::endl;
        std::cout << "Vocabulary size: " << vocab_size << std::endl;
        std::cout << "Model dimension: " << d_model << std::endl;
        std::cout << "Number of layers: " << num_layers << std::endl;
        std::cout << "Number of heads: " << num_heads << std::endl;
        std::cout << "Feed-forward dim: " << d_ff << std::endl;
        std::cout << "Max sequence length: " << max_len << std::endl;
        std::cout << "Total parameters: " << total_params << std::endl;
    }
};
