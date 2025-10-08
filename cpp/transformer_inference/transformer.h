/**
 * Transformer Language Model Implementation in C++
 * =================================================
 *
 * This is an inference-only implementation showing how to run
 * trained transformer models in C++. Useful for:
 * - Production deployment (faster than Python)
 * - Mobile/embedded devices
 * - Understanding low-level operations
 * - Integration with C++ applications
 *
 * Uses Eigen for matrix operations (similar to NumPy)
 *
 * Note: This loads weights trained in Python/PyTorch
 */

#ifndef TRANSFORMER_H
#define TRANSFORMER_H

#include <Eigen/Dense>
#include <vector>
#include <string>
#include <map>
#include <memory>
#include <cmath>
#include <random>
#include <fstream>
#include <iostream>

using Matrix = Eigen::MatrixXf;
using Vector = Eigen::VectorXf;

/**
 * Utility functions
 */
namespace utils {

// Softmax activation
inline Matrix softmax(const Matrix& x, int axis = 1) {
    Matrix exp_x = x.array().exp();
    if (axis == 1) {
        Vector sum = exp_x.rowwise().sum();
        return exp_x.array().colwise() / sum.array();
    } else {
        Vector sum = exp_x.colwise().sum();
        return exp_x.array().rowwise() / sum.transpose().array();
    }
}

// GELU activation
inline Matrix gelu(const Matrix& x) {
    const float sqrt_2_over_pi = std::sqrt(2.0f / M_PI);
    return 0.5f * x.array() * (1.0f + (sqrt_2_over_pi * (x.array() + 0.044715f * x.array().pow(3))).tanh());
}

// Layer normalization
inline Matrix layer_norm(const Matrix& x, const Vector& gamma, const Vector& beta, float eps = 1e-5) {
    Vector mean = x.rowwise().mean();
    Vector variance = ((x.colwise() - mean).array().square()).rowwise().mean();
    Matrix x_norm = (x.colwise() - mean).array().colwise() / (variance.array() + eps).sqrt();
    return (x_norm.array().colwise() * gamma.array()).colwise() + beta.array();
}

} // namespace utils

/**
 * Linear layer (fully connected)
 */
class Linear {
public:
    Matrix weight;
    Vector bias;
    bool use_bias;

    Linear(int in_features, int out_features, bool bias = true)
        : weight(out_features, in_features),
          bias(out_features),
          use_bias(bias) {

        // Xavier initialization
        float std = std::sqrt(2.0f / in_features);
        weight = Matrix::Random(out_features, in_features) * std;

        if (use_bias) {
            bias.setZero();
        }
    }

    Matrix forward(const Matrix& x) {
        // x: (batch_size, in_features)
        // output: (batch_size, out_features)
        Matrix output = x * weight.transpose();
        if (use_bias) {
            output.rowwise() += bias.transpose();
        }
        return output;
    }
};

/**
 * Embedding layer
 */
class Embedding {
public:
    Matrix weight;  // (vocab_size, embedding_dim)

    Embedding(int vocab_size, int embedding_dim)
        : weight(vocab_size, embedding_dim) {
        weight = Matrix::Random(vocab_size, embedding_dim) * 0.02f;
    }

    Matrix forward(const std::vector<int>& indices) {
        // indices: (seq_len,)
        // output: (seq_len, embedding_dim)
        int seq_len = indices.size();
        int embedding_dim = weight.cols();

        Matrix output(seq_len, embedding_dim);
        for (int i = 0; i < seq_len; ++i) {
            output.row(i) = weight.row(indices[i]);
        }
        return output;
    }
};

/**
 * Self-Attention layer (single head for simplicity)
 */
class Attention {
public:
    std::unique_ptr<Linear> W_q, W_k, W_v, W_o;
    int d_model;
    Matrix causal_mask;

    Attention(int d_model, int max_len = 512)
        : d_model(d_model) {

        W_q = std::make_unique<Linear>(d_model, d_model, false);
        W_k = std::make_unique<Linear>(d_model, d_model, false);
        W_v = std::make_unique<Linear>(d_model, d_model, false);
        W_o = std::make_unique<Linear>(d_model, d_model, false);

        // Create causal mask (lower triangular)
        causal_mask = Matrix::Zero(max_len, max_len);
        for (int i = 0; i < max_len; ++i) {
            for (int j = 0; j <= i; ++j) {
                causal_mask(i, j) = 1.0f;
            }
        }
    }

    Matrix forward(const Matrix& x) {
        // x: (seq_len, d_model)
        int seq_len = x.rows();

        // Compute Q, K, V
        Matrix Q = W_q->forward(x);  // (seq_len, d_model)
        Matrix K = W_k->forward(x);
        Matrix V = W_v->forward(x);

        // Attention scores: QK^T / sqrt(d_k)
        float scale = std::sqrt(static_cast<float>(d_model));
        Matrix scores = (Q * K.transpose()) / scale;  // (seq_len, seq_len)

        // Apply causal mask
        for (int i = 0; i < seq_len; ++i) {
            for (int j = 0; j < seq_len; ++j) {
                if (causal_mask(i, j) == 0) {
                    scores(i, j) = -1e9f;
                }
            }
        }

        // Softmax
        Matrix attn_weights = utils::softmax(scores, 1);

        // Apply attention to values
        Matrix context = attn_weights * V;  // (seq_len, d_model)

        // Output projection
        return W_o->forward(context);
    }
};

/**
 * Feed-Forward Network
 */
class FeedForward {
public:
    std::unique_ptr<Linear> fc1, fc2;

    FeedForward(int d_model, int d_ff = 0) {
        if (d_ff == 0) d_ff = 4 * d_model;

        fc1 = std::make_unique<Linear>(d_model, d_ff);
        fc2 = std::make_unique<Linear>(d_ff, d_model);
    }

    Matrix forward(const Matrix& x) {
        Matrix hidden = utils::gelu(fc1->forward(x));
        return fc2->forward(hidden);
    }
};

/**
 * Transformer Block
 */
class TransformerBlock {
public:
    std::unique_ptr<Attention> attn;
    std::unique_ptr<FeedForward> ffn;
    Vector ln1_gamma, ln1_beta;
    Vector ln2_gamma, ln2_beta;
    int d_model;

    TransformerBlock(int d_model, int max_len = 512)
        : d_model(d_model),
          ln1_gamma(d_model),
          ln1_beta(d_model),
          ln2_gamma(d_model),
          ln2_beta(d_model) {

        attn = std::make_unique<Attention>(d_model, max_len);
        ffn = std::make_unique<FeedForward>(d_model);

        ln1_gamma.setOnes();
        ln1_beta.setZero();
        ln2_gamma.setOnes();
        ln2_beta.setZero();
    }

    Matrix forward(const Matrix& x) {
        // Pre-norm with residual
        Matrix norm_x = utils::layer_norm(x, ln1_gamma, ln1_beta);
        Matrix attn_out = attn->forward(norm_x);
        Matrix x1 = x + attn_out;

        Matrix norm_x1 = utils::layer_norm(x1, ln2_gamma, ln2_beta);
        Matrix ffn_out = ffn->forward(norm_x1);
        return x1 + ffn_out;
    }
};

/**
 * Complete Transformer Language Model
 */
class TransformerLM {
public:
    int vocab_size;
    int d_model;
    int num_layers;
    int max_len;

    std::unique_ptr<Embedding> token_emb;
    std::unique_ptr<Embedding> pos_emb;
    std::vector<std::unique_ptr<TransformerBlock>> blocks;
    Vector ln_f_gamma, ln_f_beta;
    std::unique_ptr<Linear> lm_head;

    std::map<char, int> char_to_idx;
    std::map<int, char> idx_to_char;

    TransformerLM(int vocab_size, int d_model = 128, int num_layers = 4, int max_len = 256)
        : vocab_size(vocab_size),
          d_model(d_model),
          num_layers(num_layers),
          max_len(max_len),
          ln_f_gamma(d_model),
          ln_f_beta(d_model) {

        token_emb = std::make_unique<Embedding>(vocab_size, d_model);
        pos_emb = std::make_unique<Embedding>(max_len, d_model);

        for (int i = 0; i < num_layers; ++i) {
            blocks.push_back(std::make_unique<TransformerBlock>(d_model, max_len));
        }

        ln_f_gamma.setOnes();
        ln_f_beta.setZero();

        lm_head = std::make_unique<Linear>(d_model, vocab_size);
    }

    Matrix forward(const std::vector<int>& idx) {
        int seq_len = idx.size();

        // Token embeddings
        Matrix tok_emb = token_emb->forward(idx);  // (seq_len, d_model)

        // Position embeddings
        std::vector<int> positions(seq_len);
        for (int i = 0; i < seq_len; ++i) {
            positions[i] = i;
        }
        Matrix pos = pos_emb->forward(positions);

        // Combine
        Matrix x = tok_emb + pos;

        // Transformer blocks
        for (auto& block : blocks) {
            x = block->forward(x);
        }

        // Final layer norm
        x = utils::layer_norm(x, ln_f_gamma, ln_f_beta);

        // Project to vocabulary
        return lm_head->forward(x);
    }

    int generate_next_token(const std::vector<int>& context, float temperature = 1.0f) {
        // Get logits
        Matrix logits = forward(context);

        // Get last position
        Vector last_logits = logits.row(logits.rows() - 1);

        // Apply temperature
        last_logits /= temperature;

        // Softmax
        float max_val = last_logits.maxCoeff();
        Vector exp_logits = (last_logits.array() - max_val).exp();
        Vector probs = exp_logits / exp_logits.sum();

        // Sample from distribution
        static std::random_device rd;
        static std::mt19937 gen(rd());
        std::discrete_distribution<int> dist(probs.data(), probs.data() + probs.size());

        return dist(gen);
    }

    std::string generate(const std::string& prompt, int max_new_tokens = 100, float temperature = 0.8f) {
        // Encode prompt
        std::vector<int> tokens;
        for (char c : prompt) {
            if (char_to_idx.find(c) != char_to_idx.end()) {
                tokens.push_back(char_to_idx[c]);
            }
        }

        // Generate
        for (int i = 0; i < max_new_tokens; ++i) {
            // Crop context if too long
            std::vector<int> context = tokens;
            if (context.size() > max_len) {
                context = std::vector<int>(tokens.end() - max_len, tokens.end());
            }

            // Generate next token
            int next_token = generate_next_token(context, temperature);
            tokens.push_back(next_token);
        }

        // Decode
        std::string output;
        for (int token : tokens) {
            if (idx_to_char.find(token) != idx_to_char.end()) {
                output += idx_to_char[token];
            }
        }

        return output;
    }

    void load_tokenizer(const std::string& filepath) {
        std::ifstream file(filepath);
        // Simple format: char index
        char ch;
        int idx;
        while (file >> ch >> idx) {
            char_to_idx[ch] = idx;
            idx_to_char[idx] = ch;
        }
    }

    void save_tokenizer(const std::string& filepath) {
        std::ofstream file(filepath);
        for (const auto& pair : char_to_idx) {
            file << pair.first << " " << pair.second << "\n";
        }
    }
};

#endif // TRANSFORMER_H
