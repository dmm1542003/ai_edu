#pragma once

#include <Eigen/Dense>
#include <vector>
#include <cmath>
#include <random>
#include <iostream>
#include <algorithm>

using Matrix = Eigen::MatrixXf;
using Vector = Eigen::VectorXf;

// ============================================================================
// Activation Functions with Derivatives
// ============================================================================

class ActivationFunctions {
public:
    // ReLU
    static Matrix relu(const Matrix& x) {
        return x.cwiseMax(0.0f);
    }

    static Matrix relu_derivative(const Matrix& x) {
        return (x.array() > 0.0f).cast<float>();
    }

    // Sigmoid
    static Matrix sigmoid(const Matrix& x) {
        return 1.0f / (1.0f + (-x.array()).exp());
    }

    static Matrix sigmoid_derivative(const Matrix& x) {
        Matrix sig = sigmoid(x);
        return sig.array() * (1.0f - sig.array());
    }

    // Tanh
    static Matrix tanh_act(const Matrix& x) {
        return x.array().tanh();
    }

    static Matrix tanh_derivative(const Matrix& x) {
        Matrix t = tanh_act(x);
        return 1.0f - t.array().square();
    }

    // Softmax (for output layer)
    static Matrix softmax(const Matrix& x) {
        // Numerically stable softmax (row-wise)
        Matrix shifted = x.rowwise() - x.colwise().maxCoeff();
        Matrix exp_x = shifted.array().exp();
        Vector sums = exp_x.rowwise().sum();
        return exp_x.array().colwise() / sums.array();
    }
};

// ============================================================================
// Loss Functions with Derivatives
// ============================================================================

class LossFunctions {
public:
    // Mean Squared Error
    static float mse(const Matrix& y_pred, const Matrix& y_true) {
        return (y_pred - y_true).array().square().mean();
    }

    static Matrix mse_derivative(const Matrix& y_pred, const Matrix& y_true) {
        return 2.0f * (y_pred - y_true) / y_pred.size();
    }

    // Cross-Entropy Loss (for softmax output)
    static float cross_entropy(const Matrix& y_pred, const Matrix& y_true) {
        // Clip predictions to avoid log(0)
        Matrix clipped = y_pred.cwiseMax(1e-10f).cwiseMin(1.0f - 1e-10f);
        return -(y_true.array() * clipped.array().log()).sum() / y_pred.rows();
    }

    // Gradient of cross-entropy with softmax (combined)
    static Matrix cross_entropy_softmax_derivative(const Matrix& y_pred, const Matrix& y_true) {
        // When using softmax + cross-entropy, gradient simplifies to:
        // dL/dz = y_pred - y_true
        return (y_pred - y_true) / y_pred.rows();
    }
};

// ============================================================================
// Neural Network Layer
// ============================================================================

class Layer {
private:
    Matrix W;  // Weights [out_features, in_features]
    Vector b;  // Bias [out_features]

    // Gradients
    Matrix dW;
    Vector db;

    // Cache for backward pass
    Matrix input_cache;
    Matrix z_cache;  // Linear output before activation

    std::string activation;

public:
    Layer(int in_features, int out_features, std::string activation_ = "relu")
        : activation(activation_) {

        // He initialization for ReLU, Xavier for others
        float std_dev = (activation == "relu")
            ? std::sqrt(2.0f / in_features)
            : std::sqrt(1.0f / in_features);

        std::mt19937 gen(std::random_device{}());
        std::normal_distribution<float> dist(0.0f, std_dev);

        W = Matrix::Zero(out_features, in_features);
        for (int i = 0; i < out_features; ++i) {
            for (int j = 0; j < in_features; ++j) {
                W(i, j) = dist(gen);
            }
        }

        b = Vector::Zero(out_features);

        dW = Matrix::Zero(out_features, in_features);
        db = Vector::Zero(out_features);
    }

    Matrix forward(const Matrix& input) {
        // input: [batch_size, in_features]
        input_cache = input;

        // Linear transformation: z = xW^T + b
        z_cache = (W * input.transpose()).transpose();
        z_cache.rowwise() += b.transpose();

        // Apply activation
        if (activation == "relu") {
            return ActivationFunctions::relu(z_cache);
        } else if (activation == "sigmoid") {
            return ActivationFunctions::sigmoid(z_cache);
        } else if (activation == "tanh") {
            return ActivationFunctions::tanh_act(z_cache);
        } else if (activation == "softmax") {
            return ActivationFunctions::softmax(z_cache);
        } else if (activation == "linear") {
            return z_cache;
        }

        return z_cache;
    }

    Matrix backward(const Matrix& grad_output) {
        // grad_output: [batch_size, out_features]
        int batch_size = grad_output.rows();

        Matrix grad_activation;

        // Gradient through activation
        if (activation == "relu") {
            grad_activation = grad_output.array() *
                ActivationFunctions::relu_derivative(z_cache).array();
        } else if (activation == "sigmoid") {
            grad_activation = grad_output.array() *
                ActivationFunctions::sigmoid_derivative(z_cache).array();
        } else if (activation == "tanh") {
            grad_activation = grad_output.array() *
                ActivationFunctions::tanh_derivative(z_cache).array();
        } else if (activation == "softmax" || activation == "linear") {
            // For softmax, gradient is typically computed with loss
            grad_activation = grad_output;
        } else {
            grad_activation = grad_output;
        }

        // Gradient w.r.t. weights: dL/dW = grad_output^T @ input
        dW = grad_activation.transpose() * input_cache;

        // Gradient w.r.t. bias: dL/db = sum(grad_output)
        db = grad_activation.colwise().sum().transpose();

        // Gradient w.r.t. input: dL/dx = grad_activation @ W
        Matrix grad_input = grad_activation * W;

        return grad_input;
    }

    void update_weights(float learning_rate) {
        W -= learning_rate * dW;
        b -= learning_rate * db;
    }

    void zero_grad() {
        dW.setZero();
        db.setZero();
    }

    Matrix& get_weights() { return W; }
    Vector& get_bias() { return b; }
    Matrix& get_weight_gradients() { return dW; }
    Vector& get_bias_gradients() { return db; }
};

// ============================================================================
// Multi-Layer Neural Network
// ============================================================================

class NeuralNetwork {
private:
    std::vector<Layer> layers;
    std::string loss_function;

    // Metrics
    std::vector<float> loss_history;

public:
    NeuralNetwork(std::string loss_fn = "mse") : loss_function(loss_fn) {}

    void add_layer(int in_features, int out_features, std::string activation = "relu") {
        layers.emplace_back(in_features, out_features, activation);
    }

    Matrix forward(const Matrix& input) {
        Matrix x = input;
        for (auto& layer : layers) {
            x = layer.forward(x);
        }
        return x;
    }

    void backward(const Matrix& y_pred, const Matrix& y_true) {
        Matrix grad;

        // Compute loss gradient
        if (loss_function == "mse") {
            grad = LossFunctions::mse_derivative(y_pred, y_true);
        } else if (loss_function == "cross_entropy") {
            // Assumes last layer is softmax
            grad = LossFunctions::cross_entropy_softmax_derivative(y_pred, y_true);
        }

        // Backpropagate through layers in reverse order
        for (int i = layers.size() - 1; i >= 0; --i) {
            grad = layers[i].backward(grad);
        }
    }

    void update_weights(float learning_rate) {
        for (auto& layer : layers) {
            layer.update_weights(learning_rate);
        }
    }

    void zero_grad() {
        for (auto& layer : layers) {
            layer.zero_grad();
        }
    }

    float compute_loss(const Matrix& y_pred, const Matrix& y_true) {
        if (loss_function == "mse") {
            return LossFunctions::mse(y_pred, y_true);
        } else if (loss_function == "cross_entropy") {
            return LossFunctions::cross_entropy(y_pred, y_true);
        }
        return 0.0f;
    }

    void train_step(const Matrix& x_batch, const Matrix& y_batch, float learning_rate) {
        // Forward pass
        Matrix y_pred = forward(x_batch);

        // Compute loss
        float loss = compute_loss(y_pred, y_batch);
        loss_history.push_back(loss);

        // Backward pass
        zero_grad();
        backward(y_pred, y_batch);

        // Update weights
        update_weights(learning_rate);
    }

    void train(const Matrix& X_train, const Matrix& y_train,
               int epochs, int batch_size, float learning_rate,
               bool verbose = true) {

        int num_samples = X_train.rows();
        int num_batches = (num_samples + batch_size - 1) / batch_size;

        std::cout << "\n=== Training Neural Network ===" << std::endl;
        std::cout << "Samples: " << num_samples << std::endl;
        std::cout << "Epochs: " << epochs << std::endl;
        std::cout << "Batch size: " << batch_size << std::endl;
        std::cout << "Learning rate: " << learning_rate << std::endl;

        for (int epoch = 0; epoch < epochs; ++epoch) {
            float epoch_loss = 0.0f;

            // Shuffle indices
            std::vector<int> indices(num_samples);
            std::iota(indices.begin(), indices.end(), 0);
            std::random_device rd;
            std::mt19937 g(rd());
            std::shuffle(indices.begin(), indices.end(), g);

            // Mini-batch training
            for (int batch = 0; batch < num_batches; ++batch) {
                int start_idx = batch * batch_size;
                int end_idx = std::min(start_idx + batch_size, num_samples);
                int current_batch_size = end_idx - start_idx;

                // Extract batch
                Matrix x_batch(current_batch_size, X_train.cols());
                Matrix y_batch(current_batch_size, y_train.cols());

                for (int i = 0; i < current_batch_size; ++i) {
                    x_batch.row(i) = X_train.row(indices[start_idx + i]);
                    y_batch.row(i) = y_train.row(indices[start_idx + i]);
                }

                // Training step
                train_step(x_batch, y_batch, learning_rate);
                epoch_loss += loss_history.back();
            }

            epoch_loss /= num_batches;

            if (verbose && (epoch % 10 == 0 || epoch == epochs - 1)) {
                std::cout << "Epoch " << (epoch + 1) << "/" << epochs
                          << " - Loss: " << epoch_loss << std::endl;
            }
        }

        std::cout << "Training complete!" << std::endl;
    }

    Matrix predict(const Matrix& X) {
        return forward(X);
    }

    float evaluate(const Matrix& X_test, const Matrix& y_test) {
        Matrix y_pred = predict(X_test);
        return compute_loss(y_pred, y_test);
    }

    void print_architecture() {
        std::cout << "\n=== Network Architecture ===" << std::endl;
        for (size_t i = 0; i < layers.size(); ++i) {
            auto& W = layers[i].get_weights();
            std::cout << "Layer " << (i + 1) << ": "
                      << "[" << W.cols() << " -> " << W.rows() << "]"
                      << " (" << (W.rows() * W.cols() + W.rows()) << " parameters)"
                      << std::endl;
        }

        int total_params = 0;
        for (auto& layer : layers) {
            auto& W = layer.get_weights();
            total_params += W.rows() * W.cols() + W.rows();
        }
        std::cout << "Total parameters: " << total_params << std::endl;
    }

    std::vector<float>& get_loss_history() { return loss_history; }
};
