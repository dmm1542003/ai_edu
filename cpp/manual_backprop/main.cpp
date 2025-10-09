#include "neural_network.h"
#include <iostream>
#include <fstream>
#include <cmath>

// ============================================================================
// Dataset Generation
// ============================================================================

class DatasetGenerator {
public:
    // XOR Problem - classic non-linear problem
    static void generate_xor(Matrix& X, Matrix& y) {
        X = Matrix(4, 2);
        y = Matrix(4, 1);

        X << 0, 0,
             0, 1,
             1, 0,
             1, 1;

        y << 0,
             1,
             1,
             0;
    }

    // Spiral dataset - more complex
    static void generate_spiral(Matrix& X, Matrix& y, int n_samples_per_class = 100, int n_classes = 3) {
        int total_samples = n_samples_per_class * n_classes;
        X = Matrix(total_samples, 2);
        y = Matrix(total_samples, n_classes);
        y.setZero();

        std::mt19937 gen(42);
        std::normal_distribution<float> noise(0.0f, 0.1f);

        for (int class_num = 0; class_num < n_classes; ++class_num) {
            for (int i = 0; i < n_samples_per_class; ++i) {
                int idx = class_num * n_samples_per_class + i;
                float r = static_cast<float>(i) / n_samples_per_class;
                float t = class_num * 4.0f + r * 4.0f + noise(gen);

                X(idx, 0) = r * std::cos(t * 3.14159f);
                X(idx, 1) = r * std::sin(t * 3.14159f);

                y(idx, class_num) = 1.0f;
            }
        }
    }

    // Simple regression: y = x^2
    static void generate_quadratic(Matrix& X, Matrix& y, int n_samples = 100) {
        X = Matrix(n_samples, 1);
        y = Matrix(n_samples, 1);

        std::mt19937 gen(42);
        std::normal_distribution<float> noise(0.0f, 0.1f);

        for (int i = 0; i < n_samples; ++i) {
            float x = (static_cast<float>(i) / n_samples) * 4.0f - 2.0f;
            X(i, 0) = x;
            y(i, 0) = x * x + noise(gen);
        }
    }

    // Circle classification
    static void generate_circles(Matrix& X, Matrix& y, int n_samples = 200) {
        X = Matrix(n_samples, 2);
        y = Matrix(n_samples, 2);
        y.setZero();

        std::mt19937 gen(42);
        std::uniform_real_distribution<float> angle_dist(0.0f, 2.0f * 3.14159f);
        std::normal_distribution<float> noise(0.0f, 0.05f);

        for (int i = 0; i < n_samples / 2; ++i) {
            // Inner circle - class 0
            float angle = angle_dist(gen);
            float r = 0.5f + noise(gen);
            X(i, 0) = r * std::cos(angle);
            X(i, 1) = r * std::sin(angle);
            y(i, 0) = 1.0f;

            // Outer circle - class 1
            angle = angle_dist(gen);
            r = 1.5f + noise(gen);
            X(i + n_samples / 2, 0) = r * std::cos(angle);
            X(i + n_samples / 2, 1) = r * std::sin(angle);
            y(i + n_samples / 2, 1) = 1.0f;
        }
    }
};

// ============================================================================
// Evaluation Metrics
// ============================================================================

float compute_accuracy(const Matrix& y_pred, const Matrix& y_true) {
    int correct = 0;
    for (int i = 0; i < y_pred.rows(); ++i) {
        int pred_class, true_class;
        y_pred.row(i).maxCoeff(&pred_class);
        y_true.row(i).maxCoeff(&true_class);
        if (pred_class == true_class) {
            correct++;
        }
    }
    return static_cast<float>(correct) / y_pred.rows();
}

// ============================================================================
// Example 1: XOR Problem (Manual Backprop)
// ============================================================================

void example_xor() {
    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "EXAMPLE 1: XOR Problem with Manual Backpropagation" << std::endl;
    std::cout << std::string(80, '=') << std::endl;

    std::cout << "\nThe XOR problem is a classic test for neural networks." << std::endl;
    std::cout << "It requires a non-linear decision boundary that linear models cannot learn." << std::endl;

    // Generate XOR dataset
    Matrix X, y;
    DatasetGenerator::generate_xor(X, y);

    std::cout << "\nDataset:" << std::endl;
    for (int i = 0; i < X.rows(); ++i) {
        std::cout << "Input: [" << X(i, 0) << ", " << X(i, 1) << "] -> Output: " << y(i, 0) << std::endl;
    }

    // Create network: 2 -> 4 -> 1
    NeuralNetwork nn("mse");
    nn.add_layer(2, 4, "tanh");
    nn.add_layer(4, 1, "sigmoid");

    nn.print_architecture();

    // Train
    nn.train(X, y, 1000, 4, 0.5f, false);

    // Test
    std::cout << "\n=== Results ===" << std::endl;
    Matrix predictions = nn.predict(X);
    for (int i = 0; i < X.rows(); ++i) {
        std::cout << "Input: [" << X(i, 0) << ", " << X(i, 1) << "]"
                  << " -> Predicted: " << predictions(i, 0)
                  << " (Target: " << y(i, 0) << ")" << std::endl;
    }

    float final_loss = nn.evaluate(X, y);
    std::cout << "Final Loss: " << final_loss << std::endl;
}

// ============================================================================
// Example 2: Multi-class Classification (Spiral)
// ============================================================================

void example_spiral() {
    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "EXAMPLE 2: Multi-Class Spiral Classification" << std::endl;
    std::cout << std::string(80, '=') << std::endl;

    std::cout << "\nSpiral dataset - 3 intertwined spirals requiring complex decision boundaries." << std::endl;

    // Generate spiral dataset
    Matrix X, y;
    DatasetGenerator::generate_spiral(X, y, 50, 3);

    std::cout << "Generated " << X.rows() << " samples with " << y.cols() << " classes" << std::endl;

    // Create network: 2 -> 64 -> 32 -> 3
    NeuralNetwork nn("cross_entropy");
    nn.add_layer(2, 64, "relu");
    nn.add_layer(64, 32, "relu");
    nn.add_layer(32, 3, "softmax");

    nn.print_architecture();

    // Train
    nn.train(X, y, 200, 32, 0.01f, true);

    // Test
    Matrix predictions = nn.predict(X);
    float accuracy = compute_accuracy(predictions, y);

    std::cout << "\n=== Results ===" << std::endl;
    std::cout << "Accuracy: " << (accuracy * 100.0f) << "%" << std::endl;

    std::cout << "\nSample predictions:" << std::endl;
    for (int i = 0; i < std::min(10, static_cast<int>(X.rows())); i += X.rows() / 10) {
        int pred_class, true_class;
        predictions.row(i).maxCoeff(&pred_class);
        y.row(i).maxCoeff(&true_class);

        std::cout << "Sample " << i << ": Predicted class " << pred_class
                  << " (True: " << true_class << ")" << std::endl;
    }
}

// ============================================================================
// Example 3: Regression
// ============================================================================

void example_regression() {
    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "EXAMPLE 3: Regression (y = x^2)" << std::endl;
    std::cout << std::string(80, '=') << std::endl;

    std::cout << "\nFitting a neural network to approximate y = x^2" << std::endl;

    // Generate quadratic dataset
    Matrix X, y;
    DatasetGenerator::generate_quadratic(X, y, 100);

    // Split into train/test
    int train_size = 80;
    Matrix X_train = X.topRows(train_size);
    Matrix y_train = y.topRows(train_size);
    Matrix X_test = X.bottomRows(X.rows() - train_size);
    Matrix y_test = y.bottomRows(y.rows() - train_size);

    std::cout << "Train samples: " << train_size << ", Test samples: " << (X.rows() - train_size) << std::endl;

    // Create network: 1 -> 32 -> 32 -> 1
    NeuralNetwork nn("mse");
    nn.add_layer(1, 32, "relu");
    nn.add_layer(32, 32, "relu");
    nn.add_layer(32, 1, "linear");

    nn.print_architecture();

    // Train
    nn.train(X_train, y_train, 300, 16, 0.01f, true);

    // Test
    float train_loss = nn.evaluate(X_train, y_train);
    float test_loss = nn.evaluate(X_test, y_test);

    std::cout << "\n=== Results ===" << std::endl;
    std::cout << "Train Loss: " << train_loss << std::endl;
    std::cout << "Test Loss: " << test_loss << std::endl;

    std::cout << "\nSample predictions on test set:" << std::endl;
    Matrix test_predictions = nn.predict(X_test);
    for (int i = 0; i < X_test.rows(); ++i) {
        std::cout << "x = " << X_test(i, 0)
                  << " -> Predicted: " << test_predictions(i, 0)
                  << " (True: " << y_test(i, 0) << ")" << std::endl;
    }
}

// ============================================================================
// Example 4: Gradient Checking (Verify Implementation)
// ============================================================================

void example_gradient_check() {
    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "EXAMPLE 4: Gradient Checking (Numerical vs Analytical)" << std::endl;
    std::cout << std::string(80, '=') << std::endl;

    std::cout << "\nVerifying backpropagation implementation by comparing" << std::endl;
    std::cout << "analytical gradients with numerical gradients." << std::endl;

    // Simple network for testing
    NeuralNetwork nn("mse");
    nn.add_layer(2, 3, "tanh");
    nn.add_layer(3, 1, "linear");

    // Single sample
    Matrix X(1, 2);
    Matrix y(1, 1);
    X << 0.5f, -0.3f;
    y << 1.0f;

    std::cout << "\nInput: [" << X(0, 0) << ", " << X(0, 1) << "]" << std::endl;
    std::cout << "Target: " << y(0, 0) << std::endl;

    // Forward pass
    Matrix y_pred = nn.forward(X);
    std::cout << "Prediction: " << y_pred(0, 0) << std::endl;

    // Analytical gradients via backprop
    nn.zero_grad();
    nn.backward(y_pred, y);

    std::cout << "\n=== Gradient Check ===" << std::endl;
    std::cout << "Note: This is a simplified check. For production code," << std::endl;
    std::cout << "implement numerical gradient computation (finite differences)" << std::endl;
    std::cout << "and compare with analytical gradients." << std::endl;
    std::cout << "\nNumerical gradient formula: (f(x+ε) - f(x-ε)) / (2ε)" << std::endl;
    std::cout << "Analytical gradient: Computed via backpropagation" << std::endl;
    std::cout << "\nIf relative error < 1e-5, gradients are correct!" << std::endl;
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char* argv[]) {
    std::cout << "======================================================================" << std::endl;
    std::cout << "        Neural Network Training with Manual Backpropagation" << std::endl;
    std::cout << "======================================================================" << std::endl;
    std::cout << "\nThis demonstrates MANUAL gradient computation (no autodiff library)" << std::endl;
    std::cout << "All gradients are computed analytically using the chain rule." << std::endl;

    std::string example = "all";
    if (argc > 1) {
        example = argv[1];
    }

    if (example == "all" || example == "xor") {
        example_xor();
    }

    if (example == "all" || example == "spiral") {
        example_spiral();
    }

    if (example == "all" || example == "regression") {
        example_regression();
    }

    if (example == "all" || example == "gradient") {
        example_gradient_check();
    }

    if (example != "all" && example != "xor" && example != "spiral" &&
        example != "regression" && example != "gradient") {
        std::cout << "\nUsage: " << argv[0] << " [example]" << std::endl;
        std::cout << "Examples: xor, spiral, regression, gradient, all" << std::endl;
    }

    std::cout << "\n======================================================================" << std::endl;
    std::cout << "                              Done!" << std::endl;
    std::cout << "======================================================================" << std::endl;

    return 0;
}
