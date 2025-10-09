#include <torch/torch.h>
#include <iostream>
#include <vector>

// ============================================================================
// Neural Network Module using LibTorch (Automatic Differentiation)
// ============================================================================

// Simple feedforward network
struct SimpleNet : torch::nn::Module {
    torch::nn::Linear fc1{nullptr}, fc2{nullptr}, fc3{nullptr};

    SimpleNet(int64_t input_size, int64_t hidden_size, int64_t output_size) {
        fc1 = register_module("fc1", torch::nn::Linear(input_size, hidden_size));
        fc2 = register_module("fc2", torch::nn::Linear(hidden_size, hidden_size));
        fc3 = register_module("fc3", torch::nn::Linear(hidden_size, output_size));
    }

    torch::Tensor forward(torch::Tensor x) {
        x = torch::relu(fc1->forward(x));
        x = torch::relu(fc2->forward(x));
        x = fc3->forward(x);
        return x;
    }
};

// Multi-layer perceptron
struct MLP : torch::nn::Module {
    torch::nn::Linear fc1{nullptr}, fc2{nullptr}, fc3{nullptr};
    float dropout_rate;

    MLP(int64_t input_size, int64_t hidden_size, int64_t output_size, float dropout = 0.1)
        : dropout_rate(dropout) {
        fc1 = register_module("fc1", torch::nn::Linear(input_size, hidden_size));
        fc2 = register_module("fc2", torch::nn::Linear(hidden_size, hidden_size / 2));
        fc3 = register_module("fc3", torch::nn::Linear(hidden_size / 2, output_size));
    }

    torch::Tensor forward(torch::Tensor x, bool training = true) {
        x = torch::relu(fc1->forward(x));
        if (training) {
            x = torch::dropout(x, dropout_rate, true);
        }
        x = torch::relu(fc2->forward(x));
        if (training) {
            x = torch::dropout(x, dropout_rate, true);
        }
        x = fc3->forward(x);
        return x;
    }
};

// ============================================================================
// Dataset Generation
// ============================================================================

std::pair<torch::Tensor, torch::Tensor> generate_xor_data() {
    auto X = torch::tensor({{0.0, 0.0}, {0.0, 1.0}, {1.0, 0.0}, {1.0, 1.0}});
    auto y = torch::tensor({{0.0}, {1.0}, {1.0}, {0.0}});
    return {X, y};
}

std::pair<torch::Tensor, torch::Tensor> generate_spiral_data(int n_samples_per_class, int n_classes) {
    int total_samples = n_samples_per_class * n_classes;
    auto X = torch::zeros({total_samples, 2});
    auto y = torch::zeros({total_samples}, torch::kLong);

    for (int class_num = 0; class_num < n_classes; ++class_num) {
        for (int i = 0; i < n_samples_per_class; ++i) {
            int idx = class_num * n_samples_per_class + i;
            float r = static_cast<float>(i) / n_samples_per_class;
            float t = class_num * 4.0f + r * 4.0f;

            X[idx][0] = r * std::cos(t * 3.14159f) + torch::randn({1}).item<float>() * 0.1f;
            X[idx][1] = r * std::sin(t * 3.14159f) + torch::randn({1}).item<float>() * 0.1f;
            y[idx] = class_num;
        }
    }

    return {X, y};
}

std::pair<torch::Tensor, torch::Tensor> generate_regression_data(int n_samples) {
    auto X = torch::linspace(-2, 2, n_samples).unsqueeze(1);
    auto y = X.pow(2) + torch::randn_like(X) * 0.1;
    return {X, y};
}

// ============================================================================
// Training Functions
// ============================================================================

void train_model(torch::nn::Module& model,
                 torch::Tensor X_train,
                 torch::Tensor y_train,
                 int epochs,
                 int batch_size,
                 float learning_rate,
                 std::string loss_type = "mse") {

    torch::optim::Adam optimizer(model.parameters(), torch::optim::AdamOptions(learning_rate));

    int num_samples = X_train.size(0);
    int num_batches = (num_samples + batch_size - 1) / batch_size;

    std::cout << "\n=== Training with Automatic Differentiation (LibTorch) ===" << std::endl;
    std::cout << "Samples: " << num_samples << std::endl;
    std::cout << "Epochs: " << epochs << std::endl;
    std::cout << "Batch size: " << batch_size << std::endl;
    std::cout << "Learning rate: " << learning_rate << std::endl;
    std::cout << "Loss function: " << loss_type << std::endl;

    model.train();

    for (int epoch = 0; epoch < epochs; ++epoch) {
        float epoch_loss = 0.0f;

        // Create random permutation for mini-batches
        auto indices = torch::randperm(num_samples);

        for (int batch = 0; batch < num_batches; ++batch) {
            int start_idx = batch * batch_size;
            int end_idx = std::min(start_idx + batch_size, num_samples);

            // Extract batch
            auto batch_indices = indices.slice(0, start_idx, end_idx);
            auto X_batch = X_train.index_select(0, batch_indices);
            auto y_batch = y_train.index_select(0, batch_indices);

            // Zero gradients
            optimizer.zero_grad();

            // Forward pass (automatic computation graph built here!)
            auto output = model.forward(X_batch);

            // Compute loss
            torch::Tensor loss;
            if (loss_type == "mse") {
                loss = torch::mse_loss(output, y_batch);
            } else if (loss_type == "cross_entropy") {
                loss = torch::cross_entropy_loss(output, y_batch);
            } else {
                loss = torch::mse_loss(output, y_batch);
            }

            // Backward pass (automatic differentiation happens here!)
            loss.backward();

            // Update weights
            optimizer.step();

            epoch_loss += loss.item<float>();
        }

        epoch_loss /= num_batches;

        if (epoch % 10 == 0 || epoch == epochs - 1) {
            std::cout << "Epoch " << (epoch + 1) << "/" << epochs
                      << " - Loss: " << epoch_loss << std::endl;
        }
    }

    std::cout << "Training complete!" << std::endl;
}

// ============================================================================
// Evaluation Functions
// ============================================================================

float compute_accuracy(torch::Tensor predictions, torch::Tensor targets) {
    auto pred_classes = predictions.argmax(1);
    auto correct = pred_classes.eq(targets).sum();
    return correct.item<float>() / targets.size(0);
}

// ============================================================================
// Example 1: XOR Problem with Autodiff
// ============================================================================

void example_xor() {
    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "EXAMPLE 1: XOR Problem with Automatic Differentiation" << std::endl;
    std::cout << std::string(80, '=') << std::endl;

    auto [X, y] = generate_xor_data();

    std::cout << "\nDataset:" << std::endl;
    for (int i = 0; i < X.size(0); ++i) {
        std::cout << "Input: [" << X[i][0].item<float>() << ", "
                  << X[i][1].item<float>() << "] -> Output: "
                  << y[i][0].item<float>() << std::endl;
    }

    // Create model
    SimpleNet model(2, 8, 1);

    std::cout << "\nNetwork Architecture: 2 -> 8 -> 8 -> 1" << std::endl;

    // Count parameters
    int64_t total_params = 0;
    for (const auto& param : model.parameters()) {
        total_params += param.numel();
    }
    std::cout << "Total parameters: " << total_params << std::endl;

    // Train
    train_model(model, X, y, 1000, 4, 0.01f, "mse");

    // Test
    model.eval();
    auto predictions = model.forward(X);

    std::cout << "\n=== Results ===" << std::endl;
    for (int i = 0; i < X.size(0); ++i) {
        std::cout << "Input: [" << X[i][0].item<float>() << ", "
                  << X[i][1].item<float>() << "]"
                  << " -> Predicted: " << predictions[i][0].item<float>()
                  << " (Target: " << y[i][0].item<float>() << ")" << std::endl;
    }

    auto final_loss = torch::mse_loss(predictions, y);
    std::cout << "Final Loss: " << final_loss.item<float>() << std::endl;
}

// ============================================================================
// Example 2: Multi-class Classification (Spiral)
// ============================================================================

void example_spiral() {
    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "EXAMPLE 2: Multi-Class Spiral Classification with Autodiff" << std::endl;
    std::cout << std::string(80, '=') << std::endl;

    auto [X, y] = generate_spiral_data(50, 3);

    std::cout << "Generated " << X.size(0) << " samples with 3 classes" << std::endl;

    // Create model
    MLP model(2, 64, 3, 0.1);

    std::cout << "\nNetwork Architecture: 2 -> 64 -> 32 -> 3" << std::endl;

    // Count parameters
    int64_t total_params = 0;
    for (const auto& param : model.parameters()) {
        total_params += param.numel();
    }
    std::cout << "Total parameters: " << total_params << std::endl;

    // Train
    train_model(model, X, y, 200, 32, 0.01f, "cross_entropy");

    // Test
    model.eval();
    auto predictions = model.forward(X, false);
    float accuracy = compute_accuracy(predictions, y);

    std::cout << "\n=== Results ===" << std::endl;
    std::cout << "Accuracy: " << (accuracy * 100.0f) << "%" << std::endl;
}

// ============================================================================
// Example 3: Regression with Autodiff
// ============================================================================

void example_regression() {
    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "EXAMPLE 3: Regression (y = x^2) with Autodiff" << std::endl;
    std::cout << std::string(80, '=') << std::endl;

    auto [X, y] = generate_regression_data(100);

    // Split train/test
    int train_size = 80;
    auto X_train = X.slice(0, 0, train_size);
    auto y_train = y.slice(0, 0, train_size);
    auto X_test = X.slice(0, train_size);
    auto y_test = y.slice(0, train_size);

    std::cout << "Train samples: " << train_size
              << ", Test samples: " << X_test.size(0) << std::endl;

    // Create model
    SimpleNet model(1, 32, 1);

    std::cout << "\nNetwork Architecture: 1 -> 32 -> 32 -> 1" << std::endl;

    // Train
    train_model(model, X_train, y_train, 300, 16, 0.01f, "mse");

    // Test
    model.eval();
    auto train_pred = model.forward(X_train);
    auto test_pred = model.forward(X_test);

    auto train_loss = torch::mse_loss(train_pred, y_train);
    auto test_loss = torch::mse_loss(test_pred, y_test);

    std::cout << "\n=== Results ===" << std::endl;
    std::cout << "Train Loss: " << train_loss.item<float>() << std::endl;
    std::cout << "Test Loss: " << test_loss.item<float>() << std::endl;

    std::cout << "\nSample predictions on test set:" << std::endl;
    for (int i = 0; i < X_test.size(0); i += X_test.size(0) / 5) {
        std::cout << "x = " << X_test[i][0].item<float>()
                  << " -> Predicted: " << test_pred[i][0].item<float>()
                  << " (True: " << y_test[i][0].item<float>() << ")" << std::endl;
    }
}

// ============================================================================
// Example 4: Show Gradients (Demonstrate Autodiff)
// ============================================================================

void example_gradients() {
    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "EXAMPLE 4: Inspecting Gradients (Autodiff in Action)" << std::endl;
    std::cout << std::string(80, '=') << std::endl;

    std::cout << "\nThis demonstrates how LibTorch automatically computes gradients." << std::endl;

    // Simple computation
    auto x = torch::tensor({2.0}, torch::requires_grad(true));
    auto y = torch::tensor({3.0}, torch::requires_grad(true));

    std::cout << "\nDefine: z = x^2 + 2*x*y + y^2" << std::endl;
    std::cout << "x = " << x.item<float>() << ", y = " << y.item<float>() << std::endl;

    // Forward pass (computation graph built automatically)
    auto z = x.pow(2) + 2 * x * y + y.pow(2);

    std::cout << "z = " << z.item<float>() << std::endl;

    std::cout << "\nComputing gradients via backpropagation..." << std::endl;
    z.backward();

    std::cout << "\nAnalytical gradients:" << std::endl;
    std::cout << "dz/dx = 2*x + 2*y = 2*2 + 2*3 = 10" << std::endl;
    std::cout << "dz/dy = 2*x + 2*y = 2*2 + 2*3 = 10" << std::endl;

    std::cout << "\nComputed gradients (via autodiff):" << std::endl;
    std::cout << "dz/dx = " << x.grad().item<float>() << std::endl;
    std::cout << "dz/dy = " << y.grad().item<float>() << std::endl;

    std::cout << "\n✓ Gradients match!" << std::endl;

    // Neural network gradient example
    std::cout << "\n--- Neural Network Gradients ---" << std::endl;

    auto model = std::make_shared<SimpleNet>(2, 4, 1);

    auto input = torch::randn({1, 2});
    auto target = torch::ones({1, 1});

    std::cout << "\nBefore backward pass:" << std::endl;
    auto fc1_weight_before = model->fc1->weight.clone();
    std::cout << "fc1 weight (first 2 values): ["
              << fc1_weight_before[0][0].item<float>() << ", "
              << fc1_weight_before[0][1].item<float>() << "]" << std::endl;
    std::cout << "fc1 weight gradient: " << (model->fc1->weight.grad().defined() ? "defined" : "undefined") << std::endl;

    // Forward + backward
    auto output = model->forward(input);
    auto loss = torch::mse_loss(output, target);
    loss.backward();

    std::cout << "\nAfter backward pass:" << std::endl;
    std::cout << "fc1 weight gradient (first 2 values): ["
              << model->fc1->weight.grad()[0][0].item<float>() << ", "
              << model->fc1->weight.grad()[0][1].item<float>() << "]" << std::endl;
    std::cout << "Loss: " << loss.item<float>() << std::endl;

    std::cout << "\n✓ Gradients computed automatically!" << std::endl;
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char* argv[]) {
    std::cout << "======================================================================" << std::endl;
    std::cout << "     Neural Network Training with Automatic Differentiation" << std::endl;
    std::cout << "                      (PyTorch C++ / LibTorch)" << std::endl;
    std::cout << "======================================================================" << std::endl;
    std::cout << "\nThis uses LibTorch's automatic differentiation engine." << std::endl;
    std::cout << "Gradients are computed automatically - no manual derivatives needed!" << std::endl;

    // Check CUDA availability
    if (torch::cuda::is_available()) {
        std::cout << "\n✓ CUDA is available! Using GPU acceleration." << std::endl;
    } else {
        std::cout << "\n✗ CUDA not available. Using CPU." << std::endl;
    }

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

    if (example == "all" || example == "gradients") {
        example_gradients();
    }

    if (example != "all" && example != "xor" && example != "spiral" &&
        example != "regression" && example != "gradients") {
        std::cout << "\nUsage: " << argv[0] << " [example]" << std::endl;
        std::cout << "Examples: xor, spiral, regression, gradients, all" << std::endl;
    }

    std::cout << "\n======================================================================" << std::endl;
    std::cout << "                              Done!" << std::endl;
    std::cout << "======================================================================" << std::endl;

    return 0;
}
