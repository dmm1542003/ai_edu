/**
 * Example usage of C++ Transformer
 * ==================================
 *
 * This demonstrates:
 * 1. Creating a transformer model
 * 2. Training on small text (toy example)
 * 3. Generating text
 *
 * For real use: Load weights from PyTorch-trained models
 */

#include "transformer.h"
#include <iostream>
#include <string>
#include <set>
#include <algorithm>

void simple_example() {
    std::cout << "C++ Transformer Inference Example\n";
    std::cout << "==================================\n\n";

    // Simple text for demonstration
    std::string text = "Hello world! This is a test. Hello again!";

    // Build character vocabulary
    std::set<char> char_set(text.begin(), text.end());
    std::vector<char> chars(char_set.begin(), char_set.end());
    std::sort(chars.begin(), chars.end());

    int vocab_size = chars.size();
    std::cout << "Vocabulary size: " << vocab_size << "\n";
    std::cout << "Characters: ";
    for (char c : chars) {
        std::cout << c;
    }
    std::cout << "\n\n";

    // Create model
    TransformerLM model(vocab_size, 32, 2, 64);  // Small model

    // Setup tokenizer
    for (size_t i = 0; i < chars.size(); ++i) {
        model.char_to_idx[chars[i]] = i;
        model.idx_to_char[i] = chars[i];
    }

    std::cout << "Model created with:\n";
    std::cout << "  vocab_size: " << vocab_size << "\n";
    std::cout << "  d_model: 32\n";
    std::cout << "  num_layers: 2\n";
    std::cout << "  max_len: 64\n\n";

    // Test forward pass
    std::vector<int> test_input = {0, 1, 2, 3, 4};
    Matrix logits = model.forward(test_input);

    std::cout << "Forward pass test:\n";
    std::cout << "  Input shape: (" << test_input.size() << ",)\n";
    std::cout << "  Output shape: (" << logits.rows() << ", " << logits.cols() << ")\n\n";

    // Generate text (will be random since not trained!)
    std::cout << "Generating sample text (random, since not trained):\n";
    std::string prompt = "H";
    std::string generated = model.generate(prompt, 50, 1.0f);
    std::cout << generated << "\n\n";

    std::cout << "Note: For meaningful generation, load weights from trained model!\n";
    std::cout << "This example demonstrates the inference API.\n\n";

    // Save tokenizer
    model.save_tokenizer("tokenizer.txt");
    std::cout << "Tokenizer saved to tokenizer.txt\n";
}

void interactive_generation(TransformerLM& model) {
    std::cout << "\nInteractive Generation Mode\n";
    std::cout << "==========================\n";
    std::cout << "Type 'quit' to exit\n\n";

    std::string input;
    while (true) {
        std::cout << "Prompt: ";
        std::getline(std::cin, input);

        if (input == "quit" || input == "exit") {
            break;
        }

        if (input.empty()) {
            continue;
        }

        std::cout << "\nGenerating...\n";
        std::string output = model.generate(input, 100, 0.8f);
        std::cout << output << "\n\n";
        std::cout << "---\n";
    }

    std::cout << "Goodbye!\n";
}

int main(int argc, char* argv[]) {
    try {
        simple_example();

        std::cout << "\n" << std::string(50, '=') << "\n";
        std::cout << "Integration Example\n";
        std::cout << std::string(50, '=') << "\n\n";

        std::cout << "To use in your C++ application:\n\n";
        std::cout << R"(
#include "transformer.h"

// Create or load model
TransformerLM model(vocab_size, d_model, num_layers);
model.load_tokenizer("tokenizer.txt");

// Generate text
std::string output = model.generate("Your prompt", 100, 0.8f);
std::cout << output;
        )" << "\n";

        std::cout << "\nFor production use:\n";
        std::cout << "1. Train model in PyTorch/TensorFlow\n";
        std::cout << "2. Export weights to binary format\n";
        std::cout << "3. Load weights in C++ for inference\n";
        std::cout << "4. Deploy with optimized C++ inference!\n";

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
