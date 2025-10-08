#include "transformer.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <map>
#include <algorithm>
#include <chrono>

// ============================================================================
// Simple Character-Level Tokenizer
// ============================================================================

class CharTokenizer {
private:
    std::map<char, int> char_to_id;
    std::map<int, char> id_to_char;
    int vocab_size;

public:
    CharTokenizer() : vocab_size(0) {}

    void build_vocab(const std::string& text) {
        // Build character vocabulary
        std::set<char> unique_chars(text.begin(), text.end());

        int id = 0;
        for (char c : unique_chars) {
            char_to_id[c] = id;
            id_to_char[id] = c;
            ++id;
        }

        vocab_size = id;
        std::cout << "Built vocabulary with " << vocab_size << " characters" << std::endl;
    }

    std::vector<int> encode(const std::string& text) const {
        std::vector<int> ids;
        for (char c : text) {
            auto it = char_to_id.find(c);
            if (it != char_to_id.end()) {
                ids.push_back(it->second);
            }
        }
        return ids;
    }

    std::string decode(const std::vector<int>& ids) const {
        std::string text;
        for (int id : ids) {
            auto it = id_to_char.find(id);
            if (it != id_to_char.end()) {
                text += it->second;
            }
        }
        return text;
    }

    int get_vocab_size() const { return vocab_size; }

    void save(const std::string& filepath) {
        std::ofstream file(filepath);
        for (const auto& pair : char_to_id) {
            file << pair.first << " " << pair.second << "\n";
        }
        file.close();
    }

    void load(const std::string& filepath) {
        std::ifstream file(filepath);
        char c;
        int id;
        while (file >> c >> id) {
            char_to_id[c] = id;
            id_to_char[id] = c;
        }
        vocab_size = char_to_id.size();
        file.close();
    }
};

// ============================================================================
// Dataset
// ============================================================================

class TextDataset {
private:
    std::vector<int> data;
    int block_size;

public:
    TextDataset(const std::vector<int>& data_, int block_size_)
        : data(data_), block_size(block_size_) {}

    size_t size() const {
        return data.size() > block_size ? data.size() - block_size : 0;
    }

    void get_batch(size_t idx, std::vector<int>& x, std::vector<int>& y) {
        x.clear();
        y.clear();

        for (int i = 0; i < block_size; ++i) {
            x.push_back(data[idx + i]);
            y.push_back(data[idx + i + 1]);
        }
    }
};

// ============================================================================
// Training Function (Simplified)
// ============================================================================

void train_model(TransformerLM& model, TextDataset& dataset,
                 int num_epochs, int batch_size) {
    std::cout << "\n=== Starting Training ===" << std::endl;

    for (int epoch = 0; epoch < num_epochs; ++epoch) {
        auto epoch_start = std::chrono::high_resolution_clock::now();

        float total_loss = 0.0f;
        int num_batches = 0;

        // Simple sequential training (no batching for simplicity)
        size_t dataset_size = dataset.size();
        int step = std::max(1, static_cast<int>(dataset_size / 100));  // Sample 100 points per epoch

        for (size_t i = 0; i < dataset_size; i += step) {
            std::vector<int> x, y;
            dataset.get_batch(i, x, y);

            // Forward pass
            float loss = model.compute_loss(x, y);
            total_loss += loss;
            ++num_batches;

            // Note: Actual training would do backward pass and update weights here
            // This is a forward-only demo due to complexity of implementing
            // backpropagation in C++ without autodiff framework
        }

        auto epoch_end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
            epoch_end - epoch_start).count();

        float avg_loss = total_loss / num_batches;
        float perplexity = std::exp(avg_loss);

        std::cout << "Epoch " << (epoch + 1) << "/" << num_epochs
                  << " - Loss: " << avg_loss
                  << " - Perplexity: " << perplexity
                  << " - Time: " << duration << "ms" << std::endl;

        // Generate sample
        if ((epoch + 1) % 10 == 0) {
            std::cout << "\nSample generation:" << std::endl;
            // Generate sample text here
        }
    }

    std::cout << "\nTraining complete!" << std::endl;
}

// ============================================================================
// Main Function
// ============================================================================

int main(int argc, char* argv[]) {
    std::cout << "=== Transformer Language Model - C++ Implementation ===" << std::endl;
    std::cout << "Educational implementation for learning purposes\n" << std::endl;

    // Configuration
    struct Config {
        std::string mode = "demo";
        std::string data_file = "data.txt";
        int d_model = 128;
        int num_layers = 2;
        int num_heads = 4;
        int d_ff = 512;
        int block_size = 64;
        int max_len = 256;
        int num_epochs = 10;
        int batch_size = 32;
    } config;

    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) {
            config.mode = argv[++i];
        } else if (arg == "--data" && i + 1 < argc) {
            config.data_file = argv[++i];
        } else if (arg == "--d_model" && i + 1 < argc) {
            config.d_model = std::stoi(argv[++i]);
        } else if (arg == "--layers" && i + 1 < argc) {
            config.num_layers = std::stoi(argv[++i]);
        } else if (arg == "--heads" && i + 1 < argc) {
            config.num_heads = std::stoi(argv[++i]);
        } else if (arg == "--epochs" && i + 1 < argc) {
            config.num_epochs = std::stoi(argv[++i]);
        } else if (arg == "--help") {
            std::cout << "Usage: " << argv[0] << " [options]\n"
                      << "Options:\n"
                      << "  --mode <demo|train|generate>  Mode to run (default: demo)\n"
                      << "  --data <file>                 Training data file (default: data.txt)\n"
                      << "  --d_model <int>               Model dimension (default: 128)\n"
                      << "  --layers <int>                Number of layers (default: 2)\n"
                      << "  --heads <int>                 Number of attention heads (default: 4)\n"
                      << "  --epochs <int>                Training epochs (default: 10)\n"
                      << "  --help                        Show this help message\n"
                      << std::endl;
            return 0;
        }
    }

    if (config.mode == "demo") {
        // ====================================================================
        // DEMO MODE: Show forward pass
        // ====================================================================
        std::cout << "\n=== DEMO MODE ===" << std::endl;
        std::cout << "Running forward pass demonstration\n" << std::endl;

        // Create a small vocabulary
        std::string sample_text = "Hello, World! This is a transformer model.";
        CharTokenizer tokenizer;
        tokenizer.build_vocab(sample_text);

        // Create model
        int vocab_size = tokenizer.get_vocab_size();
        TransformerLM model(vocab_size, config.d_model, config.num_layers,
                           config.num_heads, config.d_ff, config.max_len);

        model.print_info();

        // Encode text
        std::vector<int> input_ids = tokenizer.encode("Hello");
        std::cout << "\nInput: \"Hello\"" << std::endl;
        std::cout << "Encoded as: [";
        for (size_t i = 0; i < input_ids.size(); ++i) {
            std::cout << input_ids[i];
            if (i < input_ids.size() - 1) std::cout << ", ";
        }
        std::cout << "]" << std::endl;

        // Forward pass
        std::cout << "\nRunning forward pass..." << std::endl;
        Matrix logits = model.forward(input_ids);
        std::cout << "Output logits shape: [" << logits.rows() << ", " << logits.cols() << "]" << std::endl;

        // Generate text
        std::cout << "\nGenerating text (10 tokens)..." << std::endl;
        std::vector<int> prompt = tokenizer.encode("He");
        std::vector<int> generated = model.generate(prompt, 10, 1.0f);
        std::string generated_text = tokenizer.decode(generated);
        std::cout << "Generated: \"" << generated_text << "\"" << std::endl;

        std::cout << "\nNote: This is untrained output (random initialization)" << std::endl;

    } else if (config.mode == "train") {
        // ====================================================================
        // TRAINING MODE
        // ====================================================================
        std::cout << "\n=== TRAINING MODE ===" << std::endl;

        // Load training data
        std::ifstream file(config.data_file);
        if (!file.is_open()) {
            std::cerr << "Error: Could not open data file: " << config.data_file << std::endl;
            std::cerr << "Please provide a text file with --data option" << std::endl;
            return 1;
        }

        std::stringstream buffer;
        buffer << file.rdbuf();
        std::string text = buffer.str();
        file.close();

        std::cout << "Loaded " << text.size() << " characters from " << config.data_file << std::endl;

        // Build tokenizer
        CharTokenizer tokenizer;
        tokenizer.build_vocab(text);

        // Encode data
        std::vector<int> data = tokenizer.encode(text);
        std::cout << "Encoded to " << data.size() << " tokens" << std::endl;

        // Create dataset
        TextDataset dataset(data, config.block_size);
        std::cout << "Dataset size: " << dataset.size() << " examples" << std::endl;

        // Create model
        int vocab_size = tokenizer.get_vocab_size();
        TransformerLM model(vocab_size, config.d_model, config.num_layers,
                           config.num_heads, config.d_ff, config.max_len);

        model.print_info();

        // Train model
        train_model(model, dataset, config.num_epochs, config.batch_size);

        // Save model
        model.save("model.bin");
        tokenizer.save("tokenizer.txt");

    } else if (config.mode == "generate") {
        // ====================================================================
        // GENERATION MODE
        // ====================================================================
        std::cout << "\n=== GENERATION MODE ===" << std::endl;
        std::cout << "Note: Loading pre-trained models not fully implemented" << std::endl;
        std::cout << "This would load model.bin and tokenizer.txt and generate text" << std::endl;

    } else {
        std::cerr << "Unknown mode: " << config.mode << std::endl;
        std::cerr << "Use --help for usage information" << std::endl;
        return 1;
    }

    std::cout << "\n=== Done ===" << std::endl;
    return 0;
}
