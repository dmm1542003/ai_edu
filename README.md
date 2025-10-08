# Educational LLM Implementations

A comprehensive collection of Large Language Model implementations in multiple programming languages and frameworks. This repository is designed for learning how LLMs work by providing clear, well-documented examples you can study, modify, and experiment with.

## 📚 Project Structure

```
local_llm/
├── python/                                # Python implementations
│   ├── 0_neural_network_basics/          # Neural network fundamentals (START HERE!)
│   ├── 1_full_transformer_pytorch/       # Complete transformer from scratch (PyTorch)
│   ├── 2_full_transformer_tensorflow/    # Complete transformer (TensorFlow/Keras)
│   ├── 3_minimal_nanogpt_pytorch/        # Simplified nano-GPT style (PyTorch)
│   ├── 4_minimal_nanogpt_numpy/          # Pure NumPy implementation (educational)
│   ├── 5_fine_tuning_example/            # Fine-tuning pre-trained models
│   └── visualization_tools/              # Attention & training visualizers
├── cpp/                                   # C++ implementations
│   ├── transformer_from_scratch/         # Full C++ transformer with training
│   └── transformer_inference/            # Optimized inference engine
├── java/                                  # Java implementations
│   └── transformer_implementation/       # Java transformer with ND4J (Android-ready)
├── docs/                                  # Comprehensive documentation
│   ├── neural_networks_fundamentals.md   # NN basics (perceptron to deep learning)
│   ├── deep_neural_networks.md           # Deep learning techniques
│   ├── transformer_architecture.md       # Complete transformer guide
│   ├── attention_explained.md            # Deep dive into attention
│   └── training_guide.md                 # Training best practices
├── VALIDATION.md                          # Testing and validation guide
└── README.md                              # This file
```

## 🎯 Learning Paths

### Complete Beginner Path (Recommended)
1. **Foundations** - `python/0_neural_network_basics/` - Understand neural networks from scratch
2. **Documentation** - `docs/neural_networks_fundamentals.md` - Learn the theory
3. **Deep Learning** - `docs/deep_neural_networks.md` - Modern deep learning techniques
4. **Simple Transformer** - `python/3_minimal_nanogpt_pytorch/` - Your first transformer
5. **Understand Attention** - `docs/attention_explained.md` - The core mechanism
6. **Full Implementation** - `python/1_full_transformer_pytorch/` - Complete system

### Quick Start Path (Some ML experience)
1. Start with `python/3_minimal_nanogpt_pytorch/` - Simplest transformer example
2. Study `python/4_minimal_nanogpt_numpy/` - See raw math operations
3. Read `docs/attention_explained.md` - Understand the core mechanism
4. Use `python/visualization_tools/` - Visualize attention patterns

### Advanced Path
1. Study `docs/transformer_architecture.md` - Complete architecture guide
2. Compare all implementations across languages (Python, C++, Java)
3. Experiment with `python/1_full_transformer_pytorch/` - Modify architectures
4. Explore C++ implementations for production deployment
5. Try Java implementation for Android/Enterprise integration
6. Read `docs/training_guide.md` - Master training techniques

## 🚀 Quick Start

### Python (PyTorch - Recommended for Learning)
```bash
cd python/1_full_transformer_pytorch
pip install -r requirements.txt
python train.py
python generate.py --prompt "Once upon a time"
```

### Python (NumPy - Pure Math)
```bash
cd python/4_minimal_nanogpt_numpy
pip install numpy
python transformer.py
```

### C++ (High Performance)
```bash
cd cpp/transformer_from_scratch
mkdir build && cd build
cmake ..
make
./transformer_train
```

### Java (Enterprise/Android)
```bash
cd java/transformer_implementation
mvn clean install
java -jar target/llm-transformer.jar
```

## 📖 What You'll Learn

### Neural Network Fundamentals
- **Perceptrons & Multi-Layer Networks**: Building blocks of deep learning
- **Activation Functions**: ReLU, Sigmoid, Tanh, GELU
- **Backpropagation**: The algorithm that makes learning possible
- **Gradient Descent & Optimization**: SGD, Momentum, Adam
- **Regularization**: Dropout, batch normalization, weight decay
- **Deep Learning Techniques**: Residual connections, learning rate scheduling

### Transformer Core Concepts
- **Tokenization**: Converting text to numbers
- **Embeddings**: Dense vector representations
- **Self-Attention**: How models "focus" on relevant parts
- **Multi-Head Attention**: Parallel attention mechanisms
- **Feed-Forward Networks**: Position-wise transformations
- **Positional Encoding**: Sequence order information
- **Layer Normalization**: Stabilizing training
- **Autoregressive Generation**: Predicting next tokens

### Implementation Details
- Building neural networks from scratch (NumPy only!)
- Complete transformer implementations (PyTorch, TensorFlow, C++, Java)
- Training loops and optimization algorithms
- Text generation strategies (temperature, top-k, top-p, beam search)
- Attention pattern visualization
- Training curve analysis
- Memory optimization techniques
- Cross-platform deployment (CPU, GPU, mobile)

## 🛠️ Requirements

### Python
- Python 3.8+
- PyTorch 2.0+ or TensorFlow 2.x
- NumPy, matplotlib (for visualizations)

### C++
- C++17 compatible compiler (GCC 9+, Clang 10+, MSVC 2019+)
- CMake 3.15+
- Eigen3 (linear algebra library)

### Java
- Java 11+
- Maven 3.6+
- ND4J (N-dimensional arrays for Java)

## 📊 Model Sizes

All implementations include multiple size configurations:

| Size | Layers | Hidden Dim | Heads | Parameters | Training Time (CPU) |
|------|--------|------------|-------|------------|---------------------|
| Nano | 2      | 128        | 4     | ~500K      | ~10 minutes         |
| Tiny | 4      | 256        | 8     | ~3M        | ~1 hour             |
| Small| 6      | 512        | 8     | ~15M       | ~6 hours            |
| Medium| 12    | 768        | 12    | ~85M       | ~24 hours (GPU rec.)|

## 🎓 Educational Features

Each implementation includes:
- **Extensive comments** explaining every component
- **Step-by-step guides** in each directory
- **Visualization tools** to see attention patterns
- **Unit tests** to verify correctness
- **Training logs** to track progress
- **Sample datasets** to get started quickly

## 📚 Included Datasets

- **Shakespeare**: Character-level language modeling
- **TinyStories**: Simple story generation
- **WikiText-2**: Word-level modeling
- **Custom dataset loader**: Use your own text files

## 🔬 Experiments You Can Try

1. **Architecture Modifications**
   - Change number of layers/heads
   - Add dropout for regularization
   - Implement different attention variants (sparse, local, etc.)

2. **Training Improvements**
   - Learning rate schedules
   - Different optimizers (Adam, AdamW, SGD)
   - Gradient clipping
   - Mixed precision training

3. **Generation Techniques**
   - Temperature sampling
   - Top-k and top-p (nucleus) sampling
   - Beam search
   - Repetition penalties

4. **Fine-Tuning Tasks**
   - Text completion
   - Sentiment classification
   - Question answering
   - Custom domain adaptation

## 🤝 Contributing

This is an educational project! Feel free to:
- Add new implementations
- Improve documentation
- Fix bugs
- Add visualizations
- Share your experiments

## 📖 Additional Resources

### Recommended Reading
1. "Attention Is All You Need" (Vaswani et al., 2017)
2. "Language Models are Unsupervised Multitask Learners" (GPT-2 paper)
3. "The Illustrated Transformer" (Jay Alammar's blog)
4. "Let's build GPT" (Andrej Karpathy's tutorial)

### Online Courses
- Stanford CS224N (NLP with Deep Learning)
- Fast.ai (Practical Deep Learning)
- DeepLearning.AI (NLP Specialization)

## ⚠️ Important Notes

- These are **educational implementations** focused on clarity over performance
- Not optimized for production use
- Start with small models on CPU before scaling up
- GPU recommended for models >15M parameters
- Training large models requires significant compute resources

## 📄 License

MIT License - Free for educational and commercial use

## 🙏 Acknowledgments

Inspired by:
- Andrej Karpathy's nanoGPT
- The original Transformer paper
- PyTorch and TensorFlow communities
- Open source LLM projects

---

**Start your journey**: Pick an implementation, read the code, run it, break it, fix it, and build your own! 🚀
