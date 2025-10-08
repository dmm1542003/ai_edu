# Java Transformer Implementation

Educational transformer language model implementation in Java using ND4J (N-Dimensional Arrays for Java). Designed for learning transformer architecture and potential deployment in JVM-based applications or Android.

## 🎯 Features

- ✅ Pure Java implementation
- ✅ ND4J for matrix operations (Java's NumPy equivalent)
- ✅ Character-level tokenization
- ✅ Forward pass with positional encoding
- ✅ Text generation with temperature sampling
- ✅ Maven build system
- ✅ Cross-platform (Windows, Linux, macOS)
- ✅ Android-compatible architecture

## 🚀 Quick Start

### Prerequisites

```bash
# Java 11 or higher
java -version

# Maven 3.6 or higher
mvn -version
```

### Build

```bash
cd java/transformer_implementation

# Compile and package
mvn clean package

# This creates two JARs:
# - transformer-implementation-1.0-SNAPSHOT.jar (without dependencies)
# - transformer-implementation-1.0-SNAPSHOT-jar-with-dependencies.jar (fat JAR)
```

### Run Demo

```bash
# Run with Maven
mvn exec:java -Dexec.mainClass="com.llm.transformer.Main" -Dexec.args="--mode demo"

# Or run JAR directly
java -jar target/transformer-implementation-1.0-SNAPSHOT-jar-with-dependencies.jar --mode demo
```

## 📚 Usage

### Command Line Interface

```bash
java -jar transformer-implementation.jar [options]

Options:
  --mode <demo|train|generate>  Mode to run (default: demo)
  --data <file>                 Training data file
  --d_model <int>               Model dimension (default: 128)
  --layers <int>                Number of layers (default: 2)
  --heads <int>                 Number of attention heads (default: 4)
  --epochs <int>                Training epochs (default: 10)
  --help                        Show help message
```

### Demo Mode

```bash
# Run built-in demo
java -jar transformer-implementation.jar --mode demo
```

Demonstrates:
- Model initialization
- Forward pass
- Text generation

### Training Mode

```bash
# Train on custom data
echo "Your training text goes here" > data.txt
java -jar transformer-implementation.jar --mode train --data data.txt --epochs 50
```

Note: Full training with backpropagation would require integration with deep learning framework like DeepLearning4J.

## 🏗️ Architecture

### Project Structure

```
java/transformer_implementation/
├── pom.xml                              # Maven configuration
├── src/
│   ├── main/
│   │   └── java/
│   │       └── com/llm/transformer/
│   │           ├── Main.java            # Entry point
│   │           ├── TransformerLM.java   # Language model
│   │           └── CharTokenizer.java   # Tokenization
│   └── test/
│       └── java/
│           └── com/llm/transformer/
│               └── (test files)
├── target/                              # Compiled JARs
└── README.md                            # This file
```

### Class Overview

#### Main.java

Entry point and CLI handling:
- Parse command line arguments
- Run demo/train/generate modes
- Configuration management

#### TransformerLM.java

Core transformer model:
```java
public class TransformerLM {
    // Model parameters
    private int vocabSize, dModel, numLayers, numHeads;

    // Embeddings
    private INDArray tokenEmbedding;
    private INDArray positionalEncoding;

    // Key methods
    public INDArray forward(List<Integer> inputIds);
    public List<Integer> generate(List<Integer> prompt, int maxTokens, float temp);
    public float computeLoss(List<Integer> inputIds, List<Integer> targets);
}
```

#### CharTokenizer.java

Character-level tokenization:
```java
public class CharTokenizer {
    public void buildVocab(String text);
    public List<Integer> encode(String text);
    public String decode(List<Integer> ids);
    public void save(String filepath);
    public void load(String filepath);
}
```

## 🔧 Using as Library

### Maven Dependency

Add to your `pom.xml`:
```xml
<dependency>
    <groupId>com.llm</groupId>
    <artifactId>transformer-implementation</artifactId>
    <version>1.0-SNAPSHOT</version>
</dependency>
```

### Programmatic Usage

```java
import com.llm.transformer.*;

public class Example {
    public static void main(String[] args) {
        // Create tokenizer
        CharTokenizer tokenizer = new CharTokenizer();
        tokenizer.buildVocab("Hello World");

        // Create model
        TransformerLM model = new TransformerLM(
            tokenizer.getVocabSize(),  // vocab_size
            128,                        // d_model
            2,                          // num_layers
            4,                          // num_heads
            512,                        // d_ff
            256                         // max_len
        );

        // Encode text
        List<Integer> prompt = tokenizer.encode("Hi");

        // Generate
        List<Integer> generated = model.generate(prompt, 50, 0.8f);

        // Decode
        String text = tokenizer.decode(generated);
        System.out.println("Generated: " + text);
    }
}
```

## 🤖 Android Integration

### Add to Android Project

1. **Add dependencies to `build.gradle`:**
```gradle
dependencies {
    implementation 'org.nd4j:nd4j-native:1.0.0-M2.1:android-arm64'
    implementation files('libs/transformer-implementation.jar')
}
```

2. **Use in Android Activity:**
```java
public class MainActivity extends AppCompatActivity {
    private TransformerLM model;
    private CharTokenizer tokenizer;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        // Initialize in background thread
        new Thread(() -> {
            tokenizer = new CharTokenizer();
            tokenizer.buildVocab(loadTextFromAssets());

            model = new TransformerLM(
                tokenizer.getVocabSize(),
                128, 2, 4, 512, 256
            );

            runOnUiThread(() -> {
                Toast.makeText(this, "Model loaded", Toast.LENGTH_SHORT).show();
            });
        }).start();
    }

    private void generateText(String prompt) {
        new Thread(() -> {
            List<Integer> encoded = tokenizer.encode(prompt);
            List<Integer> generated = model.generate(encoded, 50, 0.8f);
            String result = tokenizer.decode(generated);

            runOnUiThread(() -> {
                textView.setText(result);
            });
        }).start();
    }
}
```

## 🧪 Testing

### Run Tests

```bash
# Run all tests
mvn test

# Run specific test
mvn test -Dtest=CharTokenizerTest

# Run with coverage
mvn clean test jacoco:report
```

### Write Tests

```java
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

public class CharTokenizerTest {
    @Test
    public void testEncodeDecode() {
        CharTokenizer tokenizer = new CharTokenizer();
        tokenizer.buildVocab("Hello World");

        String input = "Hello";
        List<Integer> encoded = tokenizer.encode(input);
        String decoded = tokenizer.decode(encoded);

        assertEquals(input, decoded);
    }
}
```

## 📊 Model Configurations

### Nano (Default)

```java
TransformerLM model = new TransformerLM(
    vocabSize,
    128,   // d_model
    2,     // num_layers
    4,     // num_heads
    512,   // d_ff
    256    // max_len
);
// ~500K parameters
// Good for: Learning, mobile apps
```

### Small

```java
TransformerLM model = new TransformerLM(
    vocabSize,
    256,   // d_model
    4,     // num_layers
    8,     // num_heads
    1024,  // d_ff
    256    // max_len
);
// ~3M parameters
// Good for: Desktop apps, servers
```

### Medium

```java
TransformerLM model = new TransformerLM(
    vocabSize,
    512,   // d_model
    6,     // num_layers
    8,     // num_heads
    2048,  // d_ff
    512    // max_len
);
// ~15M parameters
// Good for: Server deployment
```

## 🚀 Performance Tips

### Memory Optimization

```java
// Use smaller data types
Nd4j.setDataType(DataType.FLOAT16);  // Instead of FLOAT32

// Clear cache
Nd4j.getMemoryManager().invokeGc();

// Use in-place operations
array.addi(otherArray);  // Instead of array.add(otherArray)
```

### Speed Optimization

```bash
# Use native BLAS
java -Dorg.nd4j.linalg.api.blas.vendor=native -jar app.jar

# Increase heap size
java -Xmx4g -jar app.jar

# Use parallel GC
java -XX:+UseParallelGC -jar app.jar
```

### Profiling

```bash
# CPU profiling
java -XX:+UnlockDiagnosticVMOptions -XX:+PrintInlining -jar app.jar

# Memory profiling
java -XX:+PrintGCDetails -XX:+PrintGCTimeStamps -jar app.jar
```

## 🎓 Educational Value

### What This Demonstrates

1. **Java NLP Architecture**
   - Using ND4J for numerical computing
   - Matrix operations in Java
   - Efficient array handling

2. **Enterprise Integration**
   - Maven project structure
   - Standard Java packaging
   - Library usage patterns

3. **Cross-Platform Deployment**
   - JVM-based applications
   - Android compatibility
   - Server deployment

4. **Object-Oriented Design**
   - Clean separation of concerns
   - Reusable components
   - Extensible architecture

### Learning Path

1. **Understand ND4J basics**
   - Study `TransformerLM.java`
   - See matrix operations with `INDArray`

2. **Explore tokenization**
   - Character vs subword tokenization
   - Vocabulary building

3. **Extend the implementation**
   - Add attention layers
   - Implement layer normalization
   - Add feed-forward networks

4. **Integrate with DL4J**
   - Use DeepLearning4J for training
   - Implement backpropagation
   - Add optimizers

## 🔄 Comparison with Other Languages

| Feature | Java | Python | C++ |
|---------|------|--------|-----|
| Development Speed | ⚠️ Medium | ✅ Fast | ❌ Slow |
| Performance | ⚠️ Good | ❌ Slow | ✅ Excellent |
| Android Support | ✅ Native | ❌ Complex | ⚠️ NDK |
| Enterprise Integration | ✅ Excellent | ⚠️ Good | ❌ Limited |
| Ecosystem | ⚠️ Good | ✅ Excellent | ❌ Limited |
| Memory Management | ✅ Automatic | ✅ Automatic | ❌ Manual |

**Best for:**
- Enterprise applications
- Android apps
- Microservices
- Cross-platform deployment

## 🐛 Troubleshooting

### Common Issues

**OutOfMemoryError:**
```bash
java -Xmx4g -jar transformer-implementation.jar
```

**ND4J backend not found:**
```xml
<!-- Ensure correct backend in pom.xml -->
<dependency>
    <groupId>org.nd4j</groupId>
    <artifactId>nd4j-native-platform</artifactId>
</dependency>
```

**Slow performance:**
- Check if using native BLAS
- Increase heap size
- Use batch processing
- Profile with JProfiler or VisualVM

## 🔜 Future Enhancements

### Planned Features

1. **DeepLearning4J Integration**
   - Full training pipeline
   - Backpropagation
   - Optimizers (Adam, SGD)

2. **Advanced Tokenization**
   - BPE tokenizer
   - WordPiece
   - SentencePiece integration

3. **Model Optimizations**
   - KV caching
   - Quantization
   - ONNX export

4. **Spring Boot Integration**
   - REST API
   - WebSocket support
   - Microservice deployment

## 📖 Additional Resources

### Documentation

- [ND4J Documentation](https://deeplearning4j.konduit.ai/nd4j/overview)
- [DeepLearning4J Guide](https://deeplearning4j.konduit.ai/)
- [Maven Documentation](https://maven.apache.org/guides/)

### Related Projects

- Python implementations: `../../python/`
- C++ implementations: `../../cpp/`
- Documentation: `../../docs/`

## 📄 License

MIT License - Free for educational and commercial use

---

## 🙏 Acknowledgments

- ND4J team for Java numerical computing
- Apache Maven for build management
- Transformer architecture researchers

---

**Getting Started:** Run the demo, explore the code, modify components, and build your own applications! 🚀
