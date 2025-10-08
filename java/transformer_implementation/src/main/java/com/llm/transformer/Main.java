package com.llm.transformer;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.io.*;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.*;

/**
 * Main entry point for Transformer Language Model demo.
 * Educational implementation for learning transformer architecture.
 */
public class Main {

    public static void main(String[] args) {
        System.out.println("=== Transformer Language Model - Java Implementation ===");
        System.out.println("Educational implementation using ND4J\n");

        // Parse command line arguments
        Config config = parseArgs(args);

        switch (config.mode) {
            case "demo":
                runDemo(config);
                break;
            case "train":
                runTraining(config);
                break;
            case "generate":
                runGeneration(config);
                break;
            default:
                System.err.println("Unknown mode: " + config.mode);
                printHelp();
                System.exit(1);
        }
    }

    private static void runDemo(Config config) {
        System.out.println("\n=== DEMO MODE ===");
        System.out.println("Running forward pass demonstration\n");

        // Create sample data
        String sampleText = "Hello, World! This is a transformer model.";
        CharTokenizer tokenizer = new CharTokenizer();
        tokenizer.buildVocab(sampleText);

        System.out.println("Vocabulary size: " + tokenizer.getVocabSize());

        // Create model
        TransformerLM model = new TransformerLM(
            tokenizer.getVocabSize(),
            config.dModel,
            config.numLayers,
            config.numHeads,
            config.dFF,
            config.maxLen
        );

        model.printInfo();

        // Encode text
        List<Integer> inputIds = tokenizer.encode("Hello");
        System.out.println("\nInput: \"Hello\"");
        System.out.println("Encoded as: " + inputIds);

        // Forward pass
        System.out.println("\nRunning forward pass...");
        INDArray logits = model.forward(inputIds);
        System.out.println("Output logits shape: [" + logits.rows() + ", " + logits.columns() + "]");

        // Generate text
        System.out.println("\nGenerating text (10 tokens)...");
        List<Integer> prompt = tokenizer.encode("He");
        List<Integer> generated = model.generate(prompt, 10, 1.0f);
        String generatedText = tokenizer.decode(generated);
        System.out.println("Generated: \"" + generatedText + "\"");

        System.out.println("\nNote: This is untrained output (random initialization)");
    }

    private static void runTraining(Config config) {
        System.out.println("\n=== TRAINING MODE ===");

        try {
            // Load training data
            String text = new String(Files.readAllBytes(Paths.get(config.dataFile)));
            System.out.println("Loaded " + text.length() + " characters from " + config.dataFile);

            // Build tokenizer
            CharTokenizer tokenizer = new CharTokenizer();
            tokenizer.buildVocab(text);

            // Encode data
            List<Integer> data = tokenizer.encode(text);
            System.out.println("Encoded to " + data.size() + " tokens");

            // Create model
            TransformerLM model = new TransformerLM(
                tokenizer.getVocabSize(),
                config.dModel,
                config.numLayers,
                config.numHeads,
                config.dFF,
                config.maxLen
            );

            model.printInfo();

            // Train model
            System.out.println("\nStarting training...");
            // Note: Full training implementation would go here
            System.out.println("Note: Full training with backpropagation requires");
            System.out.println("integration with deep learning framework like DL4J");

        } catch (IOException e) {
            System.err.println("Error loading data file: " + e.getMessage());
            System.exit(1);
        }
    }

    private static void runGeneration(Config config) {
        System.out.println("\n=== GENERATION MODE ===");
        System.out.println("Note: Loading pre-trained models not fully implemented");
    }

    private static Config parseArgs(String[] args) {
        Config config = new Config();

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--mode":
                    if (i + 1 < args.length) config.mode = args[++i];
                    break;
                case "--data":
                    if (i + 1 < args.length) config.dataFile = args[++i];
                    break;
                case "--d_model":
                    if (i + 1 < args.length) config.dModel = Integer.parseInt(args[++i]);
                    break;
                case "--layers":
                    if (i + 1 < args.length) config.numLayers = Integer.parseInt(args[++i]);
                    break;
                case "--heads":
                    if (i + 1 < args.length) config.numHeads = Integer.parseInt(args[++i]);
                    break;
                case "--epochs":
                    if (i + 1 < args.length) config.numEpochs = Integer.parseInt(args[++i]);
                    break;
                case "--help":
                    printHelp();
                    System.exit(0);
                    break;
            }
        }

        return config;
    }

    private static void printHelp() {
        System.out.println("Usage: java -jar transformer-implementation.jar [options]\n");
        System.out.println("Options:");
        System.out.println("  --mode <demo|train|generate>  Mode to run (default: demo)");
        System.out.println("  --data <file>                 Training data file (default: data.txt)");
        System.out.println("  --d_model <int>               Model dimension (default: 128)");
        System.out.println("  --layers <int>                Number of layers (default: 2)");
        System.out.println("  --heads <int>                 Number of attention heads (default: 4)");
        System.out.println("  --epochs <int>                Training epochs (default: 10)");
        System.out.println("  --help                        Show this help message");
    }

    static class Config {
        String mode = "demo";
        String dataFile = "data.txt";
        int dModel = 128;
        int numLayers = 2;
        int numHeads = 4;
        int dFF = 512;
        int maxLen = 256;
        int numEpochs = 10;
        int blockSize = 64;
    }
}
