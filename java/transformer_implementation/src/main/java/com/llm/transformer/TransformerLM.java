package com.llm.transformer;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.*;

/**
 * Transformer Language Model implementation using ND4J.
 * Educational implementation demonstrating transformer architecture.
 */
public class TransformerLM {
    private int vocabSize;
    private int dModel;
    private int numLayers;
    private int numHeads;
    private int dFF;
    private int maxLen;

    private INDArray tokenEmbedding;      // [vocabSize, dModel]
    private INDArray positionalEncoding;  // [maxLen, dModel]

    public TransformerLM(int vocabSize, int dModel, int numLayers,
                         int numHeads, int dFF, int maxLen) {
        this.vocabSize = vocabSize;
        this.dModel = dModel;
        this.numLayers = numLayers;
        this.numHeads = numHeads;
        this.dFF = dFF;
        this.maxLen = maxLen;

        // Initialize embeddings
        this.tokenEmbedding = Nd4j.randn(vocabSize, dModel).mul(0.02);

        // Create positional encoding
        this.positionalEncoding = createPositionalEncoding(maxLen, dModel);
    }

    /**
     * Create sinusoidal positional encoding.
     */
    private INDArray createPositionalEncoding(int maxLen, int dModel) {
        INDArray pe = Nd4j.zeros(maxLen, dModel);

        for (int pos = 0; pos < maxLen; pos++) {
            for (int i = 0; i < dModel; i += 2) {
                double angle = pos / Math.pow(10000.0, (double) i / dModel);
                pe.putScalar(new int[]{pos, i}, Math.sin(angle));
                if (i + 1 < dModel) {
                    pe.putScalar(new int[]{pos, i + 1}, Math.cos(angle));
                }
            }
        }

        return pe;
    }

    /**
     * Forward pass through the model.
     * @param inputIds List of token IDs
     * @return Logits [seqLen, vocabSize]
     */
    public INDArray forward(List<Integer> inputIds) {
        int seqLen = inputIds.size();

        // Get token embeddings
        INDArray x = Nd4j.zeros(seqLen, dModel);
        for (int i = 0; i < seqLen; i++) {
            x.putRow(i, tokenEmbedding.getRow(inputIds.get(i)));
        }

        // Add positional encoding
        x.addi(positionalEncoding.get(NDArrayIndex.interval(0, seqLen),
                                      NDArrayIndex.all()));

        // Note: Full transformer blocks would go here
        // For simplicity, this is a forward-only demo

        // Project to vocabulary (simplified)
        INDArray logits = x.mmul(tokenEmbedding.transpose());

        return logits;
    }

    /**
     * Generate next token given context.
     * @param context List of token IDs
     * @param temperature Sampling temperature
     * @return Next token ID
     */
    public int generateToken(List<Integer> context, float temperature) {
        INDArray logits = forward(context);

        // Get last position logits
        INDArray lastLogits = logits.getRow(logits.rows() - 1);

        // Apply temperature
        lastLogits.divi(temperature);

        // Softmax
        INDArray probs = Transforms.softmax(lastLogits);

        // Sample from distribution
        return sampleFromDistribution(probs);
    }

    /**
     * Generate text autoregressively.
     * @param prompt Initial token IDs
     * @param maxNewTokens Number of tokens to generate
     * @param temperature Sampling temperature
     * @return Generated token IDs
     */
    public List<Integer> generate(List<Integer> prompt, int maxNewTokens,
                                  float temperature) {
        List<Integer> result = new ArrayList<>(prompt);

        for (int i = 0; i < maxNewTokens; i++) {
            // Get context (last maxLen tokens)
            List<Integer> context;
            if (result.size() > maxLen) {
                context = result.subList(result.size() - maxLen, result.size());
            } else {
                context = result;
            }

            // Generate next token
            int nextToken = generateToken(context, temperature);
            result.add(nextToken);
        }

        return result;
    }

    /**
     * Sample from probability distribution.
     */
    private int sampleFromDistribution(INDArray probs) {
        Random random = new Random();
        double rand = random.nextDouble();
        double cumsum = 0.0;

        for (int i = 0; i < probs.length(); i++) {
            cumsum += probs.getDouble(i);
            if (rand < cumsum) {
                return i;
            }
        }

        return probs.length() - 1;
    }

    /**
     * Compute cross-entropy loss.
     */
    public float computeLoss(List<Integer> inputIds, List<Integer> targets) {
        INDArray logits = forward(inputIds);

        float totalLoss = 0.0f;
        for (int i = 0; i < targets.size(); i++) {
            INDArray probs = Transforms.softmax(logits.getRow(i));
            double prob = probs.getDouble(targets.get(i));
            totalLoss -= Math.log(prob + 1e-10);
        }

        return totalLoss / targets.size();
    }

    /**
     * Print model information.
     */
    public void printInfo() {
        long totalParams = 0;

        // Token embeddings
        totalParams += vocabSize * dModel;

        // Transformer blocks (simplified estimate)
        long blockParams = 4L * dModel * dModel;  // Q, K, V, O
        blockParams += 2L * dModel * dFF;         // Feed-forward
        blockParams += 4L * dModel;               // Layer norms

        totalParams += numLayers * blockParams;

        // Output projection (weight tied)
        // totalParams += dModel * vocabSize;

        System.out.println("\n=== Transformer LM ===");
        System.out.println("Vocabulary size: " + vocabSize);
        System.out.println("Model dimension: " + dModel);
        System.out.println("Number of layers: " + numLayers);
        System.out.println("Number of heads: " + numHeads);
        System.out.println("Feed-forward dim: " + dFF);
        System.out.println("Max sequence length: " + maxLen);
        System.out.println("Estimated parameters: " + totalParams);
    }

    /**
     * Save model to file.
     */
    public void save(String filepath) {
        // Note: Full serialization would save all weights
        System.out.println("Model saving not fully implemented");
    }

    /**
     * Load model from file.
     */
    public void load(String filepath) {
        // Note: Full deserialization would load all weights
        System.out.println("Model loading not fully implemented");
    }
}
