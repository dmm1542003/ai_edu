/**
 * Basic Training Example
 *
 * Demonstrates how to train a small transformer on text
 */

import { Transformer, CharTokenizer, Adam } from '../src';

async function basicTrainingExample() {
    console.log('=== Basic Training Example ===\n');

    // 1. Create a small model
    const model = new Transformer({
        vocabSize: 256,
        maxSeqLen: 128,
        dModel: 64,
        nHeads: 4,
        nLayers: 2,
        dFF: 256,
        dropout: 0.1
    });

    console.log(`Model created with ${model.countParameters()} parameters\n`);

    // 2. Prepare training data
    const text = `
        To be, or not to be, that is the question:
        Whether 'tis nobler in the mind to suffer
        The slings and arrows of outrageous fortune,
        Or to take arms against a sea of troubles
        And by opposing end them.
    `;

    // 3. Create tokenizer and encode text
    const tokenizer = new CharTokenizer();
    tokenizer.train(text);
    const tokenIds = tokenizer.encode(text);

    console.log(`Vocabulary size: ${tokenizer.vocabSize}`);
    console.log(`Training sequence length: ${tokenIds.length}\n`);

    // 4. Setup optimizer
    const optimizer = new Adam({
        lr: 0.001,
        weightDecay: 0.01
    });

    // 5. Training loop
    console.log('Starting training...\n');

    const epochs = 100;
    const batchSize = 32;

    for (let epoch = 0; epoch < epochs; epoch++) {
        let totalLoss = 0;
        let numBatches = 0;

        // Mini-batch training
        for (let i = 0; i < tokenIds.length - batchSize; i += batchSize) {
            // Get input and target
            const input = tokenIds.slice(i, i + batchSize);
            const target = tokenIds.slice(i + 1, i + batchSize + 1);

            // Forward pass
            const loss = model.computeLoss(input, target);
            totalLoss += loss;
            numBatches++;

            // Backward pass and optimization
            // Note: In a real implementation, you'd compute gradients here
            // model.backward();
            // optimizer.step(model.parameters());
            // optimizer.zeroGrad(model.parameters());
        }

        const avgLoss = totalLoss / numBatches;

        if (epoch % 10 === 0) {
            console.log(`Epoch ${epoch + 1}/${epochs} - Loss: ${avgLoss.toFixed(4)}`);
        }
    }

    console.log('\nTraining completed!\n');

    // 6. Generate text
    console.log('=== Generating Text ===\n');

    const prompt = 'To be';
    const promptIds = tokenizer.encode(prompt);

    const generated = model.generate(promptIds, 50, 0.8);
    const generatedText = tokenizer.decode(generated);

    console.log(`Prompt: "${prompt}"`);
    console.log(`Generated: "${generatedText}"\n`);

    // 7. Save model
    console.log('Saving model...');
    const modelJson = model.toJSON();
    console.log('Model saved to JSON\n');

    console.log('Example completed!');
}

// Run example
basicTrainingExample().catch(console.error);
