/**
 * Text Generation Example
 *
 * Demonstrates different sampling strategies
 */

import {
    Transformer,
    CharTokenizer,
    GreedySampler,
    TemperatureSampler,
    TopKSampler,
    TopPSampler
} from '../src';

function textGenerationExample() {
    console.log('=== Text Generation Example ===\n');

    // Create and train a simple model
    const model = new Transformer({
        vocabSize: 256,
        maxSeqLen: 64,
        dModel: 64,
        nHeads: 4,
        nLayers: 2,
        dFF: 256
    });

    const tokenizer = new CharTokenizer();
    tokenizer.train('abcdefghijklmnopqrstuvwxyz ');

    const prompt = 'hello world';
    const promptIds = tokenizer.encode(prompt);

    console.log(`Prompt: "${prompt}"\n`);

    // 1. Greedy Sampling (deterministic)
    console.log('1. Greedy Sampling (always pick highest probability)');
    const greedy1 = model.generate(promptIds, 30, 1.0);
    const greedy2 = model.generate(promptIds, 30, 1.0);
    console.log(`   Output 1: "${tokenizer.decode(greedy1)}"`);
    console.log(`   Output 2: "${tokenizer.decode(greedy2)}"`);
    console.log(`   Note: Both outputs are identical (deterministic)\n`);

    // 2. Temperature Sampling
    console.log('2. Temperature Sampling\n');

    console.log('   Low temperature (0.5) - More confident:');
    const lowTemp = model.generate(promptIds, 30, 0.5);
    console.log(`   "${tokenizer.decode(lowTemp)}"\n`);

    console.log('   Medium temperature (1.0) - Balanced:');
    const medTemp = model.generate(promptIds, 30, 1.0);
    console.log(`   "${tokenizer.decode(medTemp)}"\n`);

    console.log('   High temperature (1.5) - More creative:');
    const highTemp = model.generate(promptIds, 30, 1.5);
    console.log(`   "${tokenizer.decode(highTemp)}"\n`);

    // 3. Comparison of Strategies
    console.log('3. Comparison of Different Strategies\n');

    const strategies = [
        { name: 'Greedy', temp: 1.0 },
        { name: 'Temperature (0.7)', temp: 0.7 },
        { name: 'Temperature (1.2)', temp: 1.2 }
    ];

    for (const strategy of strategies) {
        const generated = model.generate(promptIds, 30, strategy.temp);
        const text = tokenizer.decode(generated);
        console.log(`   ${strategy.name}:`);
        console.log(`   "${text}"\n`);
    }

    // 4. Multiple Generations
    console.log('4. Multiple Generations (Temperature = 0.8)\n');

    for (let i = 0; i < 3; i++) {
        const generated = model.generate(promptIds, 30, 0.8);
        const text = tokenizer.decode(generated);
        console.log(`   Generation ${i + 1}: "${text}"`);
    }

    console.log('\nExample completed!');
}

// Run example
textGenerationExample();
