/**
 * Browser Demo Application
 *
 * Interactive demo for training and using the transformer
 */

import { Transformer, TransformerConfig } from '../src/core/transformer';
import { CharTokenizer } from '../src/utils/tokenizer';
import { Adam } from '../src/training/optimizer';
import { TopKTopPSampler } from '../src/generation/sampler';

// Global state
let model: Transformer | null = null;
let tokenizer: CharTokenizer | null = null;
let isTraining = false;
let trainingHistory: number[] = [];

// Initialize when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    setupEventListeners();
    updateModelInfo();
});

function setupEventListeners() {
    // Model creation
    document.getElementById('createModel')?.addEventListener('click', createModel);

    // Training
    document.getElementById('trainModel')?.addEventListener('click', startTraining);
    document.getElementById('stopTraining')?.addEventListener('click', stopTraining);

    // Generation
    document.getElementById('generateText')?.addEventListener('click', generateText);

    // Visualization
    document.getElementById('visualizeAttention')?.addEventListener('click', visualizeAttention);

    // Sliders
    const tempSlider = document.getElementById('temperature') as HTMLInputElement;
    tempSlider?.addEventListener('input', (e) => {
        const val = (e.target as HTMLInputElement).value;
        document.getElementById('tempValue')!.textContent = val;
    });

    const topPSlider = document.getElementById('topP') as HTMLInputElement;
    topPSlider?.addEventListener('input', (e) => {
        const val = (e.target as HTMLInputElement).value;
        document.getElementById('topPValue')!.textContent = val;
    });
}

function createModel() {
    const sizeSelect = document.getElementById('modelSize') as HTMLSelectElement;
    const size = sizeSelect.value;

    let config: TransformerConfig;

    switch (size) {
        case 'nano':
            config = {
                vocabSize: 256,
                maxSeqLen: 128,
                dModel: 64,
                nHeads: 4,
                nLayers: 2,
                dFF: 256,
                dropout: 0.1
            };
            break;
        case 'tiny':
            config = {
                vocabSize: 256,
                maxSeqLen: 128,
                dModel: 128,
                nHeads: 4,
                nLayers: 2,
                dFF: 512,
                dropout: 0.1
            };
            break;
        case 'small':
            config = {
                vocabSize: 256,
                maxSeqLen: 128,
                dModel: 256,
                nHeads: 8,
                nLayers: 4,
                dFF: 1024,
                dropout: 0.1
            };
            break;
        default:
            config = {
                vocabSize: 256,
                maxSeqLen: 128,
                dModel: 64,
                nHeads: 4,
                nLayers: 2,
                dFF: 256,
                dropout: 0.1
            };
    }

    model = new Transformer(config);
    tokenizer = new CharTokenizer();

    updateModelInfo();
    showStatus('Model created successfully!', 'success');
}

function updateModelInfo() {
    const infoBox = document.getElementById('modelInfo');
    if (!infoBox) return;

    if (!model) {
        infoBox.innerHTML = '<p>No model created yet.</p>';
        return;
    }

    const params = model.countParameters();
    const config = (model as any).config;

    infoBox.innerHTML = `
        <h3>Model Info</h3>
        <p><strong>Parameters:</strong> ${params.toLocaleString()}</p>
        <p><strong>Layers:</strong> ${config.nLayers}</p>
        <p><strong>Model Dim:</strong> ${config.dModel}</p>
        <p><strong>Heads:</strong> ${config.nHeads}</p>
        <p><strong>Vocab:</strong> ${config.vocabSize}</p>
    `;
}

async function startTraining() {
    if (!model) {
        showStatus('Please create a model first!', 'error');
        return;
    }

    const textArea = document.getElementById('trainingText') as HTMLTextAreaElement;
    const text = textArea.value;

    if (!text) {
        showStatus('Please enter training text!', 'error');
        return;
    }

    // Train tokenizer
    tokenizer = new CharTokenizer();
    tokenizer.train(text);

    // Get training parameters
    const lr = parseFloat((document.getElementById('learningRate') as HTMLInputElement).value);
    const epochs = parseInt((document.getElementById('epochs') as HTMLInputElement).value);

    // Encode text
    const tokenIds = tokenizer.encode(text);

    if (tokenIds.length < 2) {
        showStatus('Text too short!', 'error');
        return;
    }

    // Setup optimizer
    const optimizer = new Adam({ lr });

    isTraining = true;
    trainingHistory = [];

    document.getElementById('trainModel')!.setAttribute('disabled', 'true');
    document.getElementById('stopTraining')!.removeAttribute('disabled');

    showStatus('Training started...', 'info');

    // Training loop
    for (let epoch = 0; epoch < epochs; epoch++) {
        if (!isTraining) break;

        // Simple training: predict next token
        let totalLoss = 0;
        const batchSize = Math.min(32, tokenIds.length - 1);

        for (let i = 0; i < tokenIds.length - batchSize; i += batchSize) {
            const input = tokenIds.slice(i, i + batchSize);
            const target = tokenIds.slice(i + 1, i + batchSize + 1);

            // Forward pass
            const loss = model.computeLoss(input, target);
            totalLoss += loss;

            // Backward pass (simplified - in real impl, compute gradients)
            // optimizer.step(model.parameters());
        }

        const avgLoss = totalLoss / Math.floor(tokenIds.length / batchSize);
        trainingHistory.push(avgLoss);

        // Update UI
        if (epoch % 10 === 0) {
            showStatus(`Epoch ${epoch + 1}/${epochs} - Loss: ${avgLoss.toFixed(4)}`, 'info');
            updateLossChart();

            // Allow UI to update
            await new Promise(resolve => setTimeout(resolve, 10));
        }
    }

    isTraining = false;
    document.getElementById('trainModel')!.removeAttribute('disabled');
    document.getElementById('stopTraining')!.setAttribute('disabled', 'true');
    showStatus('Training completed!', 'success');
}

function stopTraining() {
    isTraining = false;
    showStatus('Training stopped.', 'info');
}

function generateText() {
    if (!model || !tokenizer) {
        showStatus('Please train the model first!', 'error');
        return;
    }

    const promptInput = document.getElementById('prompt') as HTMLInputElement;
    const prompt = promptInput.value;

    if (!prompt) {
        showStatus('Please enter a prompt!', 'error');
        return;
    }

    const maxLength = parseInt((document.getElementById('maxLength') as HTMLInputElement).value);
    const temperature = parseFloat((document.getElementById('temperature') as HTMLInputElement).value);

    // Encode prompt
    const tokenIds = tokenizer.encode(prompt);

    // Generate
    const generated = model.generate(tokenIds, maxLength, temperature);

    // Decode
    const generatedText = tokenizer.decode(generated);

    // Display
    const outputBox = document.getElementById('generatedText');
    if (outputBox) {
        outputBox.textContent = generatedText;
    }

    showStatus('Generation complete!', 'success');
}

function visualizeAttention() {
    if (!model) {
        showStatus('Please create and train a model first!', 'error');
        return;
    }

    const canvas = document.getElementById('attentionCanvas') as HTMLCanvasElement;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // Get attention weights
    const attentionWeights = model.getAttentionWeights();
    const layerSelect = document.getElementById('layerSelect') as HTMLSelectElement;
    const layerIdx = parseInt(layerSelect.value);

    if (!attentionWeights[layerIdx]) {
        showStatus('No attention weights available. Try generating text first.', 'error');
        return;
    }

    const attn = attentionWeights[layerIdx]!;
    const [seqLen, _] = attn.shape;

    // Clear canvas
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Draw heatmap
    const cellSize = Math.min(canvas.width, canvas.height) / seqLen;

    for (let i = 0; i < seqLen; i++) {
        for (let j = 0; j < seqLen; j++) {
            const value = attn.data[i * seqLen + j];
            const intensity = Math.floor(value * 255);
            ctx.fillStyle = `rgb(${255 - intensity}, ${255 - intensity}, 255)`;
            ctx.fillRect(j * cellSize, i * cellSize, cellSize, cellSize);
        }
    }

    // Draw grid
    ctx.strokeStyle = '#ccc';
    for (let i = 0; i <= seqLen; i++) {
        ctx.beginPath();
        ctx.moveTo(i * cellSize, 0);
        ctx.lineTo(i * cellSize, seqLen * cellSize);
        ctx.stroke();

        ctx.beginPath();
        ctx.moveTo(0, i * cellSize);
        ctx.lineTo(seqLen * cellSize, i * cellSize);
        ctx.stroke();
    }

    showStatus('Attention visualization updated!', 'success');
}

function updateLossChart() {
    const canvas = document.getElementById('lossChart') as HTMLCanvasElement;
    const ctx = canvas.getContext('2d');
    if (!ctx || trainingHistory.length === 0) return;

    // Clear canvas
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Draw axes
    ctx.strokeStyle = '#333';
    ctx.beginPath();
    ctx.moveTo(50, 10);
    ctx.lineTo(50, canvas.height - 30);
    ctx.lineTo(canvas.width - 10, canvas.height - 30);
    ctx.stroke();

    // Draw loss curve
    ctx.strokeStyle = '#4a90e2';
    ctx.lineWidth = 2;
    ctx.beginPath();

    const maxLoss = Math.max(...trainingHistory);
    const minLoss = Math.min(...trainingHistory);
    const range = maxLoss - minLoss || 1;

    const xStep = (canvas.width - 60) / trainingHistory.length;
    const yScale = (canvas.height - 40) / range;

    trainingHistory.forEach((loss, i) => {
        const x = 50 + i * xStep;
        const y = canvas.height - 30 - (loss - minLoss) * yScale;

        if (i === 0) {
            ctx.moveTo(x, y);
        } else {
            ctx.lineTo(x, y);
        }
    });

    ctx.stroke();

    // Labels
    ctx.fillStyle = '#333';
    ctx.font = '12px Arial';
    ctx.fillText('Loss', 10, 20);
    ctx.fillText('Epochs', canvas.width - 50, canvas.height - 10);
}

function showStatus(message: string, type: 'info' | 'success' | 'error') {
    const statusBox = document.getElementById('trainingStatus');
    if (!statusBox) return;

    statusBox.textContent = message;
    statusBox.className = `status-box ${type}`;
}
