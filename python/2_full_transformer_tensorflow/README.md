# Full Transformer - TensorFlow/Keras

Complete transformer implementation using TensorFlow and Keras. This version uses Keras's high-level API for easier training and deployment.

## 🌟 Key Features

- **Keras API**: High-level, beginner-friendly
- **Built-in Training Loop**: Use `model.fit()` instead of manual loops
- **Callbacks**: ModelCheckpoint, EarlyStopping, TensorBoard
- **Easy Deployment**: Convert to TFLite, TF.js, or TensorFlow Serving
- **TensorBoard Integration**: Visualize training progress

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train
python train.py --dataset shakespeare --config nano --epochs 50

# Generate
python generate.py --checkpoint checkpoints/best_model.h5 --interactive
```

## 📊 TensorFlow Advantages

### 1. Simpler Training
```python
# Just compile and fit!
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')
model.fit(train_data, epochs=50, validation_data=val_data)
```

### 2. Built-in Callbacks
```python
callbacks = [
    ModelCheckpoint('best_model.h5', save_best_only=True),
    EarlyStopping(patience=10),
    ReduceLROnPlateau(factor=0.5),
    TensorBoard(log_dir='logs')
]
```

### 3. Easy Deployment
```python
# Convert to TFLite (mobile)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Convert to TF.js (web browser)
# tensorflowjs_converter --input_format=keras model.h5 tfjs_model/

# Serve with TensorFlow Serving
# tensorflow_model_server --model_base_path=/models/transformer
```

## 🔧 Integration Examples

### Basic Integration
```python
from generate import TextGenerator

generator = TextGenerator('checkpoints/best_model.h5')
text = generator.generate("Hello", max_length=100, temperature=0.8)
```

### REST API (Flask)
```python
from flask import Flask, request, jsonify
from generate import TextGenerator

app = Flask(__name__)
gen = TextGenerator('checkpoints/best_model.h5')

@app.route('/generate', methods=['POST'])
def generate():
    data = request.json
    result = gen.generate(data['prompt'], max_length=data.get('length', 200))
    return jsonify({'text': result})
```

## 📈 Monitoring with TensorBoard

```bash
# Start TensorBoard
tensorboard --logdir logs

# Open browser to http://localhost:6006
```

View:
- Training/validation loss curves
- Learning rate schedule
- Model architecture graph
- Histograms of weights/gradients

## 🎓 Learning Resources

Compare this TensorFlow implementation with the PyTorch version to understand:
- Different deep learning frameworks
- Imperative (PyTorch) vs declarative (Keras) programming
- When to use each framework

## 📄 License

MIT License
