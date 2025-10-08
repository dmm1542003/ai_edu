# Fine-Tuning Pre-Trained Models

**The practical approach to custom LLMs!**

Instead of training from scratch (weeks of GPU time), fine-tune existing models in hours.

## 🎯 Why Fine-Tune?

| From Scratch | Fine-Tuning |
|--------------|-------------|
| Weeks on GPUs | Hours on CPU/GPU |
| Needs huge datasets | Works with small data |
| Expensive ($$$) | Affordable ($) |
| General knowledge | Domain-specific + general |

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Fine-tune on your data
python finetune_gpt2.py --data my_text.txt --epochs 3

# Generate text
python generate.py --model_path finetuned_model/best_model --interactive
```

## 📖 What is Fine-Tuning?

Think of it like this:
1. **Pre-training**: Model learns general language (GPT-2 was trained on 40GB of web text)
2. **Fine-tuning**: You teach it your specific style/domain

Example flow:
```
GPT-2 (general English)
    → Fine-tune on Shakespeare
    → Model that writes like Shakespeare!

GPT-2 (general)
    → Fine-tune on customer support logs
    → Customer service chatbot!
```

## 🎓 Use Cases

### 1. Style Transfer
```bash
# Train on specific author's writing
python finetune_gpt2.py --data hemingway_books.txt
```
Result: Model writes in Hemingway's style

### 2. Domain Specialization
```bash
# Train on medical texts
python finetune_gpt2.py --data medical_literature.txt
```
Result: Model understands medical terminology

### 3. Code Generation
```bash
# Train on your codebase
python finetune_gpt2.py --data your_project_code.txt
```
Result: Model completes code in your style

### 4. Chatbot
```bash
# Train on conversation logs
python finetune_gpt2.py --data chat_logs.txt
```
Result: Chatbot with specific personality

## 📊 Model Sizes

| Model | Parameters | Memory | Speed | Best For |
|-------|-----------|---------|--------|----------|
| gpt2 | 117M | ~500MB | Fast | Testing, CPU training |
| gpt2-medium | 345M | ~1.5GB | Medium | Good quality |
| gpt2-large | 774M | ~3GB | Slow | Better quality |
| gpt2-xl | 1.5B | ~6GB | Very slow | Best quality |

Start with `gpt2`, upgrade if needed!

## 💾 Data Preparation

### Format Your Data

**Good format** (paragraphs separated by double newline):
```
First paragraph of text here.
This can be multiple sentences.

Second paragraph here.
More content.

Third paragraph...
```

**Convert from lines**:
```python
# If you have line-by-line data
with open('lines.txt', 'r') as f:
    lines = f.readlines()

# Group into paragraphs (example: every 5 lines)
paragraphs = ['\n'.join(lines[i:i+5]) for i in range(0, len(lines), 5)]

with open('paragraphs.txt', 'w') as f:
    f.write('\n\n'.join(paragraphs))
```

### How Much Data?

- **Minimum**: ~100KB (will overfit, but works)
- **Good**: 1-10MB
- **Great**: 10-100MB
- **Overkill**: >100MB (pre-trained model already knows a lot!)

## 🔧 Training Tips

### 1. Start Small
```bash
# Test with small model and few epochs
python finetune_gpt2.py --data my_data.txt --model_name gpt2 --epochs 1
```

### 2. Monitor Overfitting
If loss goes down but generation quality gets worse → overfitting!
- Use fewer epochs
- Get more data
- Use larger model (more capacity)

### 3. Learning Rate
```bash
# Default (good for most cases)
--lr 5e-5

# If model diverges (loss increases)
--lr 1e-5

# If learning too slowly
--lr 1e-4
```

### 4. Batch Size
```bash
# Out of memory? Reduce batch size
--batch_size 2

# Have GPU memory? Increase for speed
--batch_size 8
```

## 🎨 Generation Strategies

### Conservative (less random)
```python
temperature=0.5    # More focused
top_k=20          # Consider fewer options
top_p=0.8         # Lower threshold
```

### Balanced
```python
temperature=0.8    # Default
top_k=50
top_p=0.9
```

### Creative (more random)
```python
temperature=1.2    # More diverse
top_k=100
top_p=0.95
```

## 🔌 Integration with AI Assistant

### Method 1: Direct Usage
```python
from transformers import GPT2LMHeadModel, GPT2Tokenizer

class FineTunedLLM:
    def __init__(self, model_path):
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_path)
        self.model = GPT2LMHeadModel.from_pretrained(model_path)
        self.model.eval()

    def generate(self, prompt, max_length=100):
        input_ids = self.tokenizer.encode(prompt, return_tensors='pt')
        output = self.model.generate(input_ids, max_length=max_length)
        return self.tokenizer.decode(output[0], skip_special_tokens=True)

# Use in AI assistant
llm = FineTunedLLM('finetuned_model/best_model')
response = llm.generate("User: Hello\nAssistant:")
```

### Method 2: API Server
```python
# api_server.py
from flask import Flask, request, jsonify
from transformers import pipeline

app = Flask(__name__)
generator = pipeline('text-generation', model='finetuned_model/best_model')

@app.route('/generate', methods=['POST'])
def generate():
    data = request.json
    result = generator(data['prompt'], max_length=data.get('max_length', 100))
    return jsonify({'text': result[0]['generated_text']})

if __name__ == '__main__':
    app.run(port=5000)
```

Run: `python api_server.py`

Use:
```python
import requests
response = requests.post('http://localhost:5000/generate', json={
    'prompt': 'Hello world',
    'max_length': 100
})
print(response.json()['text'])
```

## 📈 Advanced Techniques

### 1. Low-Rank Adaptation (LoRA)
Fine-tune efficiently by training small adapter layers:
```bash
pip install peft

# Coming soon: lora_finetune.py
```

### 2. Quantization
Reduce model size:
```python
from transformers import GPT2LMHeadModel
model = GPT2LMHeadModel.from_pretrained('gpt2', load_in_8bit=True)
```

### 3. Prompt Engineering
Add task description to your training data:
```
Task: Customer support response
Customer: How do I reset my password?
Agent: To reset your password, follow these steps...
```

## 🐛 Troubleshooting

**Out of Memory**
- Reduce `--batch_size`
- Use smaller model (`gpt2` instead of `gpt2-medium`)
- Reduce `--max_length`

**Poor Quality**
- Train more epochs
- Use more/better data
- Try larger model
- Adjust temperature during generation

**Model Repeats**
- Increase temperature
- Add repetition penalty:
  ```python
  output = model.generate(..., repetition_penalty=1.2)
  ```

**Training Slow**
- Use GPU if available
- Reduce batch size (counterintuitive, but smaller batches = faster updates)
- Use smaller model for testing

## 📚 Example Datasets

Prepare your own, or try these:
- **Shakespeare**: Classic text
- **arXiv papers**: Scientific writing
- **GitHub repos**: Code in specific language
- **Reddit comments**: Conversational style
- **News articles**: Formal writing

## 🎯 Next Steps

1. ✅ Fine-tune on small dataset
2. → Experiment with hyperparameters
3. → Try different model sizes
4. → Integrate into your AI assistant
5. → Explore LoRA and other efficient methods

## 📄 License

MIT - Free to use!

---

**Pro Tip**: Fine-tuning is often better than prompting! Instead of complex prompts, fine-tune once and generate simply. 🚀
