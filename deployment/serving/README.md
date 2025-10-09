# Model Serving with FastAPI

Production-ready REST API for serving transformer models.

## Features

- FastAPI REST API
- Model loading and caching
- Batch inference
- Streaming responses
- Request validation
- Rate limiting
- Docker containerization
- Health checks
- Prometheus metrics
- OpenAPI documentation

## Quick Start

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run server
python api.py

# Or with uvicorn
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

### Docker

```bash
# Build image
docker build -t llm-api .

# Run container
docker run -p 8000:8000 llm-api

# With GPU support
docker run --gpus all -p 8000:8000 llm-api
```

## API Endpoints

### Generate Text

```bash
POST /generate
```

Request body:
```json
{
  "prompt": "Once upon a time",
  "max_length": 100,
  "temperature": 0.8,
  "top_k": 50,
  "top_p": 0.9
}
```

Response:
```json
{
  "generated_text": "Once upon a time, in a land far away...",
  "tokens_generated": 23,
  "generation_time_ms": 145
}
```

### Streaming Generation

```bash
POST /generate/stream
```

Returns Server-Sent Events (SSE) with tokens as they're generated.

### Batch Generation

```bash
POST /generate/batch
```

Request body:
```json
{
  "prompts": ["Prompt 1", "Prompt 2", "Prompt 3"],
  "max_length": 50,
  "temperature": 0.8
}
```

### Health Check

```bash
GET /health
```

Response:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "gpu_available": true
}
```

### Model Info

```bash
GET /model/info
```

Response:
```json
{
  "model_name": "gpt2-small",
  "vocab_size": 50257,
  "max_length": 1024,
  "parameters": "124M"
}
```

## Usage Examples

### Python Client

```python
import requests

# Generate text
response = requests.post(
    "http://localhost:8000/generate",
    json={
        "prompt": "The future of AI is",
        "max_length": 50,
        "temperature": 0.8
    }
)

result = response.json()
print(result["generated_text"])
```

### cURL

```bash
curl -X POST "http://localhost:8000/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Hello world",
    "max_length": 20,
    "temperature": 0.7
  }'
```

### JavaScript/TypeScript

```typescript
const response = await fetch('http://localhost:8000/generate', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json',
  },
  body: JSON.stringify({
    prompt: 'Artificial intelligence',
    max_length: 50,
    temperature: 0.8
  })
});

const result = await response.json();
console.log(result.generated_text);
```

### Streaming Example (Python)

```python
import requests

response = requests.post(
    "http://localhost:8000/generate/stream",
    json={"prompt": "Once upon a time", "max_length": 100},
    stream=True
)

for line in response.iter_lines():
    if line:
        token = line.decode('utf-8')
        print(token, end='', flush=True)
```

## Configuration

### Environment Variables

```bash
# Model configuration
MODEL_PATH=./models/gpt2
DEVICE=cuda  # or cpu
MAX_BATCH_SIZE=8

# Server configuration
HOST=0.0.0.0
PORT=8000
WORKERS=4

# Rate limiting
RATE_LIMIT=100  # requests per minute

# Logging
LOG_LEVEL=INFO
```

### config.yaml

```yaml
model:
  path: "./models/gpt2"
  device: "cuda"
  max_length: 1024

generation:
  default_temperature: 0.8
  default_top_k: 50
  default_top_p: 0.9
  max_length: 512

server:
  host: "0.0.0.0"
  port: 8000
  workers: 4
  timeout: 120

limits:
  max_batch_size: 8
  rate_limit: 100
  max_prompt_length: 500
```

## Deployment

### Docker Compose

```yaml
version: '3.8'

services:
  llm-api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - MODEL_PATH=/models/gpt2
      - DEVICE=cuda
    volumes:
      - ./models:/models
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

### Kubernetes

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: llm-api
spec:
  replicas: 3
  selector:
    matchLabels:
      app: llm-api
  template:
    metadata:
      labels:
        app: llm-api
    spec:
      containers:
      - name: llm-api
        image: llm-api:latest
        ports:
        - containerPort: 8000
        env:
        - name: MODEL_PATH
          value: "/models/gpt2"
        - name: DEVICE
          value: "cuda"
        resources:
          limits:
            nvidia.com/gpu: 1
---
apiVersion: v1
kind: Service
metadata:
  name: llm-api-service
spec:
  selector:
    app: llm-api
  ports:
  - port: 80
    targetPort: 8000
  type: LoadBalancer
```

## Monitoring

### Prometheus Metrics

```bash
GET /metrics
```

Metrics available:
- `http_requests_total`: Total requests
- `http_request_duration_seconds`: Request latency
- `generation_tokens_total`: Total tokens generated
- `model_inference_duration_seconds`: Model inference time
- `active_requests`: Current active requests

### Grafana Dashboard

Import the included `grafana-dashboard.json` for pre-configured dashboards showing:
- Request rate
- Latency percentiles (p50, p95, p99)
- Throughput (tokens/second)
- Error rate
- GPU utilization

## Performance Optimization

### 1. Batch Inference

Process multiple requests together:
```python
# Instead of:
for prompt in prompts:
    generate(prompt)

# Do:
generate_batch(prompts)
```

### 2. Model Quantization

Reduce memory and increase speed:
```python
# Int8 quantization
model = torch.quantization.quantize_dynamic(
    model, {torch.nn.Linear}, dtype=torch.qint8
)
```

### 3. KV Cache

Enable key-value caching for faster generation:
```python
model.generate(..., use_cache=True)
```

### 4. ONNX Runtime

Convert to ONNX for optimized inference:
```bash
python convert_to_onnx.py --model gpt2 --output model.onnx
```

## Security

### API Key Authentication

```python
from fastapi import Security, HTTPException
from fastapi.security import HTTPBearer

security = HTTPBearer()

@app.post("/generate")
async def generate(
    request: GenerateRequest,
    credentials = Security(security)
):
    if credentials.credentials != os.getenv("API_KEY"):
        raise HTTPException(status_code=401)
    # ... generate
```

### Rate Limiting

```python
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)

@app.post("/generate")
@limiter.limit("10/minute")
async def generate(request: Request, ...):
    # ... generate
```

## Testing

```bash
# Run tests
pytest tests/

# Load testing
locust -f locustfile.py --host=http://localhost:8000
```

## Troubleshooting

### Out of Memory

- Reduce batch size
- Use gradient checkpointing
- Enable model quantization
- Use CPU offloading

### Slow Generation

- Enable KV cache
- Use smaller model
- Batch requests
- Use GPU
- Consider ONNX runtime

### High Latency

- Increase workers
- Enable caching
- Use load balancer
- Optimize model (pruning, quantization)

## License

MIT License
