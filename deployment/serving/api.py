"""
FastAPI REST API for serving transformer models.

Provides endpoints for text generation with various sampling strategies.
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import torch
import time
import asyncio
from datetime import datetime
import logging
import os

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="LLM Generation API",
    description="REST API for text generation using transformer models",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model and tokenizer (loaded on startup)
model = None
tokenizer = None
device = None


# Request/Response models
class GenerateRequest(BaseModel):
    """Request model for text generation."""
    prompt: str = Field(..., description="Input prompt text", min_length=1)
    max_length: int = Field(100, description="Maximum tokens to generate", ge=1, le=2048)
    temperature: float = Field(0.8, description="Sampling temperature", ge=0.1, le=2.0)
    top_k: int = Field(50, description="Top-k sampling parameter", ge=1, le=100)
    top_p: float = Field(0.9, description="Top-p (nucleus) sampling parameter", ge=0.0, le=1.0)
    repetition_penalty: float = Field(1.0, description="Repetition penalty", ge=1.0, le=2.0)
    strategy: str = Field("top_p", description="Sampling strategy", pattern="^(greedy|temperature|top_k|top_p|top_k_top_p|beam)$")
    num_beams: int = Field(5, description="Number of beams for beam search", ge=1, le=10)


class GenerateResponse(BaseModel):
    """Response model for text generation."""
    generated_text: str
    tokens_generated: int
    generation_time_ms: float
    prompt: str
    strategy: str


class BatchGenerateRequest(BaseModel):
    """Request model for batch generation."""
    prompts: List[str] = Field(..., description="List of prompts", min_items=1, max_items=32)
    max_length: int = Field(100, ge=1, le=2048)
    temperature: float = Field(0.8, ge=0.1, le=2.0)
    top_k: int = Field(50, ge=1, le=100)
    top_p: float = Field(0.9, ge=0.0, le=1.0)
    strategy: str = Field("top_p", pattern="^(greedy|temperature|top_k|top_p|top_k_top_p)$")


class BatchGenerateResponse(BaseModel):
    """Response model for batch generation."""
    results: List[GenerateResponse]
    total_time_ms: float


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    gpu_available: bool
    device: str
    timestamp: str


class ModelInfoResponse(BaseModel):
    """Model information response."""
    model_name: str
    vocab_size: int
    max_length: int
    parameters: str
    device: str


# Helper functions
def load_model_and_tokenizer():
    """Load model and tokenizer on startup."""
    global model, tokenizer, device

    try:
        # Check for GPU
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {device}")

        # Load model (replace with your actual model loading)
        # For demo purposes, we'll create a placeholder
        # In production, load your trained model here:
        #
        # from transformers import GPT2LMHeadModel, GPT2Tokenizer
        # model = GPT2LMHeadModel.from_pretrained("gpt2")
        # tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        # model = model.to(device)
        # model.eval()

        logger.info("Model loading would happen here")
        logger.info("For now, using placeholder. Replace with actual model loading.")

        # Placeholder
        model = None  # Replace with actual model
        tokenizer = None  # Replace with actual tokenizer

    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise


def generate_text_internal(
    prompt: str,
    max_length: int = 100,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.0,
    strategy: str = "top_p",
    num_beams: int = 5
) -> tuple:
    """Internal text generation function."""

    if model is None or tokenizer is None:
        raise RuntimeError("Model not loaded. Please check server startup.")

    start_time = time.time()

    try:
        # In production, use actual generation code
        # This is a placeholder implementation
        #
        # Example with actual model:
        # from generation_strategies.sampling import generate_text
        # generated = generate_text(
        #     model, tokenizer, prompt,
        #     max_length=max_length,
        #     strategy=strategy,
        #     temperature=temperature,
        #     top_k=top_k,
        #     top_p=top_p,
        #     repetition_penalty=repetition_penalty,
        #     device=str(device)
        # )

        # Placeholder response
        generated = f"{prompt} [generated text would appear here]"
        tokens_generated = max_length // 2  # Placeholder

        generation_time = (time.time() - start_time) * 1000  # ms

        return generated, tokens_generated, generation_time

    except Exception as e:
        logger.error(f"Generation error: {e}")
        raise


async def generate_stream_internal(
    prompt: str,
    max_length: int = 100,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.9,
):
    """Internal streaming generation function."""

    # Placeholder streaming implementation
    # In production, yield tokens as they're generated

    words = f"{prompt} This is a streaming response demonstration".split()

    for word in words[:max_length // 10]:
        yield f"{word} "
        await asyncio.sleep(0.1)  # Simulate generation delay


# API Endpoints

@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    logger.info("Starting API server...")
    # Uncomment to actually load model
    # load_model_and_tokenizer()
    logger.info("Server ready (model loading disabled for demo)")


@app.get("/", tags=["Info"])
async def root():
    """Root endpoint."""
    return {
        "message": "LLM Generation API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        model_loaded=model is not None,
        gpu_available=torch.cuda.is_available(),
        device=str(device) if device else "cpu",
        timestamp=datetime.now().isoformat()
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
async def model_info():
    """Get model information."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Placeholder - replace with actual model info
    return ModelInfoResponse(
        model_name="demo-model",
        vocab_size=50000,
        max_length=2048,
        parameters="124M",
        device=str(device) if device else "cpu"
    )


@app.post("/generate", response_model=GenerateResponse, tags=["Generation"])
async def generate(request: GenerateRequest):
    """
    Generate text from a prompt.

    Uses the specified sampling strategy to generate text.
    """
    try:
        generated, tokens_generated, generation_time = generate_text_internal(
            prompt=request.prompt,
            max_length=request.max_length,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            repetition_penalty=request.repetition_penalty,
            strategy=request.strategy,
            num_beams=request.num_beams
        )

        return GenerateResponse(
            generated_text=generated,
            tokens_generated=tokens_generated,
            generation_time_ms=generation_time,
            prompt=request.prompt,
            strategy=request.strategy
        )

    except Exception as e:
        logger.error(f"Generation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate/stream", tags=["Generation"])
async def generate_stream(request: GenerateRequest):
    """
    Generate text with streaming response.

    Returns tokens as they are generated using Server-Sent Events.
    """
    try:
        return StreamingResponse(
            generate_stream_internal(
                prompt=request.prompt,
                max_length=request.max_length,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p
            ),
            media_type="text/event-stream"
        )

    except Exception as e:
        logger.error(f"Streaming generation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate/batch", response_model=BatchGenerateResponse, tags=["Generation"])
async def generate_batch(request: BatchGenerateRequest):
    """
    Generate text for multiple prompts.

    Processes multiple prompts in parallel for efficiency.
    """
    start_time = time.time()

    try:
        results = []

        for prompt in request.prompts:
            generated, tokens_generated, gen_time = generate_text_internal(
                prompt=prompt,
                max_length=request.max_length,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                strategy=request.strategy
            )

            results.append(GenerateResponse(
                generated_text=generated,
                tokens_generated=tokens_generated,
                generation_time_ms=gen_time,
                prompt=prompt,
                strategy=request.strategy
            ))

        total_time = (time.time() - start_time) * 1000

        return BatchGenerateResponse(
            results=results,
            total_time_ms=total_time
        )

    except Exception as e:
        logger.error(f"Batch generation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics", tags=["Monitoring"])
async def metrics():
    """
    Prometheus-style metrics endpoint.

    Returns metrics for monitoring.
    """
    # Placeholder - implement actual metrics tracking
    metrics_text = """
# HELP http_requests_total Total HTTP requests
# TYPE http_requests_total counter
http_requests_total 0

# HELP generation_tokens_total Total tokens generated
# TYPE generation_tokens_total counter
generation_tokens_total 0

# HELP model_inference_seconds Model inference time
# TYPE model_inference_seconds histogram
model_inference_seconds_sum 0.0
model_inference_seconds_count 0
"""
    return metrics_text


# Error handlers

@app.exception_handler(404)
async def not_found_handler(request, exc):
    """Handle 404 errors."""
    return {"error": "Endpoint not found", "path": str(request.url)}


@app.exception_handler(500)
async def server_error_handler(request, exc):
    """Handle 500 errors."""
    logger.error(f"Server error: {exc}")
    return {"error": "Internal server error"}


# Main entry point
if __name__ == "__main__":
    import uvicorn

    # Configuration
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))
    workers = int(os.getenv("WORKERS", 1))

    logger.info(f"Starting server on {host}:{port}")

    uvicorn.run(
        "api:app",
        host=host,
        port=port,
        workers=workers,
        reload=False,  # Set to True for development
        log_level="info"
    )
