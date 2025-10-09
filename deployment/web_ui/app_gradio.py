"""
Gradio Web Interface for Text Generation

Interactive web UI for experimenting with text generation models.
"""

import gradio as gr
import torch
import time
from typing import Optional

# Global model and tokenizer
model = None
tokenizer = None
device = None


def load_model():
    """Load model and tokenizer."""
    global model, tokenizer, device

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")

        # Load your model here
        # Example:
        # from transformers import GPT2LMHeadModel, GPT2Tokenizer
        # model = GPT2LMHeadModel.from_pretrained("gpt2")
        # tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        # model = model.to(device)
        # model.eval()

        print("Model loading code would go here")
        print("For demo, model is not loaded")

    except Exception as e:
        print(f"Error loading model: {e}")


def generate_text(
    prompt: str,
    max_length: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    strategy: str,
    num_beams: int
):
    """
    Generate text from prompt.

    Args:
        prompt: Input text prompt
        max_length: Maximum tokens to generate
        temperature: Sampling temperature
        top_k: Top-k parameter
        top_p: Top-p (nucleus) parameter
        repetition_penalty: Repetition penalty
        strategy: Sampling strategy
        num_beams: Number of beams (for beam search)

    Returns:
        Generated text and generation stats
    """
    if not prompt:
        return "Please enter a prompt!", ""

    if model is None:
        # Demo mode - return placeholder
        generated = f"{prompt} [Model not loaded - this is a demo. Generated text would appear here.]"
        stats = f"™ Generation Stats:\n- Tokens: ~{max_length//2}\n- Time: ~100ms\n- Strategy: {strategy}"
        return generated, stats

    start_time = time.time()

    try:
        # Actual generation code would go here
        # Example:
        # from generation_strategies.sampling import generate_text as gen
        # generated = gen(
        #     model, tokenizer, prompt,
        #     max_length=max_length,
        #     strategy=strategy.lower().replace(' ', '_').replace('-', '_'),
        #     temperature=temperature,
        #     top_k=top_k,
        #     top_p=top_p,
        #     repetition_penalty=repetition_penalty,
        #     device=str(device)
        # )

        # Placeholder
        generated = f"{prompt} (generated text would appear here with actual model)"
        tokens_generated = max_length // 2

        generation_time = (time.time() - start_time) * 1000

        stats = f"""™ Generation Stats:
- Tokens Generated: {tokens_generated}
- Generation Time: {generation_time:.2f}ms
- Strategy: {strategy}
- Temperature: {temperature}
- Top-k: {top_k}
- Top-p: {top_p}
- Device: {device}
"""

        return generated, stats

    except Exception as e:
        return f"Error during generation: {e}", ""


def clear_inputs():
    """Clear all inputs."""
    return "", 100, 0.8, 50, 0.9, 1.0, "Top-p", 5


# Create Gradio interface
def create_interface():
    """Create the Gradio interface."""

    with gr.Blocks(title="Text Generation Demo", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # > Text Generation Demo

        Interactive interface for experimenting with different text generation strategies.

        **Note**: This is a demo interface. Connect your own model by modifying the `load_model()` function.
        """)

        with gr.Row():
            with gr.Column(scale=2):
                gr.Markdown("### Input")

                prompt_input = gr.Textbox(
                    label="Prompt",
                    placeholder="Enter your prompt here...",
                    lines=4,
                    value="Once upon a time"
                )

                with gr.Accordion("Generation Settings", open=True):
                    max_length = gr.Slider(
                        minimum=10,
                        maximum=500,
                        value=100,
                        step=10,
                        label="Max Length",
                        info="Maximum number of tokens to generate"
                    )

                    strategy = gr.Dropdown(
                        choices=["Greedy", "Temperature", "Top-k", "Top-p", "Top-k + Top-p", "Beam Search"],
                        value="Top-p",
                        label="Sampling Strategy",
                        info="Choose generation strategy"
                    )

                    temperature = gr.Slider(
                        minimum=0.1,
                        maximum=2.0,
                        value=0.8,
                        step=0.1,
                        label="Temperature",
                        info="Higher = more random"
                    )

                    with gr.Row():
                        top_k = gr.Slider(
                            minimum=1,
                            maximum=100,
                            value=50,
                            step=1,
                            label="Top-k",
                            info="Sample from top k tokens"
                        )

                        top_p = gr.Slider(
                            minimum=0.0,
                            maximum=1.0,
                            value=0.9,
                            step=0.05,
                            label="Top-p",
                            info="Nucleus sampling threshold"
                        )

                    repetition_penalty = gr.Slider(
                        minimum=1.0,
                        maximum=2.0,
                        value=1.0,
                        step=0.1,
                        label="Repetition Penalty",
                        info="Discourage repetition (1.0 = no penalty)"
                    )

                    num_beams = gr.Slider(
                        minimum=1,
                        maximum=10,
                        value=5,
                        step=1,
                        label="Number of Beams",
                        info="For beam search (higher = better but slower)",
                        visible=False
                    )

                with gr.Row():
                    generate_btn = gr.Button("=€ Generate", variant="primary", size="lg")
                    clear_btn = gr.Button("=Ñ Clear", size="lg")

            with gr.Column(scale=2):
                gr.Markdown("### Output")

                output_text = gr.Textbox(
                    label="Generated Text",
                    lines=12,
                    interactive=False
                )

                stats_text = gr.Textbox(
                    label="Statistics",
                    lines=7,
                    interactive=False
                )

        with gr.Accordion("Examples", open=False):
            gr.Examples(
                examples=[
                    ["Once upon a time, in a land far away,", 100, 0.8, 50, 0.9, 1.2, "Top-p", 5],
                    ["The future of artificial intelligence is", 80, 0.7, 40, 0.9, 1.0, "Top-k", 5],
                    ["Write a haiku about programming:", 50, 0.9, 50, 0.95, 1.0, "Temperature", 5],
                    ["Explain quantum computing in simple terms:", 150, 0.5, 20, 0.85, 1.0, "Greedy", 5],
                ],
                inputs=[prompt_input, max_length, temperature, top_k, top_p, repetition_penalty, strategy, num_beams],
            )

        gr.Markdown("""
        ### =Ú Strategy Guide

        - **Greedy**: Always pick most likely token (deterministic, fast)
        - **Temperature**: Control randomness (low = focused, high = creative)
        - **Top-k**: Sample from k most likely tokens (good for creative tasks)
        - **Top-p**: Sample from smallest set with probability e p (adaptive)
        - **Top-k + Top-p**: Combine both strategies (recommended)
        - **Beam Search**: Explore multiple hypotheses (best for translation/summarization)

        ### <¯ Recommended Settings by Task

        | Task | Strategy | Temperature | Top-k | Top-p |
        |------|----------|-------------|-------|-------|
        | Creative Writing | Top-p | 0.8 | 50 | 0.9 |
        | Factual Q&A | Greedy/Top-p | 0.3 | 20 | 0.85 |
        | Code Generation | Top-p | 0.2 | - | 0.95 |
        | Translation | Beam Search | - | - | - |
        | Chatbot | Top-p | 0.7 | 50 | 0.9 |
        """)

        # Event handlers
        generate_btn.click(
            fn=generate_text,
            inputs=[prompt_input, max_length, temperature, top_k, top_p, repetition_penalty, strategy, num_beams],
            outputs=[output_text, stats_text]
        )

        clear_btn.click(
            fn=clear_inputs,
            inputs=[],
            outputs=[prompt_input, max_length, temperature, top_k, top_p, repetition_penalty, strategy, num_beams]
        )

        # Update num_beams visibility based on strategy
        def update_beam_visibility(strategy):
            return gr.update(visible=(strategy == "Beam Search"))

        strategy.change(
            fn=update_beam_visibility,
            inputs=[strategy],
            outputs=[num_beams]
        )

    return demo


if __name__ == "__main__":
    print("=" * 70)
    print("Starting Gradio Interface")
    print("=" * 70)

    # Load model (commented out for demo)
    # load_model()

    # Create and launch interface
    demo = create_interface()

    demo.launch(
        server_name="0.0.0.0",  # Allow external access
        server_port=7860,
        share=False,  # Set to True to create public link
        inbrowser=True  # Open in browser automatically
    )
