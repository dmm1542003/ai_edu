"""
Streamlit Web Interface for Text Generation

Interactive web app for text generation with real-time feedback.
"""

import streamlit as st
import torch
import time
from typing import Optional

# Page config
st.set_page_config(
    page_title="Text Generation Demo",
    page_icon=">",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stTextArea textarea {
        font-size: 1.1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load model and tokenizer (cached)."""
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load your model here
        # Example:
        # from transformers import GPT2LMHeadModel, GPT2Tokenizer
        # model = GPT2LMHeadModel.from_pretrained("gpt2")
        # tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        # model = model.to(device)
        # model.eval()

        st.info("Model loading code would go here. For demo, model is not loaded.")

        return None, None, device

    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None


def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_length: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    strategy: str,
    num_beams: int,
    device
):
    """Generate text from prompt."""

    if not prompt:
        return None, None

    start_time = time.time()

    if model is None:
        # Demo mode
        time.sleep(0.5)  # Simulate generation time
        generated = f"{prompt} [Model not loaded - this is a demo. Generated text would appear here with actual model.]"
        tokens_generated = max_length // 2
    else:
        # Actual generation code
        # from generation_strategies.sampling import generate_text as gen
        # generated = gen(...)
        generated = f"{prompt} (generated)"
        tokens_generated = max_length // 2

    generation_time = (time.time() - start_time) * 1000

    stats = {
        "tokens": tokens_generated,
        "time_ms": generation_time,
        "tokens_per_sec": tokens_generated / (generation_time / 1000) if generation_time > 0 else 0,
        "strategy": strategy,
        "device": str(device)
    }

    return generated, stats


def main():
    """Main application."""

    # Header
    st.markdown('<h1 class="main-header">> Text Generation Demo</h1>', unsafe_allow_html=True)
    st.markdown("Interactive interface for experimenting with text generation strategies")

    # Load model
    if 'model_loaded' not in st.session_state:
        with st.spinner("Loading model..."):
            model, tokenizer, device = load_model()
            st.session_state.model = model
            st.session_state.tokenizer = tokenizer
            st.session_state.device = device
            st.session_state.model_loaded = True

    # Sidebar - Settings
    with st.sidebar:
        st.header("™ Generation Settings")

        strategy = st.selectbox(
            "Sampling Strategy",
            ["Greedy", "Temperature", "Top-k", "Top-p", "Top-k + Top-p", "Beam Search"],
            index=3,
            help="Choose the text generation strategy"
        )

        st.divider()

        max_length = st.slider(
            "Max Length",
            min_value=10,
            max_value=500,
            value=100,
            step=10,
            help="Maximum number of tokens to generate"
        )

        temperature = st.slider(
            "Temperature",
            min_value=0.1,
            max_value=2.0,
            value=0.8,
            step=0.1,
            help="Higher values = more random output"
        )

        col1, col2 = st.columns(2)
        with col1:
            top_k = st.slider(
                "Top-k",
                min_value=1,
                max_value=100,
                value=50,
                step=1,
                help="Sample from top k tokens"
            )

        with col2:
            top_p = st.slider(
                "Top-p",
                min_value=0.0,
                max_value=1.0,
                value=0.9,
                step=0.05,
                help="Nucleus sampling threshold"
            )

        repetition_penalty = st.slider(
            "Repetition Penalty",
            min_value=1.0,
            max_value=2.0,
            value=1.0,
            step=0.1,
            help="1.0 = no penalty, higher = discourage repetition"
        )

        if strategy == "Beam Search":
            num_beams = st.slider(
                "Number of Beams",
                min_value=1,
                max_value=10,
                value=5,
                step=1,
                help="More beams = better quality but slower"
            )
        else:
            num_beams = 1

        st.divider()

        # Quick presets
        st.subheader("=Ë Quick Presets")

        if st.button("Creative Writing"):
            temperature = 0.8
            top_k = 50
            top_p = 0.9
            repetition_penalty = 1.2

        if st.button("Factual Q&A"):
            temperature = 0.3
            top_k = 20
            top_p = 0.85
            repetition_penalty = 1.0

        if st.button("Code Generation"):
            temperature = 0.2
            top_k = 50
            top_p = 0.95
            repetition_penalty = 1.0

    # Main content
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("=Ý Input")

        prompt = st.text_area(
            "Enter your prompt:",
            value="Once upon a time",
            height=200,
            placeholder="Type your prompt here..."
        )

        # Example prompts
        with st.expander("=¡ Example Prompts"):
            examples = [
                "Once upon a time, in a land far away,",
                "The future of artificial intelligence is",
                "Write a haiku about programming:",
                "Explain quantum computing in simple terms:",
                "def fibonacci(n):",
            ]

            for example in examples:
                if st.button(example, key=example):
                    prompt = example
                    st.rerun()

        generate_button = st.button("=€ Generate Text", type="primary", use_container_width=True)

    with col2:
        st.subheader("=Ä Output")

        output_placeholder = st.empty()

        if generate_button and prompt:
            with st.spinner("Generating..."):
                generated, stats = generate_text(
                    st.session_state.model,
                    st.session_state.tokenizer,
                    prompt,
                    max_length,
                    temperature,
                    top_k,
                    top_p,
                    repetition_penalty,
                    strategy,
                    num_beams,
                    st.session_state.device
                )

                if generated:
                    # Display generated text
                    output_placeholder.text_area(
                        "Generated Text:",
                        value=generated,
                        height=200,
                        disabled=True
                    )

                    # Display stats
                    st.divider()
                    st.subheader("=Ê Generation Statistics")

                    col_a, col_b, col_c = st.columns(3)

                    with col_a:
                        st.metric("Tokens Generated", stats["tokens"])

                    with col_b:
                        st.metric("Time", f"{stats['time_ms']:.1f} ms")

                    with col_c:
                        st.metric("Speed", f"{stats['tokens_per_sec']:.1f} tok/s")

                    # Additional info
                    with st.expander("9 Generation Details"):
                        st.write(f"**Strategy:** {stats['strategy']}")
                        st.write(f"**Device:** {stats['device']}")
                        st.write(f"**Temperature:** {temperature}")
                        st.write(f"**Top-k:** {top_k}")
                        st.write(f"**Top-p:** {top_p}")
                        st.write(f"**Repetition Penalty:** {repetition_penalty}")

    # Footer with strategy guide
    st.divider()

    with st.expander("=Ú Strategy Guide", expanded=False):
        st.markdown("""
        ### Sampling Strategies

        - **Greedy**: Always picks the most likely token. Fast and deterministic but can be repetitive.

        - **Temperature**: Controls randomness. Lower values (0.1-0.5) are more focused and deterministic,
          higher values (1.0-2.0) are more creative and random.

        - **Top-k**: Samples from the k most likely tokens. Good for creative tasks. Typical values: 20-50.

        - **Top-p (Nucleus)**: Samples from the smallest set of tokens with cumulative probability e p.
          More adaptive than top-k. Typical values: 0.9-0.95.

        - **Top-k + Top-p**: Combines both strategies for best results in most cases.

        - **Beam Search**: Explores multiple hypotheses simultaneously. Best for tasks with a "correct"
          output like translation or summarization.

        ### Recommended Settings by Task

        | Task | Strategy | Temperature | Top-k | Top-p | Repetition Penalty |
        |------|----------|-------------|-------|-------|--------------------|
        | Creative Writing | Top-p | 0.8 | 50 | 0.9 | 1.2 |
        | Factual Q&A | Greedy/Top-p | 0.3 | 20 | 0.85 | 1.0 |
        | Code Generation | Top-p | 0.2 | - | 0.95 | 1.0 |
        | Translation | Beam Search | - | - | - | 1.0 |
        | Chatbot | Top-p | 0.7 | 50 | 0.9 | 1.2 |
        """)

    # System info in footer
    st.divider()
    col_x, col_y, col_z = st.columns(3)

    with col_x:
        st.caption(f"=¥ Device: {st.session_state.device}")

    with col_y:
        st.caption(f"=" CUDA Available: {torch.cuda.is_available()}")

    with col_z:
        st.caption("=æ Model: Demo Mode")


if __name__ == "__main__":
    main()
