"""
Simple text generation script for NanoGPT
"""

import torch
from nanogpt import NanoGPT

# Load model
checkpoint = torch.load('nanogpt_model.pt', map_location='cpu')
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Create model
model = NanoGPT(vocab_size=checkpoint['vocab_size'])
model.load_state_dict(checkpoint['model'])
model = model.to(device)
model.eval()

# Tokenizer
stoi = checkpoint['stoi']
itos = checkpoint['itos']
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

print("NanoGPT Text Generator")
print("=" * 60)

# Interactive mode
while True:
    prompt = input("\n🤖 Prompt (or 'quit'): ").strip()

    if prompt.lower() in ['quit', 'exit', 'q']:
        break

    if not prompt:
        prompt = " "  # Start with space

    # Encode prompt
    context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)

    # Generate
    print("\n📝 Generating...\n")
    with torch.no_grad():
        output = model.generate(context, max_new_tokens=200, temperature=0.8)

    text = decode(output[0].tolist())
    print(text)
    print("\n" + "-" * 60)

print("\nGoodbye!")
