import os

from tokenizers import Tokenizer

import torch

from decode import greedy_decode
from train import get_model
from config import get_config

import readline

def load_model(config, checkpoint_path):
    device = config['device']

    # Load tokenizers
    tokenizer_src = Tokenizer.from_file(
        os.path.join(config['tokenizer_path'], 'tokenizer_zh.json')
    )

    tokenizer_tgt = Tokenizer.from_file(
        os.path.join(config['tokenizer_path'], 'tokenizer_en.json')
    )

    # Build model
    model = get_model(
        config,
        tokenizer_src.get_vocab_size(),
        tokenizer_tgt.get_vocab_size()
    )

    # Load checkpoint
    print(f"Loading checkpoint from {checkpoint_path}")

    state = torch.load(
        checkpoint_path,
        map_location='cpu',
        weights_only=True
    )

    model.load_state_dict(state['model_state_dict'])
    model = model.to(device)
    model.eval()

    return model, tokenizer_src, tokenizer_tgt

@torch.no_grad()
def translate(model, text, tokenizer_src, tokenizer_tgt, device, config):
    # Special tokens
    sos_token = tokenizer_src.token_to_id('[SOS]')
    eos_token = tokenizer_src.token_to_id('[EOS]')
    pad_token = tokenizer_src.token_to_id('[PAD]')

    # Tokenization
    src_input_ids = tokenizer_src.encode(text).ids

    if len(src_input_ids) + 2 > config['max_len']:
        raise ValueError("Input sentence is too long")

    # Encoder input
    enc_input_ids = [sos_token] + src_input_ids + [eos_token]

    enc_input = torch.tensor(
        enc_input_ids,
        dtype=torch.int64
    ).unsqueeze(0).to(device) # (1, seq_len)

    # Encoder mask
    enc_mask = (enc_input != pad_token).unsqueeze(1).unsqueeze(1).int()
    # (1, 1, 1, seq_len)

    # Greedy decode
    model_output = greedy_decode(
        model, enc_input, enc_mask,
        tokenizer_src, tokenizer_tgt,
        config['max_len'], device
    )

    # Decode token IDs
    model_out_text = tokenizer_tgt.decode(
        model_output.cpu().tolist()
    )

    return model_out_text

def infer_model(config, checkpoint_path):
    device = config['device']

    # Load model and tokenizers
    model, tokenizer_src, tokenizer_tgt = load_model(
        config, checkpoint_path
    )

    print("Model loaded successfully.")
    print(f"Device: {device}")
    print("Enter 'exit' or 'quit' to stop.")
    print("-" * 50)

    while True:
        text = input("Source: ").strip()

        if text.lower() in ['exit', 'quit']:
            break

        if not text:
            continue

        try:
            predicted_text = translate(
                model, text, tokenizer_src, tokenizer_tgt,
                device, config
            )

            print(f"Predicted: {predicted_text}")
            print("-" * 50)

        except ValueError as e:
            print(e)

if __name__ == '__main__':
    config = get_config()
    infer_model(config, config['test_checkpoint_path'])