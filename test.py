import os
from pathlib import Path

from tokenizers import Tokenizer
from datasets import load_dataset

import torch
from torch.utils.data import DataLoader

from dataset import TranslationDataset
from decode import greedy_decode
from train import get_model
from config import get_config

import sacrebleu

def get_test_ds(config):
    test_raw_ds = load_dataset(
        "parquet",
        data_files="./dataset/processed/test.parquet"
    )

    tokenizer_src = Tokenizer.from_file(
        os.path.join(config['tokenizer_path'], 'tokenizer_zh.json')
    )

    tokenizer_tgt = Tokenizer.from_file(
        os.path.join(config['tokenizer_path'], 'tokenizer_en.json')
    )

    test_ds = TranslationDataset(
        test_raw_ds,
        tokenizer_src,
        tokenizer_tgt,
        config['max_len']
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False
    )

    return test_loader, tokenizer_src, tokenizer_tgt

def run_test(model, test_loader, tokenizer_src, tokenizer_tgt, device, config, save_path):
    model.eval()

    target_texts = []
    predicted_texts = []

    with torch.no_grad(), open(save_path, 'w', encoding='utf-8') as f:
        for batch in test_loader:
            enc_input = batch['enc_input'].to(device) # (bs, max_len)
            enc_mask = batch['enc_mask'].to(device) # (bs, 1, 1, max_len)

            model_output = greedy_decode(
                model, enc_input, enc_mask,
                tokenizer_src, tokenizer_tgt,
                config['max_len'], device
            )

            src_text = batch['src_text'][0]
            tgt_text = batch['tgt_text'][0]
            model_out_text = tokenizer_tgt.decode(
                model_output.cpu().tolist()
            )

            target_texts.append(tgt_text)
            predicted_texts.append(model_out_text)

            f.write("-" * 50 + "\n")
            f.write(f"Source: {src_text}\n")
            f.write(f"Target: {tgt_text}\n")
            f.write(f"Predicted: {model_out_text}\n")

        # Compute the BLEU metric
        bleu = sacrebleu.corpus_bleu(
            predicted_texts,
            [target_texts],
            tokenize="13a",
            force=True
        )

        f.write("=" * 50 + "\n")
        f.write(f"Test BLEU: {bleu.score:.4f}\n")

    return bleu.score

def test_model(config, checkpoint_path):
    device = config['device']

    # Load test dataset and tokenizers
    test_loader, tokenizer_src, tokenizer_tgt = get_test_ds(config)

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

    # Save test results
    save_path = Path(checkpoint_path).parent.parent / "test_results.txt"

    # Run test
    bleu = run_test(
        model, test_loader, tokenizer_src, tokenizer_tgt,
        device, config, save_path
    )

    print(f"Test BLEU: {bleu:.4f}")
    print(f"Test results saved to {save_path}")

if __name__ == '__main__':
    config = get_config()
    test_model(config,  config['test_checkpoint_path'])