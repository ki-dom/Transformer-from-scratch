import os
import random
import logging
from datetime import datetime
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import WordLevel, BPE
from tokenizers.trainers import WordLevelTrainer, BpeTrainer
from tokenizers.pre_tokenizers import Whitespace, BertPreTokenizer
from tokenizers.decoders import BPEDecoder

from datasets import load_dataset

from dataset import TranslationDataset
from decode import greedy_decode

import torch
from torch.utils.data import DataLoader
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR

from model import build_transformer

from config import get_config

import torchmetrics

import math

import matplotlib.pyplot as plt
    

def run_validation(model, valid_loader, tokenizer_src, tokenizer_tgt, device, logger, config, epoch, time):
    model.eval()

    source_texts = []
    target_texts = []
    predicted_texts = []

    with torch.no_grad():
        for batch in valid_loader:
            enc_input = batch['enc_input'].to(device) # (bs, max_len)
            enc_mask = batch['enc_mask'].to(device) # (bs, 1, 1, max_len)

            model_output = greedy_decode(model, enc_input, enc_mask, tokenizer_src, tokenizer_tgt, config['max_len'], device)

            src_text = batch['src_text'][0]
            tgt_text = batch['tgt_text'][0]
            model_out_text = tokenizer_tgt.decode(model_output.detach().cpu().numpy())

            source_texts.append(src_text)
            target_texts.append(tgt_text)
            predicted_texts.append(model_out_text)

            with open(os.path.join(config['experiment_path'], f'{time}', 'valid_results.txt'), 'a', encoding='utf-8') as f:
                f.write("-" * 50 + "\n")
                f.write(f"Epoch: {epoch}\n")
                f.write(f"Source: {src_text}\n")
                f.write(f"Target: {tgt_text}\n")
                f.write(f"Predicted: {model_out_text}\n")
                f.write("-" * 50 + "\n")

    # Evaluate the character error rate
    # Compute the char error rate 
    metric = torchmetrics.CharErrorRate()
    cer = metric(predicted_texts, target_texts)

    # Compute the word error rate
    metric = torchmetrics.WordErrorRate()
    wer = metric(predicted_texts, target_texts)

    # Compute the BLEU metric
    metric = torchmetrics.BLEUScore()
    bleu = metric(predicted_texts, [[text] for text in target_texts])

    return cer.item(), wer.item(), bleu.item()


def get_all_sentences(ds, lang):
    for item in ds['train']['translation']:
        yield item[lang]

def get_or_build_tokenizer(config, ds, lang):
    tokenizer_path = os.path.join(config['tokenizer_path'], f"tokenizer_{lang}.json")
    if lang == 'en':
        if not os.path.exists(tokenizer_path):
            os.makedirs(os.path.dirname(tokenizer_path), exist_ok=True)
            tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
            tokenizer.pre_tokenizer = BertPreTokenizer()
            tokenizer.decoder = BPEDecoder(suffix="</w>")
            trainer = BpeTrainer(special_tokens=['[UNK]', '[SOS]', '[EOS]', '[PAD]'], min_frequency=2, end_of_word_suffix="</w>")
            tokenizer.train_from_iterator(get_all_sentences(ds, lang), trainer=trainer)
            tokenizer.save(tokenizer_path)
        else:
            tokenizer = Tokenizer.from_file(tokenizer_path)
    elif lang == 'zh':
        if not os.path.exists(tokenizer_path):
            os.makedirs(os.path.dirname(tokenizer_path), exist_ok=True)
            tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
            tokenizer.pre_tokenizer = BertPreTokenizer()
            trainer = BpeTrainer(special_tokens=['[UNK]', '[SOS]', '[EOS]', '[PAD]'], min_frequency=2)
            tokenizer.train_from_iterator(get_all_sentences(ds, lang), trainer=trainer)
            tokenizer.save(tokenizer_path)
        else:
            tokenizer = Tokenizer.from_file(tokenizer_path)
    else:
        raise ValueError("Wrong language")
    return tokenizer

def get_ds(config, logger):
    train_raw_ds = load_dataset("parquet", data_files="./dataset/processed/train.parquet")
    valid_raw_ds = load_dataset("parquet", data_files="./dataset/processed/valid.parquet")

    tokenizer_src = get_or_build_tokenizer(config, train_raw_ds, 'zh')
    tokenizer_tgt = get_or_build_tokenizer(config, train_raw_ds, 'en')

    train_ds = TranslationDataset(train_raw_ds, tokenizer_src, tokenizer_tgt, config['max_len'])
    valid_ds = TranslationDataset(valid_raw_ds, tokenizer_src, tokenizer_tgt, config['max_len'])
    logger.info(f"examples of training dataset: {len(train_ds)}")
    logger.info(f"examples of validation dataset: {len(valid_ds)}")

    train_loader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=1, shuffle=False)

    return train_loader, valid_loader, tokenizer_src, tokenizer_tgt

def get_model(config, src_vocab_size, tgt_vocab_size):
    model = build_transformer(
    src_vocab_size,
    tgt_vocab_size,
    config['max_len'],
    config['max_len'],
    d_model=config['d_model'],
    N=config['N'],
    h=config['h'],
    dff=config['dff'],
    dropout=config['dropout']
)
    return model

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def create_logger(config, time):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    if not logger.handlers:
        log_dir = os.path.join(config['experiment_path'], f'{time}')
        os.makedirs(log_dir, exist_ok=True)

        file_handler = logging.FileHandler(os.path.join(log_dir, 'logs.log'))
        file_handler.setLevel(logging.INFO)
        
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
    
    return logger

def get_warmup_cosine_scheduler(optimizer, warmup_steps, total_steps, base_lr, start_lr, end_lr):
    start_factor = start_lr / base_lr
    end_factor = end_lr / base_lr

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            # warmup: start_lr -> base_lr
            progress = float(current_step) / float(max(1, warmup_steps))
            return start_factor + (1.0 - start_factor) * progress

        # cosine decay: base_lr -> end_lr
        progress = (current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(progress, 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return end_factor + (1.0 - end_factor) * cosine

    return LambdaLR(optimizer, lr_lambda)

def plot_curve(x, y, xlabel, ylabel, title, save_path):
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        x, y,
        color='royalblue',
        linewidth=1.2,
        marker='o' if xlabel == 'Epoch' else None,
        markersize=4
    )

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14)

    ax.grid(True, linestyle='--', alpha=0.4)

    fig.tight_layout()
    fig.savefig(save_path, dpi=200)

    plt.close(fig)

def train_model(config):
    time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    logger = create_logger(config, time)
    logger.info(config)

    # Create figure directory
    figure_dir = Path(config['experiment_path']) / time / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    set_seed(config['seed'])

    device = config['device']

    train_loader, valid_loader, tokenizer_src, tokenizer_tgt = get_ds(config, logger)

    model = get_model(config, tokenizer_src.get_vocab_size(), tokenizer_tgt.get_vocab_size()).to(device)
    parameters = count_parameters(model)
    logger.info(f"The model has {parameters} parameters")

    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])

    total_steps = len(train_loader) * config['num_epochs']
    warmup_steps = total_steps * config['warmup_ratio']
    scheduler = get_warmup_cosine_scheduler(
        optimizer,
        warmup_steps,
        total_steps,
        config['lr'],
        config['start_lr'],
        config['end_lr'],
    )

    start_epoch = 0
    global_step = 0

    # Training metrics
    steps = []
    loss_list = []
    lr_list = []

    # Validation metrics
    epochs = []
    cer_list = []
    wer_list = []
    bleu_list = []

    if config['resume_path'] is not None:
        logger.info(f"Resume training from {config['resume_path']}")
        state = torch.load(config['resume_path'])
        model.load_state_dict(state['model_state_dict'])
        optimizer.load_state_dict(state['optimizer_state_dict'])
        scheduler.load_state_dict(state['scheduler_state_dict'])
        start_epoch = state['epoch'] + 1
        global_step = state['global_step']
    else:
        logger.info("Starting training from scratch")

    loss_fn = nn.CrossEntropyLoss(ignore_index=tokenizer_tgt.token_to_id('[PAD]'), reduction='mean').to(device)

    for epoch in range(start_epoch, config['num_epochs']):
        model.train()
        for batch in train_loader:
            enc_input = batch['enc_input'].to(device) # (bs, max_len)
            dec_input = batch['dec_input'].to(device) # (bs, max_len)
            enc_mask = batch['enc_mask'].to(device) # (bs, 1, 1, max_len)
            dec_mask = batch['dec_mask'].to(device) # (bs, 1, max_len, max_len)
            label = batch['label'].to(device) # (bs, max_len)

            enc_output = model.encode(enc_input, enc_mask) # (bs, max_len, d_model)
            dec_output = model.decode(dec_input, enc_output, enc_mask, dec_mask) # (bs, max_len, d_model)
            logits = model.project(dec_output) # (bs, max_len, tgt_vocab_size)

            loss = loss_fn(logits.view(-1, logits.shape[-1]), label.view(-1))

            lr = optimizer.param_groups[0]['lr']

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            global_step += 1

            # Record training metrics
            if global_step % 10 == 0:
                logger.info(f"Training Epoch: {epoch}, Global step: {global_step}, LR: {lr:.2e}, Loss: {loss.item():.4f}")
                steps.append(global_step)
                loss_list.append(loss.item())
                lr_list.append(lr)

        # Save training curves
        plot_curve(steps, loss_list, "Global Step", "Loss",
                   "Training Loss", figure_dir / "train_loss.png")

        plot_curve(steps, lr_list, "Global Step", "Learning Rate",
                   "Learning Rate Schedule", figure_dir / "learning_rate.png")

        save_file = os.path.join(config['experiment_path'], f'{time}', 'checkpoint',f'model_epoch_{epoch}.pt')
        os.makedirs(os.path.dirname(save_file), exist_ok=True)
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'global_step': global_step
        }, save_file)

        cer, wer, bleu = run_validation(
            model, valid_loader, tokenizer_src, tokenizer_tgt,
            device, logger, config, epoch, time
        )

        # Record validation metrics
        epochs.append(epoch + 1)
        cer_list.append(cer)
        wer_list.append(wer)
        bleu_list.append(bleu)

        # Save validation curves
        plot_curve(epochs, cer_list, "Epoch", "CER",
                   "Character Error Rate", figure_dir / "cer.png")

        plot_curve(epochs, wer_list, "Epoch", "WER",
                   "Word Error Rate", figure_dir / "wer.png")

        plot_curve(epochs, bleu_list, "Epoch", "BLEU",
                   "BLEU Score", figure_dir / "bleu.png")

if __name__ == '__main__':
    config = get_config()
    train_model(config)



    





