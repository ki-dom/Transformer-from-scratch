import torch

from dataset import causal_mask

def greedy_decode(model, enc_input, enc_mask, tokenizer_src, tokenizer_tgt, max_len, device):
    sos_ids = tokenizer_tgt.token_to_id('[SOS]')
    eos_ids = tokenizer_tgt.token_to_id('[EOS]')

    enc_output = model.encode(enc_input, enc_mask) # (bs, max_len, d_model)
    dec_input = torch.ones(1, 1).fill_(sos_ids).type_as(enc_input).to(device) # (1, 1)

    while(True):
        if dec_input.size(1) == max_len:
            break
        
        dec_mask = causal_mask(dec_input.size(1)).type_as(enc_mask).to(device)
        out = model.decode(dec_input, enc_output, enc_mask, dec_mask) # (1, len, d_model)

        logits = model.project(out) # (1, len, tgt_vocab_size)
        logits = logits[:, -1, :] # (1, tgt_vocab_size)
        next_ids = logits.argmax(dim=-1) # (1)
        dec_input = torch.cat([dec_input, next_ids.unsqueeze(1)], dim=1) # (1, len + 1)

        if next_ids.item() == eos_ids:
            break
    return dec_input.squeeze(0) # (len)