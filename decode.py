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


def beam_search_decode(model, enc_input, enc_mask, tokenizer_src, tokenizer_tgt,
                       max_len, device, beam_size=4, length_penalty=0.6):

    sos = tokenizer_tgt.token_to_id('[SOS]')
    eos = tokenizer_tgt.token_to_id('[EOS]')

    # Encoder
    enc_output = model.encode(enc_input, enc_mask) # (1, src_len, d_model)

    # Initialize beams
    beams = torch.full(
        (1, 1),
        sos,
        dtype=enc_input.dtype,
        device=device
    )
    scores = torch.zeros(1, device=device)
    lengths = torch.zeros(1, dtype=torch.long, device=device)
    finished = torch.zeros(1, dtype=torch.bool, device=device)

    for _ in range(max_len - 1):
        k = beams.size(0)

        # Decoder mask
        dec_mask = causal_mask(beams.size(1)).to(device)

        # Decoder
        out = model.decode(
            beams,
            enc_output.expand(k, -1, -1),
            enc_mask.expand(k, -1, -1, -1),
            dec_mask
        ) # (k, seq_len, d_model)

        # Compute log probabilities
        logits = model.project(out[:, -1, :]) # (k, vocab_size)
        log_probs = torch.log_softmax(logits, dim=-1)

        # Keep finished beams
        log_probs[finished] = -torch.inf
        log_probs[finished, eos] = 0

        # Compute cumulative scores
        candidates = scores[:, None] + log_probs

        # Length penalty
        next_lengths = lengths + (~finished).long()
        penalty = ((5 + next_lengths.float()) / 6) ** length_penalty
        ranked = candidates / penalty[:, None]

        # Select top-k candidates
        vocab_size = logits.size(1)
        indices = ranked.flatten().topk(
            min(beam_size, vocab_size)
        ).indices

        # Get parent beam indices and next token IDs
        parents = indices // vocab_size
        tokens = indices % vocab_size

        # Update beams
        beams = torch.cat(
            [beams[parents], tokens[:, None]], dim=1
        )

        scores = candidates.flatten()[indices]
        lengths = next_lengths[parents]
        finished = finished[parents] | (tokens == eos)

        # Early stopping
        if finished.all():
            break

    # Return the best sequence
    return beams[0, :lengths[0].item() + 1]


def decode(model, enc_input, enc_mask, tokenizer_src, tokenizer_tgt, config, device):

    if config['decode_method'] == 'greedy':
        return greedy_decode(
            model, enc_input, enc_mask,
            tokenizer_src, tokenizer_tgt,
            config['max_len'], device
        )

    elif config['decode_method'] == 'beam_search':
        return beam_search_decode(
            model, enc_input, enc_mask,
            tokenizer_src, tokenizer_tgt,
            config['max_len'], device,
            beam_size=config['beam_size'],
            length_penalty=config['length_penalty']
        )

    else:
        raise ValueError("Unknown decode method")