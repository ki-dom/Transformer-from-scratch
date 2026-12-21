import torch
import torch.nn as nn
from torch.utils.data import Dataset

class TranslationDataset(Dataset):
    def __init__(self, ds, tokenizer_src, tokenizer_tgt, max_len):
        self.ds = ds
        self.tokenizer_src = tokenizer_src
        self.tokenizer_tgt = tokenizer_tgt
        self.max_len = max_len

        self.sos_token = torch.tensor([tokenizer_tgt.token_to_id('[SOS]')], dtype=torch.int64)
        self.eos_token = torch.tensor([tokenizer_tgt.token_to_id('[EOS]')], dtype=torch.int64)
        self.pad_token = torch.tensor([tokenizer_tgt.token_to_id('[PAD]')], dtype=torch.int64)
    
    def __len__(self):
        return len(self.ds['train'])
    
    def __getitem__(self, index):
        src_text = self.ds['train']['translation'][index]['zh']
        tgt_text = self.ds['train']['translation'][index]['en']

        src_input_ids = self.tokenizer_src.encode(src_text).ids
        tgt_input_ids = self.tokenizer_tgt.encode(tgt_text).ids

        enc_padding_nums = self.max_len - len(src_input_ids) - 2
        dec_padding_nums = self.max_len - len(tgt_input_ids) - 1

        if enc_padding_nums < 0 or dec_padding_nums < 0:
            raise ValueError("max_len is too short")
        
        enc_input_ids = torch.cat([
            self.sos_token,
            torch.tensor(src_input_ids, dtype=torch.int64),
            self.eos_token,
            self.pad_token.repeat(enc_padding_nums), 
        ], dim=0)

        dec_input_ids = torch.cat([
            self.sos_token,
            torch.tensor(tgt_input_ids, dtype=torch.int64),
            self.pad_token.repeat(dec_padding_nums),
        ], dim=0)

        label_ids = torch.cat([
            torch.tensor(tgt_input_ids, dtype=torch.int64),
            self.eos_token,
            self.pad_token.repeat(dec_padding_nums)
        ], dim=0)

        assert enc_input_ids.shape[0] == self.max_len
        assert dec_input_ids.shape[0] == self.max_len
        assert label_ids.shape[0] == self.max_len

        enc_mask = (enc_input_ids != self.pad_token).unsqueeze(0).unsqueeze(0).type(torch.int) # (1, 1, max_len)
        dec_mask = (dec_input_ids != self.pad_token).unsqueeze(0).unsqueeze(0).type(torch.int) & causal_mask(dec_input_ids.shape[0]) # (1, max_len, max_len)

        return {
            'enc_input': enc_input_ids, # (max_len)
            'dec_input': dec_input_ids, # (max_len)
            'label': label_ids, # (max_len)
            'enc_mask': enc_mask, # (1, 1, max_len)
            'dec_mask': dec_mask, # (1, max_len, max_len)
            'src_text': src_text,
            'tgt_text': tgt_text,
        }

   
def causal_mask(size):
    mask = torch.triu(torch.ones(1, size, size), diagonal=1).type(torch.int)
    return mask == 0


