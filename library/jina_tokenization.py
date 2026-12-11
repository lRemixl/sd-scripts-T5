"""CPU-only Jina caption tokenization shared by live and worker paths."""

import math

import torch


def prepare_jina_text_inputs(tokenizer, texts, max_length):
    if not isinstance(max_length, int) or not 1 <= max_length <= 1024:
        raise ValueError("Jina max_length must be an integer from 1 through 1024")
    inputs = tokenizer([str(text) for text in texts], padding=True, truncation=True,
                       max_length=max_length, return_tensors="pt")
    inputs = {key: value[:, :max_length] for key, value in inputs.items()}
    batch_size, length = inputs["input_ids"].shape
    padding = math.ceil(length / 77) * 77 - length
    if padding:
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id or 0
        for key, value in list(inputs.items()):
            fill = pad_id if key == "input_ids" else 0
            pad = torch.full((batch_size, padding), fill, dtype=value.dtype)
            inputs[key] = torch.cat([value, pad], dim=1)
    return inputs
