import json
import tarfile
from pathlib import Path
from io import BytesIO
import torch
import numpy as np

class FakeTokenizer:
    model_max_length = 77
    pad_token_id = 0
    eos_token_id = 2

    def __call__(self, _caption, padding, truncation, max_length, return_tensors):

        class Result:
            input_ids = torch.zeros((1, max_length), dtype=torch.long)
        return Result()

def write_latent_tar_pair(directory: Path, stem: str, member_name: str, value: float, caption=None):
    npz_buffer = BytesIO()
    np.savez(npz_buffer, latents=np.full((4, 8, 8), value, dtype=np.float16), original_size=np.asarray([64, 64]), crop_ltrb=np.asarray([0, 0, 64, 64]))
    npz_bytes = npz_buffer.getvalue()
    tar_path = directory / f'{stem}.tar'
    with tarfile.open(tar_path, 'w') as archive:
        tar_info = tarfile.TarInfo(member_name)
        tar_info.size = len(npz_bytes)
        archive.addfile(tar_info, BytesIO(npz_bytes))
    with tarfile.open(tar_path, 'r') as archive:
        tar_info = archive.getmember(member_name)
        offset_data = tar_info.offset_data
    metadata_path = directory / f'{stem}_metadata.jsonl'
    metadata_path.write_text(json.dumps({'filename': member_name, 'caption': f'caption {stem}' if caption is None else caption, 'original_size': [64, 64], 'crop_ltrb': [0, 0, 64, 64], 'bucket_reso': [64, 64], 'offset_data': offset_data, 'size': len(npz_bytes)}) + '\n', encoding='utf-8')
    return (tar_path, metadata_path)
