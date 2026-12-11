"""Shared caption metadata reader for training and model-free previews."""

import json
from pathlib import Path


def load_dataset_metadata(path, image_dir=None, *, resolve_filenames=True):
    """Read Kohya JSON maps or JSONL records with filename/caption/tags fields."""
    path = Path(path)
    if path.suffix.lower() != '.jsonl':
        metadata = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(metadata, dict) or any(not isinstance(value, dict) for value in metadata.values()):
            raise ValueError(f'Expected an image-key-to-metadata JSON object: {path}')
        return metadata
    metadata = {}
    base = Path(image_dir) if image_dir else path.parent
    with path.open(encoding='utf-8-sig') as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f'Invalid JSON at {path}:{number}: {error.msg}') from error
            if not isinstance(record, dict):
                raise ValueError(f'Expected a metadata object at {path}:{number}')
            filename = record.get('filename')
            if not isinstance(filename, str) or not filename.strip():
                raise ValueError(f'Missing filename at {path}:{number}')
            for field in ('caption', 'tags'):
                if record.get(field) is not None and not isinstance(record[field], str):
                    raise ValueError(f'{field} must be text at {path}:{number}')
            key = str((base / filename).resolve()) if resolve_filenames else filename
            if key in metadata:
                raise ValueError(f'Duplicate filename at {path}:{number}: {filename}')
            record = dict(record)
            if 'train_resolution' not in record and 'bucket_reso' in record:
                record['train_resolution'] = record['bucket_reso']
            metadata[key] = record
    return metadata


def caption_from_metadata(record, caption_separator=',', enable_wildcard=False):
    """Compose caption/tags exactly as FineTuningDataset does, including wildcards."""
    caption, tags = record.get('caption'), record.get('tags')
    if caption is None:
        caption, tags = tags, None
    if enable_wildcard:
        if tags is not None:
            tags = tags.replace('\n', caption_separator)
        if caption is not None and tags is not None:
            caption = '\n'.join(f'{line}{caption_separator}{tags}' for line in caption.split('\n') if line.strip())
    elif tags:
        caption = caption_separator.join(part for part in (caption, tags) if part)
    return caption or ''
