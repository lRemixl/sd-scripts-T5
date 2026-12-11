from types import SimpleNamespace
from library.caption_processing import process_caption

def _load_caption_functions():
    return process_caption

def _subset(**overrides):
    values = dict(caption_prefix=None, caption_suffix=None, caption_dropout_rate=0.0, caption_dropout_every_n_epochs=0, caption_tag_dropout_rate=0.0, artist_tag_dropout_rate=0.0, enable_artist_conditioning_library=False, enable_wildcard=False, shuffle_caption=False, move_tags_to_front_for_long_captions=False, preserve_anatomy_labels_on_dropout=False, anatomy_specific_tags=None, token_warmup_step=0, token_warmup_min=1, caption_separator=',', keep_tokens=0, keep_tokens_separator=None, secondary_separator=None, merged_caption_mode_weights='', merged_caption_section_dropout='')
    values.update(overrides)
    return SimpleNamespace(**values)

def _dataset():
    return SimpleNamespace(current_epoch=1, current_step=0, max_train_steps=100, log_caption_dropout=False, log_caption_tag_dropout=False, replacements={})
