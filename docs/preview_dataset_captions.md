# Preview the captions produced by a dataset config

Run from the repository root:

```powershell
python tools/preview_dataset_captions.py --dataset-config "C:/configs/dataset-config.toml" --output-dir "C:/caption-previews/run-01" --samples-per-image 5 --limit-per-subset 100 --seed 42
```

The output must be a new or empty directory. By default the tool writes preview
text files and reports only. Add `--copy-images` to also copy matching images;
it never changes source captions, decodes images, opens latent archives, loads
models, or loads an artist-conditioning library.
Python 3.11+ needs only the standard library. Python 3.10 uses the `toml` package
already required by this repository.

The default is three independent draws for up to 100 randomly selected images
per subset. Use `--limit-per-subset 0` to process every source. The same seed,
config, and source files produce the same previews, including mode selection,
dropout, and shuffling. Source selection uses a separate random generator.

## Output

```text
run-01/
    dataset_001/subset_001/
        000001_1234.draw_001.txt
        000001_1234.draw_002.txt
        ...
    manifest.jsonl
    summary.json
```

Each `.txt` contains only the final caption text. Completely dropped captions
are retained as empty files. `manifest.jsonl` records each source image or latent
member, caption source, selected merged mode components, output path, final
caption, and artist lookup names when requested. The selected mode is recorded
before section dropout: a selected component may have no surviving text.

Adjacent tag/metadata blocks use `, ` separators, such as
`masterpiece, @ artist, looking at viewer, newest`. Artist-library extraction
removes the artist field while preserving the comma-separated remaining tags.
Prose, Markdown headings, and nested field contents retain their line breaks.
When `shuffle_caption = true`, individual tags and NLP fields/heading blocks
from all selected composite modes can interleave; whole nested fields and
one-field selections remain intact. Every non-empty line has a space before
its newline so removing newline characters does not concatenate words. The
spacing remains present after artist-library extraction.
This formatting comes from the training renderer. To update previews exported
before a renderer change, rerun into a new or empty output folder.

`summary.json` records effective inherited settings for each subset, available
and previewed source counts, sampled mode counts, and empty-caption counts.
Mode counts describe this sampled preview, not an exact distribution across the
complete training dataset.

## Copy images with matching sampled captions

To export one image/caption pair for every source:

```powershell
python tools/preview_dataset_captions.py --dataset-config "C:/configs/dataset-config.toml" --output-dir "C:/caption-previews/paired" --copy-images --samples-per-image 1 --limit-per-subset 0 --seed 42
```

Each copied image has the same stem as its sampled `.txt` file:

```text
dataset_001/subset_001/
    000001_1234.draw_001.webp
    000001_1234.draw_001.txt
```

Copies preserve the original image format and bytes without decoding or
re-encoding. Each caption draw gets its own image copy, so five draws create
five independent image/caption pairs. Completely dropped captions also retain
their corresponding image and empty `.txt` file. Existing preview outputs are
never overwritten. Subset folders and numbered filenames prevent collisions.

`manifest.jsonl` additionally records `image_source` and `image_output`, and the
summary reports the number of images copied. The output folder is excluded
from source discovery even when it is inside a recursively scanned dataset.

For latent-only NPZ/tar/metadata sources, supply an original-image directory:

```powershell
python tools/preview_dataset_captions.py --dataset-config "C:/configs/dataset-config.toml" --output-dir "C:/caption-previews/paired-latents" --copy-images --image-root "C:/original-images" --samples-per-image 1 --limit-per-subset 0
```

The tool
indexes it recursively once and matches relative stems first, then unique
basenames. A loose NPZ can also use an image with the same stem beside it.
Missing or ambiguous originals raise an error; the tool does not reconstruct
images from latents or silently copy NPZ files as images.

## Rules applied

The tool imports the shared production renderer from `library/caption_processing.py`, without importing training/ML dependencies. It uses
the defaults declared in `library/config_util.py` and the normal inheritance
order: subset settings override dataset settings, which override `[general]`.
Settings supplied only as training CLI arguments are not available in a dataset
TOML; set them in the TOML or use the preview's relevant runtime options.

It applies ordinary tag/NLP caption processing, merged mode weights and
composites, `_one_field` and `_select_n_fields` selection, caption filtering,
caption/section/tag dropout, shuffling, caption prefix/suffix, wildcards, and
token warmup. Merged sidecars are preferred when `use_merged_captions = true`.
The sidecar suffix and ordinary caption extension are configurable as in training.

`caption_tag_dropout_rate` **does apply to merged captions as the fallback**
when no section-specific rate, `*`, or `default` rate is provided. For example,
`merged_caption_section_dropout = "default=0.08,tags=0.07"` uses 0.07 for tags
and 0.08 for unspecified sections, regardless of `caption_tag_dropout_rate`.

Use `--epoch` (default 1) to exercise `caption_dropout_every_n_epochs`. `--step`
and `--max-train-steps` control token warmup when configured. `num_repeats` is
recorded but does not multiply preview files unless `--respect-repeats` is set;
that option writes `samples-per-image * num_repeats` draws per source. Subsets
with `num_repeats = 0` are skipped.

Resolution, augmentation, optimizer, image-conditioning, dataset balancing, and
other training-only settings are ignored. The preview does not build training
batches or apply `remove_filter` sample exclusion. Protected-tag files and
training-only replacement rules are not loaded.

## Artist conditioning

By default, `enable_artist_conditioning_library` is ignored so surviving artist
fields remain visible in the preview text. `artist_tag_format` is still honored:
its default is `'@ {artist}'`; examples include `'@{artist}'` and
`'by the artist: {artist}'`. Set the template in `[general]`, a dataset, or an
individual subset, following ordinary inheritance.

Artist fields receive only `artist_tag_dropout_rate`. If it is absent, they
receive that subset's `caption_tag_dropout_rate` instead. Merged section/dropout
and NLP sentence dropout do not apply a second artist-dropout decision. This
applies whether artists remain in text or become library rows. For example,
`caption_tag_dropout_rate = 1.0` with `artist_tag_dropout_rate = 0.0` removes other
tags and retains artists. Full-caption dropout still removes all conditioning.
Mode/field selection still controls which artists are eligible.

Add `--honor-artist-library` to respect each subset's
`enable_artist_conditioning_library` flag. On enabled subsets, the final text has
artist fields removed, and `artist_conditioning_names` in `manifest.jsonl`
contains the surviving library lookup names. The tool uses the production
caption renderer but does not load embeddings or check library membership.
Neither previewing nor training needs the old `keep_artist_tags` workaround.

## Local data paths

Absolute paths are used as supplied. Relative dataset paths resolve beside the
TOML by default. To match a training run that resolves paths from another working
directory, pass that directory with `--data-root`.

Supported sources are local image directories, cached NPZ files with sidecars,
local latent `.tar` files with matching `_metadata.jsonl`, and JSON/JSONL metadata
supplied as `metadata_file`. Downloaded tar directories are supported with
`downloaded_huggingface_tar = true`. Remote URIs and fine-tuning JSON/Parquet
metadata are not supported by this preview tool.

Image directories are scanned non-recursively, as in normal training. Use
`--recursive` to include images in subdirectories explicitly. Missing sidecars
use `class_tokens` or an empty caption and are counted in the summary.


`merged_caption_nlp_header_dropout` uses the training renderer's block-aware
header removal. JSON/JSONL metadata with wildcard captions and tags is composed
the same way as training; `cache_info=true` honors cached DreamBooth captions.
Selected-caption target calibration is a training startup step. To preview its
fitted distribution, copy the weights from its saved `.weights.toml` snippet
into a preview config, keeping the other subset settings.
