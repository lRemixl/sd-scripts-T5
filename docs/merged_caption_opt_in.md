# Opt-in caption policies

Existing dataset configs retain their existing selection, shuffling, dropout,
and RNG behavior. The controls below apply to merged captions; they do not
rewrite source files or change ordinary caption processing. The exact null-only
cleanup already supported for `json_names`/`json_no_names` remains in place.

Use `config_examples/jina/dataset-merged.toml` as an experimental
starting point. All settings inherit through general, dataset, and subset
scopes using the usual precedence. They are dataset TOML settings.

## Additional dataset tags

Add custom tags to every selected caption through the same shared-tag path as
quality/date metadata:

```toml
[[datasets.subsets]]
image_dir = 'C:/dataset'
use_merged_captions = true
merged_caption_extra_tags = "custom dataset tag, another tag"
merged_caption_section_dropout = "default=0.10,extra_tags=0.15"
```

`merged_caption_extra_tags` defaults to an empty string. Separate tags with
commas (newlines also work); empty and duplicate entries are ignored. Each tag
independently uses the `extra_tags` dropout rate, falling back to `default`, then
`caption_tag_dropout_rate` if no default is configured. Thus `extra_tags=0.15`
drops each added tag with 15% probability; use zero to keep it whenever the full
caption survives. Preserve any existing dropout keys when adding this setting.

The additions apply to all merged mode families and composites, including
Booru V1/V2, one-field, select-N, sparse tags, and brief NLP. They are not mode
candidates and need no entry in `merged_caption_mode_weights`. With shuffling
enabled they can move with other shared tags; adjacent tags remain comma-space
separated. They remain independently controlled even if a body block drops.
Full-caption dropout still removes everything. An exact matching atom in the
source tag body is handled as shared metadata rather than duplicated. NLP term
filtering does not filter these tags. Normal artist extraction still applies
if an added tag is an explicit `@ artist` field.

The setting inherits through general/dataset/subset scopes. Preview output and
deterministic length estimates include the additions, and persistent length
caches are invalidated. Standalone non-merged captions are unaffected.

## Useful fields

`merged_caption_field_preset = "visual"` enables recursive cleanup of Anime
MultiCaptions structured JSON-like and Markdown sections. It excludes labels
matching `watermark*`, `signature*`, `artist_signature*`, `bounding_box`, and
`face_bounding_box`. It also excludes `texts` blocks beginning with standalone
`None`/`null`, optionally followed by sentence punctuation or a parenthetical explanation.
`None of the writing is legible` stays intact. Empty parents disappear.

`merged_caption_field_exclude = "label_glob,another_glob"` adds exclusions.
Labels are case-insensitive, with heading markers/leading numbering removed
and spaces/hyphens converted to underscores. Globs match labels at any depth.
These controls leave raw Booru scene JSON, tags, and shared metadata alone.

`merged_caption_field_weights = "character_*=3,background=2,texts=0.5"` controls
sampling in `_one_field` modes. The visual preset uses character fields = 3,
general/background = 2, texts = 0.5, and other fields = 1. Overrides take
precedence, with the last matching override winning. Zero means unavailable
for one-field selection, while the field remains in full modes unless excluded.
Weights must be finite and non-negative. Arbitrary character-name labels keep
weight 1 unless an explicit rule matches them; no semantic classifier is used.

Exclusions affect full modes, one-field, select-N, and composites before mode
eligibility. A mode whose entire usable pool disappears receives no selection
weight. Select-N still chooses counts uniformly, then samples uniformly among
the cleaned fields. One-field weights do not affect select-N. The existing
term-based NLP filter retains its original semantics, including its empty
placeholder when all sampled field options are rejected after mode selection.

## Concise modes

New virtual modes activate only when selected in `merged_caption_mode_weights`.
They work alone or in composites such as `tags_sparse+nlp_brief`.

`tags_sparse` uses the original tags, removing duplicated shared metadata first.
It protects names that match the `chars` section, subject counts (`1girl`,
`6+girls`, `multiple boys`, `solo`, etc.), and exact tags listed in
`merged_caption_sparse_protected_tags`. Name matching ignores case and treats
spaces/underscores equivalently. Rendered spelling remains unchanged.

The mode drops unprotected tags using its section dropout rate, then samples
without replacement to a uniformly selected count between
`merged_caption_sparse_tag_min` (8) and `merged_caption_sparse_tag_max` (24).
Both must be positive, and minimum must not exceed maximum. Protected tags can
exceed the budget and survive that mode's tag dropout. With shuffling disabled,
retained tags preserve source order. No automatic action/category classifier
is introduced; protect important action tags explicitly if needed.

`nlp_brief` prefers `few_words`, then `short`, then `long_no_names`. After enabled
term filtering it takes the opening complete sentences, in order, up to
`merged_caption_brief_max_sentences` (2) and `merged_caption_brief_max_words`
(40). If the first sentence cannot fit, it tries the next source; it never cuts
a sentence or jumps to a later sentence. A punctuation-free phrase is accepted.
If no source fits, the mode is unavailable. Existing fallback selection still
applies if every configured mode is unavailable, so fallback captions can exceed
the brief word limit. This is extraction, not model-generated summarization.

Dropout keys match mode names exactly: `tags_sparse` and `nlp_brief` each use
their own key, otherwise `default`. Brief captions drop atomically. Shared
trigger/quality/date dropout and artist extraction work as before. Duplicate
components and `tags+tags_sparse` are rejected to prevent duplicated content.

## Block policies

`merged_caption_nlp_shuffle = "blocks"` preserves sentence order and nested
content within top-level fields, Markdown sections, or prose paragraphs.
`shuffle_caption` remains the master switch. Composites can interleave tags
between these intact blocks. The default `"legacy"` preserves existing behavior.

`merged_caption_nlp_dropout_unit = "block"` applies the mode's existing rate once
per top-level block. It removes entire nested content with its parent. The
default `"legacy"` preserves the existing hierarchical dropout. The two policies
are independent. No body is forcibly restored when dropout removes everything.
Shared metadata remains independently controlled, so metadata-only text can result.

Use exact dropout keys: `character_thoughts_one_field` does not inherit the rate
for `character_thoughts`. Default quality rates, full-caption dropout, and artist
conditioning are not changed by these policies.

## Preview and validation

```powershell
python tools/preview_dataset_captions.py --dataset-config config_examples/jina/dataset-merged.toml --output-dir previews/visual --samples-per-image 3 --limit-per-subset 100 --honor-artist-library --analyze
```

Optionally pass `--tokenizer-path C:/path/to/tokenizer.json` for local token-length
statistics. No models are loaded. Add `--copy-images` for paired images and text.

Analysis adds word/token distributions, availability-normalized expected mode
counts, actual surviving components, selected/removed fields, sparse counts,
brief-source counts, empty/metadata-only outputs, and heuristic text warnings to
`summary.json`. Per-draw details appear in `manifest.jsonl`. Analysis does not
consume training RNG.
Removed-field counts cover cleanup of all source sections per render, including
sections not ultimately selected. Selected fields and surviving components are
reported separately. A missing sidecar is an unresolved caption source; normal
preview source-discovery errors still fail clearly. The summary records whether
artist extraction was honored. Expected counts precede dropout and cover one
pass over previewed sources, not an entire training schedule. Fallback sources
are counted separately. Do not interpret heuristic warnings as verified errors.

Deterministic caption-length estimates share cleanup and one-field weights.
Sparse estimates use at most 128 representative subsets and a private fixed
RNG, spread across possible counts. Runtime dropout/shuffling remain estimates.
The persistent cache includes new settings and uses a new algorithm version.

Use the report to measure achieved proportions: availability varies per image,
so raw weights are not dataset-wide percentages. Compare sparse, brief, mixed,
and detailed prompts under a fixed-seed inference test before adopting a recipe.
Cleanup is deliberately structural: reasoning sentences with useful identities
are reported, not automatically rewritten or discarded.



## Structured NLP header dropout

`merged_caption_nlp_header_dropout = 0.2` independently removes top-level field
labels/headings from selected structured NLP blocks in mixed/composite captions.
It defaults to zero. Values must be finite numbers between zero and one.
For example, `background: A room.` can become `A room.` while nested labels,
list items, indentation and body content remain intact. Standalone full NLP
modes retain their original headings. Ordinary prose containing colons, tag
fields, artist triggers and shared quality/date metadata are preserved.

The renderer applies this after selection, body dropout and shuffling. A separate
reproducible RNG stream avoids changing subsequent caption-selection/dropout
randomness. Caption previews and length estimates honor it; length estimation
uses a deterministic representative outcome without consuming training RNG.

## Selected-caption mix targets

`merged_caption_target_proportions` optionally fits the existing selection weights
against each subset's available caption modes and repeat counts. Use, for example,
`tags_only=0.2,nlp_only=0.3,mixed=0.5`, or exact mode/composite proportions.
The setting is empty/off by default. Calibration is resumable and cached; infeasible
targets fail with a report instead of silently changing sampling or oversampling
images. These are expected **selected modes before dropout**, not exact final
caption quotas. See [caption mix targets](selected_caption_targets.md).
