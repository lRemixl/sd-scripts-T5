# Merged Anime MultiCaptions V5 datasets

To export examples using a dataset TOML's caption weights, dropout, and shuffle
settings, see [Preview dataset captions](preview_dataset_captions.md).

The loader recognizes `<<<ANIME_MULTI_CAPTIONS_V5>>>` containers automatically.
For image datasets, put `<image_stem>_merged_captions.txt` beside each image and
set `use_merged_captions = true`. Images can keep their numeric or MD5 basenames;
they do not need a caption-format suffix such as `_short`.

For cached latent `.tar` datasets, store the **complete merged container** in
each matching `_metadata.jsonl` record's `caption` string, with newlines escaped
by the JSON writer. Caption selection happens at training time for both paths.

## Local latent archives

Use `python tools/pack_latents_tar.py /path/to/npz /path/to/output.tar` to create a local archive and matching `_metadata.jsonl`. The packer prefers complete `_merged_captions.txt` sidecars, then ordinary `.txt` files. Set `image_dir` to the archive or a directory of local archive/metadata pairs. Uploads and remote URIs are not supported.

## Dataset configuration

```toml
[[datasets.subsets]]
image_dir = '/path/to/images'
caption_extension = '.txt'
use_merged_captions = true
merged_caption_suffix = '_merged_captions.txt'
shuffle_caption = true
merged_caption_mode_weights = 'tags=0.15,short=0.20,json_names=0.15,min_individual_md=0.15,long_names=0.10,short+tags=0.10,few_words+vibes=0.10,chars+tags=0.05'
merged_caption_section_dropout = 'default=0.05,tags=0.10,chars=0.10,trigger=0.0,quality_tags=0.15,date_tags=0.10'
```

Use section names without a leading underscore. Supported NLP modes are:

- `min_individual_md`, `character_thoughts`, `comic_md`, `long_thoughts`
- `min_individual_json`, `json_names`, `json_no_names`
- `short`, `long_names`, `long_no_names`
- `few_words`, `vibes`, `chars`, `tags`

Set `merged_caption_mode_weights` explicitly to sample these variants. The
existing default weights reference Booru Essence modes, so a new NLP container
with `tags` would otherwise choose only `tags`.

Each comma-separated entry is one weighted candidate. `short+tags` selects both
sections together. Exactly one candidate is selected per sample access, with
weights normalized over candidates whose sections are present and non-empty.
For example, `short+tags=0.05,tags=0.05,short=0.90` gives the composite and tags
5% each when all their sections are available. If no configured mode is
available, the loader falls back to an available supported section.

Unknown sections are retained by the parser. The extra source formats listed
in the exporter documentation do not receive dedicated NLP rendering rules.

## Adding one structured field to a composite

Use the `_one_field` suffix to choose one field from a structured NLP section:

```toml
merged_caption_mode_weights = 'tags=0.90,tags+json_names_one_field=0.05,tags+min_individual_md_one_field=0.05'
merged_caption_section_dropout = 'tags=0.10,json_names_one_field=0.10,min_individual_md_one_field=0.10,trigger=0.0'
```

Supported variants are `json_names_one_field`, `json_no_names_one_field`,
`min_individual_json_one_field`, `min_individual_md_one_field`,
`character_thoughts_one_field`, `comic_md_one_field`, and
`long_thoughts_one_field`. They can also be used alone or combined with other
supported modes.

After choosing a weighted candidate, the loader picks uniformly from the
source section's non-empty **top-level** fields. JSON-like sections keep the
field label and all its content, including nested fields or numbered objects:

```text
background: An indoor room.
```

For Markdown, one top-level heading and its body are selected, with any nested
headings and lists kept inside that block. The top level is the shallowest
heading level present. Markdown without headings can use labelled fields or
numbered object blocks. Preambles without a field label/heading are omitted.
No JSON decoding is performed, and character-name keys with spaces or
punctuation are supported.

If the source section is missing or has no selectable fields, that candidate
is excluded before normalizing mode weights. Field selection happens on each
sample access, independently of `shuffle_caption`.

The variant's own dropout key, such as `json_names_one_field=0.10`, drops the
**entire selected field and its label** with probability 0.10. The base
`json_names` dropout key applies to the full-section mode; it does not change
the one-field variant. Unspecified rates use the normal `*`/`default`/
`caption_tag_dropout_rate` fallback. The selected field stays intact internally
during shuffling and moves as one composite block. Trigger, quality, and date
metadata are still added once, with normal artist-library extraction.

## Keeping a random number of structured fields

Use these modes to choose a random non-zero number of top-level fields or
Markdown heading blocks:

- `min_individual_json_select_n_fields`
- `min_individual_md_select_n_fields`
- `character_thoughts_select_n_fields`
- `long_thoughts_select_n_fields`

```toml
merged_caption_mode_weights = 'tags=0.50,tags+character_thoughts_select_n_fields=0.25,min_individual_md_select_n_fields=0.25'
merged_caption_section_dropout = 'tags=0.10,character_thoughts_select_n_fields=0.10,min_individual_md_select_n_fields=0.10,trigger=0.0'
```

With `N` eligible fields, the loader first chooses a count uniformly from
`1..N`, then uniformly chooses that many distinct fields without replacement.
Each heading/label keeps its complete matching content and nested structure.
For two fields A and B, the outcomes before dropout are:

| Kept fields | Probability |
|---|---|
| A only | 25% |
| B only | 25% |
| A and B | 50% |

For three fields, keeping one, two, or three each has probability `1/3`. Counts
have equal probability regardless of how many distinct subsets have that size.
Missing or empty sections/fields are excluded. If NLP caption filtering is
enabled, matching fields are removed before choosing the count; if every field
is filtered out, that component contributes no text while its composite and
shared metadata retain their existing behavior.

The selected variant's dropout rate applies **independently to each selected
field**, removing its label/heading together with its content. The base
section's dropout key does not affect the variant. The count is uniform before
dropout; after dropout there may be fewer fields or none. Other composite
components and trigger/quality/date metadata use their own dropout rates.

Without caption shuffling, selected fields keep their original source order.
With shuffling, whole field blocks can move; their internal contents stay
attached and unchanged. Shared metadata is added once and artist-library
extraction works as for the other merged modes.

Caption-length bucketing accounts for the equal-count probabilities. It
enumerates small field pools exactly and uses a bounded, deterministic set of
representative subsets for large pools, retaining equal total weight per count.
This length estimate does not consume training RNG; runtime selection always
uses the complete eligible field pool.

## Filtering misleading NLP descriptions in selected subsets

Enable the filter only on the desired subset and supply comma-separated words
or phrases:

```toml
[[datasets.subsets]]
image_dir = '/path/to/low-quality-images'
use_merged_captions = true
enable_nlp_caption_filter = true
nlp_caption_filter_terms = 'high resolution,high quality,clean,sharp'
merged_caption_mode_weights = 'short=0.40,json_names=0.30,tags+json_names_one_field=0.30'
```

`enable_nlp_caption_filter` defaults to `false`. Supplying terms alone does not
enable it. These settings use normal general/dataset/subset inheritance, so a
subset can explicitly opt out with `enable_nlp_caption_filter = false`. Enabling
the filter with an empty term list raises a configuration error. The same two
names are also available as command-line arguments.

Matching ignores case and uses whole words/phrases: `clean` matches `Clean`
but not `unclear` or `cleaning`. Spaces, hyphens, and underscores are equivalent
between words in a phrase, so `high resolution` also matches `high-resolution`
and `high_resolution`. Entries are literal text, not regular expressions.

For full NLP sections, matching removes the complete smallest unit used by
their shuffle/dropout renderer: prose sentences, complete list items (including
indented children), or sentences within labelled fields. For example:

```text
A person stands beside a window. The image has a clean style. The edges are blurry.
```

with `clean` in the list becomes:

```text
A person stands beside a window. The edges are blurry.
```

Empty headings and field labels are removed when all their content is removed.
A matching heading or field label removes its entire block so the label itself
cannot contradict the intended caption. Filtering runs before stochastic
shuffling and dropout, including when both are disabled.

For every NLP `_one_field` variant and Booru `scene_json_one_field`, the complete
field (label/heading and content) is checked. Matching fields are excluded before
uniform random selection, so another clean field is selected instead. The
original field is never partially repaired and then selected. If all fields
are rejected, the one-field addition is omitted; the selected candidate's other
components, weight, and shared metadata remain. Ordinary section dropout still
applies after filtering.

The filter also supports Booru Essence prose modes, with Midjourney units split
on commas or semicolons as in their renderer, and existing standalone NLP
sidecars such as `1234_short.txt`. Tag/name sections (`tags`, `chars`), shared
`trigger`/`quality_tags`/`date_tags`, caption affixes, and raw `scene_json` mode are
preserved. To change those metadata sections, use their normal dropout settings.
Artist-library lookups still use the surviving trigger sections normally.

Filtering affects training-time text, without rewriting source captions.
Merged-caption length estimates use filtered text and clean field pools; their
persistent cache is invalidated when either filter setting changes.

## Dropout and shuffling

`merged_caption_section_dropout` uses individual section names, even when a
composite is selected. `short=0.10` drops each sentence with probability 0.10;
`tags=0.10` and `chars=0.10` drop each comma-separated entry independently.
Markdown uses sentences and complete list items as dropout units. Formatted
JSON-like text processes field contents while keeping labels attached. Empty
fields and headings are removed when all their content has dropped out.

For unspecified sections, `*` or `default` supplies the dropout rate; otherwise
`caption_tag_dropout_rate` is used. `caption_dropout_rate` and
`caption_dropout_every_n_epochs` still drop the complete caption and its artist
conditioning. A composite does not have a separate dropout key.

With `shuffle_caption = true`, prose sentences/paragraphs, tag/name entries,
Markdown blocks, and labelled fields can shuffle within their structure.
In composites, surviving components are then exposed to a shared shuffle pool:
individual `tags`/`chars` entries, top-level labelled fields, Markdown heading
blocks, and prose sentences can interleave across modes. For example,
`tags+json_names+json_no_names` can put some tags before a character field,
others between background/atmosphere fields from either NLP mode, and more
afterward. No particular split is forced on every draw; these placements are
possible outcomes of the shuffle.

Each label/heading keeps its own content and nested structure. A `_one_field`
selection remains one atomic block. Each retained `_select_n_fields` field
can interleave independently. Shared artist/quality/date metadata is added once
to the same pool. Midjourney comma entries can also interleave as tags;
semicolon clauses remain intact blocks.

With no dropout and shuffling disabled, component and field order is preserved;
NLP text keeps its line breaks and indentation, with the newline spacing below.
Shared metadata is randomly placed at block boundaries even when body shuffling
is disabled. Consecutive quality/date/artist metadata and `tags`/`chars` blocks
are joined with a comma and space, for example
`masterpiece, @ artist, looking at viewer, newest`. Line breaks are retained
between prose, Markdown, and labelled-field blocks; those bodies are never
flattened to tag lists. The same joining rules are used by training and the
caption-preview exporter.

Every non-empty merged-caption line has a space before its terminating newline.
This includes field labels and Markdown headings inside retained blocks. The
space ensures adjacent text remains separated if newlines are removed by a
tokenizer. It is also restored after artist-library extraction and replacements,
and included in preview text files and deterministic caption-length estimates.

## Shared artist, quality, and date sections

`trigger`, `quality_tags`, and `date_tags` are added automatically once to every
chosen caption, including composites. Do not include them in mode expressions.
Missing metadata is simply omitted. Multiple artists are supported as separate
`@ artist` lines in `trigger`; each line uses the `trigger` dropout rate.

For artist-library conditioning, set `enable_artist_conditioning_library = true`
on the desired subsets and supply the normal training arguments:

```text
--artist_conditioning_library_path /path/to/artists.safetensors
--use_llm_as_text_encoder
--adapter_jina
--jina_adapter_cross_attn_mask
```

Surviving artist fields are removed from the text sent to Jina, and their names
are returned in `artist_conditioning_names` for library lookup. Trigger dropout,
`artist_tag_dropout_rate`, and full-caption dropout remove the corresponding
library conditioning. Cached text-encoder outputs are incompatible with this
runtime selection; cached image latents remain supported.

The `json_*` and `min_individual_json` sections are already formatted training
text, not JSON objects. They are never passed to `json.loads`. Multiline section
contents and unknown names are preserved, while missing footers, duplicate
sections, mismatched end markers, and nested begin markers raise format errors.

For `json_names` and `json_no_names`, fields whose entire value is `null` or
`none` (case insensitive, ignoring surrounding whitespace) are omitted before
dropout, shuffling, or field selection. This also applies to nested fields;
parents with no remaining content disappear. Null-only fields never count as
one-field choices, including in composites. Modes with no remaining content
are unavailable and do not receive selection weight. Ordinary captions with
the `_json_names`/`_json_no_names` filename suffix use the same cleanup.

Additional field cleanup, weighted one-field sampling, sparse tags, brief NLP,
and block shuffle/dropout policies are available as explicit opt-ins; see
[opt-in caption policies](merged_caption_opt_in.md).
