# Per-subset selected-caption target proportions

Set `merged_caption_target_proportions` on an individual subset to calibrate
its selected caption modes against its actual available sections. The empty
string is the default and leaves existing weight selection unchanged.

```toml
[[datasets]]
resolution = 1024

[[datasets.subsets]]
image_dir = "C:/datasets/merged-pairs"
use_merged_captions = true

# Relative preferences among candidate modes, not dataset-wide percentages.
merged_caption_mode_weights = """
tags=1,
short=2,
json_names=1,
tags+short=2,
tags+json_names_one_field=3
"""

# Desired percentages of selected modes within THIS subset.
merged_caption_target_proportions = "tags_only=0.10,nlp_only=0.40,mixed=0.50"

# Optional; use persistent storage if your training environment is temporary.
# merged_caption_target_cache_dir = "D:/training-caches/caption-targets"
# merged_caption_target_tolerance = 0.005

[[datasets.subsets]]
image_dir = "C:/datasets/another-subset"
use_merged_captions = true
merged_caption_mode_weights = "tags=0.5,short=0.5"
# No target proportions: existing behavior, no calibration.
```

`tags_only` includes `tags`, `tags_sparse`, `chars`, and combinations containing
only those tag components. `mixed` combines at least one tag component with at
least one other body component. `nlp_only` contains no tag component; it includes
plain, structured, one-field and select-N NLP modes. Shared artist/quality/date
metadata does not affect classification. Missing family entries mean zero;
provided fractions must be finite, nonnegative and sum to one. Omitted families
with zero targets are disabled in the fitted recipe if feasible.

Alternatively, give exact mode/composite targets. Every positive-weight
candidate must then have an entry; do not mix family names with mode names:

```toml
merged_caption_mode_weights = "tags=1,short=1,tags+json_names_one_field=1"
merged_caption_target_proportions = "tags=0.10,short=0.30,tags+json_names_one_field=0.60"
```

Settings inherit through general/dataset/subset scopes. To enable calibration
selectively, put targets only on the desired subsets. An explicit empty string
on a subset disables inherited targets. Zero-repeat and empty subsets are not
calibrated. This does not provide a cross-subset target: each enabled subset is
fitted independently. The settings apply to ordinary blueprint-based training
entrypoints, including DreamBooth, fine-tuning and ControlNet delegates.

## What startup does

Calibration runs after training loads captions, applies sample filtering and
artist balancing, and before making batches. It uses retained items and their
actual repeat counts, so constant subset repeats cancel and artist-balanced
exposures can influence the fit. Images/latents are loaded through the existing
training loader; calibration adds no image decoding or caption sampling.

For each distinct caption, startup determines availability using the production
mode-availability rules and configured field cleanup, brief settings and field
weights. It aggregates availability patterns weighted by item repeats, checks
target feasibility, then fits multipliers for the requested families/modes.
Within each family, original relative candidate preferences are retained.
Actual per-image normalization is included in the calculation. Fitted weights
replace the in-memory subset weights; the input TOML is never modified.

This is **selected modes before dropout**, not final rendered-caption ratios.
Selection still uses ordinary `random.choices`, so percentages are expectations,
not exact quotas for every batch/epoch. Finite sampling, bucket padding and
subsequent image sampling can change observed proportions. NLP dropout can turn
a composite into tags-only. No dropout, header dropout or shuffle RNG is
consumed by calibration. Their settings remain unchanged.

For example, if 40% of exposure supports only tags, requesting 10% tags-only is
impossible without changing the data/image sampling. Startup writes an
infeasibility report with availability bounds and fails clearly. It does not
silently change your targets or oversample images. If an item supports none of
the positive-weight configured candidates, explicitly add a fallback candidate
to the weights. All retained items of an enabled subset must have merged
captions. NumPy/SciPy are required for a new fit; a cached fit needs no solver.

## Persistent preparation and restart behavior

Default storage is `<dataset-config directory>/.cache/caption_targets/`. Without
a config filename, the launch directory is used. A relative
`merged_caption_target_cache_dir` is resolved against that config directory.
Training input path semantics are unchanged. Keep the cache on persistent
storage to reuse it across sessions.

Each automatically named SQLite file contains:

- Completed availability records keyed by caption content, with file identity
  covering mode candidates, availability settings, source location and renderer
  code/version.
- Completed fits keyed by the current exposure-weighted availability counts,
  candidate weights, targets and tolerance (default `0.005`, half a percentage
  point maximum error).

Availability progress commits every 128 new unique captions. Graceful
interruption also commits completed pending rows. A forced process kill can
lose the current uncommitted batch; previously committed records remain reusable.
An interrupted solver can restart from the saved availability counts instead of
re-analyzing captions. Completed fits are reused without solving again. SQLite
and OS file locks serialize training ranks and release on process exit; leave
the small `.lock` files in place. Use storage supporting SQLite/file locks.

Restart still performs normal dataset loading and hashes current captions to
detect changes. It skips availability analysis and fitting for matching cached
work. Changed captions are analyzed incrementally. Changed targets/preferences
reuse compatible availability records but require a new fit. Changed cleanup,
mode candidates or relevant renderer code select a new cache identity. Repeat
or membership changes cause a new fit if aggregate exposure patterns change.
Unused old records remain available for later reuse. Cache hits do not rewrite
the SQLite file or already-saved reports.

Logs identify the cache, new/reused record counts and achieved proportions.
Each fit also saves a JSON report and a `.weights.toml` snippet beside the
database, with the original/fitted weights, targets, predicted proportions,
feasibility bounds and exposure counts. Reports and snippets are atomically
published; missing exports are restored from the database on restart.
Infeasible fits are saved too, so unchanged invalid targets fail without
repeating the solver.

Existing preview tools do not automatically run this training startup
step. To preview the fitted distribution, use the saved `.weights.toml` snippet
as the weights in a copy of your config, retaining its other settings.
