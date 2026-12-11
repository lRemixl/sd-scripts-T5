"""Opt-in merged-caption policies. No model or training-framework dependencies."""
import fnmatch
import math
import random
import re


DEFAULTS = {
    "merged_caption_extra_tags": "",
    "merged_caption_field_preset": "",
    "merged_caption_field_exclude": "",
    "merged_caption_field_weights": "",
    "merged_caption_sparse_tag_min": 8,
    "merged_caption_sparse_tag_max": 24,
    "merged_caption_sparse_protected_tags": "",
    "merged_caption_brief_max_words": 40,
    "merged_caption_brief_max_sentences": 2,
    "merged_caption_nlp_shuffle": "legacy",
    "merged_caption_nlp_dropout_unit": "legacy",
    "merged_caption_nlp_header_dropout": 0.0,
}


def options_for(subset):
    cached = getattr(subset, "_merged_caption_options", None)
    if cached is not None:
        return cached
    values = {k: getattr(subset, k, v) for k, v in DEFAULTS.items()}
    if values["merged_caption_field_preset"] not in ("", "visual"):
        raise ValueError("merged_caption_field_preset must be empty or visual")
    for key, choices in (("merged_caption_nlp_shuffle", ("legacy", "blocks")),
                         ("merged_caption_nlp_dropout_unit", ("legacy", "block"))):
        if values[key] not in choices:
            raise ValueError(f"{key} must be one of {choices}")
    for key in ("merged_caption_sparse_tag_min", "merged_caption_sparse_tag_max",
                "merged_caption_brief_max_words", "merged_caption_brief_max_sentences"):
        if type(values[key]) is not int or values[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if values["merged_caption_sparse_tag_min"] > values["merged_caption_sparse_tag_max"]:
        raise ValueError("sparse tag minimum must not exceed maximum")
    rules = []
    for part in values["merged_caption_field_weights"].split(","):
        if not part.strip():
            continue
        label, sep, weight = part.strip().rpartition("=")
        if not sep or not label.strip():
            raise ValueError("field weights must use label=weight")
        weight = float(weight)
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("field weights must be finite and non-negative")
        rules.append((normalize_label(label), weight))
    values["weight_rules"] = rules
    values["exclude_rules"] = [normalize_label(x) for x in values["merged_caption_field_exclude"].split(",") if x.strip()]
    if values["merged_caption_field_preset"] == "visual":
        values["exclude_rules"] += ["watermark*", "signature*", "artist_signature*", "bounding_box", "face_bounding_box"]
    # Validate composites without changing legacy selection or consuming RNG.
    active = any(values[key] != default for key, default in DEFAULTS.items()) or any(
        name in getattr(subset, "merged_caption_mode_weights", "") for name in ("tags_sparse", "nlp_brief"))
    for part in getattr(subset, "merged_caption_mode_weights", "").split(","):
        components = [value.strip() for value in part.strip().rpartition("=")[0].split("+")]
        if active and (len(components) != len(set(components)) or {"tags", "tags_sparse"} <= set(components)):
            raise ValueError("caption composites cannot repeat components or combine tags and tags_sparse")
    probability = values['merged_caption_nlp_header_dropout']
    if type(probability) not in (int, float) or not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError('merged_caption_nlp_header_dropout must be a finite number between 0 and 1')
    values['enable_nlp_caption_filter'] = getattr(subset, 'enable_nlp_caption_filter', False)
    values['nlp_caption_filter_terms'] = getattr(subset, 'nlp_caption_filter_terms', '')
    return values


def normalize_label(label):
    label = re.sub(r"^\s*(?:\d+\.\s*)?#+\s*", "", label)
    label = re.sub(r"^\s*\d+[.)]\s*", "", label).strip(" :\t\r\n").casefold()
    return re.sub(r"[\s-]+", "_", label)


def blocks(text, mode):
    """Return intact top-level blocks, retaining attached nested content."""
    if mode in ("min_individual_md", "character_thoughts", "long_thoughts", "comic_md"):
        markers = list(re.finditer(r"(?m)^(?:\d+\.[ \t]*)?(#{1,6})[ \t]+[^\n]+", text))
        if markers:
            depth = min(len(m.group(1)) for m in markers)
            markers = [m for m in markers if len(m.group(1)) == depth]
    elif mode in ("json_names", "json_no_names", "min_individual_json"):
        markers = sorted([*re.finditer(r"(?m)^([ \t]*)[^\s:\r\n][^:\r\n]*:[ \t]*", text),
                          *re.finditer(r"(?m)^([ \t]*)\d+\.[ \t]*$", text)], key=lambda m: m.start())
        if markers:
            indent = min(len(m.group(1).expandtabs()) for m in markers)
            markers = [m for m in markers if len(m.group(1).expandtabs()) == indent]
    else:
        markers = []
    if not markers:
        return [("", "", part.strip()) for part in re.split(r"\n[ \t]*\n", text) if part.strip()]
    result = [("", "", text[:markers[0].start()])] if text[:markers[0].start()].strip() else []
    for i, match in enumerate(markers):
        end = markers[i+1].start() if i+1 < len(markers) else len(text)
        result.append((normalize_label(match.group(0)), match.group(0), text[match.end():end]))
    return result


def clean(text, mode, options, removed=None):
    if mode not in ("json_names", "json_no_names", "min_individual_json", "min_individual_md",
                    "character_thoughts", "long_thoughts", "comic_md"):
        return text
    if not options["exclude_rules"] and not options["merged_caption_field_preset"]:
        return text
    if removed is None:
        removed = []
    initial_removed = len(removed)
    rendered = []
    for label, prefix, body in blocks(text, mode):
        excluded = any(fnmatch.fnmatchcase(label, rule) for rule in options["exclude_rules"])
        if options["merged_caption_field_preset"] == "visual" and label == "texts":
            excluded |= bool(re.match(r"(?is)^\s*(?:none|null)(?:\s*$|\s*[.!?;:]|\s*\()", body))
        if excluded:
            if removed is not None:
                removed.append(label)
            continue
        # Child blocks use the same syntax, with their indentation preserved.
        if prefix and body.strip():
            body = clean(body, mode, options, removed)
        if body.strip():
            rendered.append(prefix + body)
    if len(removed) == initial_removed:
        return text
    result = "\n".join(part.rstrip() for part in rendered)
    leading = re.match(r"^[\r\n]+", text).group(0) if text.startswith(("\r", "\n")) else ""
    if result.strip() and leading and not result.startswith(("\r", "\n")):
        result = leading + result
    return result


def field_weight(field, options):
    label = normalize_label(field.splitlines()[0].split(":", 1)[0])
    weight = 1.0
    if options["merged_caption_field_preset"] == "visual":
        if fnmatch.fnmatchcase(label, "character_*"):
            weight = 3.0
        elif label in ("general", "background"):
            weight = 2.0
        elif label == "texts":
            weight = 0.5
    for rule, value in options["weight_rules"]:
        if fnmatch.fnmatchcase(label, rule):
            weight = value
    return weight


def brief(sections, options, runtime, pattern=None):
    for source in ("few_words", "short", "long_no_names"):
        text = sections.get(source, "")
        if pattern is not None:
            text = runtime["render_merged_nlp_section"](text, source, False, 0, pattern)
        sentences = runtime["split_nlp_caption_sentences"](text)
        chosen = []
        for sentence in sentences[:options["merged_caption_brief_max_sentences"]]:
            if len(" ".join(chosen + [sentence]).split()) > options["merged_caption_brief_max_words"]:
                break
            chosen.append(sentence)
        if chosen:
            return " ".join(chosen), source
    return "", ""


def with_extra_tags(sections, options):
    result = dict(sections)
    # Keep dataset additions separate from source modes and source metadata.
    # Only the shared auxiliary-tag renderer consumes this internal section.
    result["__dataset_extra_tags"] = options.get("merged_caption_extra_tags", "")
    return result


def prepare(sections, options, runtime, pattern=None, diagnostics=None):
    result = with_extra_tags(sections, options)
    removed = []
    for mode in runtime["NLP_MERGED_CAPTION_MODES"]:
        if mode in result:
            result[mode] = clean(result[mode], mode, options, removed)
    result["tags_sparse"] = result.get("tags", "")
    result["nlp_brief"], source = brief(result, options, runtime, pattern)
    if diagnostics is not None:
        diagnostics["removed_fields"] = removed
        diagnostics["brief_source"] = source
    return result


def _sparse_components(text, sections, options, runtime):
    atoms = runtime["split_caption_atoms"](runtime["remove_merged_aux_from_text"](text, runtime["merged_aux_units"](sections)))
    normalize = lambda value: re.sub(r"[\s_]+", " ", value.strip().casefold())
    names = {normalize(x) for x in re.split(r"[,\n]", sections.get("chars", "")) if x.strip()}
    names.update(normalize(x) for x in options["merged_caption_sparse_protected_tags"].split(",") if x.strip())
    protected = [i for i, atom in enumerate(atoms) if normalize(atom) in names or
                 re.fullmatch(r"(?:\d+\+?(?:girls?|boys?|others?)|multiple (?:girls|boys|others)|solo)", normalize(atom))]
    others = [i for i in range(len(atoms)) if i not in protected]
    return atoms, protected, others


def sparse(text, sections, options, runtime, dropout=0, rng=None, target=None, _prepared=None):
    rng = rng or random
    atoms, protected, others = _prepared if _prepared is not None else _sparse_components(text, sections, options, runtime)
    if dropout > 0:
        others = [i for i in others if rng.random() >= dropout]
    if target is None:
        target = rng.randint(options["merged_caption_sparse_tag_min"], options["merged_caption_sparse_tag_max"])
    selected = set(protected + rng.sample(others, min(len(others), max(0, target-len(protected)))))
    return ", ".join(atom for i, atom in enumerate(atoms) if i in selected)


def sparse_candidates(sections, options, runtime):
    low = options["merged_caption_sparse_tag_min"]
    high = options["merged_caption_sparse_tag_max"]
    # Counts above the number of available atoms all produce the same sample.
    count = len(runtime["split_caption_atoms"](sections.get("tags", "")))
    high = min(high, max(count, low))
    counts = list(range(low, high+1))
    if len(counts) > 128:
        counts = sorted({counts[round(i*(len(counts)-1)/127)] for i in range(128)})
    per_count = max(1, 128//len(counts))
    rng = random.Random(0)
    result = []
    # These inputs do not depend on the target count or local RNG. Reuse their
    # parsing/normalization across the up-to-128 deterministic candidates.
    prepared = _sparse_components(sections.get("tags", ""), sections, options, runtime)
    # Preserve the probability mass of targets above the available tag count.
    full_range = options["merged_caption_sparse_tag_max"] - low + 1
    for target in counts:
        mass = (options["merged_caption_sparse_tag_max"]-target+1 if target == high else 1)/full_range
        if high-low+1 > 128:
            mass = 1/len(counts)
        for _ in range(per_count):
            result.append((sparse(sections.get("tags", ""), sections, options, runtime,
                                  rng=rng, target=target, _prepared=prepared), mass/per_count))
    return result


def render_body(text, mode, shuffle, dropout, options, runtime):
    if options["merged_caption_nlp_shuffle"] == "legacy" and options["merged_caption_nlp_dropout_unit"] == "legacy":
        return runtime["render_merged_nlp_section"](text, mode, shuffle, dropout)
    parts = [prefix+body for _, prefix, body in blocks(text, mode)]
    if options["merged_caption_nlp_dropout_unit"] == "block":
        parts = runtime["dropout_caption_units"](parts, dropout)
        rate = 0
    else:
        rate = dropout
    parts = [runtime["render_merged_nlp_section"](part, mode,
             shuffle and options["merged_caption_nlp_shuffle"] == "legacy", rate) for part in parts]
    if shuffle:
        random.shuffle(parts)
    return "\n\n".join(part for part in parts if part.strip())


def interleaving(text, mode, is_nlp, options, runtime):
    if mode == "tags_sparse":
        return [(atom, True) for atom in runtime["split_caption_atoms"](text)]
    if mode == "nlp_brief":
        return [(text, False)] if text else []
    if is_nlp and mode in runtime["NLP_MERGED_CAPTION_MODES"] and options["merged_caption_nlp_shuffle"] == "blocks" and mode != "chars":
        return [(prefix+body, False) for _, prefix, body in blocks(text, mode)]
    return runtime["merged_caption_interleaving_blocks"](text, mode, is_nlp)


def drop_nlp_headers(text, candidates, sections, options, runtime, diagnostics=None, selection_seed=None):
    """Drop top-level labels only from known NLP blocks in the final layout.

    Candidate text carries provenance from the renderer/cache, so tag runs,
    metadata and arbitrary colon-containing prose are never parsed as fields.
    """
    rate = options.get("merged_caption_nlp_header_dropout", 0.0)
    if rate <= 0:
        return text
    from library.caption_target_cache import digest, source_hash
    spans = {}
    known_tags = set(runtime["split_caption_atoms"](sections.get("tags", "")))
    known_tags.update(runtime["merged_aux_units"](sections))
    for value, mode in candidates:
        mode = runtime["NLP_MERGED_CAPTION_ONE_FIELD_MODES"].get(mode,
            runtime["NLP_MERGED_CAPTION_SELECT_N_FIELDS_MODES"].get(mode, mode))
        if mode not in ("json_names", "json_no_names", "min_individual_json", "min_individual_md",
                        "character_thoughts", "long_thoughts", "comic_md", "scene_json_one_field"):
            continue
        source_mode = "json_names" if mode == "scene_json_one_field" else mode
        for _, prefix, body in blocks(value, source_mode):
            if not prefix or not body.strip():
                continue
            original = runtime["caption_with_newline_spaces"]((prefix+body).strip())
            if original in known_tags:
                # Identical tag/field strings are ambiguous once blocks have
                # been joined. Preserve them instead of editing a tag copy.
                continue
            replacement = runtime["caption_with_newline_spaces"](body.strip())
            for match in re.finditer(re.escape(original), text):
                if match.start() and text[match.start()-1] != "\n":
                    continue
                spans[(match.start(), match.end())] = (replacement, prefix.strip())
    rng = random.Random(digest([source_hash(sections),
        "nlp_header_dropout", selection_seed if selection_seed is not None else repr(random.getstate())]))
    edits, dropped = [], []
    occupied_until = -1
    for (start, end), (replacement, header) in sorted(spans.items(), key=lambda item: (item[0][0], -item[0][1])):
        if start < occupied_until:
            continue
        occupied_until = end
        if rate >= 1 or rng.random() < rate:
            edits.append((start, end, replacement))
            dropped.append(header)
    for start, end, replacement in reversed(edits):
        text = text[:start]+replacement+text[end:]
    if diagnostics is not None:
        diagnostics["nlp_headers_dropped"] = dropped
        diagnostics["nlp_header_dropout_candidates"] = len(spans)
    return runtime["caption_with_newline_spaces"](text)
