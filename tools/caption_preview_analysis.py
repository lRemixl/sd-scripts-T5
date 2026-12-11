"""Read-only diagnostics for the production caption preview exporter."""
from collections import Counter
import math
import re


class CaptionAnalysis:
    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer
        self.words = []
        self.tokens = []
        self.counts = Counter()
        self.removed = Counter()
        self.fields = Counter()
        self.surviving = Counter()
        self.available = Counter()
        self.expected = Counter()
        self.brief_sources = Counter()
        self.sparse_counts = Counter()

    def source(self, caption, subset, runtime):
        if not runtime.is_merged_caption_text(caption):
            return
        from library import merged_caption_options as policy
        sections = runtime.parse_merged_caption_sections(caption)
        options = runtime.get_merged_caption_options(subset)
        if options is not None:
            if caption.lstrip("\ufeff\r\n \t").startswith(runtime.NLP_MERGED_CAPTION_BEGIN):
                sections = policy.prepare(sections, options, vars(runtime), runtime.get_nlp_caption_filter_pattern(subset))
            else:
                sections = dict(sections, tags_sparse=sections.get("tags", ""))
        valid = [(mode, weight) for mode, weight in runtime.parse_merged_caption_mode_weights(subset.merged_caption_mode_weights)
                 if all(runtime.merged_caption_mode_is_available(sections, part, options) for part in mode.split("+"))]
        self.available.update(mode for mode, _ in valid)
        total = sum(weight for _, weight in valid)
        for mode, weight in valid:
            self.expected[mode] += weight/total
        if not valid:
            self.counts["sources_using_fallback"] += 1
        self.counts["sources_analyzed"] += 1

    def observe(self, text, diagnostics, caption_source):
        self.words.append(len(text.split()))
        if self.tokenizer is not None:
            self.tokens.append(len(self.tokenizer.encode(text, add_special_tokens=False).ids))
        self.counts["empty_outputs"] += not bool(text.strip())
        self.counts["metadata_only_outputs"] += bool(text.strip()) and diagnostics.get("merged_input", False) and not diagnostics.get("surviving_modes")
        if diagnostics.get("merged_input"):
            modes = diagnostics.get("surviving_modes", [])
            tags = any(mode in ("tags", "tags_sparse", "chars") for mode in modes)
            nlp = any(mode not in ("tags", "tags_sparse", "chars") for mode in modes)
            family = "tags_and_nlp" if tags and nlp else "tags_only" if tags else "nlp_only" if nlp else "no_body"
            self.counts["surviving_family_" + family] += 1
        self.counts["unresolved_caption_sources"] += caption_source is None
        self.counts["heuristic_reasoning_outputs"] += bool(re.search(r"(?i)\b(?:provided tags|matches the tags|based on the tags|based on tags)\b", text))
        self.counts["heuristic_boilerplate_outputs"] += bool(re.search(r"(?i)\b(?:image depicts|image features|appears to|seems to)\b", text))
        self.counts["none_explanation_outputs"] += bool(re.search(r"(?im)^\s*texts:\s*(?:none|null)\b", text))
        self.removed.update(diagnostics.get("removed_fields", []))
        self.fields.update(diagnostics.get("selected_fields", []))
        self.surviving.update(diagnostics.get("surviving_modes", []))
        if diagnostics.get("brief_source") and "nlp_brief" in diagnostics.get("surviving_modes", []):
            self.brief_sources[diagnostics["brief_source"]] += 1
        if "sparse_tag_count" in diagnostics:
            self.sparse_counts[str(diagnostics["sparse_tag_count"])] += 1

    @staticmethod
    def distribution(values):
        if not values:
            return None
        ordered = sorted(values)
        return dict(count=len(values), mean=sum(values)/len(values),
                    median=(ordered[(len(values)-1)//2]+ordered[len(values)//2])/2,
                    p90=ordered[math.ceil(.90*len(values))-1],
                    p95=ordered[math.ceil(.95*len(values))-1], maximum=ordered[-1],
                    at_most_30=sum(value <= 30 for value in values))

    def report(self):
        return dict(counts=dict(self.counts), words=self.distribution(self.words), tokens=self.distribution(self.tokens),
                    removed_fields=dict(self.removed), selected_fields=dict(self.fields), surviving_components=dict(self.surviving),
                    available_modes_by_source=dict(self.available), expected_selections_per_source_pass=dict(self.expected),
                    brief_sources=dict(self.brief_sources), sparse_tag_counts=dict(self.sparse_counts),
                    notes=["Expected selections are availability-normalized before stochastic dropout; fallback sources are counted separately.",
                           "Removed fields count cleanup of all source sections per render, including sections not selected for that draw.",
                           "Reasoning and boilerplate counts are heuristics, not verified annotation errors."])
