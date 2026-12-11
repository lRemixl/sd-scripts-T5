import random
import unittest
from types import SimpleNamespace
from unittest import mock

from tests.test_caption_jina_input_pipeline import _dataset, _load_caption_functions, _subset
from tests.test_merged_caption_v2 import _load_merged_caption_functions, _v2
from tests.test_merged_nlp_captions import nlp_caption


class NLPCaptionFilterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.functions = _load_merged_caption_functions()
        cls.compile_filter = staticmethod(cls.functions["compile_nlp_caption_filter_pattern"])
        cls.render = staticmethod(cls.functions["render_merged_caption_text"])
        cls.body = staticmethod(cls.functions["render_merged_nlp_section"])
        cls.process_caption = staticmethod(_load_caption_functions())

    def test_literal_whole_words_phrases_case_and_separator_variants(self):
        pattern = self.compile_filter(" CLEAN, high resolution, C++ ")
        for text in ("A clean style.", "HIGH RESOLUTION", "high-resolution", "high_resolution", "high\n  resolution", "C++ illustration"):
            with self.subTest(text=text):
                self.assertIsNotNone(pattern.search(text))
        for text in ("An unclear subject.", "uncleaned", "cleaning", "C illustration"):
            with self.subTest(text=text):
                self.assertIsNone(pattern.search(text))

    def test_full_nlp_modes_remove_sentences_and_keep_other_content(self):
        pattern = self.compile_filter("high resolution, clean")
        for mode in self.functions["NLP_MERGED_CAPTION_MODES"]:
            if mode == "chars":
                continue
            with self.subTest(mode=mode):
                text = "A subject stands. A high-resolution image with a clean style. Blurry edges remain."
                if "_" + mode in self.functions["NATURAL_LANGUAGE_CAPTION_MD_FORMATS"]:
                    text = "# Description\n" + text
                elif "_" + mode in self.functions["NATURAL_LANGUAGE_CAPTION_JSON_FORMATS"]:
                    text = "description: " + text
                caption = nlp_caption((mode, text))
                for shuffle in (False, True):
                    rendered = self.render(caption, f"{mode}=1", "", shuffle, 0, pattern)
                    self.assertIn("A subject stands.", rendered)
                    self.assertIn("Blurry edges remain.", rendered)
                    self.assertNotIn("high-resolution", rendered)
                    self.assertNotIn("clean style", rendered)

    def test_markdown_list_items_are_removed_whole_and_empty_headings_disappear(self):
        text = (
            "# People\n- A clean style. Smiling subject in this item.\n- A rough sketch.\n"
            "# Effects\nHigh resolution illustration.\n"
            "# Clean style\nNeutral content under a conflicting heading."
        )
        rendered = self.body(text, "min_individual_md", False, 0, self.compile_filter("clean,high resolution"))
        self.assertIn("# People", rendered)
        self.assertIn("- A rough sketch.", rendered)
        self.assertNotIn("Smiling subject", rendered)
        self.assertNotIn("# Effects", rendered)
        self.assertNotIn("Neutral content", rendered)

    def test_nested_labelled_fields_and_numbered_objects_remain_attached_after_filtering(self):
        text = (
            "characters:\n  1.\n    name: Belle\n    effects: A clean style.\n"
            "  2.\n    description: High resolution image.\n"
            "Carcano M1891 (Girls' Frontline): A rough sketch.\n"
            "style: A clean style.\nbackground: An unclear sky."
        )
        rendered = self.body(text, "json_names", False, 0, self.compile_filter("clean,high resolution"))
        self.assertIn("characters:\n  1.\n    name: Belle", rendered)
        self.assertNotIn("  2.", rendered)
        self.assertNotIn("effects:", rendered)
        self.assertNotIn("style:", rendered)
        self.assertIn("Carcano M1891 (Girls' Frontline): A rough sketch.", rendered)
        self.assertIn("background: An unclear sky.", rendered)

    def test_all_nlp_one_field_modes_sample_only_clean_whole_fields(self):
        pattern = self.compile_filter("clean")
        for virtual_mode, source in self.functions["NLP_MERGED_CAPTION_ONE_FIELD_MODES"].items():
            is_markdown = "_" + source in self.functions["NATURAL_LANGUAGE_CAPTION_MD_FORMATS"]
            text = (
                "# Description\nNeutral sentence. A clean style.\n# Setting\nA room."
                if is_markdown else "description: Neutral sentence. A clean style.\nsetting: A room."
            )
            expected = "# Setting\nA room." if is_markdown else "setting: A room."
            caption = nlp_caption((source, text), ("tags", "solo"), ("trigger", "@ Artist One"))
            with self.subTest(mode=virtual_mode), mock.patch.object(
                random, "choice", side_effect=lambda options: options[0],
            ) as choose_field:
                rendered = self.render(caption, f"tags+{virtual_mode}=1", "", False, 0, pattern)
            self.assertEqual(choose_field.call_args.args[0], [expected])
            self.assertIn(expected, rendered.replace(" \n", "\n"))
            self.assertNotIn("Neutral sentence", rendered)
            self.assertIn("solo", rendered)
            self.assertIn("@ Artist One", rendered)

    def test_booru_scene_one_field_reselects_without_decoding_formatted_nlp_as_json(self):
        caption = _v2(
            ("scene_json", '{"style": "clean lines", "setting": "a dark room"}'),
            ("tags", "solo"), ("trigger", "@ Artist One"),
        )
        rendered = self.render(caption, "tags+scene_json_one_field=1", "", False, 0, self.compile_filter("clean"))
        self.assertIn("setting: a dark room", rendered)
        self.assertNotIn("clean", rendered)

    def test_all_rejected_fields_omit_the_addition_and_keep_composite_probability_and_metadata(self):
        caption = nlp_caption(
            ("json_names", "style: Clean style.\nresolution: High resolution image."),
            ("tags", "solo, clean"), ("trigger", "@ Clean Artist"),
            ("quality_tags", "worst quality"), ("date_tags", "oldest"),
        )
        with mock.patch.object(random, "choices", return_value=[["tags", "json_names_one_field"]]) as choose:
            rendered = self.render(
                caption, "tags+json_names_one_field=0.25,tags=0.75", "", False, 0,
                self.compile_filter("clean,high resolution,quality,oldest"),
            )
        self.assertEqual(choose.call_args.kwargs["weights"], [0.25, 0.75])
        self.assertNotIn("style:", rendered)
        self.assertNotIn("resolution:", rendered)
        self.assertIn("solo", rendered)
        self.assertIn("clean", rendered)
        self.assertIn("@ Clean Artist", rendered)
        self.assertIn("worst quality", rendered)
        self.assertIn("oldest", rendered)

    def test_booru_prose_and_midjourney_units_are_filtered_independently_of_tags(self):
        for mode, text, expected in (
            ("long_caption", "A subject stands. High resolution image. Blurry edges.", "Blurry edges."),
            ("brief_summary", "A clean style. A rough sketch.", "A rough sketch."),
            ("10_word_summary", "A clean style.", "@ Artist One"),
            ("midjourney_caption", "clean linework; rough sketch; blurry edges", "rough sketch"),
        ):
            with self.subTest(mode=mode):
                caption = _v2((mode, text), ("trigger", "@ Artist One"))
                rendered = self.render(caption, f"{mode}=1", "", False, 0, self.compile_filter("clean,high resolution"))
                self.assertIn(expected, rendered)
                self.assertNotIn("clean", rendered)
                self.assertNotIn("High resolution", rendered)

    def test_standalone_nlp_filters_body_but_not_artist_or_trailing_metadata(self):
        subset = _subset(enable_nlp_caption_filter=True, nlp_caption_filter_terms="clean,high resolution")
        rendered = self.process_caption(
            _dataset(), subset,
            "An unclear sky. A clean style. Blurry edges. @ Clean Artist, newest, worst quality",
            "1234_short.webp",
        )
        self.assertNotIn("A clean style.", rendered)
        self.assertIn("An unclear sky.", rendered)
        self.assertIn("Blurry edges.", rendered)
        self.assertIn("@ Clean Artist", rendered)
        self.assertIn("newest", rendered)
        self.assertIn("worst quality", rendered)

    def test_disabled_subset_and_regular_tag_caption_are_unchanged(self):
        text = "A clean style."
        subset = _subset(enable_nlp_caption_filter=False, nlp_caption_filter_terms="clean")
        self.assertEqual(self.process_caption(_dataset(), subset, text, "1234_short.webp"), text)
        subset.enable_nlp_caption_filter = True
        self.assertEqual(self.process_caption(_dataset(), subset, "clean, solo", "1234.webp"), "clean, solo")

    def test_length_estimates_use_clean_field_pool_and_do_not_consume_rng(self):
        caption = nlp_caption(
            ("json_names", "effects: A clean style.\nbackground: A dark room.\npose: Standing."),
            ("tags", "solo"),
        )
        subset = SimpleNamespace(
            merged_caption_mode_weights="tags=0.90,tags+json_names_one_field=0.10",
            caption_prefix=None, caption_suffix=None,
            enable_nlp_caption_filter=True, nlp_caption_filter_terms="clean",
        )
        state = random.getstate()
        candidates = self.functions["_caption_candidates_for_length_bucketing"](SimpleNamespace(caption=caption), subset)
        self.assertEqual(random.getstate(), state)
        self.assertEqual([weight for _, weight in candidates], [0.90, 0.05, 0.05])
        self.assertTrue(all("clean" not in text for text, _ in candidates))

    def test_empty_enabled_filter_is_rejected(self):
        for terms in ("", " , , "):
            with self.subTest(terms=terms), self.assertRaisesRegex(ValueError, "non-empty nlp_caption_filter_terms"):
                self.functions["get_nlp_caption_filter_pattern"](
                    SimpleNamespace(enable_nlp_caption_filter=True, nlp_caption_filter_terms=terms),
                )

    def test_all_rejected_field_estimates_keep_weight_and_shared_metadata_without_bad_text(self):
        caption = nlp_caption(
            ("json_names", "style: Clean style."), ("tags", "solo"), ("trigger", "@ Artist One"),
        )
        subset = SimpleNamespace(
            merged_caption_mode_weights="tags=0.75,tags+json_names_one_field=0.25",
            caption_prefix=None, caption_suffix=None,
            enable_nlp_caption_filter=True, nlp_caption_filter_terms="clean",
        )
        candidates = self.functions["_caption_candidates_for_length_bucketing"](SimpleNamespace(caption=caption), subset)
        self.assertEqual(candidates, [("solo, @ Artist One", 1.0)])


if __name__ == "__main__":
    unittest.main()
