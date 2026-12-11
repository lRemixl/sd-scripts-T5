import random
import unittest
from types import SimpleNamespace
from unittest import mock

from tools.preview_dataset_captions import load_caption_runtime, subset_defaults
from tests.test_merged_nlp_captions import nlp_caption


class NullNLPFieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = load_caption_runtime()

    def test_full_one_field_and_composites_keep_only_real_fields(self):
        r = self.runtime
        for source in ("json_names", "json_no_names"):
            text = "texts: None\nbackground: A dark room.\nimage_effects: null\nstyle: NONE\n"
            self.assertEqual(r.nlp_caption_one_field_options(text, source), ["background: A dark room."])
            caption = nlp_caption((source, text), ("tags", "solo"), ("quality_tags", "worst quality"))
            for mode in (source, source + "_one_field", "tags+" + source, "tags+" + source + "_one_field"):
                for shuffle in (False, True):
                    with self.subTest(mode=mode, shuffle=shuffle):
                        rendered = r.render_merged_caption_text(caption, mode + "=1", "", shuffle, 0)
                        self.assertIn("background: A dark room.", rendered)
                        self.assertIn("worst quality", rendered)
                        for label in ("texts:", "image_effects:", "style:"):
                            self.assertNotIn(label, rendered)

    def test_all_null_modes_are_ineligible_before_weighted_selection(self):
        r = self.runtime
        for source in ("json_names", "json_no_names"):
            sections = {source: "texts: None\nimage_effects: NULL", "tags": "solo"}
            for mode in (source, source + "_one_field"):
                self.assertEqual(r.merged_caption_mode_text_options(sections, mode), [])
                self.assertFalse(r.merged_caption_mode_is_available(sections, mode))
                for expression in (mode, "tags+" + mode):
                    with mock.patch.object(random, "choices", return_value=[["tags"]]) as choose:
                        self.assertEqual(r.choose_merged_caption_modes(sections, expression + "=0.9,tags=0.1"), ["tags"])
                    self.assertEqual(choose.call_args.kwargs["weights"], [0.1])

    def test_nested_empty_parents_disappear_and_retained_layout_is_unchanged(self):
        r = self.runtime
        text = (
            "characters:\n  1.\n    name: None\n    outfit: NULL\n"
            "  2.\n    name: Belle\n    outfit: none\n    pose: Standing.\n"
            "image_effects:\n  lighting: null\nbackground: A room.\n"
        )
        expected = "characters:\n  2.\n    name: Belle\n    pose: Standing.\nbackground: A room.\n"
        for mode in ("json_names", "json_no_names"):
            self.assertEqual(r.remove_null_nlp_caption_fields(text, mode), expected)
            self.assertEqual(r.nlp_caption_one_field_options(text, mode), [
                "characters:\n  2.\n    name: Belle\n    pose: Standing.", "background: A room.",
            ])
            self.assertEqual(r.remove_null_nlp_caption_fields("characters:\n  1.\n    name: None\n", mode), "")

    def test_real_prose_containing_none_is_preserved_and_other_modes_are_unchanged(self):
        r = self.runtime
        text = "texts: None of the text is legible.\nbackground: A null space motif."
        for mode in ("json_names", "json_no_names", "min_individual_json", "short"):
            self.assertEqual(r.remove_null_nlp_caption_fields(text, mode), text)
        self.assertEqual(r.remove_null_nlp_caption_fields("texts: None", "min_individual_json"), "texts: None")

    def test_length_candidates_exclude_null_fields_without_consuming_rng(self):
        # The preview loads only its transitive runtime dependencies; use the
        # repository's length-estimation loader for this separate entry point.
        from tests.test_merged_caption_v2 import _load_merged_caption_functions
        function = _load_merged_caption_functions()["_caption_candidates_for_length_bucketing"]
        for source in ("json_names", "json_no_names"):
            caption = nlp_caption((source, "texts: none\nbackground: Room.\nimage_effects: null"))
            state = random.getstate()
            candidates = function(SimpleNamespace(caption=caption), SimpleNamespace(merged_caption_mode_weights=source + "_one_field=1"))
            self.assertEqual(random.getstate(), state)
            self.assertEqual(candidates, [("background: Room.", 1.0)])
            empty_caption = nlp_caption((source, "texts: none\nimage_effects: null"), ("tags", "solo"))
            candidates = function(SimpleNamespace(caption=empty_caption), SimpleNamespace(
                merged_caption_mode_weights=source + "=0.3,tags+" + source + "_one_field=0.6,tags=0.1",
            ))
            self.assertEqual(candidates, [("solo", 1.0)])

    def test_standalone_captions_clean_null_fields_without_filter_enabled(self):
        r = self.runtime
        settings = subset_defaults(r)
        settings["caption_format"] = "auto"
        subset = SimpleNamespace(**settings)
        state = SimpleNamespace(current_epoch=1, current_step=0, max_train_steps=1000,
                                log_caption_dropout=False, log_caption_tag_dropout=False, replacements={})
        for mode in ("json_names", "json_no_names"):
            rendered = r.process_caption(state, subset,
                                         "texts: None\nbackground: A room.\nimage_effects: null\nworst quality, oldest",
                                         "123_" + mode + ".webp")
            self.assertIn("background: A room.", rendered)
            self.assertIn("worst quality", rendered)
            self.assertNotIn("texts:", rendered)
            self.assertNotIn("image_effects:", rendered)


if __name__ == "__main__":
    unittest.main()
