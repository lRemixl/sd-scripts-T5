import random
import unittest
from collections import Counter, defaultdict
from types import SimpleNamespace
from unittest import mock

from tests.test_merged_caption_v2 import _load_merged_caption_functions
from tests.test_merged_nlp_captions import nlp_caption


class SelectNFieldsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.functions = _load_merged_caption_functions()
        cls.render = staticmethod(cls.functions["render_merged_caption_text"])

    def test_user_two_section_example_can_keep_either_field_or_both(self):
        first = "# 1. Thoughts about characters\nThe image features ABC."
        second = "# 2. Key details\nXYZ."
        caption = nlp_caption(("character_thoughts", first + "\n\n" + second))
        for indices, expected in (([0], first), ([1], second), ([1, 0], first + "\n\n" + second)):
            with self.subTest(indices=indices), mock.patch.object(
                random, "randint", return_value=len(indices),
            ), mock.patch.object(random, "sample", return_value=indices):
                rendered = self.render(caption, "character_thoughts_select_n_fields=1", "", False, 0)
            self.assertEqual(rendered.replace(" \n", "\n"), expected)

    def test_all_four_modes_keep_complete_fields_in_source_order_without_replacement(self):
        mappings = self.functions["NLP_MERGED_CAPTION_SELECT_N_FIELDS_MODES"]
        self.assertEqual(set(mappings.values()), {
            "min_individual_json", "min_individual_md", "character_thoughts", "long_thoughts",
        })
        for mode, source in mappings.items():
            blocks = (
                ["first:\n  name: Belle\n  eyes: blue", "second: A room.", "third: Evening."]
                if source == "min_individual_json"
                else ["# First\n## Person\n- Belle\n  - Blue eyes", "# Second\nA room.", "# Third\nEvening."]
            )
            caption = nlp_caption((source, "\n\n".join(blocks)))
            for count in range(1, 4):
                with self.subTest(mode=mode, count=count), mock.patch.object(
                    random, "randint", return_value=count,
                ), mock.patch.object(random, "sample", return_value=list(reversed(range(count)))):
                    rendered = self.render(caption, mode + "=1", "", False, 0)
                self.assertEqual(rendered.replace(" \n", "\n"), "\n\n".join(blocks[:count]))

    def test_runtime_counts_are_uniform_rather_than_uniform_over_all_subsets(self):
        caption = nlp_caption(("character_thoughts", "# First\nA.\n# Second\nB.\n# Third\nC."))
        state = random.getstate()
        try:
            random.seed(8421)
            counts = Counter(
                self.render(caption, "character_thoughts_select_n_fields=1", "", False, 0).count("# ")
                for _ in range(6000)
            )
        finally:
            random.setstate(state)
        self.assertEqual(set(counts), {1, 2, 3})
        for count in (1, 2, 3):
            self.assertAlmostEqual(counts[count] / 6000, 1 / 3, delta=0.025)

    def test_dropout_applies_independently_to_selected_fields_without_orphan_headings(self):
        caption = nlp_caption(("min_individual_md", "# First\nA.\n# Second\nB.\n# Third\nC."))
        with mock.patch.object(random, "randint", return_value=3), mock.patch.object(
            random, "sample", return_value=[2, 0, 1],
        ), mock.patch.object(random, "random", side_effect=[0.4, 0.6, 0.2]):
            rendered = self.render(
                caption, "min_individual_md_select_n_fields=1",
                "min_individual_md_select_n_fields=0.5", False, 0,
            )
        self.assertEqual(rendered, "# Second \nB.")

    def test_composites_keep_metadata_once_and_variant_dropout_preserves_tags(self):
        caption = nlp_caption(
            ("character_thoughts", "# First\nABC.\n# Second\nXYZ."), ("tags", "solo, indoors"),
            ("trigger", "@ Artist One\n@ d.y.x."), ("quality_tags", "masterpiece"), ("date_tags", "newest"),
        )
        for shuffle in (False, True):
            with self.subTest(shuffle=shuffle):
                rendered = self.render(caption, "tags+character_thoughts_select_n_fields=1", "", shuffle, 0)
                self.assertIn("solo", rendered)
                self.assertIn("indoors", rendered)
                self.assertEqual(rendered.count("masterpiece"), 1)
                self.assertEqual(rendered.count("newest"), 1)
                cleaned, names = self.functions["extract_artist_conditioning_from_rendered_text"](rendered)
                self.assertCountEqual(names, ["Artist One", "d.y.x."])
                self.assertNotIn("@", cleaned)
        dropped = self.render(
            caption, "tags+character_thoughts_select_n_fields=1",
            "character_thoughts_select_n_fields=1,tags=0,trigger=0,quality_tags=0,date_tags=0", False, 0,
        )
        self.assertNotIn("#", dropped)
        self.assertNotIn("ABC", dropped)
        self.assertNotIn("XYZ", dropped)
        self.assertIn("solo, indoors", dropped)
        self.assertIn("@ Artist One", dropped)

    def test_filter_limits_available_count_and_all_filtered_fields_keep_metadata_and_tags(self):
        caption = nlp_caption(
            ("long_thoughts", "# Bad\nClean style.\n# Good\nA rough sketch."),
            ("tags", "solo"), ("trigger", "@ Artist One"),
        )
        pattern = self.functions["compile_nlp_caption_filter_pattern"]("clean")
        with mock.patch.object(random, "sample", return_value=[0]) as sample:
            rendered = self.render(caption, "tags+long_thoughts_select_n_fields=1", "", False, 0, pattern)
        self.assertEqual(list(sample.call_args.args[0]), [0])
        self.assertEqual(sample.call_args.args[1], 1)
        self.assertIn("# Good \nA rough sketch.", rendered)
        self.assertNotIn("# Bad", rendered)
        rendered = self.render(
            caption, "tags+long_thoughts_select_n_fields=1", "", False, 0,
            self.functions["compile_nlp_caption_filter_pattern"]("clean,rough"),
        )
        self.assertNotIn("#", rendered)
        self.assertIn("solo", rendered)
        self.assertIn("@ Artist One", rendered)

    def test_missing_or_empty_sources_are_excluded_before_mode_selection(self):
        for text in ("", "# Empty", "Unstructured text."):
            with self.subTest(text=text), mock.patch.object(random, "choices", return_value=[["tags"]]) as choose:
                rendered = self.render(
                    nlp_caption(("character_thoughts", text), ("tags", "solo")),
                    "character_thoughts_select_n_fields=0.5,tags=0.5", "", False, 0,
                )
            self.assertEqual(rendered, "solo")
            self.assertEqual(choose.call_args.args[0], [["tags"]])

    def test_length_estimates_use_count_probabilities_not_equal_subset_probabilities(self):
        caption = nlp_caption(
            ("character_thoughts", "# First\nABC.\n# Second\nXYZ."),
            ("tags", "solo"), ("trigger", "@ Artist One"),
        )
        subset = SimpleNamespace(
            merged_caption_mode_weights="tags=0.90,tags+character_thoughts_select_n_fields=0.10",
        )
        state = random.getstate()
        candidates = self.functions["_caption_candidates_for_length_bucketing"](SimpleNamespace(caption=caption), subset)
        self.assertEqual(random.getstate(), state)
        self.assertEqual(len(candidates), 4)
        for (text, weight), expected in zip(candidates, [0.90, 0.025, 0.025, 0.05]):
            self.assertAlmostEqual(weight, expected)
            self.assertEqual(text.count("@ Artist One"), 1)
        self.assertIn("# First \nABC. \n\n# Second \nXYZ.", candidates[-1][0])

    def test_large_field_length_estimates_are_bounded_deterministic_and_count_uniform(self):
        fields = [f"field_{index}: Content." for index in range(25)]
        state = random.getstate()
        options = self.functions["nlp_select_n_fields_weighted_options"](fields)
        self.assertEqual(random.getstate(), state)
        self.assertEqual(options, self.functions["nlp_select_n_fields_weighted_options"](fields))
        self.assertLessEqual(len(options), 128)
        count_probabilities = defaultdict(float)
        for text, probability in options:
            count_probabilities[text.count("field_")] += probability
        self.assertEqual(set(count_probabilities), set(range(1, 26)))
        for probability in count_probabilities.values():
            self.assertAlmostEqual(probability, 1 / 25)


if __name__ == "__main__":
    unittest.main()
