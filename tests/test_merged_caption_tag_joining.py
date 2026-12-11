import random
import unittest
from types import SimpleNamespace
from unittest import mock

from tests.test_merged_caption_v2 import _load_merged_caption_functions, _v2
from tests.test_merged_nlp_captions import nlp_caption


class MergedCaptionTagJoiningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.functions = _load_merged_caption_functions()
        cls.render = staticmethod(cls.functions["render_merged_caption_text"])

    def test_composite_groups_adjacent_metadata_and_tag_body_and_keeps_markdown_breaks(self):
        caption = nlp_caption(
            ("tags", "looking at viewer, sitting"),
            ("min_individual_md", "# 2. Key details\nA person sits near a window."),
            ("trigger", "@ 0304rong0304"), ("quality_tags", "masterpiece"), ("date_tags", "newest"),
        )
        with mock.patch.object(random, "shuffle", side_effect=lambda values: None), mock.patch.object(
            random, "randint", side_effect=[0, 0, 4],
        ):
            rendered = self.render(caption, "tags+min_individual_md_one_field=1", "", False, 0)
        self.assertEqual(rendered, (
            "masterpiece, @ 0304rong0304, looking at viewer, sitting \n"
            "# 2. Key details \nA person sits near a window. \nnewest"
        ))
        cleaned, artists = self.functions["extract_artist_conditioning_from_rendered_text"](rendered)
        self.assertEqual(artists, ["0304rong0304"])
        self.assertEqual(cleaned, (
            "masterpiece, looking at viewer, sitting\n"
            "# 2. Key details\nA person sits near a window.\nnewest"
        ))

    def test_metadata_only_survivors_form_one_comma_separated_run_in_all_mode_families(self):
        for source, mode, body in (
            ("tags", "tags", "looking at viewer, solo"),
            ("min_individual_md", "min_individual_md", "# Details\nA person stands."),
            ("min_individual_md", "min_individual_md_one_field", "# Details\nA person stands."),
            ("character_thoughts", "character_thoughts_select_n_fields", "# Details\nA person stands."),
        ):
            caption = nlp_caption(
                (source, body), ("trigger", "@ rinsmeray"),
                ("quality_tags", "masterpiece"), ("date_tags", "newest"),
            )
            for shuffle in (False, True):
                with self.subTest(mode=mode, shuffle=shuffle):
                    rendered = self.render(caption, mode + "=1", mode + "=1,trigger=0,quality_tags=0,date_tags=0", shuffle, 0)
                self.assertNotIn("\n", rendered)
                self.assertCountEqual(rendered.split(", "), ["@ rinsmeray", "masterpiece", "newest"])
                cleaned, artists = self.functions["extract_artist_conditioning_from_rendered_text"](rendered)
                self.assertEqual(artists, ["rinsmeray"])
                self.assertCountEqual(cleaned.split(", "), ["masterpiece", "newest"])

    def test_artist_extraction_preserves_sentence_to_metadata_newlines(self):
        extract = self.functions["extract_artist_conditioning_from_rendered_text"]
        for punctuation in (".", "!", "?"):
            for spacing in ("\n", " \n", "\n\n", "\r\n"):
                for metadata in ("worst quality", "oldest", "worst quality, oldest"):
                    with self.subTest(punctuation=punctuation, spacing=spacing, metadata=metadata):
                        text = f"Watermark: No visible signatures{punctuation}{spacing}@ Artist One, {metadata}"
                        cleaned, artists = extract(text)
                        self.assertEqual(artists, ["Artist One"])
                        self.assertEqual(cleaned, f"Watermark: No visible signatures{punctuation}{spacing.lstrip(' ')}{metadata}")

    def test_artist_extraction_keeps_commas_after_punctuation_tags(self):
        extract = self.functions["extract_artist_conditioning_from_rendered_text"]
        for tag in ("listen!!", "no thank you!", "moe moe kyun!", "!", "?", "..."):
            with self.subTest(tag=tag):
                cleaned, artists = extract(f"{tag}, @ Artist One, worst quality, oldest")
                self.assertEqual(cleaned, f"{tag}, worst quality, oldest")
                self.assertEqual(artists, ["Artist One"])
        cleaned, artists = extract("A rough sketch. @ Artist One, worst quality")
        self.assertEqual(cleaned, "A rough sketch. worst quality")
        self.assertEqual(artists, ["Artist One"])

    def test_adjacent_metadata_in_single_structured_modes_does_not_flatten_the_body(self):
        for source, mode, body in (
            ("min_individual_json", "min_individual_json", "character_1:\n  name: Belle"),
            ("min_individual_json", "min_individual_json_one_field", "character_1:\n  name: Belle"),
            ("min_individual_json", "min_individual_json_select_n_fields", "character_1:\n  name: Belle"),
            ("min_individual_md", "min_individual_md", "# Clothes\n- Coat\n  - Brass buttons"),
        ):
            caption = nlp_caption(
                (source, body), ("trigger", "@ Artist One\n@ d.y.x."),
                ("quality_tags", "masterpiece"), ("date_tags", "newest"),
            )
            with self.subTest(mode=mode), mock.patch.object(
                random, "shuffle", side_effect=lambda values: None,
            ), mock.patch.object(random, "randint", side_effect=lambda low, high: 1 if low == 1 else 0):
                rendered = self.render(caption, mode + "=1", "", False, 0)
            first_line = rendered.splitlines()[0].rstrip()
            self.assertCountEqual(first_line.split(", "), ["newest", "masterpiece", "@ d.y.x.", "@ Artist One"])
            self.assertIn(body, rendered.replace(" \n", "\n"))

    def test_booru_composites_use_the_same_tag_and_metadata_joining(self):
        caption = _v2(
            ("tags", "looking at viewer, solo"), ("brief_summary", "A person stands."),
            ("trigger", "@ Artist One"), ("quality_tags", "masterpiece"), ("date_tags", "newest"),
        )
        with mock.patch.object(random, "shuffle", side_effect=lambda values: None), mock.patch.object(
            random, "randint", side_effect=[0, 0, 4],
        ):
            rendered = self.render(caption, "tags+brief_summary=1", "", False, 0)
        self.assertEqual(rendered, "masterpiece, @ Artist One, looking at viewer, solo \nA person stands. \nnewest")

    def test_length_estimation_uses_comma_joined_tag_runs_and_keeps_body_indentation(self):
        caption = nlp_caption(
            ("tags", "looking at viewer, solo"), ("json_names", "character_1:\n  name: Belle"),
            ("trigger", "@ Artist One"), ("quality_tags", "masterpiece"), ("date_tags", "newest"),
        )
        subset = SimpleNamespace(merged_caption_mode_weights="tags=0.5,tags+json_names=0.5")
        candidates = self.functions["_caption_candidates_for_length_bucketing"](SimpleNamespace(caption=caption), subset)
        self.assertEqual(candidates[0], ("looking at viewer, solo, @ Artist One, masterpiece, newest", 0.5))
        self.assertEqual(candidates[1], (
            "looking at viewer, solo \ncharacter_1: \n  name: Belle \n@ Artist One, masterpiece, newest", 0.5,
        ))


if __name__ == "__main__":
    unittest.main()
