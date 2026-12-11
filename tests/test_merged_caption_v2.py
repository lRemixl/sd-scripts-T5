import ast
import json
import math
import os
import random
import re
import unicodedata
import unittest
from pathlib import Path
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]


def _load_merged_caption_functions():
    from library import caption_processing, train_util
    namespace = dict(vars(caption_processing))
    namespace['_caption_candidates_for_length_bucketing'] = train_util._caption_candidates_for_length_bucketing
    return namespace


def _v2(*sections):
    lines = ["<<<BOORU_ESSENCE_MERGED_CAPTIONS_V2>>>"]
    for name, text in sections:
        lines.extend(
            [
                f"<<<BOORU_ESSENCE_SECTION_BEGIN:{name}>>>",
                *text.splitlines(),
                f"<<<BOORU_ESSENCE_SECTION_END:{name}>>>",
            ]
        )
    lines.append("<<<BOORU_ESSENCE_MERGED_CAPTIONS_END>>>")
    return "\n".join(lines)


class MergedCaptionV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.functions = _load_merged_caption_functions()
        cls.is_merged = staticmethod(cls.functions["is_merged_caption_text"])
        cls.parse = staticmethod(cls.functions["parse_merged_caption_sections"])
        cls.render = staticmethod(cls.functions["render_merged_caption_text"])
        cls.scene_options = staticmethod(cls.functions["scene_json_one_field_options"])
        cls.extract_artist = staticmethod(cls.functions["extract_artist_conditioning_from_rendered_text"])

    def test_v1_and_v2_are_auto_detected(self):
        self.assertTrue(self.is_merged("<<<BOORU_ESSENCE_MERGED_CAPTIONS_V1>>>\n"))
        self.assertTrue(self.is_merged("\ufeff\n<<<BOORU_ESSENCE_MERGED_CAPTIONS_V2>>>\n"))
        self.assertFalse(self.is_merged("ordinary caption"))
        self.assertFalse(self.is_merged(" \r\n\t"))
        self.assertFalse(self.is_merged("prefix\n<<<BOORU_ESSENCE_MERGED_CAPTIONS_V2>>>"))

    def test_v2_parser_retains_all_known_and_future_multiline_sections(self):
        caption = _v2(
            ("trigger", "@ example artist"),
            ("scene_json", '{"characters": ["A"],\n"subject_count": 1}'),
            ("long_caption", "First sentence.\nSecond line."),
            ("10_word_summary", "A very short summary of the illustrated scene."),
            ("future_section", "future\ncontent"),
        )

        sections = self.parse(caption)

        self.assertEqual(sections["trigger"], "@ example artist")
        self.assertEqual(sections["scene_json"], '{"characters": ["A"],\n"subject_count": 1}')
        self.assertEqual(sections["long_caption"], "First sentence.\nSecond line.")
        self.assertEqual(sections["future_section"], "future\ncontent")

    def test_v2_parser_rejects_bad_framing(self):
        missing_footer = _v2(("tags", "1girl")).rsplit("\n", 1)[0]
        duplicate = _v2(("tags", "1girl"), ("tags", "solo"))
        mismatched = _v2(("tags", "1girl")).replace("SECTION_END:tags", "SECTION_END:trigger")

        for caption, message in (
            (missing_footer, "missing footer"),
            (duplicate, "duplicate section"),
            (mismatched, "ended by"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.parse(caption)

    def test_long_and_short_v2_modes_use_existing_weight_and_dropout_options(self):
        caption = _v2(
            ("trigger", "@ example artist"),
            ("long_caption", "First sentence. Second sentence."),
            ("10_word_summary", "A short summary."),
        )

        with mock.patch.object(random, "shuffle", lambda values: None), mock.patch.object(
            random, "randint", return_value=0
        ):
            long_render = self.render(caption, "long_caption=1", "", False, 0.0)
            dropped_long = self.render(caption, "long_caption=1", "long_caption=1", False, 0.0)
            short_render = self.render(caption, "10_word_summary=1", "", False, 0.0)

        self.assertIn("First sentence.", long_render)
        self.assertIn("Second sentence.", long_render)
        self.assertIn("@ example artist", long_render)
        self.assertEqual(dropped_long, "@ example artist")
        self.assertIn("A short summary.", short_render)

    def test_scene_json_and_future_sections_are_opaque_and_whole_section_dropout_applies(self):
        caption = _v2(("scene_json", '{"setting": "indoors, daytime"}'))
        rendered = self.render(caption, "scene_json=1", "", False, 0.0)
        dropped = self.render(caption, "scene_json=1", "scene_json=1", False, 0.0)

        self.assertEqual(rendered, '{"setting": "indoors, daytime"}')
        self.assertEqual(dropped, "")

    def test_scene_json_one_field_formats_values_and_excludes_fields_recursively(self):
        scene_json = json.dumps(
            {
                "characters": ["Example Character"],
                "species": ["human"],
                "subject_count": 1,
                "nsfw_level": "general",
                "perspective": "slightly low frontal view",
                "objects": ["window", "[wooden] chair"],
                "subjects": [
                    {
                        "anchor": "the subject",
                        "species": "human",
                        "pose": "standing",
                        "clothing": ["coat", "hat"],
                    }
                ],
                "text_in_image": [],
            }
        )

        options = self.scene_options(scene_json)

        self.assertIn("perspective: slightly low frontal view", options)
        self.assertIn("objects: window, wooden chair", options)
        subjects = next(option for option in options if option.startswith("subjects:"))
        self.assertIn("anchor: the subject", subjects)
        self.assertIn("pose: standing", subjects)
        self.assertIn("clothing: coat, hat", subjects)
        self.assertNotIn("species", subjects)
        self.assertFalse(any("[" in option or "]" in option for option in options))
        self.assertFalse(any(option.startswith("characters:") for option in options))
        self.assertFalse(any(option.startswith("subject count:") for option in options))
        self.assertFalse(any(option.startswith("nsfw level:") for option in options))
        self.assertFalse(any(option.startswith("text in image:") for option in options))

    def test_scene_json_one_field_works_in_composite_with_dropout_and_one_trigger(self):
        caption = _v2(
            ("trigger", "@ example artist"),
            ("scene_json", '{"perspective": "slightly low frontal view", "objects": ["window"]}'),
            ("tags", "1girl, indoors"),
        )

        with mock.patch.object(
            random, "choices", return_value=[["tags", "scene_json_one_field"]]
        ), mock.patch.object(
            random, "choice", return_value="perspective: slightly low frontal view"
        ), mock.patch.object(
            random, "shuffle", lambda values: None
        ), mock.patch.object(random, "randint", return_value=0):
            rendered = self.render(caption, "tags+scene_json_one_field=1", "", False, 0.0)
            dropped = self.render(
                caption,
                "tags+scene_json_one_field=1",
                "scene_json_one_field=1",
                False,
                0.0,
            )

        self.assertIn("1girl, indoors", rendered)
        self.assertIn("perspective: slightly low frontal view", rendered)
        self.assertEqual(rendered.count("@ example artist"), 1)
        library_caption, artist_names = self.extract_artist(rendered)
        self.assertEqual(artist_names, ["example artist"])
        self.assertNotIn("@ example artist", library_caption)
        self.assertIn("perspective: slightly low frontal view", library_caption)
        self.assertIn("1girl, indoors", dropped)
        self.assertNotIn("perspective:", dropped)
        self.assertEqual(dropped.count("@ example artist"), 1)

    def test_scene_json_one_field_rejects_invalid_json(self):
        caption = _v2(("scene_json", "not JSON"), ("tags", "1girl"))
        with self.assertRaisesRegex(ValueError, "valid JSON object"):
            self.render(caption, "tags+scene_json_one_field=1", "", False, 0.0)

    def test_scene_json_one_field_never_falls_back_to_excluded_raw_json(self):
        caption = _v2(
            (
                "scene_json",
                '{"characters": ["A"], "species": ["human"], '
                '"subject_count": 1, "nsfw_level": "general"}',
            )
        )
        self.assertEqual(self.render(caption, "scene_json_one_field=1", "", False, 0.0), "")

    def test_fallback_can_use_v2_only_prose(self):
        caption = _v2(("long_caption", "Only the V2 long caption is available."))
        rendered = self.render(caption, "tags=1", "", False, 0.0)
        self.assertEqual(rendered, "Only the V2 long caption is available.")


if __name__ == "__main__":
    unittest.main()
