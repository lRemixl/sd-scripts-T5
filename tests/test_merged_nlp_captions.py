import random
import unittest
from types import SimpleNamespace
from unittest import mock

from tests.test_merged_caption_v2 import _load_merged_caption_functions


def nlp_caption(*sections):
    lines = ["<<<ANIME_MULTI_CAPTIONS_V5>>>"]
    for name, text in sections:
        lines.extend([
            f"<<<ANIME_MULTI_CAPTIONS_V5_SECTION_BEGIN:{name}>>>",
            text,
            f"<<<ANIME_MULTI_CAPTIONS_V5_SECTION_END:{name}>>>",
        ])
    lines.append("<<<ANIME_MULTI_CAPTIONS_V5_END>>>")
    return "\n".join(lines)


class MergedNLPCaptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.functions = _load_merged_caption_functions()
        cls.parse = staticmethod(cls.functions["parse_merged_caption_sections"])
        cls.render = staticmethod(cls.functions["render_merged_caption_text"])
        cls.body = staticmethod(cls.functions["render_merged_nlp_section"])

    def test_multiline_sidecar_is_recognized_without_a_format_in_image_name(self):
        caption = nlp_caption(("json_names", "character_1:\n  name: Belle\n  clothing: shirt, skirt"))
        self.assertTrue(self.functions["is_merged_caption_text"](caption))
        self.assertEqual(
            self.functions["select_caption_text"](caption.splitlines(keepends=True), "1234.webp", False),
            caption,
        )
        self.assertEqual(self.parse(caption)["json_names"], "character_1:\n  name: Belle\n  clothing: shirt, skirt")

    def test_all_requested_modes_render_with_shared_metadata_once(self):
        supported = self.functions["NLP_MERGED_CAPTION_MODES"]
        self.assertEqual(len(supported), 13)
        for mode in (*supported, "tags"):
            with self.subTest(mode=mode):
                text = "Belle, Alice" if mode in ("tags", "chars") else "A subject by a window. Another sentence."
                caption = nlp_caption(
                    (mode, text), ("trigger", "@ Artist One\n@ d.y.x."),
                    ("quality_tags", "masterpiece"), ("date_tags", "new"),
                )
                rendered = self.render(caption, f"{mode}=1", "", False, 0)
                body_units = ("Belle", "Alice") if mode in ("tags", "chars") else (text,)
                for expected in (*body_units, "@ Artist One", "@ d.y.x.", "masterpiece", "new"):
                    self.assertEqual(rendered.count(expected), 1)
                self.assertNotIn("<<<", rendered)

    def test_parser_rejects_missing_footer_duplicates_and_mismatched_or_nested_markers(self):
        valid = nlp_caption(("short", "A caption."))
        cases = [
            (valid.rsplit("\n", 1)[0], "missing footer"),
            (nlp_caption(("short", "One"), ("short", "Two")), "duplicate section"),
            (valid.replace("SECTION_END:short", "SECTION_END:tags"), "ended by"),
            (valid.replace("A caption.", "<<<ANIME_MULTI_CAPTIONS_V5_SECTION_BEGIN:tags>>>"), "nested begin"),
        ]
        for caption, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.parse(caption)

    def test_unknown_sections_are_retained_and_missing_modes_use_nlp_fallback(self):
        caption = nlp_caption(("short", "A subject smiles."), ("future_variant", "Future content"))
        self.assertEqual(self.parse(caption)["future_variant"], "Future content")
        self.assertEqual(self.render(caption, "missing=1", "", False, 0), "A subject smiles.")

    def test_composite_and_tag_only_candidates_keep_separate_relative_weights(self):
        sections = self.parse(nlp_caption(("short", "A subject smiles."), ("tags", "solo, outdoors")))
        with mock.patch.object(random, "choices", return_value=[["short", "tags"]]) as choose:
            selected = self.functions["choose_merged_caption_modes"](
                sections, "short+tags=0.05,tags=0.05,missing+tags=0.90"
            )
        self.assertEqual(selected, ["short", "tags"])
        self.assertEqual(choose.call_args.kwargs["weights"], [0.05, 0.05])
        self.assertEqual(choose.call_args.args[0], [["short", "tags"], ["tags"]])

    def test_composite_sections_and_metadata_have_independent_dropout(self):
        caption = nlp_caption(
            ("short", "A subject smiles. Another sentence."), ("tags", "solo, outdoors"),
            ("trigger", "@ Artist One\n@ Artist Two"),
            ("quality_tags", "masterpiece"), ("date_tags", "newest"),
        )
        rendered = self.render(
            caption, "short+tags=1", "short=1,tags=0,trigger=0,quality_tags=1,date_tags=1", False, 0,
        )
        self.assertIn("solo, outdoors", rendered)
        self.assertNotIn("smiles", rendered)
        self.assertNotIn("Another", rendered)
        self.assertNotIn("masterpiece", rendered)
        self.assertNotIn("newest", rendered)
        self.assertEqual(rendered.count("@ Artist One"), 1)
        self.assertEqual(rendered.count("@ Artist Two"), 1)

    def test_formatted_json_keeps_nested_field_structure_and_never_needs_json_decoding(self):
        text = 'character_1:\n  name: Belle\n  description: She says "Hello!"\nbackground: An indoor room.'
        self.assertEqual(self.body(text, "json_names", False, 0), text)
        with mock.patch.object(random, "shuffle", side_effect=lambda values: values.reverse()):
            shuffled = self.body(text, "json_names", True, 0)
        self.assertIn('character_1:\n  description: She says "Hello!"\n  name: Belle', shuffled)
        self.assertTrue(shuffled.startswith("background: An indoor room."))
        self.assertEqual(self.body(text, "json_names", True, 1), "")

    def test_markdown_shuffles_complete_heading_and_list_blocks(self):
        text = "# Character\n## Clothes\n- Coat\n  - Brass buttons\n- Hat\n\n# Setting\nA room."
        with mock.patch.object(random, "shuffle", side_effect=lambda values: values.reverse()):
            shuffled = self.body(text, "min_individual_md", True, 0)
        self.assertIn("# Character\n## Clothes", shuffled)
        self.assertIn("- Coat\n  - Brass buttons", shuffled)
        self.assertTrue(shuffled.startswith("# Setting\nA room."))
        self.assertEqual(self.body(text, "min_individual_md", True, 1), "")

    def test_numbered_json_objects_keep_their_own_fields_when_shuffled(self):
        text = (
            "characters:\n"
            "  1.\n    name: Belle\n    eyes: blue\n"
            "  2.\n    name: Alice\n    eyes: green\n"
            "background: A room."
        )
        with mock.patch.object(random, "shuffle", side_effect=lambda values: values.reverse()):
            shuffled = self.body(text, "min_individual_json", True, 0)
        self.assertIn("  2.\n    eyes: green\n    name: Alice", shuffled)
        self.assertIn("  1.\n    eyes: blue\n    name: Belle", shuffled)
        self.assertLess(shuffled.index("  2."), shuffled.index("  1."))
        self.assertEqual(self.body(text, "min_individual_json", True, 1), "")

    def test_sentence_dropout_preserves_names_with_initials(self):
        with mock.patch.object(random, "random", side_effect=[0.9, 0.1]):
            result = self.body("Monkey D. Luffy stands by a ship. He smiles.", "short", False, 0.5)
        self.assertEqual(result, "Monkey D. Luffy stands by a ship.")

    def test_multiple_trigger_artists_work_for_library_and_repeat_balancing(self):
        caption = nlp_caption(
            ("short", "A scene."), ("chars", "Belle, Alice"),
            ("trigger", "@ Artist One\n@ d.y.x."), ("date_tags", "newest"),
        )
        for shuffle in (False, True):
            with self.subTest(shuffle=shuffle):
                rendered = self.render(caption, "short+chars=1", "trigger=0", shuffle, 0)
                cleaned, artists = self.functions["extract_artist_conditioning_from_rendered_text"](rendered)
                self.assertCountEqual(artists, ["Artist One", "d.y.x."])
                self.assertNotIn("@", cleaned)
                self.assertIn("A scene.", cleaned)
        self.assertEqual(self.functions["extract_balance_artist_tags"](caption), ["@ artist one", "@ d.y.x."])

    def test_length_bucketing_matches_composite_weights_and_preserves_nlp_indentation_without_rng(self):
        text = "character_1:\n  name: Belle\nbackground: A room."
        caption = nlp_caption(("json_names", text), ("tags", "solo"), ("trigger", "@ Artist One\n@ Artist Two"))
        subset = SimpleNamespace(
            merged_caption_mode_weights="json_names+tags=0.75,tags=0.25", caption_prefix=None, caption_suffix=None,
        )
        state = random.getstate()
        candidates = self.functions["_caption_candidates_for_length_bucketing"](SimpleNamespace(caption=caption), subset)
        self.assertEqual(random.getstate(), state)
        self.assertEqual([weight for _, weight in candidates], [0.75, 0.25])
        self.assertIn(text + "\nsolo", candidates[0][0].replace(" \n", "\n"))
        self.assertEqual(candidates[0][0].count("@ Artist One"), 1)
        self.assertEqual(candidates[0][0].count("@ Artist Two"), 1)

    def test_json_one_field_keeps_label_nested_content_and_punctuated_character_keys(self):
        text = (
            "Ignored preamble\n"
            "Carcano M1891 (Girls' Frontline): A character stands.\n"
            "character_2:\n  name: Belle\n  clothing: coat, hat\n"
            "background: An indoor room.\n"
            "empty:\n"
        )
        options = self.functions["nlp_caption_one_field_options"](text, "json_names")
        self.assertEqual(options, [
            "Carcano M1891 (Girls' Frontline): A character stands.",
            "character_2:\n  name: Belle\n  clothing: coat, hat",
            "background: An indoor room.",
        ])

    def test_markdown_one_field_keeps_children_with_their_parent_heading(self):
        text = (
            "Ignored preamble\n"
            "1. # 1. Character\nA girl stands.\n## Clothes\n- Coat\n  - Brass buttons\n"
            "# 2. Setting\nA room.\n"
            "# 3. Empty\n"
        )
        options = self.functions["nlp_caption_one_field_options"](text, "min_individual_md")
        self.assertEqual(options, [
            "1. # 1. Character\nA girl stands.\n## Clothes\n- Coat\n  - Brass buttons",
            "# 2. Setting\nA room.",
        ])

    def test_all_structured_one_field_modes_render_one_selected_block_in_composites(self):
        mappings = self.functions["NLP_MERGED_CAPTION_ONE_FIELD_MODES"]
        self.assertEqual(len(mappings), 7)
        for virtual_mode, source_mode in mappings.items():
            is_markdown = "_" + source_mode in self.functions["NATURAL_LANGUAGE_CAPTION_MD_FORMATS"]
            text = "# Character\nA girl stands.\n# Setting\nA room." if is_markdown else "character: A girl stands.\nsetting: A room."
            expected = "# Setting\nA room." if is_markdown else "setting: A room."
            caption = nlp_caption(
                (source_mode, text), ("tags", "solo, indoors"),
                ("trigger", "@ Artist One\n@ d.y.x."), ("date_tags", "newest"),
            )
            for shuffle in (False, True):
                with self.subTest(mode=virtual_mode, shuffle=shuffle), mock.patch.object(
                    random, "choice", side_effect=lambda options: options[-1],
                ) as choose_field:
                    rendered = self.render(caption, f"tags+{virtual_mode}=1", "", shuffle, 0)
                self.assertIn(expected, rendered.replace(" \n", "\n"))
                self.assertNotIn("A girl stands.", rendered)
                self.assertIn("solo", rendered)
                self.assertIn("indoors", rendered)
                self.assertEqual(len(choose_field.call_args.args[0]), 2)
                cleaned, artists = self.functions["extract_artist_conditioning_from_rendered_text"](rendered)
                self.assertCountEqual(artists, ["Artist One", "d.y.x."])
                self.assertIn(expected, cleaned)
                self.assertEqual(rendered.count("newest"), 1)

    def test_one_field_dropout_drops_the_complete_field_independently_of_source_section(self):
        caption = nlp_caption(
            ("json_names", "character: A girl stands.\nsetting: A room."),
            ("tags", "solo, indoors"), ("trigger", "@ Artist One"),
        )
        dropped = self.render(
            caption, "tags+json_names_one_field=1",
            "tags=0,json_names_one_field=1,trigger=0", False, 0,
        )
        self.assertIn("solo, indoors", dropped)
        self.assertIn("@ Artist One", dropped)
        self.assertNotIn("character:", dropped)
        self.assertNotIn("setting:", dropped)
        kept = self.render(
            caption, "tags+json_names_one_field=1",
            "tags=0,json_names=1,json_names_one_field=0,trigger=0", False, 1,
        )
        self.assertTrue("character:" in kept or "setting:" in kept)
        self.assertIn("solo, indoors", kept)
        with mock.patch.object(random, "random", return_value=0.4):
            fractional_drop = self.render(
                caption, "tags+json_names_one_field=1",
                "tags=0,json_names_one_field=0.5,trigger=0", False, 0,
            )
        self.assertNotIn("character:", fractional_drop)
        self.assertNotIn("setting:", fractional_drop)

    def test_missing_empty_and_unstructured_virtual_sources_are_excluded_from_mode_weights(self):
        for source_text in ("", "empty:", "An unlabelled description."):
            caption = nlp_caption(("json_names", source_text), ("tags", "solo"))
            with self.subTest(source=source_text), mock.patch.object(random, "choices", return_value=[["tags"]]) as choose:
                rendered = self.render(caption, "tags+json_names_one_field=0.25,tags=0.75", "", False, 0)
            self.assertEqual(rendered, "solo")
            self.assertEqual(choose.call_args.args[0], [["tags"]])
            self.assertEqual(choose.call_args.kwargs["weights"], [0.75])

    def test_length_estimates_expand_one_field_options_without_changing_composite_probability(self):
        nested = "character_1:\n  name: Belle\n  eyes: blue"
        caption = nlp_caption(
            ("json_names", nested + "\nbackground: A room."),
            ("tags", "solo"), ("trigger", "@ Artist One"),
        )
        subset = SimpleNamespace(
            merged_caption_mode_weights="tags=0.90,tags+json_names_one_field=0.10",
            caption_prefix=None, caption_suffix=None,
        )
        state = random.getstate()
        candidates = self.functions["_caption_candidates_for_length_bucketing"](SimpleNamespace(caption=caption), subset)
        self.assertEqual(random.getstate(), state)
        self.assertEqual([weight for _, weight in candidates], [0.90, 0.05, 0.05])
        self.assertIn(nested, candidates[1][0].replace(" \n", "\n"))
        self.assertNotIn("background:", candidates[1][0])
        self.assertIn("background: A room.", candidates[2][0])
        self.assertNotIn("character_1:", candidates[2][0])


if __name__ == "__main__":
    unittest.main()
