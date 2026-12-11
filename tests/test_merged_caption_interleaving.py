import random
import unittest
from types import SimpleNamespace
from unittest import mock

from tests.test_merged_caption_v2 import _load_merged_caption_functions
from tests.test_merged_nlp_captions import nlp_caption
from tools.preview_dataset_captions import load_caption_runtime, subset_defaults


class CompositeInterleavingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.functions = _load_merged_caption_functions()
        cls.render = staticmethod(cls.functions["render_merged_caption_text"])

    def ordered_shuffle(self, order):
        def shuffle(values):
            if values and isinstance(values[0], tuple) and isinstance(values[0][1], bool):
                self.assertCountEqual([text for text, _ in values], order)
                by_text = {text: (text, is_tag) for text, is_tag in values}
                values[:] = [by_text[text] for text in order]
        return mock.patch.object(random, "shuffle", side_effect=shuffle)

    def test_tags_can_land_before_between_and_after_json_fields(self):
        character = "character_1:\n  name: Belle\n  clothing: coat, hat"
        caption = nlp_caption(
            ("tags", "tag1, tag2, tag3, tag4"),
            ("json_names", character + "\nbackground: A room.\nimage_effects: Soft light."),
        )
        order = ["tag4", "tag2", "image_effects: Soft light.", "background: A room.", "tag1", character, "tag3"]
        with self.ordered_shuffle(order):
            rendered = self.render(caption, "tags+json_names=1", "", True, 0)
        self.assertEqual(rendered, (
            "tag4, tag2 \nimage_effects: Soft light. \nbackground: A room. \ntag1 \n"
            "character_1: \n  name: Belle \n  clothing: coat, hat \ntag3"
        ))
        self.assertIn("A room. tag1", rendered.replace("\n", ""))

    def test_fields_from_multiple_nlp_modes_mix_in_the_same_pool(self):
        caption = nlp_caption(
            ("tags", "tag1, tag2, tag3"),
            ("json_names", "character_1: Belle stands.\nbackground: A room."),
            ("json_no_names", "atmosphere: Calm.\nimage_effects: Soft light."),
            ("trigger", "@ Artist One"), ("quality_tags", "masterpiece"), ("date_tags", "newest"),
        )
        order = [
            "tag1", "character_1: Belle stands.", "atmosphere: Calm.", "@ Artist One", "tag2",
            "background: A room.", "image_effects: Soft light.", "tag3", "masterpiece", "newest",
        ]
        with self.ordered_shuffle(order):
            rendered = self.render(caption, "tags+json_names+json_no_names=1", "", True, 0)
        self.assertEqual(rendered, (
            "tag1 \ncharacter_1: Belle stands. \natmosphere: Calm. \n@ Artist One, tag2 \n"
            "background: A room. \nimage_effects: Soft light. \ntag3, masterpiece, newest"
        ))
        self.assertEqual(rendered.count("@ Artist One"), 1)
        self.assertEqual(rendered.count("masterpiece"), 1)
        self.assertEqual(rendered.count("newest"), 1)

    def test_one_field_stays_atomic_and_prose_sentences_can_interleave(self):
        character = "character_1:\n  name: Belle\n  pose: standing"
        caption = nlp_caption(
            ("tags", "tag1, tag2"), ("json_names", character + "\nbackground: A room."),
            ("short", "Monkey D. Luffy stands by a ship. He smiles."),
        )
        order = ["Monkey D. Luffy stands by a ship.", "tag1", character, "tag2", "He smiles."]
        with self.ordered_shuffle(order), mock.patch.object(random, "choice", side_effect=lambda options: options[0]):
            rendered = self.render(caption, "tags+json_names_one_field+short=1", "", True, 0)
        self.assertEqual(rendered, (
            "Monkey D. Luffy stands by a ship. \ntag1 \ncharacter_1: \n  name: Belle \n"
            "  pose: standing \ntag2 \nHe smiles."
        ))
        self.assertNotIn("background:", rendered)

    def test_selected_markdown_blocks_interleave_without_detaching_nested_headings_or_lists(self):
        first = "# Person\n## Clothes\n- Coat\n  - Brass buttons"
        second = "# Setting\nA room."
        caption = nlp_caption(("tags", "tag1, tag2, tag3"), ("min_individual_md", first + "\n\n" + second))
        with self.ordered_shuffle(["tag1", second, "tag2", first, "tag3"]), mock.patch.object(random, "randint", return_value=2):
            rendered = self.render(caption, "tags+min_individual_md_select_n_fields=1", "", True, 0)
        self.assertEqual(rendered, (
            "tag1 \n# Setting \nA room. \ntag2 \n# Person \n## Clothes \n- Coat \n  - Brass buttons \ntag3"
        ))

    def test_no_shuffle_keeps_full_component_and_field_order(self):
        caption = nlp_caption(("tags", "tag1, tag2"), ("json_names", "character: Belle.\nbackground: A room."))
        self.assertEqual(self.render(caption, "tags+json_names=1", "", False, 0), (
            "tag1, tag2 \ncharacter: Belle. \nbackground: A room."
        ))

    def test_full_section_preamble_is_not_dropped_when_splitting_for_interleaving(self):
        caption = nlp_caption(("tags", "tag1"), ("json_names", "An introduction.\ncharacter: Belle."))
        with self.ordered_shuffle(["character: Belle.", "tag1", "An introduction."]):
            rendered = self.render(caption, "tags+json_names=1", "", True, 0)
        self.assertEqual(rendered, "character: Belle. \ntag1 \nAn introduction.")

    def test_newline_spaces_survive_artist_extraction_in_the_actual_caption_processor(self):
        runtime = load_caption_runtime()
        settings = subset_defaults(runtime)
        settings.update(
            merged_caption_mode_weights="tags+json_names=1", shuffle_caption=True,
            enable_artist_conditioning_library=True,
        )
        subset = SimpleNamespace(**settings)
        state = SimpleNamespace(current_epoch=1, current_step=0, max_train_steps=1000,
                                log_caption_dropout=False, log_caption_tag_dropout=False, replacements={})
        character = "character_1:\n  name: Belle"
        caption = nlp_caption(("tags", "tag1, tag2"), ("json_names", character),
                              ("trigger", "@ d.y.x."), ("quality_tags", "masterpiece"))
        with self.ordered_shuffle(["@ d.y.x.", "tag1", character, "tag2", "masterpiece"]):
            rendered, artists = runtime.process_caption(state, subset, caption, "1234.webp", return_artist_conditioning=True)
        self.assertEqual(artists, ["d.y.x."])
        self.assertEqual(rendered, "tag1 \ncharacter_1: \n  name: Belle \ntag2, masterpiece")
        self.assertNotIn("Belle" + "tag2", rendered.replace("\n", ""))
        for line in rendered.splitlines(keepends=True):
            if line.endswith("\n") and line.strip():
                self.assertTrue(line.endswith(" \n"), repr(line))

    def test_newline_padding_is_idempotent_preserves_indentation_and_handles_crlf(self):
        pad = self.functions["caption_with_newline_spaces"]
        padded = pad("abc xyz.\r\ntag1, tag2\r\n\r\ncharacter:\n  name: Belle")
        self.assertEqual(padded, "abc xyz. \ntag1, tag2 \n\ncharacter: \n  name: Belle")
        self.assertEqual(pad(padded), padded)
        self.assertIn("xyz. tag1", padded.replace("\n", ""))


if __name__ == "__main__":
    unittest.main()
