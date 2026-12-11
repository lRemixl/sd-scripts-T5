import json
import logging
import unittest

from library import safetensors_metadata


class SafetensorsMetadataTests(unittest.TestCase):
    def setUp(self):
        self.minimum = {"ss_network_module": "networks.lora", "modelspec.architecture": "stable-diffusion-xl-v1-base/lora"}

    def test_small_metadata_is_unchanged(self):
        metadata = {**self.minimum, "ss_comment": "small"}

        selected, reduction, original_size, selected_size = safetensors_metadata.prepare_metadata_for_save(
            metadata, self.minimum, max_metadata_bytes=1024
        )

        self.assertEqual(selected, metadata)
        self.assertIsNone(reduction)
        self.assertEqual(original_size, selected_size)

    def test_oversized_caption_frequency_is_removed_from_both_locations(self):
        frequency = {f"long unique caption fragment {index}": 1 for index in range(100)}
        metadata = {
            **self.minimum,
            "ss_tag_frequency": json.dumps({"dataset": frequency}),
            "ss_datasets": json.dumps([{"tag_frequency": {"dataset": frequency}, "resolution": [1024, 1024]}]),
            "ss_comment": "keep me",
        }

        selected, reduction, original_size, selected_size = safetensors_metadata.prepare_metadata_for_save(
            metadata, self.minimum, max_metadata_bytes=1024
        )

        self.assertEqual(reduction, "caption_frequency")
        self.assertGreater(original_size, selected_size)
        self.assertNotIn("ss_tag_frequency", selected)
        self.assertNotIn("tag_frequency", json.loads(selected["ss_datasets"])[0])
        self.assertEqual(selected["ss_comment"], "keep me")
        self.assertEqual(selected["ss_metadata_reduced"], "True")

    def test_other_oversized_metadata_falls_back_to_minimum(self):
        metadata = {**self.minimum, "ss_training_comment": "x" * 4096}

        selected, reduction, _, _ = safetensors_metadata.prepare_metadata_for_save(
            metadata, self.minimum, max_metadata_bytes=512
        )

        self.assertEqual(reduction, "minimum")
        self.assertNotIn("ss_training_comment", selected)
        self.assertEqual(selected["ss_network_module"], "networks.lora")
        self.assertEqual(selected["ss_metadata_reduced"], "True")

    def test_serializer_header_error_retries_with_minimum_metadata(self):
        calls = []

        def save_weights(file, dtype, metadata):
            calls.append(dict(metadata))
            if len(calls) == 1:
                raise RuntimeError("Error while serializing: header too large")

        result = safetensors_metadata.save_weights_with_metadata_fallback(
            save_weights,
            "checkpoint.safetensors",
            None,
            {**self.minimum, "ss_comment": "ordinary"},
            self.minimum,
            logging.getLogger(__name__),
            max_metadata_bytes=4096,
        )

        self.assertEqual(result, "minimum_after_error")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1]["ss_metadata_reduced"], "True")
        self.assertNotIn("ss_comment", calls[1])

    def test_compact_header_too_large_error_is_recognized(self):
        self.assertTrue(safetensors_metadata.is_header_too_large_error(RuntimeError("HeaderTooLarge")))

    def test_unrelated_serialization_error_is_not_retried(self):
        calls = []

        def save_weights(file, dtype, metadata):
            calls.append(metadata)
            raise RuntimeError("disk full")

        with self.assertRaisesRegex(RuntimeError, "disk full"):
            safetensors_metadata.save_weights_with_metadata_fallback(
                save_weights,
                "checkpoint.safetensors",
                None,
                self.minimum,
                self.minimum,
                logging.getLogger(__name__),
                max_metadata_bytes=4096,
            )

        self.assertEqual(len(calls), 1)

    def test_non_safetensors_output_is_not_reduced(self):
        calls = []
        metadata = {**self.minimum, "ss_training_comment": "x" * 4096}

        def save_weights(file, dtype, selected_metadata):
            calls.append(dict(selected_metadata))

        result = safetensors_metadata.save_weights_with_metadata_fallback(
            save_weights,
            "checkpoint.pt",
            None,
            metadata,
            self.minimum,
            logging.getLogger(__name__),
            max_metadata_bytes=512,
        )

        self.assertIsNone(result)
        self.assertEqual(calls, [metadata])


if __name__ == "__main__":
    unittest.main()
