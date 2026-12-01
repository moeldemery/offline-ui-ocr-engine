from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import patch

import main


class MainPipelineBatchTests(TestCase):
    def test_batch_initializes_once_and_processes_images_sequentially(self):
        events = []
        output_folders = []
        config = {"runtime": {"ocr": {"engine": "rapidocr"}}}

        def run_image(**kwargs):
            events.append(Path(kwargs["image_path"]).name)
            output_folders.append(kwargs["image_output_folder"])
            self.assertFalse(kwargs["initialize_s0"])
            return ({"image": kwargs["image_path"]}, Path(kwargs["image_path"]))

        with (
            patch.object(
                main,
                "initialize_system",
                side_effect=lambda _config: events.append("S0"),
            ) as initialize,
            patch.object(
                main, "_run_single_image_pipeline", side_effect=run_image
            ),
        ):
            results = main.run_pipeline_batch(
                ["first.png", "second.png", "first.png"],
                config=config,
            )

        initialize.assert_called_once_with(config)
        self.assertEqual(events, ["S0", "first.png", "second.png", "first.png"])
        self.assertEqual(output_folders, ["first", "second", "first_2"])
        self.assertEqual(
            [payload["image"] for payload, _ in results],
            ["first.png", "second.png", "first.png"],
        )

    def test_cli_accepts_multiple_images_and_keeps_config_default(self):
        config = {
            "main": {"save_debug": True, "image_filename": "snapshot1.png"},
            "s1_theme": {"threshold": 115},
            "s2_ocr": {"lang": None},
            "s7_output": {"include_containers": False},
            "runtime": {"ocr": {"engine": "rapidocr", "engines": ["rapidocr"]}},
        }

        with patch.object(sys, "argv", ["main.py", "one.png", "two.png"]):
            args = main._parse_args(config)
        self.assertEqual(args.images, ["one.png", "two.png"])

        with patch.object(sys, "argv", ["main.py"]):
            args = main._parse_args(config)
        self.assertEqual(args.images, [main.PROJECT_DIR / "snapshot1.png"])

        config["main"]["image_filenames"] = ["first.png", "second.png"]
        with patch.object(sys, "argv", ["main.py"]):
            args = main._parse_args(config)
        self.assertEqual(
            args.images,
            [main.PROJECT_DIR / "first.png", main.PROJECT_DIR / "second.png"],
        )

    def test_batch_uses_configured_image_list_when_paths_are_omitted(self):
        config = {
            "main": {"image_filenames": ["first.png", "second.png"]},
            "runtime": {"ocr": {"engine": "rapidocr"}},
        }
        processed = []

        with (
            patch.object(main, "initialize_system") as initialize,
            patch.object(
                main,
                "_run_single_image_pipeline",
                side_effect=lambda **kwargs: (
                    processed.append(kwargs["image_path"]) or {},
                    kwargs["image_path"],
                ),
            ),
        ):
            results = main.run_pipeline_batch(config=config)

        initialize.assert_called_once_with(config)
        self.assertEqual(
            processed,
            [main.PROJECT_DIR / "first.png", main.PROJECT_DIR / "second.png"],
        )
        self.assertEqual(len(results), 2)
