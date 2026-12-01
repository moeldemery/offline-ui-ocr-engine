from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

import main


class MainPipelineOrderTests(TestCase):
    def test_ocr_runs_before_preprocessing_and_stage4_png_is_saved(self):
        order = []
        config = {
            "main": {
                "image_filename": "unused.png",
                "output_dir": "output",
                "output_filename_template": "{stem}.json",
                "debug_dir": "debug",
                "save_debug": True,
                "debug_filename_templates": {
                    "stage2": "s2_{stem}_ocr_{engine}.png",
                    "stage3": "s3_{stem}_preprocess.png",
                    "stage4_classified": "s4_{stem}_classified.png",
                    "stage5": "s5_{stem}_states.png",
                    "stage6": "s6_{stem}_graph.png",
                    "stage7": "s7_{stem}_final.png",
                },
                "debug_json_filename_templates": {},
            },
            "s1_theme": {"threshold": 115, "downscaling_width": 320},
            "s2_ocr": {
                "engine": "rapidocr",
                "lang": None,
                "min_confidence": 0.4,
                "fallback_text_height": 14.0,
            },
            "s3_preprocess": {
                "resolution_scale": {
                    "baseline_width": 100.0,
                    "baseline_height": 100.0,
                    "minimum": 0.75,
                    "maximum": 2.25,
                    "fallback": 1.0,
                    "decimal_places": 3,
                },
                "canny_low": 50,
                "canny_high": 140,
                "blackhat_thresh": 48,
                "generate_text_mask": True,
            },
            "s4_geometry": {},
            "s5_state": {"toggle_ink_threshold": 0.14},
            "s6_graph": {},
            "s7_output": {"include_containers": False},
            "runtime": {"ocr": {"engine": "rapidocr"}},
        }

        def run_ocr(*args, **kwargs):
            order.append("ocr")
            return {
                "text_height": 14.0,
                "initial_labels": [],
                "phrase_items": [],
                "raw_items": [],
                "engine": "rapidocr",
                "elapsed_seconds": 0.1,
            }

        def preprocess(*args, **kwargs):
            order.append("preprocess")
            return {"border_img": np.zeros((100, 100), dtype=np.uint8)}

        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "screen.png"
            Image.new("RGB", (100, 100), "white").save(image_path)
            with (
                patch.object(main, "initialize_system"),
                patch.object(main, "get_ocr_engine", return_value=object()),
                patch.object(main, "get_engine_name", return_value="rapidocr"),
                patch.object(
                    main,
                    "detect_theme_from_image",
                    return_value={"detected_theme": "light"},
                ),
                patch.object(main, "run_ocr_stage", side_effect=run_ocr),
                patch.object(main, "build_border_map_from_array", side_effect=preprocess),
                patch.object(main, "_write_stage_debug"),
                patch.object(main, "run_geometry_and_classify", return_value={"elements": []}),
                patch.object(main, "infer_ui_states", return_value={"elements": []}),
                patch.object(main, "build_ui_graph", return_value=[]),
                patch.object(main, "save_classified_visualization") as save_classified,
                patch.object(main, "save_state_visualization") as save_states,
                patch.object(main, "draw_graph"),
                patch.object(main, "save_final_visualization"),
                patch.object(
                    main,
                    "build_structured_ui_output",
                    return_value={"elements": [], "summary": {"element_count": 0}},
                ),
            ):
                _, output_path = main.run_pipeline(
                    image_path=image_path,
                    debug_dir=root / "debug",
                    save_debug=True,
                    config=config,
                )
            self.assertTrue(output_path.exists())

        self.assertEqual(order, ["ocr", "preprocess"])
        self.assertEqual(output_path, root / "debug" / "screen" / "screen.json")
        self.assertEqual(
            save_classified.call_args.args[2],
            root / "debug" / "screen" / "s4_screen_classified.png",
        )
        self.assertEqual(
            save_states.call_args.args[2],
            root / "debug" / "screen" / "s5_screen_states.png",
        )
