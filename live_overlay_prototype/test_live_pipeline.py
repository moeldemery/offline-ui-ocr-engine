"""Runner regression tests with fake initialized OCR, no desktop/network required."""
from copy import deepcopy
from time import perf_counter
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch, Mock
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from pipeline_runner import PipelineRunner


class LivePipelineTests(TestCase):
    def setUp(self):
        self.img = np.zeros((100, 240, 3), dtype=np.uint8)
        self.img[20:40, 20:120] = 220
        engine = Mock(return_value=SimpleNamespace(
            txts=["Test"], scores=[0.99],
            boxes=np.array([[[23,23],[58,23],[58,35],[23,35]]], dtype=np.float32)))
        self.engine = engine
        self.init = Mock(return_value={"engine_name":"rapidocr", "ocr_engine":engine,
                                       "init_report":{}})
        with patch("src.s0_initialization.initialize_system", self.init):
            self.runner = PipelineRunner({"runtime":{"ocr":{"engine":"rapidocr"}},
                                          "s2_ocr":{"engine":"rapidocr"},
                                          "s3_preprocess":{"generate_text_mask":False}})

    def test_two_frames_single_engine(self):
        original = self.img.copy()
        for expected in [1, 2]:
            r = self.runner.run(self.img, perf_counter())
            self.assertIsNone(r.error)
            self.assertEqual(r.frame_id, expected)
            self.assertEqual(set(r.stages), {1,2,3,4,5})
            self.assertEqual(set(r.timings_ms), {1,2,3,4,5})
            self.assertEqual(r.stages[3]["border_img"].shape, (100, 240))
            self.assertIsNone(r.stages[3]["text_mask"])
            self.assertGreaterEqual(r.processing_ms, 0)
        self.init.assert_called_once()
        self.assertEqual(self.engine.call_count, 2)
        self.assertTrue(np.array_equal(original, self.img))

    def test_s4_mutation_isolated(self):
        classify = self.runner.classify
        def mutating(*args, **kwargs):
            kwargs["raw_ocr_items"][0]["text"] = "Changed"
            return classify(*args, **kwargs)
        self.runner.classify = mutating
        r = self.runner.run(self.img, perf_counter())
        self.assertIsNone(r.error)
        self.assertEqual(r.stages[2]["raw_items"][0]["text"], "Test")

    def test_empty_ocr_is_valid(self):
        self.engine.return_value = SimpleNamespace(txts=[], scores=[], boxes=None)
        r = self.runner.run(self.img, perf_counter())
        self.assertIsNone(r.error)
        self.assertEqual(r.stages[2]["raw_items"], [])
        self.assertIn(5, r.stages)

    def test_stage_failure_not_mixed_with_previous_frame(self):
        first = self.runner.run(self.img, perf_counter())
        self.assertIsNone(first.error)
        self.runner.classify = Mock(side_effect=ValueError("synthetic failure"))
        second = self.runner.run(self.img, perf_counter())
        self.assertEqual(second.frame_id, 2)
        self.assertEqual(set(second.stages), {1,2,3})
        self.assertIn(4, second.timings_ms)
        self.assertNotIn(5, second.timings_ms)
        self.assertTrue(second.error.startswith("S4:"))
        self.assertIn(5, first.stages)

if __name__ == "__main__":
    main()
