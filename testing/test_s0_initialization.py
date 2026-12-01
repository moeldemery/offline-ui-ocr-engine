"""
Test suite for S0 System Initialization

Tests cover:
- Invalid configuration types
- Invalid engine names
- Repeated identical initialization
- Conflicting initialization
- Independent configuration snapshots
- Missing model files
- Directories supplied as model files
- Actual constructor parameter propagation
- CPU provider configuration
- Missing Tesseract executable
- Missing language resources
- Warm-up failure reporting
- Exactly one RapidOCR construction per process
- Runtime reuse across multiple inference calls
"""

import pytest
import json
import os
import shutil
from pathlib import Path
from unittest.mock import patch, MagicMock, PropertyMock
import tempfile

# Import the module under test
import src.s0_initialization as s0_initialization


@pytest.fixture(autouse=True)
def reset_runtime():
    """Reset the module-global runtime before and after every test."""
    s0_initialization._RUNTIME = None
    yield
    s0_initialization._RUNTIME = None


class TestValidateRuntimeConfig:
    """Tests for validate_runtime_config function."""

    def test_valid_config(self):
        """Test validation of a valid configuration."""
        config = {
            "runtime": {
                "opencv": {
                    "num_threads": 2,
                    "use_opencl": False,
                    "use_optimized": True
                },
                "ocr": {
                    "engine": "rapidocr",
                    "use_orientation_cls": False,
                    "rec_batch_num": 6,
                    "intra_op_threads": 2,
                    "inter_op_threads": 1,
                    "warmup_enabled": True,
                    "model_paths": {
                        "det": "det.onnx",
                        "rec": "rec.onnx"
                    }
                }
            }
        }
        result = s0_initialization.validate_runtime_config(config)
        assert result["opencv"]["num_threads"] == 2
        assert result["ocr"]["engine"] == "rapidocr"

    def test_invalid_runtime_type(self):
        """Test that non-dict runtime section raises ValueError."""
        config = {"runtime": "not a dict"}
        with pytest.raises(ValueError, match="'runtime' section must be a dictionary"):
            s0_initialization.validate_runtime_config(config)

    def test_missing_runtime_section(self):
        """Test that missing runtime section uses defaults."""
        config = {}
        result = s0_initialization.validate_runtime_config(config)
        assert result["opencv"]["num_threads"] == 2
        assert result["ocr"]["engine"] == "rapidocr"

    def test_invalid_opencv_type(self):
        """Test that non-dict opencv config raises ValueError."""
        config = {"runtime": {"opencv": "not a dict"}}
        with pytest.raises(ValueError, match="'runtime.opencv' must be a dictionary"):
            s0_initialization.validate_runtime_config(config)

    def test_invalid_num_threads(self):
        """Test invalid num_threads values."""
        for val in [-1, "2", True, 2.5]:
            config = {"runtime": {"opencv": {"num_threads": val}}}
            with pytest.raises(ValueError, match="num_threads"):
                s0_initialization.validate_runtime_config(config)

    def test_invalid_use_opencl(self):
        """Test invalid use_opencl values."""
        config = {"runtime": {"opencv": {"use_opencl": "false"}}}
        with pytest.raises(ValueError, match="use_opencl"):
            s0_initialization.validate_runtime_config(config)

    def test_invalid_use_optimized(self):
        """Test invalid use_optimized values."""
        config = {"runtime": {"opencv": {"use_optimized": 1}}}
        with pytest.raises(ValueError, match="use_optimized"):
            s0_initialization.validate_runtime_config(config)

    def test_invalid_ocr_type(self):
        """Test that non-dict ocr config raises ValueError."""
        config = {"runtime": {"ocr": "not a dict"}}
        with pytest.raises(ValueError, match="'runtime.ocr' must be a dictionary"):
            s0_initialization.validate_runtime_config(config)

    def test_invalid_engine_type(self):
        """Test invalid engine type."""
        config = {"runtime": {"ocr": {"engine": 123}}}
        with pytest.raises(ValueError, match="must be a string"):
            s0_initialization.validate_runtime_config(config)

    def test_invalid_engine_name(self):
        """Test invalid engine name."""
        config = {"runtime": {"ocr": {"engine": "invalid_engine"}}}
        with pytest.raises(ValueError, match="must be 'tesseract' or 'rapidocr'"):
            s0_initialization.validate_runtime_config(config)

    def test_engine_case_insensitive(self):
        """Test engine name is case insensitive."""
        for engine in ["RAPIDOCR", "RapidOCR", "tesseract", "TESSERACT"]:
            config = {"runtime": {"ocr": {"engine": engine}}}
            result = s0_initialization.validate_runtime_config(config)
            assert result["ocr"]["engine"] == engine.lower()

    def test_invalid_use_orientation_cls(self):
        """Test invalid use_orientation_cls."""
        config = {"runtime": {"ocr": {"use_orientation_cls": "true"}}}
        with pytest.raises(ValueError, match="use_orientation_cls"):
            s0_initialization.validate_runtime_config(config)

    def test_invalid_rec_batch_num(self):
        """Test invalid rec_batch_num values."""
        for val in [0, -1, "6", True, 6.5]:
            config = {"runtime": {"ocr": {"rec_batch_num": val}}}
            with pytest.raises(ValueError, match="rec_batch_num"):
                s0_initialization.validate_runtime_config(config)

    def test_invalid_intra_op_threads(self):
        """Test invalid intra_op_threads values."""
        for val in [0, -1, "2", True, 2.5]:
            config = {"runtime": {"ocr": {"intra_op_threads": val}}}
            with pytest.raises(ValueError, match="intra_op_threads"):
                s0_initialization.validate_runtime_config(config)

    def test_invalid_inter_op_threads(self):
        """Test invalid inter_op_threads values."""
        for val in [0, -1, "1", True, 1.5]:
            config = {"runtime": {"ocr": {"inter_op_threads": val}}}
            with pytest.raises(ValueError, match="inter_op_threads"):
                s0_initialization.validate_runtime_config(config)

    def test_invalid_warmup_enabled(self):
        """Test invalid warmup_enabled."""
        config = {"runtime": {"ocr": {"warmup_enabled": "true"}}}
        with pytest.raises(ValueError, match="warmup_enabled"):
            s0_initialization.validate_runtime_config(config)

    def test_invalid_model_paths_type(self):
        """Test invalid model_paths type."""
        config = {"runtime": {"ocr": {"model_paths": "not a dict"}}}
        with pytest.raises(ValueError, match="model_paths"):
            s0_initialization.validate_runtime_config(config)


class TestValidateModelFiles:
    """Tests for _validate_model_files function."""

    def test_missing_det_path(self, tmp_path):
        """Test missing detection model path."""
        config_dir = tmp_path
        model_paths = {"rec": "rec.onnx"}
        with pytest.raises(FileNotFoundError, match="detection model path not specified"):
            s0_initialization._validate_model_files(model_paths, "rapidocr", config_dir)

    def test_missing_rec_path(self, tmp_path):
        """Test missing recognition model path."""
        config_dir = tmp_path
        model_paths = {"det": "det.onnx"}
        with pytest.raises(FileNotFoundError, match="recognition model path not specified"):
            s0_initialization._validate_model_files(model_paths, "rapidocr", config_dir)

    def test_missing_det_file(self, tmp_path):
        """Test missing detection model file."""
        config_dir = tmp_path
        model_paths = {"det": "det.onnx", "rec": "rec.onnx"}
        with pytest.raises(FileNotFoundError, match="detection model not found"):
            s0_initialization._validate_model_files(model_paths, "rapidocr", config_dir)

    def test_missing_rec_file(self, tmp_path):
        """Test missing recognition model file."""
        config_dir = tmp_path
        det_file = tmp_path / "det.onnx"
        det_file.write_text("dummy")
        model_paths = {"det": "det.onnx", "rec": "rec.onnx"}
        with pytest.raises(FileNotFoundError, match="recognition model not found"):
            s0_initialization._validate_model_files(model_paths, "rapidocr", config_dir)

    def test_valid_model_files(self, tmp_path):
        """Test valid model files."""
        config_dir = tmp_path
        det_file = tmp_path / "det.onnx"
        rec_file = tmp_path / "rec.onnx"
        det_file.write_text("dummy")
        rec_file.write_text("dummy")
        model_paths = {"det": "det.onnx", "rec": "rec.onnx"}
        result = s0_initialization._validate_model_files(model_paths, "rapidocr", config_dir)
        assert "det" in result
        assert "rec" in result

    def test_optional_cls_file(self, tmp_path):
        """Test optional classification model."""
        config_dir = tmp_path
        det_file = tmp_path / "det.onnx"
        rec_file = tmp_path / "rec.onnx"
        cls_file = tmp_path / "cls.onnx"
        det_file.write_text("dummy")
        rec_file.write_text("dummy")
        cls_file.write_text("dummy")
        model_paths = {"det": "det.onnx", "rec": "rec.onnx", "cls": "cls.onnx"}
        result = s0_initialization._validate_model_files(model_paths, "rapidocr", config_dir)
        assert result["cls"] is not None

    def test_missing_cls_file(self, tmp_path):
        """Test missing optional classification model."""
        config_dir = tmp_path
        det_file = tmp_path / "det.onnx"
        rec_file = tmp_path / "rec.onnx"
        det_file.write_text("dummy")
        rec_file.write_text("dummy")
        model_paths = {"det": "det.onnx", "rec": "rec.onnx", "cls": "cls.onnx"}
        with pytest.raises(FileNotFoundError, match="classification model not found"):
            s0_initialization._validate_model_files(model_paths, "rapidocr", config_dir)

    def test_optional_rec_dict(self, tmp_path):
        """Test optional recognition dictionary."""
        config_dir = tmp_path
        det_file = tmp_path / "det.onnx"
        rec_file = tmp_path / "rec.onnx"
        dict_file = tmp_path / "dict.txt"
        det_file.write_text("dummy")
        rec_file.write_text("dummy")
        dict_file.write_text("dummy")
        model_paths = {"det": "det.onnx", "rec": "rec.onnx", "rec_dict": "dict.txt"}
        result = s0_initialization._validate_model_files(model_paths, "rapidocr", config_dir)
        assert result["rec_dict"] is not None

    def test_directory_as_model_file(self, tmp_path):
        """Test directory supplied as model file."""
        config_dir = tmp_path
        det_dir = tmp_path / "det.onnx"
        det_dir.mkdir()
        rec_file = tmp_path / "rec.onnx"
        rec_file.write_text("dummy")
        model_paths = {"det": "det.onnx", "rec": "rec.onnx"}
        with pytest.raises(FileNotFoundError, match="detection model not found"):
            s0_initialization._validate_model_files(model_paths, "rapidocr", config_dir)

    def test_absolute_paths(self, tmp_path):
        """Test absolute model paths."""
        det_file = tmp_path / "det.onnx"
        rec_file = tmp_path / "rec.onnx"
        det_file.write_text("dummy")
        rec_file.write_text("dummy")
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        model_paths = {"det": str(det_file), "rec": str(rec_file)}
        result = s0_initialization._validate_model_files(model_paths, "rapidocr", config_dir)
        assert result["det"] == str(det_file)

    def test_tesseract_returns_empty(self, tmp_path):
        """Test Tesseract returns empty dict."""
        config_dir = tmp_path
        model_paths = {"det": "det.onnx", "rec": "rec.onnx"}
        result = s0_initialization._validate_model_files(model_paths, "tesseract", config_dir)
        assert result == {}


class TestValidateTesseractResources:
    """Tests for _validate_tesseract_resources function."""

    @patch('shutil.which')
    def test_missing_tesseract_executable(self, mock_which, tmp_path):
        """Test missing tesseract executable."""
        mock_which.return_value = None
        config_dir = tmp_path
        model_paths = {}
        with pytest.raises(FileNotFoundError, match="Tesseract executable not found"):
            s0_initialization._validate_tesseract_resources(config_dir, model_paths, "tesseract")

    @patch('shutil.which')
    def test_tesseract_available(self, mock_which, tmp_path):
        """Test tesseract executable found."""
        mock_which.return_value = "/usr/bin/tesseract"
        config_dir = tmp_path
        model_paths = {}
        # Should not raise
        s0_initialization._validate_tesseract_resources(config_dir, model_paths, "tesseract")

    @patch('shutil.which')
    def test_missing_language_resources(self, mock_which, tmp_path):
        """Test missing language resources."""
        mock_which.return_value = "/usr/bin/tesseract"
        config_dir = tmp_path
        model_paths = {"lang_resources": ["eng", "fra"]}
        with pytest.raises(FileNotFoundError, match="language file not found"):
            s0_initialization._validate_tesseract_resources(config_dir, model_paths, "tesseract")

    @patch('shutil.which')
    def test_language_resources_exist(self, mock_which, tmp_path):
        """Test language resources exist."""
        mock_which.return_value = "/usr/bin/tesseract"
        config_dir = tmp_path
        lang_dir = config_dir / "tesseract_languages"
        lang_dir.mkdir()
        (lang_dir / "eng.traineddata").write_text("dummy")
        model_paths = {"lang_resources": ["eng"]}
        # Should not raise
        s0_initialization._validate_tesseract_resources(config_dir, model_paths, "tesseract")


class TestInitializeSystem:
    """Tests for initialize_system function."""

    @pytest.fixture
    def valid_config(self, tmp_path):
        """Create a valid config for testing."""
        # Create dummy model files
        libs_dir = tmp_path / "libs"
        libs_dir.mkdir()
        (libs_dir / "PP-OCRv6_det_small.onnx").write_text("dummy")
        (libs_dir / "PP-OCRv6_rec_small.onnx").write_text("dummy")

        config = {
            "runtime": {
                "opencv": {
                    "num_threads": 2,
                    "use_opencl": False,
                    "use_optimized": True
                },
                "ocr": {
                    "engine": "rapidocr",
                    "use_orientation_cls": False,
                    "rec_batch_num": 6,
                    "intra_op_threads": 2,
                    "inter_op_threads": 1,
                    "warmup_enabled": False,
                    "model_paths": {
                        "det": "libs/PP-OCRv6_det_small.onnx",
                        "rec": "libs/PP-OCRv6_rec_small.onnx"
                    }
                }
            }
        }
        return config

    @pytest.fixture
    def valid_config_tesseract(self, tmp_path):
        """Create a valid config for tesseract testing."""
        config = {
            "runtime": {
                "opencv": {
                    "num_threads": 2,
                    "use_opencl": False,
                    "use_optimized": True
                },
                "ocr": {
                    "engine": "tesseract",
                    "use_orientation_cls": False,
                    "rec_batch_num": 6,
                    "intra_op_threads": 2,
                    "inter_op_threads": 1,
                    "warmup_enabled": False,
                    "model_paths": {}
                }
            }
        }
        return config

    def test_first_initialization(self, valid_config, tmp_path):
        """Test first initialization succeeds."""
        # We need to patch RapidOCR import and execution
        with patch('rapidocr.RapidOCR') as mock_rapidocr:
            mock_rapidocr.return_value = MagicMock(txts=["test"])

            # Change to temp dir for config
            orig_dir = Path.cwd()
            os.chdir(tmp_path)
            try:
                # Create config.json in temp dir
                config_path = tmp_path / "config.json"
                with open(config_path, "w") as f:
                    json.dump(valid_config, f)

                runtime = s0_initialization.initialize_system(valid_config, config_dir=tmp_path)
                assert runtime["init_report"]["initialized"] is True
                assert runtime["engine_name"] == "rapidocr"
                assert "ocr_engine" in runtime
            finally:
                os.chdir(orig_dir)

    def test_repeated_identical_initialization(self, valid_config, tmp_path):
        """Test repeated identical initialization returns same runtime."""
        with patch('rapidocr.RapidOCR') as mock_rapidocr:
            mock_rapidocr.return_value = MagicMock(txts=["test"])

            orig_dir = Path.cwd()
            os.chdir(tmp_path)
            try:
                config_path = tmp_path / "config.json"
                with open(config_path, "w") as f:
                    json.dump(valid_config, f)

                runtime1 = s0_initialization.initialize_system(valid_config, config_dir=tmp_path)
                runtime2 = s0_initialization.initialize_system(valid_config, config_dir=tmp_path)
                assert runtime1 is runtime2
                # RapidOCR should only be constructed once
                assert mock_rapidocr.call_count == 1
            finally:
                os.chdir(orig_dir)

    def test_conflicting_engine_override(self, valid_config, tmp_path):
        """Test conflicting engine override raises error."""
        with patch('rapidocr.RapidOCR') as mock_rapidocr:
            mock_rapidocr.return_value = MagicMock(txts=["test"])

            orig_dir = Path.cwd()
            os.chdir(tmp_path)
            try:
                config_path = tmp_path / "config.json"
                with open(config_path, "w") as f:
                    json.dump(valid_config, f)

                runtime1 = s0_initialization.initialize_system(valid_config, config_dir=tmp_path)
                with pytest.raises(ValueError, match="Conflicting initialization"):
                    s0_initialization.initialize_system(valid_config, engine_name="tesseract")
            finally:
                os.chdir(orig_dir)

    def test_same_engine_override(self, valid_config, tmp_path):
        """Test same engine override succeeds."""
        with patch('rapidocr.RapidOCR') as mock_rapidocr:
            mock_rapidocr.return_value = MagicMock(txts=["test"])

            orig_dir = Path.cwd()
            os.chdir(tmp_path)
            try:
                config_path = tmp_path / "config.json"
                with open(config_path, "w") as f:
                    json.dump(valid_config, f)

                runtime1 = s0_initialization.initialize_system(valid_config, config_dir=tmp_path)
                runtime2 = s0_initialization.initialize_system(valid_config, engine_name="rapidocr")
                assert runtime1 is runtime2
            finally:
                os.chdir(orig_dir)

    def test_independent_config_snapshots(self, valid_config, tmp_path):
        """Test each initialization stores independent config snapshot."""
        with patch('rapidocr.RapidOCR') as mock_rapidocr:
            mock_rapidocr.return_value = MagicMock(txts=["test"])

            orig_dir = Path.cwd()
            os.chdir(tmp_path)
            try:
                config_path = tmp_path / "config.json"
                with open(config_path, "w") as f:
                    json.dump(valid_config, f)

                runtime1 = s0_initialization.initialize_system(valid_config, config_dir=tmp_path)
                snapshot1 = runtime1["runtime_config"]
                # Modify original config
                valid_config["runtime"]["opencv"]["num_threads"] = 4
                # Re-initialize with same config object (should use stored snapshot)
                # Reset global for test
                s0_initialization._RUNTIME = None
                runtime2 = s0_initialization.initialize_system(valid_config, config_dir=tmp_path)
                snapshot2 = runtime2["runtime_config"]
                # Snapshots should reflect their respective configs
                assert snapshot1["opencv"]["num_threads"] == 2
                assert snapshot2["opencv"]["num_threads"] == 4
            finally:
                os.chdir(orig_dir)

    def test_missing_model_files(self, tmp_path):
        """Test missing model files raise error."""
        config = {
            "runtime": {
                "opencv": {"num_threads": 2, "use_opencl": False, "use_optimized": True},
                "ocr": {
                    "engine": "rapidocr",
                    "use_orientation_cls": False,
                    "rec_batch_num": 6,
                    "intra_op_threads": 2,
                    "inter_op_threads": 1,
                    "warmup_enabled": False,
                    "model_paths": {
                        "det": "missing_det.onnx",
                        "rec": "missing_rec.onnx"
                    }
                }
            }
        }
        orig_dir = Path.cwd()
        os.chdir(tmp_path)
        try:
            with pytest.raises(FileNotFoundError, match="detection model not found"):
                s0_initialization.initialize_system(config, config_dir=tmp_path)
        finally:
            os.chdir(orig_dir)

    def test_directory_as_model_file(self, tmp_path):
        """Test directory supplied as model file raises error."""
        libs_dir = tmp_path / "libs"
        libs_dir.mkdir()
        (libs_dir / "PP-OCRv6_det_small.onnx").mkdir()  # directory instead of file
        (libs_dir / "PP-OCRv6_rec_small.onnx").write_text("dummy")

        config = {
            "runtime": {
                "opencv": {"num_threads": 2, "use_opencl": False, "use_optimized": True},
                "ocr": {
                    "engine": "rapidocr",
                    "use_orientation_cls": False,
                    "rec_batch_num": 6,
                    "intra_op_threads": 2,
                    "inter_op_threads": 1,
                    "warmup_enabled": False,
                    "model_paths": {
                        "det": "libs/PP-OCRv6_det_small.onnx",
                        "rec": "libs/PP-OCRv6_rec_small.onnx"
                    }
                }
            }
        }
        orig_dir = Path.cwd()
        os.chdir(tmp_path)
        try:
            with pytest.raises(FileNotFoundError, match="detection model not found"):
                s0_initialization.initialize_system(config, config_dir=tmp_path)
        finally:
            os.chdir(orig_dir)

    def test_missing_tesseract_executable(self, valid_config_tesseract, tmp_path):
        """Test missing tesseract executable raises error."""
        with patch('shutil.which', return_value=None):
            orig_dir = Path.cwd()
            os.chdir(tmp_path)
            try:
                with pytest.raises(FileNotFoundError, match="Tesseract executable not found"):
                    s0_initialization.initialize_system(valid_config_tesseract)
            finally:
                os.chdir(orig_dir)

    @patch('shutil.which', return_value="/usr/bin/tesseract")
    def test_tesseract_initialization(self, mock_which, valid_config_tesseract, tmp_path):
        """Test tesseract initialization succeeds."""
        orig_dir = Path.cwd()
        os.chdir(tmp_path)
        try:
            runtime = s0_initialization.initialize_system(valid_config_tesseract)
            assert runtime["engine_name"] == "tesseract"
            assert runtime["ocr_engine"] == "tesseract"
        finally:
            os.chdir(orig_dir)

    @patch('shutil.which', return_value="/usr/bin/tesseract")
    def test_missing_tesseract_language(self, mock_which, tmp_path):
        """Test missing tesseract language resource."""
        config = {
            "runtime": {
                "opencv": {"num_threads": 2, "use_opencl": False, "use_optimized": True},
                "ocr": {
                    "engine": "tesseract",
                    "use_orientation_cls": False,
                    "rec_batch_num": 6,
                    "intra_op_threads": 2,
                    "inter_op_threads": 1,
                    "warmup_enabled": False,
                    "model_paths": {"lang_resources": ["eng"]}
                }
            }
        }
        orig_dir = Path.cwd()
        os.chdir(tmp_path)
        try:
            with pytest.raises(FileNotFoundError, match="language file not found"):
                s0_initialization.initialize_system(config, config_dir=tmp_path)
        finally:
            os.chdir(orig_dir)

    @patch('shutil.which', return_value="/usr/bin/tesseract")
    def test_tesseract_language_exists(self, mock_which, tmp_path):
        """Test tesseract language resource found."""
        lang_dir = tmp_path / "tesseract_languages"
        lang_dir.mkdir()
        (lang_dir / "eng.traineddata").write_text("dummy")

        config = {
            "runtime": {
                "opencv": {"num_threads": 2, "use_opencl": False, "use_optimized": True},
                "ocr": {
                    "engine": "tesseract",
                    "use_orientation_cls": False,
                    "rec_batch_num": 6,
                    "intra_op_threads": 2,
                    "inter_op_threads": 1,
                    "warmup_enabled": False,
                    "model_paths": {"lang_resources": ["eng"]}
                }
            }
        }
        orig_dir = Path.cwd()
        os.chdir(tmp_path)
        try:
            runtime = s0_initialization.initialize_system(config, config_dir=tmp_path)
            assert runtime["engine_name"] == "tesseract"
        finally:
            os.chdir(orig_dir)

    def test_rapidocr_constructor_params(self, valid_config, tmp_path):
        """Test RapidOCR constructor receives correct parameters."""
        with patch('rapidocr.RapidOCR') as mock_rapidocr:
            mock_rapidocr.return_value = MagicMock(txts=["test"])

            orig_dir = Path.cwd()
            os.chdir(tmp_path)
            try:
                config_path = tmp_path / "config.json"
                with open(config_path, "w") as f:
                    json.dump(valid_config, f)

                s0_initialization.initialize_system(valid_config, config_dir=tmp_path)

                # Verify constructor was called with correct params
                mock_rapidocr.assert_called_once()
                call_args = mock_rapidocr.call_args
                assert "params" in call_args.kwargs
                params = call_args.kwargs["params"]
                assert params["Global.use_cls"] == False
                assert params["Rec.rec_batch_num"] == 6
                assert params["EngineConfig.onnxruntime.intra_op_num_threads"] == 2
                assert params["EngineConfig.onnxruntime.inter_op_num_threads"] == 1
            finally:
                os.chdir(orig_dir)

    def test_cpu_provider_configuration(self, valid_config, tmp_path):
        """Test ONNX Runtime CPU provider configuration."""
        with patch('rapidocr.RapidOCR') as mock_rapidocr:
            # Create a mock that simulates the session structure
            mock_session = MagicMock()
            mock_session.get_providers.return_value = ['CPUExecutionProvider']

            mock_inner_session = MagicMock()
            mock_inner_session.session = mock_session

            mock_text_det = MagicMock()
            mock_text_det.session = mock_inner_session

            mock_rapidocr.return_value = MagicMock(txts=["test"])
            mock_rapidocr.return_value.text_det = mock_text_det

            orig_dir = Path.cwd()
            os.chdir(tmp_path)
            try:
                config_path = tmp_path / "config.json"
                with open(config_path, "w") as f:
                    json.dump(valid_config, f)

                runtime = s0_initialization.initialize_system(valid_config, config_dir=tmp_path)
                providers = runtime["init_report"]["ocr"]["onnx_providers"]
                assert providers == ['CPUExecutionProvider']
            finally:
                os.chdir(orig_dir)

    def test_warmup_success(self, valid_config, tmp_path):
        """Test warmup reports success."""
        config_with_warmup = valid_config.copy()
        config_with_warmup["runtime"]["ocr"]["warmup_enabled"] = True

        with patch('rapidocr.RapidOCR') as mock_rapidocr:
            mock_rapidocr.return_value = MagicMock()
            mock_rapidocr.return_value.return_value = MagicMock(txts=["Warmup", "Test 123"])

            orig_dir = Path.cwd()
            os.chdir(tmp_path)
            try:
                config_path = tmp_path / "config.json"
                with open(config_path, "w") as f:
                    json.dump(config_with_warmup, f)

                runtime = s0_initialization.initialize_system(config_with_warmup, config_dir=tmp_path)
                assert runtime["init_report"]["ocr"]["warmup_success"] is True
                assert runtime["init_report"]["ocr"]["warmup_duration_seconds"] is not None
            finally:
                os.chdir(orig_dir)

    def test_warmup_failure(self, valid_config, tmp_path):
        """Test warmup reports failure."""
        config_with_warmup = valid_config.copy()
        config_with_warmup["runtime"]["ocr"]["warmup_enabled"] = True

        with patch('rapidocr.RapidOCR') as mock_rapidocr:
            mock_rapidocr.return_value = MagicMock()
            mock_rapidocr.return_value.return_value = MagicMock(txts=[])

            orig_dir = Path.cwd()
            os.chdir(tmp_path)
            try:
                config_path = tmp_path / "config.json"
                with open(config_path, "w") as f:
                    json.dump(config_with_warmup, f)

                runtime = s0_initialization.initialize_system(config_with_warmup, config_dir=tmp_path)
                assert runtime["init_report"]["ocr"]["warmup_success"] is False
            finally:
                os.chdir(orig_dir)

    def test_warmup_exception(self, valid_config, tmp_path):
        """Test warmup handles exceptions."""
        config_with_warmup = valid_config.copy()
        config_with_warmup["runtime"]["ocr"]["warmup_enabled"] = True

        with patch('rapidocr.RapidOCR') as mock_rapidocr:
            class _WarmupMock:
                def __init__(self, side_effect=None):
                    self.side_effect = side_effect
            mock_rapidocr.return_value = _WarmupMock(RuntimeError("OCR failed"))

            orig_dir = Path.cwd()
            os.chdir(tmp_path)
            try:
                config_path = tmp_path / "config.json"
                with open(config_path, "w") as f:
                    json.dump(config_with_warmup, f)

                runtime = s0_initialization.initialize_system(config_with_warmup, config_dir=tmp_path)
                assert runtime["init_report"]["ocr"]["warmup_success"] is False
            finally:
                os.chdir(orig_dir)

    def test_exactly_one_rapidocr_construction(self, valid_config, tmp_path):
        """Test RapidOCR is constructed exactly once per process."""
        with patch('rapidocr.RapidOCR') as mock_rapidocr:
            mock_rapidocr.return_value = MagicMock(txts=["test"])

            orig_dir = Path.cwd()
            os.chdir(tmp_path)
            try:
                config_path = tmp_path / "config.json"
                with open(config_path, "w") as f:
                    json.dump(valid_config, f)

                # First initialization
                s0_initialization.initialize_system(valid_config, config_dir=tmp_path)
                # Second initialization with same config
                s0_initialization.initialize_system(valid_config, config_dir=tmp_path)
                # Third with explicit same engine
                s0_initialization.initialize_system(valid_config, engine_name="rapidocr")

                assert mock_rapidocr.call_count == 1
            finally:
                os.chdir(orig_dir)

    def test_runtime_reuse_across_inference(self, valid_config, tmp_path):
        """Test runtime is reused across multiple inference calls."""
        with patch('rapidocr.RapidOCR') as mock_rapidocr:
            mock_rapidocr.return_value = MagicMock(txts=["test"])

            orig_dir = Path.cwd()
            os.chdir(tmp_path)
            try:
                config_path = tmp_path / "config.json"
                with open(config_path, "w") as f:
                    json.dump(valid_config, f)

                # Initialize
                runtime = s0_initialization.initialize_system(valid_config, config_dir=tmp_path)
                engine1 = s0_initialization.get_ocr_engine()

                # Multiple calls to get_ocr_engine
                engine2 = s0_initialization.get_ocr_engine()
                engine3 = s0_initialization.get_ocr_engine()

                assert engine1 is engine2 is engine3
                # Engine should only be created once
                assert mock_rapidocr.call_count == 1
            finally:
                os.chdir(orig_dir)

    def test_init_report_contains_library_versions(self, valid_config, tmp_path):
        """Test init report contains library versions."""
        with patch('rapidocr.RapidOCR') as mock_rapidocr:
            mock_rapidocr.return_value = MagicMock(txts=["test"])

            orig_dir = Path.cwd()
            os.chdir(tmp_path)
            try:
                config_path = tmp_path / "config.json"
                with open(config_path, "w") as f:
                    json.dump(valid_config, f)

                runtime = s0_initialization.initialize_system(valid_config, config_dir=tmp_path)
                report = runtime["init_report"]
                assert "library_versions" in report
                assert "rapidocr" in report["library_versions"] or "onnxruntime" in report["library_versions"]
            finally:
                os.chdir(orig_dir)

    def test_opencv_config_applied(self, valid_config, tmp_path):
        """Test OpenCV configuration is applied."""
        with patch('rapidocr.RapidOCR') as mock_rapidocr:
            mock_rapidocr.return_value = MagicMock(txts=["test"])

            with patch('cv2.setNumThreads') as mock_set_threads:
                with patch('cv2.ocl.setUseOpenCL') as mock_set_opencl:
                    with patch('cv2.setUseOptimized') as mock_set_optimized:
                        orig_dir = Path.cwd()
                        os.chdir(tmp_path)
                        try:
                            config_path = tmp_path / "config.json"
                            with open(config_path, "w") as f:
                                json.dump(valid_config, f)

                            s0_initialization.initialize_system(valid_config, config_dir=tmp_path)

                            mock_set_threads.assert_called_with(2)
                            mock_set_opencl.assert_called_with(False)
                            mock_set_optimized.assert_called_with(True)
                        finally:
                            os.chdir(orig_dir)

    def test_offline_env_var_set(self, valid_config, tmp_path):
        """Test RAPIDOCR_OFFLINE env var is set."""
        with patch('rapidocr.RapidOCR') as mock_rapidocr:
            mock_rapidocr.return_value = MagicMock(txts=["test"])

            orig_dir = Path.cwd()
            os.chdir(tmp_path)
            try:
                config_path = tmp_path / "config.json"
                with open(config_path, "w") as f:
                    json.dump(valid_config, f)

                # Clear env var first
                if "RAPIDOCR_OFFLINE" in os.environ:
                    del os.environ["RAPIDOCR_OFFLINE"]

                s0_initialization.initialize_system(valid_config, config_dir=tmp_path)
                assert os.environ.get("RAPIDOCR_OFFLINE") == "1"
            finally:
                os.chdir(orig_dir)

    def test_invalid_engine_override_type(self, valid_config, tmp_path):
        """Test invalid engine_name override type."""
        orig_dir = Path.cwd()
        os.chdir(tmp_path)
        try:
            config_path = tmp_path / "config.json"
            with open(config_path, "w") as f:
                json.dump(valid_config, f)

            with pytest.raises(ValueError, match="engine_name override must be a string"):
                s0_initialization.initialize_system(valid_config, engine_name=123)
        finally:
            os.chdir(orig_dir)

    def test_invalid_engine_override_value(self, valid_config, tmp_path):
        """Test conflicting engine override raises error."""
        with patch('rapidocr.RapidOCR') as mock_rapidocr:
            mock_rapidocr.return_value = MagicMock(txts=["test"])

            # First initialize with rapidocr
            s0_initialization.initialize_system(valid_config, config_dir=tmp_path)

            # Now try to re-initialize with different (but valid) engine
            with pytest.raises(ValueError, match="Conflicting initialization"):
                s0_initialization.initialize_system(valid_config, engine_name="tesseract", config_dir=tmp_path)


class TestGetRuntime:
    """Tests for get_runtime function."""

    def test_get_runtime_before_init(self):
        """Test get_runtime raises before initialization."""
        s0_initialization._RUNTIME = None
        with pytest.raises(RuntimeError, match="not initialized"):
            s0_initialization.get_runtime()

    def test_get_ocr_engine_before_init(self):
        """Test get_ocr_engine raises before initialization."""
        s0_initialization._RUNTIME = None
        with pytest.raises(RuntimeError, match="not initialized"):
            s0_initialization.get_ocr_engine()

    def test_get_engine_name_before_init(self):
        """Test get_engine_name raises before initialization."""
        s0_initialization._RUNTIME = None
        with pytest.raises(RuntimeError, match="not initialized"):
            s0_initialization.get_engine_name()

    def test_get_runtime_config_before_init(self):
        """Test get_runtime_config raises before initialization."""
        s0_initialization._RUNTIME = None
        with pytest.raises(RuntimeError, match="not initialized"):
            s0_initialization.get_runtime_config()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])