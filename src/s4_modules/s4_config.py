"""S4 configuration: regex patterns and constants."""
import re

DATE_LABEL_RE = re.compile(
    r"\b(date|datum|dob|birth|valid|from|to|von|bis|start|end|expire|expiry)\b",
    re.IGNORECASE,
)
DATE_VALUE_RE = re.compile(
    r"(\d{1,4}[./-]\d{1,2}[./-]\d{1,4}|[ymd]{2,4}[./-][md]{2}[./-][yd]{2,4}|__[./-]__)",
    re.IGNORECASE,
)
BUTTON_HINT_RE = re.compile(
    r"\b(save|reset|cancel|close|ok|apply|submit|generate|export|import|print|add|remove|delete|new|edit|search|filter|next|back|prev)\b",
    re.IGNORECASE,
)

# Short symbol buttons (+ - × x)
SHORT_SYMBOL_MAX_LEN = 2

# Geometry detection parameters (moved from s4_classify.py for central config)
DEFAULT_MIN_WIDTH = 15
DEFAULT_MIN_AREA = 400
DEFAULT_MAX_ANGLE_DEG = 3.0
DEFAULT_MIN_RECTANGULARITY = 0.78
DEFAULT_MAX_STROKE_CV = 0.80

# Geometry calibration parameters
DEFAULT_GEOMETRY_CALIBRATION = 1.0
DEFAULT_FALLBACK_TEXT_HEIGHT = 14.0
DEFAULT_MIN_VISUAL_TEXT_HEIGHT = 8.0
DEFAULT_MAX_VISUAL_TEXT_HEIGHT = 48.0

# Small-control detection parameters
DEFAULT_SMALL_CONTROL_MIN_DIM = 12
DEFAULT_SMALL_CONTROL_MAX_DIM_FACTOR = 1.9
DEFAULT_SMALL_CONTROL_MIN_AREA_FACTOR = 0.3
DEFAULT_SMALL_CONTROL_OCR_OVERLAP_MIN = 0.15
DEFAULT_SMALL_CONTROL_STRUCTURAL_EVIDENCE_MIN = 0.5

# Circular/elliptical detection parameters
DEFAULT_CIRCULARITY_MIN = 0.70
DEFAULT_ELLIPSE_ECCENTRICITY_MAX = 0.85
DEFAULT_MIN_CIRCULAR_DIM = 10
DEFAULT_MAX_CIRCULAR_DIM_FACTOR = 4.0

# Incomplete/weak boundary parameters
DEFAULT_WEAK_BORDER_MIN_EDGE_RATIO = 0.40
DEFAULT_INCOMPLETE_RECT_MIN_SIDES = 3
DEFAULT_NAV_TAB_BORDER_CONTINUITY_MIN = 0.60
DEFAULT_GROUP_BOX_OUTLINE_MIN = 0.50

# Duplicate suppression
DEFAULT_DUP_TOL_XY_FACTOR = 0.22
DEFAULT_DUP_TOL_WH_FACTOR = 0.30
DEFAULT_MAX_ANCESTOR_CHECKS = 2

# OCR association parameters
DEFAULT_PAD_Y = 6
DEFAULT_MIN_OVERLAP = 0.10
DEFAULT_MAX_X_GAP_FACTOR = 1.5
DEFAULT_Y_TOL_FACTOR = 8.0

# Label association parameters
DEFAULT_MAX_GAP_PX_FACTOR = 220.0
DEFAULT_V_TOL_FACTOR = 16.0
DEFAULT_CHECKBOX_MAX_RIGHT_GAP_FACTOR = 1.5
DEFAULT_CHECKBOX_V_TOL_FACTOR = 0.85

# Tab detection parameters
DEFAULT_TAB_MIN_H_FACTOR = 16.0
DEFAULT_TAB_MAX_H_FACTOR = 52.0
DEFAULT_TAB_MIN_W_FACTOR = 35.0
DEFAULT_TAB_MAX_W_FACTOR = 280.0
DEFAULT_TAB_Y_TOL_FACTOR = 4.0
DEFAULT_TAB_MAX_GAP_FACTOR = 12.0

# Visualization palette
PALETTE = {
    "text_input": (255, 140, 0),
    "dropdown": (255, 0, 255),
    "date_input": (0, 200, 255),
    "button": (0, 200, 0),
    "checkbox": (255, 255, 0),
    "radio": (0, 165, 255),
    "tab": (255, 0, 128),
    "group_box": (128, 128, 255),
    "panel": (140, 140, 140),
    "label": (0, 255, 128),
    "unknown_control": (200, 200, 200),
}