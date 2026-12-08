"""L2 Header Detection and Type Inference for table grids."""

import re
from datetime import datetime


# Numeric pattern: optional currency/percent, digits with optional commas/dots
NUMERIC_PATTERN = re.compile(r'^[\s]*[$\€\£]?\s*-?[\d,.]+\s*[%]?[\s]*$')

# Date patterns (from s4_semantics)
DATE_PATTERN = re.compile(
    r'^\s*(?:\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}|\d{4}[/\-\.]\d{1,2}[/\-\.]\d{1,2})\s*$'
)


def _is_numeric(text):
    """Check if text is numeric (allowing currency/percent symbols)."""
    return bool(NUMERIC_PATTERN.match(str(text).strip()))


def _is_date(text):
    """Check if text matches a date pattern."""
    return bool(DATE_PATTERN.match(str(text).strip()))


def _classify_cell_type(text):
    """Classify a single cell's text type."""
    s = str(text).strip()
    if not s:
        return "empty"
    if _is_numeric(s):
        return "numeric"
    if _is_date(s):
        return "date"
    return "text"


def _try_parse_numeric(text):
    """Try to parse numeric value from text, return (value, success)."""
    s = str(text).strip()
    # Strip currency/percent symbols
    s = s.replace('$', '').replace('€', '').replace('£', '').replace('%', '')
    s = s.replace(',', '')  # Remove thousands separators
    try:
        if '.' in s:
            return float(s), True
        return int(s), True
    except ValueError:
        return None, False


def _try_parse_date(text):
    """Try to parse date from text, return (value, success)."""
    s = str(text).strip()
    for fmt in ('%d/%m/%Y', '%d-%m-%Y', '%d.%m.%Y', '%Y/%m/%d', '%Y-%m-%d', '%Y.%m.%d',
                '%m/%d/%Y', '%m-%d-%Y', '%m.%d.%Y'):
        try:
            return datetime.strptime(s, fmt).date().isoformat(), True
        except ValueError:
            continue
    return None, False


def detect_header_row(cells, row_ys, col_xs, rows, cols, cfg):
    """
    Detect if row 0 is a header row.
    Returns (has_header_row, column_types)
    """
    if rows < 2:
        return False, ["text"] * cols

    # Get row 0 cell texts
    row0_texts = []
    row1_texts = []
    for j in range(cols):
        cell0 = cells.get((0, j))
        cell1 = cells.get((1, j))
        row0_texts.append(cell0["text"] if cell0 else "")
        row1_texts.append(cell1["text"] if cell1 else "")

    # Check: all row-0 cells are non-numeric text
    row0_all_text = all(t and not _is_numeric(t) and not _is_date(t) for t in row0_texts if t)

    # Check: row-1 cells are heterogeneous OR numeric (data-like)
    row1_numeric_count = sum(1 for t in row1_texts if t and _is_numeric(t))
    row1_date_count = sum(1 for t in row1_texts if t and _is_date(t))
    row1_data_like = (row1_numeric_count + row1_date_count) >= len([t for t in row1_texts if t]) * 0.6

    has_header = row0_all_text and row1_data_like

    # Infer column types from data rows (skip header if detected)
    start_row = 1 if has_header else 0
    column_types = []
    for j in range(cols):
        types = []
        for i in range(start_row, rows):
            cell = cells.get((i, j))
            if cell and cell["text"]:
                types.append(_classify_cell_type(cell["text"]))

        if not types:
            column_types.append("empty")
            continue

        # Majority type
        type_counts = {t: types.count(t) for t in set(types)}
        majority_type = max(type_counts, key=type_counts.get)
        majority_frac = type_counts[majority_type] / len(types)

        if majority_frac >= cfg.get("l2_type_majority_threshold", 0.6):
            column_types.append(majority_type)
        else:
            column_types.append("mixed")

    return has_header, column_types


def detect_header_col(cells, row_ys, col_xs, rows, cols):
    """
    Detect if column 0 is a header column (row headers).
    """
    if cols < 2:
        return False

    col0_texts = []
    col1_texts = []
    for i in range(rows):
        cell0 = cells.get((i, 0))
        cell1 = cells.get((i, 1))
        col0_texts.append(cell0["text"] if cell0 else "")
        col1_texts.append(cell1["text"] if cell1 else "")

    col0_all_text = all(t and not _is_numeric(t) and not _is_date(t) for t in col0_texts if t)

    # Col-1 should have consistent format
    col1_types = [_classify_cell_type(t) for t in col1_texts if t]
    if not col1_types:
        return False

    type_counts = {t: col1_types.count(t) for t in set(col1_types)}
    majority_frac = max(type_counts.values()) / len(col1_types)

    return col0_all_text and majority_frac >= 0.6


def apply_types_to_structured_rows(structured_rows, column_types, has_header_row):
    """
    Cast structured row values to their inferred types.
    """
    if not structured_rows:
        return structured_rows

    headers = list(structured_rows[0].keys()) if structured_rows else []
    if not headers:
        return structured_rows

    start_col = 0
    if has_header_row and headers:
        # First row was header, so data starts at index 1
        pass

    for row in structured_rows:
        for j, header in enumerate(headers):
            if j >= len(column_types):
                continue
            col_type = column_types[j]
            val = row[header]
            if col_type == "numeric":
                parsed, ok = _try_parse_numeric(val)
                if ok:
                    row[header] = parsed
                else:
                    # Keep original if parse fails
                    pass
            elif col_type == "date":
                parsed, ok = _try_parse_date(val)
                if ok:
                    row[header] = parsed
                else:
                    pass
            # text and empty remain as-is
    return structured_rows


def compute_l2_confidence(cells, rows, cols, phrases_assigned, phrases_unassigned,
                          phrases_spanning, column_types):
    """
    Compute overall L2 confidence level.
    """
    total_cells = rows * cols
    filled_cells = sum(1 for c in cells.values() if c["text"])
    cell_fill_ratio = filled_cells / max(total_cells, 1)

    assignment_ratio = phrases_assigned / max(phrases_assigned + len(phrases_unassigned), 1)

    # Check column type consistency
    type_consistency = sum(1 for t in column_types if t != "mixed") / max(len(column_types), 1)

    score = (cell_fill_ratio * 0.4 + assignment_ratio * 0.4 + type_consistency * 0.2)

    if score >= 0.75 and phrases_spanning == 0:
        return "high"
    elif score >= 0.5:
        return "medium"
    else:
        return "low"