"""S4 L0 Table Detection: heuristic candidate identification.

L0 identifies candidates as possible tables based purely on content structure:
- Titled container (label at top-left)
- Contains >= 3 phrases
- y-centres spread over >= 60% of container height
- >= 2 phrases in the same y-band with x-gap >= 2*H (column structure)
- Side coverage 0 (borderless) or >= 3 (well-bordered)

L0 does NOT detect grid lines. Row/column positions are left EMPTY for L1.

Returns candidates that require L1 grid confirmation before being emitted
as `table` elements. If L1 grid detection fails, the candidate is
reclassified as `panel` or `group_box` by the classification stage.
"""


def detect_tables_L0(candidates, phrases, H, cfg, titles=None):
    """Detect table candidates via phrase distribution heuristics."""
    tables = []
    titles = titles or {}

    for c in candidates:
        bbox = c["bbox"]
        x, y, w, h = bbox

        # L0 requires a title (label at top-left of the container)
        if c["candidate_id"] not in titles:
            continue

        # Must be a tall container
        is_tall_box = h > 2.65 * H and w > 3 * H
        is_container = c.get("type") == "container" or (
            h > 2.65 * H
            and len(c.get("children", [])) >= 2
            and any(d["bbox"][3] >= 0.6 * H for d in c.get("children", []))
        )
        if not (is_tall_box or is_container):
            continue

        # Find phrases inside
        inside_phrases = []
        for p in phrases:
            px, py, pw, ph = p["bbox"]
            cx, cy = px + pw / 2, py + ph / 2
            if x <= cx <= x + w and y <= cy <= y + h:
                inside_phrases.append(p)
        if len(inside_phrases) < 3:
            continue

        # y-centres spread >= 60% of height
        y_centers = [p["bbox"][1] + p["bbox"][3] / 2 for p in inside_phrases]
        if max(y_centers) - min(y_centers) < 0.6 * h:
            continue

        # Column structure: >= 2 phrases in same y-band with x-gap >= 2*H
        band_h = H * cfg.get("row_offset_h", 0.42)
        y_bands = {}
        for p in inside_phrases:
            cy = p["bbox"][1] + p["bbox"][3] / 2
            y_bands.setdefault(int(cy / band_h), []).append(p)

        has_columns = False
        for band in y_bands.values():
            if len(band) < 2:
                continue
            band.sort(key=lambda p: p["bbox"][0])
            for i in range(len(band) - 1):
                gap = band[i + 1]["bbox"][0] - (
                    band[i]["bbox"][0] + band[i]["bbox"][2]
                )
                if gap >= 2 * H:
                    has_columns = True
                    break
            if has_columns:
                break
        if not has_columns:
            continue

        # Side coverage: 0 (borderless) or >= 3 (bordered)
        side_cov = c.get("side_coverage", {})
        strong = sum(
            1 for v in side_cov.values() if v >= cfg.get("side_coverage", 0.55)
        )
        if strong != 0 and strong < 3:
            continue

        tables.append(
            {
                "bbox": bbox,
                "candidate_ids": [c["candidate_id"]],
                "phrases": inside_phrases,
                "was_l0_only": True,   # L1 flips to False on grid success
                "row_ys_est": [],      # populated by L1 only
                "col_xs_est": [],      # populated by L1 only
                "grid": None,          # populated by L1 only
            }
        )

    return tables