"""Deterministic geometry + OCR classification. Evidence is not a calibrated probability."""


from datetime import date
import cv2 # pyright: ignore[reportMissingImports]
import numpy as np # pyright: ignore[reportMissingImports]
from .s4_config import resolve_config
from .s4_geometry import calibrate, detect_geometry_candidates
from .s4_ocr_association import normalize, assign_ocr, group, associate, confidence, cy
from .s4_tables import detect_tables, suppress_internal_candidates
# L2 table semantics (opt-in, disabled by default)
# from .s4_tables_L2 import enrich_tables_with_l2
from .s4_semantics import SYMBOLS, DATE_PATTERN, DATE_HINT, ACTION_HINT
from .s4_geo_util import gray_image, union_bbox, intersection, _is_inside

def _valid_date(text):
    m = DATE_PATTERN.fullmatch(text.strip())
    if not m:
        return False
    a, b, c = m.groups()
    if len(a) == 4:
        options = [(int(a), int(b), int(c))]
    elif len(c) in (2, 4):
        options = [
            (int(c) + (2000 if len(c) == 2 else 0), int(b), int(a)),
            (int(c) + (2000 if len(c) == 2 else 0), int(a), int(b)),
        ]
    else:
        return False
    for y, m, d in options:
        try:
            date(y, m, d)
            return True
        except ValueError:
            pass
    return False


def _fill(gray, b, H):
    x, y, w, h = b
    ih, iw = gray.shape
    pad = max(1, round(0.12 * H))
    ring = max(2, round(0.35 * H))
    inner = gray[y + pad : y + h - pad, x + pad : x + w - pad]
    outer = gray[
        max(0, y - ring) : min(ih, y + h + ring),
        max(0, x - ring) : min(iw, x + w + ring),
    ]
    if not inner.size:
        return 0.0, 0.0
    ox = max(0, x - ring)
    oy = max(0, y - ring)
    mask = np.ones(outer.shape, bool)
    mask[y - oy : y - oy + h, x - ox : x - ox + w] = False
    a = float(np.median(inner))
    z = float(np.median(outer[mask])) if mask.any() else a
    return a, abs(a - z)


def _chevron(gray, b, H, ocr, cfg):
    """Detect compact downward triangles/V shapes, not arbitrary right-side ink."""
    x, y, w, h = b
    if w < 1.6 * H or h < 0.65 * H:
        return False
    inset = max(1, round(0.14 * H))
    zw = min(w // 2, round(cfg["chevron_zone_h"] * H))
    x0 = x + w - zw
    y0 = y + inset
    roi = gray[y0 : y + h - inset, x0 : x + w - inset]
    if min(roi.shape, default=0) < 3:
        return False
    bg = int(np.median(roi))
    diff = cv2.absdiff(roi, np.full_like(roi, bg))
    peak = float(np.max(diff))
    if peak < cfg["chevron_min_contrast"]:
        return False
    for frac in (0.35, 0.60):
        mask = (diff >= max(cfg["chevron_min_contrast"], frac * peak)).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, n):
            X, Y, W, L, A = map(int, stats[i])
            center = Y + L / 2
            box = [X + x0, Y + y0, W, L]
            if not (
                0.22 * H <= W <= 0.95 * H
                and 0.14 * H <= L <= 0.75 * H
                and 0.75 <= W / L <= 3.4
                and abs(center - roi.shape[0] / 2) <= 0.35 * H
                and 0.18 <= A / (W * L) <= 0.83
            ):
                continue
            if X == 0 or X + W == roi.shape[1] or Y == 0 or Y + L == roi.shape[0]:
                continue
            if any(
                intersection(box, t["bbox"]) > 0.45 * W * L
                and t["text"] not in ("▼", "▾", "⌄", "˅")
                for t in ocr
            ):
                continue
            blob = labels[Y : Y + L, X : X + W] == i
            rows = np.sum(blob, axis=1)
            coords = [np.flatnonzero(r) for r in blob]
            spans = [int(a[-1] - a[0] + 1) if len(a) else 0 for a in coords]
            cut = max(1, L // 3)
            top = float(np.mean(spans[:cut]))
            bottom = float(np.mean(spans[-cut:]))
            if (
                top >= bottom * 1.35
                and top >= W * 0.60
                and spans[-1] <= max(2, 0.55 * W)
            ):
                return True
    return False


def _containers(candidates, H, img_h=None):
    containers = []
    leaves = []
    for c in candidates:
        b = c["bbox"]
        x, y, w, h = b
        # Header chrome (top 3% of image) is never a group_box / panel
        if img_h is not None and y < img_h * 0.03:
            leaves.append(c)
            continue
        children = [
            d
            for d in candidates
            if d is not c and d["area"] < c["area"] * 0.65 and _is_inside(d["bbox"], b)
        ]
        is_container = (
            h > 2.65 * H
            and len(children) >= 2
            and any(d["bbox"][3] >= 0.6 * H for d in children)
        )
        if is_container:
            containers.append(c)
        else:
            leaves.append(c)
    return containers, leaves


def _tabs(leaves, containers, owned, gray, H, cfg):
    """Require neighboring captions and connection to a common panel boundary."""
    eligible = [
        c
        for c in leaves
        if owned[c["candidate_id"]]
        and 0.9 * H <= c["bbox"][3] <= cfg["row_max_h"] * H
        and c["bbox"][2] > 1.4 * H
    ]
    result = set()
    for panel in containers:
        X, Y, W, L = panel["bbox"]
        row = []
        for c in eligible:
            x, y, w, h = c["bbox"]
            if (
                abs(y + h - Y) <= 0.35 * H
                and x >= X - 0.4 * H
                and x + w <= X + W + 0.4 * H
            ):
                row.append(c)
        row.sort(key=lambda c: (c["bbox"][0], c["bbox"][1]))
        runs = []
        run = []
        for c in row:
            if run:
                a = run[-1]["bbox"]
                b = c["bbox"]
                gap = b[0] - a[0] - a[2]
                if not (
                    -0.15 * H <= gap <= cfg["tab_gap_h"] * H
                    and abs(a[1] - b[1]) <= 0.3 * H
                ):
                    runs.append(run)
                    run = []
            run.append(c)
        if run:
            runs.append(run)
        for run in runs:
            if len(run) < 2:
                continue
            # At least one tab blends into the panel more closely than a sibling.
            colors = [_fill(gray, c["bbox"], H)[0] for c in run]
            px = min(gray.shape[1] - 1, max(0, X + int(0.5 * H)))
            py = min(gray.shape[0] - 1, max(0, Y + int(0.5 * H)))
            panel_fill = float(
                np.median(
                    gray[
                        py : min(gray.shape[0], py + max(1, int(H))),
                        px : min(gray.shape[1], px + max(1, int(H))),
                    ]
                )
            )
            diffs = [abs(v - panel_fill) for v in colors]
            if max(diffs) - min(diffs) >= 6 and min(diffs) <= 12:
                result.update(c["candidate_id"] for c in run)
    return result


def run_geometry_and_classify(
    bgr_or_gray_img,
    border_img,
    initial_labels=None,
    raw_ocr_items=None,
    phrase_items=None,
    detected_theme="light",
    text_height=14.0,
    geometry_config=None,
    visual_text_height=None,
    calibration_reliable=None,
    geometry_calibration=None,
    screenshot_img=None,
):
    gray = gray_image(bgr_or_gray_img)
    ih, iw = gray.shape
    if not isinstance(border_img, np.ndarray) or border_img.shape != gray.shape:
        raise ValueError("Edge map dimensions must match screenshot")
    if detected_theme not in ("light", "dark"):
        raise ValueError("Invalid detected_theme")
    cfg, ignored = resolve_config(geometry_config)
    if geometry_calibration is not None:
        cfg, _ = resolve_config({**cfg, "geometry_calibration": geometry_calibration})
    items = []
    rejected = 0
    ocr_source = "none"
    for source_name, source_items in (
        ("raw_ocr_items", raw_ocr_items),
        ("phrase_items", phrase_items),
        ("initial_labels", initial_labels),
    ):
        if source_items is None:
            continue
        normalized, source_rejected = normalize(source_items, iw, ih)
        rejected += source_rejected
        if normalized:
            items = normalized
            ocr_source = source_name
            break
    H, cal = calibrate(
        gray, items, text_height, visual_text_height, calibration_reliable, cfg
    )
    diag = {
        "calibration": cal,
        "ignored_legacy_config_keys": ignored,
        "invalid_or_duplicate_ocr": rejected,
        "ocr_source": ocr_source,
    }
    # Pass screenshot image (gray) for local edge detection to get local_lines
    candidates = detect_geometry_candidates(
        border_img,
        screenshot_img=gray,
        text_height=H,
        geometry_config={**cfg, "geometry_calibration": 1.0},
        ocr_items=items,
        diagnostics=diag,
    )

    # Extract horizontal and vertical line masks from local_lines (from local gradient + morphology)
    # which gives cleaner structural lines than border_img
    local_lines = diag.pop("local_lines", None)
    if local_lines is not None and np.count_nonzero(local_lines) > 0:
        L = max(3, round(H * cfg.get("line_length_h", 0.45)))
        h_lines = cv2.morphologyEx(local_lines, cv2.MORPH_OPEN, np.ones((1, L), np.uint8))
        v_lines = cv2.morphologyEx(local_lines, cv2.MORPH_OPEN, np.ones((L, 1), np.uint8))
        h_mask = h_lines
        v_mask = v_lines
    else:
        # Fallback to border_img
        L = max(3, round(H * cfg.get("line_length_h", 0.45)))
        h_lines = cv2.morphologyEx(border_img, cv2.MORPH_OPEN, np.ones((1, L), np.uint8))
        v_lines = cv2.morphologyEx(border_img, cv2.MORPH_OPEN, np.ones((L, 1), np.uint8))
        h_mask = h_lines
        v_mask = v_lines
    # Suppress internal glyph/symbol fragments (arrow, checkmark, radio dot).
    # Preserve real small controls inside panels; only use one-row outer boxes.
    candidates = [
        c
        for c in candidates
        if not (
            max(c["bbox"][2:]) <= 1.3 * H
            and any(
                d is not c
                and d["area"] >= 2.1 * c["area"]
                and d["bbox"][3] <= 3 * H
                and intersection(
                    c["bbox"],
                    [
                        d["bbox"][0] - H * 0.25,
                        d["bbox"][1] - H * 0.25,
                        d["bbox"][2] + H * 0.5,
                        d["bbox"][3] + H * 0.5,
                    ],
                )
                >= 0.55 * c["area"]
                for d in candidates
            )
        )
    ]
    # Morphology can attach an above-field caption to an otherwise closed box.
    # Reject weak one-row wrappers that share the bottom and side edges with
    # a substantially better closed proposal, rather than assigning its text twice.
    wrappers = set()
    for c in candidates:
        x, y, w, h = c["bbox"]
        if h > 5 * H or c["side_coverage"]["top"] >= cfg["side_coverage"]:
            continue
        for d in candidates:
            X, Y, W, L = d["bbox"]
            if d is c or d["strong_sides"] < 4 or d["quality"] < c["quality"] + 0.18:
                continue
            if (
                _is_inside(d["bbox"], c["bbox"], pad=0.2 * H)
                and abs(x - X) <= 0.35 * H
                and abs(x + w - X - W) <= 0.35 * H
                and abs(y + h - Y - L) <= 0.35 * H
                and Y - y > 0.4 * H
            ):
                wrappers.add(c["candidate_id"])
                break
    candidates = [c for c in candidates if c["candidate_id"] not in wrappers]
    diag["weak_wrappers_removed"] = len(wrappers)
    containers, leaves = _containers(candidates, H, ih)
    redundant = set()
    for c in containers:
        for d in containers:
            if c is d or c["area"] <= d["area"]:
                continue
            overlap = intersection(c["bbox"], d["bbox"])
            if overlap / c["area"] < 0.88:
                continue
            cc = {q["candidate_id"] for q in leaves if _is_inside(q["bbox"], c["bbox"])}
            dc = {q["candidate_id"] for q in leaves if _is_inside(q["bbox"], d["bbox"])}
            if cc and cc == dc:
                redundant.add(c["candidate_id"])
    containers = [c for c in containers if c["candidate_id"] not in redundant]
    candidates = [c for c in candidates if c["candidate_id"] not in redundant]
    diag["redundant_containers_removed"] = len(redundant)
    for c in leaves:
        x, y, w, h = c["bbox"]
        c["is_toggle_size"] = (
            0.72 <= w / h <= 1.38 and max(w, h) <= cfg["max_small_h"] * H
        )

    owned, rem, ambiguous = assign_ocr(items, leaves, H, cfg)
    # Keep ambiguous OCR visible, but do not feed it into label matching or field values.
    amb_ids = {a["observation_id"] for a in ambiguous}
    amb_cands = {k for a in ambiguous for k in a["candidate_ids"]}
    clean = [t for t in rem if t["observation_id"] not in amb_ids]
    unresolved = [t for t in rem if t["observation_id"] in amb_ids]
    phrases = group(clean, H, cfg, [c["bbox"] for c in leaves])

    # Also group ALL items for table detection (tables need phrases inside container, not just unassigned)
    all_phrases = group(items, H, cfg, [c["bbox"] for c in leaves])

    # Reserve titles before table detection (L0 filter needs titles)
    used = set()
    titles = {}
    for c in sorted(containers, key=lambda c: c["area"]):
        x, y, w, h = c["bbox"]
        opts = []
        for i, p in enumerate(phrases):
            if i in used:
                continue
            X, Y, W, L = p["bbox"]
            delta = abs(cy(p["bbox"]) - y)
            if (
                x - 0.35 * H <= X <= x + min(w * 0.5, 4 * H)
                and X + W <= x + w
                and delta <= cfg["title_gap_h"] * H
            ):
                opts.append((delta / H + max(0, X - x) / max(w, 1), i))
        if opts:
            _, i = min(opts)
            titles[c["candidate_id"]] = phrases[i]
            used.add(i)

    # Detect tables using all phrases (after phrases and titles are computed)
    # Pass h_mask, v_mask for L1 grid detection, and titles for L0 filter
    tables = detect_tables(candidates, all_phrases, H, cfg,
                          h_mask=h_mask, v_mask=v_mask, ocr_items=items, titles=titles)

    # L2: Table semantics enrichment (opt-in, disabled by default)
    if cfg.get("l2_enabled", False):
        from .s4_tables_L2 import enrich_tables_with_l2
        tables = enrich_tables_with_l2(tables, items, H, cfg, diagnostics=diag)

    # L1: Suppress internal candidates (line fragments, glyphs) inside table regions
    candidates = suppress_internal_candidates(candidates, tables, H, cfg)

    table_candidate_ids = set()
    for t in tables:
        table_candidate_ids.update(t["candidate_ids"])
    available = [p for i, p in enumerate(phrases) if i not in used]
    index_map = [i for i in range(len(phrases)) if i not in used]
    tabs = _tabs(leaves, containers, owned, gray, H, cfg)
    # Don't consume labels for known tabs.
    assignments, _, label_ambiguities = associate(
        [c for c in leaves if c["candidate_id"] not in tabs],
        available,
        containers,
        H,
        cfg,
        owned,
    )
    elements = []

    def emit(kind, c=None, text="", label=None, obs=(), anchor=None, evidence=None):
        b = list(c["bbox"] if c else union_bbox([t["bbox"] for t in obs]))
        ob = union_bbox([t["bbox"] for t in obs]) if obs else None
        anchor_obs = anchor["observations"] if anchor else []
        el = {
            "element_id": len(elements),
            "type": kind,
            "bbox": b,
            "bbox_norm": [
                round(b[0] / iw, 4),
                round(b[1] / ih, 4),
                round(b[2] / iw, 4),
                round(b[3] / ih, 4),
            ],
            "ocr_bbox": list(ob) if ob else list(b),
            "ocr_bbox_is_fallback": ob is None,
            "text": text,
            "label": label,
            "confidence": confidence(obs or anchor_obs),
            "source": (
                "geometry+ocr" if c and (obs or anchor) else "geometry" if c else "ocr"
            ),
            "candidate_id": c["candidate_id"] if c else None,
            "ocr_observation_ids": [t["observation_id"] for t in obs],
            "ocr_source_ids": [s for t in obs for s in t["source_ids"]],
            "label_bbox": list(anchor["bbox"]) if anchor else None,
            "label_observation_ids": [t["observation_id"] for t in anchor_obs],
            "label_source_ids": [s for t in anchor_obs for s in t["source_ids"]],
            "classification_evidence": evidence or {},
        }
        elements.append(el)

    for c in leaves:
        k = c["candidate_id"]
        b = c["bbox"]
        x, y, w, h = b
        obs = owned[k]
        text = " ".join(t["text"] for t in obs)
        a = assignments.get(k)
        anchor = available[a[0]] if a else None
        e = {
            "aspect_ratio": w / h,
            "has_interior_text": bool(text),
            "has_left_label": bool(a and a[1] == "left"),
            "has_straddled_prefix": False,
            "ambiguity": None,
            "geometry_quality": c["quality"],
            "circular": c["circular"],
            "anchor_direction": a[1] if a else None,
            "ocr_ambiguous": k in amb_cands,
        }
        chevron = _chevron(gray, b, H, obs, cfg)
        e["chevron"] = chevron
        if obs:
            ob = union_bbox([t["bbox"] for t in obs])
            lp = ob[0] - x
            rp = x + w - ob[0] - ob[2]
            centered = abs(lp - rp) <= 1.0 * H
            left_aligned = lp <= 0.55 * H and rp - lp >= 0.55 * H
        else:
            centered = left_aligned = False
        e.update(centered_text=centered, left_aligned_text=left_aligned)
        # Table detection - check before other classifications
        if k in table_candidate_ids:
            kind = "table"
            anchor = None
        elif k in tabs:
            kind = "tab"
            anchor = None
        elif text.strip() in SYMBOLS and centered and not chevron:
            kind = "button"
            anchor = None
        elif chevron:
            kind = (
                "date_input"
                if _valid_date(text) and anchor and DATE_HINT.search(anchor["text"])
                else "dropdown"
            )
        elif c["is_toggle_size"] and anchor and a[1] == "right" and not text:
            kind = "radio" if c["circular"] else "checkbox"
        elif c["is_toggle_size"] and not text:
            kind = "unknown_control"
            e["ambiguity"] = "unlabeled_small_control"
            anchor = None
        elif (
            anchor
            and a[1] in ("left", "above")
            and (left_aligned or not centered or not text)
            and not (k in amb_cands)
        ):
            kind = (
                "date_input"
                if _valid_date(text) or (DATE_HINT.search(anchor["text"]) and not text)
                else "text_input"
            )
        elif (
            centered
            and text
            and not anchor
            and not _valid_date(text)
            and not text.isdigit()
            and w / h >= 1.15
        ):
            # Centered captions are supporting evidence, not proof; a centered input can look identical.
            if ACTION_HINT.search(text) or (
                w <= 8 * H and w / h >= 1.3 and _fill(gray, b, H)[1] >= 6
            ):
                kind = "button"
            else:
                kind = "unknown_control"
                e["ambiguity"] = "centered_caption_vs_input"
        elif left_aligned and text and not anchor and w >= 3 * H:
            kind = "date_input" if _valid_date(text) else "text_input"
            e["ambiguity"] = "unanchored_field"
        elif anchor and not c["is_toggle_size"] and not text and k not in amb_cands:
            kind = "text_input"
        else:
            kind = "unknown_control"
            e["ambiguity"] = "insufficient_type_evidence"
        # For uncertain controls retain the proposed anchor but don't silently claim it.
        if anchor and kind in (
            "text_input",
            "date_input",
            "dropdown",
            "checkbox",
            "radio",
        ):
            used.add(index_map[a[0]])
        else:
            anchor = None
        emit(kind, c, text, anchor["text"] if anchor else None, obs, anchor, e)
    # Emit table elements (with L1 grid reclassification)
    for table in tables:
        # Find the candidate that matches this table
        table_cand = next((c for c in candidates if c["candidate_id"] in table["candidate_ids"]), None)
        if not table_cand:
            continue

        # L1 Reclassification: if grid detection failed and was L0-only, reclassify as panel
        grid = table.get("grid")
        was_l0_only = table.get("was_l0_only", True)
        if was_l0_only and grid is None:
            # Reclassify as panel
            t = titles.get(table_cand["candidate_id"])
            emit(
                "group_box" if t else "panel",
                table_cand,
                t["text"] if t else "",
                t["text"] if t else None,
                t["observations"] if t else [],
                None,
                {"ambiguity": None, "geometry_quality": table_cand["quality"],
                 "table_grid_failed": True, "was_l0_only": True},
            )
            continue

        # Collect observations from phrases
        table_obs = []
        for p in table["phrases"]:
            table_obs.extend(p["observations"])

        evidence = {
            "ambiguity": None,
            "geometry_quality": table_cand["quality"],
            "table": {
                "row_ys_est": table["row_ys_est"],
                "col_xs_est": table["col_xs_est"],
                "phrase_count": len(table["phrases"]),
            }
        }
        if grid is not None:
            evidence["table"]["grid"] = {"rows": len(grid[0]), "cols": len(grid[1])}

        # L2: Forward L2 data if present (no-op when l2_enabled is false)
        if "l2" in table:
            evidence["table"]["l2"] = table["l2"]

        emit(
            "table",
            table_cand,
            "",
            None,
            table_obs,
            None,
            evidence,
        )

    for c in containers:
        # Skip containers that are tables
        if c["candidate_id"] in table_candidate_ids:
            continue
        t = titles.get(c["candidate_id"])
        emit(
            "group_box" if t else "panel",
            c,
            t["text"] if t else "",
            t["text"] if t else None,
            t["observations"] if t else [],
            None,
            {"ambiguity": None, "geometry_quality": c["quality"]},
        )
    for i, p in enumerate(phrases):
        if i not in used:
            emit(
                "label",
                text=p["text"],
                obs=p["observations"],
                evidence={"ambiguity": None},
            )
    for t in unresolved:
        emit(
            "label",
            text=t["text"],
            obs=[t],
            evidence={"ambiguity": "unresolved_ocr_span"},
        )
    elements.sort(
        key=lambda e: (
            e["bbox"][1],
            e["bbox"][0],
            e["bbox"][2] * e["bbox"][3],
            e["type"],
        )
    )
    for i, e in enumerate(elements):
        e["element_id"] = i
    diag.update(
        ambiguous_ocr=ambiguous,
        ambiguous_labels=label_ambiguities,
        unresolved_control_count=sum(e["type"] == "unknown_control" for e in elements),
    )
    return {
        "width": iw,
        "height": ih,
        "text_height": float(text_height),
        "geometry_text_height": H,
        "detected_theme": detected_theme,
        "visual_text_height": visual_text_height,
        "calibration_reliable": cal["calibration_reliable"],
        "candidate_count": len(candidates),
        "count": len(elements),
        "text_glyphs_rejected": diag["text_glyphs_rejected"],
        "candidates": candidates,
        "elements": elements,
        "diagnostics": diag,
    }
