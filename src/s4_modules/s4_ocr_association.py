"""Exclusive OCR ownership and geometry-constrained anchor matching."""

import copy
import math
from .s4_geo_util import (
    intersection,
    union_bbox,
)
TOGGLE_SYMBOLS = "✓✔☑☐✗✘☒●○◉◯◻◼"


def normalize(items, width, height):
    out = []
    rejected = 0
    seen = set()
    for i, it in enumerate(items):
        try:
            vals = list(map(float, it["bbox"]))
            assert len(vals) == 4 and all(math.isfinite(v) for v in vals)
            x, y, w, h = vals
            assert w > 0 and h > 0
            x0 = max(0, math.floor(x))
            y0 = max(0, math.floor(y))
            x1 = min(width, math.ceil(x + w))
            y1 = min(height, math.ceil(y + h))
            assert x1 > x0 and y1 > y0
            text = it["text"]
            assert isinstance(text, str) and text.strip()
        except (KeyError, TypeError, ValueError, AssertionError, OverflowError):
            rejected += 1
            continue
        b = [x0, y0, x1 - x0, y1 - y0]
        key = (tuple(b), text)
        if key in seen:
            rejected += 1
            continue
        seen.add(key)
        c = it.get("confidence")
        try:
            c = float(c)
            c = c if math.isfinite(c) and 0 <= c <= 1 else None
        except (TypeError, ValueError):
            c = None
        ids = it.get("source_ids") or (
            [it["source_id"]] if it.get("source_id") is not None else []
        )
        out.append(
            {
                "bbox": b,
                "text": text.strip(),
                "confidence": c,
                "observation_id": i,
                "source_ids": copy.deepcopy(ids),
                "polygon": copy.deepcopy(it.get("polygon")),
                "polygons": copy.deepcopy(it.get("polygons", [])),
            }
        )
    out.sort(key=lambda t: (t["bbox"][1], t["bbox"][0], t["observation_id"]))
    return out, rejected


def confidence(items):
    vals = [t["confidence"] for t in items if t.get("confidence") is not None]
    return round(min(vals), 4) if vals else None


def vertical_overlap(a, b):
    return max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])) / max(
        1, min(a[3], b[3])
    )


def cy(b):
    return b[1] + b[3] / 2


def group(items, H, cfg, barriers=()):
    """Use nearest row center and bounded gaps; never merge across a detected widget."""
    rows = []
    for t in sorted(items, key=lambda t: (cy(t["bbox"]), t["bbox"][0])):
        eligible = [
            r for r in rows if abs(cy(t["bbox"]) - r[0]) <= H * cfg["row_offset_h"]
        ]
        if eligible:
            r = min(eligible, key=lambda r: abs(cy(t["bbox"]) - r[0]))
            r[1].append(t)
            r[0] = sum(cy(u["bbox"]) for u in r[1]) / len(r[1])
        else:
            rows.append([cy(t["bbox"]), [t]])
    phrases = []
    for _, row in sorted(rows, key=lambda r: r[0]):
        current = []
        for t in sorted(row, key=lambda t: t["bbox"][0]):
            if current:
                prev = current[-1]["bbox"]
                b = t["bbox"]
                gap = b[0] - prev[0] - prev[2]
                corridor = [
                    prev[0] + prev[2],
                    min(prev[1], b[1]),
                    max(0, gap),
                    max(prev[1] + prev[3], b[1] + b[3]) - min(prev[1], b[1]),
                ]
                blocked = any(intersection(corridor, q) > 0 for q in barriers)
                if gap > H * cfg["phrase_gap_h"] or gap < -0.3 * H or blocked:
                    phrases.append(pack(current))
                    current = []
            current.append(t)
        if current:
            phrases.append(pack(current))
    return phrases


def pack(items):
    return {
        "bbox": union_bbox([t["bbox"] for t in items]),
        "text": " ".join(t["text"] for t in items),
        "confidence": confidence(items),
        "observations": items,
        "source_ids": [s for t in items for s in t.get("source_ids", [])],
        "observation_ids": [t["observation_id"] for t in items],
        "polygons": [t.get("polygon") for t in items if t.get("polygon") is not None],
    }


def assign_ocr(items, leaves, H, cfg):
    owned = {c["candidate_id"]: [] for c in leaves}
    rem = []
    ambiguous = []
    for t in items:
        b = t["bbox"]
        x, y, w, h = b
        options = []
        overlaps = []
        for c in leaves:
            q = c["bbox"]
            inter = intersection(b, q)
            if not inter:
                continue
            horizontal = max(0, min(x + w, q[0] + q[2]) - max(x, q[0])) / w
            v = vertical_overlap(b, q)
            frac = inter / (w * h)
            if horizontal >= 0.18 and v >= 0.55:
                overlaps.append(c["candidate_id"])
            # OCR boxes can be padded vertically; require center in box and substantial horizontal ownership.
            if (
                horizontal >= cfg["ocr_overlap"]
                and v >= cfg["ocr_vertical_overlap"]
                and q[1] <= cy(b) <= q[1] + q[3]
            ):
                score = (
                    0.60 * horizontal
                    + 0.25 * v
                    + 0.15 * frac
                    - 0.12 * abs(cy(b) - cy(q)) / max(H, q[3])
                )
                options.append((score, c["candidate_id"]))
        options.sort(key=lambda s: (-s[0], s[1]))
        # Do not invent text spans for cross-widget OCR lines.
        if len(set(overlaps)) > 1 or (
            options
            and len(options) > 1
            and options[0][0] - options[1][0] < cfg["ocr_owner_margin"]
        ):
            ambiguous.append(
                {
                    "observation_id": t["observation_id"],
                    "candidate_ids": sorted(set(overlaps)),
                    "reason": "cross_widget_ocr",
                }
            )
            rem.append(t)
        elif options:
            q = next(c["bbox"] for c in leaves if c["candidate_id"] == options[0][1])
            horiz = max(0, min(x + w, q[0] + q[2]) - max(x, q[0])) / w
            if horiz < 0.90:
                ambiguous.append(
                    {
                        "observation_id": t["observation_id"],
                        "candidate_ids": [options[0][1]],
                        "reason": "straddling_ocr",
                    }
                )
                rem.append(t)
            else:
                owned[options[0][1]].append(t)
        else:
            rem.append(t)
    for k, vals in owned.items():
        owned[k] = [t for p in group(vals, H, cfg) for t in p["observations"]]
    return owned, rem, ambiguous


def associate(leaves, phrases, containers, H, cfg, owned):
    """Global ranked one-to-one matching, with row barriers and ambiguity margin."""

    def parent(b):
        matches = [
            c for c in containers if intersection(b, c["bbox"]) >= 0.80 * b[2] * b[3]
        ]
        return (
            min(matches, key=lambda c: c["area"])["candidate_id"] if matches else None
        )

    parents = {c["candidate_id"]: parent(c["bbox"]) for c in leaves}
    edges = []
    for c in leaves:
        k = c["candidate_id"]
        b = c["bbox"]
        x, y, w, h = b
        small = c.get("is_toggle_size", False)
        # A compact centered caption or a toolbar symbol is not evidence of an input label.
        if small and owned[k]:
            continue
        for i, p in enumerate(phrases):
            q = p["bbox"]
            X, Y, W, L = q
            if p.get("ambiguous") or parents[k] != parent(q):
                continue
            if intersection(b, q) > 0.20 * W * L:
                continue
            offset = abs(cy(b) - cy(q)) / H
            overlap = vertical_overlap(b, q)
            gap = x - X - W
            rightgap = X - x - w
            topgap = y - Y - L
            if small:
                overlaps_toggle = (X <= x + w) and (X + W >= x + w)
                near_right = -0.8 * H <= rightgap <= cfg["toggle_gap_h"] * H
                if (
                    not (overlaps_toggle or near_right)
                    or offset > 0.48
                    or overlap < 0.5
                ):
                    continue
                direction = "right"
                score = abs(rightgap) / H + 3 * offset
                corridor = [
                    x + w,
                    min(y, Y),
                    max(0, rightgap),
                    max(y + h, Y + L) - min(y, Y),
                ]
            elif (
                not small
                and -0.15 * H <= gap <= cfg["label_gap_h"] * H
                and offset <= cfg["row_offset_h"]
                and overlap >= 0.55
            ):
                direction = "left"
                score = abs(gap) / H * 0.42 + 4 * offset
                corridor = [
                    X + W,
                    min(y, Y),
                    max(0, gap),
                    max(y + h, Y + L) - min(y, Y),
                ]
            elif (
                not small
                and 0 <= topgap <= cfg["label_above_gap_h"] * H
                and abs(X - x) <= 0.8 * H
            ):
                direction = "above"
                score = 1.2 + topgap / H + abs(X - x) / H
                corridor = [max(x, X), Y + L, min(w, W), topgap]
            else:
                continue
            if any(
                d["candidate_id"] != k
                and intersection(corridor, d["bbox"])
                > 0.15 * min(d["area"], max(1, corridor[2] * corridor[3]))
                for d in leaves
            ):
                continue
            edges.append((score, k, i, direction))
    edges.sort()
    by_widget = {}
    by_label = {}
    for e in edges:
        by_widget.setdefault(e[1], []).append(e)
        by_label.setdefault(e[2], []).append(e)
    assigned = {}
    used = set()
    ambiguous = []
    for score, k, i, direction in edges:
        if k in assigned or i in used:
            continue
        a = by_widget[k]
        z = by_label[i]
        if a[0][2] != i or z[0][1] != k:
            continue
        if (len(a) > 1 and a[1][0] - score < cfg["label_margin"]) or (
            len(z) > 1 and z[1][0] - score < cfg["label_margin"]
        ):
            ambiguous.append(
                {"candidate_id": k, "label_index": i, "reason": "competing_label"}
            )
            continue
        assigned[k] = (i, direction, score)
        used.add(i)
    return assigned, used, ambiguous
