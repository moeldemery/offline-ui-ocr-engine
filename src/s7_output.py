from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import json
import cv2
import numpy as np
from PIL import Image


def _box_center(bbox: List[int]) -> Tuple[float, float]:
    x, y, w, h = [int(v) for v in bbox]
    return x + w * 0.5, y + h * 0.5


def _find_enclosing_section(
    bbox: List[int],
    group_boxes: List[dict],
    text_height: Optional[float] = None,
) -> Optional[str]:
    """
    Returns the title/label of the tightest enclosing group_box for a given element bbox.
    Pad is 10% of text_height (fallback 4px) for DPI-consistent behavior.
    """
    cx, cy = _box_center(bbox)
    best_section: Optional[str] = None
    best_area = float("inf")

    # Pad = 10% of text_height, fallback to 4px if text_height not available
    pad = max(2, round(0.10 * text_height)) if text_height and text_height > 0 else 4

    for gb in group_boxes:
        gb_bbox = gb.get("bbox")
        if not gb_bbox or len(gb_bbox) != 4:
            continue
        gx, gy, gw, gh = [int(v) for v in gb_bbox]
        if (gx - pad) <= cx <= (gx + gw + pad) and (gy - pad) <= cy <= (gy + gh + pad):
            area = float(gw * gh)
            if area < best_area:
                title = (gb.get("label") or gb.get("text") or "").strip()
                if title:
                    best_area = area
                    best_section = title

    return best_section


def _section_from_graph(el: dict, graph: Optional[dict]) -> Optional[str]:
    """
    Looks up parent_section text from the S5 UI graph if available.
    """
    if not isinstance(graph, dict):
        return None
    nodes = graph.get("nodes") or []
    if not nodes:
        return None

    el_bbox = el.get("bbox")
    if not el_bbox or len(el_bbox) != 4:
        return None

    for node in nodes:
        if node.get("bbox") == el_bbox:
            sec_id = node.get("parent_section")
            if sec_id is not None and 0 <= sec_id < len(nodes):
                sec_text = (nodes[sec_id].get("text") or nodes[sec_id].get("label") or "").strip()
                if sec_text:
                    return sec_text
            break
    return None


def _normalize_bbox(bbox: List[int], width: int, height: int) -> List[float]:
    x, y, w, h = [int(v) for v in bbox]
    if width <= 0 or height <= 0:
        return [0.0, 0.0, 0.0, 0.0]

    nx = max(0.0, min(1.0, x / float(width)))
    ny = max(0.0, min(1.0, y / float(height)))
    nw = max(0.0, min(1.0 - nx, w / float(width)))
    nh = max(0.0, min(1.0 - ny, h / float(height)))
    return [round(nx, 6), round(ny, 6), round(nw, 6), round(nh, 6)]


def _estimate_element_confidence(el: dict) -> float:
    """
    Produces a normalized [0.0..1.0] confidence score combining OCR confidence
    (when present) with classification/state source reliability.
    """
    raw_conf = el.get("confidence")
    if raw_conf is not None:
        try:
            c = float(raw_conf)
            if c < 0.0 or c > 1.0:
                # Contract violation: confidence should be in [0, 1].
                # Clip conservatively instead of silently scaling.
                c = max(0.0, min(1.0, c))
            return round(c, 4)
        except (TypeError, ValueError):
            pass

    source = el.get("source", "geometry")
    elem_type = el.get("type", "unknown")
    if source == "geometry+ocr":
        return 0.80
    if source == "ocr":
        return 0.70
    if elem_type in ("checkbox", "radio", "group_box", "panel"):
        return 0.75
    return 0.70


def build_structured_ui_output(
    elements: List[dict],
    width: int,
    height: int,
    detected_theme: str = "light",
    ocr_engine: Optional[str] = None,
    text_height: Optional[float] = None,
    geometry_text_height: Optional[float] = None,
    include_containers: bool = False,
    graph: Optional[dict] = None,
) -> dict:
    """
    Stage 6 Output Builder: Formats state-enriched UI elements (and optional S5 graph)
    into a clean, resolution-independent JSON schema for downstream automation.
    """
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive.")

    group_boxes = [el for el in elements if el.get("type") == "group_box"]

    # Build bbox -> S6 node id map for cross-reference (A2(i))
    graph_node_by_bbox = {}
    if graph is not None:
        for node in graph.get("nodes", []):
            bbox_tuple = tuple(node.get("bbox", []))
            if bbox_tuple:
                graph_node_by_bbox[bbox_tuple] = node["id"]

    # Use geometry_text_height for scaling if available, fall back to text_height
    scale_h = geometry_text_height or text_height

    formatted_elements: List[dict] = []
    idx_counter = 0

    for el in elements:
        elem_type = el.get("type", "unknown")
        if not include_containers and elem_type in ("panel", "group_box"):
            continue

        bbox = [int(v) for v in el.get("bbox", [0, 0, 0, 0])]
        if elem_type == "group_box":
            section = None
        else:
            section = _find_enclosing_section(bbox, group_boxes, scale_h) or _section_from_graph(el, graph)

        raw_label = el.get("label")
        label = raw_label.strip() if isinstance(raw_label, str) and raw_label.strip() else None

        raw_value = el.get("value")
        value: Optional[Union[str, bool, int, float]]
        if isinstance(raw_value, str):
            value = raw_value.strip() or None
        else:
            value = raw_value

        checked = el.get("checked") if elem_type in ("checkbox", "radio") else None
        idx_counter += 1

        entry = {
            "id": "el_{:03d}".format(idx_counter),
            "section": section,
            "type": elem_type,
            "label": label,
            "value": value,
            "state": el.get("state"),
            "checked": checked,
            "bbox_pixel": bbox,
            "bbox_normalized": _normalize_bbox(bbox, width, height),
            "confidence": _estimate_element_confidence(el),
        }
        # Cross-reference to S6 graph node (A2(i))
        graph_node_id = graph_node_by_bbox.get(tuple(bbox))
        if graph_node_id is not None:
            entry["graph_node_id"] = graph_node_id

        if el.get("text"):
            entry["text"] = el["text"]
        if el.get("source"):
            entry["source"] = el["source"]

        formatted_elements.append(entry)

    formatted_elements.sort(key=lambda e: (e["bbox_pixel"][1], e["bbox_pixel"][0]))

    type_counts: Dict[str, int] = {}
    for item in formatted_elements:
        t = item["type"]
        type_counts[t] = type_counts.get(t, 0) + 1

    payload = {
        "schema_version": "1.0",
        "screen": {
            "width": int(width),
            "height": int(height),
            "detected_theme": detected_theme,
            "text_height": text_height,
            "ocr_engine": ocr_engine,
        },
        "summary": {
            "element_count": len(formatted_elements),
            "by_type": type_counts,
        },
        "elements": formatted_elements,
    }
    if graph is not None:
        payload["graph"] = graph

    return payload


def save_final_visualization(
    bgr_img: np.ndarray,
    elements: List[dict],
    output_path: Path,
) -> Path:
    vis = bgr_img.copy()
    for idx, el in enumerate(elements):
        # Accept both S7-formatted (bbox_pixel) and S5-formatted (bbox)
        bbox = el.get("bbox_pixel") or el.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x, y, w, h = [int(v) for v in bbox]
        elem_type = el["type"]
        state = el.get("state") or ""

        if elem_type in ("text_input", "date_input"):
            color = (255, 140, 0)
        elif elem_type == "dropdown":
            color = (255, 0, 255)
        elif elem_type in ("checkbox", "radio"):
            color = (0, 200, 0) if el.get("checked") else (0, 140, 255)
        elif elem_type == "button":
            color = (0, 180, 100)
        elif elem_type == "tab":
            color = (0, 220, 220)
        elif elem_type == "label":
            color = (0, 255, 128)
        else:
            color = (180, 180, 180)

        cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
        # Use S7 id if present, otherwise generate from index
        el_id = el.get("id", "el_{:03d}".format(idx + 1))
        caption = "{} {}".format(el_id, elem_type)
        if el.get("label"):
            caption += " ({})".format(el["label"][:16])
        elif state:
            caption += " [{}]".format(state)

        text_y = max(12, y - 4) if y >= 16 else min(vis.shape[0] - 4, y + h + 12)
        cv2.putText(
            vis,
            caption,
            (x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            color,
            1,
            cv2.LINE_AA,
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), vis)
    return output_path


if __name__ == "__main__":
    image_path = Path("snapshot1.png")
    debug_dir = Path(__file__).resolve().parent.parent / "debug" / image_path.stem
    debug_dir.mkdir(parents=True, exist_ok=True)

    s5_path = debug_dir / "s5_{}.json".format(image_path.stem)
    s6_graph_path = debug_dir / "s6_{}_graph.json".format(image_path.stem)
    s3_path = debug_dir / "s3_{}.json".format(image_path.stem)
    output_path = debug_dir / "s7_{}.json".format(image_path.stem)
    vis_path = debug_dir / "s7_{}_final.png".format(image_path.stem)

    if not image_path.exists():
        print("Image not found: {}".format(image_path))
        raise SystemExit(1)

    with Image.open(image_path) as pil_img:
        bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)

    s5_data = json.loads(s5_path.read_text(encoding="utf-8")) if s5_path.exists() else {}
    s6_graph_data = (
        json.loads(s6_graph_path.read_text(encoding="utf-8"))
        if s6_graph_path.exists()
        else None
    )
    s3_data = json.loads(s3_path.read_text(encoding="utf-8")) if s3_path.exists() else {}

    elements = s5_data.get("elements", [])
    width = int(s5_data.get("width") or bgr.shape[1])
    height = int(s5_data.get("height") or bgr.shape[0])
    detected_theme = s5_data.get("detected_theme", "light")
    text_height = s3_data.get("text_height")
    ocr_engine = s3_data.get("engine")

    final_payload = build_structured_ui_output(
        elements=elements,
        width=width,
        height=height,
        detected_theme=detected_theme,
        ocr_engine=ocr_engine,
        text_height=text_height,
        include_containers=False,
        graph=s6_graph_data,
    )

    save_final_visualization(bgr, final_payload["elements"], vis_path)
    output_path.write_text(
        json.dumps(final_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Saved JSON output to {}".format(output_path))
    print("Saved final visualization to {}".format(vis_path))