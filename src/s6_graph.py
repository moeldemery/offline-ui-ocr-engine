from pathlib import Path
import json
import cv2
import numpy as np
from PIL import Image
import math


def _center(bbox):
    x, y, w, h = bbox
    return (x + w / 2, y + h / 2)


def draw_double_line(img, p1, p2, color, thickness=1, offset=3):
    """Draws two parallel lines to make anchors highly visible."""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    length = math.hypot(dx, dy)
    if length == 0:
        return

    px = -dy / length
    py = dx / length

    p1a = (int(p1[0] + px * offset), int(p1[1] + py * offset))
    p2a = (int(p2[0] + px * offset), int(p2[1] + py * offset))
    p1b = (int(p1[0] - px * offset), int(p1[1] - py * offset))
    p2b = (int(p2[0] - px * offset), int(p2[1] - py * offset))

    cv2.line(img, p1a, p2a, color, thickness, cv2.LINE_AA)
    cv2.line(img, p1b, p2b, color, thickness, cv2.LINE_AA)


def build_ui_graph(elements, s3_labels=None, max_neighbors=3, max_distance="max", text_height=None, hierarchy=None):
    """
    Builds an embedded adjacency graph using pure Euclidean distance.

    Args:
        elements: List of S4/S5 element dicts
        s3_labels: DEPRECATED - S3 initial labels (no longer used; anchors from S4's label_bbox)
        max_neighbors: Maximum number of nearest neighbors per node
        max_distance: Maximum distance for neighbor search ("max" or pixel value)
        text_height: Text height from S2 (used for distance thresholds)
        hierarchy: S5 hierarchy dict with parent_id, children_ids, root_ids
    """
    nodes = []

    # Distance thresholds based on text_height
    if text_height is not None:
        H = float(text_height)
        # Checkbox label search: 8 * text_height horizontal, 1 * text_height vertical
        checkbox_horiz_limit = 8 * H
        checkbox_vert_limit = 1 * H
        # Section assignment: 12 * text_height vertical range
        section_vert_limit = 12 * H
        # Neighbor distance limit if "max" is not used
        max_dist_pixels = max_distance if max_distance != "max" else float('inf')
    else:
        # Fallback to original pixel values
        checkbox_horiz_limit = 250
        checkbox_vert_limit = 25
        section_vert_limit = 350
        max_dist_pixels = max_distance if max_distance != "max" else float('inf')

    # 1. Initialize element nodes
    for i, el in enumerate(elements):
        node = {
            "id": i,
            "type": el["type"],
            "bbox": el["bbox"],
            "text": el.get("text", ""),
            "label": el.get("label", ""),
            "anchor": None,
            "parent_section": None,
            "neighbors": {}
        }
        nodes.append(node)

    # 2. Set Anchors from S4's precomputed label_bbox
    for i, el in enumerate(elements):
        node = nodes[i]

        # A. Text-like widgets (label is to the LEFT)
        if el["type"] in ("text_input", "dropdown", "date_input") and el.get("label_bbox"):
            label_id = len(nodes)
            nodes.append({
                "id": label_id,
                "type": "label",
                "bbox": el["label_bbox"],
                "text": el.get("label", ""),
                "label": None,
                "anchor": None,
                "parent_section": None,
                "neighbors": {}
            })
            node["anchor"] = label_id

        # B. Toggle widgets (label is to the RIGHT)
        elif el["type"] in ("checkbox", "radio") and el.get("label_bbox"):
            label_id = len(nodes)
            nodes.append({
                "id": label_id,
                "type": "label",
                "bbox": el["label_bbox"],
                "text": el.get("label", ""),
                "label": None,
                "anchor": None,
                "parent_section": None,
                "neighbors": {}
            })
            node["anchor"] = label_id
            node["label"] = el.get("label", "")

    # 3. Assign Parent Sections - use S5 hierarchy (container semantics)
    # parent_section = container panel that geometrically contains this element
    if hierarchy is not None and "children_ids" in hierarchy:
        # S5 provides hierarchy based on geometric containment
        # Map S5 element_ids to graph node indices
        s5_id_to_node_idx = {el["element_id"]: i for i, el in enumerate(elements)}

        for node in nodes:
            if node["type"] == "label":
                continue

            node_s5_id = elements[node["id"]]["element_id"]

            # Walk up the parent chain to find a group_box/panel container
            current_s5_id = node_s5_id
            while current_s5_id in hierarchy.get("parent_id", {}):
                parent_s5_id = hierarchy["parent_id"][current_s5_id]
                if parent_s5_id in s5_id_to_node_idx:
                    parent_node_idx = s5_id_to_node_idx[parent_s5_id]
                    parent_node = nodes[parent_node_idx]
                    if parent_node["type"] in ("group_box", "panel"):
                        node["parent_section"] = parent_node_idx
                        break
                current_s5_id = parent_s5_id
    # No fallback - without hierarchy, parent_section stays None
    # (Hardcoded section names like "patient"/"Stay"/"Discharge" were removed)

    # 4. Build Neighbors (Pure 2D Euclidean Distance)
    for i, node in enumerate(nodes):
        cx, cy = _center(node["bbox"])
        candidates = []

        for j, other in enumerate(nodes):
            if i == j:
                continue  # Do not link to itself

            ox, oy = _center(other["bbox"])

            # Calculate Euclidean distance between centers
            dist = math.hypot(cx - ox, cy - oy)

            if dist < max_dist_pixels:
                candidates.append((j, dist))

        # Sort by closest distance
        candidates.sort(key=lambda x: x[1])

        # Assign top N neighbors uniformly
        for rank, (n_id, dist) in enumerate(candidates[:max_neighbors]):
            key = f"nearest_neighbor_{rank + 1}"
            node["neighbors"][key] = n_id

    # Compute graph dimensions from elements
    if elements:
        all_x = [el["bbox"][0] for el in elements]
        all_y = [el["bbox"][1] for el in elements]
        all_w = [el["bbox"][2] for el in elements]
        all_h = [el["bbox"][3] for el in elements]
        width = int(max(x + w for x, w in zip(all_x, all_w)))
        height = int(max(y + h for y, h in zip(all_y, all_h)))
    else:
        width = 0
        height = 0

    return {
        "width": width,
        "height": height,
        "nodes": nodes
    }

def draw_graph(bgr_img, graph, output_path):
    vis = bgr_img.copy()
    
    # 1. Draw Nodes
    for node in graph["nodes"]:
        x, y, w, h = [int(v) for v in node["bbox"]]
        color = (200, 200, 200)
        if node["type"] in ("text_input", "date_input"): color = (255, 140, 0)
        elif node["type"] == "dropdown": color = (255, 0, 255)
        elif node["type"] == "checkbox": color = (255, 255, 0)
        elif node["type"] == "button": color = (0, 200, 0)
        elif node["type"] == "label": color = (0, 255, 128)
        
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
        cv2.putText(vis, f"{node['id']}:{node['type']}", (x, max(12, y-4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

    drawn_edges = set()

    # 2. Draw Edges
    for node in graph["nodes"]:
        n_id = node["id"]
        cx, cy = _center(node["bbox"])
        p1 = (int(cx), int(cy))

        # Draw Anchor (Double line)
        if node.get("anchor") is not None:
            a_id = node["anchor"]
            a_node = graph["nodes"][a_id]
            ax, ay = _center(a_node["bbox"])
            p2 = (int(ax), int(ay))
            
            edge_key = tuple(sorted((n_id, a_id)))
            if edge_key not in drawn_edges:
                color = (255, 0, 0) if a_node["bbox"][0] > node["bbox"][0] else (0, 0, 255)
                draw_double_line(vis, p1, p2, color, thickness=1, offset=3)
                drawn_edges.add(edge_key)

        # Draw Parent Section (Yellow line)
        if node.get("parent_section") is not None:
            p_id = node["parent_section"]
            p_node = graph["nodes"][p_id]
            px, py = _center(p_node["bbox"])
            p2 = (int(px), int(py))
            
            edge_key = tuple(sorted((n_id, p_id)))
            if edge_key not in drawn_edges:
                cv2.line(vis, p1, p2, (0, 255, 255), 1, cv2.LINE_AA)
                drawn_edges.add(edge_key)

        # Draw Neighbors (Grey lines)
        for neighbor_key, nb_id in node.get("neighbors", {}).items():
            nb_node = graph["nodes"][nb_id]
            nx, ny = _center(nb_node["bbox"])
            p2 = (int(nx), int(ny))
            
            edge_key = tuple(sorted((n_id, nb_id)))
            if edge_key not in drawn_edges:
                cv2.line(vis, p1, p2, (200, 200, 200), 1, cv2.LINE_AA)
                drawn_edges.add(edge_key)

    cv2.imwrite(str(output_path), vis)
    return output_path


def run_s6_graph_gen(s5_result, s2_data, config, *, save_debug=False, debug_dir=None):
    """
    S6 block entry: build graph from S5 output + S2 labels.

    Args:
        s5_result: Output from infer_ui_states (contains elements, hierarchy)
        s2_data: Output from S2 OCR stage (contains text_height)
        config: Full pipeline config dict
        save_debug: Whether to save debug visualization
        debug_dir: Directory for debug output

    Returns:
        Graph dict with width, height, nodes
    """
    cfg = config.get("s6_graph", config.get("s6", {}))
    max_neighbors = cfg.get("max_neighbors", 3)
    max_distance = cfg.get("max_distance", "max")

    graph = build_ui_graph(
        s5_result["elements"],
        s3_labels=None,  # deprecated
        max_neighbors=max_neighbors,
        max_distance=max_distance,
        text_height=s2_data.get("text_height") or s2_data.get("visual_text_height"),
        hierarchy=s5_result.get("hierarchy"),
    )

    if save_debug and debug_dir:
        s6_vis_path = debug_dir / f"s6_{stem}_graph_vis.png"
        output_path = debug_dir / f"s6_{stem}.json"
        draw_graph(bgr, graph, s6_vis_path)
        output_path.write_text(json.dumps(graph, indent=2), encoding="utf-8")
        print(f"Saved Graph JSON to {output_path}")
        print(f"Saved Graph Visualization to {s6_vis_path}")

    return graph


if __name__ == "__main__":
    import sys
    image_path = Path("snapshot7.png")
    debug_dir = Path(__file__).resolve().parent.parent / "debug" / image_path.stem
    debug_dir.mkdir(parents=True, exist_ok=True)

    stem = image_path.stem
    engine_name = "rapidocr" # "tesseract" or "rapidocr" - overrides config

    ####------------------------------------------------
    # Load config and initialize system with selected OCR engine
    config_path = Path(__file__).resolve().parent.parent / "config.json"
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    
    ####------------------------------------------------
    ####. S0
    from src.s0_initialization import initialize_system, get_ocr_engine, get_engine_name
    runtime = initialize_system(config, engine_name=engine_name)
    resolved_engine_name = get_engine_name()
    ocr_engine_instance = get_ocr_engine()


    with Image.open(image_path) as pil_img:
        bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)

    ####------------------------------------------------
    ####. run S1
    from src.s1_detect_theme import detect_theme_from_image
    from PIL import Image

    with Image.open(image_path) as pil_img:
            bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    s1_output = detect_theme_from_image(pil_img)
    theme = s1_output.get("detected_theme")
    print(f"Detected theme: {theme}")

    ####------------------------------------------------
    ####. run S2
    from src.s2_ocr_text_height import run_ocr_stage
    
    lang = config.get("s2_ocr", {}).get("lang", "deu")
    output_path = debug_dir / f"s2_ocr_{engine_name}_{image_path.stem}.json"
    ocr_vis_path = debug_dir / f"s2_ocr_{engine_name}_{image_path.stem}.png"
    
    s2_data = run_ocr_stage(
            bgr,
            engine_name=resolved_engine_name,
            lang=lang,
            min_confidence=config.get("s2_ocr", {}).get("min_confidence", 0.5),
            fallback_text_height=config.get("s2_ocr", {}).get("fallback_text_height", 14.0),
            theme_hint=theme,
            preprocess_invert=False,
            save_debug_image=True,
            debug_image_path=ocr_vis_path,
            ocr_engine_instance=ocr_engine_instance,
            adaptive_resolution=config.get("s2_ocr", {}).get("adaptive_resolution", True),
            max_long_side=config.get("s2_ocr", {}).get("max_long_side", 1600),
            min_scaling_factor=config.get("s2_ocr", {}).get("min_scaling_factor", 0.5),
            preserve_original_resolution=config.get("s2_ocr", {}).get("preserve_original_resolution", False),
            max_horizontal_gap_ratio=config.get("s2_ocr", {}).get("grouping", {}).get("max_horizontal_gap_ratio", 0.5),
            max_abs_gap_px=config.get("s2_ocr", {}).get("grouping",{}).get("max_abs_gap_px", None)
        )
    text_height = s2_data.get("text_height") or s2_data.get("visual_text_height")
    ####------------------------------------------------
    ####. run S3
    from src.s3_pre_process import build_border_map_from_path
    borders_path = debug_dir / f"s3_{stem}_borders.png"
    text_mask_path = debug_dir / f"s3_{stem}_text_mask.png"
    output_path = debug_dir / f"s3_{stem}.json"
    
    s3_border_output = build_border_map_from_path(
            image_path,
            scale=1.0,
            theme_hint=theme,
            canny_low=50,
            canny_high=140,
            blackhat_thresh=48,
            generate_text_mask=True,
            save_debug_images=True,
            debug_borders_path=borders_path,
            debug_text_mask_path=text_mask_path,
    
        )
    

    ####------------------------------------------------
    ####. run S4

    from src.s4_geometry_and_classify import run_s4_geo_and_classify
    output_path = debug_dir / f"s4_{stem}.json"
    candidates_vis_path = debug_dir / f"s4_{stem}_candidates.png"
    classified_vis_path = debug_dir / f"s4_{stem}_classified.png"
    table_vis_path = debug_dir / f"s4_{stem}_tables.png"
    

    
    s4_res = run_s4_geo_and_classify(
        bgr,
        s0_data=runtime,
        s1_data=s1_output,
        s2_data=s2_data,
        s3_border_output=s3_border_output,
        config=config,               # ← NEW
        debug_dir=debug_dir,         # ← NEW
        output_path=debug_dir / f"s4_{stem}.json",   # ← NEW
        save_debug_images=True,
    )

    ####------------------------------------------------
    ####. run S5
    from src.s5_ui_state import infer_ui_states, save_state_visualization
    s5_vis_path = debug_dir / f"s5_{stem}_state_vis.png"
    output_path = debug_dir / f"s5_{stem}.json"

    s5_result = infer_ui_states(
        bgr,
        s4_res["elements"],
        detected_theme=theme,
        config=config,
    )

    save_state_visualization(bgr, s5_result["elements"], s5_vis_path)
    output_path.write_text(
        json.dumps(s5_result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    elements = s5_result.get("elements", [])
    hierarchy = s5_result.get("hierarchy", {})

    ####------------------------------------------------
    ####. run S6
    # Read config for max_neighbors/max_distance
    max_neighbors = 3
    max_distance = "max"
    s6_cfg = config.get("s6_graph", config.get("s6_graph", {}))
    max_neighbors = s6_cfg.get("max_neighbors", 3)
    max_distance = s6_cfg.get("max_distance", "max")
    s6_vis_path = debug_dir / f"s6_{stem}_graph_vis.png"
    output_path = debug_dir / f"s6_{stem}.json"

    graph = build_ui_graph(
        elements,
        s3_labels=None,  # deprecated, no longer used
        max_neighbors=max_neighbors,
        max_distance=max_distance,
        text_height=text_height,
        hierarchy=hierarchy
    )

    draw_graph(bgr, graph, s6_vis_path)

    output_path.write_text(json.dumps(graph, indent=2), encoding="utf-8")
    print(f"Saved Graph JSON to {output_path}")
    print(f"Saved Graph Visualization to {s6_vis_path}")