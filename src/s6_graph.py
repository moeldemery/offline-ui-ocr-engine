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
    if length == 0: return
    
    px = -dy / length
    py = dx / length
    
    p1a = (int(p1[0] + px * offset), int(p1[1] + py * offset))
    p2a = (int(p2[0] + px * offset), int(p2[1] + py * offset))
    p1b = (int(p1[0] - px * offset), int(p1[1] - py * offset))
    p2b = (int(p2[0] - px * offset), int(p2[1] - py * offset))
    
    cv2.line(img, p1a, p2a, color, thickness, cv2.LINE_AA)
    cv2.line(img, p1b, p2b, color, thickness, cv2.LINE_AA)


def build_ui_graph(elements, s3_labels, max_neighbors=3, max_distance="max"):
    """
    Builds an embedded adjacency graph using pure Euclidean distance.
    """
    nodes = []
    text_to_node_id = {}
    
    # 1. Initialize nodes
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
        if node["text"]:
            text_to_node_id[node["text"]] = i

    # 2. Recover Missing Labels and Set Anchors
    for i, el in enumerate(elements):
        node = nodes[i]
        
        # A. Recover Input Labels (Left)
        if el["type"] in ("text_input", "dropdown", "date_input") and el.get("label"):
            if el["label"] not in text_to_node_id:
                for lbl in s3_labels:
                    if lbl["text"] == el["label"]:
                        label_id = len(nodes)
                        nodes.append({
                            "id": label_id,
                            "type": "label",
                            "bbox": lbl["bbox"],
                            "text": lbl["text"],
                            "label": None,
                            "anchor": None,
                            "parent_section": None,
                            "neighbors": {}
                        })
                        text_to_node_id[lbl["text"]] = label_id
                        node["anchor"] = label_id
                        break
            else:
                node["anchor"] = text_to_node_id[el["label"]]

        # B. Recover Checkbox Labels (Right)
        if el["type"] == "checkbox" and not node["anchor"]:
            cx, cy = _center(node["bbox"])
            best_lbl = None
            best_dist = float('inf')
            
            for lbl in s3_labels:
                lx, ly = _center(lbl["bbox"])
                if lx > cx and abs(cy - ly) < 25:
                    dist = lx - cx
                    if dist < best_dist and dist < 250:
                        best_dist = dist
                        best_lbl = lbl
            
            if best_lbl:
                if best_lbl["text"] not in text_to_node_id:
                    label_id = len(nodes)
                    nodes.append({
                        "id": label_id,
                        "type": "label",
                        "bbox": best_lbl["bbox"],
                        "text": best_lbl["text"],
                        "label": None,
                        "anchor": None,
                        "parent_section": None,
                        "neighbors": {}
                    })
                    text_to_node_id[best_lbl["text"]] = label_id
                else:
                    label_id = text_to_node_id[best_lbl["text"]]
                
                node["anchor"] = label_id
                node["label"] = best_lbl["text"]

    # 3. Assign Parent Sections
    headers = [
        i for i, el in enumerate(nodes) 
        if el["type"] == "label" and el["text"] in ["patient", "Stay", "Discharge"]
    ]
    headers.sort(key=lambda i: nodes[i]["bbox"][1])

    for i, node in enumerate(nodes):
        if node["type"] == "label": continue
        cy = _center(node["bbox"])[1]
        
        best_header = None
        best_dist = float('inf')
        
        for h_idx in headers:
            h_y = _center(nodes[h_idx]["bbox"])[1]
            if h_y < cy and (cy - h_y) < 350:
                dist = cy - h_y
                if dist < best_dist:
                    best_dist = dist
                    best_header = h_idx
                    
        if best_header is not None:
            node["parent_section"] = best_header

    # 4. Build Neighbors (Pure 2D Euclidean Distance)
    if max_distance == "max" or max_distance is None:
        dist_limit = float('inf')
    else:
        dist_limit = float(max_distance)

    for i, node in enumerate(nodes):
        cx, cy = _center(node["bbox"])
        candidates = []
        
        for j, other in enumerate(nodes):
            if i == j: continue  # Do not link to itself
            
            ox, oy = _center(other["bbox"])
            
            # Calculate Euclidean distance between centers
            dist = math.hypot(cx - ox, cy - oy)
            
            if dist < dist_limit:
                candidates.append((j, dist))
                
        # Sort by closest distance
        candidates.sort(key=lambda x: x[1])
        
        # Assign top N neighbors uniformly
        for rank, (n_id, dist) in enumerate(candidates[:max_neighbors]):
            key = f"nearest_neighbor_{rank + 1}"
            node["neighbors"][key] = n_id

    return {
        "width": 2766,
        "height": 1656,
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

if __name__ == "__main__":
    image_path = Path("snapshot1.png")
    debug_dir = Path(__file__).resolve().parent.parent / "debug" / image_path.stem
    output_path = debug_dir / "s6_graph.json"
    vis_path = debug_dir / "s6_graph_vis.png"

    with Image.open(image_path) as pil_img:
        bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)

    s4_path = debug_dir / f"s4_{image_path.stem}.json"
    s3_path = debug_dir / f"s3_{image_path.stem}.json"

    if not s4_path.exists() or not s3_path.exists():
        print("Missing S3 or S4 JSON.")
        raise SystemExit(1)

    s4_data = json.loads(s4_path.read_text(encoding="utf-8"))
    s3_data = json.loads(s3_path.read_text(encoding="utf-8"))

    elements = s4_data.get("elements", [])
    s3_labels = s3_data.get("initial_labels", [])

    # Try setting max_neighbors=10 to see the difference!
    graph = build_ui_graph(
        elements,
        s3_labels,
        max_neighbors=3,
        max_distance="max"
    )

    draw_graph(bgr, graph, vis_path)

    output_path.write_text(json.dumps(graph, indent=2), encoding="utf-8")
    print(f"Saved Graph JSON to {output_path}")
    print(f"Saved Graph Visualization to {vis_path}")