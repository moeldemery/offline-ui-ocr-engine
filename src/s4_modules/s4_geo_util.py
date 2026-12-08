import cv2 # type: ignore
import numpy as np # type: ignore


def gray_image(img):
    if not isinstance(img, np.ndarray) or img.dtype != np.uint8 or not img.size:
        raise ValueError("Expected nonempty uint8 image")
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] == 1:
        return img[:, :, 0]
    if img.ndim == 3 and img.shape[2] in (3, 4):
        return cv2.cvtColor(
            img, cv2.COLOR_BGR2GRAY if img.shape[2] == 3 else cv2.COLOR_BGRA2GRAY
        )
    raise ValueError("Unsupported image shape")


def intersection(a, b):
    x, y, w, h = a
    X, Y, W, H = b
    return max(0, min(x + w, X + W) - max(x, X)) * max(0, min(y + h, Y + H) - max(y, Y))

def _is_inside(inner, outer, pad=0):
    """Full containment, retaining the original keyword argument names."""
    x, y, w, h = inner
    X, Y, W, H = outer
    return (
        x >= X - pad and y >= Y - pad and x + w <= X + W + pad and y + h <= Y + H + pad
    )


def _is_center_inside(inner, outer, pad=2):
    """Legacy center-only containment; does not imply full containment."""
    ix, iy, iw, ih = inner
    ox, oy, ow, oh = outer
    cx = ix + iw * 0.5
    cy = iy + ih * 0.5
    return ox - pad <= cx <= ox + ow + pad and oy - pad <= cy <= oy + oh + pad


def union_bbox(boxes):
    x = min(b[0] for b in boxes)
    y = min(b[1] for b in boxes)
    return [
        x,
        y,
        max(b[0] + b[2] for b in boxes) - x,
        max(b[1] + b[3] for b in boxes) - y,
    ]
