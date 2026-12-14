"""Live inspection of intermediate images. Display only, no classification."""
import cv2
import numpy as np

from . import config
from .eyes import ear
from .geometry import INNER_LIPS, LEFT_EYE, RIGHT_EYE, region
from .mouth import chain_code, mar

INK = (244, 240, 230)
MUTED = (192, 171, 148)
MINT = (179, 225, 85)
GOLD = (74, 198, 255)
TILE = (140, 80)


def label(panel, text, x, y, color=INK, scale=0.45):
    cv2.putText(panel, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, 1, cv2.LINE_AA)


def tile(panel, image, column, top, binary=False):
    """Fit each crop without stretching its aspect ratio."""
    w, h = TILE
    ih, iw = image.shape[:2]
    factor = min(w / iw, h / ih)
    width, height = max(1, round(iw * factor)), max(1, round(ih * factor))
    method = cv2.INTER_NEAREST if binary else cv2.INTER_LINEAR
    crop = cv2.resize(image, (width, height), interpolation=method)
    if crop.ndim == 2:
        crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    left = 16 + column * 150
    panel[top:top+h, left:left+w] = (14, 11, 8)
    x, y = left + (w-width)//2, top + (h-height)//2
    panel[y:y+height, x:x+width] = crop


def debug_view(raw, points, eyes, mouth, monitor, state, night, light):
    panel = np.full((552, 622, 3), (34, 25, 18), np.uint8)
    panel[:44] = (54, 40, 28)
    label(panel, "CV LAB", 16, 29, MINT, 0.64)
    label(panel, state, 126, 28, INK, 0.54)
    mode = "NIGHT" if night else "NORMAL"
    label(panel, f"{mode}    Light {light:.0f} / 255", 382, 28, MUTED)
    if state in ("NO FACE", "LOW LIGHT"):
        label(panel, "Waiting for a usable face image", 112, 276, INK, 0.7)
        return panel

    for i, name in enumerate(("01  Original", "02  Grayscale", "03  Otsu + filter", "04  Boundaries")):
        label(panel, name, 16 + 150*i, 68, MUTED)
    rows = (("RIGHT EYE", RIGHT_EYE, eyes[0], 0.35),
            ("LEFT EYE", LEFT_EYE, eyes[1], 0.35),
            ("MOUTH", INNER_LIPS, mouth, 0.15))
    for i, (name, indices, item, padding) in enumerate(rows):
        top = 99 + 110*i
        roi, hull = region(raw, points, indices, padding)
        overlay = roi.copy()
        cv2.polylines(overlay, [hull], True, GOLD, 1)
        if i < 2:
            contours, _ = cv2.findContours(item["binary"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            detail = f"CLAHE    Glare {item['glare']:.0%}"
        else:
            contours = [] if mouth["contour"] is None else [mouth["contour"]]
            detail = f"Opening {mouth['opening']:.3f}    Min {config.MIN_OPENING:.2f}"
        cv2.drawContours(overlay, contours, -1, MINT, 1)
        label(panel, name, 16, top-7, MINT)
        label(panel, detail, 166, top-7, INK)
        for j, image in enumerate((roi, item["gray"], item["binary"], overlay)):
            tile(panel, image, j, top, binary=j >= 2)

    label(panel, "Convex hull", 16, 422, GOLD)
    label(panel, "Segment contour", 160, 422, MINT)
    label(panel, "Eye masks: display only", 395, 422, MUTED)
    panel[437:] = (45, 33, 23)
    limit = "--" if monitor.ear_limit is None else f"{monitor.ear_limit:.3f}"
    label(panel, f"EAR  {ear(points):.3f}     Limit  {limit}", 16, 463, INK, 0.51)
    label(panel, f"MAR  {mar(points):.3f}     Limit  {monitor.mar_limit:.2f}", 322, 463, INK, 0.51)
    label(panel, f"Valid tracking  {monitor.valid_seconds:.1f} s", 16, 491, MUTED)
    label(panel, f"Closed  {monitor.closed_for:.1f} / {config.CLOSURE_SECONDS:.1f} s", 322, 491, MUTED)
    if mouth["contour"] is None:
        label(panel, "Freeman chain   /   No mouth contour", 16, 529, MUTED)
    else:
        codes = chain_code(mouth["contour"])
        label(panel, f"Freeman chain   /   {len(codes)} steps", 16, 529, MINT)
        preview = "".join(map(str, codes[:30])) + ("..." if len(codes) > 30 else "")
        label(panel, preview, 295, 529)
    return panel
