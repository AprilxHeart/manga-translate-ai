"""
Panel Splitter — splits long manga pages into individual panels.
Primary method: white horizontal gap detection.
Fallback: Canny edge detection if no gaps found.
"""
from __future__ import annotations
import os
import numpy as np
from PIL import Image


def _find_cut_points_white_gap(arr: np.ndarray, min_white_ratio: float = 0.01) -> list[int]:
    """Find horizontal cut points based on bright row bands."""
    h = arr.shape[0]
    row_brightness = arr.mean(axis=(1, 2))
    is_white = row_brightness > 240
    min_rows = max(3, int(h * min_white_ratio))

    cuts = [0]
    i = 0
    while i < h:
        if is_white[i]:
            start = i
            while i < h and is_white[i]:
                i += 1
            if (i - start) >= min_rows:
                cuts.append((start + i) // 2)
        else:
            i += 1
    cuts.append(h)
    return cuts


def _find_cut_points_edge(arr: np.ndarray) -> list[int]:
    """Fallback: find horizontal cuts using Canny edge density valleys."""
    import cv2
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    # sum edge pixels per row
    row_density = edges.sum(axis=1).astype(float)
    # smooth
    kernel = np.ones(15) / 15
    smoothed = np.convolve(row_density, kernel, mode="same")

    h = arr.shape[0]
    threshold = smoothed.mean() * 0.1
    is_low = smoothed < threshold
    min_rows = max(5, int(h * 0.02))

    cuts = [0]
    i = 0
    while i < h:
        if is_low[i]:
            start = i
            while i < h and is_low[i]:
                i += 1
            if (i - start) >= min_rows:
                cuts.append((start + i) // 2)
        else:
            i += 1
    cuts.append(h)
    return cuts


def split_panels(images_folder: str) -> str:
    """
    Split all images in images_folder into panels.
    Saves panels to a sibling 'panels/' directory.
    Returns the panels folder path.
    """
    panels_folder = os.path.join(os.path.dirname(images_folder), "panels")
    os.makedirs(panels_folder, exist_ok=True)

    files = sorted(
        f for f in os.listdir(images_folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )

    panel_index = 1
    for filename in files:
        path = os.path.join(images_folder, filename)
        img = Image.open(path).convert("RGB")
        arr = np.array(img)
        h, w = arr.shape[:2]

        cuts = _find_cut_points_white_gap(arr)

        # fallback to edge detection if no meaningful splits found
        if len(cuts) <= 2:
            cuts = _find_cut_points_edge(arr)

        # still no splits — save as-is
        if len(cuts) <= 2:
            out = os.path.join(panels_folder, f"{panel_index:03}.jpg")
            img.save(out, "JPEG")
            print(f"  {filename} → {panel_index:03}.jpg (no split)")
            panel_index += 1
            continue

        for j in range(len(cuts) - 1):
            y1, y2 = cuts[j], cuts[j + 1]
            if y2 - y1 < 100:
                continue
            panel = img.crop((0, y1, w, y2))
            out = os.path.join(panels_folder, f"{panel_index:03}.jpg")
            panel.save(out, "JPEG")
            print(f"  {filename} → {panel_index:03}.jpg (y={y1}-{y2})")
            panel_index += 1

    print(f"Split complete: {panel_index - 1} panels → {panels_folder}")
    return panels_folder
