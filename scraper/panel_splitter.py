"""
Panel Splitter — splits long manga pages into individual panels.
Primary method: white horizontal gap detection with gap merging.
Fallback: Canny edge detection if no gaps found.
Small fragments are merged into adjacent panels instead of kept standalone.
"""
from __future__ import annotations
import os
import numpy as np
from PIL import Image

# Minimum height (px) for a white band to count as a panel separator.
# Small white lines inside panels (bubble edges, gutters) are ignored.
MIN_GAP_HEIGHT = 40

# If two white bands are within this many px of each other, merge them
# into one continuous gap (handles stuttered separators).
GAP_MERGE_DISTANCE = 80

# Panels shorter than this are merged into the adjacent panel
# rather than saved as standalone (they're usually leftover gutter).
MIN_PANEL_HEIGHT = 350


def _find_white_bands(arr: np.ndarray, brightness_thresh: int = 235) -> list[tuple[int, int]]:
    """Find all horizontal bands where average brightness exceeds threshold.
    Returns list of (start_row, end_row) tuples."""
    row_brightness = arr.mean(axis=(1, 2))
    is_white = row_brightness > brightness_thresh
    h = arr.shape[0]

    bands = []
    i = 0
    while i < h:
        if is_white[i]:
            start = i
            while i < h and is_white[i]:
                i += 1
            bands.append((start, i))
        else:
            i += 1
    return bands


def _merge_nearby_bands(bands: list[tuple[int, int]], merge_dist: int) -> list[tuple[int, int]]:
    """Merge bands that are close together into single continuous gaps."""
    if not bands:
        return []
    merged = [bands[0]]
    for start, end in bands[1:]:
        prev_start, prev_end = merged[-1]
        if start - prev_end <= merge_dist:
            # close enough — extend the previous band
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return merged


def _find_cut_points_white_gap(arr: np.ndarray) -> list[int]:
    """Find horizontal cut points based on merged white gap bands."""
    h = arr.shape[0]
    bands = _find_white_bands(arr, brightness_thresh=235)
    bands = _merge_nearby_bands(bands, GAP_MERGE_DISTANCE)

    # Only keep bands that are wide enough to be real separators
    significant = [(s, e) for s, e in bands if (e - s) >= MIN_GAP_HEIGHT]

    cuts = [0]
    for start, end in significant:
        cuts.append((start + end) // 2)
    cuts.append(h)
    return cuts


def _find_cut_points_edge(arr: np.ndarray) -> list[int]:
    """Fallback: find horizontal cuts using Canny edge density valleys."""
    import cv2
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    row_density = edges.sum(axis=1).astype(float)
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


def _merge_small_panels(
    cuts: list[int], min_height: int
) -> list[int]:
    """Remove cut points that would create panels smaller than min_height.
    Small fragments get absorbed into the adjacent panel.
    Two-pass: forward merge then backward merge for trailing fragments."""
    if len(cuts) <= 2:
        return cuts

    # Forward pass: skip cuts that would create a too-small panel
    forward = [cuts[0]]
    for i in range(1, len(cuts)):
        panel_h = cuts[i] - forward[-1]
        if panel_h >= min_height:
            forward.append(cuts[i])

    # Ensure last cut is image bottom
    if forward[-1] != cuts[-1]:
        forward[-1] = cuts[-1]

    # Backward pass: if the last panel is too small, merge it into previous
    while len(forward) > 2:
        last_h = forward[-1] - forward[-2]
        if last_h < min_height:
            forward.pop(-2)  # remove the second-to-last cut
        else:
            break

    return forward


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

        # Merge small fragments into neighbors
        cuts = _merge_small_panels(cuts, MIN_PANEL_HEIGHT)

        # still no splits — save as-is
        if len(cuts) <= 2:
            out = os.path.join(panels_folder, f"{panel_index:03}.jpg")
            img.save(out, "JPEG")
            print(f"  {filename} → {panel_index:03}.jpg (no split)")
            panel_index += 1
            continue

        for j in range(len(cuts) - 1):
            y1, y2 = cuts[j], cuts[j + 1]
            panel = img.crop((0, y1, w, y2))
            out = os.path.join(panels_folder, f"{panel_index:03}.jpg")
            panel.save(out, "JPEG")
            print(f"  {filename} → {panel_index:03}.jpg (y={y1}-{y2}, h={y2-y1})")
            panel_index += 1

    print(f"Split complete: {panel_index - 1} panels → {panels_folder}")
    return panels_folder
