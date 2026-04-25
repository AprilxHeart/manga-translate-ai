"""
Bubble Grouper — clusters nearby OCR text boxes into logical speech bubbles.
Uses a simple proximity-based union-find approach.
"""
from __future__ import annotations
from config import BUBBLE_GROUP_DISTANCE


def _expand(box: list[int], margin: int) -> tuple[int, int, int, int]:
    x, y, w, h = box
    return x - margin, y - margin, x + w + margin, y + h + margin


def _overlaps(a: list[int], b: list[int], margin: int) -> bool:
    ax1, ay1, ax2, ay2 = _expand(a, margin)
    bx1, by1, bx2, by2 = _expand(b, margin)
    return ax1 < bx2 and ax2 > bx1 and ay1 < by2 and ay2 > by1


def group_detections(detections: list[dict], distance: int = BUBBLE_GROUP_DISTANCE) -> list[dict]:
    """
    Merge overlapping/nearby text boxes into bubble groups.

    Input:  list of {"text", "box": [x,y,w,h], "confidence"}
    Output: list of {"text": str (joined), "box": [x,y,w,h] (merged), "lines": [...original dicts]}
    """
    if not detections:
        return []

    n = len(detections)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(i)] = find(j)

    for i in range(n):
        for j in range(i + 1, n):
            if _overlaps(detections[i]["box"], detections[j]["box"], distance):
                union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        root = find(i)
        groups.setdefault(root, []).append(i)

    bubbles = []
    for indices in groups.values():
        lines = [detections[i] for i in sorted(indices, key=lambda k: detections[k]["box"][1])]
        all_text = " ".join(d["text"] for d in lines)

        xs = [d["box"][0] for d in lines]
        ys = [d["box"][1] for d in lines]
        x2s = [d["box"][0] + d["box"][2] for d in lines]
        y2s = [d["box"][1] + d["box"][3] for d in lines]

        bx = min(xs)
        by = min(ys)
        bw = max(x2s) - bx
        bh = max(y2s) - by

        bubbles.append({
            "text": all_text,
            "box": [bx, by, bw, bh],
            "lines": lines,
        })

    # sort top-to-bottom, left-to-right
    bubbles.sort(key=lambda b: (b["box"][1], b["box"][0]))
    return bubbles
