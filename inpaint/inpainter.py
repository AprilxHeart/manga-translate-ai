"""
Inpainter — removes text from manga panels using OpenCV inpainting.
Builds a mask from OCR bounding boxes, dilates it, then applies TELEA inpaint.
"""
from __future__ import annotations
import cv2
import numpy as np
from PIL import Image
from config import INPAINT_DILATE_PX, INPAINT_RADIUS


def _boxes_to_mask(shape: tuple[int, int], boxes: list[list[int]], dilate_px: int) -> np.ndarray:
    """Create a binary mask (255 = text region) from a list of [x,y,w,h] boxes."""
    mask = np.zeros(shape[:2], dtype=np.uint8)
    for x, y, w, h in boxes:
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(shape[1], x + w), min(shape[0], y + h)
        mask[y1:y2, x1:x2] = 255

    if dilate_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1))
        mask = cv2.dilate(mask, kernel)

    return mask


def inpaint_image(img_pil: Image.Image, boxes: list[list[int]]) -> Image.Image:
    """
    Remove text regions from img_pil using OpenCV TELEA inpainting.

    Args:
        img_pil: source PIL image
        boxes:   list of [x, y, w, h] text bounding boxes

    Returns:
        PIL image with text regions inpainted
    """
    if not boxes:
        return img_pil

    img_bgr = cv2.cvtColor(np.array(img_pil.convert("RGB")), cv2.COLOR_RGB2BGR)
    mask = _boxes_to_mask(img_bgr.shape, boxes, INPAINT_DILATE_PX)

    result = cv2.inpaint(img_bgr, mask, INPAINT_RADIUS, cv2.INPAINT_TELEA)
    return Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
