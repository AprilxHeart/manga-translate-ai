"""
Inpainter — removes text from manga panels using OpenCV inpainting.
Builds a text-specific mask using thresholding within OCR bounding boxes,
then applies TELEA inpaint. Falls back to full-box mask if threshold fails.
"""
from __future__ import annotations
import cv2
import numpy as np
from PIL import Image
from config import INPAINT_DILATE_PX, INPAINT_RADIUS


def _text_mask_from_boxes(
    img_bgr: np.ndarray,
    boxes: list[list[int]],
    dilate_px: int,
) -> np.ndarray:
    """
    Create a binary mask (255 = text pixels) by thresholding inside each box.
    This targets actual text strokes rather than the entire bounding box,
    preserving more of the original artwork.
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mask = np.zeros((h, w), dtype=np.uint8)

    for bx, by, bw, bh in boxes:
        x1, y1 = max(0, bx), max(0, by)
        x2, y2 = min(w, bx + bw), min(h, by + bh)
        if x2 <= x1 or y2 <= y1:
            continue

        roi = gray[y1:y2, x1:x2]
        mean_val = roi.mean()

        # Determine if text is dark-on-light or light-on-dark
        if mean_val > 127:
            # dark text on light background — threshold to find dark pixels
            _, roi_mask = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        else:
            # light text on dark background — threshold to find bright pixels
            _, roi_mask = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # If Otsu produced almost nothing or almost everything, fall back to full box
        fill_ratio = roi_mask.sum() / 255 / (roi_mask.shape[0] * roi_mask.shape[1])
        if fill_ratio < 0.03 or fill_ratio > 0.85:
            mask[y1:y2, x1:x2] = 255
        else:
            mask[y1:y2, x1:x2] = roi_mask

    # Dilate to cover anti-aliased edges
    if dilate_px > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (dilate_px * 2 + 1, dilate_px * 2 + 1),
        )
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
    mask = _text_mask_from_boxes(img_bgr, boxes, INPAINT_DILATE_PX)

    result = cv2.inpaint(img_bgr, mask, INPAINT_RADIUS, cv2.INPAINT_TELEA)
    return Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
