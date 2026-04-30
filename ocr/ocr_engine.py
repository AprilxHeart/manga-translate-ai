"""
OCR Engine — PaddleOCR wrapper.
Singleton pattern: model loaded once per language.
Returns list of {"text", "box": [x,y,w,h], "confidence"} per image.

Supports both PaddleOCR 2.x and 3.x APIs automatically.
"""
from __future__ import annotations
import numpy as np
from typing import Optional
from config import OCR_LANG, OCR_CONFIDENCE_THRESHOLD

# keyed by lang so we can support switching languages
_paddle_instances: dict[str, object] = {}
_paddle_version: int = 0


def _get_paddle(lang: str = OCR_LANG):
    global _paddle_version
    if lang in _paddle_instances:
        return _paddle_instances[lang]

    from paddleocr import PaddleOCR
    import paddleocr as _poc
    version_str = getattr(_poc, "__version__", "2.0.0")
    _paddle_version = int(version_str.split(".")[0])

    if _paddle_version >= 3:
        instance = PaddleOCR(lang=lang)
    else:
        instance = PaddleOCR(use_angle_cls=True, lang=lang)

    _paddle_instances[lang] = instance
    return instance


def detect_text(image_path: str, lang: str = OCR_LANG) -> list[dict]:
    """
    Run PaddleOCR on image_path.
    Returns list of:
      {"text": str, "box": [x, y, w, h], "confidence": float}
    Boxes are in (x, y, w, h) format relative to image top-left.
    """
    ocr = _get_paddle(lang)
    detections = []

    if _paddle_version >= 3:
        # v3 API: predict() returns a list of Result objects
        results = ocr.predict(image_path)
        if not results:
            return detections
        for res in results:
            rec_texts = res.get("rec_texts", [])
            rec_scores = res.get("rec_scores", [])
            rec_boxes = res.get("rec_boxes", [])
            rec_polys = res.get("rec_polys", rec_boxes)

            for text, confidence, quad in zip(rec_texts, rec_scores, rec_polys):
                if confidence < OCR_CONFIDENCE_THRESHOLD:
                    continue
                if not text.strip():
                    continue

                quad = np.array(quad)
                xs = quad[:, 0].tolist()
                ys = quad[:, 1].tolist()
                x = int(min(xs))
                y = int(min(ys))
                w = int(max(xs) - x)
                h = int(max(ys) - y)

                detections.append({
                    "text": text.strip(),
                    "box": [x, y, w, h],
                    "confidence": float(confidence),
                })
    else:
        # v2 API
        result = ocr.ocr(image_path, cls=True)
        if not result or not result[0]:
            return detections

        for line in result[0]:
            quad, (text, confidence) = line
            if confidence < OCR_CONFIDENCE_THRESHOLD:
                continue
            if not text.strip():
                continue

            xs = [p[0] for p in quad]
            ys = [p[1] for p in quad]
            x = int(min(xs))
            y = int(min(ys))
            w = int(max(xs) - x)
            h = int(max(ys) - y)

            detections.append({
                "text": text.strip(),
                "box": [x, y, w, h],
                "confidence": float(confidence),
            })

    return detections
