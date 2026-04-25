"""
Typesetter — renders translated Thai text inside detected bubble regions.
Auto-wraps, auto-shrinks font, centers horizontally and vertically.
"""
from __future__ import annotations
from PIL import Image, ImageDraw, ImageFont
from config import FONT_PATH, FALLBACK_FONTS, FONT_SIZE_DEFAULT, FONT_SIZE_MIN, LINE_SPACING

_font_cache: dict[int, ImageFont.FreeTypeFont] = {}


def load_font(size: int = FONT_SIZE_DEFAULT) -> ImageFont.FreeTypeFont:
    if size in _font_cache:
        return _font_cache[size]
    for path in [FONT_PATH] + FALLBACK_FONTS:
        try:
            font = ImageFont.truetype(path, size)
            _font_cache[size] = font
            return font
        except Exception:
            continue
    font = ImageFont.load_default()
    _font_cache[size] = font
    return font


def _text_size(text: str, font: ImageFont.FreeTypeFont) -> tuple[int, int]:
    dummy = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    bbox = dummy.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def _wrap(text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    """Word-wrap text to fit within max_width pixels."""
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if _text_size(candidate, font)[0] <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [text]


def _layout(text: str, font: ImageFont.FreeTypeFont, max_width: int) -> tuple[list[str], int, int]:
    """Returns (lines, line_height, total_height)."""
    lines = _wrap(text, font, max_width)
    _, lh = _text_size("Agj|ฟ", font)
    line_h = lh + LINE_SPACING
    total_h = line_h * len(lines) - LINE_SPACING
    return lines, line_h, total_h


def render_bubble(
    img_pil: Image.Image,
    box: list[int],
    text: str,
    font_size: int = FONT_SIZE_DEFAULT,
) -> Image.Image:
    """
    Draw translated text centered inside the bubble box.
    Shrinks font until text fits. Does NOT redraw the bubble background —
    inpainting should have already cleared the original text.

    Args:
        img_pil:   PIL image to draw on (modified in-place copy)
        box:       [x, y, w, h] of the bubble region
        text:      translated text to render
        font_size: starting font size

    Returns:
        Modified PIL image
    """
    img = img_pil.copy()
    draw = ImageDraw.Draw(img)

    x, y, w, h = box
    pad = max(8, int(min(w, h) * 0.08))
    tx, ty = x + pad, y + pad
    tw, th = w - pad * 2, h - pad * 2

    if tw <= 0 or th <= 0:
        return img

    size = font_size
    font = load_font(size)
    lines, line_h, total_h = _layout(text, font, tw)

    while total_h > th and size > FONT_SIZE_MIN:
        size -= 1
        font = load_font(size)
        lines, line_h, total_h = _layout(text, font, tw)

    # vertical center
    text_y = ty + (th - total_h) // 2

    for line in lines:
        line_w, _ = _text_size(line, font)
        text_x = tx + (tw - line_w) // 2
        draw.text((text_x, text_y), line, font=font, fill="black")
        text_y += line_h

    return img
