"""
Typesetter — renders translated Thai text inside detected bubble regions.
Auto-wraps (supports Thai via character-level wrap), auto-shrinks font,
centers horizontally and vertically, draws white background behind text
and optional outline for readability.
"""
from __future__ import annotations
from PIL import Image, ImageDraw, ImageFont
from config import FONT_PATH, FALLBACK_FONTS, FONT_SIZE_DEFAULT, FONT_SIZE_MIN, LINE_SPACING

_font_cache: dict[int, ImageFont.FreeTypeFont] = {}

# Thai character classes for line-break rules
_THAI_LEADING = set("กขฃคฅฆงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮ"
                     "เแโใไ")
_THAI_FOLLOWING = set("ะาำิีึืุูัํ็่้๊๋์ฺ")  # vowels/tonemarks that must stay with prev char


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


def _is_thai(ch: str) -> bool:
    return "\u0e00" <= ch <= "\u0e7f"


def _wrap(text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    """
    Word-wrap text to fit within max_width pixels.
    Uses space-based splitting for Latin text and character-level
    splitting for Thai (respecting vowel/tonemark clusters).
    """
    # If it fits in one line, done
    if _text_size(text, font)[0] <= max_width:
        return [text]

    has_thai = any(_is_thai(ch) for ch in text)

    if not has_thai:
        # Latin: space-based wrap
        return _wrap_by_words(text, font, max_width)

    # Thai-aware character-level wrap
    lines: list[str] = []
    current = ""

    i = 0
    while i < len(text):
        ch = text[i]

        # grab the full cluster: base char + all following vowels/tonemarks
        cluster = ch
        j = i + 1
        while j < len(text) and text[j] in _THAI_FOLLOWING:
            cluster += text[j]
            j += 1

        test = current + cluster
        if _text_size(test, font)[0] <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = cluster

        i = j

    if current:
        lines.append(current)

    return lines or [text]


def _wrap_by_words(text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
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
    Draws a semi-transparent white background behind text for readability,
    then renders text with a thin white outline + black fill.

    Args:
        img_pil:   PIL image to draw on (returns a new copy)
        box:       [x, y, w, h] of the bubble region
        text:      translated text to render
        font_size: starting font size

    Returns:
        Modified PIL image
    """
    img = img_pil.copy()
    draw = ImageDraw.Draw(img)

    x, y, w, h = box
    pad = max(6, int(min(w, h) * 0.06))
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

    # Draw white background behind text area for readability
    text_y_start = ty + (th - total_h) // 2
    bg_pad = 3
    bg_y1 = max(y, text_y_start - bg_pad)
    bg_y2 = min(y + h, text_y_start + total_h + bg_pad)
    draw.rectangle([tx - bg_pad, bg_y1, tx + tw + bg_pad, bg_y2], fill="white")

    # Render text with outline for readability on any background
    text_y = text_y_start
    outline_width = max(1, size // 14)

    for line in lines:
        line_w, _ = _text_size(line, font)
        text_x = tx + (tw - line_w) // 2

        # white outline
        for dx in range(-outline_width, outline_width + 1):
            for dy in range(-outline_width, outline_width + 1):
                if dx == 0 and dy == 0:
                    continue
                draw.text((text_x + dx, text_y + dy), line, font=font, fill="white")

        # black fill
        draw.text((text_x, text_y), line, font=font, fill="black")
        text_y += line_h

    return img
