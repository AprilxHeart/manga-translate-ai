# Manga Translation Pipeline — Refactor Spec

## Goal
End-to-end manga/comic translation pipeline:
**Scraper → Panel Split → Text Detection → OCR → Translation → Inpainting → Typesetting → Output**

---

## Current Stack (to replace)
| Component | Current | Replace With |
|---|---|---|
| OCR | pytesseract | PaddleOCR |
| Text Detection | heuristic threshold + morphology | DBNet via PaddleOCR |
| Translation | GoogleTranslator | OpenAI / Claude API |
| Text Removal | white ellipse draw | OpenCV inpaint (Telea) |
| Scraper | basic Playwright | async + retry + lazy-load |

---

## Module Structure
```
/project
  /scraper        — Playwright scraper (async, retry, lazy-load)
  /ocr            — PaddleOCR wrapper (detect + recognize)
  /translate      — LLM translation (OpenAI/Claude, batch)
  /inpaint        — Text removal via OpenCV inpaint
  /render         — Thai typesetting (LINE Seed Sans, auto-wrap, center)
  /pipeline       — Orchestrator that wires all modules
  main.py         — CLI entry point
  requirements.txt
```

---

## Tasks

### TASK 1 — Project Scaffold
- [ ] Create folder structure: scraper/, ocr/, translate/, inpaint/, render/, pipeline/
- [ ] Add `__init__.py` to each module
- [ ] Create `config.py` at root for shared constants (paths, API keys, thresholds)
- [ ] Create `requirements.txt`

### TASK 2 — Scraper (`scraper/scraper.py`)
- [ ] Async Playwright scraper
- [ ] Support `data-src` lazy-loaded images
- [ ] Retry mechanism: 3 attempts per image with exponential backoff
- [ ] Timeout handling (30s per page, 10s per image)
- [ ] Parallel image download (asyncio + aiohttp or Playwright fetch)
- [ ] Filter images < 400px
- [ ] Convert webp → jpg
- [ ] Save context.json with metadata

### TASK 3 — Panel Splitter (`scraper/panel_splitter.py`)
- [ ] Keep white-gap method (current logic, cleaned up)
- [ ] Add fallback: edge detection (Canny) if no white gaps found
- [ ] Return list of panel paths

### TASK 4 — OCR (`ocr/ocr_engine.py`)
- [ ] Initialize PaddleOCR once (avoid reloading)
- [ ] Support `lang='en'` and `lang='japan'`
- [ ] Return list of `{"text": str, "box": [x,y,w,h], "confidence": float}`
- [ ] Group nearby boxes into logical bubbles (`ocr/bubble_grouper.py`)
  - Cluster boxes by proximity (IoU or distance threshold)
  - Return merged bubble regions with all contained text

### TASK 5 — Translation (`translate/translator.py`)
- [ ] LLM client supporting OpenAI (`gpt-4o-mini`) and Anthropic (`claude-haiku`)
- [ ] Configurable via `TRANSLATOR_BACKEND` env var
- [ ] Prompt: *"Translate the following manga dialogue into natural Thai. Keep tone, emotion, and casual speech style."*
- [ ] Batch translation: send multiple bubbles in one API call
- [ ] Cache results in memory (dict keyed by source text)
- [ ] Fallback: if API fails, return original text

### TASK 6 — Inpainting (`inpaint/inpainter.py`)
- [ ] Build text mask from OCR bounding boxes (dilate slightly)
- [ ] Apply `cv2.inpaint` with TELEA method
- [ ] Return inpainted image (numpy array or PIL)

### TASK 7 — Typesetting (`render/typesetter.py`)
- [ ] Load LINE Seed Sans TH font (with fallback chain)
- [ ] `render_bubble(img, bubble_box, text, font_path)`:
  - Auto-wrap text to fit bubble width
  - Shrink font size until text fits (min 10px)
  - Center horizontally + vertically inside bubble
  - Support multi-line
- [ ] Return modified PIL image

### TASK 8 — Pipeline Orchestrator (`pipeline/pipeline.py`)
- [ ] `run_chapter(chapter_folder)` function
- [ ] Steps: load panels → OCR → group bubbles → translate (batch) → inpaint → typeset → save
- [ ] Save translated images to `/translated`
- [ ] Append to `context.json`: page_index, panel_index, bubble_index, original_text, translated_text
- [ ] Write `translate.txt` log

### TASK 9 — CLI (`main.py`)
- [ ] `python main.py scrape --url <url>` — scrape chapter
- [ ] `python main.py translate --folder <path>` — translate existing chapter
- [ ] `python main.py run --url <url>` — scrape + translate in one shot
- [ ] `--backend openai|claude` flag
- [ ] `--lang en|ja` OCR language flag

### TASK 10 — Output Structure
```
/output/{manga}/{chapter}/
  /images       — raw downloaded pages
  /panels       — split panels
  /translated   — final output images
  context.json  — metadata + translation log
  translate.txt — human-readable log
```

---

## Config (`config.py`)
```python
FONT_PATH = "font/LINE_Seed_Sans_TH_V1.003/Desktop/TTF/LINESeedSansTH_Rg.ttf"
FALLBACK_FONTS = [...]
MIN_IMAGE_SIZE = 400
MIN_BUBBLE_AREA = 2000
MIN_TEXT_LEN = 3
OCR_LANG = "en"
TRANSLATOR_BACKEND = "openai"   # or "claude"
OPENAI_MODEL = "gpt-4o-mini"
CLAUDE_MODEL = "claude-haiku-4-5"
OUTPUT_DIR = "downloads"
INPAINT_DILATE_PX = 4
```

---

## Constraints
- No over-engineering — each module does one thing
- PaddleOCR initialized once per process (singleton)
- Translation batched to minimize API calls
- Comments only where logic is non-obvious
- All modules independently importable and testable

---

## Implementation Order
1. TASK 1 (scaffold + config + requirements)
2. TASK 4 (OCR — core dependency)
3. TASK 6 (Inpaint)
4. TASK 7 (Typesetting)
5. TASK 5 (Translation)
6. TASK 3 (Panel splitter)
7. TASK 2 (Scraper)
8. TASK 8 (Pipeline)
9. TASK 9 (CLI)
