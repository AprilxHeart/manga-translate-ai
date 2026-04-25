# Manga Translate AI

Automated manga translation pipeline — scrape → split panels → OCR → translate → inpaint → typeset → output.

Translates English manga to Thai (แปลมังงะอังกฤษเป็นภาษาไทย) using PaddleOCR + Argostranslate (offline, free) or OpenAI/Claude API.

---

## Features

- **Scraper** — Playwright-based with stealth, lazy-load support, retry, and parallel downloads
- **Panel Splitter** — Splits long webtoon pages into individual panels via white-gap detection
- **OCR** — PaddleOCR (PP-OCRv5) for text detection and recognition
- **Translation** — 3 backends: Argostranslate (free/offline), OpenAI, or Anthropic Claude
- **Inpainting** — Removes original text using OpenCV TELEA inpainting
- **Typesetting** — Renders Thai text with LINE Seed Sans TH font, auto-wrap and auto-resize

---

## Output Structure

```
downloads/{manga-title}/chapter_{n}/
  images/       — raw downloaded pages
  panels/       — split panels
  translated/   — final output with Thai text
  context.json  — metadata + translation log
  translate.txt — human-readable translation log
```

---

## Requirements

- Python 3.10+
- [Playwright](https://playwright.dev/python/) (Chromium)
- [LINE Seed Sans TH font](https://seed.line.me/) — place in `font/` directory

Install dependencies:

```bash
pip install -r requirements.txt
playwright install chromium
```

For GPU acceleration, replace `paddlepaddle` with `paddlepaddle-gpu`.

> **Note:** This project was developed and tested with `paddlepaddle==3.0.0` and `paddleocr==3.5.0` on Python 3.12 / Windows.

---

## Setup

Copy `.env.example` to `.env` and fill in your API keys (only needed for OpenAI/Claude backends):

```bash
cp .env.example .env
```

```env
TRANSLATOR_BACKEND=argos   # argos | openai | claude
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
```

---

## Usage

### Scrape + Translate in one shot
```bash
python main.py run --url https://example.com/manga/title/chapter-1/
```

### Scrape only
```bash
python main.py scrape --url https://example.com/manga/title/chapter-1/
```

### Translate an already-scraped chapter
```bash
python main.py translate --folder downloads/manga-title/chapter_1
```

### Options
| Flag | Default | Description |
|------|---------|-------------|
| `--backend` | `argos` | Translation backend: `argos`, `openai`, `claude` |
| `--lang` | `en` | OCR language: `en`, `japan` |

---

## Translation Backends

| Backend | Cost | Quality | Requires |
|---------|------|---------|----------|
| `argos` | Free / Offline | Good | — |
| `openai` | API cost | Better | `OPENAI_API_KEY` |
| `claude` | API cost | Better | `ANTHROPIC_API_KEY` |

---

## Font Setup

Download [LINE Seed Sans TH](https://seed.line.me/) and place the TTF files under:

```
font/LINE_Seed_Sans_TH_V1.003/Desktop/TTF/
```

Fallback fonts (NotoSansThai, Arial) are used automatically if the primary font is not found.

---

## License

MIT
