import os

# --- Paths ---
OUTPUT_DIR = "downloads"
FONT_PATH = r"font/LINE_Seed_Sans_TH_V1.003/Desktop/TTF/LINESeedSansTH_Rg.ttf"
FALLBACK_FONTS = [
    r"font/NotoSansThai.ttf",
    r"font/LINE_Seed_Sans_TH_V1.003/Desktop/TTF/LINESeedSansTH_Bd.ttf",
    "C:/Windows/Fonts/arial.ttf",
]

# --- Image filters ---
MIN_IMAGE_SIZE = 400       # px — filter out thumbnails/icons
MIN_BUBBLE_AREA = 2000     # px² — ignore tiny detected regions
MIN_TEXT_LEN = 3           # chars — skip near-empty OCR results

# --- OCR ---
OCR_LANG = "en"            # "en" or "japan"
OCR_CONFIDENCE_THRESHOLD = 0.5

# --- Inpainting ---
INPAINT_DILATE_PX = 5      # expand text mask before inpainting
INPAINT_RADIUS = 3         # cv2.inpaint radius

# --- Translation ---
TRANSLATOR_BACKEND = os.getenv("TRANSLATOR_BACKEND", "argos")  # "argos" | "openai" | "claude"
ARGOS_FROM_LANG = "en"
ARGOS_TO_LANG = "th"
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-haiku-4-5")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# --- Typesetting ---
FONT_SIZE_DEFAULT = 26
FONT_SIZE_MIN = 10
LINE_SPACING = 4

# --- Scraper ---
SCRAPER_TIMEOUT_PAGE = 60000   # ms
SCRAPER_TIMEOUT_IMAGE = 10000  # ms
SCRAPER_RETRY_ATTEMPTS = 3
SCRAPER_RETRY_DELAY = 1.5      # seconds (base, exponential)

# --- Bubble grouping ---
BUBBLE_GROUP_DISTANCE = 40     # px — max gap to merge text boxes into one bubble
