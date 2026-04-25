"""
Scraper — async Playwright scraper with stealth, retry, lazy-load support,
parallel downloads, and image filtering.
"""
from __future__ import annotations
import asyncio
import os
import re
import time
import json
from urllib.parse import urljoin
from PIL import Image
from slugify import slugify
from config import (
    OUTPUT_DIR, MIN_IMAGE_SIZE,
    SCRAPER_TIMEOUT_PAGE, SCRAPER_TIMEOUT_IMAGE,
    SCRAPER_RETRY_ATTEMPTS, SCRAPER_RETRY_DELAY,
)


def _clean(text: str) -> str:
    return re.sub(r'[\\/*?:"<>|]', "", text).strip()


def _parse_url(url: str) -> tuple[str, str]:
    match = re.search(r'/manga/([^/]+)/chapter-(\d+)', url)
    if match:
        return _clean(match.group(1).replace("-", " ").title()), match.group(2)
    return "unknown", "unknown"


async def _scroll(page) -> None:
    for _ in range(12):
        await page.mouse.wheel(0, 3000)
        await page.wait_for_timeout(400)


async def _collect_urls(page, base_url: str) -> list[str]:
    """Collect image URLs including lazy-loaded data-src attributes."""
    imgs = await page.query_selector_all("img")
    urls = []
    for img in imgs:
        src = (
            await img.get_attribute("src")
            or await img.get_attribute("data-src")
            or await img.get_attribute("data-lazy-src")
            or ""
        )
        if not src or not any(ext in src.lower() for ext in [".jpg", ".jpeg", ".png", ".webp"]):
            continue
        try:
            w = int(await img.get_attribute("width") or 0)
            h = int(await img.get_attribute("height") or 0)
            if 0 < w < MIN_IMAGE_SIZE or 0 < h < MIN_IMAGE_SIZE:
                continue
        except (TypeError, ValueError):
            pass
        urls.append(urljoin(base_url, src))
    return list(dict.fromkeys(urls))


async def _download_one(url: str, path: str, page, referer: str) -> bool:
    """Download a single image with retry + exponential backoff."""
    for attempt in range(1, SCRAPER_RETRY_ATTEMPTS + 1):
        try:
            response = await page.request.get(
                url,
                headers={"Referer": referer},
                timeout=SCRAPER_TIMEOUT_IMAGE,
            )
            if response.status != 200:
                raise IOError(f"HTTP {response.status}")
            body = await response.body()
            with open(path, "wb") as f:
                f.write(body)
            # validate size
            img_size = Image.open(path).size
            if img_size[0] < MIN_IMAGE_SIZE or img_size[1] < MIN_IMAGE_SIZE:
                os.remove(path)
                print(f"  Filtered (too small {img_size}): {os.path.basename(path)}")
                return False
            return True
        except Exception as e:
            if attempt < SCRAPER_RETRY_ATTEMPTS:
                wait = SCRAPER_RETRY_DELAY * (2 ** (attempt - 1))
                print(f"  Retry {attempt}/{SCRAPER_RETRY_ATTEMPTS} for {url}: {e} (wait {wait:.1f}s)")
                await asyncio.sleep(wait)
            else:
                print(f"  Failed after {SCRAPER_RETRY_ATTEMPTS} attempts: {url}: {e}")
    return False


async def _download_all(urls: list[str], folder: str, page, referer: str) -> list[str]:
    os.makedirs(folder, exist_ok=True)
    saved = []

    # semaphore to limit concurrent downloads
    sem = asyncio.Semaphore(4)

    async def fetch(i: int, url: str):
        async with sem:
            ext = url.split(".")[-1].split("?")[0].lower()
            if ext not in ("jpg", "jpeg", "png", "webp"):
                ext = "jpg"
            filename = f"{i + 1:03}.{ext}"
            path = os.path.join(folder, filename)
            ok = await _download_one(url, path, page, referer)
            if ok:
                print(f"  Downloaded: {filename}")
                saved.append(path)

    await asyncio.gather(*[fetch(i, url) for i, url in enumerate(urls)])
    return sorted(saved)


def _convert_webp(folder: str) -> None:
    for fn in os.listdir(folder):
        if fn.lower().endswith(".webp"):
            src = os.path.join(folder, fn)
            dst = os.path.join(folder, fn[:-5] + ".jpg")
            Image.open(src).convert("RGB").save(dst, "JPEG")
            os.remove(src)
            print(f"  Converted: {fn} → {os.path.basename(dst)}")


async def _scrape_async(url: str) -> dict:
    from playwright.async_api import async_playwright
    try:
        from playwright_stealth import stealth_async
        use_stealth = True
    except ImportError:
        use_stealth = False

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)
        context = await browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            )
        )
        page = await context.new_page()

        if use_stealth:
            await stealth_async(page)

        print("Opening page...")
        await page.goto(url, timeout=SCRAPER_TIMEOUT_PAGE)

        # Wait for Cloudflare challenge to pass (if any) — poll title with retries
        for _ in range(6):
            title_val = await page.title()
            if "just a moment" not in title_val.lower():
                break
            await page.wait_for_timeout(5000)

        await _scroll(page)

        title, chapter = _parse_url(url)
        print(f"Title: {title}  Chapter: {chapter}")

        safe_title = slugify(title)
        base_path = os.path.join(OUTPUT_DIR, safe_title, f"chapter_{chapter}")
        image_path = os.path.join(base_path, "images")

        print("Collecting image URLs...")
        image_urls = await _collect_urls(page, url)
        print(f"Found {len(image_urls)} images")

        saved = await _download_all(image_urls, image_path, page, url)
        _convert_webp(image_path)

        meta = {
            "title": title,
            "chapter": chapter,
            "source_url": url,
            "total_images": len(saved),
        }
        context_path = os.path.join(base_path, "context.json")
        existing = {}
        if os.path.exists(context_path):
            with open(context_path, encoding="utf-8") as f:
                existing = json.load(f)
        existing["meta"] = meta
        existing["images"] = saved
        with open(context_path, "w", encoding="utf-8") as f:
            json.dump(existing, f, ensure_ascii=False, indent=2)

        await context.close()
        await browser.close()

        return {"base_path": base_path, "image_path": image_path, "meta": meta}


def scrape(url: str) -> dict:
    """Synchronous entry point — runs the async scraper."""
    return asyncio.run(_scrape_async(url))
