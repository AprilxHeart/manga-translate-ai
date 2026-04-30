"""
Manga Translation Pipeline — CLI entry point.

Usage:
  python main.py scrape    --url <chapter_url>
  python main.py translate --folder <chapter_folder> [--backend openai|claude] [--lang en|ja]
  python main.py run       --url <chapter_url>       [--backend openai|claude] [--lang en|ja]
  python main.py preview   --folder <chapter_folder> [--lang en|ja]
  python main.py resplit   --folder <chapter_folder>
"""
import argparse
import os
import sys
from dotenv import load_dotenv

load_dotenv()


def cmd_scrape(args):
    from scraper.scraper import scrape
    from scraper.panel_splitter import split_panels

    result = scrape(args.url)
    print("\nSplitting panels...")
    split_panels(result["image_path"])
    print(f"\nScrape complete → {result['base_path']}")


def cmd_translate(args):
    from pipeline.pipeline import run_chapter

    folder = args.folder.strip()
    if not os.path.isdir(folder):
        print(f"Error: folder not found: {folder}")
        sys.exit(1)

    run_chapter(folder, ocr_lang=args.lang, backend=args.backend)


def cmd_run(args):
    from scraper.scraper import scrape
    from scraper.panel_splitter import split_panels
    from pipeline.pipeline import run_chapter

    result = scrape(args.url)
    print("\nSplitting panels...")
    split_panels(result["image_path"])
    print("\nStarting translation pipeline...")
    run_chapter(result["base_path"], ocr_lang=args.lang, backend=args.backend)


def cmd_preview(args):
    """OCR only — detect text in all panels and dump to a txt file.
    No translation, no inpainting, no typesetting."""
    from ocr.ocr_engine import detect_text
    from ocr.bubble_grouper import group_detections
    from config import MIN_TEXT_LEN

    folder = args.folder.strip()
    if not os.path.isdir(folder):
        print(f"Error: folder not found: {folder}")
        sys.exit(1)

    # find panels dir
    for sub in ("panels", "images"):
        panels_dir = os.path.join(folder, sub)
        if os.path.isdir(panels_dir):
            break
    else:
        panels_dir = folder

    files = sorted(
        f for f in os.listdir(panels_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    if not files:
        print("No images found.")
        return

    output_path = os.path.join(folder, "preview_ocr.txt")
    total_bubbles = 0

    with open(output_path, "w", encoding="utf-8") as out:
        out.write(f"OCR Preview — {len(files)} panels\n")
        out.write(f"Source: {panels_dir}\n")
        out.write("=" * 60 + "\n\n")

        for i, filename in enumerate(files, 1):
            src = os.path.join(panels_dir, filename)
            detections = detect_text(src, lang=args.lang)

            if not detections:
                continue

            bubbles = group_detections(detections)
            bubbles = [b for b in bubbles if len(b["text"].strip()) >= MIN_TEXT_LEN]

            if not bubbles:
                continue

            out.write(f"--- Panel {i:03d}: {filename} ---\n")
            for j, bubble in enumerate(bubbles, 1):
                box = bubble["box"]
                out.write(f"  [{j}] ({box[0]},{box[1]} {box[2]}x{box[3]}) {bubble['text']}\n")
                total_bubbles += 1
            out.write("\n")

            # also print to console
            print(f"  Panel {i:03d}: {len(bubbles)} bubble(s)")
            for b in bubbles:
                print(f"    → {b['text'][:60]}")

    print(f"\nDone! {total_bubbles} text bubbles found across {len(files)} panels")
    print(f"Saved: {output_path}")


def cmd_resplit(args):
    """Re-split panels from existing images with updated splitter settings."""
    from scraper.panel_splitter import split_panels
    import shutil

    folder = args.folder.strip()
    if not os.path.isdir(folder):
        print(f"Error: folder not found: {folder}")
        sys.exit(1)

    images_dir = os.path.join(folder, "images")
    if not os.path.isdir(images_dir):
        print(f"Error: no images/ folder in {folder}")
        sys.exit(1)

    panels_dir = os.path.join(folder, "panels")
    if os.path.isdir(panels_dir):
        shutil.rmtree(panels_dir)
        print(f"Cleared old panels: {panels_dir}")

    split_panels(images_dir)


def main():
    parser = argparse.ArgumentParser(
        description="Manga Translation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # scrape
    p_scrape = sub.add_parser("scrape", help="Scrape a manga chapter")
    p_scrape.add_argument("--url", required=True, help="Chapter URL")

    # translate
    p_trans = sub.add_parser("translate", help="Translate an already-scraped chapter")
    p_trans.add_argument("--folder", required=True, help="Chapter folder path")
    p_trans.add_argument("--backend", default="argos", choices=["argos", "openai", "claude"])
    p_trans.add_argument("--lang", default="en", choices=["en", "japan"])

    # run (scrape + translate)
    p_run = sub.add_parser("run", help="Scrape and translate in one shot")
    p_run.add_argument("--url", required=True, help="Chapter URL")
    p_run.add_argument("--backend", default="argos", choices=["argos", "openai", "claude"])
    p_run.add_argument("--lang", default="en", choices=["en", "japan"])

    # preview (OCR only → txt)
    p_preview = sub.add_parser("preview", help="OCR only — dump detected text to txt")
    p_preview.add_argument("--folder", required=True, help="Chapter folder path")
    p_preview.add_argument("--lang", default="en", choices=["en", "japan"])

    # resplit (re-run panel splitter)
    p_resplit = sub.add_parser("resplit", help="Re-split panels from images")
    p_resplit.add_argument("--folder", required=True, help="Chapter folder path")

    args = parser.parse_args()

    if args.command == "scrape":
        cmd_scrape(args)
    elif args.command == "translate":
        cmd_translate(args)
    elif args.command == "run":
        cmd_run(args)
    elif args.command == "preview":
        cmd_preview(args)
    elif args.command == "resplit":
        cmd_resplit(args)


if __name__ == "__main__":
    main()
