"""
Manga Translation Pipeline — CLI entry point.

Usage:
  python main.py scrape   --url <chapter_url>
  python main.py translate --folder <chapter_folder> [--backend openai|claude] [--lang en|ja]
  python main.py run       --url <chapter_url>       [--backend openai|claude] [--lang en|ja]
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

    args = parser.parse_args()

    if args.command == "scrape":
        cmd_scrape(args)
    elif args.command == "translate":
        cmd_translate(args)
    elif args.command == "run":
        cmd_run(args)


if __name__ == "__main__":
    main()
