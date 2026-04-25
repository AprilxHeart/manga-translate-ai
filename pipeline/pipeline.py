"""
Pipeline Orchestrator — wires OCR → group → translate → inpaint → typeset → save.
Entry point: run_chapter(chapter_folder, ocr_lang, backend)
"""
from __future__ import annotations
import os
import json
from PIL import Image
from tqdm import tqdm

from ocr.ocr_engine import detect_text
from ocr.bubble_grouper import group_detections
from translate.translator import translate_batch
from inpaint.inpainter import inpaint_image
from render.typesetter import render_bubble
from config import MIN_TEXT_LEN, TRANSLATOR_BACKEND, OCR_LANG


def _get_panels_dir(chapter_folder: str) -> str:
    for sub in ("panels", "images"):
        path = os.path.join(chapter_folder, sub)
        if os.path.isdir(path):
            return path
    return chapter_folder


def _load_context(chapter_folder: str) -> dict:
    path = os.path.join(chapter_folder, "context.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_context(chapter_folder: str, data: dict) -> None:
    path = os.path.join(chapter_folder, "context.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _write_log(chapter_folder: str, log: list[dict]) -> None:
    path = os.path.join(chapter_folder, "translate.txt")
    with open(path, "w", encoding="utf-8") as f:
        for i, entry in enumerate(log, 1):
            f.write(f"[{i}] {entry['file']} | panel {entry['panel_index']} | bubble {entry['bubble_index']}\n")
            f.write(f"  EN: {entry['original']}\n")
            f.write(f"  TH: {entry['translated']}\n\n")
    print(f"Saved log: {path}")


def run_chapter(
    chapter_folder: str,
    ocr_lang: str = OCR_LANG,
    backend: str = TRANSLATOR_BACKEND,
) -> None:
    """
    Full pipeline for a single chapter folder.
    Reads from panels/ (or images/ fallback), writes to translated/.
    """
    panels_dir = _get_panels_dir(chapter_folder)
    translated_dir = os.path.join(chapter_folder, "translated")
    os.makedirs(translated_dir, exist_ok=True)

    files = sorted(
        f for f in os.listdir(panels_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    if not files:
        print("No panel images found.")
        return

    context = _load_context(chapter_folder)
    context.setdefault("translations", [])
    log: list[dict] = []

    print(f"\nProcessing {len(files)} panels from: {panels_dir}")

    for panel_index, filename in enumerate(tqdm(files, desc="Panels"), start=1):
        src_path = os.path.join(panels_dir, filename)
        dst_path = os.path.join(translated_dir, filename)

        # ── OCR ──────────────────────────────────────────────────────────────
        detections = detect_text(src_path, lang=ocr_lang)
        if not detections:
            # no text — copy as-is
            Image.open(src_path).save(dst_path)
            continue

        # ── Group into bubbles ────────────────────────────────────────────────
        bubbles = group_detections(detections)

        # filter bubbles with too little text
        bubbles = [b for b in bubbles if len(b["text"].strip()) >= MIN_TEXT_LEN]
        if not bubbles:
            Image.open(src_path).save(dst_path)
            continue

        # ── Batch translate ───────────────────────────────────────────────────
        originals = [b["text"] for b in bubbles]
        translated_texts = translate_batch(originals, backend=backend)

        # ── Inpaint all text boxes ────────────────────────────────────────────
        img_pil = Image.open(src_path).convert("RGB")
        all_boxes = [line["box"] for b in bubbles for line in b["lines"]]
        img_pil = inpaint_image(img_pil, all_boxes)

        # ── Typeset each bubble ───────────────────────────────────────────────
        for bubble_index, (bubble, translated) in enumerate(
            zip(bubbles, translated_texts), start=1
        ):
            img_pil = render_bubble(img_pil, bubble["box"], translated)

            entry = {
                "file": filename,
                "panel_index": panel_index,
                "bubble_index": bubble_index,
                "original": bubble["text"],
                "translated": translated,
            }
            log.append(entry)
            context["translations"].append(entry)

            print(f"  [{panel_index}:{bubble_index}] {bubble['text'][:35]} → {translated[:35]}")

        img_pil.save(dst_path)

    _save_context(chapter_folder, context)
    _write_log(chapter_folder, log)
    print(f"\nDone! Translated images → {translated_dir}")
