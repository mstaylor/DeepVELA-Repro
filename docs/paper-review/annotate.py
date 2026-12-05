"""Writes the review annotations in annotations.json into a copy of the paper PDF and a matching review list.

    python docs/paper-review/annotate.py docs/paper-review/annotations.json

The PDF annotations are ordinary highlight, strikeout, underline, note, text box and file attachment comments,
so they can be edited, replied to or deleted in Acrobat, PDF-XChange or Edge.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pymupdf

COLORS = {"highlight": (1.0, 0.92, 0.3), "strikeout": (0.85, 0.1, 0.1), "underline": (0.1, 0.35, 0.85)}
BOX_FILL, BOX_TEXT = (1.0, 1.0, 0.88), (0.6, 0.0, 0.0)
SEVERITY_ORDER = ("Overall", "Must fix", "Should fix", "Proposed addition", "Minor")
MARGIN_INSET, ICON_SIZE = 14, 18


class AnchorNotFound(Exception):
    pass


def locate(page: pymupdf.Page, anchor: str, occurrence: int) -> list:
    quads = page.search_for(anchor, quads=True)
    if not quads:
        raise AnchorNotFound(f"page {page.number + 1} has no text '{anchor}'")
    return quads[occurrence - 1:occurrence] if occurrence <= len(quads) else quads[-1:]


def margin_point(page: pymupdf.Page, quad: pymupdf.Quad) -> pymupdf.Point:
    left_column = quad.rect.x0 < page.rect.width / 2
    return pymupdf.Point(MARGIN_INSET if left_column else page.rect.width - MARGIN_INSET - ICON_SIZE, quad.rect.y0)


def label(item: dict) -> str:
    return f"{item['severity']}. {item['comment']}"


def add(page: pymupdf.Page, item: dict, author: str) -> None:
    kind = item["kind"]
    if kind == "box":
        annot = page.add_freetext_annot(pymupdf.Rect(item["rect"]), label(item), fontsize=7.5,
                                        text_color=BOX_TEXT, fill_color=BOX_FILL, border_width=0.6)
    else:
        quads = locate(page, item["anchor"], item.get("occurrence", 1))
        if kind == "highlight":
            annot = page.add_highlight_annot(quads)
        elif kind == "strikeout":
            annot = page.add_strikeout_annot(quads)
        elif kind == "underline":
            annot = page.add_underline_annot(quads)
        elif kind == "note":
            annot = page.add_text_annot(margin_point(page, quads[0]), label(item), icon="Comment")
        elif kind == "attach":
            source = Path(item["attach"])
            annot = page.add_file_annot(margin_point(page, quads[0]), source.read_bytes(), source.name,
                                        desc=label(item), icon="Paperclip")
        else:
            raise ValueError(f"unknown annotation kind '{kind}'")
        if kind in COLORS:
            annot.set_colors(stroke=COLORS[kind])
    annot.set_info(title=author, subject=item["severity"], content=label(item))
    annot.update()


def review_list(items: list[dict]) -> str:
    rows = sorted(items, key=lambda item: (SEVERITY_ORDER.index(item["severity"]), item["page"]))
    lines = ["# DeepVELA CCGrid paper review", "",
             "Generated from annotations.json by annotate.py. Edit annotations.json and rerun to regenerate both files.",
             "", "| Page | Severity | Type | Text | Comment |", "|---|---|---|---|---|"]
    for item in rows:
        anchor = item.get("anchor", "").replace("|", "/")
        lines.append(f"| {item['page']} | {item['severity']} | {item['kind']} | {anchor} | "
                     f"{item['comment'].replace('|', '/')} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("annotations", type=Path)
    args = parser.parse_args()
    spec = json.loads(args.annotations.read_text())
    folder = args.annotations.parent
    document = pymupdf.open(spec["source"])
    missing = []
    for item in spec["annotations"]:
        try:
            add(document[item["page"] - 1], item, spec["author"])
        except AnchorNotFound as error:
            missing.append(str(error))
    output = folder / spec["output"]
    document.save(output, garbage=3, deflate=True)
    (folder / "review.md").write_text(review_list(spec["annotations"]))
    print(output)
    for message in missing:
        print("not placed", message)


if __name__ == "__main__":
    main()