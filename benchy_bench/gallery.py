"""Tile every model's Benchy from one edition into a single picture.

The real 3DBenchy comes first, then the models from best to worst, each
shown from the same viewpoint by the same renderer.

Usage:
    python -m benchy_bench.gallery --edition 2026-11-30
"""

import argparse
import json
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from benchy_bench.rendering import render_views
from benchy_bench.scoring import REF_PATH

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / 'runs'
FONT_PATH = '/System/Library/Fonts/Supplemental/Arial.ttf'

COLUMNS = 3
TILE_SIZE = (440, 316)
LABEL_HEIGHT = 46
GAP = 10
# The bow-and-port view inside a four-view render, minus its caption.
VIEW_BOX = (2, 24, 698, 523)
PAPER = '#fcfcfb'
INK = '#0b0b0b'
MUTED = '#898781'
EMPTY = '#e1e0d9'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--edition', required=True)
    args = parser.parse_args()
    edition_dir = RUNS_DIR / args.edition
    path = build_gallery(edition_dir)
    print(f"Wrote {path}")


def build_gallery(edition_dir: Path) -> Path:
    tiles = [reference_tile()]
    for place, row in enumerate(ranked_results(edition_dir), start=1):
        picture = edition_dir / row['slug'] / 'submission.png'
        title = f"{place}. {row['label']}"
        if row.get('index') and picture.exists():
            tiles.append(tile(view_of(picture), title, f"{row['index']:.1f}"))
        else:
            tiles.append(tile(None, title, "0.0  (no mesh delivered)"))

    rows = -(-len(tiles) // COLUMNS)
    cell_w = TILE_SIZE[0] + GAP
    cell_h = TILE_SIZE[1] + LABEL_HEIGHT + GAP
    sheet = Image.new(
        'RGB',
        (COLUMNS * cell_w + GAP, rows * cell_h + GAP),
        PAPER
    )
    for number, picture in enumerate(tiles):
        corner = (
            GAP + (number % COLUMNS) * cell_w,
            GAP + (number // COLUMNS) * cell_h
        )
        sheet.paste(picture, corner)
    path = edition_dir / 'gallery.png'
    sheet.save(path)
    return path


def ranked_results(edition_dir: Path) -> list[dict]:
    rows = [
        json.loads(path.read_text())
        for path in edition_dir.glob('*/result.json')
    ]
    scored = [row for row in rows if row['status'] == 'scored']
    return sorted(scored, key=lambda row: -(row['index'] or 0.0))


def reference_tile() -> Image.Image:
    with tempfile.TemporaryDirectory() as folder:
        picture = Path(folder) / 'reference.png'
        render_views(REF_PATH, picture)
        return tile(view_of(picture), "The real 3DBenchy", "100")


def view_of(picture: Path) -> Image.Image:
    with Image.open(picture) as image:
        return image.convert('RGB').crop(VIEW_BOX).resize(TILE_SIZE)


def tile(view: Image.Image | None, title: str, score: str) -> Image.Image:
    """One picture with its name and score underneath."""
    card = Image.new('RGB', (TILE_SIZE[0], TILE_SIZE[1] + LABEL_HEIGHT), PAPER)
    card.paste(view or Image.new('RGB', TILE_SIZE, EMPTY), (0, 0))
    pen = ImageDraw.Draw(card)
    pen.text((6, TILE_SIZE[1] + 4), title, fill=INK, font=font(17))
    pen.text((6, TILE_SIZE[1] + 25), f"Index {score}", fill=MUTED, font=font(14))
    return card


def font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except OSError:
        return ImageFont.load_default()


if __name__ == '__main__':
    main()
