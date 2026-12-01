"""Tile every model's Benchy from one edition into a single picture.

The real 3DBenchy comes first, then the models from best to worst, each
shown from the same viewpoint by the same renderer. A model with several
runs is shown by the run whose index is closest to its mean.

Usage:
    benchy-bench gallery --edition 2026-11-30
"""

import argparse
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from benchy_bench.config import edition_dir, require_runs, results_dir
from benchy_bench.rendering import render_views
from benchy_bench.report import load_episodes, run_dir_for, summarise
from benchy_bench.scoring import REF_PATH

# Arial on macOS; elsewhere Pillow's built-in font is used instead.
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


def main(argv: list[str] | None = None) -> None:
    """Tile every model's boat from an edition into one picture."""
    parser = argparse.ArgumentParser(
        prog='benchy-bench gallery',
        description=main.__doc__
    )
    parser.add_argument('--edition', required=True)
    args = parser.parse_args(argv)
    path = build_gallery(edition_dir(args.edition))
    print(f"Wrote {path}")


def build_gallery(folder: Path) -> Path:
    """Write an edition's `gallery.png` under `results/`; return its path.

    The pictures come from the edition's run files, so those must be
    present under `runs/`.
    """
    episodes = load_episodes(folder)
    require_runs(folder, episodes)
    tiles = [reference_tile()]
    models = summarise(episodes)
    for place, model in enumerate(models, start=1):
        tiles.append(model_tile(folder, place, model))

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
    out_folder = results_dir(folder.name)
    out_folder.mkdir(parents=True, exist_ok=True)
    path = out_folder / 'gallery.png'
    sheet.save(path)
    return path


def reference_tile() -> Image.Image:
    """The tile for the real 3DBenchy, drawn by the same renderer."""
    with tempfile.TemporaryDirectory() as scratch:
        picture = Path(scratch) / 'reference.png'
        render_views(REF_PATH, picture)
        return tile(view_of(picture), "The real 3DBenchy", "Index 100")


def model_tile(folder: Path, place: int, model: dict) -> Image.Image:
    """The tile for one model: its representative run and its score."""
    run_dir = run_dir_for(folder, model['slug'], model['representative_run'])
    picture = run_dir / 'submission.png'
    title = f"{place}. {model['label']}"
    view = view_of(picture) if picture.exists() else None
    return tile(view, title, score_text(model, shown=view is not None))


def score_text(model: dict, shown: bool) -> str:
    """The line under a model's name: its index, spread and run count."""
    text = f"Index {model['index']:.1f}"
    if model['index_std'] is not None:
        text += f" ±{model['index_std']:.1f} over {model['runs']} runs"
    if not shown:
        text += "  (no mesh delivered)"
    return text


def view_of(picture: Path) -> Image.Image:
    """Cut the bow-and-port view out of a four-view render."""
    with Image.open(picture) as image:
        return image.convert('RGB').crop(VIEW_BOX).resize(TILE_SIZE)


def tile(view: Image.Image | None, title: str, score: str) -> Image.Image:
    """One picture with its name and score underneath."""
    size = (TILE_SIZE[0], TILE_SIZE[1] + LABEL_HEIGHT)
    card = Image.new('RGB', size, PAPER)
    card.paste(view or Image.new('RGB', TILE_SIZE, EMPTY), (0, 0))
    pen = ImageDraw.Draw(card)
    pen.text((6, TILE_SIZE[1] + 4), title, fill=INK, font=font(17))
    pen.text((6, TILE_SIZE[1] + 25), score, fill=MUTED, font=font(14))
    return card


def font(size: int) -> ImageFont.ImageFont:
    """The label font at a given size, with a fallback off macOS."""
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except OSError:
        return ImageFont.load_default(size)


if __name__ == '__main__':
    main()
