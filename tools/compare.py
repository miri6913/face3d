"""Build outputs/compare/grid.png and timing.md from every method's outputs.

Grid: one row per image, one block per method (input overlay, front, 45 degrees, profile).
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

CELL, HEADER, LABEL = 300, 28, 150
SKIP = {"compare"}


def collect(outputs):
    """Returns (methods, images, {(method, image): meta})."""
    metas = {}
    for path in sorted(Path(outputs).glob("*/*/meta.json")):
        method, image = path.parent.parent.name, path.parent.name
        if method not in SKIP:
            metas[(method, image)] = json.loads(path.read_text())
    methods = sorted({m for m, _ in metas})
    images = sorted({i for _, i in metas})
    return methods, images, metas


def timing_table(methods, images, metas):
    def cell(method, image):
        meta = metas.get((method, image))
        if meta is None:
            return "-"
        if meta["status"] != "ok":
            return "failed"
        return f"{meta['runtime_s']:.2f} ({meta['device']})"

    def mean(method):
        times = [metas[(method, i)]["runtime_s"] for i in images
                 if metas.get((method, i), {}).get("status") == "ok"]
        return f"{sum(times) / len(times):.2f}" if times else "-"

    rows = [["image (seconds)"] + methods, ["---"] * (len(methods) + 1)]
    rows += [[image] + [cell(m, image) for m in methods] for image in images]
    rows.append(["mean"] + [mean(m) for m in methods])
    return "\n".join("| " + " | ".join(row) + " |" for row in rows) + "\n"


def fit(image, width, height):
    image = image.convert("RGB")
    image.thumbnail((width, height))
    return image


def build_grid(outputs, methods, images):
    outputs = Path(outputs)
    block = 4 * CELL
    grid = Image.new("RGB", (LABEL + len(methods) * block, HEADER + len(images) * CELL), "white")
    draw = ImageDraw.Draw(grid)
    for column, method in enumerate(methods):
        x = LABEL + column * block
        draw.text((x + 8, 8), f"{method}:  overlay | front | 45 deg | profile", fill="black")
        draw.line([(x, 0), (x, grid.height)], fill=(180, 180, 180))
    for row, image in enumerate(images):
        y = HEADER + row * CELL
        draw.text((8, y + CELL // 2), image, fill="black")
        draw.line([(0, y), (grid.width, y)], fill=(180, 180, 180))
        for column, method in enumerate(methods):
            x = LABEL + column * block
            folder = outputs / method / image
            missing = []
            if (folder / "preview.png").exists():
                overlay = fit(Image.open(folder / "preview.png"), CELL, CELL)
                grid.paste(overlay, (x + (CELL - overlay.width) // 2, y + (CELL - overlay.height) // 2))
            else:
                missing.append(0)
            if (folder / "views.png").exists():
                views = fit(Image.open(folder / "views.png"), 3 * CELL, CELL)
                grid.paste(views, (x + CELL, y))
            else:
                missing.append(1)
            for slot in missing:
                draw.text((x + slot * CELL + 20, y + CELL // 2), "no output", fill=(190, 0, 0))
    return grid


if __name__ == "__main__":
    outputs = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    methods, images, metas = collect(outputs)
    if not methods:
        sys.exit(f"No outputs found under {outputs}")
    target = outputs / "compare"
    target.mkdir(parents=True, exist_ok=True)
    build_grid(outputs, methods, images).save(target / "grid.png")
    table = timing_table(methods, images, metas)
    (target / "timing.md").write_text(table)
    print(table)
    print(f"wrote {target / 'grid.png'} and {target / 'timing.md'}")
