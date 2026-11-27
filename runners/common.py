"""Shared runner contract. Runs on Python 3.8+ with numpy only.

Every runner writes outputs/<method>/<image>/ with mesh.obj, preview.png,
params.json and meta.json. Meshes are y-up with z toward the viewer.
params.json must hold "landmarks_68" (68x3, same frame as mesh.obj).
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
OUTPUT_FILES = ("mesh.obj", "preview.png", "params.json", "meta.json", "mesh_norm.obj", "views.png",
                "textured.obj", "textured.mtl", "textured.png")


def parse_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--input", required=True, type=Path, help="image file or folder")
    parser.add_argument("--output", required=True, type=Path, help="e.g. outputs/3ddfa")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    return parser.parse_args()


def list_images(path):
    path = Path(path)
    if path.is_file():
        return [path]
    images = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise ValueError(f"No images found in {path}")
    stems = [p.stem for p in images]
    duplicates = sorted({s for s in stems if stems.count(s) > 1})
    if duplicates:
        raise ValueError(f"Images share a name, so outputs would collide: {', '.join(duplicates)}")
    return images


def write_obj(path, vertices, faces, colors=None):
    """vertices (N,3), faces (M,3) zero-based, colors (N,3) in 0..1."""
    rows = vertices if colors is None else np.hstack([vertices, colors])
    with open(path, "w") as f:
        for row in rows:
            f.write("v " + " ".join(f"{value:.6f}" for value in row) + "\n")
        for a, b, c in np.asarray(faces) + 1:
            f.write(f"f {a} {b} {c}\n")


def to_y_up(vertices, faces, height):
    """Image coordinates (y down) to y-up. The mirror also reverses the winding."""
    flipped = np.array(vertices, dtype=float)
    flipped[:, 1] = height - flipped[:, 1]
    return flipped, np.asarray(faces)[:, ::-1]


def vertex_ids(flat_indices):
    """Vertex indices from 3DMM keypoints given as indices into [x0, y0, z0, x1, ...].

    Only x and y are checked: upstream data has a landmark whose z index points elsewhere.
    """
    triplets = np.asarray(flat_indices).reshape(-1, 3)
    if np.any(triplets[:, 0] % 3) or np.any(triplets[:, 1] - triplets[:, 0] != 1):
        raise ValueError("Keypoint indices do not start with a vertex's x and y")
    return triplets[:, 0] // 3


def largest_box(boxes):
    return max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))


def as_rgb(image):
    """Three-channel version of a grayscale, gray+alpha, RGB or RGBA image array."""
    if image.ndim == 2:
        image = image[:, :, None]
    if image.shape[2] < 3:
        return np.repeat(image[:, :, :1], 3, axis=2)
    return image[:, :, :3]


def largest_landmarks(faces):
    """Index of the face whose (N,2) landmarks cover the largest bounding box."""
    return int(np.argmax([np.prod(np.ptp(points, axis=0)) for points in faces]))


def shrink_factor(height, width, max_side):
    """Resize factor that brings the longer side down to max_side. Never above 1."""
    return min(1.0, max_side / max(height, width))


def run_images(images, output_dir, process, meta_base):
    """Call process(image_path, out_dir) per image. Returns the names that failed."""
    failed = []
    for image_path in images:
        out_dir = Path(output_dir) / image_path.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in OUTPUT_FILES:
            if (out_dir / name).exists():
                (out_dir / name).unlink()

        meta = dict(meta_base, image=image_path.name)
        start = time.perf_counter()
        try:
            extra = process(image_path, out_dir)
            meta.update(extra or {}, status="ok")
        except Exception as error:
            traceback.print_exc()
            meta.update(status="failed", error=f"{type(error).__name__}: {error}")
            failed.append(image_path.stem)
        meta["runtime_s"] = round(time.perf_counter() - start, 3)
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"{image_path.name}: {meta['status']} in {meta['runtime_s']}s")
    return failed
