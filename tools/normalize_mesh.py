"""Bring every method's mesh into one frame: outputs/<method>/<image>/mesh_norm.obj.

Frontal, y-up, nose tip at the origin, outer eye corner distance = 1.
The rotation is fitted on eye and nose landmarks only, so expressions don't tilt the head.
"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

NOSE_TIP, EYE_OUTER_A, EYE_OUTER_B = 30, 36, 45
RIGID = list(range(27, 48))  # nose bridge, nose base, both eyes (68-point layout)

# Generic frontal face for the RIGID landmarks, in normalized units.
TEMPLATE = np.array([
    # nose bridge 27-30
    [0.00, 0.45, -0.20], [0.00, 0.30, -0.13], [0.00, 0.15, -0.07], [0.00, 0.00, 0.00],
    # nose base 31-35
    [-0.18, -0.11, -0.20], [-0.09, -0.14, -0.14], [0.00, -0.16, -0.11],
    [0.09, -0.14, -0.14], [0.18, -0.11, -0.20],
    # eye on the image's left, 36-41
    [-0.50, 0.42, -0.40], [-0.42, 0.47, -0.34], [-0.30, 0.47, -0.31],
    [-0.19, 0.42, -0.33], [-0.30, 0.39, -0.33], [-0.42, 0.39, -0.36],
    # eye on the image's right, 42-47
    [0.19, 0.42, -0.33], [0.30, 0.47, -0.31], [0.42, 0.47, -0.34],
    [0.50, 0.42, -0.40], [0.42, 0.39, -0.36], [0.30, 0.39, -0.33],
])


def fit_rotation(source, target):
    """Rotation (det +1) that best maps centered source points onto centered target (Umeyama)."""
    source = source - source.mean(axis=0)
    target = target - target.mean(axis=0)
    u, _, vt = np.linalg.svd(target.T @ source)
    sign = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    return u @ sign @ vt


def normalize(vertices, landmarks):
    landmarks = np.asarray(landmarks, dtype=float)
    rotation = fit_rotation(landmarks[RIGID], TEMPLATE)
    scale = np.linalg.norm(landmarks[EYE_OUTER_B] - landmarks[EYE_OUTER_A])
    return (np.asarray(vertices, dtype=float) - landmarks[NOSE_TIP]) @ rotation.T / scale


def normalize_outputs(outputs):
    """Normalize every mesh under outputs/. Returns the folders that were written."""
    done = []
    for mesh_path in sorted(Path(outputs).glob("*/*/mesh.obj")):
        folder = mesh_path.parent
        params_path = folder / "params.json"
        if not params_path.exists():
            print(f"skip {folder}: no params.json")
            continue
        landmarks = json.loads(params_path.read_text())["landmarks_68"]
        mesh = trimesh.load(mesh_path, process=False)
        vertices = normalize(mesh.vertices, landmarks)
        trimesh.Trimesh(vertices, mesh.faces, process=False).export(folder / "mesh_norm.obj")
        done.append(folder)
    return done


if __name__ == "__main__":
    folders = normalize_outputs(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    print(f"normalized {len(folders)} mesh(es)")
