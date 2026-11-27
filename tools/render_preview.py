"""Render front / 45 degree / profile snapshots of each mesh_norm.obj into views.png."""
import os
import sys
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

import numpy as np
import pyrender
import trimesh
from PIL import Image

ANGLES = (0, 45, 90)
# Fixed framing in normalized units, so scale stays comparable across methods.
# Sized to hold a full FLAME head with neck; face-only meshes sit toward the front of it.
PIVOT = np.array([0.0, 0.0, -1.35])
HALF_EXTENT = 2.1


def render_views(mesh, size=400):
    """Grey shaded views of a normalized mesh. Turning the head sends the nose to image right."""
    renderer = pyrender.OffscreenRenderer(size, size)
    material = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=[0.62, 0.62, 0.65, 1.0], metallicFactor=0.0, roughnessFactor=0.8,
        doubleSided=True,
    )
    camera_pose = np.eye(4)
    camera_pose[2, 3] = 10.0
    light_pose = trimesh.transformations.euler_matrix(np.radians(-30), np.radians(-25), 0)
    views = []
    try:
        for angle in ANGLES:
            turned = trimesh.Trimesh(mesh.vertices - PIVOT, mesh.faces, process=False)
            turned.apply_transform(
                trimesh.transformations.rotation_matrix(np.radians(angle), [0, 1, 0]))
            scene = pyrender.Scene(bg_color=[255, 255, 255, 255], ambient_light=[0.25] * 3)
            scene.add(pyrender.Mesh.from_trimesh(turned, material=material, smooth=True))
            camera = pyrender.OrthographicCamera(xmag=HALF_EXTENT, ymag=HALF_EXTENT, zfar=100.0)
            scene.add(camera, pose=camera_pose)
            scene.add(pyrender.DirectionalLight(intensity=3.5), pose=light_pose)
            color, _ = renderer.render(scene)
            views.append(Image.fromarray(color))
    finally:
        renderer.delete()
    return views


def side_by_side(images):
    strip = Image.new("RGB", (sum(i.width for i in images), images[0].height), "white")
    x = 0
    for image in images:
        strip.paste(image, (x, 0))
        x += image.width
    return strip


if __name__ == "__main__":
    outputs = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    meshes = sorted(outputs.glob("*/*/mesh_norm.obj"))
    for mesh_path in meshes:
        mesh = trimesh.load(mesh_path, process=False)
        side_by_side(render_views(mesh)).save(mesh_path.parent / "views.png")
    print(f"rendered {len(meshes)} mesh(es)")
