"""M2: DECA (FLAME). Runs inside the face3d/deca image on a GPU. Uses the largest face per image."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import common

ROOT = Path(__file__).resolve().parents[1]
FLAME = ROOT / "data/flame/FLAME2020/generic_model.pkl"
WEIGHTS = ROOT / "data/weights/deca/deca_model.tar"
# Larger photos are shrunk for face detection and the preview, to fit in a small GPU.
MAX_SIDE = 1024


def main():
    args = common.parse_args("DECA runner")
    if args.device != "cuda":
        sys.exit("DECA's rasterizer needs a GPU. Use --device cuda.")
    if not FLAME.exists():
        sys.exit(f"Missing {FLAME}. See data/flame/README.md.")
    if not WEIGHTS.exists():
        sys.exit(f"Missing {WEIGHTS}. Run: .\\scripts\\run.ps1 weights deca")
    images = common.list_images(args.input.resolve())
    output = args.output.resolve()

    import cv2
    import torch
    import torch.nn.functional as F
    from decalib.datasets import datasets
    from decalib.deca import DECA
    from decalib.utils import util
    from decalib.utils.config import cfg

    if not torch.cuda.is_available():
        sys.exit("No GPU visible in the container (docker run needs --gpus all).")

    cfg.model.flame_model_path = str(FLAME)
    cfg.pretrained_modelpath = str(WEIGHTS)
    cfg.model.use_tex = False      # no FLAME texture space needed:
    cfg.model.extract_tex = True   # the texture comes from the photo
    cfg.rasterizer_type = "standard"
    deca = DECA(config=cfg, device="cuda")

    # Upstream's loader crashes on grayscale photos, so hand it three channels.
    upstream_imread = datasets.imread
    datasets.imread = lambda path: common.as_rgb(upstream_imread(path))

    # Upstream's loader does the cropping. Only its face choice is replaced.
    data = datasets.TestData([str(images[0])], iscrop=True, face_detector="fan")
    fan = data.face_detector.model
    detection = {}

    def detect_largest(image):
        factor = common.shrink_factor(image.shape[0], image.shape[1], MAX_SIDE)
        small = image if factor == 1 else cv2.resize(
            image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        faces = fan.get_landmarks(small)
        if not faces:
            raise RuntimeError("No face detected")
        points = faces[common.largest_landmarks(faces)] / factor
        box = [points[:, 0].min(), points[:, 1].min(), points[:, 0].max(), points[:, 1].max()]
        detection.update(faces=len(faces), box=[float(v) for v in box])
        return box, "kpt68"

    data.face_detector.run = detect_largest

    # The first passes are several times slower. Spend them here so image times are comparable.
    # It takes a real face: without one the landmark network never runs.
    for image_path in images:
        data.imagepath_list = [str(image_path)]
        try:
            for _ in range(2):
                sample = data[0]
                with torch.no_grad():
                    deca.decode(deca.encode(sample["image"].cuda()[None]))
        except Exception:
            continue  # this image's problem is reported when it is processed
        break
    torch.cuda.synchronize()

    def process(image_path, out_dir):
        data.imagepath_list = [str(image_path)]
        torch.cuda.reset_peak_memory_stats()

        start = time.perf_counter()
        sample = data[0]
        with torch.no_grad():
            codes = deca.encode(sample["image"].cuda()[None])
            result, _ = deca.decode(codes)
        torch.cuda.synchronize()
        inference = time.perf_counter() - start

        vertices = result["verts"][0].cpu().numpy()
        faces = deca.render.faces[0].cpu().numpy()
        texture = util.tensor2image(result["uv_texture_gt"][0])  # BGR uint8
        dense_vertices, dense_colors, dense_faces = util.upsample_mesh(
            vertices, result["normals"][0].cpu().numpy(), faces,
            result["displacement_map"][0].cpu().numpy().squeeze(),
            texture[:, :, ::-1], deca.dense_template)
        # mesh.obj carries DECA's surface detail. textured.obj is the coarse FLAME head with a texture.
        common.write_obj(out_dir / "mesh.obj", dense_vertices, dense_faces, dense_colors / 255.0)
        util.write_obj(str(out_dir / "textured.obj"), vertices, faces, texture=texture,
                       uvcoords=deca.render.raw_uvcoords[0].cpu().numpy(),
                       uvfaces=deca.render.uvfaces[0].cpu().numpy())

        original = sample["original_image"]
        height, width = original.shape[1:]
        factor = common.shrink_factor(height, width, MAX_SIDE)
        new_height, new_width = round(height * factor), round(width * factor)
        if factor < 1:
            original = F.interpolate(original[None], size=(new_height, new_width),
                                     mode="bilinear", align_corners=False)[0]
        preview_to_original = np.diag([width / new_width, height / new_height, 1.0])
        crop_from_preview = sample["tform"].numpy() @ preview_to_original
        crop_to_preview = np.linalg.inv(crop_from_preview).T
        with torch.no_grad():
            _, overlay = deca.decode(
                codes, render_orig=True, original_image=original[None].cuda(),
                tform=torch.tensor(crop_to_preview, dtype=torch.float32)[None].cuda())
        cv2.imwrite(str(out_dir / "preview.png"),
                    util.tensor2image(overlay["shape_detail_images"][0]))

        def values(key):
            return codes[key][0].cpu().numpy().tolist()

        pose = values("pose")
        (out_dir / "params.json").write_text(json.dumps({
            "model": "FLAME",
            "coordinates": "FLAME model space (metres), y-up, z toward viewer",
            "image_size": [width, height],
            "faces_detected": detection["faces"],
            "face_box": detection["box"],
            "crop_transform": sample["tform"].numpy().tolist(),
            "camera_scale_tx_ty": values("cam"),
            "global_rotation_axis_angle": pose[:3],
            "jaw_pose_axis_angle": pose[3:],
            "shape": values("shape"),
            "expression": values("exp"),
            "detail": values("detail"),
            "light": values("light"),
            "landmarks_68": result["landmarks3d_world"][0].cpu().numpy().tolist(),
        }, indent=2))

        return {"inference_s": round(inference, 3),
                "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20)}

    failed = common.run_images(images, output, process, {
        "method": "deca",
        "device": args.device,
        "gpu": torch.cuda.get_device_name(0),
        "weights": WEIGHTS.name,
        "upstream_commit": os.environ.get("UPSTREAM_SHA"),
        "torch": torch.__version__,
    })
    if failed:
        sys.exit(f"Failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
