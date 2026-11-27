"""M1: 3DDFA_V2 (BFM). Runs inside the face3d/3ddfa image. Uses the largest face per image."""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

import common

CONFIG = "configs/mb1_120x120.yml"


def main():
    args = common.parse_args("3DDFA_V2 runner")
    if args.device != "cpu":
        sys.exit("The 3ddfa image has CPU-only PyTorch. Use --device cpu.")
    images = common.list_images(args.input.resolve())
    output = args.output.resolve()

    # Upstream configs use paths relative to the upstream repo.
    os.chdir(os.environ["UPSTREAM_DIR"])
    import cv2
    import torch
    import yaml
    from FaceBoxes import FaceBoxes
    from TDDFA import TDDFA
    from utils.pose import calc_pose
    from utils.render import render

    with open(CONFIG) as f:
        config = yaml.safe_load(f)
    model = TDDFA(gpu_mode=False, **config)
    detect = FaceBoxes()

    def process(image_path, out_dir):
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError("Could not read the image")
        height, width = image.shape[:2]

        start = time.perf_counter()
        boxes = detect(image)
        if not boxes:
            raise RuntimeError("No face detected")
        box = common.largest_box(boxes)
        params, rois = model(image, [box])
        dense = model.recon_vers(params, rois, dense_flag=True)[0]  # 3 x N, image coords
        inference = time.perf_counter() - start
        # Not recon_vers(dense_flag=False): upstream zeroes depth on the points it is given,
        # so separately reconstructed landmarks would sit off the mesh.
        sparse = dense[:, common.vertex_ids(model.bfm.keypoints)]   # 3 x 68

        pixels_x = np.clip(np.round(dense[0]).astype(int), 0, width - 1)
        pixels_y = np.clip(np.round(dense[1]).astype(int), 0, height - 1)
        colors = image[pixels_y, pixels_x, ::-1] / 255.0  # BGR to RGB

        vertices, faces = common.to_y_up(dense.T, model.tri, height)
        landmarks, _ = common.to_y_up(sparse.T, model.tri, height)
        common.write_obj(out_dir / "mesh.obj", vertices, faces, colors)

        param = params[0]
        yaw, pitch, roll = calc_pose(param)[1]
        (out_dir / "params.json").write_text(json.dumps({
            "model": "BFM",
            "coordinates": "image pixels, y-up, z toward viewer",
            "image_size": [width, height],
            "faces_detected": len(boxes),
            "face_box": [float(v) for v in box],
            "roi_box": [float(v) for v in rois[0]],
            "pose_degrees": {"yaw": float(yaw), "pitch": float(pitch), "roll": float(roll)},
            "camera_matrix": param[:12].reshape(3, 4).tolist(),
            "shape": param[12:52].tolist(),
            "expression": param[52:].tolist(),
            "landmarks_68": landmarks.tolist(),
        }, indent=2))

        render(image, [dense], model.tri, alpha=0.6, wfp=str(out_dir / "preview.png"))
        return {"inference_s": round(inference, 3)}

    failed = common.run_images(images, output, process, {
        "method": "3ddfa",
        "device": args.device,
        "weights": config["checkpoint_fp"],
        "upstream_commit": os.environ.get("UPSTREAM_SHA"),
        "torch": torch.__version__,
    })
    if failed:
        sys.exit(f"Failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
