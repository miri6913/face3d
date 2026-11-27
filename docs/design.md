# 3D Face & Head Reconstruction — Design

Date: 2026-11-26
Status: Approved. M0, M1 and M2 built.

## Changes since the draft

| Draft | Now | Why |
|---|---|---|
| Conda, one env per method (`envs/*.yml`) | Docker, one image per method (`docker/<method>/Dockerfile`) | No conda or WSL distro on the machine; Docker Desktop with GPU passthrough works. |
| Upstream repos in `third_party/` | Cloned inside each image at a pinned commit | Nothing to compile on Windows paths. |
| Linux or WSL2 | Windows 11 + Docker Desktop (WSL2 backend) | As above. |
| Test images in the repo | Downloaded by `scripts\run.ps1 samples`, git-ignored | Keeps third-party and personal photos out of git. |
| Normalization left to the builder | Runners write 68 3D landmarks; tools align on eyes and nose, nose tip at origin, outer eye distance = 1 | Works for both BFM and FLAME. |
| tools env: trimesh, pyrender or Open3D, matplotlib | trimesh, pyrender (OSMesa), Pillow | matplotlib wasn't needed. |

GPU is a GTX 1650 with 4 GB VRAM: M4 is doubtful and Variant 3 isn't realistic on it.

## 1. Intent

Build a simple, hands-on project for reconstructing a 3D face or head from a photo.
The goal is to learn the approaches by running them, comparing them, and keeping
what works. The work happens in stages: each method is set up and tested on its own
before the next one starts.

Scope now: **Variant 2. Fit a parametric head model from a single image.**
Variants 1, 3 and 4 are recorded in section 8 for later.

## 2. Goals

- One image in → one 3D head mesh (`.obj`) out, plus a rendered preview and the fitted parameters.
- Run at least three methods on the same test images and compare them side by side.
- Each method is independent, so a broken install of one doesn't block the others.
- One command per method, with the same input and output layout for all of them.

## 3. Non-goals

- Hair, accessories, or a photoreal 360° head (that's Variant 3).
- Training or fine-tuning models. Pretrained weights only.
- Benchmarking with numbers (e.g. the NoW benchmark). Comparison is visual, plus run time.
- A production app or commercial use. The FLAME-based models are non-commercial.

## 4. Anti-goals (failure even if it "works")

- One big shared environment where a dependency fight between methods breaks everything.
- Outputs from different methods that can't be compared (different scale, orientation or file layout).

## 5. Constraints and assumptions

| Topic | Assumption |
|---|---|
| OS | Windows 11 + Docker Desktop (WSL2 backend). |
| GPU | An NVIDIA GPU with CUDA for DECA and SMIRK. 3DDFA_V2 runs on CPU. |
| Environments | One Docker image per method, because DECA needs an older PyTorch. |
| Licences | Register on flame.is.tue.mpg.de to download FLAME 2020 (needed by DECA and SMIRK). Non-commercial use only. |
| Inputs | A small fixed set of test images: frontal, profile, strong expression, glasses, low light. |

## 6. Approaches considered

| Approach | Output | Trade-off | Decision |
|---|---|---|---|
| 1. MediaPipe Face Landmarker | 478 landmarks + 52 blendshapes | Real-time and easy, but only a coarse face surface | Later (§8) |
| **2. Parametric model fitting (BFM/FLAME)** | Full head mesh, animatable | No hair, basic texture; installs can be fiddly | **Chosen** |
| 3. Single-image 360° neural/Gaussian head | Photoreal head with hair | Heavy GPU, research code, not a clean mesh | Later (§8) |
| 4. Multi-view photogrammetry / splatting | Real geometry and texture of one person | Needs a capture session and long processing | Later (§8) |

Why Variant 2: it's the shortest path to a real, exportable 3D head mesh, it runs on
ordinary hardware, and it has many mature repos to learn from.

## 7. Design (Variant 2)

### 7.1 Methods, in test order

| Stage | Method | Model | Repo | Why at this stage |
|---|---|---|---|---|
| M1 | 3DDFA_V2 (ECCV 2020) | BFM | github.com/cleardusk/3DDFA_V2 | Fastest and easiest, works on CPU, exports .obj/.ply and pose. Proves the pipeline. |
| M2 | DECA (SIGGRAPH 2021) | FLAME | github.com/YadiraF/DECA | Full FLAME head, detail map, lighting, animation. The classic baseline. |
| M3 | SMIRK (CVPR 2024) | FLAME | github.com/georgeretsi/smirk | Best at expressions. Compare against DECA. |
| M4 (optional) | Pixel3DMM (2025) | FLAME | simongiebenhain.github.io/pixel3dmm | Newer and more accurate, but slower (optimization-based). |
| — | Side-by-side comparison | — | own code | Same images, all methods, one grid. |

Also worth knowing (not planned): EMOCA (github.com/radekd91/emoca) for emotion, and
MICA (github.com/Zielon/MICA) for accurate neutral identity shape.

### 7.2 Project layout

```
face3d/
  README.md
  data/
    inputs/              # fixed test images (not committed)
    flame/               # FLAME 2020 model files (not committed)
    weights/             # downloaded model weights (not committed)
  docker/                # one image per method, plus tools
    3ddfa/  deca/  tools/    # smirk/ to come
  runners/               # thin wrapper per method, same interface
    common.py  run_3ddfa.py  run_deca.py
  tools/
    normalize_mesh.py    # common scale/orientation for comparison
    render_preview.py    # front / 45° / profile snapshots
    compare.py           # builds the comparison grid + timing table
  scripts/run.ps1        # build, samples, run, compare, test
  tests/
  outputs/<method>/<image_name>/
    mesh.obj  preview.png  params.json  meta.json   # meta = runtime, device, version
```

### 7.3 Common runner contract

Every runner is called the same way inside its own image:

```
python runners/run_<method>.py --input data/inputs --output outputs/<method> [--device cpu|cuda]
```

and writes `mesh.obj`, `preview.png`, `params.json` (pose, shape, expression where
available, plus `landmarks_68`) and `meta.json` for each image. The `tools/` scripts run
in the light `tools` image and only read and write under `outputs/`.
That way the methods never share dependencies.

### 7.4 Stage done-criteria

- **M0 Setup:** folder layout, test images chosen, FLAME registration done.
- **M1–M3 (each):** image builds from its Dockerfile, the upstream demo runs, the runner produces all four files for every test image, and the meshes open in MeshLab or Blender.
- **Compare:** one grid image (rows = images, columns = methods, 3 views each) plus a timing table. A short notes section on where each method fails.

## 8. Future work (recorded, not planned yet)

### Variant 1: Real-time landmark mesh
- **MediaPipe Face Landmarker:** 478 3D landmarks + 52 blendshapes, runs on CPU, phone and browser (`pip install mediapipe` / `@mediapipe/tasks-vision`).
- Idea: a webcam demo that drives the FLAME head from M2/M3 with live blendshapes.

### Variant 3: 360° full head with hair from one image
- **PanoHead** (CVPR 2023): github.com/SizheAn/PanoHead. 3D GAN plus inversion. Needs a high-end NVIDIA GPU (tested on V100/3090/A100) and StyleGAN3 CUDA extensions.
- **LAM / PanoLAM** (2025): panolam.github.io. Feed-forward full-head Gaussians in one pass.
- **OMEGA-Avatar** (2026): omega-avatar.github.io/OMEGA-Avatar. Feed-forward, 360° complete and animatable.
- **FHAvatar** (2026): shaelynz.github.io/fhavatar. Animatable full-head Gaussians, real-time.
- Before starting: check which of these have released code and weights, and their GPU memory needs.

### Variant 4: Multi-view capture (one real person, highest accuracy)
- **Photogrammetry:** COLMAP (github.com/colmap/colmap) → mesh, or Meshroom (github.com/alicevision/Meshroom).
- **Gaussian splatting from a phone video:** github.com/graphdeco-inria/gaussian-splatting (or Nerfstudio's splatfacto).
- Capture notes: the subject keeps still, even lighting, 60–100 frames on a full circle plus one higher ring.
- Possible link with Variant 2: fit FLAME to the scanned mesh to get an animatable version.

## 9. Open questions

None. Answered 2026-11-26: the 3D head is for **viewing only** for now. M2 and M3 keep their order.
