# face3d

Reconstruct a 3D face or head from one photo with several methods and compare them.
Non-commercial use only: the underlying face models are licensed for research.

| Stage | Method | Output | Status |
|---|---|---|---|
| M1 | 3DDFA_V2 (BFM) | face only | works, CPU |
| M2 | DECA (FLAME) | full head, surface detail, texture | works, NVIDIA GPU |
| M3 | SMIRK (FLAME) | full head | not started |
| M4 | Pixel3DMM | | optional; probably too heavy for 4 GB VRAM |

## Quick start

Needs Docker Desktop, running. DECA also needs
[FLAME 2020](data/flame/README.md) and an NVIDIA GPU. From the project folder in PowerShell:

```powershell
.\scripts\run.ps1 build all      # one image per method, plus tools (DECA's is several GB)
.\scripts\run.ps1 samples        # download five test images into data/inputs
.\scripts\run.ps1 weights deca   # download DECA's weights, about 430 MB
.\scripts\run.ps1 run 3ddfa      # outputs/3ddfa/<image>/
.\scripts\run.ps1 run deca       # outputs/deca/<image>/
.\scripts\run.ps1 compare        # outputs/compare/grid.png and timing.md
.\scripts\run.ps1 test           # unit tests, inside the tools image
```

To use your own photos, drop them into `data/inputs/`, rerun `run` for each method, then `compare`.
The largest face in each photo is used.

The DECA image compiles its rasterizer for CUDA compute capability 7.5 (GTX 16xx, RTX 20xx).
For another GPU, build with `docker build --build-arg CUDA_ARCH=<x.y> -t face3d/deca docker/deca`.

## Viewing a head

Open one of these in [MeshLab](https://www.meshlab.net/) or Blender:

| File | What you see |
|---|---|
| `outputs/deca/<image>/textured.obj` | Head with the photo as its texture. Smooth surface. |
| `outputs/deca/<image>/mesh.obj` | Same head with wrinkle-level surface detail and per-vertex colour. |
| `outputs/3ddfa/<image>/mesh.obj` | Face mask with per-vertex colour. |

## Outputs

`outputs/<method>/<image>/`:

| File | Content |
|---|---|
| `mesh.obj` | Mesh with vertex colours, y-up, z toward the viewer. Units differ: image pixels (3ddfa), metres (deca). |
| `textured.obj` `.mtl` `.png` | DECA only: coarse head with a texture map. |
| `preview.png` | Mesh drawn over the input photo. |
| `params.json` | Pose, shape, expression, camera and 68 3D landmarks. |
| `meta.json` | Status, run time, device, versions. |
| `mesh_norm.obj` | Added by `compare`: frontal, nose tip at origin, outer eye distance = 1. Comparable across methods. |
| `views.png` | Added by `compare`: front, 45° and profile renders. |

## Adding a method

1. `docker/<name>/Dockerfile`: clone upstream at a pinned commit.
2. `runners/run_<name>.py`: use `common.parse_args`, `list_images` and `run_images`. Write
   `mesh.obj` (y-up, z toward viewer), `preview.png` and `params.json` with `landmarks_68`
   (68-point layout, same frame as the mesh).
3. Add `<name>` and its default device to `$defaultDevice` in [scripts/run.ps1](scripts/run.ps1).

`compare` picks it up automatically.

## More

- [Design](docs/design.md)
- [Results and failure notes](docs/notes.md)
