# Results and failure notes

## M2: DECA (2026-11-26, GTX 1650, five sample images)

All five images produced a full head. Each `mesh.obj` has 59,315 vertices and 117,380 faces;
`textured.obj` is the coarse head with 9,976 faces.

| Image time | Case |
|---|---|
| about 1.1 s | 01, 03, 05 |
| about 2 s | 02 and 04, the larger photos. Cause not investigated. |
| about 4 s | a 3024 x 4032 photo (extra test) |

Times include writing the files and exclude loading and warming up the models.
Peak GPU memory stayed under 2 GB.

What these notes are based on: looking at the grid, previews and colour renders. No ground truth, no numbers.

| Image | What happened |
|---|---|
| 01_frontal | Overlay lines up. The wide face shape comes through. |
| 02_profile | Geometry lines up with nose, lips and ear. The texture on the hidden side of the face is badly smeared. |
| 03_expression | Open mouth and forehead wrinkles come through. The mouth is a hole. |
| 04_glasses | Geometry ignores the glasses; they are painted flat onto the texture. |
| 05_lowlight | Good fit. Hair over the forehead is painted onto the skin. |

Limits of the method as run here:

- **No hair.** Back of the head and neck are the model's generic shape, plain grey in the texture.
- **Texture comes from the one photo**, so lighting is baked in and unseen skin is smeared.
- **Gaze is not captured.** Upstream keeps the eyeballs fixed.
- **Surface detail can look bumpy** on the cheeks in profile renders (seen on 03 and 04).
- **`mesh.obj` has a thin broken seam** along the top of the head, visible in the renders.

Compared with 3DDFA_V2 by eye: DECA gives a whole head and the people look more distinct.
3DDFA_V2 needs no GPU and runs in about 0.6 s.

## M1: 3DDFA_V2 (2026-11-26, CPU, five sample images)

All five images produced a mesh. About 0.6 s per image, including writing the mesh and overlay.
Each mesh has 38,365 vertices and 76,073 faces.

What these notes are based on: looking at `outputs/compare/grid.png`. No ground truth, no numbers.

| Image | What happened |
|---|---|
| 01_frontal | Overlay lines up with eyes, nose, mouth and jaw. |
| 02_profile | Fits the visible half well (yaw 83°). The hidden half is the model's guess. Three faces in the photo; the largest one was used. |
| 03_expression | Open mouth and raised brows come through. The mouth is a hole: no teeth, tongue or inner mouth. |
| 04_glasses | Glasses are ignored. Eye shape behind the frames can't be judged from the overlay. |
| 05_lowlight | Pose and outline look right. The mask covers the hair that falls over the forehead. |

Limits of the method itself:

- **Face only.** The BFM "no neck" mesh has no ears, neck or back of the head, and is not watertight.
  It does not meet the "full head" goal on its own; the FLAME methods (M2, M3) give a whole head.
- **Identity looks generic.** The neutral faces look much alike. The shape has only 40 coefficients.
- **Vertex colours are projected from the photo**, so hidden areas get whatever pixel is in front of them.
  The comparison renders are plain grey to compare shape only.
