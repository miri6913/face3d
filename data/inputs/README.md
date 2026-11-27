# Test images

`.\scripts\run.ps1 samples` downloads the five starting images from the pinned upstream repos:

| File | Case | Source |
|---|---|---|
| 01_frontal.jpg | frontal, neutral | DECA `TestSamples/examples` |
| 02_profile.jpg | profile, dim | DECA `TestSamples/AFLW2000` |
| 03_expression.png | strong expression | DECA `TestSamples/examples` |
| 04_glasses.jpg | glasses | 3DDFA_V2 `examples/inputs` |
| 05_lowlight.jpg | low light | DECA `TestSamples/AFLW2000` |

Add your own `.jpg` / `.png` / `.bmp` files here. Image names (without extension) must be unique.
Everything except this file is ignored by git.
