# Design: what was borrowed, and why

## The honest starting point

The strongest published structure from motion (SfM) systems of late 2026 run
large transformer models on graphics processing units (GPUs):

| System | Idea | Link |
|---|---|---|
| LoopMap | Loop a feed forward transformer until the cameras settle | https://facebookresearch.github.io/loopmap/ |
| GluMap | Global SfM built on feed forward local reconstructions | https://arxiv.org/abs/2605.26103 |
| VidMap | Video order for loop closure, global optimization, metric depth priors | https://arxiv.org/abs/2607.27194 |
| VGGT-Omega | Very large feed forward reconstruction model | https://arxiv.org/abs/2605.15195 |

This project was built on 2 CPU cores with no GPU and trains nothing, so it does
not claim to beat those. The target is measurable and narrower: do better than
stock COLMAP (the standard open source tool) on real drone data. The result:
far better than COLMAP's default settings, and level with COLMAP once it is told
to solve for the same camera parameters.

## Pieces borrowed, and what measurement said

The plan was to combine the listed ideas and keep what helps. Verdicts are from
the development scene (UAVScenes AMtown, 80 images, pose AUC@5; the pipeline
default scores 93.3).

| Piece | From | Verdict |
|---|---|---|
| Solve optical centre, two term lens model | Survey photogrammetry | **Essential.** Without the centre: 61.1. With a one term lens model: 39.9 |
| GPS and time order choose image pairs | VidMap, visual SLAM (Simultaneous Localization and Mapping) | **Kept.** Same accuracy as matching every pair, 711 instead of 3160 pairs |
| GPS position priors in bundle adjustment | Survey photogrammetry | Kept, but no measurable effect here (93.5 without) |
| Parallax and sharpness keyframes | Visual SLAM | Kept for video input; not part of the still photo benchmark |
| ALIKED + LightGlue merged with SIFT | Image Matching Challenge practice | **Hurt:** 86.9. Now optional |
| Global mapping | GLOMAP (in COLMAP 4) | Slightly worse: 92.4. Now optional |
| Rebuild points and adjust until settled | LoopMap (idea only) | No gain for the default mapper. About 1 point for the global mapper (92.4 to 93.4) |
| Subpixel patch alignment | Pixel-Perfect SfM (idea only) | Lower reprojection error, no pose gain: 93.0. Now optional |
| Deep depth prior, geometric verification | MP-SfM, foundation depth models | **No gain** on real data against LiDAR. Optional |

Differences of about 1 point or less are within run to run noise; treat them as
ties. The "essential" and "hurt" rows are far outside it.

## Where the remaining error comes from

A diagnostic that cheats: hold the reference camera positions fixed, then fit one
camera model, plus a small rotation correction per image, to the feature matches.

- The matches fit to a median of about 0.55 pixel.
- The rotation correction has a median of 0.07 degrees and a maximum of 0.29.

So the matches are good. My reading (an inference, not a proof) is that the
remaining gap comes mostly from how weakly this flight pattern pins down the
optical centre and focal length, plus error in the reference itself. More cross
line overlap, a few oblique views, or RTK would likely help more than better
features.

## Deliberately left out

- **Generative hole filling.** A diffusion model can draw a plausible roof where
  no camera saw one. That is fine for pictures and wrong for measurement.
- **SuperPoint.** Its license forbids commercial use.

## Not built yet (needs a GPU or more time)

- A feed forward backend (VGGT-Omega, pi3, Depth Anything 3) for low texture,
  low overlap footage where matching fails.
- Doppelganger classifiers. GPS gating covers the common drone case.
- Rolling shutter modeling. Consumer drones with electronic shutters need it at
  speed.
- Ground control points and surveyed check points.
- 3D Gaussian Splatting training. `--undistort` exports the input it needs.

## Licenses

COLMAP (BSD), LightGlue (Apache 2.0), ALIKED (BSD 3 Clause), Depth Anything V2 Small (Apache 2.0; the larger variants are non
commercial). Benchmark data from UAVScenes is CC BY-NC-SA 4.0: use it for
evaluation only and do not ship it.
