# Design: what was borrowed, and why

## The honest starting point

The strongest published structure from motion (SfM) systems of late 2026 run
large transformer models on graphics processing units (GPUs):

| System | Idea | Link |
|---|---|---|
| LoopMap | Loop a feed forward transformer until the cameras settle | https://facebookresearch.github.io/loopmap/ |
| GluMap | Global SfM built on feed forward local reconstructions | https://arxiv.org/abs/2605.26103 |
| VidMap | Video order, wide baseline dense matching, metric depth | https://arxiv.org/abs/2607.27194 |
| VGGT-Omega | Very large feed forward reconstruction model | https://arxiv.org/abs/2605.15195 |

This project was built on 2 CPU cores with no GPU and trains nothing, so it does
not claim to beat those. The target is measurable and narrower: do better than
stock COLMAP (the standard open source tool) on real drone data.

## Pieces borrowed

| Piece | From | How it is used here |
|---|---|---|
| Time order as a first class signal | VidMap, visual SLAM (Simultaneous Localization and Mapping) | Keyframes by parallax and sharpness; sequential matching |
| Loop closure known up front | VidMap | GPS picks neighbors across flight lines |
| Learned features plus classic ones | Image Matching Challenge practice | ALIKED + LightGlue merged with SIFT |
| Global mapping | GLOMAP (now in COLMAP 4) | Default mapper, with a quality gate and incremental fallback |
| Position priors in bundle adjustment | Survey photogrammetry | GPS constrains drift, scale and bowl shaped warping |
| Iterate until settled | LoopMap (idea only) | Adjust, filter with a tightening threshold, repeat |
| Deep prior, geometric verification | MP-SfM and foundation depth models | Depth Anything V2 proposes depth; PatchMatch and cross view checks decide |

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

COLMAP (BSD), LightGlue and its ALIKED weights (Apache 2.0), ALIKED (BSD 3
Clause), Depth Anything V2 Small (Apache 2.0; the larger variants are non
commercial). Benchmark data from UAVScenes is CC BY-NC-SA 4.0: use it for
evaluation only and do not ship it.
