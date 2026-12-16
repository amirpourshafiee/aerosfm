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
| SuperPoint or ALIKED with LightGlue, replacing SIFT | Learned features | **Much worse on AMvalley01:** 54 of 80 images registered, AUC@5 35.9 and 34.7 against 88.2, CPU time 2 to 3 times higher. Capped at 2048 keypoints, not retested at 8192 |
| ORB or AKAZE replacing SIFT | Classic binary features | **No gain on AMvalley01 (one flight):** ORB AUC@5 88.3 against 88.2, AKAZE 87.4; laser check 0.02 to 0.03 m worse. ORB extraction 30 times faster, but my unoptimised Hamming matcher cancelled it. Not adopted |
| KAZE replacing SIFT | Classic float features | **No gain on AMvalley01 (one flight):** AUC@5 87.9, AUC@1 48.8, laser check 0.03 m worse, 1236 s in total. Not adopted |
| Single file 3D viewer (three.js) | COLMAP GUI, Potree | Built. Self contained HTML, no server; SIFT point layer, per image keypoint view, and a height map surface mesh, an orthophoto texture projected from the registered photos, and a north up map view (median per cell, despike, hole fill, edge preserving smoothing). Checked in headless Chrome only |
| Global mapping | GLOMAP (in COLMAP 4) | Slightly worse: 92.4. Now optional |
| Rebuild points and adjust until settled | LoopMap (idea only) | No gain for the default mapper. About 1 point for the global mapper (92.4 to 93.4) |
| Subpixel patch alignment | Pixel-Perfect SfM (idea only) | Lower reprojection error, no pose gain: 93.0. Now optional |
| Multiview subpixel refinement and track extension | Pixel-Perfect SfM, detector free SfM (ideas only) | Lower reprojection error, 16 to 23 percent longer tracks, **no pose gain** on three scenes with the camera held. Not in the pipeline |
| Camera calibration reused from another flight | Survey photogrammetry | Fixes the depth scale on the straight down scene, see below. Optional (`--camera`) |
| Depth maps checked against each other during stereo | COLMAP, ACMM | **Kept.** Median depth error down 6 percent after fusion (10 to 13 percent per view on two scenes, under 2 percent on the third), for about 40 percent more time |
| Median filter on depth maps | Common post processing | **Kept.** 4 to 11 percent lower median error per view, nearly free |
| Stronger edge weights in the matching window, color guided filtering | Edge aware stereo | No gain |
| 8 source views instead of 4 | Pixelwise view selection (COLMAP) | 7 percent lower median error on the same pixels, but fewer pixels and twice the second pass time. Not used |
| Shadow lengths as a second height ruler | Sun angle photogrammetry | Reads height scale with about 2 percent noise and 2 to 4 percent bias on one scene. Catches large errors, **too coarse** to correct a 2 percent one. A check, not in the pipeline |
| Deep depth prior, geometric verification | MP-SfM, foundation depth models | **No gain** on real data against LiDAR, rerun on the corrected laser test: within 0.002 m of no prior on three flights, also with no speed benefit at fewer iterations. Optional |
| Per tile prior scale fit, prior normals | DVP-MVS, SED-MVS (PatchMatch seeded from monocular depth) | Tiles make the prior itself 30 to 55 percent better, final depth unchanged; normals slightly worse at depth jumps. **Optional, off** |
| Run to run noise (GPS draws) | Repeated trials | Island and valley pose stable (AUC@5 within 0.03); town less so (0.33); depth ratio noise up to 0.010. HKisland02 COLMAP lead is real, not a tie |
| Calibration store, automatic reuse on weak focal flights | Camera calibration libraries in photogrammetry software | **Kept, opt in.** Town flights 1.018 / 1.019 to 1.002 / 1.000 depth ratio, same as manual reuse |
| Laser shift explained by flight speed | Sensor time synchronisation | One 0.111 s offset plus a fixed offset per place fits all nine shifts to 0.18 m rms. Per photo correction **no gain**; kept as a diagnostic (`benchmarks/laser_motion.py`) |
| 2 PatchMatch iterations instead of 4 | Fewer propagation sweeps | Half the time, median error within 0.005 m on nine flights, but up to 2.4 points less coverage (rule was 2). **Option, not default** |
| Coarse to fine PatchMatch | ACMM style image pyramid | Same accuracy as 4 plain iterations, no extra coverage (the hope). With the old matcher 27 to 44 percent less time, but after the matcher rewrite only 6 to 16 percent, under the 25 percent rule. **Option, off by default** (`--coarse-levels 1`) |
| Faster C matcher | Vectorizable loops, early exit outside the source image | **5 times faster** dense stereo (564 s to 115 s on HKisland03), same median error within 0.0004 m on nine flights. Kept |
| Planar prior for flat low texture ground | ACMP, ACMH planar priors | **Not built.** Only 0 to 4 percent of empty dense pixels are textureless; they are sea, tree canopy and the strip with little overlap |
| Global bundle adjustment ratio 1.5 (`--ba-ratio`) | COLMAP default 1.1 | Mapping stage 27 percent faster on AMvalley01 (307 to 223 s), scores within noise on nine flights. Rule passed. **Default** |
| Faster SIFT (`--fast-sift`, no doubled first image) | Standard SIFT octave choice | 1.2 to 2.4 times faster overall, laser check unchanged on three flights, reference AUC@5 +0.8, -0.7, 0.0 (AUC@1 +3.7, -3.6, +0.1). Rule (within 0.5 AUC@5, 25 percent faster) failed. **Option, off by default** |
| Cross strips (mixed headings) for focal length | Ho et al. 2025, constant pitch flight indeterminacy | Dropping cross headings on three mixed flights raises focal 6 to 12 px but does not reproduce the town depth error. **Does not explain it**; no change |
| Warn when the flight fixes focal length weakly | Photogrammetric network design (precision from the normal equations) | **Kept.** On nine flights it flags the three with a 1.7 to 1.9 percent focal error and none of the six within 0.8 percent; threshold (0.05 percent) fitted to those flights |
| Camera tilt priors from the IMU and gimbal | Aerial triangulation with direct georeferencing | **Not built.** No measurable effect at consumer accuracy (0.5 to 1 degree) |
| Distortion centre separate from the optical centre | Decentred lens models | **Rejected.** Lands 12 to 43 px off, differently per flight; no depth gain |

Differences of about 1 point or less are within run to run noise; treat them as
ties. The "essential" and "hurt" rows are far outside it.

## Where the remaining error comes from

An early diagnostic that cheats: hold the reference camera positions fixed, then
fit one camera model, plus a small rotation correction per image, to the feature
matches. The matches fit to a median of about 0.55 pixel, with a median rotation
correction of 0.07 degrees (maximum 0.29).

Later measurements point the same way: **pixel precision is not the limit.**
Sharper pixel positions from many views lowered the pixel error and did not
improve the poses. What does limit this flight pattern is what the geometry
cannot determine well: focal length, lens model and camera tilt.

- The same drone camera solves to a focal length of about 1437 pixels on two
  scenes and 1464 on the third. The laser scanner depths say the third is too long.
- The reference files list about 1467 to 1470 pixels for all three scenes, while
  the models that match the laser depths sit near 1437 at the image centre (the
  radial terms bring the corners up to about the reference value). On focal
  length the reference is not a neutral judge: when we fixed the third scene's
  depth, its score against the reference went down.

Why the town scene goes wrong: over flat ground, with little change of height,
focal length is weakly fixed. Six more flights confirm it belongs to the place:
all three town flights are about 1.8 percent too deep, while the island flights,
which change height just as little but fly over hills, are not. It follows the optical
centre, which the flight also fixes loosely and which comes out about 4 px from
where the stronger flights put it. Holding the centre at a stronger flight's
value, or holding the camera positions tightly to RTK GPS, gives the right depth.
The pipeline now measures this weakness and warns (see [results.md](results.md)).

Separately, a third of the reprojection error is a radial wiggle that the
two term lens model cannot follow. Modelling it lowers the error by about a
fifth but does not move the focal length.

A lens distortion centre separate from the optical centre was tested and
rejected: it lands in a different place on every flight and does not fix the
focal length. What pushes the optical centre on weak flights is still unknown.
In practice it does not need to be known: a calibration reused from a strong
flight, or RTK GPS held tightly, gives the right depth, and the pipeline warns
when a flight is weak.

Ideas not yet tried, in the order I would try them: a radial lens model that
follows the measured wiggle, checked on poses; a slowly varying GPS error term
in bundle adjustment; a few tilted views in every flight plan. Tilt priors from the drone's IMU (Inertial
Measurement Unit) were analysed and rejected: at consumer accuracy they add
nothing measurable.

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
