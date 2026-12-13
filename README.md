# aerosfm

Drone video or photos in, georeferenced 3D structure out: camera poses, a sparse
model, a dense point cloud, a DSM (Digital Surface Model) and an orthophoto.

SfM below means structure from motion, GPS means Global Positioning System.

## Headline

- On real drone data, **stock COLMAP settings go badly wrong** for a camera
  whose optical centre is not in the middle of the image. On two scenes never
  used for tuning, mean pose AUC@5 is 57.9 for stock COLMAP and 89.7 for aerosfm.
- **COLMAP can get there too** once you set the right options. Against COLMAP
  tuned that way (also 89.7), aerosfm is **tied in accuracy, not better**. It
  takes 36 to 38 percent less time, has those options on by default, guards
  against a degenerate flight, and produces map products.
- **The drone's laser scanner agrees that stock COLMAP is wrong**: its ground is
  9 to 26 percent too far away. aerosfm is within 1.7 percent on the worst scene
  and within 0.4 percent on the other two.
- **The weak point is focal length on straight down flights.** Reusing a camera
  calibration from another flight removes most of that error
  ([below](#reuse-a-camera-calibration)), and the pipeline now warns when a
  flight is too weak to fix it ([below](#weak-focal-length-warning)).
- **Do not read too much into small score differences.** The reference poses
  share some of the same weaknesses ([below](#check-against-the-laser-scanner)).
- This is **not** a claim against large GPU (graphics processing unit) models
  such as LoopMap, GluMap or VidMap. See [DESIGN.md](DESIGN.md).

## Results

Real drone data: 80 photos per scene from UAVScenes, 2 CPU cores, no GPU. All
settings were chosen on AMtown01 and then run once on the other two scenes.

- **AUC@k**: area under the accuracy curve of relative camera pose over all image
  pairs, up to k degrees of error. 100 is perfect.
- **ATE** (Absolute Trajectory Error): camera position error after best fit
  alignment.
- **Stock**: COLMAP 4.2 defaults. **Tuned**: COLMAP with every pair matched, the
  RADIAL lens model, the optical centre solved and GPS priors.

| Scene | Method | AUC@1 | AUC@3 | AUC@5 | Rotation | ATE | Seconds |
|---|---|---|---|---|---|---|---|
| HKisland01 (held out) | aerosfm | 56.3 | 85.4 | 91.2 | 0.41° | 0.22 m | 462 |
| | COLMAP tuned | 57.0 | 85.6 | 91.4 | 0.40° | 0.22 m | 747 |
| | COLMAP stock | 5.8 | 42.9 | 64.8 | 1.49° | 1.43 m | 832 |
| AMvalley01 (held out) | aerosfm | 50.0 | 80.7 | 88.1 | 0.43° | 0.18 m | 664 |
| | COLMAP tuned | 49.9 | 80.7 | 88.1 | 0.43° | 0.18 m | 1031 |
| | COLMAP stock | 2.6 | 28.7 | 50.9 | 1.25° | 4.63 m | 896 |
| AMtown01 (development) | aerosfm | 66.5 | 88.8 | 93.3 | 0.31° | 0.33 m | |
| | COLMAP tuned | 67.0 | 89.0 | 93.4 | 0.31° | 0.37 m | |
| | COLMAP tuned, full resolution | 68.4 | 89.5 | 93.7 | 0.28° | 0.41 m | |
| | COLMAP stock | 1.0 | 12.5 | 30.5 | 3.67° | 2.75 m | |

Read these with care:

- The reference poses are not independent ground truth. The dataset authors
  reconstructed them with DJI Terra, commercial photogrammetry software
  ([UAVScenes paper](https://arxiv.org/abs/2507.22412)).
- The GPS given to the methods is the flight log degraded to consumer quality.
- Each number is a single run. Differences under about 1 point are ties.
- 80 image subsets of three scenes from one drone and camera is a narrow test.
- The checks further down were done afterwards on all three scenes, so none of
  them is an untouched test scene any more.

### Check against the laser scanner

The reference poses come from software, so they can be wrong too. The drone also
carried a LiDAR (Light Detection And Ranging) scanner, which gives a second,
separate opinion. `benchmarks/lidar_pose_check.py` measures two things:

- **Same / turned**: move one image's laser scan into another image using only
  the camera poses being tested, then take the median distance to that image's
  own scan. "Turned" pairs are images taken flying the other way. Lower is better.
- **Depth**: depth of the reconstructed points divided by laser depth at the same
  pixel. 1.000 is perfect.

| Scene | Solution | Same | Turned | Depth |
|---|---|---|---|---|
| AMtown01 | reference | 0.172 m | 0.311 m | |
| | aerosfm | 0.174 m | 0.301 m | 1.017 |
| | COLMAP tuned | 0.174 m | 0.298 m | 1.023 |
| | COLMAP stock | 0.323 m | 0.646 m | 1.183 |
| HKisland01 | reference | 0.178 m | 0.271 m | |
| | aerosfm | 0.204 m | 0.389 m | 1.003 |
| | COLMAP tuned | 0.205 m | 0.383 m | 1.003 |
| | COLMAP stock | 0.426 m | 0.955 m | 1.260 |
| AMvalley01 | reference | 0.318 m | 0.314 m | |
| | aerosfm | 0.376 m | 0.408 m | 1.000 |
| | COLMAP tuned | 0.374 m | 0.406 m | 1.000 |
| | COLMAP stock | 0.892 m | 2.128 m | 1.086 |

Limits of this check: tilting the reference by 0.3 degrees on purpose changes the
"turned" number only a little, so smaller differences are invisible to it. It
cannot see some errors at all (sliding sideways over flat ground), and it relies
on the published scanner to camera calibration.

### Camera model and GPS sensitivity

AUC@5 when the lens model gets two extra (tangential) terms, and with accurate
(RTK, Real Time Kinematic) GPS. Reproduce with
`benchmarks/camera_sensitivity.py`.

| Scene | Default | + tangential | Default, RTK | + tangential, RTK |
|---|---|---|---|---|
| AMtown01 | 93.3 | **38.3** | 92.2 | 94.2 |
| HKisland01 | 91.2 | 79.6 | 91.7 | 82.5 |
| AMvalley01 | 88.1 | 88.5 | 88.2 | 88.9 |

- On AMtown01 the extra terms really break the model: the laser check gets
  clearly worse (0.28 m same, 0.47 m turned).
- On HKisland01 the score drops by 12 points, yet the laser check rates that
  solution **as good as the reference** (0.184 m and 0.262 m), and better than
  the default (0.204 m and 0.389 m). There the reference score is not a reliable
  way to rank the two.
- The RTK columns use the same accurate GPS that positions are scored against, so
  they are partly circular.

So keep the default lens model unless you have a reason and a way to check it.

### Multiview subpixel refinement

Can a point's pixel position be computed more exactly by using all the views that
see it? `aerosfm/multiview.py` aligns each observation to the best view of that
point with patch warping, and searches for the point in further views where the
geometry says it should appear. Result, from the same starting model
(`benchmarks/multiview_ablation.py`):

| Scene | Change | Pixel error | Track length | AUC@5 |
|---|---|---|---|---|
| AMtown01 | none | 0.752 | 4.07 | 93.2 |
| | align + extend, camera held | 0.701 | 5.02 | 93.2 |
| HKisland01 | none | 0.708 | 5.45 | 91.1 |
| | align + extend, camera held | 0.680 | 6.35 | 91.2 |
| AMvalley01 | none | 0.740 | 8.01 | 88.1 |
| | align + extend, camera held | 0.697 | 9.27 | 88.2 |

**It lowers the pixel error and does nothing for the camera poses**, so it is
not part of the pipeline. With the camera left free, the extra points moved
the focal length on AMtown01 the wrong way (AUC@5 93.2 to 88.7, depth 1.017 to
1.027). Matching each view to an averaged patch instead of one view added nothing.

### Dense reconstruction against LiDAR

AMtown01, all 80 views at 640 pixels, median range 77 m. "Reused" holds the
camera calibrated on HKisland01, a different flight.

| Measure | Self calibrated | Reused calibration |
|---|---|---|
| Points | 4.5 million | 4.5 million |
| LiDAR pixels that got a checked depth | 79% | 79% |
| Overall depth scale offset | +1.5% (about 1.2 m) | +0.02% |
| Median depth error | 1.19 m | **0.24 m** |
| Median depth error after removing the scale offset | 0.25 m | 0.24 m |
| Within 1% / 3% of LiDAR, offset removed | 78% / 91% | 78% / 91% |

The run behind the second column took about 20 minutes on an idle 2 core
machine, evaluation included.

**Earlier versions of this table were wrong.** They reported 0.33 m and 0.31 m
because the test put laser points on the wrong pixels; see
[the next section](#lining-up-the-laser). With the repaired test, the earlier
dense stereo scores 0.28 m on the self calibrated model and the current one
0.25 m.

### What the cross view check and median filter add

Self calibrated AMtown01, all 80 views, after fusion:

| Dense stereo | Checked pixels | Median error | Within 1% |
|---|---|---|---|
| Earlier: one pass | 73% | 0.28 m | 79% |
| + median filter | 79% | 0.27 m | 78% |
| + cross view check (default) | 79% | 0.25 m | 78% |

The share within 1% drops slightly because harder pixels now survive fusion. On
exactly the same laser pixels, the median error falls from 0.27 m to 0.23 m and
the share within 1% rises from 80% to 81%.

The settings were picked on 10 AMtown01 views. They were then run once on two
other flights (10 views each, single depth maps before fusion):

| Flight | Median error | Within 1% | Error beside depth jumps |
|---|---|---|---|
| HKisland01 | 0.33 to 0.28 m | 83% to 87% | 0.43 to 0.36 m |
| AMvalley01 | 0.39 to 0.36 m | 83% to 84% | 0.59 to 0.53 m |

The second pass costs about 40 percent more time. `--single-pass` skips it.

Tried and left out: stronger edge weights inside the matching window (no gain),
a color guided median (same result as a plain one), and 8 source views instead
of 4 (about 7 percent lower median error on the same pixels, but 7 points
fewer pixels and twice the second pass time).

### Lining up the laser

A laser test is only as good as the pixel each laser point is compared with.
Two things were wrong:

1. The scans were projected with the camera matrix of the dataset's 3D map. The
   scanner calibration belongs to a different, lab measured matrix.
2. With the right matrix, the scans still sat 8 to 14 pixels from the photo
   edges. `benchmarks/align_laser.py` fits one sideways shift per flight (0.5 to
   1.3 m, mostly along the flight path) from image edges and laser depth jumps
   alone.

Depth maps, which the fit never sees, agree with the result (10 views each,
median depth error of the earlier stereo, offset removed):

| Flight | Map's matrix | Lab matrix | Lab matrix + shift |
|---|---|---|---|
| AMtown01 | 0.38 m | 0.34 m | 0.32 m |
| HKisland01 | 0.37 m | 0.36 m | 0.33 m |
| AMvalley01 | 0.45 m | 0.49 m | 0.39 m |

The cause is not proven. On AMtown01 and HKisland01 a delay of about 0.13
seconds between photo and scan fits, and shifting the scans also makes scans from
opposite flight lines agree better. AMvalley01 does not fit that story: it needs
twice the delay, the shift makes its opposite lines agree worse, and it passed
only after the search limit was widened from 1.5 to 2 m (decided after looking
at the depth maps). Treat its laser numbers with more caution.

A first attempt corrected the offset with a small rotation instead. It looked
good on image edges but tilted the laser depths, and the depth maps rejected it.
The pose check below uses the scans as published; applying the shift changes its
depth ratios by less than 0.001.

### Reuse a camera calibration

A near straight down flight cannot pin down focal length well. Every run writes
`sfm/camera.json`; pass it to the next flight with `--camera` to hold it fixed.
Full pipeline runs, self calibrated first, reused second:

| Flight (camera from) | Depth vs laser | AUC@5 vs reference | ATE vs reference |
|---|---|---|---|
| AMtown01 (HKisland01) | 1.017 → **1.001** | 93.3 → 85.6 | 0.33 → 0.39 m |
| HKisland01 (AMvalley01) | 1.003 → 1.003 | 91.2 → 91.5 | 0.22 → 0.24 m |
| AMvalley01 (HKisland01) | 1.000 → 1.001 | 88.1 → 87.8 | 0.18 → 0.25 m |

On AMtown01 the depth gets much better while the score against the reference gets
worse. The reference lists a focal length near 1470 pixels for every scene, so it
rewards the long focal length. The laser is the better judge of scale.

Rules for using it:

- Same camera, same lens setting, same image size. The size is checked.
- Calibrate on a flight with lines flown in different directions, and **check it**:
  a single self calibration can be wrong (AMtown01 was). Compare two or three
  flights and take the value they agree on, and do not calibrate on a flight
  that got the weak focal length warning.

### Weak focal length warning

After the sparse model is finished, the pipeline works out how firmly the flight
fixes the focal length (`aerosfm/focal_check.py`): the standard deviation it
would have from random pixel and GPS noise alone, computed on the real cameras
and point tracks. Above 0.1 percent it warns. The number is in `report.json` as
`focal_uncertainty_pct`.

| Flight | Uncertainty from noise | Actual focal error (laser) | Warning |
|---|---|---|---|
| AMtown01 | 0.16% | about 1.7% | yes |
| HKisland01 | 0.03% | about 0.3% | no |
| AMvalley01 | 0.01% | 0.0% | no |

The real error can be many times the number, because small errors the model does
not describe (lens, timing) move a weakly fixed focal length freely. On AMtown01
the photos alone prefer a focal length 1.7 percent too long: with the true camera
positions loosely weighted (2 m), adjustment goes to 1466 pixels and a depth
ratio of 1.017 while the cameras move only 0.4 m. Held tightly (3 cm), the same
positions give 1442 pixels and 1.000. The 0.1 percent threshold comes from three
flights, so treat it as provisional.

What helps a weak flight, from the same calculation: a reused calibration, RTK
GPS held tightly, or tilted views. A second flying height helps only with RTK
GPS: with consumer GPS, focal length and all depths can grow together while the
cameras shift in height by a fraction of a metre, which the GPS cannot see.

**Why AMtown01 goes wrong: the optical centre.** On this flight focal length
follows the optical centre (0.39 percent per pixel in x, from the covariance), and
the photos fix the centre only to about 0.3 px. Its solved centre sits about 4 px
from where the two stronger flights put theirs, far outside that noise, and the
focal length goes with it. Holding the centre at another flight's value and
solving everything else again, with consumer GPS:

| Centre held at | Focal | Depth vs laser | Reprojection |
|---|---|---|---|
| Free (pipeline) | 1464 | 1.017 | 0.752 px |
| Value solved on HKisland01 | 1446 | 1.003 | 0.752 px |
| Value solved on AMvalley01 | 1434 | 0.995 | 0.752 px |
| Middle of the image | 1665 | 1.176 | 0.770 px |

The photos cannot tell the first three apart. The covariance predicts the focal
changes to within about 20 percent. Holding the lab measured centre helped
AMtown01 but badly hurt HKisland01 (depth 1.035), so it is not the true centre for
these images. What pushes the centre is not known yet; it is not the lens pattern
below. `report.json` records the coupling as `focal_pct_per_centre_px`.

**A lens effect the camera model misses.** About a third of the reprojection
error is a fixed radial pattern: the mean error oscillates by about 0.65 px with
distance from the centre, the same on AMtown01 and HKisland01. Tangential terms,
a higher radial term and a rolling shutter readout explain under 1 percent of it.
Correcting it from the measured profile lowers the reprojection error from 0.75 to
0.58 px but leaves the focal length where it was (depth 1.022 to 1.026). Whether
it helps poses has not been tested. Inspect a model with
`python benchmarks/camera_residuals.py runs/AMtown01/aerosfm/sparse`.

**Not the lens distortion centre.** COLMAP's lens models put the centre of
distortion at the optical centre. A separate adjustment that lets them differ
(`benchmarks/distortion_centre.py`; with the two locked together it reproduces
COLMAP's result exactly) does not explain the error:

| Flight, GPS | Distortion centre from optical centre | Depth, locked then free |
|---|---|---|
| AMtown01, consumer | (+2.5, -12) px | 1.017 then 1.010 |
| AMtown01, RTK | (-3, -13) px | 1.000 then 1.005 |
| HKisland01, consumer | (+6.5, -43) px | 1.003 then 1.004 |

A property of the lens should be the same on every flight; this lands 30 px
apart, improves the fit to the photos by 1 percent at most, and makes the good
results slightly worse. On synthetic data the same code recovers a planted
offset to within 0.5 px, so a real, consistent offset would have shown.

**Attitude priors would not help.** A prior on camera tilt from the drone's IMU
(Inertial Measurement Unit) and gimbal of 0.5 to 1 degree, typical for a
consumer drone, leaves the AMtown01 number unchanged; even 0.05 degrees only
lowers it from 0.20 to 0.13 percent. So they were not built.

### Shadow check on heights

A shadow is a second ruler for height that needs no laser and no focal length:
height = shadow length x tan(sun elevation). The sun angle follows from the time
and place of the flight, and the shadow length is horizontal, so it is set by the
GPS positions of the cameras. `aerosfm/shadows.py` finds walls that face away
from the sun in the height map, then reads the roof edge and the shadow tip from
the photos.

AMtown01 (sun 69 degrees high). The scale is true height over reconstructed
height, so 1.000 means heights are right:

| Model | Laser says | Shadows say | Heights stretched by 1.1, expected | measured |
|---|---|---|---|---|
| Self calibrated | 0.985 | 1.025 &plusmn; 0.017 | 0.932 | 0.937 |
| Reused calibration | 1.000 | 1.017 &plusmn; 0.022 | 0.925 | 0.921 |

(&plusmn; is one standard error, from resampling 15 m blocks, about 350 to 380 edges.)

- **It works as a measurement.** A known error put into the heights comes out as
  that error, for 10 and for 25 percent.
- **It is too coarse to fix a 2 percent error here.** It reads 2 to 4 percent high
  compared with the laser, and cannot tell the two models apart. The likely cause
  is that stereo rounds off roof edges, but that has not been shown. It reads
  slightly worse on the current dense maps than on the earlier one pass maps.
- **Use it as a free sanity check** for large height errors, several percent and up.
- A lower sun casts longer shadows and should be more precise. Not tested: the
  scene with a low sun has no flat ground under its shadows.

It is not part of the pipeline. After the dense step:

```bash
python benchmarks/shadow_scale.py data/AMtown01 runs/AMtown01/aerosfm/sparse runs/dense
```

## Install

```bash
pip install -e ".[test]"          # core: pycolmap, numpy, scipy, opencv
pip install -e ".[learned]"       # optional ALIKED + LightGlue matching
pip install -e ".[depth]"         # optional Depth Anything V2 depth prior
pip install -e ".[bench]"         # benchmark download
```

A C compiler (`gcc` with OpenMP) is needed. The C parts compile on first use.

## Use

```bash
# Video with the DJI telemetry file that sits next to it
aerosfm flight.mp4 --srt flight.srt --hfov 78 --out result/ --dense

# Folder of photos with GPS in their metadata
aerosfm photos/ --out result/ --dense
```

| Option | Meaning |
|---|---|
| `--hfov` | Horizontal field of view in degrees. **Give it if you know it.** |
| `--camera` | Hold a calibration from an earlier run (`sfm/camera.json`) |
| `--gps-sigma H V` | GPS accuracy in meters. For RTK (Real Time Kinematic): `0.03 0.05` |
| `--dense` | Dense cloud, DSM and orthophoto in `result/map/` |
| `--single-pass` | Skip the cross view check: faster dense stereo, less accurate |
| `--undistort` | Pinhole images and poses, the input for 3D Gaussian Splatting |
| `--learned` | Add ALIKED + LightGlue matches (did not help on the test data) |
| `--mapper global` | GLOMAP instead of incremental mapping |
| `--subpixel` | Align keypoint patches (did not help on the test data) |
| `--depth-prior` | Seed dense stereo with Depth Anything V2 (no measured gain) |

Outputs: `result/sfm/sparse/` (COLMAP model), `result/sfm/camera.json` (solved
camera), `result/sfm/report.json` (timings, warnings, whether the optical centre
was solved, how firmly the focal length is fixed), `result/map/`.

Try it with no drone:

```bash
python examples/flight_demo.py --out demo/
```

It renders a survey flight as a video plus SRT file, runs everything, and
compares the dense cloud with the true surfaces.

## How it works

1. **Frames.** Keep a video frame once the image has moved enough, choosing the
   sharpest one nearby.
2. **Pairs.** Match each image with its neighbours in time and its nearest
   neighbours by GPS on other flight lines.
3. **Features.** SIFT (Scale Invariant Feature Transform), RADIAL camera model.
4. **Mapping.** Incremental SfM that also solves for the optical centre, but only
   if the images are turned different ways. Otherwise it is not observable.
5. **Focal length guard.** If every camera points the same way, images cannot
   separate focal length from depth. The given value is held, or you get a warning.
6. **Georeference** to GPS, then a final bundle adjustment anchored to it.
7. **Dense.** PatchMatch multi view stereo in C. A second pass makes each depth
   agree with its neighbours' depth maps, a median filter removes spikes, and
   fusion keeps only the points where views agree.

## Reproduce the benchmark

```bash
python benchmarks/fetch_data.py AMtown01 HKisland01 AMvalley01 --out data/
python benchmarks/run_benchmark.py data/AMtown01 --out runs/AMtown01
python benchmarks/align_laser.py data/AMtown01      # once per flight, before eval_dense
python benchmarks/eval_dense.py data/AMtown01 runs/AMtown01/aerosfm/sparse --out runs/dense
# accuracy checks against the laser scanner, after the runs above
python benchmarks/camera_sensitivity.py data/AMtown01 runs/AMtown01
python benchmarks/lidar_pose_check.py data/AMtown01 runs/AMtown01
python benchmarks/multiview_ablation.py data/AMtown01 runs/AMtown01
python benchmarks/shadow_scale.py data/AMtown01 runs/AMtown01/aerosfm/sparse runs/dense
```

## Tests

```bash
pytest -m "not slow"     # seconds
pytest                   # includes end to end reconstructions, 15 to 25 minutes on 2 cores
```

The tests render small scenes with exact camera and surface ground truth, so
accuracy is asserted, not eyeballed. Example:

```python
rec, report = pipeline.reconstruct(images, names, work, priors=gps, cfg=cfg)
_, cx, cy = mapping.intrinsics(rec)
assert cx == pytest.approx(true_cx, abs=5)     # pixels
```

## Limitations

- Needs overlapping photos of a textured, static scene. Water, fog and uniform
  roofs will leave holes.
- Heights follow the GPS. A GPS height error of half a meter moves the whole
  model by half a meter. Use RTK or ground control points for survey work.
- No rolling shutter model. Fast flight with a rolling shutter camera will bend.
- One camera per run.
- On a single straight down flight the focal length can be off by about 2 percent,
  and heights with it, without a warning. See `--camera`.
- Dense stereo runs on the CPU. Bright, textureless roofs come out with holes.
- Tested on 80 image subsets. Nothing here has been tried on thousands of images.

## Licenses

COLMAP (BSD), LightGlue (Apache 2.0), ALIKED (BSD 3 Clause),
Depth Anything V2 Small (Apache 2.0; larger variants are non commercial).
UAVScenes benchmark data is CC BY-NC-SA 4.0: evaluation only, do not ship it.
